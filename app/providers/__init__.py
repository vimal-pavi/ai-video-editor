"""Pluggable third-party capabilities.

Each provider has a real implementation that activates when its dependency/API key is present and a
safe fallback otherwise, so the product degrades gracefully instead of failing.

  transcribe()          faster-whisper (local)            -> empty transcript fallback
  fetch_reference()     yt-dlp                            -> error telling the user to upload the file
  generate_clip()       Kling image-to-video (kling.py)   -> returns None, director re-plans with raw footage
  music.pick_track()    user upload > Jamendo stock       -> no music
  runway.replace_background()  Runway gen4_aleph video-to-video -> keeps original background on failure
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

from ..models import WordTiming

log = logging.getLogger("ave.providers")

FILLERS = {"um", "uh", "erm", "uhm", "hmm", "like", "basically", "actually", "literally", "so", "you know"}


# ----------------------------------------------------------------------------------- transcription
_whisper_models: dict[str, object] = {}


def _load_whisper(size: str, progress) -> object | None:
    """Download (once, with a time limit) and load the speech model. Returns None instead of hanging."""
    if size in _whisper_models:
        return _whisper_models[size]
    import threading

    from faster_whisper import WhisperModel  # type: ignore
    from faster_whisper.utils import download_model  # type: ignore

    from .. import config

    box: dict[str, object] = {}

    def fetch() -> None:
        try:
            box["path"] = download_model(size)
        except Exception as e:  # noqa: BLE001 - reported to the user below
            box["error"] = e

    progress("Preparing speech recognition (first run downloads ~460 MB)")
    th = threading.Thread(target=fetch, daemon=True)
    th.start()
    th.join(config.WHISPER_DOWNLOAD_TIMEOUT)
    if th.is_alive() or "error" in box:
        why = box.get("error") or f"download did not finish within {config.WHISPER_DOWNLOAD_TIMEOUT // 60} min"
        log.warning("speech model unavailable: %s", why)
        progress(f"Speech recognition skipped ({why}); continuing without speech captions")
        return None
    model = WhisperModel(str(box["path"]), device="auto", compute_type="auto")
    _whisper_models[size] = model
    return model


def _decode_16k(path: str | Path):
    """Mono 16 kHz float32 samples via ffmpeg (what Whisper expects)."""
    import numpy as np

    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                        "-f", "f32le", "-"], capture_output=True, timeout=1800)
    if p.returncode != 0:
        log.warning("audio decode failed: %s", p.stderr.decode(errors="replace")[-300:])
        return None
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def transcribe(path: str | Path, progress=lambda msg: None) -> tuple[str, list[WordTiming]]:
    """Speech-to-text with word timestamps. Needs `faster-whisper` (model downloads on first use).

    Never blocks forever: the model download has a time limit and any failure returns an empty transcript.
    """
    try:
        import faster_whisper  # type: ignore  # noqa: F401
    except ImportError:
        log.info("faster-whisper not installed; skipping transcription")
        return "", []
    try:
        model = _load_whisper(os.getenv("AVE_WHISPER_MODEL", "small"), progress)
        if model is None:
            return "", []
        audio = _decode_16k(path)
        if audio is None or audio.size < 1600:
            return "", []
        # pass samples, not the file: faster-whisper's own decoder (PyAV) breaks across PyAV versions
        # ("open() got an unexpected keyword argument 'metadata_errors'")
        segments, info = model.transcribe(audio, word_timestamps=True, vad_filter=True)
        total = max(audio.size / 16000, 1e-6)
        words: list[WordTiming] = []
        last_pct = -1
        for seg in segments:
            for w in seg.words or []:
                words.append(WordTiming(word=w.word.strip(), start=round(w.start, 3), end=round(w.end, 3)))
            pct = min(int(seg.end / total * 100) // 20 * 20, 100)
            if pct > last_pct:
                last_pct = pct
                progress(f"Transcribing speech: {pct}%")
        return " ".join(w.word for w in words), words
    except Exception as e:  # unsupported codec, model load failure, etc.
        log.warning("transcription failed: %s", e)
        progress(f"Speech recognition failed ({e}); continuing without speech captions")
        return "", []


def find_fillers(words: list[WordTiming]) -> list[WordTiming]:
    out = []
    for w in words:
        token = re.sub(r"[^a-z']", "", w.word.lower())
        if token in {"um", "uh", "erm", "uhm", "hmm", "ah"}:
            out.append(w)
    return out


def find_repeats(words: list[WordTiming], n: int = 4) -> list[str]:
    """Detect retakes: the same n-gram said twice within 20 seconds."""
    toks = [re.sub(r"[^a-z0-9']", "", w.word.lower()) for w in words]
    seen: dict[tuple, float] = {}
    reps = []
    for i in range(len(toks) - n + 1):
        gram = tuple(toks[i:i + n])
        if not all(gram):
            continue
        t = words[i].start
        if gram in seen and t - seen[gram] < 20:
            reps.append(" ".join(gram))
        seen[gram] = t
    return sorted(set(reps))


# ----------------------------------------------------------------------------------- references
def fetch_reference(url: str, out_dir: Path) -> Path:
    """Download a reference reel/video from a link. Instagram frequently requires login cookies."""
    if not shutil.which("yt-dlp"):
        raise RuntimeError("Downloading links needs yt-dlp on the server. Please upload the reference file instead.")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl = str(out_dir / "ref_%(id)s.%(ext)s")
    cmd = ["yt-dlp", "-f", "mp4/bestvideo*+bestaudio/best", "--max-filesize", "1G", "-o", tmpl, "--no-playlist", url]
    cookies = os.getenv("AVE_YTDLP_COOKIES")
    if cookies:
        cmd[1:1] = ["--cookies", cookies]
    p = subprocess.run(cmd, capture_output=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"Could not download {url}: {p.stderr.decode(errors='replace')[-300:]}")
    files = sorted(out_dir.glob("ref_*"), key=lambda f: f.stat().st_mtime)
    if not files:
        raise RuntimeError(f"Download of {url} produced no file")
    return files[-1]


# ----------------------------------------------------------------------------------- generation
def generate_clip(prompt: str, duration: float, width: int, height: int, fps: float, style_frame: str | None,
                  out: Path) -> Path | None:
    """AI clip via Kling image-to-video, seeded with a real keyframe so it matches the footage.

    The renderer then trims it and conforms resolution, fps, grade and pixel format like any other source.
    Returns None (and the director re-plans with raw footage) when Kling is not configured or fails.
    """
    from . import kling

    if not kling.configured():
        log.info("Kling not configured (KLING_ACCESS_KEY/KLING_SECRET_KEY); skipping generated clip")
        return None
    aspect = "9:16" if height > width else "16:9" if width > height else "1:1"
    try:
        return kling.image_to_video(prompt, Path(style_frame) if style_frame else None, duration, aspect, out)
    except kling.KlingError as e:
        log.warning("Kling generation failed: %s", e)
        return None
