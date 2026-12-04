"""Pluggable third-party capabilities.

Each provider has a real implementation that activates when its dependency/API key is present and a
safe fallback otherwise, so the product degrades gracefully instead of failing.

  transcribe()          faster-whisper (local)            -> empty transcript fallback
  fetch_reference()     yt-dlp                            -> error telling the user to upload the file
  generate_clip()       Kling image-to-video (kling.py)   -> returns None, director re-plans with raw footage
  music.pick_track()    user upload > Jamendo stock       -> no music
  replace_background()  (matting + gen API, to be chosen) -> returns None, keeps original background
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
def transcribe(path: str | Path) -> tuple[str, list[WordTiming]]:
    """Speech-to-text with word timestamps. Needs `faster-whisper` (model downloads on first use)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        log.info("faster-whisper not installed; skipping transcription")
        return "", []
    try:
        model = WhisperModel(os.getenv("AVE_WHISPER_MODEL", "small"), device="auto", compute_type="auto")
        segments, _ = model.transcribe(str(path), word_timestamps=True, vad_filter=True)
        words: list[WordTiming] = []
        for seg in segments:
            for w in seg.words or []:
                words.append(WordTiming(word=w.word.strip(), start=round(w.start, 3), end=round(w.end, 3)))
        return " ".join(w.word for w in words), words
    except Exception as e:  # model download blocked, unsupported codec, etc.
        log.warning("transcription failed: %s", e)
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


def replace_background(src: Path, prompt: str, out: Path) -> Path | None:
    """Subject matting + generated background. Provider pending decision, so returns None."""
    provider = os.getenv("AVE_BG_PROVIDER", "")
    if not provider:
        log.info("no background provider configured; keeping original background")
        return None
    raise NotImplementedError(f"background provider '{provider}' adapter not implemented yet")
