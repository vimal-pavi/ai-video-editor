"""Thin, dependency-free wrappers around ffmpeg/ffprobe plus numpy frame metrics."""
from __future__ import annotations

import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from .models import TechSpec


class MediaError(RuntimeError):
    pass


def run(cmd: list[str], *, capture: bool = True, check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, capture_output=capture, timeout=timeout)
    if check and p.returncode != 0:
        err = (p.stderr or b"").decode(errors="replace")[-2000:]
        raise MediaError(f"{cmd[0]} failed ({p.returncode}): {err}")
    return p


def probe(path: str | Path) -> TechSpec:
    p = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    info = json.loads(p.stdout)
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v is None:
        raise MediaError("no video stream found")
    fmt = info.get("format", {})
    w, h = int(v.get("width", 0)), int(v.get("height", 0))
    rotation = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    if "rotate" in (v.get("tags") or {}):
        rotation = int(v["tags"]["rotate"])
    if abs(rotation) in (90, 270):
        w, h = h, w
    fps = 0.0
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            fr = Fraction(v.get(key, "0/1"))
            if fr > 0:
                fps = float(fr)
                break
        except (ZeroDivisionError, ValueError):
            continue
    duration = float(fmt.get("duration") or v.get("duration") or 0)
    g = math.gcd(w, h) or 1
    pix = v.get("pix_fmt", "")
    bit_depth = 10 if "10" in pix else 12 if "12" in pix else 8
    br = float(v.get("bit_rate") or fmt.get("bit_rate") or 0) / 1000
    return TechSpec(
        duration=round(duration, 3),
        width=w,
        height=h,
        fps=round(fps, 3),
        aspect_ratio=f"{w // g}:{h // g}",
        orientation="portrait" if h > w else "landscape" if w > h else "square",
        video_codec=v.get("codec_name", ""),
        pix_fmt=pix,
        bit_depth=bit_depth,
        color_space=v.get("color_space", "") or "",
        color_transfer=v.get("color_transfer", "") or "",
        color_primaries=v.get("color_primaries", "") or "",
        color_range=v.get("color_range", "") or "",
        video_bitrate_kbps=round(br, 1),
        rotation=rotation,
        has_audio=a is not None,
        audio_codec=(a or {}).get("codec_name", ""),
        audio_sample_rate=int((a or {}).get("sample_rate", 0) or 0),
        audio_channels=int((a or {}).get("channels", 0) or 0),
        file_size_mb=round(float(fmt.get("size", 0)) / 1e6, 2),
    )


def sample_frames(path: str | Path, fps: float, width: int = 192) -> tuple[np.ndarray, float]:
    """Decode the video at `fps`, downscaled to `width`. Returns (frames[N,H,W,3] uint8, fps)."""
    tech = probe(path)
    height = max(2, int(round(width * tech.height / max(tech.width, 1) / 2)) * 2)
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"fps={fps},scale={width}:{height}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    p = run(cmd)
    buf = np.frombuffer(p.stdout, dtype=np.uint8)
    n = buf.size // (width * height * 3)
    return buf[: n * width * height * 3].reshape(n, height, width, 3), fps


def frame_metrics(frames: np.ndarray) -> dict[str, np.ndarray]:
    f = frames.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    mx, mn = f.max(axis=-1), f.min(axis=-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6) * 255, 0)
    lap = (
        -4 * luma[:, 1:-1, 1:-1] + luma[:, :-2, 1:-1] + luma[:, 2:, 1:-1] + luma[:, 1:-1, :-2] + luma[:, 1:-1, 2:]
    )
    diff = np.zeros(len(frames), dtype=np.float32)
    if len(frames) > 1:
        diff[1:] = np.abs(np.diff(luma, axis=0)).mean(axis=(1, 2))
    # histogram distance for cut detection
    hists = np.stack([np.histogram(l, bins=32, range=(0, 255))[0] for l in luma]).astype(np.float32)
    hists /= np.maximum(hists.sum(axis=1, keepdims=True), 1)
    hdist = np.zeros(len(frames), dtype=np.float32)
    if len(frames) > 1:
        hdist[1:] = 0.5 * np.abs(np.diff(hists, axis=0)).sum(axis=1)
    return {
        "brightness": luma.mean(axis=(1, 2)),
        "contrast": luma.std(axis=(1, 2)),
        "saturation": sat.mean(axis=(1, 2)),
        "warmth": (r - b).mean(axis=(1, 2)),
        "sharpness": lap.var(axis=(1, 2)),
        "noise": np.abs(lap).mean(axis=(1, 2)),
        "motion": diff,
        "hist_dist": hdist,
    }


def detect_cuts(m: dict[str, np.ndarray], fps: float, min_shot: float = 0.4) -> list[int]:
    """Return frame indices where a new shot starts (always includes 0)."""
    h, d = m["hist_dist"], m["motion"]
    if len(h) == 0:
        return [0]
    # robust thresholds (median + k*MAD): a few real cuts must not inflate the threshold themselves
    def thr(x: np.ndarray, floor: float) -> float:
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med))) * 1.4826
        return max(floor, med + 8 * mad)

    thr_h, thr_d = thr(h, 0.25), thr(d, 25.0)
    cuts = [0]
    min_gap = max(1, int(min_shot * fps))
    for i in range(1, len(h)):
        if (h[i] > thr_h or d[i] > thr_d) and i - cuts[-1] >= min_gap:
            cuts.append(i)
    return cuts


def dominant_colors(frame: np.ndarray, k: int = 3) -> list[str]:
    q = (frame.reshape(-1, 3) // 32).astype(np.int32)
    keys = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    out = []
    for key in vals[np.argsort(-counts)][:k]:
        r, g, b = (key // 64) * 32 + 16, ((key // 8) % 8) * 32 + 16, (key % 8) * 32 + 16
        out.append(f"#{r:02x}{g:02x}{b:02x}")
    return out


def extract_frame(path: str | Path, t: float, out: str | Path, width: int = 768) -> str:
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(t, 0):.3f}", "-i", str(path), "-frames:v", "1",
         "-vf", f"scale={width}:-2", "-q:v", "3", str(out)])
    return str(out)


_SIL_START = re.compile(r"silence_start: (-?[\d.]+)")
_SIL_END = re.compile(r"silence_end: ([\d.]+)")


def detect_silences(path: str | Path, noise_db: float = -35, min_dur: float = 0.45) -> list[tuple[float, float]]:
    p = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
             "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}", "-f", "null", "-"], check=False)
    txt = (p.stderr or b"").decode(errors="replace")
    out, start = [], None
    for line in txt.splitlines():
        if (m := _SIL_START.search(line)):
            start = max(0.0, float(m.group(1)))
        elif (m := _SIL_END.search(line)) and start is not None:
            out.append((round(start, 3), round(float(m.group(1)), 3)))
            start = None
    if start is not None:
        out.append((round(start, 3), round(probe(path).duration, 3)))
    return out


def loudness(path: str | Path) -> dict[str, float | None]:
    p = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
             "-af", "loudnorm=I=-14:TP=-1:LRA=11:print_format=json", "-f", "null", "-"], check=False)
    txt = (p.stderr or b"").decode(errors="replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", txt, re.S)
    if not m:
        return {"integrated_lufs": None, "loudness_range": None, "true_peak": None}
    d = json.loads(m.group(0))

    def f(x):
        try:
            v = float(x)
            return None if math.isinf(v) else round(v, 2)
        except (TypeError, ValueError):
            return None

    return {"integrated_lufs": f(d.get("input_i")), "loudness_range": f(d.get("input_lra")), "true_peak": f(d.get("input_tp"))}


def detect_black(path: str | Path) -> list[tuple[float, float]]:
    p = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vf", "blackdetect=d=0.25:pix_th=0.08",
             "-an", "-f", "null", "-"], check=False)
    txt = (p.stderr or b"").decode(errors="replace")
    out = [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", txt)]
    starts = re.findall(r"black_start:([\d.]+)", txt)
    if len(starts) > len(out):  # black until end of file
        out.append((float(starts[-1]), probe(path).duration))
    return out


def detect_frozen(path: str | Path) -> list[tuple[float, float]]:
    p = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vf", "freezedetect=n=0.002:d=1.5",
             "-an", "-f", "null", "-"], check=False)
    txt = (p.stderr or b"").decode(errors="replace")
    starts = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", txt)]
    ends = [float(x) for x in re.findall(r"freeze_end: ([\d.]+)", txt)]
    if len(starts) > len(ends):  # freeze lasting until end of file has no freeze_end line
        ends.append(probe(path).duration)
    return list(zip(starts, ends))


# ----------------------------------------------------------------------------------- environment self-check
REQUIRED_FILTERS = [
    "overlay", "format", "scale", "crop", "setsar", "setpts", "fps", "zoompan", "eq", "colorbalance", "unsharp",
    "vignette", "fade", "atempo", "asetpts", "aresample", "aformat", "afade", "asplit", "amix", "volume",
    "sidechaincompress", "loudnorm", "silencedetect", "blackdetect", "freezedetect", "anullsrc",
]
REQUIRED_ENCODERS = ["libx264", "aac"]


def ffmpeg_problems() -> list[str]:
    """Everything the editor needs from ffmpeg that this machine's build lacks (empty list = all good)."""
    import shutil

    probs = [f"'{b}' is not installed" for b in ("ffmpeg", "ffprobe") if not shutil.which(b)]
    if probs:
        return probs
    try:
        filters = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, timeout=30).stdout.decode()
        encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, timeout=30).stdout.decode()
    except Exception as e:  # noqa: BLE001
        return [f"ffmpeg could not run: {e}"]
    have_f = {ln.split()[1] for ln in filters.splitlines() if len(ln.split()) > 2 and ln.startswith(" ")}
    have_e = {ln.split()[1] for ln in encoders.splitlines() if len(ln.split()) > 2 and ln.startswith(" ")}
    probs += [f"ffmpeg filter '{f}' missing" for f in REQUIRED_FILTERS if f not in have_f]
    probs += [f"ffmpeg encoder '{e}' missing" for e in REQUIRED_ENCODERS if e not in have_e]
    return probs


def stream_duration(path, kind: str = "a") -> float:
    """Duration of the first audio ("a") or video ("v") stream; decodes if the container doesn't say."""
    p = run(["ffprobe", "-v", "error", "-select_streams", f"{kind}:0", "-show_entries", "stream=duration",
             "-of", "default=nw=1:nk=1", str(path)], check=False)
    try:
        return float(p.stdout.decode().strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0.0
