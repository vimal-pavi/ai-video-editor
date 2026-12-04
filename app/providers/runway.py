"""Runway adapter: background replacement on a rendered segment (decision D4 = Runway).

Uses Runway's video-to-video model (gen4_aleph): we send the already cut/reframed segment plus an
instruction such as "Replace the background with a bright modern kitchen; keep the person, their
face, clothing, motion and lighting direction unchanged". Runway returns the edited clip; we conform
it to the edit's resolution/fps and put the ORIGINAL audio back, so lip-sync is untouched.

Env: RUNWAY_API_KEY (required), RUNWAY_API_BASE (default https://api.dev.runwayml.com),
     RUNWAY_MODEL (default gen4_aleph). Runway processes short inputs, so segments longer than
     RUNWAY_MAX_SECONDS (default 5) keep their original background and a warning is reported.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .. import media

log = logging.getLogger("ave.runway")
API_VERSION = "2024-11-06"


class RunwayError(RuntimeError):
    pass


def configured() -> bool:
    return bool(os.getenv("RUNWAY_API_KEY"))


def max_seconds() -> float:
    return float(os.getenv("RUNWAY_MAX_SECONDS", "5"))


def _call(method: str, path: str, body: dict | None = None) -> dict:
    base = os.getenv("RUNWAY_API_BASE", "https://api.dev.runwayml.com").rstrip("/")
    req = urllib.request.Request(base + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {os.environ['RUNWAY_API_KEY']}",
                                          "X-Runway-Version": API_VERSION, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RunwayError(f"Runway HTTP {e.code}: {e.read()[:300]!r}") from e
    except urllib.error.URLError as e:
        raise RunwayError(f"Runway unreachable: {e.reason}") from e


def _ratio(w: int, h: int) -> str:
    return "720:1280" if h > w else "1280:720" if w > h else "960:960"


def replace_background(segment: Path, prompt: str, out: Path) -> Path:
    tech = media.probe(segment)
    if tech.duration > max_seconds() + 0.05:
        raise RunwayError(f"segment is {tech.duration:.1f}s; Runway limit is {max_seconds():.0f}s")
    # small proxy upload (data URI) of the segment; quality comes back at Runway's output resolution
    proxy = out.with_name(out.stem + "_proxy.mp4")
    media.run(["ffmpeg", "-v", "error", "-y", "-i", str(segment), "-an", "-vf", "scale='min(1280,iw)':-2",
               "-c:v", "libx264", "-crf", "20", str(proxy)])
    uri = "data:video/mp4;base64," + base64.b64encode(proxy.read_bytes()).decode()
    instruction = (f"Replace only the background with: {prompt}. Keep every person, face, hands, clothing, "
                   f"products, motion, framing and lighting direction exactly the same. Photorealistic, "
                   f"matching camera, lens and grain.")
    task = _call("POST", "/v1/video_to_video", {"model": os.getenv("RUNWAY_MODEL", "gen4_aleph"), "videoUri": uri,
                                                "promptText": instruction[:1000], "ratio": _ratio(tech.width, tech.height)})
    t0, delay = time.time(), 5
    while time.time() - t0 < 900:
        st = _call("GET", f"/v1/tasks/{task['id']}")
        if st.get("status") == "SUCCEEDED":
            url = st["output"][0]
            raw = out.with_name(out.stem + "_runway.mp4")
            with urllib.request.urlopen(url, timeout=300) as r:
                raw.write_bytes(r.read())
            # conform to the segment's exact spec and restore the original audio
            media.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-i", str(segment),
                       "-filter_complex", f"[0:v]scale={tech.width}:{tech.height}:flags=lanczos,fps={tech.fps},"
                                          f"setsar=1,format=yuv420p[v]",
                       "-map", "[v]", "-map", "1:a?", "-t", f"{tech.duration:.3f}", "-c:v", "libx264", "-crf", "17",
                       "-c:a", "copy", str(out)])
            return out
        if st.get("status") in ("FAILED", "CANCELLED"):
            raise RunwayError(f"Runway task {st.get('status')}: {st.get('failure', '')}")
        time.sleep(delay)
        delay = min(delay * 1.5, 20)
    raise RunwayError("Runway task timed out")
