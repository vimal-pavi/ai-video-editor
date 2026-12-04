"""Kling AI adapter: image-to-video clips and still images (background plates).

Auth: Kling issues an Access Key + Secret Key. Each request carries a short-lived HS256 JWT signed
with the secret key (iss = access key). Env vars:
  KLING_ACCESS_KEY, KLING_SECRET_KEY        required
  KLING_API_BASE   default https://api-singapore.klingai.com
  KLING_VIDEO_MODEL default kling-v2-1      KLING_MODE default pro (std = cheaper)

Generated clips are conformed so they "gel" with the raw footage: we start from a real keyframe of
the user's footage (image-to-video keeps subject, lens and lighting), then trim to the requested
length and conform resolution/fps/pixel format to the edit. The AI grader + sharpness guardrail then
judge whether the clip matches the footage's quality.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import time
import urllib.request
from pathlib import Path

log = logging.getLogger("ave.kling")


class KlingError(RuntimeError):
    pass


def configured() -> bool:
    return bool(os.getenv("KLING_ACCESS_KEY") and os.getenv("KLING_SECRET_KEY"))


def _b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _token() -> str:
    ak, sk = os.environ["KLING_ACCESS_KEY"], os.environ["KLING_SECRET_KEY"]
    now = int(time.time())
    header = _b64url(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64url(json.dumps({"iss": ak, "exp": now + 1800, "nbf": now - 5}, separators=(",", ":")).encode())
    sig = hmac.new(sk.encode(), f"{header}.{payload}".encode(), hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url(sig)}"


def _base() -> str:
    return os.getenv("KLING_API_BASE", "https://api-singapore.klingai.com").rstrip("/")


def _call(method: str, path: str, body: dict | None = None, timeout: int = 60) -> dict:
    req = urllib.request.Request(_base() + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {_token()}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise KlingError(f"Kling HTTP {e.code}: {e.read()[:300]!r}") from e
    except urllib.error.URLError as e:
        raise KlingError(f"Kling unreachable: {e.reason}") from e
    if data.get("code") not in (0, None):
        raise KlingError(f"Kling error {data.get('code')}: {data.get('message')}")
    return data.get("data") or {}


def _poll(path: str, max_wait: int = 900) -> dict:
    t0, delay = time.time(), 5
    while time.time() - t0 < max_wait:
        d = _call("GET", path)
        status = d.get("task_status")
        if status == "succeed":
            return d
        if status == "failed":
            raise KlingError(f"Kling task failed: {d.get('task_status_msg')}")
        time.sleep(delay)
        delay = min(delay * 1.5, 20)
    raise KlingError("Kling task timed out")


def _download(url: str, out: Path) -> Path:
    with urllib.request.urlopen(url, timeout=300) as r, out.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    return out


def image_to_video(prompt: str, image: Path | None, duration: float, aspect_ratio: str, out: Path,
                   negative_prompt: str = "") -> Path:
    """Returns the raw Kling clip (5 s or 10 s); caller conforms it to the edit."""
    body = {
        "model_name": os.getenv("KLING_VIDEO_MODEL", "kling-v2-1"),
        "mode": os.getenv("KLING_MODE", "pro"),
        "prompt": prompt[:2500],
        "negative_prompt": (negative_prompt or "blurry, low quality, distorted faces, text, watermark")[:2500],
        "duration": "10" if duration > 5 else "5",
        "cfg_scale": 0.5,
    }
    if image and image.exists():
        body["image"] = base64.b64encode(image.read_bytes()).decode()
        path = "/v1/videos/image2video"
    else:
        body["aspect_ratio"] = aspect_ratio if aspect_ratio in ("16:9", "9:16", "1:1") else "9:16"
        path = "/v1/videos/text2video"
    task = _call("POST", path, body)
    log.info("kling task %s submitted", task.get("task_id"))
    done = _poll(f"{path}/{task['task_id']}")
    url = done["task_result"]["videos"][0]["url"]
    return _download(url, out)


def generate_image(prompt: str, aspect_ratio: str, out: Path, reference: Path | None = None) -> Path:
    """Still image, e.g. a clean background plate that matches the scene's lighting."""
    body = {"model_name": os.getenv("KLING_IMAGE_MODEL", "kling-v2"), "prompt": prompt[:2500], "n": 1,
            "aspect_ratio": aspect_ratio if aspect_ratio in ("16:9", "9:16", "1:1", "4:3", "3:4") else "9:16"}
    if reference and reference.exists():
        body["image"] = base64.b64encode(reference.read_bytes()).decode()
        body["image_reference"] = "subject"
    task = _call("POST", "/v1/images/generations", body)
    done = _poll(f"/v1/images/generations/{task['task_id']}")
    return _download(done["task_result"]["images"][0]["url"], out)
