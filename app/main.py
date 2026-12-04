"""HTTP API + static web page."""
from __future__ import annotations

import logging
import re
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config, media
from .pipeline import learning, orchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
app = FastAPI(title="AI Video Editor")
_FFMPEG_PROBLEMS = media.ffmpeg_problems()
if _FFMPEG_PROBLEMS:
    logging.getLogger("ave").error("ffmpeg is not usable: %s", "; ".join(_FFMPEG_PROBLEMS))
WEB = config.ROOT / "web"

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)[:80]
    return stem or "file"


async def _store(upload: UploadFile, dest: Path, allowed: set[str]) -> str:
    ext = Path(upload.filename or "").suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type {ext or '(none)'} for {upload.filename}")
    size = 0
    with dest.open("wb") as f:
        while chunk := await upload.read(8 * 1024 * 1024):
            size += len(chunk)
            if size > config.MAX_UPLOAD_BYTES:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"{upload.filename} is larger than {config.MAX_UPLOAD_BYTES // 1024**2} MB")
            f.write(chunk)
    return dest.name


@app.post("/api/projects")
async def create_project(
    brief: str = Form(""),
    reference_links: str = Form(""),
    raw: list[UploadFile] = File(...),
    references: list[UploadFile] | None = File(None),
    music: UploadFile | None = File(None),
    logo: UploadFile | None = File(None),
):
    if not raw:
        raise HTTPException(400, "Upload at least one raw footage file")
    pid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    inputs = orchestrator.pdir(pid) / "inputs"
    inputs.mkdir(parents=True)
    raw_files = [await _store(u, inputs / f"raw_{i}_{_safe_name(u.filename)}", VIDEO_EXT) for i, u in enumerate(raw)]
    ref_files = [await _store(u, inputs / f"ref_{i}_{_safe_name(u.filename)}", VIDEO_EXT)
                 for i, u in enumerate(references or []) if u.filename]
    if music and music.filename:
        await _store(music, inputs / f"music{Path(music.filename).suffix.lower()}", AUDIO_EXT)
    if logo and logo.filename:
        await _store(logo, inputs / f"logo{Path(logo.filename).suffix.lower()}", IMAGE_EXT)
    links = [l.strip() for l in re.split(r"[\s,]+", reference_links) if l.strip().startswith("http")]
    orchestrator.save(pid, {"id": pid, "created_at": time.time(), "status": "queued", "stage": "queued",
                            "message": "Queued", "brief_text": brief.strip(), "raw_files": raw_files,
                            "reference_files": ref_files, "reference_links": links, "iterations": [], "events": []})
    orchestrator.start(pid)
    return {"id": pid}


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    try:
        d = orchestrator.load(_check(pid))
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    d.pop("trace", None)
    return d


@app.get("/api/projects/{pid}/iterations/{n}/eval")
def get_eval(pid: str, n: int):
    f = orchestrator.pdir(_check(pid)) / f"iter_{n:02d}" / "eval.json"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="application/json")


@app.get("/api/projects/{pid}/iterations/{n}/script")
def get_script(pid: str, n: int):
    f = orchestrator.pdir(_check(pid)) / f"iter_{n:02d}" / "script.json"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="application/json")


@app.get("/api/projects/{pid}/video")
def get_video(pid: str, iteration: int | None = None):
    base = orchestrator.pdir(_check(pid))
    f = base / f"iter_{iteration:02d}" / "final.mp4" if iteration else base / "output.mp4"
    if not f.exists():
        raise HTTPException(404, "video not ready")
    return FileResponse(f, media_type="video/mp4", filename=f"{pid}.mp4")


@app.post("/api/projects/{pid}/feedback")
def feedback(pid: str, text: str = Form(""), rating: int | None = Form(None), improve: bool = Form(False),
             base_iteration: int | None = Form(None), suggestions: str | None = Form(None)):
    """Improve the video (with the user's notes and/or the grader suggestions they ticked), or just rate it."""
    d = orchestrator.load(_check(pid))
    if d["status"] == "running":
        raise HTTPException(409, "project is still processing")
    if rating is not None and not 1 <= rating <= 5:
        raise HTTPException(400, "rating must be 1-5")
    picked = None if suggestions is None else [x for x in suggestions.split(",") if x]
    if text.strip() or improve:
        orchestrator.start_revision(pid, text.strip(), rating, base_iteration, picked)
        return {"ok": True, "revising": True}
    if rating is not None:
        orchestrator.rate(pid, rating)
    return {"ok": True, "revising": False}


@app.post("/api/projects/{pid}/approve")
def approve(pid: str, iteration: int | None = Form(None), rating: int | None = Form(None)):
    d = orchestrator.load(_check(pid))
    if rating is not None and 1 <= rating <= 5:
        orchestrator.update(pid, ratings=d.get("ratings", []) + [rating])
    if d["status"] == "running":
        raise HTTPException(409, "project is still processing")
    try:
        return orchestrator.approve(pid, iteration)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/playbook")
def playbook():
    return learning.get_playbook()


@app.get("/api/health")
def health():
    return {"ok": not _FFMPEG_PROBLEMS, "llm": config.llm_enabled(),
            "model": config.LLM_MODEL if config.llm_enabled() else "heuristic", "ffmpeg_problems": _FFMPEG_PROBLEMS}


def _check(pid: str) -> str:
    if not re.fullmatch(r"[0-9a-f-]{10,40}", pid):
        raise HTTPException(400, "bad id")
    return pid


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
