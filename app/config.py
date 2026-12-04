"""Runtime configuration. Everything is overridable with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env (created by the setup script; never committed)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")
# Hugging Face's newer "Xet" transfer can stall forever on some networks; the classic HTTP download is reliable.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
WHISPER_DOWNLOAD_TIMEOUT = int(os.getenv("AVE_WHISPER_DOWNLOAD_TIMEOUT", "900"))  # seconds
DATA_DIR = Path(os.getenv("AVE_DATA_DIR", ROOT / "data"))
PROJECTS_DIR = DATA_DIR / "projects"
PLAYBOOK_PATH = DATA_DIR / "playbook.json"

MAX_UPLOAD_BYTES = int(os.getenv("AVE_MAX_UPLOAD_BYTES", str(1024**3)))  # 1 GB per file

# LLM ("brain" of every agent). Set AVE_LLM=mock to run the whole pipeline offline with heuristics.
LLM_MODEL = os.getenv("AVE_LLM_MODEL", "claude-opus-5-5")
LLM_EFFORT = os.getenv("AVE_LLM_EFFORT", "high")


def llm_enabled() -> bool:
    if os.getenv("AVE_LLM", "").lower() == "mock":
        return False
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


# Quality loop (Step 4)
PASS_THRESHOLD = float(os.getenv("AVE_PASS_THRESHOLD", "90"))
# Iterations per round. 1 = the user reviews every version and decides whether to make an improved one.
MAX_ITERATIONS = int(os.getenv("AVE_MAX_ITERATIONS", "1"))

# Analysis sampling
SAMPLE_FPS = float(os.getenv("AVE_SAMPLE_FPS", "4"))
MAX_KEYFRAMES_PER_VIDEO = int(os.getenv("AVE_MAX_KEYFRAMES", "24"))

# Rendering
RENDER_CRF = int(os.getenv("AVE_RENDER_CRF", "16"))  # visually lossless-ish: guardrail "quality never drops"
RENDER_PRESET = os.getenv("AVE_RENDER_PRESET", "medium")
CAPTION_FONT = os.getenv("AVE_CAPTION_FONT", "Inter")
# Upscaling to the platform's standard size is allowed (decision D7), but capped so detail never falls apart.
ALLOW_UPSCALE = os.getenv("AVE_ALLOW_UPSCALE", "1") == "1"
MAX_UPSCALE = float(os.getenv("AVE_MAX_UPSCALE", "2.0"))

for d in (DATA_DIR, PROJECTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
