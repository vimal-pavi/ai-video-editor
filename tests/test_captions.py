"""Captions and headlines are drawn without libass and actually appear in the final video, for every preset.

Run: AVE_LLM=mock python -m pytest -q tests/test_captions.py
"""
from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

os.environ.setdefault("AVE_LLM", "mock")
os.environ.setdefault("AVE_WHISPER_DOWNLOAD_TIMEOUT", "20")

WORDS = "this is how we edit videos with captions that pop on every single word".split()


def _frame(path, t, w, h) -> np.ndarray:
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.uint8).reshape(h, w, 3).astype(np.int16)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cap")
    raw = tmp / "raw.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=720x1280:r=30:d=8", "-f", "lavfi",
                    "-i", "sine=f=440:r=48000:d=8", "-c:v", "libx264", "-c:a", "aac", "-ac", "2", str(raw)], check=True)
    from app.models import WordTiming
    from app.pipeline import analysis

    b = analysis.run_analysis([raw], [], "8 second reel with bold captions", tmp)
    b.raw[0].audio.words = [WordTiming(word=w, start=0.4 + i * 0.45, end=0.4 + i * 0.45 + 0.4) for i, w in enumerate(WORDS)]
    return b, tmp


@pytest.mark.parametrize("preset", ["bold_pop", "karaoke_highlight", "clean_minimal", "beauty_soft", "edu_boxed"])
def test_captions_visible(bundle, preset):
    b, tmp = bundle
    from app.models import Segment
    from app.pipeline import director, renderer

    s = director.heuristic_script(b)
    s = s.model_copy(update={
        "burn_captions": True, "music_source": "none", "progress_bar": False, "cta_card": "",
        "captions": s.captions.model_copy(update={"preset": preset, "position": "lower_third", "emphasis_words": [],
                                                  "vibe": "clean", "animations": ["fade_rise"]}),
        "segments": [Segment(id="s1", source="raw:0", src_start=0, src_end=6, on_screen_text="STOP SCROLLING",
                             text_position="top", text_animation="pop_bounce", text_highlight=["STOP"])],
    })
    plain = s.model_copy(update={"burn_captions": False,
                                 "segments": [s.segments[0].model_copy(update={"on_screen_text": ""})]})
    r = renderer.render(s, b, tmp / preset)
    r0 = renderer.render(plain, b, tmp / f"{preset}_plain")
    assert abs(r.duration - 6) < 0.2 and r.width == r0.width
    w, h = r.width, r.height
    for t in (1.0, 3.3):
        a, z = _frame(r.path, t, w, h), _frame(r0.path, t, w, h)
        diff = np.abs(a - z).max(axis=2) > 40
        lower = diff[int(h * 0.55):int(h * 0.85)].mean()   # caption band
        top = diff[int(h * 0.10):int(h * 0.30)].mean()     # headline band
        assert lower > 0.004, f"{preset}: captions not visible at {t}s ({lower:.4f})"
        assert top > 0.004, f"{preset}: headline not visible at {t}s ({top:.4f})"
    # nothing is drawn after the last segment ends and no frames went missing
    assert abs(r.duration - r0.duration) < 0.05
