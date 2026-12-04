"""End-to-end test of all five steps on synthetic footage, offline (heuristic mode).

Run: AVE_LLM=mock python -m pytest -q tests
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

os.environ.setdefault("AVE_LLM", "mock")


def _ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ave")
    os.environ["AVE_DATA_DIR"] = str(tmp / "data")
    os.environ["AVE_MAX_ITERATIONS"] = "1"
    # raw: 3 visually different 6s parts at 1280x720, audio with a silent middle part
    parts = []
    for i, src in enumerate(["testsrc2", "mandelbrot", "smptehdbars"]):
        p = tmp / f"p{i}.mp4"
        audio = "anullsrc=r=48000:cl=stereo" if i == 1 else f"sine=f={300 + i * 200}:r=48000"
        _ff("-f", "lavfi", "-i", f"{src}=s=1280x720:r=30", "-f", "lavfi", "-i", audio, "-t", "6",
            "-c:v", "libx264", "-crf", "20", "-c:a", "aac", "-ar", "48000", "-ac", "2", str(p))
        parts.append(p)
    lst = tmp / "l.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    raw = tmp / "raw.mp4"
    _ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(raw))
    ref = tmp / "ref.mp4"
    _ff("-f", "lavfi", "-i", "testsrc=s=720x1280:r=30:d=1.5", "-f", "lavfi", "-i", "smptebars=s=720x1280:r=30:d=1.5",
        "-f", "lavfi", "-i", "rgbtestsrc=s=720x1280:r=30:d=1.5", "-f", "lavfi", "-i", "sine=f=800:d=4.5",
        "-filter_complex", "[0][1][2]concat=n=3:v=1[v]", "-map", "[v]", "-map", "3:a", "-c:v", "libx264", "-c:a", "aac",
        str(ref))
    return raw, ref


def test_pipeline(env):
    raw, ref = env
    import importlib

    from app import config
    importlib.reload(config)
    from app.pipeline import orchestrator
    from app import media

    pid = "20261203-000000-test01"
    d = orchestrator.pdir(pid)
    (d / "inputs").mkdir(parents=True)
    shutil.copy(raw, d / "inputs" / "raw_0.mp4")
    shutil.copy(ref, d / "inputs" / "ref_0.mp4")
    orchestrator.save(pid, {"id": pid, "status": "queued", "stage": "queued", "raw_files": ["raw_0.mp4"],
                            "reference_files": ["ref_0.mp4"], "reference_links": [], "iterations": [], "events": [],
                            "brief_text": "10 second quirky reel, hook by the 2nd second. CTA: Try it free"})
    orchestrator._safe(orchestrator._run, pid)
    p = orchestrator.load(pid)
    assert p["status"] == "review", p.get("trace")  # waits for the user after every version
    assert len(p["iterations"]) == 1

    # Step 1: analysis detected the 3 parts and the reference's fast cuts
    a = json.loads((d / "analysis.json").read_text())
    assert len(a["raw"][0]["shots"]) >= 3
    assert len(a["references"][0]["shots"]) == 3
    assert a["brief"]["target_duration"] == 10 and a["brief"]["hook_deadline_s"] == 2

    # Step 3 + guardrails: output exists, right length, no upscale, fps preserved
    out = media.probe(d / "output.mp4")
    assert abs(out.duration - 10) < 1.0
    assert out.height == 1440 and out.width == 810  # 720p crop upscaled x2 (cap) toward 1080x1920 (D7)
    assert out.fps == 30 and out.has_audio
    assert out.orientation == "portrait"

    # Step 4: every iteration was evaluated and the guardrails hold
    ev = json.loads((d / f"iter_{p['best_iteration']:02d}" / "eval.json").read_text())
    assert ev["guardrails_passed"], [c for c in ev["checks"] if not c["passed"]]

    # music bed + sound effects are always there now
    ev_checks = {c["name"]: c for c in ev["checks"]}
    assert ev_checks["music_present"]["passed"], ev_checks["music_present"]
    assert ev_checks["color_fidelity"]["passed"], ev_checks["color_fidelity"]

    # user asks for an improved version (with notes + chosen suggestions), then approves it
    orchestrator._safe(orchestrator._revise, pid, "make the captions more fun and the music louder", 4, 1, [])
    p = orchestrator.load(pid)
    assert p["status"] == "review" and len(p["iterations"]) == 2, p.get("trace")
    s2 = json.loads((d / "iter_02" / "script.json").read_text())
    s1 = json.loads((d / "iter_01" / "script.json").read_text())
    assert s2["music_volume_db"] > s1["music_volume_db"] or config.llm_enabled()
    orchestrator.approve(pid, 2)
    import time
    for _ in range(120):
        if json.loads(config.PLAYBOOK_PATH.read_text()).get("stats", {}).get("projects") if config.PLAYBOOK_PATH.exists() else False:
            break
        time.sleep(0.5)
    assert orchestrator.load(pid)["status"] == "approved"

    # Step 5: the coach updated the playbook
    pb = json.loads(config.PLAYBOOK_PATH.read_text())
    assert pb["version"] >= 2 and pb["stats"]["projects"] == 1

    # silent middle part never used (heuristic director; the AI director may use silent B-roll on purpose)
    for it in ([] if config.llm_enabled() else p["iterations"]):
        s = json.loads((d / f"iter_{it['n']:02d}" / "script.json").read_text())
        for seg in s["segments"]:
            assert not (6.5 < seg["src_start"] < 11.5 and 6.5 < seg["src_end"] < 11.5), seg
