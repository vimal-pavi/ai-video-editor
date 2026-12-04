"""Learnings from the Scalio reference edit + the 'my notes were ignored' bug.

* the payoff moment ("this is my best book" + hug, at the END of the raw clip) is found and closes the story
* end card (blurred last frame + brand + CTA) is appended, music swells over it
* pointer callouts and pill captions render
* the user's notes are the first thing the Claude director reads, and every note must be acted on
Run: AVE_LLM=mock python -m pytest -q tests/test_story_and_notes.py
"""
from __future__ import annotations

import json
import os
import subprocess

import pytest

os.environ.setdefault("AVE_LLM", "mock")
os.environ.setdefault("AVE_WHISPER_DOWNLOAD_TIMEOUT", "20")

# 40 s raw clip: chatter, product details, and the payoff line at the very end
LINES = [(0.5, "this is me and this is my cousin Mira"), (4.0, "um so we got this book"),
         (8.0, "this page has my grandfather in it"), (12.0, "and here is the dog"), (16.0, "we read it every night"),
         (20.0, "my mom ordered it online"), (24.0, "it came in a big box"), (28.0, "the pictures look like us"),
         (32.0, "and the end has a surprise"), (36.5, "this is my best book")]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("story")
    raw = tmp / "raw.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=720x1280:r=30:d=40",
                    "-f", "lavfi", "-i", "sine=f=300:r=48000:d=40", "-c:v", "libx264", "-c:a", "aac", "-ac", "2",
                    str(raw)], check=True)
    from app.models import WordTiming
    from app.pipeline import analysis

    b = analysis.run_analysis([raw], [], "18 second testimonial reel for our personalised storybook. "
                                         "End with: Create yours at talesberry.com", tmp)
    words = []
    for t0, line in LINES:
        for i, w in enumerate(line.split()):
            words.append(WordTiming(word=w, start=t0 + i * 0.35, end=t0 + i * 0.35 + 0.3))
    b.raw[0].audio.words = words
    b.raw[0].moments = analysis.heuristic_moments(b.raw[0])
    return b, tmp


def test_payoff_found_in_analysis(bundle):
    b, _ = bundle
    pay = [m for m in b.raw[0].moments if m.kind == "payoff"]
    assert pay and max(pay, key=lambda m: m.score).start > 35, b.raw[0].moments


def test_payoff_closes_the_story_and_end_card(bundle):
    b, tmp = bundle
    from app.pipeline import director, evals, renderer

    s = director.write_script(b)
    assert s.captions.vibe == "ugc" and s.captions.preset == "pill_clean"
    assert s.end_card.title == "Talesberry" and "talesberry.com" in s.end_card.subtitle
    last = s.segments[-1]
    assert last.src_start <= 36.6 and last.src_end >= 38.0, (last, [g.model_dump() for g in s.segments])
    r = renderer.render(s, b, tmp / "v1")
    assert any(t["segment"] == "end_card" for t in r.timeline)
    assert abs(r.duration - 18) < 18 * 0.12, r.duration
    names = {c.name: c for c in evals.story_graders(r, s, b)}
    assert names["key_moments_included"].passed, names["key_moments_included"].detail
    assert names["ends_on_payoff"].passed
    assert r.music_credit["mix"]["outro_swell_at"] is not None


def test_safety_net_restores_a_dropped_payoff(bundle):
    b, _ = bundle
    from app.models import EditScript, Segment
    from app.pipeline import director

    s = EditScript(target_duration=18, segments=[Segment(id=f"s{i}", source="raw:0", src_start=t0, src_end=t0 + 3)
                                                 for i, t0 in enumerate((0.5, 8.0, 16.0, 28.0, 32.0, 20.0))])
    s = director.sanitize(s, b)
    assert s.segments[-1].id == "payoff" and s.segments[-1].src_start >= 36
    total = sum(g.src_end - g.src_start for g in s.segments)
    assert total <= 18 * 1.05 + 0.01


def test_callouts_and_pill_captions_render(bundle):
    b, tmp = bundle
    import numpy as np

    from app.models import Segment
    from app.pipeline import director, renderer

    s = director.heuristic_script(b)
    base = {"end_card": s.end_card.model_copy(update={"title": "", "subtitle": ""}), "music_source": "none"}
    seg = Segment(id="a", source="raw:0", src_start=0.4, src_end=4.0)
    with_c = s.model_copy(update={**base, "segments": [seg.model_copy(update={"callout": "Personalized Storybook",
                                                                               "callout_x": 0.5, "callout_y": 0.4})]})
    no_c = s.model_copy(update={**base, "burn_captions": False, "segments": [seg]})
    r1, r0 = renderer.render(with_c, b, tmp / "c1"), renderer.render(no_c, b, tmp / "c0")

    def frame(p, t):
        out = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(p), "-frames:v", "1", "-f", "rawvideo",
                              "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(out, np.uint8).reshape(r1.height, r1.width).astype(int)

    d = np.abs(frame(r1.path, 2.0) - frame(r0.path, 2.0)) > 40
    h = r1.height
    assert d[int(h * 0.05):int(h * 0.45)].mean() > 0.003, "callout not visible"
    assert d[int(h * 0.55):int(h * 0.9)].mean() > 0.003, "captions not visible"


def test_notes_come_first_and_are_tracked(bundle, monkeypatch):
    """With Claude enabled, the notes are the first thing in the prompt and repeated at the end."""
    b, _ = bundle
    from app import config, llm
    from app.models import EditScript, FeedbackChange
    from app.pipeline import director

    seen = {}

    def fake_structured(system, prompt, schema, **kw):
        seen["prompt"] = prompt
        s = director.heuristic_script(b)
        s.feedback_applied = [FeedbackChange(note="start with the hug", change="moved payoff s9 to the opening")]
        return s

    monkeypatch.setattr(config, "llm_enabled", lambda: True)
    monkeypatch.setattr(llm, "structured", fake_structured)
    prev = director.heuristic_script(b)
    s = director.write_script(b, previous=prev, user_feedback=["make captions bigger",
                                                               "start with the hug. Also remove the progress bar"])
    p = seen["prompt"]
    assert p.startswith("=== THE CLIENT'S NOTES"), p[:200]
    assert p.index("start with the hug") < p.index("Project context")
    assert p.rstrip().endswith("remove the progress bar")
    assert "make captions bigger" in p.split("Project context")[0]  # earlier notes kept as context
    assert director.last_mode()["mode"] == "claude"

    from app.pipeline import evals
    chk = evals.notes_graders(s, ["start with the hug. Also remove the progress bar"])[0]
    assert not chk.passed and "remove the progress bar" in chk.detail  # the unhandled note is flagged
    s.feedback_applied.append(FeedbackChange(note="remove the progress bar", change="progress_bar set to false"))
    assert evals.notes_graders(s, ["start with the hug. Also remove the progress bar"])[0].passed


def test_offline_director_is_honest_about_notes(bundle):
    b, _ = bundle
    from app.pipeline import director, evals

    s = director.write_script(b, previous=director.heuristic_script(b),
                              user_feedback=["music louder. start with the girl hugging the book"])
    assert director.last_mode()["mode"] == "heuristic"
    fa = {f.note: f.change for f in s.feedback_applied}
    assert "louder" in fa["music louder"]
    assert fa["start with the girl hugging the book"].startswith("not understood")
    chk = evals.notes_graders(s, ["music louder. start with the girl hugging the book"])[0]
    assert not chk.passed
