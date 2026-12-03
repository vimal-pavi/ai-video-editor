"""STEP 5 — self-improvement ("the coach").

After every project (and after every piece of user feedback) a coach agent reviews the full run log:
brief, script versions, eval reports per iteration, which fixes worked, iterations needed, and what the
user said. It writes *lessons* into a versioned playbook. Every agent (analysis, director, grader,
renderer) gets the lessons that apply to it injected into its prompt on the next project, so the
system behaves like an editor who has learnt the client's taste after a few projects.

Lessons carry confidence and a confirmation count; repeated confirmations raise confidence, the coach
can retire lessons that proved wrong, and the playbook keeps history for audit/rollback.
Numeric parameters are also tuned from outcomes (see `tuned_params`).
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import Counter

from .. import config, llm
from ..models import CoachOutput, Lesson

log = logging.getLogger("ave.learning")
_lock = threading.Lock()

SEED_LESSONS = [
    Lesson(id="seed-hook", applies_to="director", confidence=0.9,
           lesson="For ads/reels, open on the most visually striking or curiosity-creating moment; never open on a "
                  "greeting, logo or slow establishing shot. The hook must land before the brief's hook deadline."),
    Lesson(id="seed-pace", applies_to="director", confidence=0.8,
           lesson="Short-form segments should rarely exceed 3s; use punch-in zooms (1.1-1.3) to create cuts inside "
                  "long talking-head takes instead of jump-cutting at the same framing."),
    Lesson(id="seed-quality", applies_to="renderer", confidence=0.9,
           lesson="Never upscale beyond the source's resolution or exceed source fps; punch-ins above 1.35x on 1080p "
                  "footage visibly soften the image."),
    Lesson(id="seed-grader", applies_to="grader", confidence=0.8,
           lesson="Judge the hook only from what is visible/audible in the first frames; do not give credit for "
                  "intent described in the script."),
]


def _load() -> dict:
    if config.PLAYBOOK_PATH.exists():
        return json.loads(config.PLAYBOOK_PATH.read_text())
    return {"version": 1, "lessons": [l.model_dump() for l in SEED_LESSONS], "history": [], "stats": {}}


def _save(pb: dict) -> None:
    tmp = config.PLAYBOOK_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(pb, indent=2))
    tmp.replace(config.PLAYBOOK_PATH)


def get_playbook() -> dict:
    with _lock:
        return _load()


def playbook_text(agent: str, limit: int = 25) -> str:
    pb = get_playbook()
    ls = [Lesson(**l) for l in pb["lessons"] if l["applies_to"] in (agent, "all")]
    ls.sort(key=lambda l: (l.confidence, l.times_confirmed), reverse=True)
    if not ls:
        return "(none yet)"
    return "\n".join(f"- [{l.confidence:.1f}] {l.lesson}" for l in ls[:limit])


def tuned_params() -> dict:
    """Parameters learnt from outcomes, e.g. which caption preset users accept most per platform."""
    return get_playbook().get("stats", {}).get("params", {})


COACH_SYSTEM = """You are the head of quality at an AI video editing studio. You review one finished project's
full log and update the studio playbook so the NEXT project is better from the first attempt.
Write lessons that are general, actionable and specific to one agent (analysis, director, grader, renderer).
Prefer lessons that would have avoided an iteration or a user complaint. Do not restate lessons that already
exist; instead return their id in `retire_lesson_ids` only if this project shows they are wrong.
Weight explicit user feedback above automated grader opinions."""


def learn_from_project(project_id: str, run_log: dict) -> list[Lesson]:
    """Called after delivery and after each user feedback. Returns the lessons added."""
    with _lock:
        pb = _load()
        _update_stats(pb, run_log)
        new: list[Lesson] = []
        retire: list[str] = []
        if config.llm_enabled():
            try:
                existing = "\n".join(f"{l['id']}: ({l['applies_to']}) {l['lesson']}" for l in pb["lessons"])
                out = llm.structured(COACH_SYSTEM, f"Existing playbook:\n{existing}\n\nProject log:\n"
                                                   f"{json.dumps(run_log, default=str)[:150000]}",
                                     CoachOutput, effort="high")
                new, retire = out.lessons, out.retire_lesson_ids
            except Exception as e:  # never let learning break delivery
                log.warning("coach failed: %s", e)
        if not new:
            new = _heuristic_lessons(run_log)
        for l in new:
            l.id = l.id or f"L{uuid.uuid4().hex[:8]}"
            l.created_from = project_id
            dup = next((x for x in pb["lessons"] if x["lesson"].strip().lower() == l.lesson.strip().lower()), None)
            if dup:
                dup["times_confirmed"] += 1
                dup["confidence"] = min(1.0, dup["confidence"] + 0.1)
            else:
                pb["lessons"].append(l.model_dump())
        if retire:
            pb["lessons"] = [x for x in pb["lessons"] if x["id"] not in set(retire) or x["id"].startswith("seed-")]
        pb["history"].append({"version": pb["version"], "at": time.time(), "project": project_id,
                              "added": [l.id for l in new], "retired": retire})
        pb["version"] += 1
        _save(pb)
        return new


def _heuristic_lessons(run_log: dict) -> list[Lesson]:
    out = []
    reports = run_log.get("eval_reports", [])
    if len(reports) > 1:
        first_fail = [c for c in reports[0].get("checks", []) if not c.get("passed")]
        for c in first_fail[:3]:
            agent = "renderer" if c.get("kind") == "guardrail" else "director"
            out.append(Lesson(applies_to=agent, confidence=0.4,
                              lesson=f"Check '{c['name']}' failed on the first attempt in a past project: {c.get('fix') or c.get('detail')}",
                              evidence=c.get("detail", "")))
    fb = run_log.get("user_feedback") or []
    for f in fb[-2:]:
        out.append(Lesson(applies_to="director", confidence=0.6, lesson=f"A user asked for revision: \"{f}\". "
                                                                        "Anticipate this kind of request.",
                          evidence="user feedback"))
    return out


def _update_stats(pb: dict, run_log: dict) -> None:
    st = pb.setdefault("stats", {})
    st["projects"] = st.get("projects", 0) + 1
    reports = run_log.get("eval_reports", [])
    if reports:
        st.setdefault("iterations_to_pass", []).append(len(reports))
        st.setdefault("first_score", []).append(reports[0].get("overall"))
        st.setdefault("final_score", []).append(reports[-1].get("overall"))
        fails = Counter(c["name"] for r in reports for c in r.get("checks", []) if not c.get("passed"))
        agg = Counter(st.get("failure_counts", {}))
        agg.update(fails)
        st["failure_counts"] = dict(agg)
    if run_log.get("user_rating") is not None:
        st.setdefault("ratings", []).append(run_log["user_rating"])
