"""Runs the 5 steps for a project and persists every artifact (the run log the coach learns from)."""
from __future__ import annotations

import json
import logging
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import config, providers
from ..models import AnalysisBundle, EditScript, EvalReport
from . import analysis, director, evals, learning, renderer

log = logging.getLogger("ave.orchestrator")
_pool = ThreadPoolExecutor(max_workers=2)
_locks: dict[str, threading.Lock] = {}


# ----------------------------------------------------------------------------------- persistence
def pdir(pid: str) -> Path:
    return config.PROJECTS_DIR / pid


def load(pid: str) -> dict:
    return json.loads((pdir(pid) / "project.json").read_text())


def save(pid: str, data: dict) -> None:
    f = pdir(pid) / "project.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(f)


def update(pid: str, **kw) -> dict:
    lock = _locks.setdefault(pid, threading.Lock())
    with lock:
        d = load(pid)
        d.update(kw)
        d["updated_at"] = time.time()
        save(pid, d)
        return d


def log_event(pid: str, msg: str) -> None:
    lock = _locks.setdefault(pid, threading.Lock())
    with lock:
        d = load(pid)
        d.setdefault("events", []).append({"t": time.time(), "msg": msg})
        d["message"] = msg
        save(pid, d)
    log.info("[%s] %s", pid, msg)


# ----------------------------------------------------------------------------------- pipeline
def start(pid: str) -> None:
    _pool.submit(_safe, _run, pid)


def start_revision(pid: str, feedback: str, rating: int | None) -> None:
    _pool.submit(_safe, _revise, pid, feedback, rating)


def _safe(fn, pid, *a):
    try:
        fn(pid, *a)
    except Exception as e:
        log.exception("project %s failed", pid)
        update(pid, status="failed", error=f"{e}", trace=traceback.format_exc()[-4000:])


def _run(pid: str) -> None:
    d = load(pid)
    work = pdir(pid)
    update(pid, status="running", stage="analysis")
    raw_paths = [work / "inputs" / f for f in d["raw_files"]]
    refs: list[tuple[Path, str]] = [(work / "inputs" / f, f) for f in d.get("reference_files", [])]
    for url in d.get("reference_links", []):
        log_event(pid, f"Downloading reference {url}")
        try:
            refs.append((providers.fetch_reference(url, work / "inputs"), url))
        except Exception as e:
            log_event(pid, f"Could not use link {url}: {e}")
            d2 = load(pid)
            update(pid, link_errors=d2.get("link_errors", []) + [
                {"url": url, "error": str(e)[:300],
                 "action": "We couldn't download this link (Instagram often blocks it). Please upload the video "
                           "file instead; we continued with your other references."}])
    bundle = analysis.run_analysis(raw_paths, refs, d["brief_text"], work, progress=lambda m: log_event(pid, m))
    (work / "analysis.json").write_text(bundle.model_dump_json(indent=2))
    update(pid, analysis_summary={
        "raw": [{"file": v.source, "summary": v.summary, "duration": v.tech.duration,
                 "resolution": f"{v.tech.width}x{v.tech.height}", "fps": v.tech.fps, "shots": len(v.shots)}
                for v in bundle.raw],
        "references": [{"source": v.source, "summary": v.summary, "duration": v.tech.duration,
                        "cuts_per_minute": v.style.cuts_per_minute} for v in bundle.references],
        "brief": bundle.brief.model_dump(), "gaps": bundle.gaps.model_dump()})
    _iterate(pid, bundle, previous=None, user_feedback=None)
    _learn(pid)


def _iterate(pid: str, bundle: AnalysisBundle, previous: EditScript | None, user_feedback: list[str] | None,
             start_report: EvalReport | None = None) -> None:
    work = pdir(pid)
    d = load(pid)
    history = d.get("iterations", [])
    report = start_report
    best = None
    for k in range(config.MAX_ITERATIONS):
        n = len(history) + 1
        update(pid, stage="directing")
        log_event(pid, f"Iteration {n}: director writing {'revised ' if previous else ''}script")
        caps = renderer.capabilities(user_music=_music(work) is not None)
        script = director.write_script(bundle, previous=previous, report=report, user_feedback=user_feedback,
                                       capabilities=caps)
        if previous is not None and k > 0 and script.model_dump(exclude={"version", "director_notes"}) == \
                previous.model_dump(exclude={"version", "director_notes"}):
            log_event(pid, "Director has no further changes to make; stopping iterations")
            break
        it_dir = work / f"iter_{n:02d}"
        it_dir.mkdir(exist_ok=True)
        (it_dir / "script.json").write_text(script.model_dump_json(indent=2))
        update(pid, stage="rendering")
        log_event(pid, f"Iteration {n}: rendering {len(script.segments)} segments")
        result = renderer.render(script, bundle, it_dir, music=_music(work))
        update(pid, stage="evaluating")
        log_event(pid, f"Iteration {n}: running guardrails and graders")
        report = evals.evaluate(n, result, script, bundle, it_dir, caps)
        (it_dir / "eval.json").write_text(report.model_dump_json(indent=2))
        entry = {"n": n, "score": report.overall, "guardrails_passed": report.guardrails_passed,
                 "summary": report.summary, "video": str(result.path.relative_to(work)),
                 "duration": result.duration, "size": f"{result.width}x{result.height}", "fps": result.fps,
                 "warnings": result.warnings, "feedback_round": len(user_feedback or []),
                 "music_credit": result.music_credit}
        history.append(entry)
        update(pid, iterations=history)
        log_event(pid, f"Iteration {n}: score {report.overall:.1f} ({report.summary})")
        if best is None or report.overall > best["score"]:
            best = entry
        if report.guardrails_passed and report.overall >= config.PASS_THRESHOLD:
            break
        previous = script
    passed = best["score"] >= config.PASS_THRESHOLD and best["guardrails_passed"]
    shutil.copy(work / best["video"], work / "output.mp4")
    update(pid, status="ready", stage="done", best_iteration=best["n"], score=best["score"], passed=passed,
           message=("Ready" if passed else
                    f"Best attempt scored {best['score']:.0f} (< {config.PASS_THRESHOLD:.0f}) after "
                    f"{config.MAX_ITERATIONS} iterations; shown with the remaining issues listed."))


def _revise(pid: str, feedback: str, rating: int | None) -> None:
    work = pdir(pid)
    d = load(pid)
    fb = d.get("user_feedback", []) + [feedback]
    ratings = d.get("ratings", []) + ([rating] if rating is not None else [])
    update(pid, status="running", stage="directing", user_feedback=fb, ratings=ratings)
    bundle = AnalysisBundle.model_validate_json((work / "analysis.json").read_text())
    best_n = d["best_iteration"]
    prev = EditScript.model_validate_json((work / f"iter_{best_n:02d}" / "script.json").read_text())
    rep = EvalReport.model_validate_json((work / f"iter_{best_n:02d}" / "eval.json").read_text())
    _iterate(pid, bundle, previous=prev, user_feedback=fb, start_report=rep)
    _learn(pid)


def rate(pid: str, rating: int) -> None:
    d = load(pid)
    update(pid, ratings=d.get("ratings", []) + [rating])
    _pool.submit(_safe, _learn, pid)


def _music(work: Path) -> Path | None:
    m = list((work / "inputs").glob("music.*"))
    return m[0] if m else None


def _learn(pid: str) -> None:
    work = pdir(pid)
    d = load(pid)
    reports = []
    scripts = []
    for it in d.get("iterations", []):
        it_dir = work / f"iter_{it['n']:02d}"
        reports.append(json.loads((it_dir / "eval.json").read_text()))
        s = json.loads((it_dir / "script.json").read_text())
        s.pop("beats", None)
        scripts.append(s)
    run_log = {"brief": (d.get("analysis_summary") or {}).get("brief"), "gaps": (d.get("analysis_summary") or {}).get("gaps"),
               "eval_reports": reports, "scripts": scripts, "user_feedback": d.get("user_feedback", []),
               "user_rating": (d.get("ratings") or [None])[-1]}
    lessons = learning.learn_from_project(pid, run_log)
    log_event(pid, f"Coach added {len(lessons)} lesson(s) to the playbook")
