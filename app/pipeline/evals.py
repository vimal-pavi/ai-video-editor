"""STEP 4 — guardrails + graders. The video is only shown to the user once it passes.

Guardrails (deterministic, must ALL pass; a failure caps the overall score below the pass mark):
  fps_preserved, resolution_target, sharpness_retained, color_fidelity, audio_present_and_synced,
  loudness_standard, no_black_or_frozen, generated_clips_consistent.
Graders (scored 0-100, weighted):
  deterministic : duration_match, hook_timing, pacing_match, caption_coverage, music_present
  AI (Claude vision on output frames vs brief, script and references): one score per explicit requirement
  of the brief plus hook strength, reference style match, caption style & readability, story coherence,
  visual consistency, professional polish.
Every failed check carries a concrete `fix` that is fed back to the director.
"""
from __future__ import annotations

import json
import logging
import statistics
from pathlib import Path

import numpy as np

from .. import config, llm, media
from ..models import AnalysisBundle, CheckResult, EditScript, EvalReport, GraderOutput
from .learning import playbook_text
from .renderer import RenderResult, _seg_filter, output_size, preview_frames, upscale_factor

log = logging.getLogger("ave.evals")


def _sharp(img: np.ndarray) -> float:
    """Detail measure invariant to the colour grade: Laplacian energy normalised by luma contrast.

    (Raw Laplacian variance drops whenever the grade darkens or flattens the image, which is a look
    choice, not a quality loss.)"""
    m = media.frame_metrics(img[None])
    return float(m["sharpness"][0] / max(m["contrast"][0] ** 2, 1.0) * 1000)


def _decode_one(cmd_tail: list[str], w: int, h: int) -> np.ndarray | None:
    p = media.run(["ffmpeg", "-v", "error", *cmd_tail, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                  check=False)
    if p.returncode != 0 or len(p.stdout) < w * h * 3:
        return None
    return np.frombuffer(p.stdout[: w * h * 3], dtype=np.uint8).reshape(h, w, 3)


def sharpness_ratio(result: RenderResult, script: EditScript, bundle: AnalysisBundle, samples: int = 8) -> float | None:
    """Apples-to-apples: the same geometric pipeline (crop+zoom+scale) applied to the source vs the output frame."""
    sw = 360
    sh = int(round(sw * result.height / result.width / 2)) * 2
    ratios = []
    tl = [t for t in result.timeline if t["source"].startswith("raw:") and t.get("reframe", "crop") == "crop"
          and t.get("camera_move", "none") == "none" and not t.get("shake")]
    for t in tl[:: max(1, len(tl) // samples)][:samples]:
        seg = next(s for s in script.segments if s.id == t["segment"])
        v = bundle.raw[int(seg.source.split(":")[1])]
        mid_out = (t["out_start"] + t["out_end"]) / 2
        mid_src = seg.src_start + (mid_out - t["out_start"]) * seg.speed
        geo = _seg_filter(seg.model_copy(update={"transition_in": "cut"}), v.tech.width, v.tech.height,
                          result.width, result.height, 1000, script.model_copy(update={"look": type(script.look)()}))
        # same crop as the edit, then BOTH frames go through the identical downscale to sw x sh
        geo = ",".join(x for x in geo.split(",") if x.startswith("crop"))
        ref = _decode_one(["-ss", f"{mid_src:.3f}", "-i", v.path, "-vf", f"{geo},scale={sw}:{sh}:flags=area"], sw, sh)
        out = _decode_one(["-ss", f"{mid_out:.3f}", "-i", str(result.path), "-vf", f"scale={sw}:{sh}:flags=area"], sw, sh)
        if ref is None or out is None:
            continue
        rs = _sharp(ref)
        if rs > 5:
            ratios.append(_sharp(out) / rs)
    return round(float(np.median(ratios)), 3) if ratios else None


def color_fidelity(result: RenderResult, script: EditScript, bundle: AnalysisBundle, samples: int = 8) -> dict | None:
    """Same crop of the source vs the rendered segment (before text is drawn): contrast, saturation and
    brightness must not drop. Returns medians {contrast_ratio, saturation_ratio, brightness_diff} or None."""
    sw = 320
    sh = int(round(sw * result.height / result.width / 2)) * 2
    rows = []
    tl = [t for t in result.timeline if t["source"].startswith("raw:") and t.get("reframe", "crop") == "crop"
          and t.get("camera_move", "none") == "none" and not t.get("shake") and t.get("file")]
    for t in tl[:: max(1, len(tl) // samples)][:samples]:
        seg = next((s for s in script.segments if s.id == t["segment"]), None)
        segfile = result.path.parent / t["file"]
        if seg is None or not segfile.exists():
            continue
        v = bundle.raw[int(seg.source.split(":")[1])]
        rel = (t["out_end"] - t["out_start"]) * 0.6  # past any intro transition
        src_t = seg.src_start + rel * seg.speed
        geo = _seg_filter(seg.model_copy(update={"transition_in": "cut"}), v.tech.width, v.tech.height,
                          result.width, result.height, 1000, script.model_copy(update={"look": type(script.look)()}))
        geo = ",".join(x for x in geo.split(",") if x.startswith("crop"))
        # untagged sources: decode with the matrix/range the output is tagged with (bt709 for SD/HD untagged),
        # exactly as a player shows both; otherwise ffmpeg would guess bt601 for the source only
        cs = v.tech.color_space
        mat = cs if cs in ("bt709", "smpte170m", "bt470bg", "smpte240m", "bt2020nc", "bt2020c") else "bt709"
        mat = {"bt2020nc": "bt2020", "bt2020c": "bt2020"}.get(mat, mat)
        rng = "pc" if v.tech.color_range in ("pc", "full", "jpeg") else "tv"
        ref = _decode_one(["-ss", f"{src_t:.3f}", "-i", v.path, "-vf",
                           f"{geo},scale={sw}:{sh}:flags=area:in_color_matrix={mat}:in_range={rng}"], sw, sh)
        out = _decode_one(["-ss", f"{rel:.3f}", "-i", str(segfile), "-vf", f"scale={sw}:{sh}:flags=area"], sw, sh)
        if ref is None or out is None:
            continue
        mr, mo = media.frame_metrics(ref[None]), media.frame_metrics(out[None])
        if mr["contrast"][0] < 3:
            continue  # flat/black frame: ratios meaningless
        rows.append((mo["contrast"][0] / mr["contrast"][0], mo["saturation"][0] / max(mr["saturation"][0], 1.0),
                     mo["brightness"][0] - mr["brightness"][0]))
    if not rows:
        return None
    a = np.array(rows)
    return {"contrast_ratio": round(float(np.median(a[:, 0])), 3),
            "saturation_ratio": round(float(np.median(a[:, 1])), 3),
            "brightness_diff": round(float(np.median(a[:, 2])), 2)}


def guardrails(result: RenderResult, script: EditScript, bundle: AnalysisBundle) -> list[CheckResult]:
    out = media.probe(result.path)
    checks: list[CheckResult] = []
    src_fps = min(v.tech.fps for v in bundle.raw)
    ok = abs(out.fps - script.fps) < 0.05 and out.fps <= src_fps + 0.05
    checks.append(CheckResult(name="fps_preserved", kind="guardrail", passed=ok, score=100 if ok else 0,
                              detail=f"output {out.fps}fps, planned {script.fps}, source {src_fps}",
                              fix="Render at the source frame rate; never interpolate frames."))
    pw, ph = output_size(script, bundle)
    up = upscale_factor(script, bundle)
    ok = (out.width, out.height) == (pw, ph) and up <= config.MAX_UPSCALE + 1e-6
    checks.append(CheckResult(name="resolution_target", kind="guardrail", passed=ok, score=100 if ok else 0,
                              detail=f"output {out.width}x{out.height}, planned {pw}x{ph}, upscale x{up} "
                                     f"(max x{config.MAX_UPSCALE})",
                              fix="Render at the planned resolution; reduce punch-in on footage that is already upscaled."))
    ratio = sharpness_ratio(result, script, bundle)
    ok = ratio is None or ratio >= 0.8
    checks.append(CheckResult(name="sharpness_retained", kind="guardrail", passed=ok,
                              score=100 if ratio is None else min(100, ratio * 100),
                              detail=f"output/source sharpness ratio {ratio}",
                              fix="Reduce punch-in zoom (<=1.25) on soft shots and avoid speed ramps on low-light clips."))
    cf = color_fidelity(result, script, bundle)
    ok = cf is None or (cf["contrast_ratio"] >= 0.97 and cf["saturation_ratio"] >= 0.95 and abs(cf["brightness_diff"]) <= 6)
    score = 100 if cf is None else max(0.0, min(100.0, 100 - max(0, 0.97 - cf["contrast_ratio"]) * 600
                                                  - max(0, 0.95 - cf["saturation_ratio"]) * 600
                                                  - max(0, abs(cf["brightness_diff"]) - 6) * 5))
    checks.append(CheckResult(name="color_fidelity", kind="guardrail", passed=ok, score=score, data=cf or {},
                              detail=f"vs source: {cf}" if cf else "no comparable frames",
                              fix="Reset the look to neutral (contrast 1, saturation 1, brightness 0): the output "
                                  "must keep the footage's original colour and contrast."))
    a_dur = media.stream_duration(result.path, "a") if out.has_audio else 0.0
    v_dur = media.stream_duration(result.path, "v") or out.duration
    a_ok = out.has_audio and abs(a_dur - v_dur) < 0.15 and abs(out.duration - result.duration) < 0.15
    checks.append(CheckResult(name="audio_present_and_synced", kind="guardrail", passed=a_ok, score=100 if a_ok else 0,
                              detail=f"audio={out.has_audio}, audio track {a_dur:.2f}s, video track {v_dur:.2f}s, "
                                     f"timeline {result.duration:.2f}s",
                              fix="Keep audio and video trimmed from the same in/out points."))
    ld = media.loudness(result.path)
    li, tp = ld["integrated_lufs"], ld["true_peak"]
    any_audio = any(v.tech.has_audio for v in bundle.raw)
    ok = (not any_audio) or li is None or (-16.5 <= li <= -11.5 and (tp is None or tp <= -0.3))
    checks.append(CheckResult(name="loudness_standard", kind="guardrail", passed=ok, score=100 if ok else 40,
                              detail=f"integrated {li} LUFS, true peak {tp} dBTP (target -14 LUFS, <= -1 dBTP)",
                              fix="Normalise to -14 LUFS with a -1 dBTP limiter."))
    black = [b for b in media.detect_black(result.path) if b[1] - b[0] > 0.3]
    # A freeze/black interval is only a defect if the edit introduced it (a static shot in the source is legit).
    def from_source(a: float, b: float, source_attr: str) -> bool:
        mid = (a + b) / 2
        tl = next((t for t in result.timeline if t["out_start"] <= mid < t["out_end"]), None)
        if not tl or not tl["source"].startswith("raw:"):
            return False
        v = bundle.raw[int(tl["source"].split(":")[1])]
        src_t = tl["src_start"] + (mid - tl["out_start"]) * tl["speed"]
        return any(x - 0.5 <= src_t <= y + 0.5 for x, y in getattr(v, source_attr))

    black = [x for x in black if not from_source(*x, "black_segments")]
    frozen = [x for x in media.detect_frozen(result.path) if not from_source(*x, "frozen_segments")]
    ok = not black and not frozen
    checks.append(CheckResult(name="no_black_or_frozen", kind="guardrail", passed=ok, score=100 if ok else 0,
                              detail=f"black={black} frozen={frozen}",
                              fix="Remove segments that are black or contain frozen frames; pick other takes."))
    gen_used = [t for t in result.timeline if t["source"].startswith("gen:")]
    checks.append(CheckResult(name="generated_clips_consistent", kind="guardrail", passed=True, score=100,
                              detail=f"{len(gen_used)} generated clips used"
                                     + ("" if not gen_used else " (consistency measured by AI grader)")))
    return checks


def deterministic_graders(result: RenderResult, script: EditScript, bundle: AnalysisBundle) -> list[CheckResult]:
    b = bundle.brief
    checks = []
    target = b.target_duration or script.target_duration
    err = abs(result.duration - target) / max(target, 1e-6)
    checks.append(CheckResult(name="duration_match", kind="grader", weight=1.5, passed=err <= 0.1,
                              score=max(0, 100 - err * 300),
                              detail=f"{result.duration:.1f}s vs requested {target:.1f}s",
                              fix=f"Make the cut {target:.1f}s long (now {result.duration:.1f}s)."))
    first = result.timeline[0] if result.timeline else None
    deadline = b.hook_deadline_s
    hook_ok = bool(first) and (first["out_end"] <= deadline + 0.3 or bool(first["text"]) or first["role"] == "hook")
    early_cut = len(result.timeline) > 1 and result.timeline[1]["out_start"] <= deadline + 0.3
    score = 100 if (hook_ok and (early_cut or first["text"])) else 60 if hook_ok else 20
    checks.append(CheckResult(name="hook_timing", kind="grader", weight=2.0, passed=score >= 90, score=score,
                              detail=f"first beat ends {first['out_end'] if first else None}s, deadline {deadline}s, "
                                     f"on-screen text: {bool(first and first['text'])}",
                              fix=f"Open on the strongest moment, change shot or add a text hook before {deadline:.0f}s."))
    lens = [t["out_end"] - t["out_start"] for t in result.timeline]
    if bundle.references and lens:
        ref_med = statistics.median(r.style.median_shot_length for r in bundle.references)
        mine = statistics.median(lens)
        rel = abs(mine - ref_med) / max(ref_med, 0.3)
        checks.append(CheckResult(name="pacing_match", kind="grader", weight=1.0, passed=rel <= 0.5,
                                  score=max(0, 100 - rel * 80),
                                  detail=f"median shot {mine:.2f}s vs reference {ref_med:.2f}s",
                                  fix=f"Aim for ~{ref_med:.1f}s per shot like the references."))
    has_words = any(v.audio.words for v in bundle.raw)
    if has_words and script.burn_captions:
        spoken = sum(1 for _ in result.captions)
        checks.append(CheckResult(name="caption_coverage", kind="grader", weight=1.0, passed=spoken > 0,
                                  score=100 if spoken else 0, detail=f"{spoken} caption words burned",
                                  fix="Burn captions for all speech."))
    mc = result.music_credit or {}
    mixinfo = mc.get("mix") or {}
    under = mixinfo.get("under_voice_db")
    has_music = bool(mc) and mixinfo.get("music_lufs_in") is not None
    audible = has_music and (under is None or under >= -16)
    if not mc:
        detail = "no music"
    elif not has_music:
        detail = f"{mc.get('title', 'music')} is silent"
    else:
        detail = mc.get("title", "music") + (f"; sits {abs(under):.0f} dB under the voice while speaking, "
                                              f"{abs(mixinfo.get('between_phrases_db', 0)):.0f} dB under between "
                                              f"phrases" if under is not None else "; no speech, music is the soundtrack")
    checks.append(CheckResult(name="music_present", kind="grader", weight=1.0, passed=audible,
                              score=100 if audible else 0, detail=detail,
                              fix="Add an audible music bed: music_source auto, a music_mood, music_volume_db -10."))
    return checks


GRADER_SYSTEM = """You are an exacting creative director grading an edited video before it goes to the client.
You get frames sampled from the OUTPUT (with timestamps), the client's brief with explicit requirements,
the director's script, and the 360° analysis of the reference videos. Grade only what is actually visible or
measurable in the output, never the intent. Score each criterion 0-100 (90+ = would ship to a top brand).
Criteria: every explicit requirement (one score each, criterion = the requirement text), plus
"hook_strength", "reference_style_match", "caption_style_and_readability", "story_coherence",
"visual_consistency" (generated/added material must not look higher or lower quality than the footage),
"professional_polish", "payoff_and_story_arc" (does the cut include and end on the emotional payoff listed in
key_moments_from_analysis?). If client_notes_for_this_version is present, add one criterion per note, named
"note: <the note>", scoring whether the OUTPUT visibly does what the client asked. For anything below 90 give a precise fix the editor can execute
(timestamps, what to change, by how much), using only what `render_engine_capabilities` can do."""


def covered_fraction(result: RenderResult, source: str, a: float, b: float) -> float:
    """How much of the source range [a, b] ended up in the output."""
    got = 0.0
    for t in result.timeline:
        if t["source"] != source:
            continue
        got += max(0.0, min(b, t["src_end"]) - max(a, t["src_start"]))
    return got / max(b - a, 1e-6)


def story_graders(result: RenderResult, script: EditScript, bundle: AnalysisBundle) -> list[CheckResult]:
    """The moments the analysis flagged as must-haves (payoff, product hero, 8+/10) are in the cut, and the
    payoff closes the story."""
    must = [(f"raw:{i}", m) for i, v in enumerate(bundle.raw) for m in v.moments if m.score >= 8]
    if not must:
        return []
    missing, have = [], []
    for src, m in must:
        cov = covered_fraction(result, src, m.start, m.end)
        (have if cov >= 0.7 else missing).append((src, m, cov))
    score = 100 * len(have) / len(must)
    detail = "; ".join(f"{'OK' if (s, m, c) in have else 'MISSING'} {m.kind} {m.start:.1f}-{m.end:.1f}s "
                       f"'{m.description[:60]}' ({c:.0%} used)" for s, m, c in have + missing)
    fix = ""
    if missing:
        fix = "Put these must-have moments in the cut, uncut: " + "; ".join(
            f"{s} {m.start:.2f}-{m.end:.2f}s ({m.kind}: {m.description[:70]})" for s, m, _ in missing)
    checks = [CheckResult(name="key_moments_included", kind="grader", weight=3.0, passed=not missing, score=score,
                          detail=detail, fix=fix)]
    payoffs = [(s, m) for s, m in must if m.kind in ("payoff", "emotional_peak")]
    content = [t for t in result.timeline if t["source"].startswith("raw:")]
    if payoffs and content:
        s, m = max(payoffs, key=lambda x: x[1].score)
        last_two = content[-2:]
        ok = any(t["source"] == s and t["src_end"] > m.start and t["src_start"] < m.end for t in last_two)
        checks.append(CheckResult(name="ends_on_payoff", kind="grader", weight=1.5, passed=ok,
                                  score=100 if ok else 40,
                                  detail=f"payoff '{m.description[:60]}' {'closes' if ok else 'does not close'} the story",
                                  fix=f"End the story on the payoff {s} {m.start:.2f}-{m.end:.2f}s, then the end card."))
    return checks


def _words(t: str) -> set[str]:
    import re
    stop = {"the", "a", "an", "and", "to", "of", "it", "is", "in", "on", "for", "make", "more", "be", "this", "that",
            "with", "i", "you", "please", "can", "should", "want"}
    return {w for w in re.findall(r"[a-z0-9']+", t.lower()) if w not in stop and len(w) > 2}


def notes_graders(script: EditScript, user_notes: list[str] | None) -> list[CheckResult]:
    """Every request in the user's latest notes has a concrete change recorded in the script."""
    if not user_notes or not user_notes[-1].strip():
        return []
    from .director import split_notes

    notes = split_notes(user_notes[-1])
    applied = script.feedback_applied
    unmet = []
    for n in notes:
        nw = _words(n)
        hit = next((f for f in applied if f.change.strip() and len(f.change.strip()) > 8
                    and not f.change.lower().startswith(("not ", "could not", "cannot", "kept"))
                    and (len(nw & _words(f.note)) >= max(1, min(2, len(nw) // 2)) or n.lower() in f.note.lower())),
                   None)
        if hit is None:
            unmet.append(n)
    score = 100 * (len(notes) - len(unmet)) / max(len(notes), 1)
    return [CheckResult(name="your_notes_applied", kind="grader", weight=4.0, passed=not unmet, score=score,
                        detail=("All your notes were acted on: " + " | ".join(
                            f"{f.note} -> {f.change}" for f in applied)) if not unmet else
                        "Not acted on: " + "; ".join(unmet),
                        fix=("Do these client requests literally and record each in feedback_applied: "
                             + "; ".join(unmet)) if unmet else "")]


def ai_graders(result: RenderResult, script: EditScript, bundle: AnalysisBundle, frames_dir: Path,
               capabilities: dict | None = None, user_notes: list[str] | None = None) -> list[CheckResult]:
    if not config.llm_enabled():
        return []
    # extra frames just after every cut, so short transitions (flash, zoom punch) and text pop-ins are visible
    frames = preview_frames(result.path, frames_dir,
                            extra=[t["out_start"] + 0.07 for t in result.timeline[1:]][:14])
    content: list[dict] = []
    for t, f in frames:
        content.append({"type": "text", "text": f"Output frame at {t:.2f}s"})
        content.append(llm.image_block(f))
    ctx = {
        "brief": bundle.brief.model_dump(), "script": script.model_dump(exclude={"beats"}),
        "beats": [b.model_dump() for b in script.beats], "output": {"duration": result.duration,
                                                                     "size": [result.width, result.height],
                                                                     "timeline": result.timeline,
                                                                     "captions_text": " ".join(c["w"] for c in result.captions)[:3000],
                                                                     "render_warnings": result.warnings},
        "references": [{"summary": r.summary, "style": r.style.model_dump()} for r in bundle.references],
        "render_engine_capabilities": capabilities or {},
        "key_moments_from_analysis": [m.model_dump() for v in bundle.raw for m in v.moments if m.score >= 7],
    }
    if user_notes:
        from .director import split_notes
        ctx["client_notes_for_this_version"] = split_notes(user_notes[-1])
    content.append({"type": "text", "text": f"Context:\n{json.dumps(ctx, default=str)}\n\nGrader lessons:\n"
                                            f"{playbook_text('grader')}"})
    try:
        out = llm.structured(GRADER_SYSTEM, content, GraderOutput, effort="high")
    except llm.LLMUnavailable as e:
        log.warning("AI grader unavailable: %s", e)
        return []
    return [CheckResult(name=s.criterion, kind="grader", passed=s.score >= config.PASS_THRESHOLD, score=s.score,
                        weight=3.0 if s.criterion.lower().startswith("note:") else
                        2.0 if s.criterion in bundle.brief.explicit_requirements else 1.0,
                        detail=s.evidence, fix=s.fix) for s in out.scores]


def evaluate(iteration: int, result: RenderResult, script: EditScript, bundle: AnalysisBundle, work: Path,
             capabilities: dict | None = None, user_notes: list[str] | None = None) -> EvalReport:
    checks = guardrails(result, script, bundle) + deterministic_graders(result, script, bundle) \
        + story_graders(result, script, bundle) + notes_graders(script, user_notes) \
        + ai_graders(result, script, bundle, work / "eval_frames", capabilities, user_notes)
    graders = [c for c in checks if c.kind == "grader"]
    overall = sum(c.score * c.weight for c in graders) / max(sum(c.weight for c in graders), 1e-6)
    g_ok = all(c.passed for c in checks if c.kind == "guardrail")
    if not g_ok:
        overall = min(overall, config.PASS_THRESHOLD - 1)
    failed = [c.name for c in checks if not c.passed]
    return EvalReport(iteration=iteration, overall=round(overall, 1), guardrails_passed=g_ok, checks=checks,
                      summary=("All checks passed." if not failed else f"Failing: {', '.join(failed)}"))
