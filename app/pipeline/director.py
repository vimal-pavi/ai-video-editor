"""STEP 2 — the director writes the full screenplay / edit script.

Input : 360° analysis (raw + references + brief + gaps), learned playbook, and on revisions the previous
        script + eval report + user feedback.
Output: EditScript — second-by-second beats, every segment with exact source in/out, speed, punch-in,
        transition, role (hook/body/cta), on-screen text; caption style; colour look; music; AI clips to
        generate; background replacement. Step 3 executes it literally.
"""
from __future__ import annotations

import json
import logging
import statistics

from .. import config, llm
from ..models import (AnalysisBundle, CaptionStyle, EditScript, EvalReport, Look, Segment, TimelineBeat,
                      VideoAnalysis)
from .learning import playbook_text

log = logging.getLogger("ave.director")

DIRECTOR_SYSTEM = """You are the director and senior editor of a world-class short-form/ads editing studio.
You never see the footage directly: you get a precise 360° analysis of the raw footage (shots with timestamps,
visual descriptions, signal metrics, transcript with word timings, silences), of the reference videos the user
loves, and the user's brief translated into editing parameters.

Write the complete edit script the render engine will execute literally:
- Decide the concept and the second-by-second screenplay (`beats`): what is seen, heard and read at every moment.
- Build `segments` in final playback order. Each segment cuts [src_start, src_end] from `raw:<index>` (or a
  `gen:<id>` clip you request in `generated_clips`). Only use time ranges that exist in the source.
  Cut out silences, filler words, false starts and repeated takes; never cut mid-word (use word timings).
- Sum over segments of (src_end - src_start)/speed must equal target_duration within ±5%.
- The hook must land before the brief's hook deadline: open on the strongest moment, use on_screen_text
  and/or a punch-in. Vary framing with zoom (1.0-1.35) to make jump cuts feel intentional.
- Match the reference grammar: shot length, cut rhythm, caption look/position, grade, energy curve.
- Pick a caption preset that suits the content (beauty -> beauty_soft, education -> edu_boxed,
  talking-head ads -> bold_pop or karaoke_highlight) unless the references show otherwise.
- Look: express the grade as small, safe adjustments; do not degrade the image.
- Keep fps <= source fps; aspect ratio from the brief.
- Request generated clips / background replacement only when the gap analysis truly needs them and the
  brief allows it; describe them so they match the raw footage's look, lens and lighting.
Plan only what `render_engine_capabilities` can execute (e.g. no sound effects or AI clips when they are
unavailable; then keep original audio where it helps). Style every headline/CTA with text_position,
text_size_pct, text_animation and text_highlight.
On a revision, fix every failed check and every piece of user feedback explicitly, keep what worked,
and explain the changes in `director_notes`."""


def footage_map(v: VideoAnalysis, idx: int) -> dict:
    sem = {s.shot_index: s for s in v.semantics}
    words = v.audio.words
    phrases, cur = [], []
    for w in words:
        cur.append(w)
        if w.word.endswith((".", "?", "!", ",")) or len(cur) >= 10:
            phrases.append({"t": [cur[0].start, cur[-1].end], "text": " ".join(x.word for x in cur)})
            cur = []
    if cur:
        phrases.append({"t": [cur[0].start, cur[-1].end], "text": " ".join(x.word for x in cur)})
    return {
        "source_id": f"raw:{idx}", "file": v.source, "summary": v.summary, "tech": v.tech.model_dump(),
        "shots": [{"i": s.index, "t": [s.start, s.end], "motion": s.motion, "sharpness": s.sharpness,
                   "brightness": s.brightness, "saturation": s.saturation,
                   **({"seen": sem[s.index].model_dump(exclude={"shot_index"})} if s.index in sem else {})}
                  for s in v.shots],
        "silences": v.audio.silences, "speech_phrases": phrases,
        "fillers": [w.model_dump() for w in v.audio.filler_words], "repeated_phrases": v.audio.repeated_phrases,
        "black_segments": v.black_segments, "frozen_segments": v.frozen_segments,
    }


def write_script(bundle: AnalysisBundle, *, previous: EditScript | None = None, report: EvalReport | None = None,
                 user_feedback: list[str] | None = None, capabilities: dict | None = None) -> EditScript:
    version = (previous.version + 1) if previous else 1
    if config.llm_enabled():
        ctx = {
            "brief": bundle.brief.model_dump(), "gaps": bundle.gaps.model_dump(),
            "raw_footage": [footage_map(v, i) for i, v in enumerate(bundle.raw)],
            "references": [{"source": r.source, "summary": r.summary, "tech": r.tech.model_dump(),
                            "style": r.style.model_dump(),
                            "shots": [{"t": [s.start, s.end]} for s in r.shots][:120],
                            "semantics": [s.model_dump() for s in r.semantics][:40]} for r in bundle.references],
        }
        if previous:
            ctx["previous_script"] = previous.model_dump()
        if report:
            ctx["eval_report"] = report.model_dump()
        if user_feedback:
            ctx["user_feedback"] = user_feedback
        if capabilities:
            ctx["render_engine_capabilities"] = capabilities
        prompt = (f"Learned studio playbook (apply it):\n{playbook_text('director')}\n\n"
                  f"Project context (JSON):\n{json.dumps(ctx, default=str)}")
        try:
            s = llm.structured(DIRECTOR_SYSTEM, prompt, EditScript, effort=config.LLM_EFFORT, max_tokens=32000)
            s.version = version
            return sanitize(s, bundle)
        except llm.LLMUnavailable as e:
            log.warning("director LLM unavailable, using heuristic director: %s", e)
    s = heuristic_script(bundle, previous=previous, report=report, user_feedback=user_feedback)
    s.version = version
    return sanitize(s, bundle)


# ----------------------------------------------------------------------------------- safety net
def sanitize(s: EditScript, bundle: AnalysisBundle) -> EditScript:
    """Clamp the script to physically valid values so the renderer can never be asked the impossible."""
    src_fps = min((v.tech.fps for v in bundle.raw if v.tech.fps), default=30) or 30
    s.fps = min(s.fps or src_fps, src_fps)
    gen_ids = {g.id for g in s.generated_clips}
    segs = []
    for seg in s.segments:
        if seg.source.startswith("raw:"):
            try:
                v = bundle.raw[int(seg.source.split(":")[1])]
            except (ValueError, IndexError):
                continue
            seg.src_start = max(0.0, min(seg.src_start, v.tech.duration - 0.1))
            seg.src_end = max(seg.src_start + 0.1, min(seg.src_end, v.tech.duration))
        elif seg.source.startswith("gen:") and seg.source[4:] not in gen_ids:
            continue
        segs.append(seg)
    s.segments = segs
    return s


# ----------------------------------------------------------------------------------- heuristic director
def heuristic_script(bundle: AnalysisBundle, previous: EditScript | None = None,
                     report: EvalReport | None = None, user_feedback: list[str] | None = None) -> EditScript:
    brief = bundle.brief
    target = brief.target_duration or 30.0
    max_chunk = 2.5 if (brief.pacing or "fast") == "fast" else 4.0
    if bundle.references:
        ref_len = statistics.median(r.style.median_shot_length for r in bundle.references)
        max_chunk = min(max(ref_len * 1.2, 1.2), 5.0)

    chunks = []  # (raw_idx, start, end, score)
    for ri, v in enumerate(bundle.raw):
        spans = _speech_spans(v)
        sem = {s.shot_index: s for s in v.semantics}
        for a, b in spans:
            t = a
            while t < b - 0.3:
                e = min(b, t + max_chunk)
                shot = next((s for s in v.shots if s.start <= t < s.end), v.shots[-1])
                hp = sem[shot.index].hook_potential if shot.index in sem else 5
                score = shot.motion * 2 + min(shot.sharpness, 400) / 40 + hp * 3
                chunks.append((ri, round(t, 3), round(e, 3), score))
                t = e
    if not chunks:
        v = bundle.raw[0]
        chunks = [(0, 0.0, min(v.tech.duration, target), 1.0)]

    hook = max(chunks, key=lambda c: c[3])
    hook_len = min(hook[2] - hook[1], max(brief.hook_deadline_s - 0.5, 1.0))
    hook = (hook[0], hook[1], round(hook[1] + hook_len, 3), hook[3])
    ordered = [hook] + [c for c in chunks if not (c[0] == hook[0] and c[1] < hook[2] and c[2] > hook[1])]

    total_avail = sum(c[2] - c[1] for c in ordered)
    speed = 1.0
    if total_avail > target * 1.05:
        # Too much material: keep the hook, then the best chunks in chronological order.
        body = sorted(ordered[1:], key=lambda c: -c[3])
        keep, acc = [], hook[2] - hook[1]
        for c in body:
            if acc >= target:
                break
            keep.append(c)
            acc += c[2] - c[1]
        ordered = [hook] + sorted(keep, key=lambda c: (c[0], c[1]))
    elif total_avail < target * 0.9:
        speed = max(0.5, total_avail / target)

    segs, acc = [], 0.0
    for i, (ri, a, b, _) in enumerate(ordered):
        dur = (b - a) / speed
        if acc + dur > target:
            b = a + (target - acc) * speed
            dur = (b - a) / speed
        if dur < 0.3:
            break
        segs.append(Segment(id=f"s{i}", source=f"raw:{ri}", src_start=a, src_end=round(b, 3), speed=speed,
                            zoom=1.0 if i % 2 == 0 else 1.18, role="hook" if i == 0 else "body",
                            transition_in="cut" if i else "cut",
                            on_screen_text="",
                            purpose="strongest moment first" if i == 0 else "story"))
        acc += dur
        if acc >= target - 0.05:
            break
    if len(segs) > 2:
        segs[-1].role = "cta"
        segs[-1].on_screen_text = brief.cta[:60]

    look = Look()
    if previous and report and (lm := next((c for c in report.checks if c.name == "look_match" and not c.passed), None)) \
            and lm.data:
        # closed-loop correction from what the grader measured on the last render
        look = previous.look.model_copy()
        d = lm.data
        look.brightness = max(-0.3, min(0.3, look.brightness + (d["ref_brightness"] - d["out_brightness"]) / 255))
        look.saturation = max(0.5, min(1.8, look.saturation * d["ref_saturation"] / max(d["out_saturation"], 1)))
    elif previous:
        look = previous.look.model_copy()  # keep a grade that already passed
    elif bundle.references:
        rb = statistics.mean(v.style.overall_brightness for v in bundle.raw)
        fb = statistics.mean(r.style.overall_brightness for r in bundle.references)
        rs = statistics.mean(v.style.overall_saturation for v in bundle.raw) or 1
        fs = statistics.mean(r.style.overall_saturation for r in bundle.references)
        look.brightness = max(-0.15, min(0.15, (fb - rb) / 255))
        look.saturation = max(0.7, min(1.5, fs / rs))
        rw = statistics.mean(v.style.overall_warmth for v in bundle.raw)
        fw = statistics.mean(r.style.overall_warmth for r in bundle.references)
        look.warmth = max(-0.2, min(0.2, (fw - rw) / 255))
    preset = brief.caption_style if brief.caption_style in ("bold_pop", "clean_minimal", "karaoke_highlight",
                                                            "beauty_soft", "edu_boxed") else "bold_pop"
    caps = CaptionStyle(preset=preset)
    if report:  # react to failed checks
        for c in report.checks:
            if c.passed:
                continue
            if c.name == "hook_timing":
                segs[0].zoom = 1.25
                segs[0].transition_in = "zoom_punch"
            if c.name == "caption_readability":
                caps.size_pct = min(caps.size_pct + 1.0, 9)

    fb = " ".join(user_feedback or []).lower()
    if fb and segs:  # keyword understanding of feedback (the LLM director handles free-form feedback)
        if any(k in fb for k in ("hook", "punch", "opening", "start")):
            segs[0].zoom, segs[0].transition_in = 1.25, "zoom_punch"
        if "caption" in fb and any(k in fb for k in ("bigger", "larger", "big")):
            caps.size_pct = min(caps.size_pct + 1.5, 10)
        if "caption" in fb and any(k in fb for k in ("smaller", "small")):
            caps.size_pct = max(caps.size_pct - 1.5, 3)
        if any(k in fb for k in ("brighter", "too dark")):
            look.brightness = min(0.3, look.brightness + 0.05)
        if any(k in fb for k in ("darker", "too bright")):
            look.brightness = max(-0.3, look.brightness - 0.05)
        if any(k in fb for k in ("more colour", "more color", "vibrant", "saturat")):
            look.saturation = min(1.8, look.saturation * 1.15)

    t, beats = 0.0, []
    for s in segs:
        d = (s.src_end - s.src_start) / s.speed
        beats.append(TimelineBeat(t_start=round(t, 2), t_end=round(t + d, 2), energy="high" if s.role == "hook" else "medium",
                                  visual=f"{s.source} {s.src_start:.1f}-{s.src_end:.1f}s zoom {s.zoom}",
                                  audio="original voice" if s.keep_audio else "music", text=s.on_screen_text))
        t += d
    return EditScript(title="Heuristic cut", concept="Strongest moment first, then the story in order, tightened.",
                      target_duration=target, aspect_ratio=brief.aspect_ratio, fps=bundle.raw[0].tech.fps or 30,
                      look=look, captions=caps, segments=segs, beats=beats,
                      director_notes="Heuristic director (no LLM configured).")


def _speech_spans(v: VideoAnalysis) -> list[tuple[float, float]]:
    """Non-silent regions; whole video when there is no audio."""
    dur = v.tech.duration
    if not v.tech.has_audio or not v.audio.silences:
        return [(0.0, dur)]
    spans, t = [], 0.0
    for a, b in v.audio.silences:
        if a - t > 0.3:
            spans.append((max(0.0, t - 0.08), min(dur, a + 0.08)))
        t = b
    if dur - t > 0.3:
        spans.append((max(0.0, t - 0.08), dur))
    return spans or [(0.0, dur)]
