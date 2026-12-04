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
from .skills import SKILL_IDS, catalog

log = logging.getLogger("ave.director")

DIRECTOR_SYSTEM = """You are the director and senior editor of a world-class short-form/ads editing studio.
You never see the footage directly: you get a precise 360° analysis of the raw footage (shots with timestamps,
visual descriptions, signal metrics, transcript with word timings, silences), of the reference videos the user
loves, and the user's brief translated into editing parameters.

Write the complete edit script the render engine will execute literally:
- STORY FIRST. `raw_footage[].moments` lists the story moments found by watching the whole clip (hook, payoff,
  product_hero, emotional_peak, intro, detail). Build a clear arc: hook/intro -> what it is (details that prove
  it) -> the PAYOFF -> brand end. The highest-scoring payoff (the hug, the laugh, the "my best book" line) MUST be
  in the cut, uncut (full gesture + full sentence), normally as the last spoken beat before the end card. Any
  moment scoring 8+ must be used. Every segment starts and ends on phrase boundaries: a viewer must never hear
  half a sentence.
- Decide the concept and the second-by-second screenplay (`beats`): what is seen, heard and read at every moment.
- Build `segments` in final playback order. Each segment cuts [src_start, src_end] from `raw:<index>` (or a
  `gen:<id>` clip you request in `generated_clips`). Only use time ranges that exist in the source.
  Cut out silences, filler words, false starts and repeated takes; never cut mid-word (use word timings).
- Sum over segments of (src_end - src_start)/speed, plus end_card.seconds when there is an end card, must equal
  target_duration within ±5%.
- The hook must land before the brief's hook deadline: open on the strongest moment, use on_screen_text
  and/or a punch-in. Vary framing with zoom (1.0-1.35) to make jump cuts feel intentional.
- Match the reference grammar: shot length, cut rhythm, caption look/position, energy curve.
- COLOUR & QUALITY ARE SACRED: leave `look` neutral (all defaults). The output must look exactly as contrasty,
  saturated and sharp as the raw footage. Never grade toward the references. Only if the user explicitly asks for
  a grade, make it subtle (never lower contrast or saturation). Keep fps <= source fps; aspect ratio from the brief.
- Pick a caption preset that suits the content (beauty -> beauty_soft, education -> edu_boxed,
  talking-head ads -> bold_pop or karaoke_highlight) unless the references show otherwise.
- CAPTIONS ARE MOTION GRAPHICS, never static: set captions.vibe from the content and tone (fun, hype, clean,
  luxury, educational, emotional), choose a varied captions.animations mix (3-5 different ones), a palette of
  2-4 highlight colours that suit the brand/footage, and 3-8 captions.emphasis_words (exact words from the
  transcript that carry the message: numbers, offers, results, emotions). Keep sound effects on unless the tone
  is serious; pick sfx_volume_db so they are cute, not loud (-12..-6).
- MUSIC: there must be a fitting music bed. Set music_mood and music_source ("auto" uses the reference video's
  music when it is music, otherwise an original track). music_volume_db is how far the music
  sits UNDER the voice while someone speaks (-15..-6, default -10: clearly audible but the words stay on top);
  it rises 7 dB between phrases automatically. Never set music_source "none" unless the user asked for no music.
- CALLOUTS (pointer labels): like premium UGC ads, pin a 2-4 word benefit label to the subject in 2-4 key
  segments ("Personalized Storybook", "Turn Them Into Heroes", "Now on talesberry.com"): segment.callout plus
  callout_x/callout_y = where the subject is in the SOURCE frame (use the moment's subject_x/subject_y). Sentence
  or title case, no emojis, one label per section, repeat the same label across consecutive segments of a section.
- END CARD: when there is a brand, product, website or CTA, fill end_card (title = brand, subtitle = the CTA with
  the website, small = optional location/handle). It shows over a blurred freeze of the last frame with the music
  swelling to full (music_outro_swell). Prefer the end card over cta_card for brand/testimonial videos.
- MATCH THE TYPE OF VIDEO: testimonials, unboxings, kids/family and product-in-hand UGC use vibe "ugc": preset
  pill_clean (sentence case, words appear as spoken, current word in a white pill), no camera shakes, no whips,
  few or no sound effects, captions.uppercase false, words_per_caption 6-8. Keep fun/hype for energetic content.
- Use the editing SKILLS catalog: choose the skills that fit this video, apply each through the fields named in
  its `how`, and list their ids in `skills_used`. Typical ad: hook_first, silence_cut, filler_retake_cut,
  jump_cut_punch_in, kinetic_captions, keyword_emphasis, animated_headline, sfx_design, music_bed_ducking,
  dynamic_transitions (sparingly), impact_shake (1-3 moments), progress_bar, cta_end_card, color_fidelity,
  loudness_master.
- Request generated clips / background replacement only when the gap analysis truly needs them and the
  brief allows it; describe them so they match the raw footage's look, lens and lighting.
Plan only what `render_engine_capabilities` can execute. Style every headline/CTA with text_position,
text_size_pct, text_animation and text_highlight.
On a revision the CLIENT'S NOTES come first: satisfy every request in them literally and visibly (they win over
any grader suggestion), then the grader suggestions the user accepted, and keep what worked. Fill
`feedback_applied` with one entry per request in the notes saying exactly what you changed (segment ids, times,
fields). Never answer a note with "kept as is". Explain all changes in `director_notes`."""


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
        "moments": [m.model_dump() for m in v.moments],
        "fillers": [w.model_dump() for w in v.audio.filler_words], "repeated_phrases": v.audio.repeated_phrases,
        "black_segments": v.black_segments, "frozen_segments": v.frozen_segments,
    }


_LAST_MODE = {"mode": "heuristic", "reason": "not run yet"}


def last_mode() -> dict:
    """Which director wrote the last script ("claude" or "heuristic") and why."""
    return dict(_LAST_MODE)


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
            failed = [c.model_dump() for c in report.checks if not c.passed]
            ctx["grader_suggestions_accepted_by_user"] = failed
            ctx["previous_scores"] = {"overall": report.overall, "summary": report.summary}
        if capabilities:
            ctx["render_engine_capabilities"] = capabilities
        ctx["editing_skills_catalog"] = catalog()
        prompt = ""
        if user_feedback and any(x.strip() for x in user_feedback):
            prompt += notes_block(user_feedback) + "\n\n"
        prompt += (f"Learned studio playbook (apply it):\n{playbook_text('director')}\n\n"
                   f"Project context (JSON):\n{json.dumps(ctx, default=str)}")
        if user_feedback and user_feedback[-1].strip():
            prompt += "\n\nReminder - the client's notes for this version (do every one):\n" + \
                      "\n".join(f"- {n}" for n in split_notes(user_feedback[-1]))
        try:
            s = llm.structured(DIRECTOR_SYSTEM, prompt, EditScript, effort=config.LLM_EFFORT, max_tokens=32000)
            s.version = version
            _LAST_MODE.update(mode="claude", reason="")
            return sanitize(s, bundle)
        except (llm.LLMUnavailable, RuntimeError) as e:
            log.warning("director LLM unavailable, using heuristic director: %s", e)
            _LAST_MODE.update(mode="heuristic", reason=str(e)[:300])
    else:
        _LAST_MODE.update(mode="heuristic", reason="no Anthropic API key configured (or AVE_LLM=mock)")
    s = heuristic_script(bundle, previous=previous, report=report, user_feedback=user_feedback)
    s.version = version
    return sanitize(s, bundle)


def split_notes(text: str) -> list[str]:
    """One user message -> individual requests (lines, numbered items, sentences joined by 'also'/'and then')."""
    import re

    parts = re.split(r"\n+|;\s*|(?<=[.!?])\s+", text.strip())
    out = []
    for p in parts:
        p = re.sub(r"^\s*(?:\d+[.)]|[-•*])\s*", "", p)
        p = re.sub(r"^(?:also|and also|plus)\b[,:]?\s*", "", p, flags=re.I).strip(" .,")
        if len(p) >= 4:
            out.append(p)
    return out or ([text.strip()] if text.strip() else [])


def notes_block(user_feedback: list[str]) -> str:
    latest = user_feedback[-1]
    earlier = [e for e in user_feedback[:-1] if e.strip()]
    lines = ["=== THE CLIENT'S NOTES - HIGHEST PRIORITY ===",
             "The client watched the previous version and asked for these changes. Do every one of them, literally "
             "and visibly. They override the grader suggestions and your own taste. Record each one in "
             "feedback_applied with the concrete change."]
    if latest.strip():
        lines += ["", "Notes for THIS version:"] + [f"{i}. {n}" for i, n in enumerate(split_notes(latest), 1)]
    else:
        lines += ["", "No new notes this round: apply the accepted grader suggestions."]
    if earlier:
        lines += ["", "Earlier notes (keep honouring them unless this round contradicts them):"]
        lines += [f"- {n}" for e in earlier for n in split_notes(e)]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------- safety net
def _no_music_requested(bundle: AnalysisBundle) -> bool:
    b = bundle.brief
    txt = " ".join([b.music, b.verbatim, *b.must_avoid]).lower()
    return any(k in txt for k in ("no music", "without music", "no background music", "no bgm", "music: none"))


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
    # quality guardrail: the look may only enhance, never flatten or dull the footage
    lk = s.look
    lk.contrast = min(max(lk.contrast, 1.0), 1.12)
    lk.saturation = min(max(lk.saturation, 1.0), 1.15)
    lk.brightness = min(max(lk.brightness, -0.04), 0.04)
    lk.gamma = min(max(lk.gamma, 0.95), 1.05)
    lk.warmth = min(max(lk.warmth, -0.05), 0.05)
    lk.sharpen = min(max(lk.sharpen, 0.0), 0.5)
    lk.vignette = False
    s.music_volume_db = min(max(s.music_volume_db, -15.0), -6.0)
    if s.music_source == "none" and not _no_music_requested(bundle):
        s.music_source = "auto"  # the user wants a music bed unless they said otherwise
    c = s.captions
    c.sfx_volume_db = min(max(c.sfx_volume_db, -20.0), -3.0)
    c.palette = [x for x in c.palette if isinstance(x, str) and len(x) == 7 and x.startswith("#")][:5]
    c.emphasis_words = [w for w in c.emphasis_words if w.strip()][:12]
    s.skills_used = [k for k in s.skills_used if k in SKILL_IDS]
    for seg in s.segments:
        seg.callout = " ".join((seg.callout or "").split())[:36]
        seg.callout_x = min(max(seg.callout_x, 0.0), 1.0)
        seg.callout_y = min(max(seg.callout_y, 0.0), 1.0)
    ec = s.end_card
    ec.title, ec.subtitle, ec.small = ec.title.strip()[:40], ec.subtitle.strip()[:60], ec.small.strip()[:40]
    ec.seconds = min(max(ec.seconds, 1.5), 3.0)
    if s.captions.preset == "pill_clean":
        s.captions.uppercase = False
        s.captions.words_per_caption = max(s.captions.words_per_caption, 5)
    return ensure_key_moments(s, bundle)


def _seg_len(seg: Segment) -> float:
    return (seg.src_end - seg.src_start) / seg.speed


def top_payoff(bundle: AnalysisBundle):
    """(source id, Moment) of the strongest must-have payoff (score >= 8), or None."""
    best = None
    for i, v in enumerate(bundle.raw):
        for m in v.moments:
            if m.score >= 8 and m.kind in ("payoff", "emotional_peak", "product_hero"):
                rank = (m.kind == "payoff", m.score, m.start)
                if best is None or rank > best[0]:
                    best = (rank, f"raw:{i}", m)
    return (best[1], best[2]) if best else None


def ensure_key_moments(s: EditScript, bundle: AnalysisBundle) -> EditScript:
    """Safety net: the strongest payoff moment (score >= 8) is always in the cut, uncut, as the last story beat.
    If the director dropped it or chopped it, it is put back and the least important segments make room."""
    tp = top_payoff(bundle)
    if tp is None or not s.segments:
        return s
    src, m = tp
    got = sum(max(0.0, min(m.end, g.src_end) - max(m.start, g.src_start)) for g in s.segments if g.source == src)
    if got / max(m.end - m.start, 1e-6) >= 0.7:
        return s
    keep = [g for g in s.segments if not (g.source == src and g.src_end > m.start and g.src_start < m.end)]
    pay = Segment(id="payoff", source=src, src_start=round(m.start, 3), src_end=round(m.end, 3), role="payoff",
                  callout=keep[-1].callout if keep and keep[-1].callout else "",
                  callout_x=m.subject_x, callout_y=m.subject_y, purpose=f"payoff: {m.description[:80]}")
    target = s.target_duration - (s.end_card.seconds if s.end_card.title or s.end_card.subtitle else 0.0)
    total = sum(_seg_len(g) for g in keep) + _seg_len(pay)
    # drop whole body segments (never the opener) until we fit, so no sentence is cut in half
    while total > target * 1.05 and len(keep) > 1:
        body = [g for g in keep[1:] if g.role not in ("hook", "payoff", "cta")] or keep[1:]
        excess = total - target * 1.05
        big_enough = [g for g in body if _seg_len(g) >= excess]
        victim = min(big_enough, key=_seg_len) if big_enough else max(body, key=_seg_len)
        keep.remove(victim)
        total -= _seg_len(victim)
    s.segments = keep + [pay]
    s.director_notes = (s.director_notes + f"\n[auto] Added the payoff moment {m.start:.1f}-{m.end:.1f}s "
                        f"('{m.description[:60]}') as the closing beat.").strip()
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

    end_card = _end_card_from_brief(bundle)
    if end_card.title or end_card.subtitle:
        target = max(3.0, target - end_card.seconds)
    chunks = []  # (raw_idx, start, end, score)
    for ri, v in enumerate(bundle.raw):
        sem = {s.shot_index: s for s in v.semantics}

        def moment_bonus(a: float, b: float, v=v) -> float:
            return sum(m.score * 3 for m in v.moments if m.end > a and m.start < b)

        if v.audio.words:
            # whole sentences only: never cut a phrase in half
            from .analysis import _phrases
            cur = None
            for a, b, _ in _phrases(v):
                a, b = max(0.0, a - 0.08), min(v.tech.duration, b + 0.12)
                if cur and b - cur[0] <= max_chunk * 1.8 and a - cur[1] < 0.5:
                    cur = (cur[0], b)
                else:
                    if cur:
                        chunks.append((ri, round(cur[0], 3), round(cur[1], 3), moment_bonus(*cur) + 5))
                    cur = (a, b)
            if cur:
                chunks.append((ri, round(cur[0], 3), round(cur[1], 3), moment_bonus(*cur) + 5))
            continue
        spans = _speech_spans(v)
        for a, b in spans:
            t = a
            while t < b - 0.3:
                e = min(b, t + max_chunk)
                shot = next((s for s in v.shots if s.start <= t < s.end), v.shots[-1])
                hp = sem[shot.index].hook_potential if shot.index in sem else 5
                score = shot.motion * 2 + min(shot.sharpness, 400) / 40 + hp * 3
                chunks.append((ri, round(t, 3), round(e, 3), score + moment_bonus(t, e)))
                t = e
    payoff = top_payoff(bundle)
    if payoff is not None:  # the payoff is reserved for the ending: never used as the hook or cut short
        psrc, pm = payoff
        chunks = [c for c in chunks if not (f"raw:{c[0]}" == psrc and c[1] < pm.end and c[2] > pm.start)]
        target = max(2.0, target - (pm.end - pm.start))
    if not chunks:
        v = bundle.raw[0]
        chunks = [(0, 0.0, min(v.tech.duration, target), 1.0)]

    hook = max(chunks, key=lambda c: c[3])
    if not any(v.audio.words for v in bundle.raw):  # no sentence boundaries known: keep the hook short
        hook_len = min(hook[2] - hook[1], max(brief.hook_deadline_s - 0.5, 1.0))
        hook = (hook[0], hook[1], round(hook[1] + hook_len, 3), hook[3])
    ordered = [hook] + [c for c in chunks if not (c[0] == hook[0] and c[1] < hook[2] and c[2] > hook[1])]

    total_avail = sum(c[2] - c[1] for c in ordered)
    speed = 1.0
    if total_avail > target * 1.05:
        # Too much material: keep the hook, then the best chunks in chronological order.
        body = sorted(ordered[1:], key=lambda c: -c[3])
        keep, acc = [], hook[2] - hook[1]
        for c in body:  # best first; a chunk that would overshoot is skipped so a shorter one can fill the gap
            if acc >= target * 0.97:
                break
            if acc + (c[2] - c[1]) > target * 1.05:
                continue
            keep.append(c)
            acc += c[2] - c[1]
        ordered = [hook] + sorted(keep, key=lambda c: (c[0], c[1]))
    elif total_avail < target * 0.9:
        speed = max(0.5, total_avail / target)

    whole_sentences = any(v.audio.words for v in bundle.raw)
    segs, acc = [], 0.0
    for i, (ri, a, b, _) in enumerate(ordered):
        dur = (b - a) / speed
        if whole_sentences and i and acc + dur > target * 1.05:
            continue  # a sentence that doesn't fit is skipped, never cut in half
        if acc + dur > target and not whole_sentences:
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
    if payoff is not None:
        psrc, pm = payoff
        segs.append(Segment(id="payoff", source=psrc, src_start=round(pm.start, 3), src_end=round(pm.end, 3),
                            role="payoff", callout_x=pm.subject_x, callout_y=pm.subject_y,
                            purpose=f"payoff: {pm.description[:80]}"))
    elif len(segs) > 2:
        segs[-1].role = "cta"
        segs[-1].on_screen_text = brief.cta[:60]

    look = Look()  # colour fidelity: the heuristic director never grades
    preset = brief.caption_style if brief.caption_style in ("bold_pop", "clean_minimal", "karaoke_highlight",
                                                            "beauty_soft", "edu_boxed") else "bold_pop"
    vibe = _vibe_for(" ".join(brief.tone or []) + " " + (brief.goal or "") + " " + (brief.platform or "") + " "
                     + brief.verbatim)
    caps = CaptionStyle(preset=preset, vibe=vibe, emphasis_words=_emphasis_words(bundle))
    if vibe == "ugc":
        caps = CaptionStyle(preset="pill_clean", vibe="ugc", uppercase=False, words_per_caption=7, size_pct=4.2,
                            position="lower_third", sfx=False)
    if previous:
        caps = previous.captions.model_copy()
    if report:  # react to failed checks
        for c in report.checks:
            if c.passed:
                continue
            if c.name == "hook_timing":
                segs[0].zoom = 1.25
                segs[0].transition_in = "zoom_punch"
            if c.name == "caption_readability":
                caps.size_pct = min(caps.size_pct + 1.0, 9)

    music_db = previous.music_volume_db if previous else -10.0
    fb = " ".join(user_feedback or []).lower()
    done: list[str] = []  # what the keyword rules changed, for feedback_applied
    if fb and segs:  # keyword understanding of feedback (the LLM director handles free-form feedback)
        rules = [
            (("hook", "punchier", "punch in", "punch-in"), "opening segment punched in (zoom 1.25 + zoom-punch transition)"),
            (("bigger", "larger"), "captions made bigger"),
            (("smaller",), "captions made smaller"),
            (("brighter", "too dark"), "brightness +0.05"),
            (("darker", "too bright"), "brightness -0.05"),
            (("more colour", "more color", "vibrant", "saturat"), "saturation +8%"),
            (("boring", "plain", "static", "fun", "vibe", "motion"), "livelier caption animations"),
            (("softer", "too loud", "quieter", "less music"), "music 3 dB softer"),
            (("louder", "more music", "too low", "too quiet", "can't hear", "cant hear", "not audible", "no music",
              "missing"), "music 3 dB louder"),
        ]
        for keys, what in rules:
            if not any(k in fb for k in keys):
                continue
            if keys[0] == "hook":
                segs[0].zoom, segs[0].transition_in = 1.25, "zoom_punch"
            elif keys[0] == "bigger" and "caption" in fb:
                caps.size_pct = min(caps.size_pct + 1.5, 10)
            elif keys[0] == "smaller" and "caption" in fb:
                caps.size_pct = max(caps.size_pct - 1.5, 3)
            elif keys[0] == "brighter":
                look.brightness = min(0.04, look.brightness + 0.05)
            elif keys[0] == "darker":
                look.brightness = max(-0.04, look.brightness - 0.05)
            elif keys[0] == "more colour":
                look.saturation = min(1.15, look.saturation * 1.08)
            elif keys[0] == "boring":
                caps.vibe = "fun" if caps.vibe in ("clean", "luxury", "emotional", "ugc") else "hype"
                if caps.preset == "pill_clean":
                    caps.preset = "bold_pop"
                caps.animations = []
            elif keys[0] == "softer" and "music" in fb:
                music_db = max(-15.0, music_db - 3.0)
            elif keys[0] == "louder" and "music" in fb:
                music_db = min(-6.0, music_db + 3.0)
            else:
                continue
            done.append((keys, what))

    # skills: motion + structure (testimonial/UGC stays clean: no camera moves or whips)
    for i, sg in enumerate(segs):
        dur = (sg.src_end - sg.src_start) / sg.speed
        if caps.vibe == "ugc":
            sg.zoom = 1.0
            continue
        if i and dur >= 3.5 and sg.zoom <= 1.01:
            sg.camera_move = "push_in" if i % 2 else "pull_out"
        if i and i % 4 == 0:
            sg.transition_in = "whip"
    if segs:
        segs[0].text_animation = "zoom_slam" if caps.vibe == "hype" else "pop_bounce"
        if bundle.raw and bundle.raw[0].tech.orientation == "landscape" and brief.aspect_ratio in ("9:16", "4:5"):
            for sg in segs:
                sg.reframe = "crop" if sg.zoom > 1.01 else sg.reframe
    if len(segs) > 2 and segs[-1].on_screen_text == brief.cta[:60]:
        segs[-1].on_screen_text = ""  # the CTA becomes an animated button instead
    mood = brief.music or _music_mood(caps.vibe)
    if previous:
        mood = previous.music_mood or mood
    t, beats = 0.0, []
    for s in segs:
        d = (s.src_end - s.src_start) / s.speed
        beats.append(TimelineBeat(t_start=round(t, 2), t_end=round(t + d, 2), energy="high" if s.role == "hook" else "medium",
                                  visual=f"{s.source} {s.src_start:.1f}-{s.src_end:.1f}s zoom {s.zoom}",
                                  audio="original voice" if s.keep_audio else "music", text=s.on_screen_text))
        t += d
    feedback_applied = []
    if user_feedback:
        from ..models import FeedbackChange
        for note in split_notes(user_feedback[-1]):
            low = note.lower()
            hits = [d for d in done if any(k in low for k in d[0])
                    and (d[0][0] not in ("bigger", "smaller") or "caption" in low)
                    and (d[0][0] not in ("softer", "louder") or "music" in low)]
            feedback_applied.append(FeedbackChange(
                note=note, change="; ".join(h[1] for h in hits) if hits else
                "not understood by the offline director (Claude is needed for free-form notes)"))
    return EditScript(title="Heuristic cut", concept="Strongest moment first, then the story in order, tightened.",
                      target_duration=target, aspect_ratio=brief.aspect_ratio, fps=bundle.raw[0].tech.fps or 30,
                      look=look, captions=caps, segments=segs, beats=beats,
                      music_mood=mood, music_source="auto", music_volume_db=music_db,
                      progress_bar=target >= 15 and caps.vibe != "ugc",
                      cta_card="" if (end_card.title or end_card.subtitle) else (brief.cta or "")[:30],
                      end_card=end_card, feedback_applied=feedback_applied,
                      skills_used=["hook_first", "silence_cut", "jump_cut_punch_in", "ken_burns", "kinetic_captions",
                                   "keyword_emphasis", "animated_headline", "sfx_design", "music_bed_ducking",
                                   "beat_sync", "dynamic_transitions", "progress_bar", "cta_end_card",
                                   "color_fidelity", "loudness_master", "payoff_ending"]
                                  + (["brand_end_card"] if end_card.title or end_card.subtitle else [])
                                  + (["ugc_clean_style"] if caps.vibe == "ugc" else []),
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


def _end_card_from_brief(bundle: AnalysisBundle):
    """Brand + CTA for the end card, from a website or brand mentioned in the brief (empty if none)."""
    import re

    from ..models import EndCard
    b = bundle.brief
    text = " ".join([b.cta, b.verbatim, b.goal])
    m = re.search(r"\b((?:www\.)?([a-z0-9-]+)\.(?:com|in|co|io|app|shop|store|co\.in|net|org))\b", text, re.I)
    if not m:
        return EndCard()
    site = m.group(1).lower().removeprefix("www.")
    brand = m.group(2).replace("-", " ").title()
    verbs = r"(?:create|get|shop|order|buy|try|download|visit|book|grab|discover|find|explore|join|start|make|design)"
    phrase = re.search(r"\b(" + verbs + r"\b[\w' ]{0,30}?\s(?:at|on|from|via)\s(?:www\.)?" + re.escape(site) + r")",
                       text, re.I)
    sub = (b.cta.strip() if b.cta.strip() and site in b.cta.lower() else
           phrase.group(1).strip()[0].upper() + phrase.group(1).strip()[1:] if phrase else f"Get yours at {site}")
    sub = re.sub(r"^(?:end with|ending with|end on|cta)\s*:?\s*", "", sub, flags=re.I)
    sub = sub[0].upper() + sub[1:] if sub else sub
    return EndCard(title=brand, subtitle=sub[:60])


def _vibe_for(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ("testimonial", "review", "unbox", "ugc", "customer", "kid", "child", "daughter", "son ",
                            "family", "storybook", "story book", "gift", "personalis", "personaliz")):
        return "ugc"
    for keys, vibe in ((("hype", "energetic", "bold", "sport", "gym", "sale"), "hype"),
                       (("luxury", "premium", "elegant", "beauty", "fashion"), "luxury"),
                       (("educat", "tutorial", "explain", "how to", "tips"), "educational"),
                       (("emotional", "story", "inspir", "heartfelt"), "emotional"),
                       (("minimal", "clean", "corporate", "professional"), "clean")):
        if any(k in t for k in keys):
            return vibe
    return "fun"


def _music_mood(vibe: str) -> str:
    return {"fun": "quirky upbeat", "hype": "hype energetic", "clean": "upbeat", "luxury": "luxury elegant",
            "educational": "chill", "emotional": "emotional cinematic"}.get(vibe, "upbeat")


_STOP = set("""a an the and or but so to of in on at for with from by is are was were be been it this that these those
i you he she we they me my your our their its as if then than just very really also not no yes do does did have has
had will would can could should about into over out up down more most some any all what which who when where why how
there here like get got go going one two""".split())


def _emphasis_words(bundle: AnalysisBundle) -> list[str]:
    """Pick words worth slamming: numbers, money, superlatives, then the longest uncommon words."""
    words = [w.word.strip(".,!?\"'") for v in bundle.raw for w in v.audio.words]
    strong = [w for w in words if any(ch.isdigit() for ch in w) or w.startswith(("$", "₹", "€", "£"))
              or w.lower() in {"free", "never", "best", "secret", "now", "new", "only", "save", "love", "wow",
                               "instantly", "guaranteed", "easy", "fast"}]
    rest = sorted({w for w in words if len(w) >= 7 and w.lower() not in _STOP}, key=lambda w: -len(w))
    out: list[str] = []
    for w in strong + rest:
        if w and w.lower() not in {x.lower() for x in out}:
            out.append(w)
        if len(out) >= 6:
            break
    return out
