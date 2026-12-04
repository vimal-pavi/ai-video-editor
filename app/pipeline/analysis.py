"""STEP 1 — 360° analysis of raw footage, reference videos and the user's brief.

Three layers per video:
  1. Technical (ffprobe): resolution, fps, codec, bit depth, bitrate, audio format ...
  2. Signal (ffmpeg + numpy): shots/cuts, brightness, contrast, saturation, warmth, sharpness, noise,
     motion, black/frozen frames, loudness (LUFS/LRA/peak), silences, speech, fillers, repetitions.
  3. Semantic (Claude vision on one keyframe per shot): subjects, shot size, camera angle & movement,
     composition, lighting, background, on-screen text, products, energy, aesthetic/hook scores,
     caption style, transitions, graphics, color grade, narrative structure, hook, CTA, genre, vibe.
Then the brief is translated into editing parameters and a gap analysis is written.
"""
from __future__ import annotations

import logging
import statistics
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from .. import config, llm, media, providers
from ..models import (AnalysisBundle, AudioAnalysis, EditingBrief, GapAnalysis, Moment, Shot, ShotSemantics,
                      StyleAnalysis, VideoAnalysis)
from .learning import playbook_text

log = logging.getLogger("ave.analysis")


# ----------------------------------------------------------------------------------- signal layer
def analyze_signal(path: Path, kind: str, source: str, frames_dir: Path, progress=lambda msg: None) -> VideoAnalysis:
    tech = media.probe(path)
    frames, fps = media.sample_frames(path, config.SAMPLE_FPS)
    m = media.frame_metrics(frames)
    cut_idx = media.detect_cuts(m, fps)
    bounds = cut_idx + [len(frames)]
    shots: list[Shot] = []
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(len(cut_idx)):
        a, b = bounds[i], max(bounds[i + 1], bounds[i] + 1)
        start, end = a / fps, min(b / fps, tech.duration)
        sl = slice(a, b)
        mid = (start + end) / 2
        shots.append(Shot(
            index=i, start=round(start, 3), end=round(end, 3), duration=round(end - start, 3),
            brightness=round(float(m["brightness"][sl].mean()), 1),
            contrast=round(float(m["contrast"][sl].mean()), 1),
            saturation=round(float(m["saturation"][sl].mean()), 1),
            warmth=round(float(m["warmth"][sl].mean()), 1),
            sharpness=round(float(m["sharpness"][sl].mean()), 1),
            noise=round(float(m["noise"][sl].mean()), 2),
            motion=round(float(m["motion"][a + 1:b].mean()) if b - a > 1 else 0.0, 2),
            dominant_colors=media.dominant_colors(frames[(a + b) // 2]),
        ))
    # keyframes: one per shot, capped; long single shots get evenly spaced samples
    picks = _keyframe_times(shots, tech.duration)
    for j, (shot_i, t) in enumerate(picks):
        out = frames_dir / f"{Path(path).stem}_{j:03d}.jpg"
        try:
            media.extract_frame(path, t, out)
            if shots[shot_i].keyframe is None:
                shots[shot_i].keyframe = str(out)
        except media.MediaError as e:
            log.warning("keyframe failed at %.2f: %s", t, e)

    audio = AudioAnalysis()
    if tech.has_audio:
        audio = _analyze_audio(path, tech.duration, transcribe=True, progress=progress)

    style = _style_from_shots(shots, m, fps, tech.duration)
    return VideoAnalysis(kind=kind, source=source, path=str(path), tech=tech, shots=shots, audio=audio, style=style,
                         black_segments=media.detect_black(path), frozen_segments=media.detect_frozen(path))


def _keyframe_times(shots: list[Shot], duration: float) -> list[tuple[int, float]]:
    cap = config.MAX_KEYFRAMES_PER_VIDEO
    if len(shots) >= cap:
        idx = np.linspace(0, len(shots) - 1, cap).round().astype(int)
        return [(int(i), (shots[i].start + shots[i].end) / 2) for i in sorted(set(idx))]
    out = [(s.index, (s.start + s.end) / 2) for s in shots]
    spare = cap - len(out)
    if spare > 0 and duration > 0:
        for t in np.linspace(0, duration, spare + 2)[1:-1]:
            si = next((s.index for s in shots if s.start <= t < s.end), shots[-1].index)
            out.append((si, float(t)))
    return sorted(out, key=lambda x: x[1])


def _analyze_audio(path: Path, duration: float, transcribe: bool, progress=lambda msg: None) -> AudioAnalysis:
    loud = media.loudness(path)
    sil = media.detect_silences(path)
    silent = sum(b - a for a, b in sil)
    text, words = providers.transcribe(path, progress) if transcribe else ("", [])
    speech_minutes = max((duration - silent) / 60, 1e-6)
    return AudioAnalysis(
        **loud, silences=sil, speech_ratio=round(max(0.0, 1 - silent / max(duration, 1e-6)), 3),
        transcript=text, words=words,
        words_per_minute=round(len(words) / speech_minutes, 1) if words else None,
        filler_words=providers.find_fillers(words), repeated_phrases=providers.find_repeats(words),
    )


def _style_from_shots(shots: list[Shot], m: dict, fps: float, duration: float) -> StyleAnalysis:
    lens = [s.duration for s in shots] or [duration]
    cpm = (len(shots) - 1) / max(duration / 60, 1e-6)
    curve = []
    for w0 in np.arange(0, max(duration, 0.01), 5.0):
        curve.append(float(sum(1 for s in shots[1:] if w0 <= s.start < w0 + 5)))
    motion = m["motion"]
    k = int(3 * fps)
    hook_motion = float(motion[:k].mean() / max(motion.mean(), 1e-6)) if len(motion) else 0
    return StyleAnalysis(
        cuts_per_minute=round(cpm, 2), avg_shot_length=round(statistics.mean(lens), 2),
        median_shot_length=round(statistics.median(lens), 2), pacing_curve=curve,
        first_cut_at=shots[1].start if len(shots) > 1 else None, hook_window_motion=round(hook_motion, 2),
        overall_brightness=round(float(m["brightness"].mean()), 1),
        overall_saturation=round(float(m["saturation"].mean()), 1),
        overall_warmth=round(float(m["warmth"].mean()), 1), overall_contrast=round(float(m["contrast"].mean()), 1),
    )


# ----------------------------------------------------------------------------------- semantic layer
class _VisionOut(BaseModel):
    shots: list[ShotSemantics]
    summary: str
    caption_style: str
    caption_position: str
    transitions: list[str]
    graphics_and_overlays: list[str]
    color_grade: str
    music_and_sfx: str
    narrative_structure: str
    hook_description: str
    cta: str
    genre: str
    vibe: str


VISION_SYSTEM = """You are the footage analyst of a world-class AI video editing studio.
You receive keyframes (in time order, with timestamps and shot indices) plus measured signal data for ONE video.
Describe precisely what is in the footage and HOW it is shot, so that a director who cannot see the video
can plan an edit. Be concrete and visual. For a reference video, focus on the editing grammar worth copying
(hook, pacing, caption look, transitions, graphics, grade, sound). For raw footage, focus on usable moments,
quality problems and hook potential. Return one entry per shot index you were shown."""


def add_semantics(va: VideoAnalysis) -> VideoAnalysis:
    if not config.llm_enabled():
        va.summary = _heuristic_summary(va)
        return va
    content: list[dict] = []
    for s in va.shots:
        if s.keyframe:
            content.append({"type": "text", "text": f"Shot {s.index}: {s.start:.2f}s-{s.end:.2f}s"})
            content.append(llm.image_block(s.keyframe))
    signal = va.model_dump(include={"tech", "style", "black_segments", "frozen_segments"})
    signal["shots"] = [s.model_dump(exclude={"keyframe", "dominant_colors"}) for s in va.shots]
    signal["audio"] = va.audio.model_dump(exclude={"words", "filler_words"})
    content.append({"type": "text", "text": f"Video kind: {va.kind}. Source: {va.source}.\nMeasured signals:\n{signal}"
                                            f"\n\nLearned guidance:\n{playbook_text('analysis')}"})
    try:
        out = llm.structured(VISION_SYSTEM, content, _VisionOut, effort="medium")
    except llm.LLMUnavailable as e:
        log.warning("vision analysis unavailable: %s", e)
        va.summary = _heuristic_summary(va)
        return va
    va.semantics = out.shots
    va.summary = out.summary
    for f in ("caption_style", "caption_position", "transitions", "graphics_and_overlays", "color_grade",
              "music_and_sfx", "narrative_structure", "hook_description", "cta", "genre", "vibe"):
        setattr(va.style, f, getattr(out, f))
    return va


def _heuristic_summary(va: VideoAnalysis) -> str:
    t, s = va.tech, va.style
    return (f"{va.kind} video, {t.duration:.1f}s, {t.width}x{t.height} @ {t.fps:.0f}fps ({t.orientation}). "
            f"{len(va.shots)} shots, {s.cuts_per_minute:.0f} cuts/min, avg shot {s.avg_shot_length:.1f}s. "
            f"Brightness {s.overall_brightness:.0f}/255, saturation {s.overall_saturation:.0f}/255. "
            f"Speech ratio {va.audio.speech_ratio:.0%}, loudness {va.audio.integrated_lufs} LUFS.")


# ----------------------------------------------------------------------------------- moment layer
MOMENTS_SYSTEM = """You are the story editor of a top short-form ad studio. You get frames sampled every few seconds
across the WHOLE raw clip (with timestamps) and the timed transcript. Find the moments an editor must not miss:
- payoff: the emotional or satisfying climax (a hug, a laugh, a reveal, "my best book", "it worked!"),
  usually what the video should END on;
- hook: the most scroll-stopping opener (a surprising line, a striking visual, a strong claim);
- product_hero: the product clearly shown to camera / in use;
- emotional_peak / reaction: genuine smiles, excitement, surprise;
- intro (who/what), detail (close-ups that prove the product), cta.
Give each moment exact start/end seconds that include the full spoken phrase and the whole gesture (do not cut a
hug or a sentence short), a 0-10 score of how much the edit loses without it, the exact quote spoken, and where
the main subject is in the frame (subject_x/subject_y, 0-1) so graphics can point at it. Return 4-14 moments,
chronological. Be concrete: describe what is SEEN and HEARD."""


class _MomentsOut(BaseModel):
    moments: list[Moment]


_PAYOFF_WORDS = ("best", "love", "favourite", "favorite", "amazing", "wow", "awesome", "perfect", "beautiful",
                 "thank", "happy", "so good", "incredible", "obsessed", "worth", "finally", "my own")


def _phrases(va: VideoAnalysis, gap: float = 0.6) -> list[tuple[float, float, str]]:
    out, cur = [], []
    for w in va.audio.words:
        if cur and (w.start - cur[-1].end > gap or cur[-1].word.endswith((".", "?", "!"))):
            out.append((cur[0].start, cur[-1].end, " ".join(x.word for x in cur)))
            cur = []
        cur.append(w)
    if cur:
        out.append((cur[0].start, cur[-1].end, " ".join(x.word for x in cur)))
    return out


def heuristic_moments(va: VideoAnalysis) -> list[Moment]:
    """Transcript-only fallback: emotional/superlative lines are payoffs (late ones score higher), the first line
    is the intro, the punchiest early line is a hook candidate."""
    ph = _phrases(va)
    dur = max(va.tech.duration, 1e-6)
    out: list[Moment] = []
    for i, (a, b, text) in enumerate(ph):
        low = text.lower()
        hits = sum(k in low for k in _PAYOFF_WORDS)
        if hits:
            late = a / dur
            out.append(Moment(start=max(0.0, a - 0.3), end=min(dur, b + 1.2), kind="payoff",
                              score=min(10, 6 + hits + int(late > 0.6) * 2), description=f'says "{text}"',
                              quote=text))
        elif i == 0:
            out.append(Moment(start=max(0.0, a - 0.2), end=min(dur, b + 0.3), kind="intro", score=6,
                              description=f'opens with "{text}"', quote=text))
    return out


def _moment_frames(va: VideoAnalysis, frames_dir: Path, cap: int = 60) -> list[tuple[float, Path]]:
    dur = va.tech.duration
    step = max(1.5, dur / cap)
    out_dir = frames_dir / f"moments_{Path(va.path).stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    media.run(["ffmpeg", "-v", "error", "-y", "-i", va.path, "-vf", f"fps=1/{step:.3f},scale=384:-2",
               "-q:v", "5", str(out_dir / "m_%03d.jpg")], check=False)
    files = sorted(out_dir.glob("m_*.jpg"))
    return [(round(i * step, 2), f) for i, f in enumerate(files) if i * step < dur]


def find_moments(va: VideoAnalysis, frames_dir: Path) -> VideoAnalysis:
    """Watch the whole clip (a frame every ~1.5-2 s, not one per shot) and list the story moments."""
    if not config.llm_enabled():
        va.moments = heuristic_moments(va)
        return va
    frames = _moment_frames(va, frames_dir)
    if not frames:
        va.moments = heuristic_moments(va)
        return va
    content: list[dict] = []
    for t, f in frames:
        content.append({"type": "text", "text": f"t={t:.1f}s"})
        content.append(llm.image_block(f))
    lines = "\n".join(f"[{a:.2f}-{b:.2f}] {text}" for a, b, text in _phrases(va)) or "(no speech detected)"
    content.append({"type": "text", "text": f"Clip length {va.tech.duration:.1f}s.\nTimed transcript:\n{lines}"})
    try:
        out = llm.structured(MOMENTS_SYSTEM, content, _MomentsOut, effort="medium")
        dur = va.tech.duration
        va.moments = sorted([m.model_copy(update={"start": max(0.0, min(m.start, dur)), "end": max(0.0, min(m.end, dur)),
                                                  "score": max(0, min(10, m.score)),
                                                  "subject_x": min(max(m.subject_x, 0.0), 1.0),
                                                  "subject_y": min(max(m.subject_y, 0.0), 1.0)})
                             for m in out.moments if m.end > m.start], key=lambda m: m.start)
    except llm.LLMUnavailable as e:
        log.warning("moment finder unavailable: %s", e)
        va.moments = heuristic_moments(va)
    return va


# ----------------------------------------------------------------------------------- brief layer
BRIEF_SYSTEM = """You translate a creator's request (verbatim text or voice transcript, possibly vague or very
detailed) into precise video-editing parameters. Keep their verbatim wording. Fill every field you can infer
from the request, the platform conventions and the reference videos; list each inference in `assumptions`.
`explicit_requirements` must be atomic, checkable statements (e.g. "Total length is 18s ±1s",
"A hook happens by 3s", "Captions are bold, yellow keyword highlight"). Include requirements implied by the
references (pacing, caption look, grade) when the user said they want to look like them."""


class _BriefAndGaps(BaseModel):
    brief: EditingBrief
    gaps: GapAnalysis


def understand_brief(text: str, raw: list[VideoAnalysis], refs: list[VideoAnalysis]) -> tuple[EditingBrief, GapAnalysis]:
    if config.llm_enabled():
        ctx = {
            "user_request": text,
            "raw_footage": [_compact(v) for v in raw],
            "references": [_compact(v) for v in refs],
        }
        try:
            out = llm.structured(BRIEF_SYSTEM + "\nAlso write the gap analysis between the raw footage and the"
                                                " desired result.\n\nLearned guidance:\n" + playbook_text("analysis"),
                                 str(ctx), _BriefAndGaps, effort="medium")
            out.brief.verbatim = text
            return out.brief, out.gaps
        except llm.LLMUnavailable as e:
            log.warning("brief LLM unavailable: %s", e)
    return heuristic_brief(text, raw, refs)


def _compact(v: VideoAnalysis) -> dict:
    return {
        "source": v.source, "summary": v.summary, "tech": v.tech.model_dump(),
        "style": v.style.model_dump(), "transcript": v.audio.transcript[:4000],
        "shots": [{"i": s.index, "t": [s.start, s.end], "motion": s.motion, "sharp": s.sharpness,
                   "bright": s.brightness} for s in v.shots[:200]],
        "semantics": [s.model_dump() for s in v.semantics[:60]],
    }


def heuristic_brief(text: str, raw: list[VideoAnalysis], refs: list[VideoAnalysis]) -> tuple[EditingBrief, GapAnalysis]:
    import re

    t = text.lower()
    dur = None
    if (mm := re.search(r"(\d{1,3})\s*(?:-|\s)?(?:sec|second|s\b)", t)):
        dur = float(mm.group(1))
    elif (mm := re.search(r"(\d{1,2})\s*(?:min|minute)", t)):
        dur = float(mm.group(1)) * 60
    if dur is None and refs:
        dur = round(statistics.mean(r.tech.duration for r in refs), 1)
    if dur is None:
        dur = 30.0
    aspect = "16:9" if any(k in t for k in ("youtube video", "landscape", "16:9", "horizontal")) else "9:16"
    if "1:1" in t or "square" in t:
        aspect = "1:1"
    platform = next((p for k, p in [("meta ad", "meta_ads"), ("facebook", "meta_ads"), ("reel", "instagram_reels"),
                                    ("insta", "instagram_reels"), ("tiktok", "tiktok"), ("short", "youtube_shorts"),
                                    ("youtube", "youtube")] if k in t), "generic")
    tone = [w for w in ("quirky", "fun", "premium", "luxury", "educational", "emotional", "energetic", "calm",
                        "funny", "cinematic", "minimal") if w in t]
    hook = 3.0
    if (mm := re.search(r"hook[^.\d]{0,40}(\d)(?:st|nd|rd|th)?\s*(?:or\s*(\d))?", t)):
        hook = float(mm.group(2) or mm.group(1))
    caption = "beauty_soft" if "beauty" in t else "edu_boxed" if any(k in t for k in ("educat", "tutorial", "explain")) else "bold_pop"
    reqs = [f"Total length is {dur:.0f}s (±10%)", f"A hook happens by {hook:.0f}s", f"Aspect ratio is {aspect}"]
    if "caption" in t or "subtitle" in t or platform != "generic":
        reqs.append("Captions are burned in and readable")
    brief = EditingBrief(verbatim=text, goal=text[:140], platform=platform, target_duration=dur, aspect_ratio=aspect,
                         tone=tone, hook_deadline_s=hook, pacing="fast" if dur <= 45 else "medium",
                         caption_style=caption, explicit_requirements=reqs,
                         assumptions=["Heuristic brief parser used (no LLM configured)."])
    gaps = GapAnalysis()
    total_raw = sum(v.tech.duration for v in raw)
    if total_raw > dur * 1.5:
        gaps.items.append(f"Raw footage is {total_raw:.0f}s; must condense to {dur:.0f}s.")
    if raw and refs:
        rb, fb = statistics.mean(v.style.overall_brightness for v in raw), statistics.mean(v.style.overall_brightness for v in refs)
        rs, fs = statistics.mean(v.style.overall_saturation for v in raw), statistics.mean(v.style.overall_saturation for v in refs)
        if abs(rb - fb) > 15 or abs(rs - fs) > 15:
            gaps.needs_regrade = True
            gaps.items.append(f"Look differs from references (brightness {rb:.0f} vs {fb:.0f}, saturation {rs:.0f} vs {fs:.0f}).")
        rc, fc = statistics.mean(v.style.cuts_per_minute for v in raw), statistics.mean(v.style.cuts_per_minute for v in refs)
        if fc > rc * 1.5:
            gaps.items.append(f"References cut much faster ({fc:.0f}/min vs {rc:.0f}/min raw).")
    return brief, gaps


# ----------------------------------------------------------------------------------- entry point
def run_analysis(raw_paths: list[Path], ref_paths: list[tuple[Path, str]], brief_text: str, work: Path,
                 progress=lambda msg: None) -> AnalysisBundle:
    raws, refs = [], []
    for i, p in enumerate(raw_paths):
        progress(f"Analyzing raw footage {i + 1}/{len(raw_paths)}: signals")
        va = analyze_signal(p, "raw", p.name, work / "frames", progress)
        progress(f"Analyzing raw footage {i + 1}/{len(raw_paths)}: visual understanding")
        va = add_semantics(va)
        progress(f"Analyzing raw footage {i + 1}/{len(raw_paths)}: finding the key moments (hook, payoff, product)")
        raws.append(find_moments(va, work / "frames"))
    for i, (p, src) in enumerate(ref_paths):
        progress(f"Analyzing reference {i + 1}/{len(ref_paths)}")
        va = analyze_signal(p, "reference", src, work / "frames", progress)
        refs.append(add_semantics(va))
    progress("Understanding your brief")
    brief, gaps = understand_brief(brief_text, raws, refs)
    return AnalysisBundle(raw=raws, references=refs, brief=brief, gaps=gaps)
