"""Typed contracts passed between the agents.

Analysis (Step 1) -> EditScript (Step 2) -> render (Step 3) -> EvalReport (Step 4) -> Lessons (Step 5).
Every artifact is persisted as JSON in the project folder so each step can be re-run and audited.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- Step 1: 360° analysis


class TechSpec(BaseModel):
    """Container/stream level facts (ffprobe)."""
    duration: float
    width: int
    height: int
    fps: float
    aspect_ratio: str
    orientation: Literal["portrait", "landscape", "square"]
    video_codec: str = ""
    pix_fmt: str = ""
    bit_depth: int = 8
    color_space: str = ""
    color_transfer: str = ""   # e.g. bt709, arib-std-b67 (HLG, iPhone HDR), smpte2084 (PQ)
    color_primaries: str = ""
    color_range: str = ""
    video_bitrate_kbps: float = 0
    rotation: int = 0
    has_audio: bool = False
    audio_codec: str = ""
    audio_sample_rate: int = 0
    audio_channels: int = 0
    file_size_mb: float = 0


class Shot(BaseModel):
    """One continuous shot (between two detected cuts) with signal-level metrics."""
    index: int
    start: float
    end: float
    duration: float
    brightness: float  # 0-255 mean luma
    contrast: float  # luma std-dev
    saturation: float  # 0-255
    warmth: float  # (R-B) mean, + warm / - cool
    sharpness: float  # laplacian variance (focus / blur)
    motion: float  # mean abs frame difference (camera/subject movement energy)
    noise: float = 0  # high-frequency residual estimate
    dominant_colors: list[str] = []
    keyframe: Optional[str] = None  # path of representative frame


class ShotSemantics(BaseModel):
    """What a vision model sees in a shot's keyframe."""
    shot_index: int
    description: str
    subjects: list[str] = []
    people_count: int = 0
    talking_head: bool = False
    shot_size: str = ""  # ECU/CU/MCU/MS/MLS/WS/EWS
    camera_angle: str = ""  # eye-level/high/low/overhead/dutch
    camera_movement: str = ""  # static/handheld/pan/tilt/dolly/zoom
    composition: str = ""
    lighting: str = ""
    background: str = ""
    on_screen_text: str = ""
    products_or_brands: list[str] = []
    emotion_energy: str = ""
    aesthetic_score: int = Field(5, ge=0, le=10)
    hook_potential: int = Field(5, ge=0, le=10)
    broll_suitable: bool = False
    issues: list[str] = []  # e.g. "underexposed", "messy background", "out of focus"


class WordTiming(BaseModel):
    word: str
    start: float
    end: float


class AudioAnalysis(BaseModel):
    integrated_lufs: Optional[float] = None
    loudness_range: Optional[float] = None
    true_peak: Optional[float] = None
    silences: list[tuple[float, float]] = []
    speech_ratio: float = 0  # fraction of time not silent
    transcript: str = ""
    words: list[WordTiming] = []
    words_per_minute: Optional[float] = None
    filler_words: list[WordTiming] = []
    repeated_phrases: list[str] = []
    music_detected: Optional[bool] = None


class StyleAnalysis(BaseModel):
    """Editing grammar of a video (most important for references)."""
    cuts_per_minute: float
    avg_shot_length: float
    median_shot_length: float
    pacing_curve: list[float] = []  # cuts per 5s window over the video
    first_cut_at: Optional[float] = None
    hook_window_motion: float = 0  # motion energy in first 3s vs whole video
    overall_brightness: float = 0
    overall_saturation: float = 0
    overall_warmth: float = 0
    overall_contrast: float = 0
    # Filled by the vision model
    caption_style: str = ""
    caption_position: str = ""
    transitions: list[str] = []
    graphics_and_overlays: list[str] = []
    color_grade: str = ""
    music_and_sfx: str = ""
    narrative_structure: str = ""
    hook_description: str = ""
    cta: str = ""
    genre: str = ""
    vibe: str = ""


MomentKind = Literal["hook", "payoff", "emotional_peak", "product_hero", "reaction", "intro", "detail", "cta",
                     "other"]


class Moment(BaseModel):
    """A story-relevant moment found by watching the footage densely (not just one frame per shot)."""
    start: float
    end: float
    kind: MomentKind
    score: int = Field(description="0-10: how much the edit loses if this moment is cut")
    description: str = Field(description="what is seen and heard, e.g. 'girl hugs the book, says my best book'")
    quote: str = Field("", description="exact words spoken in this moment, if any")
    subject_x: float = Field(0.5, description="where the main subject is, 0=left 1=right of the source frame")
    subject_y: float = Field(0.5, description="where the main subject is, 0=top 1=bottom of the source frame")


class VideoAnalysis(BaseModel):
    kind: Literal["raw", "reference"]
    source: str  # filename or URL
    path: str
    tech: TechSpec
    shots: list[Shot]
    semantics: list[ShotSemantics] = []
    audio: AudioAnalysis
    style: StyleAnalysis
    summary: str = ""  # one-paragraph natural-language understanding of the video
    moments: list[Moment] = []  # dense, story-level moments (hook, payoff, product hero...)
    black_segments: list[tuple[float, float]] = []
    frozen_segments: list[tuple[float, float]] = []


class EditingBrief(BaseModel):
    """User's verbatim request translated into editing parameters."""
    verbatim: str
    goal: str = ""  # e.g. "Meta ad that drives app installs"
    platform: str = ""  # instagram_reels / tiktok / youtube_shorts / meta_ads / youtube / generic
    target_duration: Optional[float] = None
    aspect_ratio: str = "9:16"
    audience: str = ""
    tone: list[str] = []  # quirky, premium, educational...
    hook_deadline_s: float = 3.0
    pacing: str = ""  # fast / medium / slow / build-up
    caption_style: str = ""
    must_include: list[str] = []
    must_avoid: list[str] = []
    cta: str = ""
    music: str = ""
    look: str = ""  # lighting / colour wishes
    camera: str = ""  # camera angle / framing wishes
    ai_generation_ok: bool = True
    background_change_ok: bool = True
    explicit_requirements: list[str] = []  # atomic, checkable statements used by graders
    assumptions: list[str] = []  # what we inferred because the user did not say


class GapAnalysis(BaseModel):
    """Difference between what the raw footage is and what the user wants."""
    items: list[str] = []
    needs_generated_clips: bool = False
    needs_background_change: bool = False
    needs_regrade: bool = False


class AnalysisBundle(BaseModel):
    raw: list[VideoAnalysis]
    references: list[VideoAnalysis]
    brief: EditingBrief
    gaps: GapAnalysis


# --------------------------------------------------------------------------- Step 2: director's script

CaptionPreset = Literal["bold_pop", "clean_minimal", "karaoke_highlight", "beauty_soft", "edu_boxed", "pill_clean",
                        "none"]
Transition = Literal["cut", "fade", "flash", "zoom_punch", "whip"]
# Motion-graphics animations for captions and headlines (see pipeline/captions.py)
TextAnimation = Literal["pill_reveal", "pop_bounce", "slide_up", "drop_in", "zoom_slam", "wiggle", "fade_rise", "word_reveal",
                        "highlight_box", "shake", "pop", "fade", "none"]
CameraMove = Literal["none", "push_in", "pull_out", "pan_left", "pan_right"]
Vibe = Literal["fun", "hype", "clean", "luxury", "educational", "emotional", "ugc"]


class Look(BaseModel):
    brightness: float = Field(0.0, ge=-0.3, le=0.3)
    contrast: float = Field(1.0, ge=0.7, le=1.5)
    saturation: float = Field(1.0, ge=0.5, le=1.8)
    gamma: float = Field(1.0, ge=0.7, le=1.4)
    warmth: float = Field(0.0, ge=-0.3, le=0.3)  # + warmer, - cooler
    vignette: bool = False
    sharpen: float = Field(0.0, ge=0, le=1.5)


class CaptionStyle(BaseModel):
    preset: CaptionPreset = "bold_pop"
    font: str = "Inter"
    size_pct: float = Field(6.0, description="font size as % of output height")
    primary_color: str = "#FFFFFF"
    highlight_color: str = "#FFD400"
    outline_color: str = "#000000"
    position: Literal["top", "middle", "lower_third", "bottom"] = "lower_third"
    uppercase: bool = True
    words_per_caption: int = Field(3, ge=1, le=12)
    vibe: Vibe = Field("fun", description="drives animation mix, colour palette and sound effects")
    animations: list[TextAnimation] = Field(
        [], description="caption animations cycled group by group for variety; empty = chosen from the vibe")
    emphasis_words: list[str] = Field(
        [], description="key words (from the transcript) that get the big impact treatment: zoom_slam, centre, "
                        "highlight colour, shake, impact sound")
    palette: list[str] = Field([], description="extra highlight colours (#RRGGBB) rotated between caption groups")
    sfx: bool = Field(True, description="play sound effects when captions/headlines animate in")
    sfx_volume_db: float = Field(-9.0, description="sound effect level relative to full scale, -20..-3")


class Segment(BaseModel):
    """One beat of the final timeline, cut from a source (raw clip or generated clip)."""
    id: str
    source: str = Field(description="'raw:<n>' index into raw videos, or 'gen:<id>' for an AI generated clip")
    src_start: float
    src_end: float
    speed: float = Field(1.0, ge=0.25, le=4.0)
    zoom: float = Field(1.0, ge=1.0, le=2.0, description="punch-in factor, 1.0 = none")
    zoom_center_x: float = Field(0.5, ge=0, le=1)
    zoom_center_y: float = Field(0.45, ge=0, le=1)
    keep_audio: bool = True
    transition_in: Transition = "cut"
    role: str = Field("body", description="hook / setup / body / proof / payoff / cta / broll")
    on_screen_text: str = Field("", description="headline / overlay text (not captions)")
    text_position: Literal["top", "middle", "lower_third", "bottom"] = "middle"
    text_size_pct: float = Field(9.0, ge=3, le=16, description="headline height as % of frame height")
    text_animation: TextAnimation = "pop_bounce"
    text_highlight: list[str] = Field([], description="words of on_screen_text drawn in the highlight colour")
    camera_move: CameraMove = Field("none", description="slow Ken Burns move across the segment (static shots)")
    shake: bool = Field(False, description="short camera shake at the segment start (impact moments)")
    reframe: Literal["crop", "blur_fill"] = Field(
        "crop", description="crop = fill the frame (cuts edges); blur_fill = whole shot fitted over a blurred copy "
                            "(no crop, no upscale loss) for landscape footage in a vertical video")
    replace_background: bool = Field(False, description="apply the script's background_replacement to this segment "
                                                        "(segment must be <= 5s)")
    callout: str = Field("", description="2-4 word benefit label pinned to the subject with a pointer line and dot "
                                         "(e.g. 'Personalized Storybook'); empty = none")
    callout_x: float = Field(0.5, description="subject point in the SOURCE frame the pointer dot sits on, 0-1")
    callout_y: float = Field(0.5, description="subject point in the SOURCE frame the pointer dot sits on, 0-1")
    purpose: str = ""


class GeneratedClipRequest(BaseModel):
    id: str
    prompt: str
    duration: float
    style_reference: str = ""
    reason: str = ""


class EndCard(BaseModel):
    """Brand end card over a blurred freeze of the last frame (logo from the user's upload, if any)."""
    title: str = Field("", description="brand or product name; empty = no end card")
    subtitle: str = Field("", description="call to action, e.g. 'Create yours at talesberry.com'")
    small: str = Field("", description="small line under it (location, handle, offer); optional")
    seconds: float = Field(2.2, description="1.5-3")


class FeedbackChange(BaseModel):
    note: str = Field(description="one request from the user's notes, quoted")
    change: str = Field(description="exactly what was changed in this script to satisfy it (segments, times, fields)")


class TimelineBeat(BaseModel):
    t_start: float
    t_end: float
    visual: str
    audio: str
    text: str = ""
    energy: Literal["low", "medium", "high"] = "medium"


class EditScript(BaseModel):
    version: int = 1
    title: str = ""
    concept: str = ""
    target_duration: float
    aspect_ratio: str = "9:16"
    fps: float = 30
    look: Look = Look()
    captions: CaptionStyle = CaptionStyle()
    burn_captions: bool = True
    remove_silences: bool = True
    remove_fillers: bool = True
    music_mood: str = Field("", description="e.g. upbeat, chill, hype, quirky, emotional, cinematic, luxury")
    music_source: Literal["auto", "reference", "generated", "stock", "none"] = Field(
        "auto", description="auto = user upload > music from the reference video (if it is music, not speech) > "
                            "stock > generated music bed")
    music_volume_db: float = Field(-10, description="how many dB the music sits under the voice while someone speaks, -15..-6 (rises 7 dB between phrases)")
    progress_bar: bool = Field(False, description="thin animated progress bar (retention device for ads)")
    cta_card: str = Field("", description="text of an animated, pulsing call-to-action button at the end; empty = none")
    end_card: EndCard = EndCard()
    music_outro_swell: bool = Field(True, description="music rises to full level after the last spoken line and over "
                                                      "the end card")
    feedback_applied: list[FeedbackChange] = Field(
        [], description="on a revision: one entry per request in the user's notes, with the concrete change made")
    skills_used: list[str] = Field([], description="ids of editing skills from the skills catalog applied in this cut")
    segments: list[Segment]
    generated_clips: list[GeneratedClipRequest] = []
    background_replacement: str = ""  # prompt for a new background, empty = keep
    beats: list[TimelineBeat] = []  # the second-by-second screenplay
    director_notes: str = ""


# --------------------------------------------------------------------------- Step 4: evals


class CheckResult(BaseModel):
    name: str
    kind: Literal["guardrail", "grader"]
    passed: bool
    score: float  # 0-100
    weight: float = 1.0
    detail: str = ""
    fix: str = ""  # actionable instruction for the director when it fails
    data: dict = {}  # measured values (lets the director make numeric corrections)


class EvalReport(BaseModel):
    iteration: int
    overall: float
    guardrails_passed: bool
    checks: list[CheckResult]
    summary: str = ""


class GraderScore(BaseModel):
    criterion: str
    score: int = Field(ge=0, le=100)
    evidence: str
    fix: str = ""


class GraderOutput(BaseModel):
    scores: list[GraderScore]
    summary: str


# --------------------------------------------------------------------------- Step 5: self improvement


class Lesson(BaseModel):
    id: str = ""
    applies_to: Literal["analysis", "director", "grader", "renderer", "all"]
    lesson: str
    evidence: str = ""
    confidence: float = Field(0.5, ge=0, le=1)
    times_confirmed: int = 1
    created_from: str = ""  # project id


class CoachOutput(BaseModel):
    lessons: list[Lesson]
    retire_lesson_ids: list[str] = []
    notes: str = ""
