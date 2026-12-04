"""The editing-skills catalog.

Twenty-four techniques that the most-used Claude video skills and pro short-form editors rely on, each mapped to
something this engine actually executes. The director receives this catalog, picks the skills that fit the
video, applies them through the EditScript fields listed under `how`, and records them in `skills_used`.

Where the idea comes from (popular Claude Code skills, early 2026):
  * Remotion's official agent skill - programmatic motion graphics (animated captions, titles, progress bars,
    CTA cards) -> implemented natively in captions.py / renderer.py (no Node/Chrome render farm needed)
  * FFmpeg editing skills - trim, concat, overlays, speed, transitions, encoding presets -> renderer.py
  * "video-editing" (everything-claude-code) and OpusClip skills - silence/filler/retake cutting, hook-first
    structure, jump-cut punch-ins, captions -> director + analysis
  * video-toolkit style skills - platform export presets, loudness mastering, subtitle burn-in -> renderer.py
"""
from __future__ import annotations

SKILLS: list[dict] = [
    {"id": "hook_first", "name": "Hook-first restructure",
     "what": "Open on the single most arresting moment (claim, result, reaction), then tell the story.",
     "how": "segment order; first segment role='hook'", "when": "always for ads/reels"},
    {"id": "silence_cut", "name": "Silence & pause removal",
     "what": "Cut dead air and long pauses so speech flows tightly.",
     "how": "segments built only from speech_phrases; skip `silences`", "when": "talking footage"},
    {"id": "filler_retake_cut", "name": "Filler-word and retake removal",
     "what": "Drop um/uh and repeated takes, keep the best delivery.",
     "how": "exclude `fillers` and earlier copies of `repeated_phrases` from segments", "when": "talking footage"},
    {"id": "jump_cut_punch_in", "name": "Jump-cut punch-ins",
     "what": "Alternate framing between consecutive talking cuts so jump cuts feel intentional.",
     "how": "segment.zoom alternating 1.0 / 1.15-1.3", "when": "talking head with many cuts"},
    {"id": "ken_burns", "name": "Ken Burns camera moves",
     "what": "Slow push-in / pull-out / pan to bring static shots and B-roll to life.",
     "how": "segment.camera_move = push_in | pull_out | pan_left | pan_right", "when": "static or long shots"},
    {"id": "speed_ramp", "name": "Speed control",
     "what": "Speed up slow actions or process shots; slow down a hero moment.",
     "how": "segment.speed 0.25-4 (no audio pitch issue for music-only segments)", "when": "B-roll, demos"},
    {"id": "kinetic_captions", "name": "Kinetic motion-graphics captions",
     "what": "Animated word-timed captions with a rotating mix of animations, never static.",
     "how": "captions.vibe + captions.animations (pop_bounce, slide_up, drop_in, wiggle, highlight_box, "
            "word_reveal, fade_rise, zoom_slam, shake)", "when": "any video with speech"},
    {"id": "keyword_emphasis", "name": "Keyword emphasis",
     "what": "The 3-8 words that carry the message slam in big and centred with colour, shake and an impact sound.",
     "how": "captions.emphasis_words (exact words from the transcript)", "when": "key claims, numbers, offers"},
    {"id": "karaoke_highlight", "name": "Active-word highlight",
     "what": "The spoken word lights up (colour or highlighter box) as it is said.",
     "how": "captions.preset karaoke/bold_pop or animation highlight_box; captions.palette", "when": "talking heads"},
    {"id": "animated_headline", "name": "Animated hook headline",
     "what": "Bold on-screen headline that animates in during the hook (and at key beats).",
     "how": "segment.on_screen_text + text_animation/text_position/text_size_pct/text_highlight",
     "when": "first 3 seconds of ads"},
    {"id": "sfx_design", "name": "Sound design for motion",
     "what": "Pops, boings, whooshes, impacts, chimes synced to text and transitions, chosen by vibe.",
     "how": "captions.sfx + captions.sfx_volume_db (cues are automatic from animations)", "when": "fun/hype edits"},
    {"id": "music_bed_ducking", "name": "Music bed with ducking",
     "what": "Background music that dips under speech and swells in the gaps.",
     "how": "music_source + music_mood + music_volume_db (ducking automatic)", "when": "almost always"},
    {"id": "beat_sync", "name": "Beat-synced cuts",
     "what": "Music is phase-aligned so beats land on the cuts.",
     "how": "automatic with generated music; keep cut lengths near multiples of the beat", "when": "music-led edits"},
    {"id": "dynamic_transitions", "name": "Dynamic transitions",
     "what": "Whip pans, zoom punches, white flashes and fades at energy changes (sparingly).",
     "how": "segment.transition_in = whip | zoom_punch | flash | fade", "when": "section changes, reveals"},
    {"id": "impact_shake", "name": "Impact camera shake",
     "what": "A short shake on punchlines, reveals and big claims.",
     "how": "segment.shake = true (impact sound added automatically)", "when": "1-3 moments per video max"},
    {"id": "progress_bar", "name": "Retention progress bar",
     "what": "Thin animated bar showing how much is left; lifts completion rate on ads.",
     "how": "progress_bar = true", "when": "ads and tutorials over 15 s"},
    {"id": "cta_end_card", "name": "Animated CTA end card",
     "what": "Pulsing call-to-action button in the last seconds.",
     "how": "cta_card = 'Shop now' etc.", "when": "ads, anything with a brief.cta"},
    {"id": "smart_reframe", "name": "Smart vertical reframe",
     "what": "Reframe to 9:16 around the subject, or fit the whole shot over a blurred copy instead of cropping.",
     "how": "segment.zoom_center_x/y; segment.reframe = crop | blur_fill", "when": "landscape footage"},
    {"id": "color_fidelity", "name": "Colour & detail preservation",
     "what": "Keep the source's colour, contrast and HDR; never a softer or duller result.",
     "how": "automatic (look stays neutral unless the user asks)", "when": "always"},
    {"id": "payoff_ending", "name": "Story arc with the payoff kept intact",
     "what": "Find the emotional payoff (the hug, the laugh, 'my best book') by watching the whole clip and end the "
             "story on it, uncut, right before the brand card.",
     "how": "raw_footage[].moments (score 8+ must be used; the top payoff is the last story beat)",
     "when": "testimonials, reactions, UGC, any story"},
    {"id": "pointer_callouts", "name": "Pointer callouts",
     "what": "2-4 word benefit label in a translucent pill with a thin line to a dot on the subject.",
     "how": "segment.callout + callout_x/callout_y (subject point in the source frame)",
     "when": "product and feature moments, 2-4 per video"},
    {"id": "brand_end_card", "name": "Brand end card",
     "what": "Last frame blurs out, logo + brand + 'Create yours at site.com' fade in while the music swells.",
     "how": "end_card.title/subtitle/small (+ the user's logo upload); music_outro_swell",
     "when": "any brand, product or website"},
    {"id": "ugc_clean_style", "name": "Clean UGC testimonial style",
     "what": "Sentence-case captions that appear word by word with the current word in a white pill; no shakes, "
             "whips or cartoon sounds, so the real moment carries the ad.",
     "how": "captions.vibe 'ugc' + preset 'pill_clean'", "when": "testimonials, unboxings, kids/family, reviews"},
    {"id": "loudness_master", "name": "Platform loudness mastering",
     "what": "Mix voice, music and SFX and master to -14 LUFS / -1 dBTP like the platforms expect.",
     "how": "automatic", "when": "always"},
]

SKILL_IDS = [s["id"] for s in SKILLS]


def catalog() -> list[dict]:
    return SKILLS
