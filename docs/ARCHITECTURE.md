# AI Video Editor: Architecture & Implementation Plan

Status: v0.1 MVP runs end to end on a single server. This document covers:
- the target architecture,
- which part of the MVP covers each requirement,
- the decisions that still need your input.

---

## 1. What the product does (requirements from the kickoff chat)

| # | Requirement | Where it lives |
|---|---|---|
| In | Raw footage, any size (≤1 GB to start); single or multiple files | Upload in `web/`, `POST /api/projects` (streamed to disk, 1 GB cap per file) |
| In | References: one or many, as files **or** links (Instagram etc.) | Same form; links fetched by `providers.fetch_reference` (yt-dlp) |
| In | Free-form description, text **or voice**, detailed or vague | Textarea + browser speech-to-text mic button |
| 1 | **360° analysis** of raw footage, references and the brief, frame by frame; content, style, camera, lighting, background… stored as context | `pipeline/analysis.py` → `analysis.json` |
| 1 | Find 30+ more data points pro editors use | §3 below (48 data points, all in `models.py`) |
| 1 | Translate the user's verbatim words into editing parameters | `EditingBrief` + `explicit_requirements` + `assumptions` |
| 2 | Director writes the exact script: what happens every second, visuals, background, music, captions, pacing, hook at 3–4 s | `pipeline/director.py` → `EditScript` (beats + segments) |
| 2 | List of factors that make the best script | §4 |
| 3 | Implement the script: captions styled by content/reference, remove pauses/silences/repetitions, condense 5 min to 20–30 s, AI-generated clips, background change, new angles/close-ups, motion graphics | `pipeline/renderer.py` + `providers/` |
| 4 | Evals and graders vs the plan, the user's expectations and the references; show each version to the user, who decides whether to run an improved round (their notes + ticked grader suggestions) or approve | `pipeline/evals.py`, loop in `orchestrator.py` |
| 4 | Guardrails: quality never drops (fps, resolution, sharpness), generated footage matches the raw footage | Guardrails in `evals.py`, enforced in the renderer too |
| 4 | Then show the user and take feedback | Web player + rating + feedback → revision loop |
| 5 | A separate agent watches every project and improves prompts and parameters on its own, like an employee who learns | `pipeline/learning.py` (coach + playbook) |
| UX | A simple web page in the browser | `web/index.html` |

---

## 2. System diagram

```
                ┌──────────────────────── Browser (simple web page) ────────────────────────┐
                │  Upload raw (≤1GB) · references (files/links) · brief (text/voice) · music │
                │  Live progress · iterations + scores · quality report · player · feedback  │
                └───────────────┬───────────────────────────────────────────▲───────────────┘
                                │ HTTPS (resumable upload in prod)          │ poll / SSE
                ┌───────────────▼───────────────────────────────────────────┴───────────────┐
                │ API (FastAPI)  projects · uploads · status · video stream · feedback       │
                └───────────────┬────────────────────────────────────────────────────────────┘
                                │ enqueue job
                ┌───────────────▼──────────── Orchestrator (job state machine) ─────────────┐
                │                                                                            │
   ┌────────────┴───────────┐   ┌──────────────────┐   ┌──────────────────┐   ┌────────────┴──────────┐
   │ STEP 1  360° ANALYSIS  │──▶│ STEP 2 DIRECTOR  │──▶│ STEP 3 RENDERER  │──▶│ STEP 4 EVALS          │
   │ tech: ffprobe          │   │ Claude (LLM)     │   │ ffmpeg + Pillow  │   │ guardrails (ffmpeg,   │
   │ signal: ffmpeg+numpy   │   │ EditScript JSON: │   │ cut/reframe/zoom │   │  numpy) + graders     │
   │  shots, color, motion, │   │  beats per sec,  │   │ speed/grade/fx   │   │ (deterministic +      │
   │  sharpness, loudness,  │   │  segments, look, │   │ captions (ASS)   │   │  Claude vision)       │
   │  silence, black/freeze │   │  captions, music,│   │ loudnorm, music  │   │ score ≥ 90 & all      │
   │ speech: Whisper words  │   │  gen clips, bg   │   │ providers: gen   │   │ guardrails pass?      │
   │ semantic: Claude vision│   │                  │   │  video, bg swap  │   │                       │
   │ brief → EditingBrief   │   │                  │   │                  │   │                       │
   └────────────┬───────────┘   └────────▲─────────┘   └──────────────────┘   └──────┬───────┬────────┘
                │                        │  no: failed checks + fixes (max N loops)  │       │ yes
                │                        └───────────────────────────────────────────┘       ▼
                │                                                              deliver to user → feedback
                │                                                              (feedback re-enters Step 2)
   ┌────────────▼──────────────────────────── STEP 5  COACH (self-improvement) ──────────────────────────┐
   │ reads full run log (brief, every script, every eval, fixes that worked, user feedback & rating)      │
   │ writes lessons per agent → versioned PLAYBOOK; tunes numeric params from outcomes                     │
   │ playbook is injected into analysis / director / grader / renderer prompts on the next project         │
   └──────────────────────────────────────────────────────────────────────────────────────────────────────┘
   Storage: project folder per job (inputs, frames, analysis.json, iter_N/{script,eval,final.mp4}, output.mp4)
            + playbook.json  (prod: S3/GCS objects + Postgres rows)
```

---

## 3. Step 1: the 360° analysis data points (48)

Each video (raw and reference) gets three layers. **Bold** marks data points beyond what was named in the chat.

**A. Technical (ffprobe)**
1. Duration 2. Resolution 3. **Aspect ratio & orientation** 4. Frame rate 5. **Codec** 6. **Bit depth / pixel format** 7. **Color space (SDR/HDR)** 8. **Bitrate** 9. **Rotation metadata** 10. **Audio codec / sample rate / channels**

**B. Signal (ffmpeg + numpy, measured per shot)**

11. **Shot boundaries (cut detection)**
12. **Shot length distribution / cuts per minute**
13. **Pacing curve** (cuts per 5 s window)
14. **Time of first cut**
15. Brightness / exposure
16. **Contrast**
17. **Saturation**
18. **Warmth (white balance)**
19. **Dominant colour palette**
20. **Sharpness / focus (Laplacian variance)**
21. **Noise level**
22. **Motion energy** (camera or subject movement)
23. **Hook-window motion** (first 3 s vs average)
24. **Black frames**
25. **Frozen frames**
26. **Integrated loudness (LUFS)**
27. **Loudness range**
28. **True peak**
29. Silences
30. **Speech ratio**
31. Transcript with **word timestamps**
32. **Words per minute**
33. **Filler words** (um/uh)
34. **Repeated phrases / retakes**

**C. Semantic (Claude vision on one keyframe per shot, plus signals and transcript)**

35. Subjects / objects
36. **People count / talking head**
37. **Shot size (ECU … EWS)**
38. Camera angle
39. **Camera movement**
40. **Composition**
41. Lighting
42. Background / setting
43. **On-screen text**
44. **Products / brands**
45. **Emotion / energy**
46. **Aesthetic score**
47. **Hook potential score**
48. **B-roll suitability**

Plus quality issues per shot, and, for references, the editing grammar: caption style and position, transitions, graphics and overlays, colour grade, music and SFX, narrative structure, hook description, CTA, genre and vibe.

**Brief understanding** (`EditingBrief`) covers:
- goal and platform
- duration and aspect ratio
- audience and tone
- hook deadline and pacing
- caption style, look, camera, music
- must-include and must-avoid items, and the CTA
- whether AI generation and background changes are allowed
- **atomic checkable requirements** (what the graders score)
- **assumptions** (shown to the user)

**Gap analysis** compares the raw footage with what the user wants: condensation needed, regrade, faster pacing, generated clips, background change.

Possible additions for v2:
- face/pose tracking for smart reframing
- beat detection on music
- OCR on reference captions (exact font, size, colour)
- per-word emphasis in speech
- scene-level aesthetic models

---

## 4. Step 2: factors the director weighs when writing the script

1. Objective and platform (ad vs organic vs tutorial; Reels/TikTok/Shorts/YouTube/Meta placement and safe zones)
2. Target length and aspect ratio
3. **Hook**: strongest visual, sound or line before the hook deadline (default 3 s for ads); pattern interrupts
4. Story arc: hook → setup → value/proof → payoff → CTA
5. Pacing curve: shot length, cut rhythm, energy rises and dips, matched to the references
6. Best takes: sharpest, best-lit, most expressive. Avoid fillers, retakes, black or frozen frames
7. Continuity and narrative sense: never cut mid-word, keep cause before effect
8. Framing variety: punch-ins, close-ups, B-roll, generated inserts
9. Captions: preset by genre (beauty, education, ads), words per caption, position, highlight colour, safe zones
10. On-screen text and headlines, and the CTA end card
11. Look: brightness, contrast, saturation, warmth, gamma, vignette, sharpen, matched to the references
12. Sound: voice clarity, music mood and level, ducking, SFX on cuts
13. Background: keep, clean up or replace
14. Brand constraints (colours, logo, fonts) and must-include/must-avoid items from the brief
15. Learned playbook lessons from earlier projects

The output is `EditScript`:
- `beats`: the second-by-second screenplay
- `segments`: exact cut list with speed, zoom, transitions, role and text
- `look`, `captions` and music settings
- `generated_clips` and `background_replacement`
- `director_notes`

---

## 5. Step 3: implementation (renderer) features

| Feature | MVP status | Technique |
|---|---|---|
| Frame-accurate cuts | ✅ | ffmpeg trim, re-encode |
| Remove silences / pauses | ✅ | silencedetect spans; director never selects silent ranges |
| Remove fillers / repetitions | ✅ when transcription is on | Whisper word timings; repeated n-gram detection |
| Condense long video into short | ✅ | Director picks best spans to hit the target length ±5 % |
| Reframe 16:9 → 9:16 / 1:1 / 4:5 | ✅ (centre or chosen point) | Crop around a chosen point; v2 adds face tracking |
| Punch-in close-ups / new "angles" | ✅ | Crop zoom 1.0–2.0, animated zoom-punch transition |
| Speed ramps / slow-mo | ✅ constant per segment | setpts + atempo |
| Colour fidelity | ✅ | Source colour/contrast/HDR preserved; look stays neutral unless asked; `color_fidelity` guardrail fails any duller/softer version |
| Transitions | ✅ cut / fade / flash / zoom-punch / whip | plus impact shake and Ken Burns camera moves |
| Captions styled by content | ✅ 5 presets × 6 vibes × 11 animations (pop-bounce, slide-up, drop-in, zoom-slam, wiggle, highlight box, word reveal…) | Drawn with Pillow (bundled Inter font), overlaid by ffmpeg; emphasis words slam in centred; no libass needed |
| Headlines / CTA end card / progress bar | ✅ | Animated, Pillow overlay |
| Music bed + ducking + loudness standard | ✅ reference music, upload, stock, or generated original | sidechain ducking under speech, beat-phase aligned to cuts, master −14 LUFS / −1 dBTP |
| Sound effects | ✅ | pops, boings, whooshes, impacts, chimes synced to captions and transitions, chosen by vibe (`audio_fx.py`) |
| AI-generated clips | 🔌 adapter ready, **provider not chosen** | Veo / Runway / Kling / Luma (decision D3) |
| Background replacement | 🔌 adapter ready, **provider not chosen** | Matting (e.g. RVM / SAM 2) + generated plate (decision D4) |

**Quality rules enforced while rendering, not just checked afterwards:**
- Every iteration re-renders from the original files, so there is no generation loss.
- Never upscale beyond the source's crop.
- Never exceed the source fps.
- Near-lossless intermediates (CRF 10, PCM audio) and a single final encode (CRF 16 H.264, or 10-bit HEVC for HDR sources), 48 kHz AAC.

---

## 6. Step 4: evals, guardrails and the loop

**Guardrails.** All must pass. If any fails, the score is capped below 90.
- `fps_preserved`
- `resolution_target`: platform size (e.g. 1080×1920); upscaling is allowed but capped at 2× (decision D7)
- `sharpness_retained`: same crop/zoom applied to the source frame vs the output frame. Ratio must be ≥ 0.8.
- `audio_present_and_synced`
- `loudness_standard`
- `no_black_or_frozen`
- `generated_clips_consistent`: the AI grader also checks that added material is not higher or lower quality than the footage.

**Graders.** Weighted 0–100.
- Deterministic graders:
  - `duration_match`
  - `hook_timing`
  - `pacing_match` (vs references)
  - `look_match` (vs references, with measured numbers fed back)
  - `caption_coverage`
- AI grader (Claude vision on ~16 output frames, plus the brief, script, references and timeline) gives one score per **explicit requirement**, plus:
  - hook strength
  - reference style match
  - caption style and readability
  - story coherence
  - visual consistency
  - professional polish

Each score comes with evidence and a concrete fix.

**The loop works like this:**
1. Render, then evaluate.
2. If the overall score is ≥ 90 and every guardrail passes, deliver.
3. Otherwise, the director gets the failed checks and their fixes and writes version N+1. This repeats up to `AVE_MAX_ITERATIONS` (default 4), or stops early when the director has nothing left to change.
4. If no version passes, the best one is shown, clearly labelled with its remaining issues.
5. User feedback starts a new round from the best script.

---

## 7. Step 5: self-improvement (the coach)

After each delivery and after each feedback round, the **coach** agent reads the whole run log:
- the brief
- every script version
- every eval report
- which fixes moved the score
- the user's feedback and rating

It writes **lessons** into a versioned **playbook** (`data/playbook.json`). Each lesson:
- targets one agent (analysis, director, grader or renderer)
- has a confidence
- has a confirmation counter (confidence rises when the lesson is confirmed again)
- can be retired

Every agent's prompt includes its lessons on the next project. This is the "after 3–4 projects you don't have to say much" behaviour, and it needs no model retraining.

Numeric statistics are also tracked: iterations to pass, first-attempt vs final score, which checks fail most, and ratings. These are the KPIs for whether the system is actually improving.

**v2 roadmap for learning:**
1. Per-user / per-brand playbooks, alongside the global one.
2. A/B testing of playbook versions: route a share of projects to the candidate and promote it if first-pass score and ratings improve.
3. Automatic prompt optimisation against a frozen eval set of past projects (regression-safe).
4. Learn preference models from accepted vs rejected cuts.
5. Optionally, ingest real ad performance data (Meta Ads API) so learning optimises for CTR/ROAS, not just grader scores.

---

## 8. Technology choices: pros and cons

| Decision | Choice | Why | Trade-off / alternative |
|---|---|---|---|
| Brain of all agents | **Claude (Anthropic API)**, structured outputs (Pydantic), vision | One model for vision, planning, grading and coaching. Strict JSON contracts between agents. Long context fits whole analyses | Cost per project is roughly a few dollars at high effort. A cheaper model could handle graders later, measured against evals. Gemini can ingest whole videos natively; worth A/B testing for Step 1 |
| Video engine | **ffmpeg + Pillow text layer** | Free, fastest, frame-accurate, every codec, scriptable | Complex motion graphics are harder → add Remotion in v2 |
| Speech | **faster-whisper** (local, word timestamps) | Accurate, free, no data leaves the server | Needs GPU for speed. Hosted alternatives: Deepgram, AssemblyAI (diarisation) |
| Shot/scene metrics | Own numpy metrics | Zero dependencies, transparent | PySceneDetect / TransNetV2 are more accurate on dissolves |
| Generated clips | Pluggable adapter | Market moves monthly | Must choose: Google Veo, Runway, Kling, Luma (cost, quality, licence) |
| Background | Pluggable adapter | | Options: Runway, or self-host RVM/SAM 2 + image-gen plate |
| Web | FastAPI + vanilla JS page | Simple, one process, no build step | Move to Next.js when the UI grows |
| Jobs | In-process thread pool | Zero infra for the MVP | Prod: Redis/Celery or Cloud Tasks; GPU workers autoscaled |
| Storage | Local disk | Simple | Prod: S3/GCS + signed URLs + resumable (tus) upload for 1 GB files; Postgres for projects |

**Production deployment (target):**
- **Front end:** Vercel/Cloud Run serves the API and web page.
- **Uploads:** object storage (S3/GCS) with direct, resumable browser uploads.
- **Jobs:** a queue (Redis/SQS) feeds CPU workers (ffmpeg) and a GPU worker pool (Whisper, matting).
- **Data:** Postgres for projects and the playbook.
- **Monitoring:** OpenTelemetry tracing per step, and a cost dashboard per project.
- **Auth and billing:** Clerk/Auth0 for login, Stripe for billing.

---

## 9. Implementation plan

| Phase | Scope | Owner | Status |
|---|---|---|---|
| 0 | Requirements and architecture (this doc) | Claude | ✅ |
| 1 | MVP: upload → analysis → director → render → eval loop → deliver → feedback → coach; web page | Claude | ✅ runs end to end (offline heuristic mode tested; LLM mode needs API key) |
| 2 | Connect real keys: Claude, Whisper model download; first real-footage tests, tune prompts and thresholds | Claude, **needs D1, D2** | next |
| 3 | Deploy to a URL you can open from any browser (auth, storage, queue) | Claude, **needs D6** | |
| 4 | Generated clips + background replacement providers | Claude, **needs D3, D4** | |
| 5 | Motion-graphics templates, music library, face-aware reframing, OCR of reference captions | Claude | |
| 6 | Learning v2: per-brand playbooks, A/B of playbook versions, regression eval set | Claude | |

---

## 10. Decisions

| ID | Decision | Status |
|---|---|---|
| D1 | Anthropic API key | Received. Live runs verified. Must be added as `ANTHROPIC_API_KEY` on the hosting environment |
| D2 | Budget per video | Approved (estimate $1–4 per project) |
| D3 | AI clips | **Kling**, adapter built (`app/providers/kling.py`); needs `KLING_ACCESS_KEY` / `KLING_SECRET_KEY` |
| D4 | Background replacement | Parked. Runway adapter exists but is inactive (no key); director never plans background swaps |
| D5 | Music | User upload + stock (Jamendo adapter, non-commercial-clause tracks excluded); needs `JAMENDO_CLIENT_ID` |
| D6 | GitHub repo + hosting | Repo: `vimal-pavi/ai-video-editor` (to be created by owner); hosting still open |
| D7 | Upscaling | Approved: upscale to platform size, capped at 2×, gated by the sharpness guardrail |
| D8 | Instagram link fallback | Approved: failed links are reported in the UI with a request to upload the file |
