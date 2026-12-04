# AI Video Editor

Upload raw footage, reference videos you love, and a description of the video you want (typed or spoken). The system then runs five steps:

1. A 360° analysis of everything you gave it.
2. A director writes a second-by-second script.
3. The script is edited into a video.
4. The video is graded against guardrails and quality checks (including colour/contrast fidelity to your footage and audible background music).
5. **You review it.** The page shows the version, the grader's suggested fixes as checkboxes, and a notes box. Click **Make improved version** to run another round (your notes + the ticked suggestions), or **Approve**. You can look at and branch from any earlier version.
6. On approval, a coach agent learns from the project so the next one starts better.

Every edit gets: background music that dips under speech (the reference video's music when it is music, your upload, stock music, or an original generated track), motion-graphics captions with varied animations and sound effects picked by the video's vibe, and a catalogue of 24 editing skills (`app/pipeline/skills.py`) the director chooses from.

Story and brand (learned from a top-tier UGC ad edit):
- **Key moments**: the analysis watches the whole clip (a frame every ~1.5-2 s plus the timed transcript) and lists the hook, product and payoff moments. The strongest payoff (e.g. a child hugging the product and saying "my best book") is always kept, uncut, as the last story beat; a check fails any version that drops it.
- **Pointer callouts**: 2-4 word benefit labels pinned to the subject with a line and dot.
- **Brand end card**: the last frame blurs out while your logo (optional upload), brand and "Create yours at yoursite.com" fade in and the music swells.
- **Clean UGC style** for testimonials/kids/unboxings: sentence-case captions that appear as spoken with the current word in a white pill, no shakes or cartoon sounds.

Your notes always come first: they are the top of the director's prompt, the director must record what it changed for each note, a check fails any version that skipped one, and the page shows "What changed for your notes" plus whether Claude or the offline fallback made the version. The source's colour, contrast and HDR are preserved; intermediates are near-lossless and there is a single final encode.

The full design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Run it on your computer

**Mac:** open Terminal in this folder and run `./start.sh`
**Windows:** open PowerShell in this folder and run `powershell -ExecutionPolicy Bypass -File start.ps1`

The script installs what's missing (ffmpeg, Python packages), asks once for your Anthropic API key (stored only in a local `.env` file, never committed), starts the app and opens http://localhost:8000.

Manual alternative: `pip install -r requirements.txt`, put `ANTHROPIC_API_KEY=...` in `.env`, then `uvicorn app.main:app --port 8000`. Set `AVE_LLM=mock` to run offline with heuristics (the tests use this).

## Configuration (env vars)

| Var | Default | Meaning |
|---|---|---|
| `AVE_LLM_MODEL` | `claude-opus-5-5` | Model for every agent |
| `AVE_LLM_EFFORT` | `high` | Reasoning effort for the director |
| `AVE_PASS_THRESHOLD` | `90` | Score at which extra automatic re-edits stop |
| `AVE_MAX_ITERATIONS` | `1` | Versions made per round before asking you to review |
| `AVE_RENDER_CRF` | `16` | Final encode quality (lower = higher quality, bigger file) |
| `AVE_MAX_UPLOAD_BYTES` | 1 GB | Per-file upload limit |
| `AVE_DATA_DIR` | `./data` | Projects and learned playbook |
| `AVE_WHISPER_MODEL` | `small` | faster-whisper model size |
| `AVE_WHISPER_DOWNLOAD_TIMEOUT` | `900` | Seconds to wait for the speech model download before continuing without speech captions |
| `AVE_CAPTION_FONT_FILE` | bundled Inter | Path to a .ttf/.otf to use for captions |
| `AVE_ALLOW_UPSCALE`, `AVE_MAX_UPSCALE` | `1`, `2.0` | Upscale to platform size, capped |
| `KLING_ACCESS_KEY`, `KLING_SECRET_KEY` | — | Kling AI clip generation |
| `KLING_API_BASE`, `KLING_VIDEO_MODEL`, `KLING_MODE` | Singapore endpoint, `kling-v2-1`, `pro` | Kling options |
| `JAMENDO_CLIENT_ID` | — | Stock music when the user uploads none |
| `RUNWAY_API_KEY` (`RUNWAY_MODEL`, `RUNWAY_MAX_SECONDS`) | — (`gen4_aleph`, `5`) | Background replacement via Runway |

## Layout

```
app/
  main.py                 HTTP API + serves the web page
  models.py               typed contracts between agents
  media.py                ffmpeg/ffprobe + numpy frame metrics
  llm.py                  Claude structured-output client
  pipeline/captions.py    animated captions, headlines, CTA drawn with Pillow (works with any ffmpeg build)
  pipeline/audio_fx.py    original music generator + sound effects
  pipeline/skills.py      the 20 editing skills the director picks from
  assets/fonts/           bundled Inter font (OFL licence)
  providers/              transcription, link download, video generation, background replacement
  pipeline/
    analysis.py           STEP 1  360° analysis
    director.py           STEP 2  edit script
    renderer.py           STEP 3  execution
    evals.py              STEP 4  guardrails + graders
    learning.py           STEP 5  coach + playbook
    orchestrator.py       runs the loop, persists every artifact
web/                      the single page
tests/                    end-to-end test on synthetic footage
```
