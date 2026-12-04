# AI Video Editor

Upload raw footage, reference videos you love, and a description of the video you want (typed or spoken). The system then runs five steps:

1. A 360° analysis of everything you gave it.
2. A director writes a second-by-second script.
3. The script is edited into a video.
4. The video is graded against guardrails and quality checks, and re-edited until it scores at least 90 %.
5. A coach agent learns from every project so the next one starts better.

You only see the video after it passes the quality checks. Then you can rate it or ask for changes.

The full design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Run it

Requirements: Python 3.11+, ffmpeg with libass (`apt install ffmpeg`).

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...        # powers analysis, director, graders and coach
# optional: pip install faster-whisper   (speech-to-text for captions and filler/repeat removal)
# optional: pip install yt-dlp           (reference links)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000.

To run the whole pipeline offline with heuristics instead of the LLM, set `AVE_LLM=mock`. Tests use this mode.

## Configuration (env vars)

| Var | Default | Meaning |
|---|---|---|
| `AVE_LLM_MODEL` | `claude-opus-5-5` | Model for every agent |
| `AVE_LLM_EFFORT` | `high` | Reasoning effort for the director |
| `AVE_PASS_THRESHOLD` | `90` | Score needed before showing the user |
| `AVE_MAX_ITERATIONS` | `4` | Max automatic re-edits per round |
| `AVE_MAX_UPLOAD_BYTES` | 1 GB | Per-file upload limit |
| `AVE_DATA_DIR` | `./data` | Projects and learned playbook |
| `AVE_WHISPER_MODEL` | `small` | faster-whisper model size |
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
