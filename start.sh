#!/usr/bin/env bash
# One-command start for Mac / Linux:  ./start.sh
set -e
cd "$(dirname "$0")"

if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "Installing ffmpeg with Homebrew..."; brew install ffmpeg
  else
    echo "ffmpeg is missing. Install Homebrew from https://brew.sh then run this script again."; exit 1
  fi
fi
PY=$(command -v python3 || true)
if [ -z "$PY" ]; then echo "Python 3 is missing. Install it from https://www.python.org/downloads/ and run again."; exit 1; fi

if [ ! -d .venv ]; then echo "Creating Python environment (first run only)..."; "$PY" -m venv .venv; fi
source .venv/bin/activate
echo "Installing dependencies (first run takes a few minutes)..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

if ! grep -q "^ANTHROPIC_API_KEY=" .env 2>/dev/null; then
  echo
  read -r -s -p "Paste your Anthropic API key (input hidden), then press Enter: " KEY; echo
  echo "ANTHROPIC_API_KEY=$KEY" >> .env
  chmod 600 .env
  echo "Saved to .env on this computer only."
fi

echo
echo "Starting AI Video Editor at http://localhost:8000  (press Ctrl+C to stop)"
( sleep 3; command -v open >/dev/null && open http://localhost:8000 || true ) &
exec python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
