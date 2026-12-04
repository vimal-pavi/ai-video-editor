#!/usr/bin/env bash
# One-command start for Mac / Linux:  ./start.sh
set -e
cd "$(dirname "$0")"

if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "Installing ffmpeg with Homebrew (on older macOS this compiles from source and can take 30-60 minutes)..."; brew install ffmpeg
  else
    echo "ffmpeg is missing. Install Homebrew from https://brew.sh then run this script again."; exit 1
  fi
fi
# Need Python 3.10+ (the Mac's built-in python3 is often 3.9)
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
    PY=$(command -v "$c"); break
  fi
done
if [ -z "$PY" ]; then
  if command -v brew >/dev/null 2>&1; then
    echo "Installing Python 3.12 with Homebrew..."; brew install python@3.12; PY="$(brew --prefix)/bin/python3.12"
  else
    echo "Python 3.10+ is missing. Install Homebrew from https://brew.sh then run this script again."; exit 1
  fi
fi
echo "Using $("$PY" --version)"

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
