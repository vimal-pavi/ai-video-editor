# One-command start for Windows (PowerShell):  powershell -ExecutionPolicy Bypass -File start.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  Write-Host "Installing ffmpeg with winget..."
  winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
  Write-Host "ffmpeg installed. Close this window, open a new PowerShell window and run start.ps1 again."
  exit 0
}
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
  Write-Host "Installing Python with winget..."
  winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
  Write-Host "Python installed. Close this window, open a new PowerShell window and run start.ps1 again."
  exit 0
}
if (-not (Test-Path .venv)) { Write-Host "Creating Python environment (first run only)..."; python -m venv .venv }
& .\.venv\Scripts\Activate.ps1
Write-Host "Installing dependencies (first run takes a few minutes)..."
python -m pip install -q --upgrade pip
pip install -q -r requirements.txt

if (-not ((Test-Path .env) -and (Select-String -Path .env -Pattern "^ANTHROPIC_API_KEY=" -Quiet))) {
  $sec = Read-Host "Paste your Anthropic API key (input hidden), then press Enter" -AsSecureString
  $key = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
  Add-Content -Path .env -Value "ANTHROPIC_API_KEY=$key"
  Write-Host "Saved to .env on this computer only."
}

Write-Host ""
Write-Host "Starting AI Video Editor at http://localhost:8000  (press Ctrl+C to stop)"
Start-Job { Start-Sleep 3; Start-Process "http://localhost:8000" } | Out-Null
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
