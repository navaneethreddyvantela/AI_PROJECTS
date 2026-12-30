$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Virtual environment not found. Run the setup commands in README.md first." -ForegroundColor Red
    exit 1
}
Set-Location $PSScriptRoot
& $python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
