param(
    [string]$V9Root = "C:\PROJECTS\navaneethgpt_v9",
    [string]$PythonExe = "",
    [switch]$MigrateV9,
    [switch]$InstallNeural,
    [switch]$InstallOCR
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location -LiteralPath $Root
if (-not (Test-Path ".\backend\app\main.py")) { throw "Run this script from the v10 project." }
if ([IO.Path]::GetFullPath($Root).TrimEnd('\') -eq [IO.Path]::GetFullPath($V9Root).TrimEnd('\')) { throw "v10 must be in a separate folder." }
function Assert-Exit([string]$Message) {
    if ($LASTEXITCODE -ne 0) { throw $Message }
}
$OldEnv = Join-Path $V9Root ".env"
$OldLines = @()
if (Test-Path -LiteralPath $OldEnv) { $OldLines = @(Get-Content -LiteralPath $OldEnv) }
if ($MigrateV9) {
    $OldData = Join-Path $V9Root "data"
    if (-not (Test-Path (Join-Path $OldData "navaneethgpt.db"))) { throw "Cannot find the standard v9 data folder. Do not migrate custom data paths automatically." }
    # Stop v9 before invoking this script: a running DB/index must not be copied.
    $listeners = @(Get-NetTCPConnection -State Listen -LocalPort 8001 -ErrorAction SilentlyContinue)
    if ($listeners.Count -gt 0) { throw "Port 8001 is running. Stop the old backend before copying its data." }
    $custom = $OldLines | Where-Object { $_ -match '^\s*(NAVANEETH_DATA_DIR|NAVANEETH_DB_PATH)\s*=' -and $_ -notmatch '=\s*$' }
    $qdrantCustom = $OldLines | Where-Object { $_ -match '^\s*QDRANT_LOCAL_PATH\s*=' -and $_ -notmatch '^\s*QDRANT_LOCAL_PATH\s*=\s*["'']?data[/\\]qdrant_local["'']?\s*(#.*)?$' }
    if ($custom -or $qdrantCustom) { throw "v9 uses custom storage settings. Migrate manually into a separate v10 data directory." }
    $existing = @(Get-ChildItem -LiteralPath ".\data" -Force | Where-Object { $_.Name -ne ".gitkeep" })
    if ($existing.Count -gt 0) { throw "v10 data is not empty. Migration stopped to prevent overwriting." }
    Get-ChildItem -LiteralPath $OldData -Force | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination ".\data" -Recurse -Force
    }
    Write-Host "Copied v9 data into v10. Original files were not changed."
}
if (-not (Test-Path ".\.env")) {
    Copy-Item ".\.env.example" ".\.env"
    # Copy only relevant settings, never old absolute storage paths.
    $importKeys = @("GROQ_API_KEY", "GROQ_MODEL")
    if ($MigrateV9) { $importKeys += @("JWT_SECRET_KEY", "RAG_EMBEDDING_MODEL", "RAG_EMBEDDING_BACKEND", "RAG_CHUNK_SIZE", "RAG_CHUNK_OVERLAP") }
    foreach ($line in $OldLines) {
        if ($line -match '^\s*([A-Z_]+)\s*=' -and $importKeys -contains $Matches[1]) {
            Add-Content -LiteralPath ".\.env" -Value $line -Encoding UTF8
        }
    }
    Write-Host "Created v10 .env. Existing Groq settings copied if available; values not displayed."
}
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    if (-not $PythonExe) {
        $candidate = Join-Path $V9Root ".venv-flashrank\Scripts\python.exe"
        if (Test-Path -LiteralPath $candidate) { $PythonExe = $candidate }
    }
    if ($PythonExe) { & $PythonExe -m venv .venv }
    else { & py -3.12 -m venv .venv }
    Assert-Exit "Could not create a Python 3.12 virtual environment."
}
$Python = Join-Path $Root ".venv\Scripts\python.exe"
& $Python -m pip install -r requirements-reranker.txt
Assert-Exit "Backend dependency installation failed."
if ($InstallNeural) {
    & $Python -m pip install -r requirements-fastembed.txt
    Assert-Exit "Optional neural embedding installation failed."
    Write-Host "FastEmbed installed. Existing copied hash indexes keep their original backend."
}
if ($InstallOCR) {
    & $Python -m pip install -r requirements-ocr.txt
    Assert-Exit "Optional OCR Python dependencies failed."
    Write-Host "OCR Python dependencies installed. Install Tesseract separately, then set OCR_ENABLED=1 in .env."
}
& $Python -m pip check
Assert-Exit "Backend packages have conflicting requirements."
& $Python -m unittest discover -s tests -p test_citation_retry.py
Assert-Exit "Citation regression tests failed."
& $Python -m unittest discover -s tests -p test_v10.py
Assert-Exit "v10 regression tests failed."
Push-Location ".\frontend"
try {
    & npm.cmd install --no-audit --no-fund
    Assert-Exit "Frontend dependency installation failed."
    & node --test tests/researchClient.test.mjs
    Assert-Exit "Frontend stream parser regression tests failed."
    & npm.cmd run build
    Assert-Exit "Frontend build failed."
} finally { Pop-Location }
Write-Host "V10 SETUP COMPLETE. Start the backend and frontend in separate terminals." -ForegroundColor Green
