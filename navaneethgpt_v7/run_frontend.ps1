$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "frontend")
if (-not (Test-Path (Join-Path (Get-Location) "node_modules"))) {
    Write-Host "Node dependencies are not installed. Run: npm install" -ForegroundColor Yellow
    exit 1
}
npm run dev
