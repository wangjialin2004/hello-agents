$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$webRoot = Join-Path $repoRoot "web"
Set-Location $webRoot

Write-Host ""
Write-Host "Starting hello-agents frontend on http://127.0.0.1:5173" -ForegroundColor Cyan
Write-Host "Working directory: $webRoot" -ForegroundColor DarkGray
Write-Host ""

npm run dev -- --host 127.0.0.1 --port 5173
