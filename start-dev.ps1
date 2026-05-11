$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendScript = Join-Path $repoRoot "start-backend.ps1"
$frontendScript = Join-Path $repoRoot "start-frontend.ps1"

Write-Host ""
Write-Host "Opening backend and frontend dev servers..." -ForegroundColor Cyan
Write-Host ""

Start-Process -FilePath "powershell.exe" `
  -WorkingDirectory $repoRoot `
  -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy", "Bypass",
    "-File", "`"$backendScript`""
  )

Start-Process -FilePath "powershell.exe" `
  -WorkingDirectory $repoRoot `
  -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy", "Bypass",
    "-File", "`"$frontendScript`""
  )

Write-Host "Backend window:  http://127.0.0.1:8001" -ForegroundColor Green
Write-Host "Frontend window: http://127.0.0.1:5173" -ForegroundColor Green
Write-Host ""
