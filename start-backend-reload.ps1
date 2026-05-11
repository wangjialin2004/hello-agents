$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repoRoot

function Resolve-BackendPython {
  $candidates = @()

  if ($env:PYTHON_BACKEND_EXE) {
    $candidates += $env:PYTHON_BACKEND_EXE
  }

  $candidates += @(
    "C:\Users\wangjialin\AppData\Local\Programs\Python\Python313\python.exe",
    "python",
    "py -3.13"
  )

  foreach ($candidate in $candidates | Select-Object -Unique) {
    try {
      if ($candidate -like "* *") {
        $probe = & cmd /c "$candidate -c ""import uvicorn, sys; print(sys.executable)"""
      } else {
        $probe = & $candidate -c "import uvicorn, sys; print(sys.executable)"
      }

      if ($LASTEXITCODE -eq 0 -and $probe) {
        return ($probe | Select-Object -First 1).Trim()
      }
    } catch {
      continue
    }
  }

  throw "Could not find a Python interpreter with uvicorn installed. Set PYTHON_BACKEND_EXE or install uvicorn."
}

$pythonExe = Resolve-BackendPython

Write-Host ""
Write-Host "Starting hello-agents backend on http://127.0.0.1:8001" -ForegroundColor Cyan
Write-Host "Working directory: $repoRoot" -ForegroundColor DarkGray
Write-Host "Reload mode: on (can be flaky on Windows)" -ForegroundColor Yellow
Write-Host "Python: $pythonExe" -ForegroundColor DarkGray
Write-Host ""

& $pythonExe -m uvicorn hello_agents.web:app --host 127.0.0.1 --port 8001 --reload
