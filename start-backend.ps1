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

function Stop-HelloAgentsBackendProcesses {
  $targets = Get-CimInstance Win32_Process |
    Where-Object {
      $_.CommandLine -and $_.CommandLine -like '*uvicorn*hello_agents.web:app*'
    }

  foreach ($target in $targets) {
    try {
      Stop-Process -Id $target.ProcessId -Force -ErrorAction Stop
      Write-Host "Stopped existing backend process $($target.ProcessId)" -ForegroundColor Yellow
    } catch {
      Write-Host "Failed to stop existing backend process $($target.ProcessId): $($_.Exception.Message)" -ForegroundColor Yellow
    }
  }
}

function Test-BackendHealth {
  try {
    $response = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8001/api/health -TimeoutSec 3
    return $response.StatusCode -eq 200
  } catch {
    return $false
  }
}

function Assert-BackendPortAvailable {
  $listener = Get-NetTCPConnection -LocalPort 8001 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $listener) {
    return
  }

  if (Test-BackendHealth) {
    Write-Host ""
    Write-Host "hello-agents backend is already running on http://127.0.0.1:8001" -ForegroundColor Green
    Write-Host "No need to start another backend instance." -ForegroundColor DarkGray
    Write-Host ""
    exit 0
  }

  $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $($listener.OwningProcess)" |
    Select-Object -First 1 ProcessId, Name, CommandLine

  if ($processInfo -and $processInfo.CommandLine -and $processInfo.CommandLine -like '*uvicorn*hello_agents.web:app*') {
    return
  }

  throw "Port 8001 is already in use by process $($listener.OwningProcess). Please free the port and try again."
}

Stop-HelloAgentsBackendProcesses
Start-Sleep -Milliseconds 500
Assert-BackendPortAvailable
$pythonExe = Resolve-BackendPython

Write-Host ""
Write-Host "Starting hello-agents backend on http://127.0.0.1:8001" -ForegroundColor Cyan
Write-Host "Working directory: $repoRoot" -ForegroundColor DarkGray
Write-Host "Reload mode: off (more stable on Windows)" -ForegroundColor DarkGray
Write-Host "Python: $pythonExe" -ForegroundColor DarkGray
Write-Host ""

& $pythonExe -m uvicorn hello_agents.web:app --host 127.0.0.1 --port 8001
