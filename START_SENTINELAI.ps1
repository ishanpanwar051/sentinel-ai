$ErrorActionPreference = "Stop"

$srcDir = "D:\fraud detection system\frontend\src"
$webDir = "D:\sentinel_tmp\sentinel-ai-web"
$apiDir = "D:\fraud detection system"
$uvicorn = "D:\sentinel_venv\Scripts\uvicorn.exe"

Write-Host "=== SentinelAI Launcher ===" -ForegroundColor Cyan

if (-not (Test-Path $uvicorn)) {
    Write-Host "ERROR: Missing uvicorn at $uvicorn" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

if (-not (Test-Path "$webDir\node_modules")) {
    Write-Host "ERROR: Missing node_modules at $webDir\node_modules" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "[1/3] Syncing 8-screen React source..." -ForegroundColor Yellow
Copy-Item -Path "$srcDir\*" -Destination "$webDir\src" -Recurse -Force
Copy-Item -Path "D:\fraud detection system\frontend\index.html" -Destination "$webDir\index.html" -Force

$psExe = (Get-Process -Id $PID).Path

Write-Host "[2/3] Starting FastAPI Backend (port 8001)..." -ForegroundColor Yellow
$apiCmd = "`$env:TMP='D:\sentinel_tmp'; `$env:TEMP='D:\sentinel_tmp'; `$env:PYTHONDONTWRITEBYTECODE='1'; `$env:MLFLOW_DISABLE_AGENT_HINT='1'; `$env:CORS_ORIGIN_REGEX='^https://sentinel-ai.*\.vercel\.app`$'; Set-Location '$apiDir'; & '$uvicorn' backend.app.main:app --host 127.0.0.1 --port 8001"
Start-Process $psExe -ArgumentList "-NoExit", "-Command", $apiCmd

Write-Host "[3/3] Starting React Vite UI (port 5173)..." -ForegroundColor Yellow
$uiCmd = "`$env:TMP='D:\sentinel_tmp'; `$env:TEMP='D:\sentinel_tmp'; `$env:VITE_API_BASE_URL='http://127.0.0.1:8001'; Set-Location '$webDir'; npm run dev -- --host 127.0.0.1 --port 5173"
Start-Process $psExe -ArgumentList "-NoExit", "-Command", $uiCmd

Write-Host "Waiting for http://127.0.0.1:5173 ..." -ForegroundColor Yellow
for ($i = 0; $i -lt 25; $i++) {
    try {
        $u = Invoke-WebRequest -Uri "http://127.0.0.1:5173" -UseBasicParsing -TimeoutSec 2
        if ($u.StatusCode -eq 200) {
            Start-Process "http://127.0.0.1:5173"
            Write-Host "SentinelAI is LIVE at http://127.0.0.1:5173" -ForegroundColor Green
            exit 0
        }
    } catch {}
    Start-Sleep -Seconds 1
}
Write-Host "Check the two opened PowerShell windows for any startup message or error." -ForegroundColor Yellow
Read-Host "Press Enter to close launcher"
