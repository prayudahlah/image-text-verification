# Menjalankan Backend (FastAPI :8000) & Frontend (React Vite :5173) secara bersamaan
$ErrorActionPreference = "Stop"
$DeployDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Memulai Backend FastAPI di http://127.0.0.1:8000 (memuat model IndoBERT + CLIP)..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory (Join-Path $DeployDir "backend") `
    -NoNewWindow `
    -PassThru

try {
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        if ($backendProc.HasExited) {
            throw "Backend FastAPI berhenti dengan exit code $($backendProc.ExitCode)."
        }
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Seconds 1
        }
    }

    if (-not $ready) {
        throw "Backend FastAPI belum siap di port 8000 setelah 90 detik."
    }

    Write-Host "Backend siap! Memulai Frontend React di http://localhost:5173 ..." -ForegroundColor Green
    Set-Location (Join-Path $DeployDir "frontend")
    npm run dev
} finally {
    if ($backendProc -and !$backendProc.HasExited) {
        Stop-Process -Id $backendProc.Id -Force
    }
}
