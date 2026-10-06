# Start JARVIS: calibrate ears + voice lock and enroll the face fallback if needed, test claps, then run.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"
$host.UI.RawUI.WindowTitle = "JARVIS"

$calibrated = $false
if (-not (Test-Path "data\voice_calibration.json")) {
    # Room noise, mic, claps, your voice (healthy + optional sick-voice takes), singing,
    # then voice lock v2 with a measured report. First build takes several minutes.
    Write-Host "`n=== Step 1/4: calibrate - room, mic, claps, your voice, voice lock v2 ===`n" -ForegroundColor Cyan
    python -m jarvis.voice.calibrate
    $calibrated = $true
} else {
    Write-Host "Calibration found. (Redo: python -m jarvis.voice.calibrate  |  sick-voice take: python -m jarvis.voice.enroll --state congested)" -ForegroundColor Green
}

if (-not (Test-Path "data\faceprint.json")) {
    Write-Host "`n=== Step 2/4: scan your face (backup when your voice is not recognised) ===`n" -ForegroundColor Cyan
    python -m jarvis.perception.face_enroll
} else {
    Write-Host "Faceprint found - face fallback is on. (Re-scan: python -m jarvis.perception.face_enroll)" -ForegroundColor Green
}

if (-not $calibrated) {
    Write-Host "`n=== Step 3/4: clap test - clap twice, half a second apart ===`n" -ForegroundColor Cyan
    python -m jarvis.voice.clap
}

Write-Host "`n=== Step 4/4: starting JARVIS (first run asks 9 setup questions; A keeps all) ===`n" -ForegroundColor Cyan
# Supervised: restarted after a crash, not after a clean exit (logs/supervisor.log).
python -m jarvis.supervise
Write-Host "`nJARVIS exited with code $LASTEXITCODE" -ForegroundColor Yellow
