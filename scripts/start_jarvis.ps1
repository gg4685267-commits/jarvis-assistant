# Start JARVIS: enroll the voice lock and face fallback if needed, test claps, then run.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"
$host.UI.RawUI.WindowTitle = "JARVIS"

if (-not (Test-Path "data\voiceprint.json")) {
    Write-Host "`n=== Step 1/4: record your voice for the voice lock ===`n" -ForegroundColor Cyan
    python -m jarvis.voice.enroll
} else {
    Write-Host "Voiceprint found - voice lock is on. (Re-record: python -m jarvis.voice.enroll)" -ForegroundColor Green
}

if (-not (Test-Path "data\faceprint.json")) {
    Write-Host "`n=== Step 2/4: scan your face (backup when your voice is not recognised) ===`n" -ForegroundColor Cyan
    python -m jarvis.perception.face_enroll
} else {
    Write-Host "Faceprint found - face fallback is on. (Re-scan: python -m jarvis.perception.face_enroll)" -ForegroundColor Green
}

Write-Host "`n=== Step 3/4: clap test - clap twice, half a second apart ===`n" -ForegroundColor Cyan
python -m jarvis.voice.clap

Write-Host "`n=== Step 4/4: starting JARVIS (first run asks 9 setup questions; A keeps all) ===`n" -ForegroundColor Cyan
python -m jarvis.main
Write-Host "`nJARVIS exited with code $LASTEXITCODE" -ForegroundColor Yellow
