# Start JARVIS in TEST MODE: no voice lock, no face check, no enrollment steps.
# Asked for by Gautam on 2026-10-04 for a 3-day test of what JARVIS does on
# his commands. "Hey Jarvis" or two claps pops the island; every voice runs.
# The voiceprint and faceprint are kept, only switched off. After the end
# date this falls back to the normal start (scripts/start_jarvis.ps1).
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"
$TestModeEnds = [datetime]"2026-10-07T23:59:59"

if ((Get-Date) -gt $TestModeEnds) {
    Write-Host "Test mode ended on $($TestModeEnds.ToString('d MMM')). Starting normally, with the voice lock and face check." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "start_jarvis.ps1")
    return
}

$host.UI.RawUI.WindowTitle = "JARVIS (TEST MODE)"
$env:JARVIS_VOICE_LOCK = "0"
$env:JARVIS_FACE_LOCK = "0"
Write-Host "`nTEST MODE until $($TestModeEnds.ToString('d MMM yyyy')): voice lock OFF, face check OFF." -ForegroundColor Yellow
Write-Host "Say 'Hey Jarvis' or clap twice, then give a command.`n" -ForegroundColor Cyan

# The island is its own Electron app; start it unless it is already up.
$islandUp = Get-CimInstance Win32_Process -Filter "Name='electron.exe'" |
    Where-Object { $_.CommandLine -match "shell=island" }
if (-not $islandUp) {
    Start-Process npm.cmd -ArgumentList "--prefix", "src/jarvis/ui/app", "run", "start:island" -WindowStyle Hidden
}
# Supervised: restarted after a crash, not after a clean exit (logs/supervisor.log).
python -m jarvis.supervise
Write-Host "`nJARVIS exited with code $LASTEXITCODE" -ForegroundColor Yellow
