# Start JARVIS at Windows login: no prompts and no calibration or clap steps,
# with the voice lock and face check ON (test mode ended 2026-10-07).
# Run by the "JARVIS" scheduled task that scripts/install_autostart.ps1 creates.
# start_jarvis.ps1 is still the way to start by hand; it runs the clap test,
# which would wait forever for claps at login.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"
$host.UI.RawUI.WindowTitle = "JARVIS"

# Two copies would fight over the mic, the hotkeys and the API port.
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
    Where-Object { $_.CommandLine -match "-m jarvis\.(supervise|main)" }
if ($running) {
    Write-Host "JARVIS is already running (pid $($running[0].ProcessId)); not starting a second copy." -ForegroundColor Yellow
    return
}

# Ollama starts at login too. Give it up to 90 s, so the first command
# does not fail on a model that is still loading.
$deadline = (Get-Date).AddSeconds(90)
while ((Get-Date) -lt $deadline) {
    try { Invoke-RestMethod "http://127.0.0.1:11434/api/version" -TimeoutSec 2 | Out-Null; break }
    catch { Start-Sleep -Seconds 3 }
}

# The island is its own Electron app; start it unless it is already up.
$islandUp = Get-CimInstance Win32_Process -Filter "Name='electron.exe'" |
    Where-Object { $_.CommandLine -match "shell=island" }
if (-not $islandUp) {
    Start-Process npm.cmd -ArgumentList "--prefix", "src/jarvis/ui/app", "run", "start:island" -WindowStyle Hidden
}

# Supervised: restarted after a crash, not after a clean exit (logs/supervisor.log).
python -m jarvis.supervise
Write-Host "`nJARVIS exited with code $LASTEXITCODE" -ForegroundColor Yellow
