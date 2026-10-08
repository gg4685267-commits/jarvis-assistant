# Make JARVIS start by itself 30 s after you log in to Windows.
#   install:  powershell -File scripts\install_autostart.ps1
#   remove:   powershell -File scripts\install_autostart.ps1 -Remove
# Creates the Task Scheduler task "JARVIS", which runs scripts\autostart_jarvis.ps1
# in a minimized window. Closing that window stops JARVIS.
param([switch]$Remove)
$ErrorActionPreference = "Stop"
$name = "JARVIS"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false
    Write-Host "Auto-start removed."
    return
}

$root = Split-Path $PSScriptRoot -Parent
$script = Join-Path $PSScriptRoot "autostart_jarvis.ps1"
$user = "$env:USERDOMAIN\$env:USERNAME"

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Minimized -File `"$script`"" `
    -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$trigger.Delay = "PT30S"   # let the audio devices and Ollama come up first
# Interactive: JARVIS needs your desktop session for the mic, screen and hotkeys.
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Force `
    -Description "Starts JARVIS (crash-restarting supervisor) at login. Remove: scripts\install_autostart.ps1 -Remove" | Out-Null
Write-Host "Auto-start installed: JARVIS starts 30 s after you log in."
