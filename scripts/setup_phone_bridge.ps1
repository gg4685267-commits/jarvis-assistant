<#
.SYNOPSIS
    Install Android platform-tools and verify the JARVIS phone bridge.

.DESCRIPTION
    The phone bridge needs exactly one thing on this machine: `adb`. No APK,
    no Android Studio, no signing key, nothing installed on the phone beyond
    a Developer-options toggle.

    This script downloads Google's official platform-tools zip, extracts it,
    and runs the §29 health chain against whatever phone is attached.

    It asks before downloading anything and before touching PATH, and it
    prints plainly what USB debugging grants before you enable it - because
    that authorisation is broad and permanent until revoked, and a setup
    script that glosses over it is doing the user a disservice.

.EXAMPLE
    .\scripts\setup_phone_bridge.ps1
    .\scripts\setup_phone_bridge.ps1 -InstallDir C:\platform-tools -AddToPath
#>

[CmdletBinding()]
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\Android\platform-tools",
    [switch]$AddToPath,
    [switch]$Yes
)

$ErrorActionPreference = 'Stop'
$ToolsUrl = 'https://dl.google.com/android/repository/platform-tools-latest-windows.zip'

function Confirm-Step([string]$Question) {
    if ($Yes) { return $true }
    $answer = Read-Host "$Question [y/N]"
    return $answer -match '^[Yy]'
}

function Find-Adb {
    $onPath = Get-Command adb -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    foreach ($candidate in @(
            $env:ADB_PATH,
            (Join-Path $InstallDir 'adb.exe'),
            "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe",
            'C:\platform-tools\adb.exe')) {
        if ($candidate -and (Test-Path $candidate)) { return $candidate }
    }
    return $null
}

Write-Host ''
Write-Host 'JARVIS phone bridge setup' -ForegroundColor Cyan
Write-Host '=========================' -ForegroundColor Cyan

# ---- 1. adb ---------------------------------------------------------------

$adb = Find-Adb
if ($adb) {
    Write-Host "adb already present: $adb" -ForegroundColor Green
}
else {
    Write-Host ''
    Write-Host 'adb was not found. It is a ~10 MB download from Google:'
    Write-Host "  $ToolsUrl"
    Write-Host "It will be extracted to: $InstallDir"
    if (-not (Confirm-Step 'Download and extract platform-tools?')) {
        Write-Host 'Nothing downloaded. Install it yourself and re-run.' -ForegroundColor Yellow
        exit 1
    }

    $parent = Split-Path -Parent $InstallDir
    if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }

    $zip = Join-Path $env:TEMP 'platform-tools.zip'
    Write-Host 'Downloading...'
    Invoke-WebRequest -Uri $ToolsUrl -OutFile $zip -UseBasicParsing
    Write-Host 'Extracting...'
    Expand-Archive -Path $zip -DestinationPath $parent -Force
    Remove-Item $zip -Force -ErrorAction SilentlyContinue

    $adb = Find-Adb
    if (-not $adb) {
        Write-Host 'Extraction finished but adb.exe is still not where expected.' -ForegroundColor Red
        exit 1
    }
    Write-Host "Installed: $adb" -ForegroundColor Green
}

$env:ADB_PATH = $adb

if ($AddToPath) {
    $dir = Split-Path -Parent $adb
    $current = [Environment]::GetEnvironmentVariable('Path', 'User')
    if ($current -notlike "*$dir*") {
        if (Confirm-Step "Add $dir to your user PATH permanently?") {
            [Environment]::SetEnvironmentVariable('Path', "$current;$dir", 'User')
            Write-Host 'PATH updated. Open a new terminal for it to take effect.' -ForegroundColor Green
        }
    }
    else {
        Write-Host 'Already on PATH.' -ForegroundColor Green
    }
}
else {
    Write-Host ''
    Write-Host "Not touching PATH. Set ADB_PATH=$adb, or re-run with -AddToPath."
}

# ---- 2. what you are about to authorise ------------------------------------

Write-Host ''
Write-Host 'Before you enable USB debugging - what it grants' -ForegroundColor Yellow
Write-Host '------------------------------------------------'
Write-Host 'Authorising this computer gives it everything `adb shell` can do:'
Write-Host '  - place calls, read call state, read the notification shade'
Write-Host '  - install and uninstall apps, read logs, tap the screen'
Write-Host 'That is the same access Android Studio has. It is broad, and it'
Write-Host 'lasts until you revoke it.'
Write-Host ''
Write-Host 'Revoke any time: Developer options > "Revoke USB debugging'
Write-Host 'authorisations". Unplugging the cable also ends the session.'
Write-Host ''
Write-Host 'JARVIS uses it for: dialling, call/audio state, notifications,'
Write-Host 'and launching apps. Message bodies are not stored by default.'
Write-Host ''
Write-Host 'On the phone:'
Write-Host '  1. Settings > About phone > tap "Build number" 7 times'
Write-Host '  2. Settings > System > Developer options > USB debugging = ON'
Write-Host '  3. Plug in a DATA cable (not charge-only), unlock the screen'
Write-Host '  4. Tap "Allow" on the prompt, tick "Always allow"'
Write-Host ''

if (-not (Confirm-Step 'Done all that? Check the connection now?')) {
    Write-Host "Re-run when ready:  python -m jarvis.phone --describe" -ForegroundColor Yellow
    exit 0
}

# ---- 3. verify -------------------------------------------------------------

Write-Host ''
Write-Host 'Attached devices:' -ForegroundColor Cyan
& $adb devices

Write-Host ''
Write-Host 'Running the JARVIS health chain...' -ForegroundColor Cyan
$env:PYTHONPATH = 'src'
python -m jarvis.phone --describe

Write-Host ''
Write-Host 'Next steps' -ForegroundColor Cyan
Write-Host '  Watch what the phone reports:'
Write-Host '    $env:PYTHONPATH="src"; python -m jarvis.phone --watch 30'
Write-Host '  Place one verified test call (use YOUR OWN second number):'
Write-Host '    $env:PYTHONPATH="src"; python -m jarvis.phone --call +91XXXXXXXXXX'
Write-Host '  Go wireless once USB works:'
Write-Host "    & '$adb' tcpip 5555 ;  & '$adb' connect <phone-ip>:5555"
Write-Host ''
Write-Host 'Then add your contacts phone numbers to config/contacts.json,'
Write-Host 'so "call Rahul" has a number to dial:'
Write-Host '    { "id": "rahul", "name": "Rahul Sharma", "aliases": ["rahul"],'
Write-Host '      "phone": "+91XXXXXXXXXX", "channels": ["whatsapp", "phone"] }'
Write-Host ''
