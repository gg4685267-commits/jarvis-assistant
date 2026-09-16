<#
.SYNOPSIS
    Set up the local WhatsApp bridge that JARVIS sends through.

.DESCRIPTION
    Replaces the Playwright/GUI send path with a local process that addresses a
    JID directly. The GUI path types into whichever conversation is focused,
    which is how a message intended for Gautam reached his mother's chat on
    2026-09-11. Addressing a JID removes that class of failure; it does not
    remove the confirmation gate, which stays on regardless.

    This script does the parts that can be automated. It CANNOT do the QR scan -
    that needs your phone, and it is the step that authorises the bridge to act
    as your WhatsApp Web session. Read the warning it prints before scanning.

.NOTES
    Nothing here is destructive. It clones into .\vendor\whatsapp-mcp, builds a
    Go binary, and starts it in the foreground so you can see the QR code.
#>

[CmdletBinding()]
param(
    [string]$VendorDir = "$PSScriptRoot\..\vendor",
    [string]$Repo = "https://github.com/lharries/whatsapp-mcp",
    [switch]$SkipClone
)

$ErrorActionPreference = "Stop"

function Write-Step($text) { Write-Host "`n=== $text ===" -ForegroundColor Cyan }
function Write-Warn($text) { Write-Host "  ! $text" -ForegroundColor Yellow }
function Write-Ok($text)   { Write-Host "  + $text" -ForegroundColor Green }

Write-Step "Checking prerequisites"

$missing = @()
foreach ($cmd in @("git", "go")) {
    $found = Get-Command $cmd -ErrorAction SilentlyContinue
    if ($null -eq $found) { $missing += $cmd } else { Write-Ok "$cmd -> $($found.Source)" }
}

if ($missing.Count -gt 0) {
    Write-Warn "Missing: $($missing -join ', ')"
    Write-Host ""
    Write-Host "  Go:  https://go.dev/dl/   (or: winget install GoLang.Go)"
    Write-Host "  Git: https://git-scm.com/ (or: winget install Git.Git)"
    Write-Host ""
    Write-Host "Install what is missing, open a new shell, and run this again."
    exit 1
}

$bridgeDir = Join-Path $VendorDir "whatsapp-mcp"

if (-not $SkipClone) {
    Write-Step "Fetching the bridge"
    if (Test-Path $bridgeDir) {
        Write-Ok "Already present at $bridgeDir - leaving it alone."
        Write-Host "    (re-run with -SkipClone to skip this check entirely)"
    } else {
        if (-not (Test-Path $VendorDir)) {
            New-Item -ItemType Directory -Path $VendorDir -Force | Out-Null
        }
        Write-Host "  Cloning $Repo ..."
        git clone --depth 1 $Repo $bridgeDir
        if ($LASTEXITCODE -ne 0) { Write-Warn "Clone failed."; exit 1 }
        Write-Ok "Cloned to $bridgeDir"
    }
}

Write-Step "Locating the Go bridge"

$goModule = Get-ChildItem -Path $bridgeDir -Filter "go.mod" -Recurse -ErrorAction SilentlyContinue |
            Select-Object -First 1
if ($null -eq $goModule) {
    Write-Warn "No go.mod found under $bridgeDir."
    Write-Warn "The repo layout may have changed. Look for the Go bridge directory yourself,"
    Write-Warn "then run 'go run main.go' inside it."
    exit 1
}
$goDir = $goModule.Directory.FullName
Write-Ok "Go module at $goDir"

Write-Step "READ THIS BEFORE SCANNING"
Write-Host ""
Write-Warn "The QR code about to appear links this bridge to your WhatsApp account."
Write-Warn "Once scanned, any process that can reach the bridge's port can send messages"
Write-Warn "as you, without further prompting from WhatsApp."
Write-Host ""
Write-Host "  What that means in practice:"
Write-Host "   - the bridge listens on localhost only; do not expose that port"
Write-Host "   - it writes a local SQLite copy of your message history"
Write-Host "   - JARVIS's own confirmation gate still applies to every send"
Write-Host "     (send_message is in ALWAYS_CONFIRM_CATEGORIES - no permission"
Write-Host "      level and no confidence score can make a send automatic)"
Write-Host "   - to revoke: WhatsApp on your phone -> Linked Devices -> log out"
Write-Host ""

$answer = Read-Host "Continue and start the bridge? (y/N)"
if ($answer -notmatch '^[Yy]') {
    Write-Host "Stopped. Nothing was started."
    exit 0
}

Write-Step "Starting the bridge (Ctrl+C to stop)"
Write-Host "  A QR code will appear. Scan it with WhatsApp -> Linked Devices."
Write-Host "  Leave this window open - the bridge must stay running to send."
Write-Host ""

Push-Location $goDir
try {
    go run .
} finally {
    Pop-Location
}

Write-Step "Next"
Write-Host "  Verify JARVIS can see it, from the repo root:"
Write-Host ""
Write-Host '      $env:PYTHONPATH="src"; python -m jarvis.tools.whatsapp --describe' -ForegroundColor White
Write-Host ""
Write-Host "  That prints the bridge's real HTTP status and SQLite schema, and says"
Write-Host "  OK or NOT READY. If it reports an unrecognised schema, the guesses in"
Write-Host "  BridgeContract (src/jarvis/tools/whatsapp.py) need correcting to match"
Write-Host "  what it printed - that mismatch is expected until verified once."
Write-Host ""
Write-Host "  Then try a resolve without sending:"
Write-Host ""
Write-Host '      $env:PYTHONPATH="src"; python -m jarvis.tools.whatsapp --find "Mata"' -ForegroundColor White
Write-Host ""
