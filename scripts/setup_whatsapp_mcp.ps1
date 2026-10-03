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
    Nothing here is destructive. It clones into .\vendor\whatsapp-mcp, pins
    the bridge's HTTP server to 127.0.0.1 (upstream binds every interface),
    builds a Go binary with cgo, and starts it in the foreground so you can see
    the QR code. Run it again later to start the bridge without re-scanning.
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

# go-sqlite3 is cgo: on Windows it needs a C compiler. Zig is the smallest one
# that works as `CC`; an explicit $env:CC (e.g. MSYS2 gcc) wins over it.
if (-not $env:CC) {
    $zig = Get-Command zig -ErrorAction SilentlyContinue
    if ($null -eq $zig) { $missing += "a C compiler (winget install zig.zig)" }
    else {
        $env:CC = "zig cc -target x86_64-windows-gnu"
        Write-Ok "C compiler -> $($zig.Source)"
    }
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

Write-Step "Applying the JARVIS patch"

# Upstream (lharries/whatsapp-mcp @ 7d6a06d) pins a whatsmeow from 2025-03 that
# WhatsApp now refuses ("Client outdated (405)"). The patch upgrades whatsmeow,
# passes the context.Context its newer API requires, and binds to loopback.
$patch = Join-Path $PSScriptRoot "patches\whatsapp-bridge.patch"
git -C $bridgeDir apply --reverse --check $patch 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Ok "Already applied."
} else {
    git -C $bridgeDir apply $patch
    if ($LASTEXITCODE -ne 0) {
        Write-Warn "The patch does not apply - upstream has moved. Nothing was built."
        exit 1
    }
    Write-Ok "Applied $patch"
}

Write-Step "Binding the bridge to loopback"

# Upstream listens on ":8080" - every interface - and /api/send has no
# authentication, so anyone on the same Wi-Fi could send messages as you.
# Pin it to 127.0.0.1, and refuse to start if the line cannot be found.
$mainGo = Join-Path $goDir "main.go"
$source = Get-Content $mainGo -Raw
if ($source -match 'fmt\.Sprintf\("127\.0\.0\.1:%d", port\)') {
    Write-Ok "Already loopback-only."
} elseif ($source -match 'fmt\.Sprintf\(":%d", port\)') {
    $source = $source -replace 'fmt\.Sprintf\(":%d", port\)', 'fmt.Sprintf("127.0.0.1:%d", port)'
    [IO.File]::WriteAllText($mainGo, $source)
    Write-Ok "Patched main.go to listen on 127.0.0.1 only."
} else {
    Write-Warn "Could not find the listen address in main.go. Refusing to start a bridge"
    Write-Warn "with an unauthenticated send endpoint that may be reachable from the LAN."
    exit 1
}

Write-Step "Building the bridge"

$env:CGO_ENABLED = "1"
$exe = Join-Path $goDir "whatsapp-bridge.exe"
Push-Location $goDir
try {
    go build -o $exe .
    if ($LASTEXITCODE -ne 0) { Write-Warn "Build failed."; exit 1 }
} finally {
    Pop-Location
}
Write-Ok "Built $exe"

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
    & $exe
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
