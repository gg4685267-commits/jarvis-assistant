# Where things stand

## Push to GitHub (2 commands, ~1 min)

Everything is **committed locally** on branch `master`. `gh` is installed but
needs a browser login, which has to be done by you. In Claude Code, prefix with
`!` to run it here:

```
! gh auth login
```

Pick: GitHub.com → HTTPS → login with a web browser.

Then create the **private** repo and push:

```
! cd "C:\Users\Gautam Garg\jarvis-assistant" && gh repo create jarvis-assistant --private --source=. --push
```

`--private` is what keeps it private. Verify afterwards with
`gh repo view jarvis-assistant --json visibility`.

**Safe to push** — verified before committing: no `.env`, no `data/` (your
profile, browser logins), no `logs/` (audit trail), no `.venv`. Only
`.env.example` with placeholder values.


Stopped mid-Milestone 3 (the JARVIS architectural upgrade). Everything below is
saved and the repo is in a working state — **164 tests pass**, nothing is
half-broken.

```powershell
cd "C:\Users\Gautam Garg\jarvis-assistant"
.\.venv\Scripts\python.exe -m pytest tests -q          # 164 pass
```

## Decisions already made (don't re-litigate)

| Decision | Choice |
|---|---|
| Brain model | **Hybrid routing** — local for fast work, cloud for deep planning |
| HUD | **Web**: FastAPI + WebSocket backend, React/TypeScript frontend, GPU-accelerated visuals |
| Autonomy | **Fully autonomous** within the permission policy — no plan approval step, only the always-confirm list stops it |
| Screen perception | Always-on |
| Terminal | Allowlist + confirmed escape hatch |
| Browser | Separate Playwright profile (not your everyday Chrome) |

## Done and verified

- **27 tools** (computer / files / terminal / browser) — 10 hardware + 12 browser
  tests run against this actual machine
- **Security**: 3 permission levels, always-confirm list, emergency stop, redacted audit log
- **Verification**: a tool that claims success but didn't do it is caught and failed
- **Task engine**: sequential, retries transient failures, never auto-retries destructive ones
- **Calibration**: 9 stages, versioned profile with consent gates
- **Event bus** (`events/bus.py`) — 23 event types, pub/sub, replay history for late subscribers
- **Model layer** (`brain/models.py`) — provider-independent router with LM Studio,
  Anthropic and OpenAI adapters; picks local for FAST, cloud for DEEP

## Next, in order

1. **Brain** (`brain/brain.py`) — the pipeline:
   intent → context → plan → agent selection → execute → observe → verify → recover
2. **Agent system** (`agents/`) — registry + orchestrator + the 10 agents
   (Planner, Computer, Browser, Coding, Research, Vision, Memory, System,
   Communication, Data)
3. **HUD backend** (`hud/server.py`) — FastAPI + WebSocket streaming the event bus
4. **HUD frontend** — React/TS command center
5. **Perception world-state loop** + telemetry (CPU/GPU/RAM/VRAM) feeding the HUD

Reuse the existing 27 tools as the action layer — they already have the right
interface. Do not rebuild them.

## Blocker to clear when you're ready

The Brain has **no model to think with**. Neither half of the hybrid is live:

- **Local** — LM Studio has only a broken partial download of a 12B model
  (which wouldn't fit 6GB VRAM anyway). Pull `qwen2.5-7b-instruct` (Q4_K_M) in
  the LM Studio app, then Developer → Start Server on port 1234.
- **Cloud** — no API key set. Put `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in
  `.env` (copy `.env.example`).

Either one alone makes the Brain work; both gives you real routing. Check with:

```powershell
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe tests\env_check.py
```

Until then the router is built and tested against a stub, but cannot plan for real.
