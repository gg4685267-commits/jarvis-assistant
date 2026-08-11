# JARVIS

Voice-controlled AI desktop agent. Local LLM brain (LM Studio), cloud speech, always-on
screen perception, broad desktop control behind a permission gate.

**Status: foundation complete, Milestone 1 (voice round trip) code-complete but not yet
run end-to-end** — it needs LM Studio running and an OpenAI API key. See *Getting it
running* below.

## Architecture

```
Trigger (hotkey now; wake word + clap later)
  └─> AudioCapture ──── Silero VAD, records until you stop talking
        └─> SpeechToText ──── OpenAI gpt-4o-transcribe
              └─> Orchestrator
                    ├── selects an Agent
                    ├── asks the LLM (LM Studio) what to do, with a tool schema
                    ├── validates every tool call against the ToolRegistry
                    ├── PermissionManager gates anything sensitive
                    ├── executes, feeds the result back, repeats (bounded)
                    └── records the task in MemoryStore
                    └─> TextToSpeech ──── OpenAI gpt-4o-mini-tts ──> playback
```

### The security boundary

This is the part that matters most, so it is deliberately narrow:

- The LLM **cannot execute anything directly**. It can only name a tool from
  `ToolRegistry`. An unregistered name is discarded (`test_unregistered_tool_is_never_executed`).
- Every call is schema-validated before execution.
- `HIGH`/`CRITICAL` risk tools, and any tool flagged `requires_confirmation`, must be
  approved by you first.
- **It fails closed.** No confirmation UI wired up yet means sensitive tools refuse to
  run rather than running unchecked (`test_destructive_tool_blocked_when_no_handler_configured`).
- The tool loop is bounded, so a confused model cannot spin forever.
- Audio only leaves the machine *after* you trigger it — nothing is streamed continuously.

### Layout

| Path | Role |
|---|---|
| `core/types.py` | Shared types, task state machine |
| `core/agent.py` | `Agent` base class — agents are pluggable, not hard-coded |
| `calibration/` | Onboarding engine, versioned profile, consent flow |
| `calibration/stages/` | One module per stage; add a file, register it, done |
| `cli.py` | `calibrate`, `show-profile`, `update-profile`, … |
| `orchestrator/` | Command routing, tool-use loop, agent selection |
| `tools/registry.py` | Tool schemas, validation, risk levels |
| `permissions/` | Confirmation gate |
| `llm/client.py` | LM Studio (OpenAI-compatible) client |
| `speech/`, `audio/` | STT, TTS, mic capture + VAD |
| `perception/screen.py` | Screen capture, active window (OCR not yet implemented) |
| `memory/store.py` | Working memory + SQLite task history |
| `agents/general.py` | Conversational agent |

## Calibration

On first run JARVIS calibrates itself against you and this machine before it will
start. Nine stages — identity, voice, language, interaction style, environment,
workflow, preferences, security, memory — each propose findings you review one at a
time.

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m jarvis.cli calibrate
```

```
  ┌──────────────────────────────────────────────────────────┐
  │                       J A R V I S                        │
  │                   initial calibration                    │
  └──────────────────────────────────────────────────────────┘

  [5/9] ENVIRONMENT
      So I know what this machine can do and what you work on.

      Project folders  ⚠ sensitive   detected
        C:\Users\...\New project
        Git repositories found in your usual folders. I only read
        these when you ask me to. Reject to keep your code out of
        my context entirely.
      [enter] keep   [m] change   [r] skip   [A] keep all   [q] quit  >
```

Every finding is `keep` / `change` / `skip`, and `q` aborts without saving anything.
Findings touching personal data are tagged `· personal`; the two that would let
JARVIS watch your screen or index your code are tagged `⚠ sensitive`.

| Command | |
|---|---|
| `jarvis calibrate` | first run |
| `jarvis recalibrate [--section voice]` | redo everything, or one stage |
| `jarvis show-profile [--json]` | see exactly what is stored |
| `jarvis update-profile <section> <key> <value>` | change one value |
| `jarvis reset-profile` | discard it (archived, recoverable) |

**Consent rules, enforced by tests:**

- A rejected finding is never stored, and the rejection is remembered so it is not
  silently re-added on the next run.
- Aborting writes nothing at all.
- A stage that returns undecided findings raises rather than defaulting to "yes".
- Unattended calibration (`AcceptAllReviewer`) **rejects every sensitive finding**, so
  automation can never opt you into screen watching or file indexing.
- Every save archives the previous revision to `data/profile/history/`.

The profile is versioned and actually drives behavior — speaking voice, push-to-talk
key, end-of-speech pause, and transcription language all read from it at startup.
Setting the language to Hinglish sends `hi` to the transcriber, which handles
code-switched Hindi/English far better than `en`.

## Getting it running

Two things are still needed — the environment check will tell you exactly which:

```powershell
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe tests\env_check.py
```

1. **LM Studio** — install a model that supports tool calling (`qwen2.5-7b-instruct`,
   Q4_K_M, fits the 6GB VRAM budget), then Developer → Start Server on port 1234.
2. **OpenAI API key** — `copy .env.example .env` and fill in `OPENAI_API_KEY`.
   Used only for speech; the reasoning stays local. Roughly $0.006–0.015/min of audio.

Then:

```powershell
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m jarvis.main
```

Press **Shift+J**, speak, and it replies out loud.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q          # 88 tests
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe tests\smoke_check.py   # real imports
```

The orchestrator tests use a stub LLM, so the tool-use loop and permission gate are
verified without LM Studio running.

## What is not built yet

Honest list — these are stubs or absent, not working features:

- **No tools are registered.** The registry works; nothing populates it yet, so the
  assistant can currently talk but not *act*. This is Milestone 2.
- `perception/screen.py` captures the screen and active window, but `_perform_ocr`
  returns `None` — OCR needs Tesseract wired in.
- `agents/general.py` is conversational only; the specialized agents (coding, research,
  browser, vision, …) are not written.
- No wake word or clap trigger yet — hotkey only.
- No tray UI, no audit log file, no confirmation dialog (the gate exists and fails
  closed, but has no UI to approve through).
- Memory has no semantic search; `recall()` is substring matching.
- Calibration's `learn()` hook exists and is tested, but nothing calls it yet — the
  profile does not actually improve from observed usage until Milestone 5.
- The voice stage asks about wake word and clap triggers, but only the push-to-talk
  hotkey is implemented, so choosing another mode currently changes nothing.

## Roadmap

| # | Milestone | State |
|---|---|---|
| 0 | Calibration engine + versioned profile | **done, verified end to end** |
| 1 | Voice round trip (hotkey → STT → LLM → TTS) | code complete, needs LM Studio + key |
| 2 | Safe tools: open apps, volume, media keys | next |
| 3 | Confirmation-gated tools + audit log + dialog | gate built, UI pending |
| 4 | Wake word ("Jarvis") + clap trigger | not started |
| 5 | Tray UI, resilience, retries | not started |
| 6 | Screen OCR, pattern memory, phone bridge | perception scaffolded |
