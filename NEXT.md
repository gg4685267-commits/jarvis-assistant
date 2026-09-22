# Where things stand

*Verified 2026-09-10 against this working copy. Everything below was checked, not assumed.*

## The two rules this project runs under

1. **Always continue, never regress** — inspect first, continue from the latest *verified* state, never rebuild or discard working code to simplify a task.
2. **Preserve and load project memory** — load rules/docs/state/logs before acting; persist new permanent rules; never claim something was done unless it was verified.

Both are stored in persistent agent memory (`~/.claude/projects/C--screate/memory/`).

## Which repo is this

**`C:\screate\jarvis-assistant` is the active working copy.** Branch `master`.

There is a **second, divergent copy** at `C:\Users\Gautam Garg\jarvis-assistant`, last touched
2026-08-16, with a *separate history* (`Milestone 4: voice, presence, power, phone access`,
`Vision, fusion, and the image plumbing`, `Emotional intelligence, multi-modal perception`).
It is **not obsolete and not a subset**. Do not merge, overwrite, or reconcile the two
without an explicit decision.

## Running the tests

No `.venv` in this copy — use the system interpreter (Python 3.12.10, pytest 9.1.1):

```powershell
$env:PYTHONPATH="src"; python -m pytest tests -q
```

**Verified 2026-09-10: 849 passed, 22 deselected, 115s.** The 22 deselected are the
`hardware` and `browser` marked tests, excluded by `addopts` in `pyproject.toml`; they
drive the real mouse/screen/browser, so run them deliberately, not in an unattended loop.

### Test coverage added 2026-09-10 (312 tests, 8 files)

`test_automation_rules.py` (32), `test_automation_engine.py` (29), `test_recall.py` (27),
`test_cli.py` (41), `test_verifier.py` (32), `test_recovery.py` (59),
`test_voice_runtime.py` (44), `test_workflows.py` (48). These cover what previously had
little or no coverage: the automation trigger/condition/rule layer and its unattended
loop, session reconstruction, the command line, post-action verification, the repair
strategies, the voice state machine, and the workflow store/replay path. No source file
was modified to make any of them pass.

Still without direct coverage: `hud/` (does not exist yet). Two modules *looked*
uncovered by module-path grep but are well covered through a package import —
`tools/apps/catalog.py` (via `test_apps_skills.py`) and `habits.py` (via
`test_perception.py` and `test_runtime.py`). Check imports before concluding a module is
untested.

## Decisions already made (don't re-litigate)

| Decision | Choice |
|---|---|
| Brain model | **Hybrid routing** — local for fast work, cloud for deep planning |
| HUD | **Web**: FastAPI + WebSocket backend, React/TypeScript frontend, GPU-accelerated visuals |
| Autonomy | **Fully autonomous** within the permission policy — no plan approval step, only the always-confirm list stops it |
| Screen perception | Always-on |
| Terminal | Allowlist + confirmed escape hatch |
| Browser | Separate Playwright profile (not your everyday Chrome) |

## Architecture as actually built

The execution path is **`main.py` → context/memory → planner → `tasks/action_engine.py` →
tools**, with `brain/models.py` as the provider-independent router.

The earlier `agents/` + `orchestrator/` design was **deliberately deleted** in `156653a`
("Make main.py the real runtime: persistent, voice-capable, key-free, legacy gone").
Only stale `__pycache__` remains in those two directories. This was intentional — do not
"restore" it as if it were lost work, and do not rebuild an agent registry unless that
decision is explicitly reopened.

Present and working: `tools/` (action layer), `planner/`, `tasks/`, `perception/`
(governor, presence, runtime, screen, untrusted, voice), `events/bus.py`, `brain/models.py`,
`calibration/`, `permissions/`, `verification/`, `memory/`, `speech/`, `audio/`, `hotkey/`,
`automation/`, `commands/`.

Not built: **`hud/`** — neither the FastAPI/WebSocket backend nor the React frontend exists yet.

## Voice cycle (2026-09-11) - verified

`PYTHONPATH=src python -m pytest tests -q` -> **1357 passed, 23 deselected, ~124 s**
(1199 before this cycle). The 23 deselected are `hardware`/`browser` marked, including
one new real-microphone test that has **not** been run.

### The bug that mattered

`soundfile` is listed in `requirements.txt` and **is not installed on this machine**.
Both playback paths imported it (`main.py._play_audio` and `perception/voice.py._play`),
so every attempt to speak raised `ModuleNotFoundError`: **JARVIS was mute and did not
know it.** On top of that, "interrupting" cancelled the asyncio wrapper while the audio
kept playing in its executor thread, so barge-in could not have worked even with audio.

Root fix: `voice/player.py` decodes WAV with the standard library (`wave` + numpy),
`speech/tts.py` now pins `response_format="wav"`, and `stop()` calls `sd.stop()`, which
aborts the output stream. `soundfile` stays optional, for formats `wave` cannot read.

A second, subtler bug was found by *measuring* barge-in rather than asserting it: a
`stop()` arriving between "playback marked itself busy" and "the pool thread reached
`sd.play()`" was silently swallowed. Measured barge-in latency was a flat **5006 ms**
until `_blocking_play` was taught to re-check the stop flag; it is now **0.65 ms p50 /
1.06 ms p95** over 50 runs. Both windows are covered by regression tests.

### New: `src/jarvis/voice/` - a runtime, not a drawer of classes

`perception/voice.py` had a state machine nothing called; `main.py` had a straight-line
hotkey handler. Neither had a wake word, a persistent loop, or working barge-in.

| Module | What it does | Tests |
|---|---|---|
| `vad.py` | `StreamingVAD` (Silero, energy fallback) + `SpeechSegmenter` | 15 |
| `wake.py` | `WakeWordDetector` - local-only, fuzzy, three-way DETECTED/UNCERTAIN/REJECTED | 37* |
| `commands.py` | `VoiceCommandRouter` over the existing `FastPathRouter`, plus assistant-level commands with no tool behind them | 30* |
| `player.py` | `AudioPlayer` - stdlib WAV decode, genuinely stoppable | 12 |
| `runtime.py` | `VoiceLoop` - 10-phase state machine, persistent loop, barge-in, reconnect | 20 |

\* combined counts across the player/wake and vad/commands files.

Phases: IDLE, LISTENING, WAKE_DETECTED, TRANSCRIBING, THINKING, EXECUTING, SPEAKING,
BARGE_IN, CANCELLED, ERROR.

**The main latency idea:** "jarvis, open chrome" is transcribed **once**. The wake pass
runs a short *local* transcription, and the words after the wake phrase are the command -
so there is no second listen and no second transcription. A wake word that costs an extra
round trip makes the assistant slower than a keyboard.

**Privacy:** wake detection requires a *local* transcriber and says so when it has none;
it never routes ambient audio to a cloud API to decide whether it was addressed. Without
faster-whisper the loop still works, but on push-to-talk rather than always-on.

### Wiring

`main.py` now builds the loop (`_build_voice_loop`), runs it as a tracked worker **only
when a local wake word can gate it**, routes the hotkey through the same runtime, and
registers five voice controls (pause/resume perception, task status, stop, continue).
`_run_voice_route` sends a resolved fast-path route straight to `run_tool` - still under
policy, verification and audit - and everything else to `ActionEngine.execute`.
Health report gained WAKE and BARGE-IN rows.

### Also new this cycle

- `predict/` - `Predictor` over sequence + time-of-day + *approved* routines. Predictions
  carry evidence, expire (sequence predictions age from the observation, not the query),
  cap at 0.9 confidence, and have **no execute path**: a test asserts `Prediction` has no
  `execute`/`run`/`authorize` attribute. 16 tests.
- `graph/` - `KnowledgeGraph`, 9 entity types, 7 relations, SQLite. `relate()` **raises**
  without evidence; a single observation is not yet a fact (`confident_edges` needs 2+).
  Does not replace semantic memory. 12 tests.
- `devices/` - abstractions only, per the brief. Identity with a constant-time-compared
  secret, capabilities, presence (HERE/AWAY/UNKNOWN - away, never "gone"), connectivity,
  `TaskEndpoint` routing. Secrets are never persisted or logged; raw media is not in the
  default sync set. No transport, no phone app. 12 tests.

### Measured (this machine, no model, no network)

```
wake match (per utterance)          p50 0.077 ms   p95 0.241 ms
voice route (strip + route)         p50 0.023 ms   p95 0.037 ms
barge-in: detect -> audio stopped   p50 0.654 ms   p95 1.056 ms
wav decode (5 s of speech)          p50 0.343 ms   p95 1.175 ms
voice turn, fast path (fake I/O)    p95 < 50 ms    model calls 0/turn
```

### Honest limits

Not run: the real microphone and the real speaker. `tests/test_voice_loop.py` has a
`@pytest.mark.hardware` round-trip test that is **deselected and unexecuted**, so
wake->transcript on real audio, real STT latency, and the real false-activation rate are
**unmeasured**. Everything above is the pipeline's own overhead with the hardware edges
faked. Face identity and camera are still not built. The model blocker below is unchanged,
so planner latency remains unmeasured.

## Fast-operator cycle (2026-09-10, later the same day) - verified

`PYTHONPATH=src python -m pytest tests -q` -> **1199 passed, 22 deselected, ~124s** (was 876).
Every number below was produced by running the code, not by reading it.

New packages (all additive; no existing subsystem rebuilt):

| Package | What it is | Tests |
|---|---|---|
| `safety/` | `FinancialGuard` hard DENY ahead of every tool in `ToolRunner`; audit event `FINANCIAL_ACTION_BLOCKED`; `HARD_DENIED_CATEGORIES` in `permissions/policy.py` that no level lowers; `forms.py` field sensitivity | 61 |
| `control/` | `ComputerController` (BROWSER > UIA > APP > WINDOW > OS_INPUT), `InputArbitrator` (USER_INPUT/JARVIS_INPUT/SHARED_SAFE/BLOCKED, short lock), `UIAChannel` (comtypes/pywinauto, degrades), `channels.py` adapting the *existing* tools onto channels through the runner | 27 |
| `fastpath/` | regex `IntentClassifier` + `FastPathRouter` tiers (DIRECT/WORKFLOW_REPLAY/COMPACT/FULL/HIGH_RISK); `LatencyTracker`/`Benchmark` (lives here because `metrics.py` already exists as a module) | 88 |
| `scheduler/` | `PriorityScheduler` P0-P4 with preemption + aging; `ParallelExecutor` DAG with bounded concurrency, per-step timeout, cancellation propagation | 18 |
| `taste/` | `PreferenceStore` (SQLite, evidence -> confidence curve, 30-day half-life decay, contradiction needs repeated evidence), `BehaviourObserver`, `PreferenceContext`, `ProvenanceView` | 15 |
| `accounts/` | `SessionDetector` (6 auth states), `AuthorizedAccounts` allowlist, `CredentialVault` (keyring only - **keyring is not installed here**, so it refuses rather than storing), `GuidedAccountCreation` (pauses at CAPTCHA/OTP/review, refuses bulk) | 33 |
| `perception/screen_state.py`, `attention.py` | `LiveScreenState` deltas + visual cache, `EscalationPolicy` (EVENT/UIA/OCR before VISION), `AttentionModel` with dwell hysteresis | 40 |
| `skills/` | 10-phase lifecycle with `PHASE_POLICY` (send = explicit, financial = DENY via `guard_financial_action`), `GmailSkill` 10/10 phases against a fake backend, `email_policy` | 55 |
| `optimize/` | `AuditAnalyzer` (7 waste kinds; on the real `logs/audit.log` it finds 9, top: `answer` averages 1578 ms), `RoutineLearner` (3 recurrences -> candidate, 5 -> suggested, `activate()` refuses unapproved) | 19 |

Wiring: `ActionEngine.execute` now routes through `FastPathRouter` first (DIRECT
intent + registered tool -> one-step task through the same engine/verifier/policy,
**no context assembly, no model call**), injects `PreferenceContext` into planner
context, records latency spans, observes taste on verified success, and owns a
`ComputerController` built from its own runner. `main.py` health report gained
PAYMENT / FAST PATH / CONTROL / TASTE rows.

`tests/test_operator_e2e.py` is the mandatory scenario, run against real modules with
fake tools: user typing in VS Code + browser research + file analysis + screen
observation in parallel (speedup > 1.5, OS-input tools never called, foreground click
deferred), a fast-path command with no model, and a booking that is allowed up to
`/checkout` and hard-blocked (3x `FINANCIAL_ACTION_BLOCKED`) at Pay now / card entry /
Place order.

**Honest limits.** No second cursor exists or is claimed: OS_INPUT is the shared
stream, arbitrated. `UIAChannel` against live applications and the browser channel
against a live Playwright page were not exercised in this cycle (those are `hardware`/
`browser` marked). Fast-path route decision: p50 0.014 ms, p95 0.019 ms. The model
blocker below still stands, so planner latency is unmeasured.

## Identity cycle (2026-09-16) - verified

`src/jarvis/graph/people.py` is contact/person resolution, built on the existing
`KnowledgeGraph` rather than beside it. `EntityType` gained `PERSON`; `Relation`
gained `KNOWS`, `MEMBER_OF`, `REACHABLE_AT`. Full suite verified at
**1380 passed, 23 deselected** (1357 before + 23 new in `tests/test_people.py`).

**The bottleneck it closed:** there was no contact resolution anywhere in `src/`.
`EntityType` had no `PERSON`, `Relation` had no person edges, and `KnowledgeGraph`
was imported by nothing outside its own package. The `mata shri|mummy|mataji`
alias lock existed only as prompt text, with no store behind it - so the single
guard against the 2026-09-11 wrong-chat incident was a screenshot of the chat
header.

**The rule the module enforces:** `resolve()` never returns a person it is not
sure about. UNKNOWN for no match, AMBIGUOUS (with candidates and one short
question) for several, RESOLVED only above `MIN_CONFIDENCE = 0.6` - the same
floor as `fastpath.intents`. There is no path that picks the likeliest Rahul.
A bare first name scores 0.45 and cannot clear the floor alone; context can add
at most 0.36, so weak signals cannot pile up into false certainty. A tie stays
AMBIGUOUS, because context that fails to separate two people has done no work.

**Measured** (51 contacts, 2000 iterations each): alias hit **5.1 us p50 /
12.5 us p99**; ambiguity detection across competing Rahuls **75.5 us p50**;
context-ranked resolve **115 us p50**; unknown name **1.3 us p50**.

**Not a measured A/B.** The "before" is unmeasurable while the model blocker
stands - there was no resolution path to time. The comparison is structural: a
dict lookup instead of a model round trip or a screenshot.

**Still open after this cycle:** `send_message` has a capability, a gate
(`ALWAYS_CONFIRM_CATEGORIES`) and a `confirm_text` schema, but its only
transport is the Playwright browser session in `tools/apps/tools.py` - GUI
automation, the exact thing the fast path exists to avoid. `whatsapp-mcp` is
the next change. `PersonRegistry` is also not yet wired into `fastpath/router.py`
or `voice/commands.py`; it resolves, but nothing calls it yet.

## Messaging cycle (2026-09-16)

Two changes. Full suite verified **1424 passed, 23 deselected, 111.7s**.

Accounting for the 67 new tests, so the number is checkable rather than
asserted: 1357 baseline + 23 `test_people.py` + 21 `test_message_routing.py`
+ 20 `test_whatsapp.py` + 3 `SEND_MESSAGE` rows added to `PHRASINGS`
(parametrised, so three test instances) = 1424.

### Recipient routing (`fastpath`)

`Intent.SEND_MESSAGE` added, plus `Tier.GATED` and `Tier.CLARIFY`.
`FastPathRouter(people=...)` now takes an optional `PersonRegistry`; a request
naming a person resolves the recipient and routes to GATED (draft prepared,
recipient named, no model call) or CLARIFY (a written question, no model call).
It never reaches DIRECT.

**This was NOT additive on the first attempt, despite being claimed as such.**
The full suite caught two regressions that a targeted run did not:

1. `test_fastpath.py::test_unknown_returns_zero_confidence[tell me a joke]` -
   a real bug. The bare pattern read "tell **me** a joke" as a message to a
   contact called "me". Fixed with `_NOT_A_RECIPIENT`: a recipient slot holding
   a pronoun or indefinite is treated as no match at all, because those can
   never identify a conversation.
2. `test_fastpath.py::test_covers_every_non_unknown_intent` - the test was
   right and the change was incomplete. It reads `set(Intent)` and demands a
   phrasing for every member; `SEND_MESSAGE` had none. Three added.

The pre-change grep for enum enumeration searched `list(Intent)` and
`for intent in Intent` and missed `set(Intent)`. **Grepping for coupling is not
the same as running the suite** - only the full run is evidence.

Two details worth keeping:

- **The message body is recovered from the raw string**, not the normalised one.
  Normalisation turns "I'll be there at 6:30!" into "ill be there at 6:30", and
  sending that is a small daily insult. `intents.raw_message_body()` does this.
- **The bare form takes a single token as the recipient**, so
  "message rahul sharma the file" yields person="rahul". The regex cannot tell a
  surname from the first word of a sentence and does not try - `PersonRegistry`
  scores a bare first name at 0.45, below the 0.6 floor, so it comes back as a
  question. Classification says only that *someone* was addressed.

### WhatsApp transport (`tools/whatsapp.py`)

Addresses a JID instead of typing into whichever chat is focused - the actual
mechanism of the 2026-09-11 misfire, which no amount of confirmation *text*
fixes because the confirmation describes the message and the bug is in the
destination. `always_confirm = True`, `capability = "send_message"`,
`RiskLevel.HIGH`, matching `SendAppTool`.

**Deliberately NOT registered in `tools/catalog.py`.** `tools/base.py` says it
plainly: "A registered tool whose dependency is absent is worse than a missing
one: the planner builds a valid plan around it and only discovers the truth
mid-execution." The bridge does not exist on this machine yet. Register it after
`--describe` reports OK, not before.

**The bridge contract is guessed and says so.** Its HTTP routes and table names
could not be inspected when this was written, so every assumption sits in one
`BridgeContract` dataclass, `describe()` introspects `sqlite_master` rather than
assuming a schema, and `health()` refuses when the contract does not match.

Setup, in order:

```powershell
.\scripts\setup_whatsapp_mcp.ps1          # clones, builds, shows the QR
$env:PYTHONPATH="src"; python -m jarvis.tools.whatsapp --describe
$env:PYTHONPATH="src"; python -m jarvis.tools.whatsapp --find "Mata"
```

The QR scan authorises the bridge to act as your WhatsApp Web session; the
script prints what that means and asks before starting. Revoke via WhatsApp ->
Linked Devices.

### Also fixed

`find_chats()` was doing an HTTP round trip per name lookup via `describe()`.
Split into `_discover()` (SQLite only, cached) and `describe()` (adds the
network probe). Recipient lookup is on the hot path; bridge liveness is checked
once before a send. Test file went 29.2s -> 6.6s.

## Reflex cycle (2026-09-16) - Tier 1

`src/jarvis/reflex/` is the local reflex arc: a 3-layer torch net over a fixed
49-wide state vector, a peer-state bus, and a KV-prefix guard. Full suite
verified **1462 passed, 23 deselected, 113.9s** (1424 + 38 in
`tests/test_reflex.py`).

**Measured on this machine** (torch 2.13.0 CPU build, no CUDA, 3000 iterations):

| span | p50 | p99 |
|---|---|---|
| vector build | 0.002 ms | 0.004 ms |
| net forward | 0.040 ms | 0.141 ms |
| `engine.observe` (predict + warm) | **0.041 ms** | 0.068 ms |
| prefix assemble (25 tools) | 0.045 ms | 0.078 ms |

The architecture called for 0.5-5 ms on a laptop GPU. The full pass is **41 us
on CPU**, about twelve times under the floor - because the net is ~15k
parameters, small enough that moving it to a GPU would cost more in transfer
than it saves in compute. There is no GPU on this machine and, at this size,
no reason to want one.

**Design rules that are structural, not policy:**

- *No execute path.* `ReflexEngine` holds no tool registry and no action
  engine. `test_engine_has_no_way_to_execute` asserts the absence of the
  methods. Warmers are caller-supplied callables; a warmer that does something
  irreversible is a bug in the caller.
- *Untrained means silent.* Random weights still produce a confident softmax.
  `ReflexModel.fitted` gates every prediction, and below `MIN_PROBABILITY`
  (0.55) `predict()` returns None rather than a weak guess.
- *A checkpoint carries its own vocabulary and label order.* Loading weights
  against a different app list is not a worse model, it is a model reading a
  different vector - so `load()` refuses on a width mismatch.
- *Stale peer state is dropped, not reused.* `PeerBus.state_of` returns None
  past `STALE_AFTER_SECONDS` (3.0). A four-second-old "is speaking" is a
  memory, and training a net to trust one teaches it to trust a signal that is
  routinely wrong.
- *The peer payload is a six-field allowlist* with a 512-byte cap. No
  transcripts, no screen contents, no paths. A field absent from the dataclass
  cannot be sent by accident.

**`prefix.py` protects cache eligibility; it does not implement a KV cache.**
The cache lives in the inference engine. What this does is keep the static half
byte-identical (sorted tools, `sort_keys` JSON), detect a break between turns,
and catch non-determinism before a provider sees it - because the failure mode
is silent: latency doubles and nothing logs why.

**Honest limits, unchanged by this cycle:**

- *Tier 2 (Mamba-2, FlashAttention-3) was not implemented and cannot be.* They
  are architectural properties of a served model, not layers addable from
  Python. FlashAttention-3 targets Hopper (H100/H200); this machine reports
  `cuda False`.
- *Logit bias* is an OpenAI parameter. `AnthropicProvider` cannot use it.
- *No 3B gatekeeper is running.* Port 1234 CLOSED, `llama_cpp` MISSING.
  `LMStudioProvider` already exists in `brain/models.py`, so starting LM Studio
  is the whole remaining step.
- *No WebRTC.* `aiortc` MISSING. The payload contract, staleness rule and
  `PeerTransport` interface are built and tested against `LoopbackTransport`;
  real WebRTC is one subclass, not a redesign. There is also still no peer.
- *Tier 3 (RSI) not built.* Gautam's own specification forbids the uncontrolled
  form - "Never let the assistant modify production behavior without an
  evaluation gate... CANARY -> TEST -> BENCHMARK -> DEPLOY". The gated version
  is the next cycle, if wanted.

**The loss of 0.0000 in the benchmark is memorisation of a trivially separable
synthetic set, not evidence of generalisation.** `ReflexModel.fit` says so in
its docstring: there is no validation split, because a held-out tenth of thirty
samples measures nothing. Real accuracy needs real `confirm()` data.

`reflex/` is NOT wired into `main.py` or `ActionEngine` yet - it predicts and
warms in isolation. Wiring it is a deliberate next step, not an oversight.

## Evolution cycle (2026-09-16) - Tier 3

`src/jarvis/evolve/` is measured self-improvement with the deploy step removed
from the loop. Full suite verified **1495 passed, 23 deselected, 116.1s**
(1462 + 33 in `tests/test_evolve.py`).

`variant.py` a candidate configuration, its ancestry and its score;
`benchmark.py` deterministic stratified held-out split + measurement;
`gate.py` the thresholds and the approval; `engine.py` the bounded search.

**What makes it safe is what it does not have.** No reference to the running
assistant, no config writer, no import of `main`. Two tests assert the absence
of `apply`/`deploy`/`install`/`activate` on both `EvaluationGate` and
`EvolutionEngine`. A completed search produces a *ruling*; converting a ruling
into a change is a separate deliberate act elsewhere.

`EvaluationGate.promote()` raises without a named `approved_by`, raises on a
non-promoted ruling, and even when satisfied only *returns the parameters*.

**Thresholds, and why they are unkind:**

| rule | value | reason |
|---|---|---|
| `MIN_HELDOUT_SAMPLES` | 30 | below this a gain cannot be told from luck |
| `MIN_IMPROVEMENT` | 0.02 absolute | a search over hundreds of variants finds noise-sized wins by chance |
| `MAX_LATENCY_RATIO` | 1.25x | two points of accuracy for double the latency is not an improvement to a system built for speed |
| `LATENCY_NOISE_FLOOR_MS` | 0.05 | below this the ratio check would reject on jitter |
| `MAX_VARIANTS_PER_RUN` | 64 | grids grow multiplicatively; makes "I left it running" an explicit refusal |

INSUFFICIENT is kept distinct from REJECT on purpose: treating "cannot tell"
as "no" quietly stops a search from ever collecting the data that would settle
it.

**Demonstrated end to end on a deliberately noisy dataset** (270 rows, 15% of
labels randomly flipped, 179 train / 91 held-out). Seven configurations -
epochs 30/60/150/400 x lr 0.005/0.01/0.02 - all scored **91.2%**, the noise
ceiling of that data. Verdict: **REJECT**, "accuracy moved +0.0%, under the 2%
required". Nothing was promoted, and `promote()` then refused the ruling twice
over (not promoted, and no approver).

That is the result worth having. A naive optimiser would have taken the fastest
91.2% variant and reported an improvement; the run instead correctly concluded
the search space was saturated and the remaining error was noise.

**Not built, and deliberately:** nothing mutates prompts, weights, or source.
The tunable surface is `ReflexBenchmark.KNOWN` - epochs, learning rate, seed -
and a variant naming anything else raises rather than being silently ignored.
Hidden widths are excluded because changing them changes the checkpoint format,
and a search that silently invalidates saved models is not an improvement loop.

The "neural-symbolic hypergraph" of the original diagram is the existing
`graph/knowledge.py` plus `graph/people.py` - evidence-backed edges with
observation counts. No separate hypergraph was built; there was nothing it
would do that those do not.

## Streaming cycle (2026-09-16) - measured, and mostly a negative result

`src/jarvis/reflex/stream.py`, 19 tests. Full suite **1514 passed, 23 deselected**.

**The measurement that reframes the architecture.** The whole deterministic
path costs 10-16 microseconds: classify 0.006 ms, route DIRECT 0.010 ms, GATED
0.016 ms, CLARIFY 0.012 ms. That layer is not improvable and not worth
improving. In front of it sits a human taking 1-3 *seconds* to finish a
sentence - five orders of magnitude larger than everything the original
architecture diagram optimises.

**The negative result, kept because it is true.** Committing a tool call
mid-utterance nearly never fires safely. `intents.py` anchors its patterns
`^...$`, so a partial transcript is not a prefix of a sentence to the
classifier - it is a different complete sentence, and the extracted slot keeps
changing until the end. First attempt committed `open_website` with
`url="github.com to"` on "go to github.com to look at the pull request".

Fixing that (stability must cover `(intent, args)`, not intent alone) made
commitment 100% correct and saved 0%. So the design split in two:

| stage | fires | correct | earlier |
|---|---|---|---|
| WARM (intent stable, no target) | 30% | 67% | 23% |
| COMMIT (intent + args stable) | 10% | 100% | 0% |

Warming carries no arguments, so it has no wrong arguments - being wrong costs
a subsystem started for nothing. That is what "pre-warming system handlers"
actually means.

**To get real mid-utterance commitment would take a prefix-tolerant
classifier**, not a wrapper around this one. That is a redesign of
`intents.py`, and it is not obviously worth it: the measured ceiling is ~23% of
an utterance, on the 30% of utterances that warm at all.

**Never speculated:** anything GATED, HIGH_RISK, or denied. `close_app` is
excluded from `SPECULATABLE` despite being DIRECT (closing an editor can lose
unsaved work) and so is `copy_text` (the clipboard has one slot).

## HUD cycle (2026-09-16) - the oldest unbuilt decision, built

Full suite **1653 passed, 28 deselected, 47.5s** (1633 + 20). `hud/` has
been "decided but not built" since the first entry in this file; `src/jarvis/ui/`
held one empty `__init__.py`. It now holds a backend, a shell and a renderer.

### The rule the whole design serves

**A display must never slow the thing it displays.** `TelemetryHub.publish()`
is synchronous, non-blocking, and never awaits a client. Each subscriber owns
a bounded deque; one that stops reading loses frames and raises its `dropped`
counter while the producer continues untouched.

Dropping is correct rather than a compromise: telemetry describes *now*, so a
frame from four seconds ago redrawn late is worse than a frame skipped - the
same reasoning `reflex/peer.py` applies to stale peer state.

Measured: `publish()` with **50 stalled subscribers costs 6.7 us**. A full
turn watched by 25 dead clients: **5.198 ms**, against **4.492 ms** with
nobody watching. Not zero - about 0.7 ms, partly loop-order warmup - but
bounded and paid by the watcher, not the work.

### Backend (`ui/hub.py`, `ui/server.py`)

FastAPI: `/health`, `/api/latency`, and `/ws/telemetry`. A connecting client
gets a `hello` carrying current span percentiles, so a HUD attaching
mid-session can draw immediately instead of waiting for the user to speak,
then one message per frame plus a 5 s heartbeat - without one, an idle
assistant is indistinguishable from a dead backend.

Bound to `127.0.0.1`, never `0.0.0.0`. This stream narrates what is on the
operator's screen and which contacts are being addressed.

`fastapi` is imported *inside* `create_app`, so the assistant never needs it
to start; it is the dependency of watching, not of running. Added to
`requirements.txt` as optional.

**A bug worth recording, because it fails silently.** The first four socket
tests failed with a bare `WebSocketDisconnect` and no traceback - the handler
never ran. Cause: `from __future__ import annotations` makes every annotation
a *string*, and FastAPI resolves `"WebSocket"` against the module globals -
where it does not exist, because the import is local to `create_app`. The
parameter was taken for a query field and every connection closed before the
handler. A minimal app reproduced fine, which is what located it. That module
now deliberately has no `__future__` import, with a comment saying why.

### Shell (`ui/main.js`, `ui/preload.js`)

Transparent, frameless, always-on-top, `skipTaskbar`, click-through by
default. `setIgnoreMouseEvents(true, { forward: true })` - `forward` matters:
without it the renderer stops receiving mouse movement entirely, so hover and
cursor-follow freeze the moment click-through is on. `Ctrl+Shift+J` toggles
interaction, `Ctrl+Shift+H` hides without dropping the GL context or socket.
GPU rasterization flags set; `backgroundThrottling: false`, because a HUD
that pauses when unfocused is useless. `contextIsolation` on, three functions
exposed, no filesystem.

### Renderer (`ui/app/`)

React + `@react-three/fiber`, 5,000-point core in a custom shader. Two
choices that decide whether it holds 60 FPS:

- **Frames land in a ref, not React state.** A `setState` per frame is 60
  reconciliations a second to move numbers only the GPU reads. React state
  carries only what changes the DOM.
- **The CPU fills the buffers once; the vertex shader does the motion.**
  Recomputing 5,000 positions in JS per frame is the standard way to build a
  particle field that hits 60 FPS in a demo and stutters under load.

Colour springs `#00f3ff` (observing) to `#ff3366` (routing) via
`@react-spring/three`; `uStress` is driven by the slowest measured span
against a 50 ms budget, the point a person starts to feel delay.

### Wired into the engine

`ActionEngine` publishes PERCEIVE before routing, REASON after it (carrying
the resolved intent, tier and span p50s) and MUTATE on the fast path.
`_telemetry` swallows everything: the display is the least important thing in
that call stack. A test drives the engine with an exploding hub and asserts
the task still completes.

### What is NOT verified

The rendered output. Nothing here ran `npm install`, launched Electron, or
measured a frame rate. Verified: the backend (20 tests) and that every
frontend file compiles under esbuild 0.24. **60 FPS is a target, not a
measurement** - the first `npm run dev` is the first real test of the visual
layer, exactly as the barge-in figure was fiction until the sound card was in
the path.

## Phase 3 (2026-09-16) - OpenRouter, and the first real workspace telemetry

Full suite **1633 passed, 28 deselected, 53.7s** (1600 + 13 OpenRouter + 20
window tracking). Two hardware-marked tests added, both run and passing.

### OpenRouter provider (`brain/models.py`)

`OpenRouterProvider` alongside the existing three. Registered
unconditionally in `build_default_router` because an unconfigured one costs
nothing: it reports MISCONFIGURED and never enters the candidate list.

**The model is configuration, not a constant.** `OPENROUTER_MODEL` with no
default, and MISCONFIGURED when unset. OpenRouter's catalog *is* the
product - ids appear, move and retire on their own schedule - so a
hardcoded id eventually becomes a 404 that reads like an outage. Guessing
one would trade a clear error for a confusing one.

**`status()` makes no network call**, matching the other cloud providers.
A status check that opened a connection would put a remote round trip on
the startup path of a system built to avoid exactly that.

**The latency guard raises; it does not fabricate.** `REQUEST_TIMEOUT_SECONDS`
(45) bounds the call, `CONNECT_TIMEOUT_SECONDS` (5) bounds the handshake
separately so an unreachable host fails in seconds instead of eating the
whole budget, and `max_retries=0` leaves retrying to the router that already
does it. On expiry it raises `ProviderTimeout`, which `ModelRouter.complete`
already handles: mark the provider down, try the next one. A "mock error
state" shaped like a completion would be worse than the timeout - the
planner cannot tell a fabricated answer from a real one and would plan on it.

**A 200 with no choices is an error, not an empty answer.** OpenRouter
returns an error body with a 200 status when an upstream vendor refuses;
passing that through as empty text would hand the planner a blank plan and
call it success.

*On Section 1.3 of the directive:* streaming model output does not go into
`fastpath/`. The fast path classifies what the **user** said, before any
model is called - that is what makes it cost 12 us. `reflex/stream.py`
already does the streaming-transcript case. There is no serialization
overhead to remove because there is no such pipe, and building one would
invert the design.

### Workspace telemetry (`perception/windows.py`)

The first thing in this project that records what actually happens on this
machine. `reflex/`, `predict/` and `optimize/` were all built against
synthetic data; this is the history they were missing.

**Sessions, not samples.** Sampling at 1 Hz for eight hours is 28,800 rows
saying "still VS Code". `FocusTracker` collapses a run into one row - what
had focus, when it took it, how long it held - so "how long was I in Slack"
is one query and a year of history stays small. A change shorter than
`MIN_SESSION_SECONDS` (1.0) is alt-tab passing through, not use, and is
dropped.

**Privacy is structural, not a setting.** No contents, no keystrokes, no
screenshots, no URLs - a process name and a title. Titles still leak
("Re: severance terms.docx"), so `DEFAULT_REDACTIONS` drops the title while
keeping the process for password managers, banking and private-browsing
windows. Local SQLite, nothing uploads it.

`FocusHistory` gives `totals()` (seconds per app), `sequences()` (the
(from, to) transitions `predict/` reasons over), `since()` and `prune()`.

**Measured:** `recent(50)` over **50,000 rows: 1.26 ms** - not the
"sub-millisecond" the directive assumed, and most of it is building 50
dataclasses and parsing their timestamps rather than the SQL. Fast enough;
worth stating accurately.

**A real find from the hardware test.** Reading this machine's actual
foreground window returned `WindowsTerminal.exe` with U+25D1 in the title,
and *printing* it raised `UnicodeEncodeError` on a cp1252 console. The read
and the SQLite round trip were both fine - the crash was on the way to the
terminal. Anything that logs a raw window title is one emoji away from that.

`FocusTracker` is not yet attached to `perception/runtime.py`'s loop; the
recorder exists and is tested, wiring it into the running loop is next.

### Not done: Section 3, browser orchestration

`fastpath/` intents are not yet bound to multi-tab operations through
`scheduler/`. It is the largest of the three and needs real Playwright work
against a live page - the browser channel is still the piece this project
has never exercised. Said plainly rather than half-built.

`JARVIS_OFFLINE=1` still shields the suite: neither new module opens a
socket, and the OpenRouter tests fake the transport entirely.

## Hardware cycle (2026-09-16) - the barge-in number was measured wrong

The `hardware` suite has **never been run in this project's history**. It was
written, marked, deselected by `addopts`, and left. Run now: **11 passed**,
including `test_real_microphone_and_speaker_round_trip`, which closes the
oldest open item in this file ("Not run: the real microphone and the real
speaker").

Devices: input `Microphone (AB13X USB Audio)`, output `Headphones (Nirvana
Crown)`. Both real, both present, both exercised.

### The correction that matters

| barge-in, stop -> quiet | p50 | p95 |
|---|---|---|
| **as documented** (hardware faked) | 0.654 ms | 1.056 ms |
| **on the real sound card** | **196.75 ms** | **207.78 ms** |

**Three hundred times slower than the figure this file has been quoting.**

The 0.65 ms was never wrong as arithmetic - it measures the gap between
`stop()` being called and the pipeline noticing the flag, which is exactly
what the regression test for the swallowed-stop bug needs. It was wrong as a
*claim about the assistant*, because the sound card was not in the path. The
real cost is PortAudio aborting the output stream plus the buffer the device
has already committed to playing, and no amount of Python gets underneath it.

Two honest limits on the new number itself:

- It is **`stop()` returning**, which is an upper bound on audible silence -
  the abort happens inside that window, so the speaker probably goes quiet
  sooner. Measuring the audible edge needs loopback capture, and the current
  output device is headphones, which the microphone cannot hear. Not faked,
  not guessed, just not measured.
- n=10 on a laptop with no realtime scheduling guarantees.

~197 ms is still a usable barge-in: interrupt JARVIS and it stops within a
fifth of a second. It is simply not sub-millisecond, and this file implied it
was.

### `tests/test_voice_hardware_latency.py`

Three `hardware`-marked tests that print timings instead of asserting
thresholds. A wall-clock audio assertion on a non-realtime OS is a flaky test
pretending to be a standard; the measurement is the deliverable, so it is
printed under `-s` and recorded here.

The microphone test asserts its *timeout is honoured* (2011 ms for a 2000 ms
listen) rather than asserting speech was heard - a test needing someone to
talk cannot run unattended, and one asserting silence fails when a door
closes.

## Runtime provisioning (2026-09-16)

`.env` now exists (gitignored), local-first: `LM_STUDIO_BASE_URL` on 1234,
no cloud key set. A key is left *unset* rather than placeholdered on purpose -
`brain/models.py` distinguishes "not set" from "does not look like a key",
and a placeholder produces the second, noisier failure.

**`JARVIS_OFFLINE` is test-only, verified rather than assumed.** It appears
in `tests/conftest.py` and `memory/embeddings.py` and nowhere else; it is not
in `.env`, not in `config/`, not in the shell. Checked in a live process:

```
offline() in a live process: False
first build (probes):   3052.84 ms -> hashing
second build (cached):     0.01 ms -> hashing
```

So live execution still probes for a local embedding server (3.0 s once,
because LM Studio is not running - it returns immediately when it is), and
the per-store repeat is now 0.01 ms. The block cannot leak into runtime.

## Latency cycle (2026-09-16) - the 3 seconds were not where I said they were

Full suite **1600 passed, 23 deselected, 49.4s** - down from **118.4s**, with
17 tests added. Branch `wire-people-reflex` merged to master first (`7393fff`).

### The correction

The previous cycle blamed the slow tests on the model router probing for
providers. That was wrong for most of them. `cProfile` on a single
`ActionEngine` construction with `llm=object()` already supplied - so no
router probe possible - still showed **3.086 s**, and named the culprit:

```
3.068s  memory/store.py:40(__init__)
3.047s  memory/embeddings.py:187(build_embedder)
3.037s  urllib/request.py:138(urlopen)
3.015s  {method 'connect' of '_socket.socket'}   ncalls=2
```

`build_embedder()` probes LM Studio with `urlopen(..., timeout=1.5)`.
`ncalls=2` is the whole story: `localhost` resolves to both `::1` and
`127.0.0.1`, nothing listens on either, and each address family waits the
full timeout. **3.0 s per `MemoryStore`, and a store is built per engine.**

Guessing named the wrong subsystem; the profiler named the right one in one
run. Roughly a third of the suite's runtime was spent connecting to a port
that has never been open on this machine.

### The fix, at the source rather than in the tests

- The probe is **cached per process** (`_PROBED`), so a dead port is probed
  once instead of once per store. `refresh=True` re-probes after starting a
  server.
- The **resolved model travels with the verdict**. `LMStudioEmbedder
  .available()` is what discovers *which* served model embeds; rebuilding
  from a cached verdict without it would point every later store at no model.
  Caught by writing the test, not by reading the code.
- `JARVIS_OFFLINE=1` skips probing entirely. `tests/conftest.py` sets it for
  the whole session, so **no test opens a socket by accident** - the hard
  boundary, in one place, rather than a stub sprinkled through every file.

Propagating `llm=object()` across the test files would have fixed almost
none of this: `test_upgrades.py` already passed it and still paid 3.1 s per
test.

### Multi-token recipients (`graph/contacts.py`)

`resplit_recipient()` regrows a one-token recipient into the body while a
*registered* alias still matches, longest winning. "whatsapp mata shri
hello" now resolves to Mata Sri with the body "hello", where it previously
had to ask.

It can **correct a recipient, never invent one** - only registered aliases
are candidates, so "message sandeep kumar hello" still clarifies. Bounded at
`MAX_RECIPIENT_TOKENS` (4) lookups, and a test counts them. When the longer
name eats the entire body ("message mata shri") the result is a question,
not a draft of the empty string.

This is why "mata" stayed out of the contact book: the fix belongs in the
splitting, not in the alias list. An alias of "mata" would have resolved the
same sentence while drafting a message whose body began "shri hello".

### The voice shortcut now feeds the reflex arc

`_run_voice_route` sends a resolved DIRECT route straight to `run_tool`,
bypassing `ActionEngine.execute` - and therefore bypassing `confirm()`. The
fast path carries the *most frequent* commands, so the net was being denied
exactly the samples it most needs while collecting only from slow requests.

`VoiceRoute` now carries `fastpath_intent` (distinct from its assistant-level
`intent`) and `ActionEngine.observe_route()` records the sample. Carried
rather than re-derived, so the two paths cannot disagree; a test asserts both
paths produce the same label.

### Measured after the change (3000 iterations each)

| path | p50 | p95 | p99 |
|---|---|---|---|
| DIRECT route, no contact book | 0.0125 ms | 0.0146 ms | 0.0375 ms |
| DIRECT route, book loaded | 0.0123 ms | 0.0139 ms | 0.0361 ms |
| message, single-token alias | 0.0313 ms | 0.0423 ms | 0.0877 ms |
| message, multi-token resplit | 0.0431 ms | 0.0678 ms | 0.1239 ms |
| unknown recipient -> CLARIFY | 0.0183 ms | 0.0222 ms | 0.0524 ms |

Loading the contact book costs the DIRECT path **nothing** (0.0123 vs
0.0125 ms is noise). The resplit costs ~12 us on the message path only.

### On "as fast as the eye"

Worth stating plainly, because it decides where work should go next. Human
vision needs roughly **13 ms** to register that an image was present at all
and **100-150 ms** to recognise what it is. This router decides in
**0.012 ms**. It is already about four orders of magnitude faster than the
eye, and has been since the fast-path cycle.

Nothing measurable is left in this layer. What a person actually waits on,
in order of size: no local model (the blocker below), the external service
(YouTube: 300-900 ms to results), and the 1-3 s a human spends finishing the
sentence - which the streaming cycle already measured and could not beat.
Shaving microseconds off a path that costs 12 of them cannot be felt.

## Wiring cycle (2026-09-16) - two built things finally called

Full suite **1583 passed, 23 deselected** (1561 + 22 in `tests/test_contacts.py`).

Both subsystems wired here already existed, were tested, and were reached by
nothing in `src/`. A grep settled it: `PersonRegistry(` and the reflex arc's
`observe`/`confirm` appeared **only in test files**. `ActionEngine` built a
bare `FastPathRouter()`, so the identity layer was unreachable from the
running assistant, and `reflex/` predicted into an empty room.

### The contact book (`graph/contacts.py`)

`PersonRegistry` resolves names but does not persist them; the graph
persists edges but an alias is not an edge. "mummy" is not a fact about the
world, it is how one operator addresses one person - so aliases needed their
own store. `config/contacts.json`, loaded at startup, hand-editable.

`load_contacts()` is deliberately total: missing file, unreadable file,
malformed JSON and malformed record all return or skip rather than raise.
One bad record is skipped alone rather than discarding the file, because a
typo in the ninth contact silently unregistering the other eight is exactly
how a message reaches the wrong chat.

**The non-regression that mattered.** Attaching an *empty* registry is worse
than attaching none: `resolve()` returns UNKNOWN for every name, so each
"message X" becomes "I don't have a contact called X" - a confident refusal
built from zero information, replacing a planner attempt that might have
worked. So the router gets `people=self.people or None`: the book is
attached only when it holds someone. A test pins the old behaviour for the
empty case.

`config/contacts.json` ships with one contact, the 2026-09-11 misfire's
intended recipient, aliased across both spellings seen in practice
(`mata sri` / `mata shri`) plus `mummy|mataji|maa|mom|mother`. Resolution
changes nothing about authority: `send_message` stays `always_confirm`,
`RiskLevel.HIGH`, and `SEND_MESSAGE` can never reach DIRECT - a test asserts
that with the recipient fully resolved.

**A measured limit of the aliases, found by running them.** The bare
phrasing takes a *single token* as the recipient, so `mummy` and `mataji`
resolve end to end but `whatsapp mata shri hello` extracts
person="mata", message="shri hello" and comes back as a question. Adding
"mata" as a single-token alias would make it resolve - and would draft a
message whose body is "shri hello", her own name eaten into the text. The
question is the better outcome, so "mata" is deliberately *not* an alias
and a test pins that.

### The reflex arc (`ActionEngine.execute`)

`observe()` before routing, `confirm(route.intent)` after. Untrained the
model is silent by design, so the observation costs a vector build and
returns None - but `confirm` is the point: NEXT.md has said since the reflex
cycle that "real accuracy needs real `confirm()` data", and there was no
code path producing any. Now every request produces one sample.

`Intent.UNKNOWN` is excluded because `vector.LABELS` is built as
`tuple(i for i in Intent if i is not Intent.UNKNOWN)` - recording it would
put a label in the training set that the net has no output slot for.

**Honest about what the signal is.** `route.intent` is the *classifier's*
label, not verified ground truth. A net trained on it learns to anticipate
the regex layer - which is legitimately the thing being pre-warmed, but is
not the same as learning the user, and the accuracy it eventually reports
will be accuracy against regex output. Said plainly in the code comment too.

`_reflex_state` reads only already-cached perception (`world.screen
.active_app`), never triggering a fresh observation: a screenshot to fill
one slot of a 49-wide vector would cost more than everything the fast path
saves. Broken or absent perception yields `""`, under test.

Wiring changed no behaviour of either subsystem: the reflex arc still holds
no tool registry, and a test re-asserts the absence of `execute`/`run`/
`act`/`dispatch` on the engine as wired, not just as constructed in isolation.

### A 55x test-time fix, and what it revealed

`tests/test_contacts.py` first ran in **35.12s** for 21 tests, 34.7s of it in
two `execute()` calls. The engine was building its own model router and
probing every provider; on a machine with no model that is tens of seconds of
connection timeouts. `llm=object()` removed it: **0.63s**, same 21 tests.

Worth noting as a measurement, not just a fix: the model blocker below is not
only stopping planning, it is silently making anything that touches
`ActionEngine.execute` slow.

### Still not wired after this cycle

`reflex/stream.py` (`StreamingRouter`) builds its own `FastPathRouter()` and
is not connected to the voice loop - mid-utterance warming remains
unreached from the runtime. `voice/commands.py` needed no change: `main.py`
already passes `fastpath=self.actions.fastpath`, so the contact book reached
the voice path the moment the engine's router got it.

## Bilingual + media cycle (2026-09-16)

Full suite **1561 passed, 23 deselected**. New: `fastpath/hinglish.py` (25 tests),
`fastpath/media.py` + `Intent.PLAY` (19 tests).

**A Unicode bug that silently blocked every Hindi command.** `normalize()` used
`[^\w\s./:-]`. Python's `\w` matches Unicode *letters* but NOT combining
marks, and Hindi vowels are combining marks - so "मेरा" normalised to "म र" and
every Hindi word was shredded into bare consonants before classification. The
Devanagari range is now listed explicitly. Found by measuring, not by reading.

**`hinglish.py` rewrites verb-final Hindi into English verb-initial form.** Not
translation, no model: a verb table plus a reordering rule. "YouTube खोलो" ->
"open YouTube". A miss returns the input unchanged so it reaches the planner
rather than being mangled into a wrong match.

**`media.py` builds a search URL instead of driving a search box.** Typing into
a page costs a navigation, render, focus, keystroke sequence, debounce and hit
test, each a place the DOM can have changed. Every listed site takes the query
as a URL parameter: one round trip, nothing to break. An unknown site returns
None rather than defaulting - defaulting would quietly play the song somewhere
the user did not ask for.

**`page_goto` / `page_click` were not built: they already exist** as
`browser_navigate{url,wait_for}` and `browser_click{selector,text}`.

**The measured honesty about "milliseconds":** our share of a play request is
microseconds (route 0.010 ms, URL build ~0.004 ms). YouTube's share is 300-900 ms
to results and 400-1500 ms to first frame. JARVIS adds nothing measurable; the
song does not start instantly, and no architecture on this machine changes that.

**Still open:** "open youtube AND play arijit singh" routes to the planner. The
`seq` output exists in the prompt block (JARVIS/6) but not in the router - a
multi-clause utterance still escalates rather than emitting a step array. That
is the next real gap.

## Phone cycle (2026-09-20) - the phone leg, built and wired

Full suite verified **2000 passed, 28 deselected, 101s** (1653 baseline + 347).
Accounting, so the number is checkable rather than asserted: 26 new rows in
`test_fastpath.py::PHRASINGS` (parametrised) + 27 `test_interaction_graph` +
63 `test_entity_resolution` + 25 `test_phone_protocol` + 63 `test_phone_bridge`
+ 28 `test_call_fast_lane` + 59 `test_phone_notifications` + 11 `test_phone_demo`
+ 9 `test_phone_latency` + 26 `test_phone_engine` + 8 `test_phone_cli`
+ 2 `test_voice_commands` = 347.

### What the audit found before anything was written

`devices/__init__.py` said it plainly and was right: *"There is no transport,
no phone application, and no synchronisation loop."* The security posture
(pairing, constant-time secrets, sync classes) existed; nothing else did.
Zero Android code in the repository. `tools/whatsapp.py` is a PC-side
WhatsApp-Web bridge and is still deliberately unregistered.

Three environment facts, verified before design, that shaped every decision:

1. **No Android toolchain on this machine.** No `adb`, no JDK, no Gradle, no
   Android SDK. An APK cannot be built, signed, installed or verified here.
2. **The WhatsApp bridge was never set up.** No `data/whatsapp/`, port 8080 dead.
3. **No model.** LM Studio on 1234 is not responding. Unchanged blocker.

(1) is why the transport is ADB rather than a custom Android agent: it needs
nothing installed on the phone, so it is the only path that could be built
*and tested* here. It was Gautam's explicit choice when the trade-off was put
to him.

### New packages

- **`src/jarvis/interaction/`** - the Recent Interaction Graph (§2, §3, §17).
  `events.py` gives every source one shape; `graph.py` keeps the recent ones
  with O(1) slot access; `references.py` is the EN/HI/Hinglish reference
  lexicon; `resolver.py` scores candidates and decides execute / confirm /
  disambiguate / ask.
- **`src/jarvis/phone/`** - `protocol` (the signed envelope and closed command
  set), `adb` (transport + parsers), `audio` (speaker/mute, and a careful
  account of what ADB cannot do), `bridge` (persistent connection, event pump,
  diagnostics), `calls` (the §28 fast lane), `__main__` (the setup CLI).
- **`src/jarvis/notifications/`** - `parser`, `dedup`, `classifier`, `pipeline`.
- **`src/jarvis/speech/status.py`** - §15's vocabulary. There was no "Boss"
  anywhere in `src/` before this.
- **`src/jarvis/tools/phone.py`** - four tools, so calls go through the same
  registry, permission gate, audit log and verifier as everything else.

### Measured on this machine (fake device, 300 iterations)

| span | p50 | p99 |
|---|---|---|
| context lookup (slot read) | **0.0004 ms** | 0.0008 ms |
| entity resolution | **0.056 ms** | 0.144 ms |
| intent classification | 0.063 ms | 0.192 ms |
| full route (intent+context+entity) | **0.143 ms** | 0.338 ms |
| serialise + HMAC sign | 0.007 ms | 0.013 ms |
| total decision path | **0.28 ms** | 0.75 ms |

Re-run with `PYTHONPATH=src python -m pytest tests/test_phone_latency.py -q -s`.

**What those numbers are not.** They are JARVIS's own share of the work against
a device that answers instantly. They exclude speech recognition, the USB round
trip (tens of ms per adb command on real hardware), Android's scheduler, the
carrier, and the person answering. On a real phone the excluded terms dominate,
and this machine cannot measure them because it has no adb and no device.
§28E's "few milliseconds" is honoured for the decision path and is not claimed
for anything else.

### Three real bugs the tests found, not the reading

1. **The credential filter only caught numeric secrets.** `password: hunter2`
   was written to a durable local store as a preview. `_NEVER_PREVIEW` now
   treats whatever follows the label as the secret.
2. **The replay window could be flooded into forgetting a live nonce.** It
   dropped the oldest half at the cap; with every nonce sharing a timestamp
   that included the one being protected, so a flood made a captured envelope
   replayable. It now **refuses** at saturation rather than evicting. Refusing
   is the safe failure; evicting hands the attacker exactly what they came for.
3. **`ensure_connected` trusted its cache forever.** A phone unplugged
   mid-session stayed "connected" until some later command failed, so the
   operator's first signal was a call failure rather than "the phone isn't
   connected". Now a 2 s TTL: O(1) on the hot path, truth within seconds.

A fourth was found by reading: the health check tested `"NotificationRecord" in
output`, which passed on an empty dump only because `"NotificationRecords: 0"`
contains it as a substring. Passing by accident is not passing.

### Two gaps in existing code, closed

- **`Tier.CLARIFY` was produced by the router and consumed by nothing.** The
  question was written, costed no model call, and was discarded - the request
  fell through to a planner that on this machine has no model, so the operator
  got a failure instead of a question. `ActionEngine._execute_clarify` handles
  it now. §28A depends on "Rahul or Aman?" actually being asked.
- **`security.trusted_automation` in `settings.yaml` would have been inert.**
  `PermissionPolicy.from_profile` reads the calibrated profile; `settings.yaml`
  is a different store. A security setting that reads as applied and changes
  nothing is worse than no setting, so `ActionEngine._apply_configured_automation`
  overlays it (profile wins where it has an answer).

### The autonomy reversal - stated plainly

**§28A/§28F ask for zero-confirmation execution. Gautam was asked whether that
extended to messages as well as calls, with the 2026-09-11 misfire named as the
reason to hesitate, and chose "calls and messages both auto-execute".** That is
recorded here because it reverses a rule this project paid for.

What changed: `config/settings.yaml` now lists `place_call` and `send_message`
under `security.trusted_automation`, and §24's own wording allows it -
*"unless explicitly configured for trusted automation"*.

What did **not** change, deliberately:

- `send_message` is still in `ALWAYS_CONFIRM_CATEGORIES` and still
  `RiskLevel.HIGH`. The setting removes the asking, not the classification. A
  test pins that it stays on the list, because if it ever leaves, every default
  install loses the protection - not just the one operator who opted in.
- Auto-send routes to `whatsapp_send`, which **addresses a JID**, never
  `app_draft`, which types into whichever chat is focused. The focused-chat
  mechanism *was* the 2026-09-11 bug and it is untouched.
- `financial_transaction` remains hard-denied and cannot be listed. Configuration
  is dropped with a warning if it tries. A test pins that too.
- Nothing is trusted by default. An empty list restores the gated posture.

### Honest limits - do not claim these as verified

- **No real phone has ever been connected to this.** Every test runs against
  `tests/fake_phone.py`, which speaks real `dumpsys` formats but is a double.
  Real dial latency, real call-state reporting on Gautam's actual handset, real
  notification formats from his Android build: all unmeasured.
- **Speakerphone and mic mute probably will not work over ADB on most devices.**
  There is no supported `adb` equivalent of `setSpeakerphoneOn`. `audio.py`
  tries `cmd audio` (absent on most builds), then in-call UI automation
  (vendor-specific and fragile), and **always verifies by reading state back**.
  When it cannot verify, it says so - `CallOutcome.CONNECTED_UNCONFIGURED` and
  "Boss, Rahul is connected, but I couldn't mute the microphone." This is the
  expected common case, not an edge case.
- **`service call audio <n>` is deliberately not implemented.** The transaction
  number differs per Android version and a wrong one can wedge the audio
  server. Not a trade worth one saved tap.
- **`CallOutcome.UNVERIFIED` is a real outcome, not a bug.** A device whose
  telephony state adb cannot read gets "I sent the call, but this phone won't
  report its call state, so I can't confirm it actually started."
- **Outgoing WhatsApp messages sent by hand on the phone are not observed.**
  ADB sees the *notification shade*, which carries incoming messages. The
  demo's `LAST_MESSAGED_CONTACT` is fed by JARVIS's own sends, by the incoming
  side of a conversation, and by `note_outgoing_message`. A custom Android
  agent with an AccessibilityService would close this; ADB alone cannot.
- **HMAC authenticates, it does not encrypt.** `Envelope.confidential` is
  False and nothing sets it. Confidentiality arrives with the WebSocket
  transport and TLS.

### Setting it up

```powershell
.\scripts\setup_phone_bridge.ps1            # downloads platform-tools, explains the grant
$env:PYTHONPATH="src"; python -m jarvis.phone --describe
$env:PYTHONPATH="src"; python -m jarvis.phone --watch 30
$env:PYTHONPATH="src"; python -m jarvis.phone --call +91XXXXXXXXXX   # your own second number
```

Then put real numbers in `config/contacts.json` - a contact with no `phone` is
one JARVIS can name and will refuse to dial, which is the honest failure.

### The three execution modes

Recorded in agent memory as `jarvis-execution-modes`: `ULTRA_LOW_LATENCY`
(deterministic, no model, sub-ms), `LOW_REASONING` (small model, bounded
budget, ambiguity only), `ULTRA_LATENCY_REASONING` (full model, no latency
cap). Every new capability declares which one it is.

### Still not wired after this cycle

`src/jarvis/scheduler/` (`PriorityScheduler`, P0-P4) is **still reached by
nothing in `src/`** - the same "built, tested, called by no one" state the
contact book and the reflex arc were in before the wiring cycle. A grep for
`PriorityScheduler(` finds only `tests/`. §22 is therefore honoured *within*
the phone leg, by a different mechanism: `PhoneBridge.priority()` makes the
event pump stand down while a call is in flight, because both share one
`PersistentShell` lock and a `dumpsys notification` sweep would otherwise sit
in front of the telephony read that decides what to tell the user. Wiring the
scheduler into `ActionEngine.execute` proper is its own cycle and was not
attempted here.

### Next, in order

1. **Attach a real phone.** Everything above is software-verified and
   hardware-unverified, and the gap will not close by writing more code.
   `python -m jarvis.phone --describe` is the first command.
2. **Then measure the real numbers** - adb round trip, dial-to-ring, whether
   this handset reports `mSpeakerphoneOn` at all.
3. **Only then** consider the Android agent (`NotificationListenerService` +
   `AccessibilityService` + WebSocket), and only for what ADB provably cannot
   do: observing outgoing messages, and reliable audio routing.

## Uncommitted work in flight (as of 2026-09-10)

22 files total — the 14 below, plus `NEXT.md` and the 7 new test files listed above.
**All green under the test suite.**

The original 14, ~1,555 lines:

- Modified: `planner/planner.py` (+220), `tools/files/operations.py` (+132),
  `tasks/engine.py`, `tasks/task.py`, `commands/actions.py`, `main.py`, `tools/catalog.py`,
  and the two test files `test_planner.py` (+242) / `test_upgrades.py`.
- New: `tasks/references.py`, `tools/answer.py`, plus `test_answer.py`,
  `test_file_tools.py`, `test_references.py`.
- `AnswerTool` and `CreateDirectoryTool` are both registered in `tools/catalog.py`.

Last commit: `6f90133` "Warm the model at startup, run independent reads concurrently".
JARVIS last actually ran at **2026-09-10 01:24** — `logs/audit.log` shows plans created,
tools executed and tasks succeeding.

## Blocker: the brain has no model to think with

Neither half of the hybrid is live right now (verified):

- **Local** — nothing listening on port 1234; LM Studio is not running. Pull
  `qwen2.5-7b-instruct` (Q4_K_M) in the LM Studio app, then Developer → Start Server.
- **Cloud** — there is **no `.env` file at all** in this copy. Copy `.env.example` and set
  `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`.

Either one alone makes the brain work; both gives real routing. Check with:

```powershell
$env:PYTHONPATH="src"; python tests\env_check.py
```

## Safest next steps, in order

1. Clear the model blocker above — nothing that depends on real planning can be verified until then.
2. Review and commit the 14 in-flight files (they are green; leaving them uncommitted risks losing them).
3. Decide what to do about the divergent copy under the home directory — keep as separate history, cherry-pick, or archive. Requires an explicit call.
4. **HUD backend** (`hud/server.py`) — FastAPI + WebSocket streaming the existing event bus.
5. **HUD frontend** — React/TS command center.
6. Telemetry (CPU/GPU/RAM/VRAM) feeding the HUD.

Reuse the existing tool layer as the action layer — it already has the right interface. Do not rebuild it.

## Pushing to GitHub (still not done)

`gh` is installed but needs a browser login you have to do yourself. In Claude Code, prefix with `!`:

```
! gh auth login
```

GitHub.com → HTTPS → login with a web browser. Then, from `C:\screate\jarvis-assistant`:

```
! gh repo create jarvis-assistant --private --source=. --push
```

`--private` is what keeps it private. Verify with `gh repo view jarvis-assistant --json visibility`.
`.gitignore` covers `.env`, `data/`, `logs/`, `.venv` — only `.env.example` with placeholders is tracked.
