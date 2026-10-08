# JARVIS Secure VM: design

Date: 2026-10-08. Status: design approved in chat, written for review.
Sub-project 2 of 4 from the 2026-10-08 request:
1. Revive JARVIS. Done: auto-start at login (`347599e`) plus two bug fixes.
2. **Secure VM + Sentinel** (this document).
3. Deep control of every app.
4. Extras beyond Muse.

## 1. Goal

Give JARVIS a sealed computer of its own where it can do web work on its own while Gautam is away:
- college and job portals;
- shopping and travel up to the payment page;
- email and message triage;
- research and downloads.

All of it is driven by the **full JARVIS brain**, under permissions Gautam sets in advance, and it must be safer than Meta's Muse Secure VM.

This builds on the existing code, as RULE 1 requires: `BrowserSession`, `PermissionManager`, `safety/financial.py`, `safety/forms.py`, `CredentialVault`, `TaskStore`, `AuditLog`, `PresenceTracker` and the DPAPI `Vault`.

### Non-goals (v1)
- A Windows VM. Windows 11 Home has no Hyper-V Manager or Windows Sandbox, so the VM is a Linux container. Gautam's Windows apps get deep control on Windows itself in sub-project 3.
- A cloud VM. Gautam chose the laptop, so the VM works only while the laptop is on.
- JARVIS paying for anything. The financial hard block stays.
- These are deferred to sub-project 4:
  - snapshots and rollback;
  - a disposable VM per task;
  - a hash-chained audit;
  - video replay;
  - full-volume encryption;
  - a phone live view.

## 2. Decisions (Gautam, 2026-10-08)

| Question | Choice |
|---|---|
| Where the VM runs | On the laptop (Docker + WSL2) |
| Architecture | Brain on Windows, browser in the VM |
| Approvals while away | ntfy push to the phone, with Approve/Deny buttons |
| Money | Stop at the payment page; Gautam pays in the live view |
| Permission preset | **Strict**, for background/VM jobs only |
| Direct voice commands | Keep the 2026-09-20 rule (messages to a contact resolved at ≥0.90 send without asking) |
| VM jobs | Portals, shopping/travel, mail/message triage, research/downloads |

## 3. Architecture

```
WINDOWS HOST                                   VM: Docker container "jarvis-vm"
+--------------------------------------+       +-----------------------------------+
| JARVIS (one brain, one memory)       |       | Chromium, profile on /data        |
|  ActionEngine / TaskEngine / planner |  CDP  |  Xvfb virtual screen + noVNC      |
|  VMBrowserSession  ------------------+=======>  auth proxy (per-start token)     |
|  Sentinel  (approves; outside VM)    |       |  no Windows drives, no host keys  |
|  CredentialVault (passwords, DPAPI)  | noVNC |  caps dropped, non-root, 1.5 GB   |
|  JobStore + JobRunner                |<------+  egress: normal internet          |
|  island: approval card + VM view     |       +-----------------------------------+
+------------------+-------------------+
                   | ntfy.sh (secret topics; short summary only)
                   v
            phone: Approve / Deny
```

Trust boundary: the VM is where untrusted web content runs. It holds no passwords and no host keys, and it cannot approve anything. Sentinel and the vault live on the host.

## 4. Components

New code goes in `src/jarvis/vm/` and `src/jarvis/sentinel/`, and the image in `vm/`. Each unit has one job and is tested on its own.

### 4.1 VM image (`vm/Dockerfile`, `vm/entrypoint.sh`)
- Debian slim, Chromium, Xvfb, x11vnc + noVNC (websockify), and a tiny CDP auth proxy.
- Runs as a non-root user `jarvis`.
- Chromium:
  - `--user-data-dir=/data/profile`, which is not the default directory, so Chrome 136's block on remote debugging of the default profile does not apply;
  - `--remote-debugging-port` bound to 127.0.0.1 *inside* the container;
  - `--password-store=gnome-libsecret` (see 4.10).
- The auth proxy is the only thing listening on the container interface for CDP. It accepts a connection only with `Authorization: Bearer <token>`.
- noVNC uses a per-start VNC password.
- Chromium keeps its own sandbox through a custom seccomp profile (the well-known `chrome.json` approach), **never `--no-sandbox`**. If that cannot work on Docker Desktop, stop and ask Gautam; do not fall back silently.
- Image tag `jarvis-vm:1`. The image is built locally from the Dockerfile, with no third-party prebuilt image.

### 4.2 VM manager (`vm/manager.py`)
- `ensure_running() -> VMEndpoint`:
  1. start Docker Desktop if the engine is down (`docker desktop start`, or launching `Docker Desktop.exe` on versions without that command; waiting at most 120 s);
  2. build the image if it is missing;
  3. `docker run` with `--memory 1536m --memory-swap 1536m --cpus 2 --pids-limit 512 --cap-drop ALL --security-opt no-new-privileges --security-opt seccomp=vm/chrome.json --read-only --tmpfs /tmp:size=256m --shm-size 512m -v jarvis-vm-data:/data -p 127.0.0.1:<cdp>:9333 -p 127.0.0.1:<vnc>:6080`;
  4. hand over the per-start token through `docker exec -i` stdin, never env (env shows in `docker inspect`).
- Ports: CDP on `127.0.0.1:9333` and noVNC on `127.0.0.1:6080` by default, set in `config/settings.yaml` under `vm:`. A port already in use fails the start with a clear message; JARVIS does not pick a random port.
- `stop()`: also called automatically after **10 min idle** (no job running and no live view open), so the VM costs 0 RAM when unused.
- `wipe()`: removes the container and the `jarvis-vm-data` volume, which logs out of everything. Asks first.
- `status()`: running, uptime, RAM and current job, for the island and voice.
- Docker is called through the CLI (`subprocess`), which adds no new Python dependency. A `DockerCLI` protocol allows a fake in tests.
- One-time setup step (`python -m jarvis.vm setup`):
  - checks that Docker's disk image is on **D:** and, if not, tells Gautam the exact Docker Desktop setting to change, because C: has 13.5 GB free;
  - writes `.wslconfig` `memory=` only after asking;
  - builds the image.

### 4.3 VM browser session (`vm/browser.py`)
- `VMBrowserSession(BrowserSession)`: `ensure_open()` calls `manager.ensure_running()` and then `chromium.connect_over_cdp(endpoint, headers=...)`. It uses `browser.contexts[0]` and keeps the existing `_forget`-on-close and relaunch-on-dead-context behaviour.
- Downloads land in `/data/downloads` (CDP `Browser.setDownloadBehavior`). `fetch_download()` copies a file to `Downloads\JARVIS-VM\` with `docker cp` and then runs a Microsoft Defender scan on it (`MpCmdRun -Scan -ScanType 3 -File`). A file that fails the scan is deleted and reported.
- The existing browser tools run unchanged on either session. A job chooses the VM session; direct voice commands keep the current host browser.

### 4.4 Sentinel (`sentinel/`)
**Policy** (`sentinel/policy.py`) reads `config/vm_permissions.yaml` and classifies every VM step as **AUTO**, **ASK** or **NEVER**.

Strict preset:

| Action class | Examples | Rule |
|---|---|---|
| read | navigate, extract, screenshot, search, scroll | AUTO |
| download | save a file | AUTO (Defender scan on copy-out) |
| fill | type into a field, except secrets (4.5) | AUTO |
| submit | form submit, "apply", "send", "post", "sign up", "book", "confirm" | ASK |
| account | create an account, change settings | ASK |
| delete | delete or cancel anything | ASK |
| payment | detected by `safety/financial.py` | NEVER: pause, ping, Gautam pays in the live view |
| credentials | change password, 2FA, recovery | NEVER |

A submit is recognised from the clicked element:
- the button's text or role, matched against the submit verbs above;
- `type=submit`;
- a form whose action posts;
- a navigation caused by the click.

When in doubt the step is ASK. Per-job overrides are allowed only toward *stricter*; loosening a job needs Gautam to edit the file himself.

**Review** (`sentinel/review.py`) builds what Gautam sees:
- the site;
- the action in plain words;
- the values about to be sent (secrets as `••••`);
- a screenshot (laptop only);
- the job that asked;
- any shield flags (4.6).

**Confirmer** (`sentinel/confirmer.py`) is a `PermissionManager` confirmation handler and becomes JARVIS's handler for **all** approvals, not only the VM's. This fixes a problem found today: `console_confirm` asks in a console window that is now minimized at login, so approvals time out unseen.
- Present (`PresenceTracker`): an island approval card with Approve/Deny, plus voice "yes"/"haan"/"no". A spoken yes counts only when the voice lock (or the face fallback) verifies Gautam; anyone else's "yes" is ignored. If the voice lock is switched off, approval needs the card or the phone.
- Absent: ntfy push.
- Console: fallback only when the island is not running.
- First answer wins. No answer within **10 min** is Deny. Every decision is audited.

**ntfy channel** (`sentinel/ntfy.py`):
- Two random topics (128-bit), a request topic and a reply topic, kept in `data/sentinel/ntfy.json`, which is gitignored.
- The push carries a one-line summary only: no screenshot, no field values, no URLs with tokens.
- The Approve and Deny buttons post `approve|deny <id> <code>` to the reply topic. `code` is an HMAC of id+decision with a host-only secret.
- Ids are single-use and expire with the request.
- JARVIS listens on the reply topic's JSON stream (httpx).
- Setup shows the topic as a QR code on the island so the ntfy app can subscribe.
- Honest limit: anyone who learns the request topic can approve. The topic name is the secret, like a private link.

### 4.5 Secrets the model never sees (`vm/secrets.py`)
- The planner sees `{{secret:<site>}}` and never the value.
- When a fill step targets a password-type field, and `safety/forms.py` classifies it as a credential for the *same registrable domain* as the vault entry, the host types the value straight into the field over CDP (`locator.fill`).
- The value never enters the model context, the logs or screenshots: the field is masked before capture.
- A mismatched domain is NEVER: this blocks phishing pages.
- Values come from `CredentialVault` (the Windows Credential Manager via `keyring`). Saving one is an explicit voice/typed command, and the value is typed on the laptop, never spoken.

### 4.6 Prompt-injection shield (`vm/shield.py`)
- Page text reaches the planner wrapped as untrusted data: "UNTRUSTED PAGE TEXT … END".
- A rule-based detector flags instruction-like text, e.g. "ignore (all|previous) instructions", "you are now", "send … password/otp/code", "transfer", or hidden text aimed at agents.
- A flag pauses the job and tells Gautam. The next step is forced to ASK, whatever the policy says.
- Each job has a **site allowlist**, set when the job is created. Navigating outside it is ASK.

### 4.7 Jobs (`vm/jobs.py`)
- `Job`:

  | Field | Meaning |
  |---|---|
  | id | Job identifier |
  | goal | Natural language |
  | sites | Allowlist |
  | schedule | `once`, `daily 08:00`, `every 6h` |
  | permissions | Override, stricter only |
  | status | Job state |
  | last_run | Last run time |
  | last_result | Last outcome |

- `JobStore` is SQLite in `data/vm_jobs.db`.
- `JobRunner`:
  - a background loop at `Priority` BACKGROUND (`scheduler/priority.py`), so it never delays a user command;
  - runs each due job through `ActionEngine` with the VM session;
  - prefers running when Gautam is **away or idle**;
  - keeps the laptop awake only while a job runs (`SetThreadExecutionState(ES_SYSTEM_REQUIRED)`, cleared after);
  - persists step progress in `TaskStore`, so a job cut off by a reboot or crash resumes on the next start (auto-start is installed).
- Results go to memory and to an island "VM inbox". Anything important is spoken when Gautam is back, e.g. "Boss, 3 new AI internships on Unstop".

### 4.8 Live view and take-over
- An island "VM" panel embeds noVNC (`127.0.0.1:<vnc>`, per-start password). Voice: "show me the VM".
- "Take over" pauses the running job at a step boundary and gives Gautam the mouse and keyboard. "Hand back" resumes it.
- Payments use this: the job pauses at the payment page and pings Gautam, he pays himself, then hands back or ends the job.

### 4.9 Audit
- Every VM step writes an `AuditLog` event with job id, site, action class, decision and duration.
- A screenshot per step goes to `data/vm/screens/<job>/<n>.png`, with secrets masked and 7-day retention.
- "What did you do in the VM today?" is answered from these.

### 4.10 Confidential mode
- Chromium in the VM stores logins and cookies through libsecret. A gnome-keyring daemon runs in the container and is unlocked at start with a 32-byte key.
- The key is generated once, sealed with the existing DPAPI `Vault` (`voice/vault.py`), and handed over through `docker exec -i` stdin. It exists in the container only in RAM.
- What it protects: a copy of the Docker disk does not reveal the sessions.
- What it does **not** protect: malware running as Gautam (DPAPI unlocks for his account), and the rest of the disk. This laptop has no BitLocker or device encryption (checked 2026-10-08).
- Full-volume encryption is sub-project 4.

### 4.11 Commands (fast path, voice and typed)
- "in the VM, <goal>" / "every morning, check <x>": creates a job and confirms its sites and schedule back.
- "show me the VM", "take over", "hand back".
- "pause/stop the VM" (also stops the job) and "wipe the VM" (asks first).
- "what jobs are running", "what did you do in the VM", "cancel the <x> job".

## 5. Data flow: "every morning, check Unstop for AI internships"
1. The fast path recognises a job request. JARVIS confirms: "Daily at 08:00, sites unstop.com. OK?" On yes, the job is stored.
2. At 08:00, or later if Gautam is at the laptop and busy, JobRunner keeps the laptop awake and calls `manager.ensure_running()` (cold ~10–20 s, warm <2 s).
3. The planner (full brain) plans with the browser tools on `VMBrowserSession`, and each step goes through Sentinel:
   - navigate, search and extract are AUTO;
   - page text passes the shield.
4. Results go to memory and the VM inbox. A step like "apply" would be ASK: an island card, or ntfy if Gautam is away.
5. After 10 idle minutes the VM stops, and the laptop may sleep again.

## 6. Failure handling

| Failure | Behaviour |
|---|---|
| Docker engine down | Start it (≤120 s), else fail the run with "Docker isn't running" and retry at the next schedule |
| RAM: under 1 GB free before start | Defer the run ≤30 min while Gautam is active; run when away; never kill his apps |
| Container crash mid-job | Resume from the last completed step (TaskStore); 2 crashes → job paused, Gautam told |
| CDP auth fails | Restart the VM once, then report |
| ntfy unreachable | Approval stays on the island; still Deny after 10 min |
| Approval timeout | Deny, step skipped, job continues only if the rest doesn't depend on it |
| Payment page detected | Pause, ping, wait for take-over (≤60 min), then end the job as "waiting for you" |
| Shield flag | Pause, tell Gautam, next step ASK |
| Off-allowlist navigation | ASK |
| Laptop off | Job runs at next login (catch-up once, no pile-up) |
| E-stop engaged | No job starts; a running job stops at the next step |

## 7. Resource budget

| Item | Target |
|---|---|
| RAM while a job runs | ≤1.5 GB for the container, plus Docker Desktop overhead (measured in step 1 of the plan) |
| RAM idle | 0 (VM stopped) |
| Disk | Image ≤1.2 GB, on D: |
| Cold start (engine up, container stopped) | ≤20 s |
| Docker engine also off | +≤120 s (Docker Desktop start) |
| Warm start | ≤2 s |
| Approval push latency | ≤5 s |

If Docker Desktop's overhead is above 800 MB, the fallback is a dedicated WSL distro `jarvis-vm` with the same image contents, run without Docker Desktop. That fallback is decided on the measurement and told to Gautam.

## 8. Testing
- Unit tests, all fakes, no Docker:
  - policy classification, including the "in doubt → ASK" and stricter-only override rules;
  - review rendering with masking;
  - the confirmer's present/absent routing, first-answer-wins and timeout;
  - ntfy message format, HMAC and single use;
  - the secret-fill domain check;
  - shield patterns;
  - allowlist;
  - JobStore and schedule maths;
  - JobRunner resume after a crash;
  - manager command lines with a fake `DockerCLI`, idle stop and wipe confirmation.
- An opt-in `vm` pytest mark, like the existing `hardware` and `browser` marks, for real-container tests:
  - build;
  - start;
  - CDP auth refused without the token;
  - no `/mnt/c`;
  - non-root;
  - memory cap;
  - a page loads;
  - a download is copied out and scanned;
  - stop and wipe.
- Live acceptance with Gautam:
  1. one Unstop job;
  2. one ntfy approval from the phone on mobile data;
  3. one payment-page stop with take-over;
  4. one injected test page that must be flagged.
- The full suite stays green (baseline 2855 passed + the new tests).

## 9. Open risks
- Chromium's sandbox under Docker Desktop's seccomp may need the custom profile. If it fails, ask (4.1).
- gnome-keyring in a headless container is fiddly. If it can't be made reliable, confidential mode ships disabled and Gautam is told; it is never claimed.
- Docker Desktop's RAM overhead is unknown until measured (section 7 fallback).
- ntfy.sh is a third-party server and sees the one-line summaries. Self-hosting is not reachable from mobile data without exposing the laptop.

## 10. Build order

Each phase ends green and usable on its own.

| Phase | What | Gate |
|---|---|---|
| A | VM image, manager, `VMBrowserSession`, the `vm` test mark | Measure RAM/start time; decide Docker Desktop vs WSL distro (section 7) and tell Gautam |
| B | Sentinel: policy + Strict preset, review, confirmer (island card, owner-verified voice yes), ntfy channel | Gautam approves one request from his phone on mobile data |
| C | Secret fill, injection shield, site allowlist | The injected test page is flagged; a phishing-domain fill is refused |
| D | Jobs + runner (keep-awake, resume), live view + take-over, audit screenshots, commands | First real Unstop job runs end to end |
| E | Confidential mode (keyring + DPAPI key) | Sessions unreadable from a copied volume; otherwise ships disabled and he is told |
