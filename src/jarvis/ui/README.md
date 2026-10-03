# JARVIS HUD

A transparent, click-through desktop overlay: a WebGL particle core that
reacts to what the assistant is actually doing, fed by measured telemetry
rather than decoration.

```
ActionEngine ──publish()──▶ TelemetryHub ──/ws/telemetry──▶ React + R3F
   (never blocks)          (drops frames)     (WebSocket)     (shader uniforms)
```

## Run it

**Backend** (Python; needs `fastapi`, `uvicorn`, `websockets`):

```powershell
$env:PYTHONPATH="src"; python -m jarvis.ui.server
# or, to build the UI with no assistant running:
$env:PYTHONPATH="src"; python -m jarvis.ui.server --demo
```

Serves `http://127.0.0.1:8787` — `/health`, `/api/latency`, and the stream at
`ws://127.0.0.1:8787/ws/telemetry`. Bound to loopback and never `0.0.0.0`:
this stream narrates what is on your screen and which contacts are being
addressed.

**Frontend** (Node; first run downloads Electron and Three.js):

```powershell
npm --prefix src/jarvis/ui/app install
npm --prefix src/jarvis/ui/app run dev
```

`dev` starts Vite on 5173 and then Electron against it. `npm run build`
produces `app/dist` for the packaged path.

## Hotkeys

| Key | Effect |
|---|---|
| `Ctrl+Shift+J` | Toggle whether the overlay accepts the mouse |
| `Ctrl+Shift+H` | Hide/show without dropping the GL context or socket |
| `Ctrl+Shift+K` | Hide/show the island |

## The island

A Dynamic-Island pill at the top centre of the primary display, under the
camera. It grows to *Listening / Thinking / Working* with the intent and a
level meter while a turn runs, shows *Done* with the outcome and measured time,
and collapses when idle. Click it to pin a detail card with quick actions.

```powershell
npm --prefix src/jarvis/ui/app run island        # vite + island (dev)
npm --prefix src/jarvis/ui/app run start:island  # built bundle
```

`main.py` now starts this backend itself (`JARVIS_HUD_SERVER=0` turns that
off), and serves the built pages at `/hud/`. The island loads, in order: the
Vite dev server, `http://127.0.0.1:8787/hud/island.html`, then `file://`. The
served copy shares the backend's origin, so its socket needs no token; from
`file://` it does, and the shell moves to the served copy once JARVIS answers.

Quick-action chips send only an **id** over IPC. The text each id runs lives
in `main.js` (`QUICK_ACTIONS`), so the page cannot ask for anything else.

## Commands from outside: `POST /api/command`

How AutoHotkey and the island hand JARVIS a request. It runs through
`JARVIS._respond_to` - the same router and permission gate as voice - one
turn at a time. Body: `{"text": "...", "label": "Ctrl+Alt+Y"}`.

It requires an `X-Jarvis-Client` header. That is the CSRF defence: a web page
can POST to loopback without CORS, but only a *simple* request; a custom header
forces a preflight this server never answers. Foreign origins are refused as
for the socket. Measured on this machine, route-only (no tool run): warm p50
1.53 ms, p99 3.92 ms, cold first call 45 ms.

`scripts/ahk/jarvis_hotkeys.ahk` (AutoHotkey v2) is the keyboard client:
Ctrl+Alt+Space ask anything, Ctrl+Alt+S search the selection on YouTube,
Ctrl+Alt+Y / W / R / T for YouTube, WhatsApp, read screen, task status.

The overlay is click-through by default. `setIgnoreMouseEvents(true,
{ forward: true })` keeps mouse *movement* flowing to the renderer while
clicks pass through, so hover effects survive click-through mode — without
`forward` the renderer stops seeing the cursor entirely.

## The rule this design exists to keep

**A display must never slow the thing it displays.** `TelemetryHub.publish()`
is synchronous, non-blocking, and never awaits a client. Each subscriber owns
a bounded queue; one that stops reading loses frames and raises its `dropped`
counter, and the producer is untouched.

Dropping is correct, not a compromise: telemetry describes *now*, so a frame
from four seconds ago redrawn late is worse than a frame skipped. Same
reasoning as `reflex/peer.py` — old data is not cheaper data, it is wrong
data.

Measured: `publish()` with 50 stalled subscribers costs **6.7 µs**.

## Files

| Path | What it is |
|---|---|
| `hub.py` | The boundary. Bounded per-subscriber queues, drops rather than blocks. |
| `server.py` | FastAPI app: `/health`, `/api/latency`, `/ws/telemetry`. |
| `main.js` | Electron shell: transparent, frameless, always-on-top, click-through. |
| `preload.js` | The only bridge to the renderer — three functions, no filesystem. |
| `app/src/Core.jsx` | 5,000-point shader particle core. |
| `app/src/useTelemetry.js` | WebSocket client. Frames land in a ref, not React state. |
| `app/src/App.jsx` | Canvas plus the numeric readout. |

## Two deliberate choices in the renderer

**Frames land in a ref, not React state.** At 60 FPS, `setState` per frame is
60 reconciliations a second to move numbers only the GPU reads. The render
loop samples `live.current`; React state carries only what changes the DOM.

**The CPU builds the buffers once; the vertex shader does the motion.**
Recomputing 5,000 positions in JavaScript every frame is the standard way to
build a particle system that hits 60 FPS in a demo and stutters under load.

Colour is a spring from `#00f3ff` (observing) to `#ff3366` (routing), and
`uStress` is driven by the slowest measured span against a 50 ms budget —
the point at which a person starts to feel a delay.

## What is verified, and what is not

Verified here: the Python backend (20 tests — the boundary, the wire format,
the socket), and that every frontend file compiles under esbuild.

**Not verified:** the rendered output. Nothing in this session ran
`npm install`, launched Electron, or measured a frame rate. The 60 FPS target
is a target, not a measurement. The first person to run `npm run dev` is
doing the first real test of the visual layer.
