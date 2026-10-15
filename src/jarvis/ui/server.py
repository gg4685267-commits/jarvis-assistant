"""The HUD's backend: a WebSocket that streams what the assistant is doing.

Deliberately thin. It owns no state the assistant needs, holds no lock the
assistant takes, and its only link to the runtime is `TelemetryHub`, which
drops frames rather than applying backpressure. Killing this process must
be indistinguishable, from the engine's point of view, from nobody watching.

Two sources feed it:

- `TelemetryHub` - phase, intent and measured span durations, published by
  the engine as a turn runs.
- `EventBus` - the lifecycle events the bus already carries ("Everything
  the HUD can observe", per its own docstring).

Run it:

    $env:PYTHONPATH="src"; python -m jarvis.ui.server

Bound to 127.0.0.1 by default and never to 0.0.0.0. This stream narrates
what is on the operator's screen and which contacts are being addressed;
that is not something to serve to a network because a default was
convenient.
"""

#: NOTE: no `from __future__ import annotations` in this module, on purpose.
#: FastAPI identifies a WebSocket parameter from its annotation, and that
#: import lives inside `create_app` so the assistant never needs fastapi to
#: start. With postponed annotations the hint is the *string* "WebSocket",
#: which FastAPI resolves against this module's globals - where it does not
#: exist - so the parameter is taken for a query field and every connection
#: is closed before the handler runs, silently and with no traceback.
#: Evaluating annotations eagerly resolves it to the real local class.

import asyncio
import hmac
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from ..fastpath.latency import LatencyTracker
from .hub import Frame, Phase, TelemetryHub, get_hub

logger = logging.getLogger("jarvis.ui.server")

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787

#: How long a socket may go quiet before a keepalive frame is sent. Without
#: one, an idle assistant is indistinguishable from a dead backend, and the
#: HUD would sit showing stale state with no way to know.
HEARTBEAT_SECONDS = 5.0

#: How often a socket that asked for it (?glance=1) gets the wing snapshot.
#: Once a second matches the clock the island shows beside it; CPU load
#: sampled faster than that is mostly noise anyway.
GLANCE_SECONDS = 1.0


_LOCAL_ORIGIN = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$")


def origin_allowed(origin: Optional[str], token: Optional[str] = None) -> bool:
    """Whether a websocket upgrade may read the telemetry stream.

    No Origin header means a non-browser client, which a hostile web page
    cannot be. A local dev-server origin is allowed. Anything else, including
    the opaque ``null`` of a packaged ``file://`` app, needs the shared token
    in ``JARVIS_HUD_TOKEN``; with no token configured it is refused.
    """
    if origin is None or _LOCAL_ORIGIN.match(origin):
        return True
    expected = os.environ.get("JARVIS_HUD_TOKEN", "")
    return bool(expected) and hmac.compare_digest(token or "", expected)


#: The longest command text accepted from a hotkey or the island. A spoken or
#: typed request is a sentence; anything longer is not a command.
MAX_COMMAND_CHARS = 500


def command_allowed(
    origin: Optional[str], client: Optional[str], token: Optional[str] = None
) -> bool:
    """Whether a POST may hand JARVIS a command to run.

    Reading telemetry leaks; this *acts*, so it is stricter than
    `origin_allowed`. A page in the browser can fire a cross-site POST at
    loopback without CORS ever being asked - but only a "simple" one. Requiring
    the custom ``X-Jarvis-Client`` header makes every browser request
    non-simple, which forces a preflight this server never answers, so the POST
    is never sent. Local clients (AutoHotkey, the Electron main process) send
    the header and no Origin. The origin rule from `origin_allowed` still
    applies on top.
    """
    if not (client or "").strip():
        return False
    return origin_allowed(origin, token)


def create_app(
    hub: Optional[TelemetryHub] = None,
    latency: Optional[LatencyTracker] = None,
    bus: Any = None,
    root: Optional[Path] = None,
    engine: Any = None,
    on_command: Any = None,
    glance: Any = None,
    glance_extras: Any = None,
):
    """Build the FastAPI app. Imported lazily so the runtime never needs it.

    `fastapi` is not a dependency of the assistant - it is a dependency of
    *watching* the assistant. Importing it at module scope would make the
    HUD's absence break `jarvis.ui`, which is the wrong way round.

    `on_command`, when given, is ``async (text: str) -> str``: the runtime's
    own request path. It is how AutoHotkey and the island's quick actions ask
    JARVIS to do something, under the same permission gate as voice.
    """
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse

    hub = hub if hub is not None else get_hub()
    latency = latency if latency is not None else LatencyTracker()

    app = FastAPI(title="JARVIS HUD", version="1.0")
    app.state.hub = hub
    app.state.latency = latency
    app.state.bus = bus
    app.state.root = Path(root) if root is not None else Path.cwd()
    #: The running `ActionEngine`, when the HUD is served from inside one.
    #: Optional: the HUD must still start standalone, it simply has less to
    #: show. Every panel below checks for it rather than assuming.
    app.state.engine = engine

    #: The island's wing snapshot. Built on first use, so a server nobody asks
    #: for glances never imports psutil or touches WinRT. One per app, shared
    #: by every socket - its cache is what makes N displays cost one read.
    glance_box: dict = {"source": glance}

    def get_glance():
        if glance_box["source"] is None:
            from .glance import GlanceSource

            glance_box["source"] = GlanceSource(extras=glance_extras)
        return glance_box["source"]

    @app.get("/health")
    async def health() -> JSONResponse:
        """Whether the backend is up, and what it is fed by."""
        return JSONResponse(
            {
                "ok": True,
                "hub": hub.report(),
                "spans": sorted(latency.summary().keys()),
                "bus": bus is not None,
            }
        )

    # The built island/HUD, served from here so the pages share this server's
    # origin (http://127.0.0.1:8787) - which `origin_allowed` admits without a
    # token. Loaded from file:// instead, their origin is the opaque "null" and
    # the socket is refused unless JARVIS_HUD_TOKEN is configured on both sides.
    dist = Path(__file__).resolve().parent / "app" / "dist"
    if dist.is_dir():
        from fastapi.staticfiles import StaticFiles

        app.mount("/hud", StaticFiles(directory=str(dist), html=True), name="hud")

    @app.post("/api/command")
    async def command(request: Request) -> JSONResponse:
        """Run one request through the runtime and report what happened.

        The frame published first names where the request came from - a
        hotkey, the island - so the display can say "Ctrl+Alt+Y" rather than
        a command appearing from nowhere. Everything after that is the
        engine's own telemetry.
        """
        if not command_allowed(
            request.headers.get("origin"),
            request.headers.get("x-jarvis-client"),
            request.query_params.get("token"),
        ):
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        if on_command is None:
            return JSONResponse(
                {"ok": False, "error": "no runtime attached"}, status_code=503
            )
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "body must be JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "body must be an object"}, status_code=400)

        text = str(body.get("text") or "").strip()
        if not text:
            return JSONResponse({"ok": False, "error": "empty command"}, status_code=400)
        if len(text) > MAX_COMMAND_CHARS:
            return JSONResponse({"ok": False, "error": "command too long"}, status_code=413)
        label = str(body.get("label") or request.headers.get("x-jarvis-client"))[:64]

        hub.publish(Phase.PERCEIVE, intent=label, detail=text)
        started = time.perf_counter()
        try:
            result = await on_command(text)
        except Exception as e:
            logger.warning(f"command from {label!r} failed: {e}")
            hub.publish(Phase.IDLE, intent=label, detail=f"failed: {e}")
            return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
        elapsed_ms = (time.perf_counter() - started) * 1000
        # The engine's own frames end the turn; this one carries the outcome,
        # so the island's "Done" line says what happened, not just that it did.
        hub.publish(
            Phase.IDLE,
            intent=label,
            spans={"command_total": elapsed_ms},
            detail=str(result or "")[:200],
        )
        return JSONResponse(
            {"ok": True, "result": result or "", "elapsed_ms": round(elapsed_ms, 3)}
        )

    @app.get("/api/latency")
    async def latency_summary() -> JSONResponse:
        """count/p50/p95/mean/max per span, straight from the tracker."""
        return JSONResponse({"spans": latency.summary()})

    @app.get("/api/stack")
    async def stack() -> JSONResponse:
        """The Stack panel: vault, Hermes, REA and colibri. Metadata only."""
        from .stack import collect_stack

        try:
            # File and network probes: off the event loop, so a slow disk or a
            # dead local server cannot stall the telemetry socket.
            return JSONResponse(await asyncio.to_thread(collect_stack))
        except Exception as e:
            logger.debug(f"stack panel unavailable: {e}")
            return JSONResponse({"ok": False, "reason": str(e)})

    @app.get("/api/phone")
    async def phone() -> JSONResponse:
        """§26's phone panel: connection, permissions, context, last action.

        Every field is read live from the bridge and the graph rather than
        cached, because a HUD showing a stale "connected" is exactly as
        misleading as an assistant claiming an unverified call.
        """
        if engine is None:
            return JSONResponse(
                {"available": False, "reason": "HUD is running without an engine"}
            )

        bridge = getattr(engine, "phone", None)
        graph = getattr(engine, "interactions", None)
        lane = getattr(engine, "call_lane", None)
        resolver = getattr(engine, "resolver", None)
        pipeline = getattr(engine, "notifications", None)

        payload = {"available": True}

        if bridge is None:
            payload["bridge"] = {"state": "absent", "online": False}
            payload["diagnostics"] = {
                "reason": "no phone bridge on this machine (adb not installed)"
            }
        else:
            payload["bridge"] = bridge.snapshot()
            try:
                report = await asyncio.to_thread(bridge.health)
                payload["diagnostics"] = report.to_dict()
                from ..speech.status import diagnostics_line

                payload["spoken"] = diagnostics_line(report)
            except Exception as e:  # pragma: no cover - device is optional
                payload["diagnostics"] = {"error": str(e)}

        if graph is not None:
            payload["context"] = graph.snapshot()
        if resolver is not None:
            payload["focus"] = resolver.focus
        if lane is not None:
            payload["calls"] = lane.snapshot()
        if pipeline is not None:
            payload["notifications"] = pipeline.snapshot()

        payload["latency"] = {
            name: stats
            for name, stats in latency.summary().items()
            if name
            in (
                "intent_detection",
                "entity_resolution",
                "call_dispatch",
                "bridge_dispatch",
                "total_call_command",
                "clarify",
                "fast_path",
            )
        }
        return JSONResponse(payload)

    @app.get("/api/timeline")
    async def timeline() -> JSONResponse:
        """§26's execution timeline for the most recent call attempt."""
        lane = getattr(engine, "call_lane", None) if engine is not None else None
        if lane is None or not lane.attempts:
            return JSONResponse({"available": False, "reason": "no call attempts yet"})
        attempt = lane.attempts[-1]
        return JSONResponse(
            {
                "available": True,
                "lines": attempt.timeline(),
                "attempt": attempt.to_dict(),
            }
        )

    @app.get("/api/vitals")
    async def vitals() -> JSONResponse:
        """Machine state, read live.

        Only what this OS actually exposes. Windows gives psutil no
        `sensors_temperatures`, so there is no temperature here - a HUD
        showing a plausible number it did not measure is worse than a HUD
        with one fewer gauge.
        """
        try:
            import psutil
        except ImportError:
            return JSONResponse({"available": False, "reason": "psutil not installed"})

        memory = psutil.virtual_memory()
        disk = psutil.disk_usage(str(Path.home().anchor or "/"))
        net = psutil.net_io_counters()
        battery = psutil.sensors_battery()

        return JSONResponse(
            {
                "available": True,
                "cpu_percent": psutil.cpu_percent(interval=None),
                "cpu_cores": psutil.cpu_count(),
                "cpu_per_core": psutil.cpu_percent(interval=None, percpu=True),
                "memory": {
                    "percent": memory.percent,
                    "used_gb": round(memory.used / 1e9, 2),
                    "total_gb": round(memory.total / 1e9, 2),
                },
                "disk": {
                    "percent": disk.percent,
                    "used_gb": round(disk.used / 1e9, 1),
                    "total_gb": round(disk.total / 1e9, 1),
                },
                "net": {
                    "sent_mb": round(net.bytes_sent / 1e6, 1),
                    "recv_mb": round(net.bytes_recv / 1e6, 1),
                },
                "battery": None if battery is None else {
                    "percent": round(battery.percent),
                    "plugged": bool(battery.power_plugged),
                },
                "uptime_seconds": round(time.time() - psutil.boot_time()),
                "processes": len(psutil.pids()),
            }
        )

    @app.get("/api/windows")
    async def windows(limit: int = 8) -> JSONResponse:
        """Where the operator's attention actually went, from focus history."""
        try:
            from ..perception.windows import FocusHistory, read_foreground

            history = FocusHistory(str(app.state.root / "data" / "windows.db"))
            totals = history.totals()
            top = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:limit]
            current = read_foreground()
            return JSONResponse(
                {
                    "available": True,
                    "current": None if current is None else {
                        "process": current.process,
                        "title": current.title,
                    },
                    "top": [{"process": p, "seconds": round(s)} for p, s in top],
                    "recent": [
                        {
                            "process": s.process,
                            "title": s.title,
                            "seconds": round(s.seconds),
                            "started": s.started.isoformat(timespec="seconds"),
                        }
                        for s in history.recent(limit)
                    ],
                }
            )
        except Exception as e:
            logger.debug(f"window history unavailable: {e}")
            return JSONResponse({"available": False, "reason": str(e)})

    @app.websocket("/ws/telemetry")
    async def telemetry(socket: WebSocket) -> None:
        """One frame per publish, plus a heartbeat when the system is quiet."""
        # Browsers do not apply the same-origin policy to WebSockets, so any
        # page the user visits could otherwise read this stream from loopback.
        if not origin_allowed(
            socket.headers.get("origin"), socket.query_params.get("token")
        ):
            await socket.close(code=1008)
            return
        await socket.accept()
        subscriber = hub.subscribe()

        # The first message is state, not an event: a HUD that connects
        # mid-session should not have to wait for the user to speak before
        # it can draw anything.
        await socket.send_json(
            {
                "type": "hello",
                "heartbeat_seconds": HEARTBEAT_SECONDS,
                "spans": latency.summary(),
                "frame": Frame(phase=Phase.IDLE).to_dict(),
            }
        )

        # Opt-in: the island asks for the wing snapshot (?glance=1); clients
        # that did not ask see exactly the stream they always did.
        wants_glance = socket.query_params.get("glance") == "1"
        loop = asyncio.get_running_loop()
        next_glance = loop.time()
        next_beat = loop.time() + HEARTBEAT_SECONDS

        try:
            while True:
                now = loop.time()
                if wants_glance and now >= next_glance:
                    snap = await get_glance().snapshot()
                    await socket.send_json({"type": "glance", **snap})
                    # Scheduled from the deadline, not from "now", so the
                    # cadence does not drift by the cost of each send.
                    next_glance += GLANCE_SECONDS
                    if next_glance <= now:
                        next_glance = now + GLANCE_SECONDS
                if now >= next_beat:
                    await socket.send_json(
                        {"type": "heartbeat", "dropped": subscriber.dropped}
                    )
                    next_beat = now + HEARTBEAT_SECONDS

                deadline = min(next_beat, next_glance) if wants_glance else next_beat
                try:
                    frame = await asyncio.wait_for(
                        subscriber.next_frame(), timeout=max(0.0, deadline - loop.time())
                    )
                except asyncio.TimeoutError:
                    continue

                next_beat = loop.time() + HEARTBEAT_SECONDS
                await socket.send_json(
                    {
                        "type": "frame",
                        "dropped": subscriber.dropped,
                        **frame.to_dict(),
                    }
                )
        except WebSocketDisconnect:
            logger.debug("telemetry client disconnected")
        except Exception as e:  # pragma: no cover - transport specific
            logger.debug(f"telemetry socket closed: {e}")
        finally:
            hub.unsubscribe(subscriber)

    return app


def serve(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    hub: Optional[TelemetryHub] = None,
    latency: Optional[LatencyTracker] = None,
) -> None:  # pragma: no cover - runs a server
    """Run the HUD backend in the foreground."""
    import uvicorn

    uvicorn.run(create_app(hub=hub, latency=latency), host=host, port=port,
                log_level="warning")


async def serve_in_background(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    hub: Optional[TelemetryHub] = None,
    latency: Optional[LatencyTracker] = None,
    **app_options: Any,
):  # pragma: no cover - runs a server
    """Start the backend beside the assistant, returning the running server.

    Used when JARVIS itself launches the HUD. The caller owns the task and
    can cancel it; a cancelled HUD leaves the engine untouched. `app_options`
    go to `create_app` (bus, root, engine, on_command).
    """
    import uvicorn

    config = uvicorn.Config(
        create_app(hub=hub, latency=latency, **app_options),
        host=host,
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    return server, task


def main() -> None:  # pragma: no cover - entry point
    import argparse

    parser = argparse.ArgumentParser(description="JARVIS HUD backend")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="publish synthetic frames, to develop the UI with no assistant running",
    )
    args = parser.parse_args()

    hub = get_hub()
    hub_latency = LatencyTracker()
    if args.demo:
        asyncio.get_event_loop_policy().new_event_loop()
        import threading
        import random
        import time as _time

        def pump() -> None:
            phases = [Phase.PERCEIVE, Phase.REASON, Phase.MUTATE, Phase.IDLE]
            intents = ["open_app", "play", "send_message", "read_screen"]
            tracker = hub_latency
            while True:
                # Record into the same tracker /api/latency reads, so demo
                # mode exercises the span panel too rather than leaving it
                # empty and making the HUD look broken.
                measured = {
                    "intent_detection": random.uniform(0.008, 0.05),
                    "route_decision": random.uniform(0.004, 0.02),
                    "tool_dispatch": random.uniform(0.4, 3.0),
                }
                for name, ms in measured.items():
                    tracker.record(name, ms)
                hub.publish(
                    random.choice(phases),
                    intent=random.choice(intents),
                    tier="direct",
                    spans=measured,
                    detail="demo",
                )
                _time.sleep(0.1)

        threading.Thread(target=pump, daemon=True).start()
        print("demo telemetry running")

    print(f"HUD backend on http://{args.host}:{args.port}  ws://{args.host}:{args.port}/ws/telemetry")
    serve(host=args.host, port=args.port, hub=hub, latency=hub_latency)


if __name__ == "__main__":  # pragma: no cover
    main()
