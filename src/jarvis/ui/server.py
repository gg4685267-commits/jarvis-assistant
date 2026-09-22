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
import logging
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


def create_app(
    hub: Optional[TelemetryHub] = None,
    latency: Optional[LatencyTracker] = None,
    bus: Any = None,
    root: Optional[Path] = None,
    engine: Any = None,
):
    """Build the FastAPI app. Imported lazily so the runtime never needs it.

    `fastapi` is not a dependency of the assistant - it is a dependency of
    *watching* the assistant. Importing it at module scope would make the
    HUD's absence break `jarvis.ui`, which is the wrong way round.
    """
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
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

    @app.get("/api/latency")
    async def latency_summary() -> JSONResponse:
        """count/p50/p95/mean/max per span, straight from the tracker."""
        return JSONResponse({"spans": latency.summary()})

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

        try:
            while True:
                try:
                    frame = await asyncio.wait_for(
                        subscriber.next_frame(), timeout=HEARTBEAT_SECONDS
                    )
                except asyncio.TimeoutError:
                    await socket.send_json(
                        {"type": "heartbeat", "dropped": subscriber.dropped}
                    )
                    continue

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
):  # pragma: no cover - runs a server
    """Start the backend beside the assistant, returning the running server.

    Used when JARVIS itself launches the HUD. The caller owns the task and
    can cancel it; a cancelled HUD leaves the engine untouched.
    """
    import uvicorn

    config = uvicorn.Config(
        create_app(hub=hub, latency=latency),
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
