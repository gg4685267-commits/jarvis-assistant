"""The island's wing snapshot, and the socket that pushes it.

What matters: the numbers are the machine's own, the window title never
leaves, many displays share one read, and a client that did not ask for
glances sees the stream it always saw.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from jarvis.ui.glance import GlanceSource, MediaNow, app_label
from jarvis.ui.hub import Phase, TelemetryHub, reset_hub

fastapi = pytest.importorskip("fastapi", reason="HUD backend needs fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from jarvis.fastpath.latency import LatencyTracker  # noqa: E402
from jarvis.ui.server import create_app  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_hub(monkeypatch):
    monkeypatch.delenv("JARVIS_HUD_TOKEN", raising=False)
    reset_hub()
    yield
    reset_hub()


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def make_source(media=None, clock=None, calls=None):
    calls = calls if calls is not None else []

    def cpu():
        calls.append("cpu")
        return 37.26

    async def read_media():
        return media

    return GlanceSource(
        cpu=cpu,
        memory=lambda: SimpleNamespace(percent=61.04, used=9.6e9, total=16.9e9),
        battery=lambda: SimpleNamespace(percent=82.4, power_plugged=True),
        foreground=lambda: "C:\\Program Files\\Google\\Chrome\\chrome.exe",
        media=read_media,
        clock=clock or Clock(),
    )


def run(coro):
    return asyncio.run(coro)


# ---- the snapshot -----------------------------------------------------------


def test_snapshot_reports_the_readers_values():
    snap = run(make_source().snapshot())
    assert snap["cpu"] == 37.3
    assert snap["mem"] == 61.0
    assert snap["mem_used_gb"] == 9.6
    assert snap["mem_total_gb"] == 16.9
    assert snap["app"] == "Chrome"
    assert snap["battery"] == {"percent": 82, "plugged": True}
    assert snap["media"] is None
    assert snap["cost_ms"] >= 0


def test_snapshot_carries_media_when_something_plays():
    media = MediaNow(title="Tum Hi Ho", artist="Arijit Singh", app="Chrome", playing=True)
    snap = run(make_source(media=media).snapshot())
    assert snap["media"] == {
        "title": "Tum Hi Ho",
        "artist": "Arijit Singh",
        "app": "Chrome",
        "playing": True,
    }


def test_window_title_is_never_in_the_snapshot():
    snap = run(make_source().snapshot())
    assert "title" not in snap
    assert not any("chrome.exe" in str(v) for v in snap.values())


def test_snapshots_within_ttl_share_one_read():
    clock, calls = Clock(), []
    source = make_source(clock=clock, calls=calls)
    first = run(source.snapshot())
    clock.now += 0.2
    assert run(source.snapshot()) is first
    assert calls == ["cpu"]


def test_snapshot_refreshes_after_ttl():
    clock, calls = Clock(), []
    source = make_source(clock=clock, calls=calls)
    run(source.snapshot())
    clock.now += 0.6
    run(source.snapshot())
    assert calls == ["cpu", "cpu"]


def test_a_failing_optional_reader_is_absent_not_fatal():
    def broken():
        raise OSError("no battery driver")

    source = make_source()
    source._battery = broken
    source._foreground = broken
    snap = run(source.snapshot())
    assert snap["battery"] is None
    assert snap["app"] == ""


@pytest.mark.parametrize(
    "process, label",
    [
        ("WindowsTerminal.exe", "Terminal"),
        ("C:\\x\\Code.exe", "VS Code"),
        ("msedge.exe", "Edge"),
        ("notepad.exe", "Notepad"),
        ("ApplicationFrameHost.exe", ""),
        (None, ""),
        ("", ""),
    ],
)
def test_app_label(process, label):
    assert app_label(process) == label


# ---- the socket ---------------------------------------------------------------


def make_client(source):
    return TestClient(
        create_app(hub=TelemetryHub(), latency=LatencyTracker(), glance=source)
    )


def test_socket_pushes_glance_when_asked():
    with make_client(make_source()).websocket_connect("/ws/telemetry?glance=1") as ws:
        assert ws.receive_json()["type"] == "hello"
        glance = ws.receive_json()
        assert glance["type"] == "glance"
        assert glance["cpu"] == 37.3
        assert glance["app"] == "Chrome"


def test_socket_without_glance_param_sends_frames_as_before():
    hub = TelemetryHub()
    client = TestClient(create_app(hub=hub, latency=LatencyTracker(), glance=make_source()))
    with client.websocket_connect("/ws/telemetry") as ws:
        assert ws.receive_json()["type"] == "hello"
        hub.publish(Phase.REASON, intent="play")
        message = ws.receive_json()
        assert message["type"] == "frame"
        assert message["intent"] == "play"


def test_glance_socket_still_delivers_frames():
    hub = TelemetryHub()
    client = TestClient(create_app(hub=hub, latency=LatencyTracker(), glance=make_source()))
    with client.websocket_connect("/ws/telemetry?glance=1") as ws:
        ws.receive_json()  # hello
        ws.receive_json()  # first glance, sent immediately
        hub.publish(Phase.MUTATE, intent="open_website")
        message = ws.receive_json()
        assert message["type"] == "frame"
        assert message["intent"] == "open_website"


def test_foreign_origin_gets_no_glance():
    client = make_client(make_source())
    with pytest.raises(Exception):
        with client.websocket_connect(
            "/ws/telemetry?glance=1", headers={"origin": "https://evil.example"}
        ) as ws:
            ws.receive_json()
