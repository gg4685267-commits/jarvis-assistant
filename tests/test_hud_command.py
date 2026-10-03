"""POST /api/command: how AutoHotkey and the island ask JARVIS to act.

Reading telemetry leaks; this endpoint *acts*, so most of these tests are
about who must be refused - above all a web page open in the browser, which
can fire a cross-site POST at loopback without asking anyone.
"""

from __future__ import annotations

import pytest

from jarvis.fastpath.latency import LatencyTracker
from jarvis.ui.hub import TelemetryHub, reset_hub

fastapi = pytest.importorskip("fastapi", reason="HUD backend needs fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from jarvis.ui.server import MAX_COMMAND_CHARS, command_allowed, create_app  # noqa: E402

HEADERS = {"X-Jarvis-Client": "ahk"}


@pytest.fixture(autouse=True)
def fresh_hub(monkeypatch):
    monkeypatch.delenv("JARVIS_HUD_TOKEN", raising=False)
    reset_hub()
    yield
    reset_hub()


def make_client(on_command=None, hub=None):
    return TestClient(
        create_app(hub=hub or TelemetryHub(), latency=LatencyTracker(), on_command=on_command)
    )


async def echo(text: str) -> str:
    return f"did: {text}"


# ---- who may ask ------------------------------------------------------------


def test_local_client_with_header_is_allowed():
    assert command_allowed(None, "ahk")
    assert command_allowed("http://localhost:5173", "island")


@pytest.mark.parametrize("client", [None, "", "   "])
def test_missing_client_header_is_refused(client):
    # Without the header a browser's POST is "simple" and needs no preflight.
    assert not command_allowed(None, client)


def test_foreign_origin_is_refused_even_with_header():
    assert not command_allowed("https://evil.example", "ahk")


def test_opaque_origin_needs_the_token(monkeypatch):
    monkeypatch.setenv("JARVIS_HUD_TOKEN", "s3cret")
    assert not command_allowed("null", "island")
    assert command_allowed("null", "island", "s3cret")


def test_browser_style_post_without_header_gets_403_and_runs_nothing():
    ran = []

    async def record(text):
        ran.append(text)
        return ""

    response = make_client(record).post(
        "/api/command",
        content='{"text": "delete everything"}',
        headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
    )
    assert response.status_code == 403
    assert ran == []


def test_cors_preflight_is_not_answered_with_permission():
    response = make_client(echo).options(
        "/api/command",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-jarvis-client",
        },
    )
    assert "access-control-allow-origin" not in response.headers


# ---- what happens when it is allowed ----------------------------------------


def test_command_runs_and_reports_result_and_time():
    response = make_client(echo).post(
        "/api/command", json={"text": "open youtube", "label": "Ctrl+Alt+Y"}, headers=HEADERS
    )
    body = response.json()
    assert response.status_code == 200
    assert body["ok"] is True
    assert body["result"] == "did: open youtube"
    assert body["elapsed_ms"] >= 0


def test_command_publishes_source_frame_then_result_frame():
    hub = TelemetryHub()
    subscriber = hub.subscribe()
    make_client(echo, hub=hub).post(
        "/api/command", json={"text": "open youtube", "label": "Ctrl+Alt+Y"}, headers=HEADERS
    )
    first = subscriber.drain()[0]
    assert first.phase.value == "PERCEIVE"
    assert first.intent == "Ctrl+Alt+Y"
    assert first.detail == "open youtube"


def test_result_frame_is_idle_and_carries_the_outcome():
    hub = TelemetryHub()
    subscriber = hub.subscribe()
    make_client(echo, hub=hub).post("/api/command", json={"text": "x"}, headers=HEADERS)
    frames = subscriber.drain()
    assert frames[-1].phase.value == "IDLE"
    assert frames[-1].detail == "did: x"
    assert "command_total" in frames[-1].spans


@pytest.mark.parametrize(
    "payload, status",
    [
        ({"text": ""}, 400),
        ({"text": "   "}, 400),
        ({}, 400),
        ({"text": "x" * (MAX_COMMAND_CHARS + 1)}, 413),
    ],
)
def test_bad_payloads_are_rejected(payload, status):
    assert make_client(echo).post("/api/command", json=payload, headers=HEADERS).status_code == status


def test_non_object_json_is_rejected():
    response = make_client(echo).post("/api/command", json=["open youtube"], headers=HEADERS)
    assert response.status_code == 400


def test_no_runtime_attached_is_503():
    response = make_client(None).post("/api/command", json={"text": "hi"}, headers=HEADERS)
    assert response.status_code == 503


def test_failing_runtime_reports_error_and_ends_the_turn():
    hub = TelemetryHub()
    subscriber = hub.subscribe()

    async def busy(text):
        raise RuntimeError("busy with another request")

    response = make_client(busy, hub=hub).post("/api/command", json={"text": "x"}, headers=HEADERS)
    assert response.status_code == 500
    assert "busy" in response.json()["error"]
    assert subscriber.drain()[-1].phase.value == "IDLE"
