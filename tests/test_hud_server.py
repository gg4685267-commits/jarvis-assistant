"""The HUD backend, and the boundary it must not cross.

The interesting tests here are not "does it send JSON". They are the ones
that prove a watcher cannot slow, block, or break the thing it watches -
because that is the only property of a HUD that can hurt the assistant.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from jarvis.fastpath.latency import LatencyTracker
from jarvis.ui.hub import (
    DEFAULT_QUEUE_SIZE,
    Frame,
    Phase,
    TelemetryHub,
    get_hub,
    reset_hub,
)

fastapi = pytest.importorskip("fastapi", reason="HUD backend needs fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from jarvis.ui.server import HEARTBEAT_SECONDS, create_app  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_hub():
    reset_hub()
    yield
    reset_hub()


# ---- the boundary ----------------------------------------------------------


def test_publishing_to_nobody_is_cheap_and_silent():
    hub = TelemetryHub()

    frame = hub.publish(Phase.REASON, intent="open_app")

    assert frame.seq == 1
    assert hub.subscriber_count == 0


def test_a_stalled_subscriber_drops_frames_instead_of_blocking():
    """The whole safety argument, in one test.

    A subscriber that never reads must lose data. The alternative -
    the producer waiting - would let a frozen browser tab stall the
    ActionEngine.
    """
    hub = TelemetryHub(queue_size=10)
    stalled = hub.subscribe()

    for _ in range(1000):
        hub.publish(Phase.MUTATE)

    assert len(stalled.frames) == 10
    assert stalled.dropped == 990
    assert hub.published == 1000


def test_the_newest_frame_is_kept_not_the_oldest():
    """Telemetry describes now. A stale frame redrawn late is worse than a gap."""
    hub = TelemetryHub(queue_size=3)
    subscriber = hub.subscribe()

    for i in range(10):
        hub.publish(Phase.REASON, detail=str(i))

    assert [f.detail for f in subscriber.frames] == ["7", "8", "9"]


def test_publishing_stays_fast_with_many_stalled_subscribers():
    """Measured, because 'non-blocking' is a claim until it is timed."""
    hub = TelemetryHub(queue_size=5)
    for _ in range(50):
        hub.subscribe()          # fifty watchers, none of them reading

    for _ in range(200):         # fill every queue past its limit
        hub.publish(Phase.MUTATE)

    started = time.perf_counter()
    for _ in range(1000):
        hub.publish(Phase.MUTATE, intent="open_app", spans={"intent_detection": 0.01})
    elapsed_ms = (time.perf_counter() - started) * 1000

    per_publish = elapsed_ms / 1000
    assert per_publish < 1.0, f"publish cost {per_publish:.3f} ms with 50 dead clients"
    print(f"\npublish with 50 stalled subscribers: {per_publish * 1000:.1f} us each")


def test_a_subscriber_that_raises_cannot_break_the_publisher():
    hub = TelemetryHub()
    exploding = hub.subscribe()

    def boom(frame):
        raise RuntimeError("renderer died")

    exploding.offer = boom

    hub.publish(Phase.REASON)          # must not raise

    assert hub.published == 1


def test_unsubscribing_stops_delivery():
    hub = TelemetryHub()
    subscriber = hub.subscribe()
    hub.unsubscribe(subscriber)

    hub.publish(Phase.MUTATE)

    assert not subscriber.frames
    assert hub.subscriber_count == 0


@pytest.mark.asyncio
async def test_next_frame_waits_then_delivers_in_order():
    hub = TelemetryHub()
    subscriber = hub.subscribe()

    async def publish_soon():
        await asyncio.sleep(0.01)
        hub.publish(Phase.PERCEIVE, detail="first")
        hub.publish(Phase.REASON, detail="second")

    asyncio.create_task(publish_soon())

    assert (await subscriber.next_frame()).detail == "first"
    assert (await subscriber.next_frame()).detail == "second"


# ---- the wire format -------------------------------------------------------


def test_a_frame_serialises_to_the_documented_schema():
    frame = Frame(
        phase=Phase.MUTATE,
        intent="send_message",
        tier="gated",
        spans={"intent_detection": 0.0123456789},
        detail="x",
        seq=7,
    )

    payload = frame.to_dict()

    assert payload["phase"] == "MUTATE"
    assert payload["intent"] == "send_message"
    assert payload["tier"] == "gated"
    assert isinstance(payload["spans"]["intent_detection"], float)
    assert payload["seq"] == 7
    assert payload["at"] > 0


def test_span_durations_keep_microsecond_resolution():
    """Rounding to milliseconds would erase every number this system reports."""
    frame = Frame(spans={"route": 0.012345})

    assert frame.to_dict()["spans"]["route"] == 0.012345


# ---- the HTTP and WebSocket surface ----------------------------------------


def test_health_reports_what_feeds_it():
    latency = LatencyTracker()
    latency.record("intent_detection", 0.012)
    client = TestClient(create_app(hub=TelemetryHub(), latency=latency))

    body = client.get("/health").json()

    assert body["ok"] is True
    assert "intent_detection" in body["spans"]


def test_latency_endpoint_returns_real_percentiles():
    latency = LatencyTracker()
    for ms in (0.01, 0.02, 0.03, 0.04):
        latency.record("intent_detection", ms)
    client = TestClient(create_app(hub=TelemetryHub(), latency=latency))

    spans = client.get("/api/latency").json()["spans"]

    assert spans["intent_detection"]["count"] == 4
    assert spans["intent_detection"]["p50"] > 0


def test_a_connecting_client_is_told_the_current_state_first():
    """A HUD joining mid-session must not wait for speech to draw anything."""
    latency = LatencyTracker()
    latency.record("planner", 12.5)
    hub = TelemetryHub()
    client = TestClient(create_app(hub=hub, latency=latency))

    with client.websocket_connect("/ws/telemetry") as socket:
        hello = socket.receive_json()

    assert hello["type"] == "hello"
    assert hello["heartbeat_seconds"] == HEARTBEAT_SECONDS
    assert hello["spans"]["planner"]["count"] == 1
    assert hello["frame"]["phase"] == "IDLE"


def test_published_frames_arrive_over_the_socket():
    hub = TelemetryHub()
    client = TestClient(create_app(hub=hub, latency=LatencyTracker()))

    with client.websocket_connect("/ws/telemetry") as socket:
        socket.receive_json()                       # hello
        hub.publish(
            Phase.REASON,
            intent="open_app",
            tier="direct",
            spans={"intent_detection": 0.0123},
        )
        message = socket.receive_json()

    assert message["type"] == "frame"
    assert message["phase"] == "REASON"
    assert message["intent"] == "open_app"
    assert message["spans"]["intent_detection"] == 0.0123


def test_frames_arrive_in_order_with_their_sequence_numbers():
    hub = TelemetryHub()
    client = TestClient(create_app(hub=hub, latency=LatencyTracker()))

    with client.websocket_connect("/ws/telemetry") as socket:
        socket.receive_json()
        for phase in (Phase.PERCEIVE, Phase.REASON, Phase.MUTATE):
            hub.publish(phase)
        received = [socket.receive_json() for _ in range(3)]

    assert [m["phase"] for m in received] == ["PERCEIVE", "REASON", "MUTATE"]
    assert [m["seq"] for m in received] == [1, 2, 3]


def test_a_disconnecting_client_is_unsubscribed():
    """Otherwise every reconnect leaks a queue that is filled forever."""
    hub = TelemetryHub()
    client = TestClient(create_app(hub=hub, latency=LatencyTracker()))

    with client.websocket_connect("/ws/telemetry") as socket:
        socket.receive_json()
        assert hub.subscriber_count == 1

    for _ in range(100):                      # let the server finish teardown
        if hub.subscriber_count == 0:
            break
        time.sleep(0.01)

    assert hub.subscriber_count == 0


def test_the_process_wide_hub_is_shared():
    assert get_hub() is get_hub()


# ---- the engine boundary ---------------------------------------------------


def build_engine(tmp_path, **kwargs):
    from jarvis.tasks.action_engine import ActionEngine
    from jarvis.tools.registry import ToolRegistry

    kwargs.setdefault("llm", object())
    return ActionEngine(
        project_root=tmp_path, registry=ToolRegistry(),
        include_browser=False, enable_memory=False, **kwargs,
    )


@pytest.mark.asyncio
async def test_a_turn_publishes_its_phases(tmp_path):
    hub = TelemetryHub()
    engine = build_engine(tmp_path, telemetry=hub)
    watcher = hub.subscribe()

    await engine.execute("open chrome", context="", use_context_engine=False)

    phases = [f.phase for f in watcher.drain()]
    assert Phase.PERCEIVE in phases
    assert Phase.REASON in phases


@pytest.mark.asyncio
async def test_frames_carry_the_intent_and_measured_spans(tmp_path):
    hub = TelemetryHub()
    engine = build_engine(tmp_path, telemetry=hub)
    watcher = hub.subscribe()

    await engine.execute("open chrome", context="", use_context_engine=False)

    reasoning = [f for f in watcher.drain() if f.phase is Phase.REASON]
    assert reasoning, "no REASON frame was published"
    assert reasoning[0].intent == "open_app"
    assert "intent_detection" in reasoning[0].spans


@pytest.mark.asyncio
async def test_a_dead_watcher_cannot_slow_the_engine(tmp_path):
    """Section 4.2, as a measurement rather than an assurance.

    A subscriber that never reads fills its queue and is then dropped from.
    The turn must cost the same as it does with nobody watching.
    """
    hub = TelemetryHub(queue_size=2)
    engine = build_engine(tmp_path, telemetry=hub)
    for _ in range(25):
        hub.subscribe()                      # none of them will ever read

    started = time.perf_counter()
    for _ in range(20):
        await engine.execute("open chrome", context="", use_context_engine=False)
    watched = (time.perf_counter() - started) / 20 * 1000

    engine.telemetry = TelemetryHub()        # nobody watching
    started = time.perf_counter()
    for _ in range(20):
        await engine.execute("open chrome", context="", use_context_engine=False)
    unwatched = (time.perf_counter() - started) / 20 * 1000

    print(f"\nturn watched by 25 dead clients: {watched:.3f} ms")
    print(f"turn with nobody watching:       {unwatched:.3f} ms")
    assert watched < unwatched + 2.0, "watchers measurably slowed the engine"


@pytest.mark.asyncio
async def test_an_exploding_hub_cannot_fail_a_task(tmp_path):
    """The display is the least important thing in that call stack."""
    class Exploding:
        def publish(self, *a, **kw):
            raise RuntimeError("HUD on fire")

    engine = build_engine(tmp_path, telemetry=Exploding())

    task = await engine.execute("open chrome", context="", use_context_engine=False)

    assert task is not None
