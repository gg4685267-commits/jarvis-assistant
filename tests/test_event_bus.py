"""The event bus: pub/sub, replay for late subscribers, and stream back-pressure.

The bus is exercised indirectly all over the suite - perception publishes,
steering emits, execution emits - but its own contract has not been pinned.
The parts that matter and would fail silently: a monotonic `seq` so a HUD can
detect gaps, history that lets a late subscriber render current state, a broken
subscriber never breaking the thing that emitted, and a stalled stream client
losing its own events rather than blocking the application.
"""

import asyncio

import pytest

from jarvis.events.bus import (
    Event,
    EventBus,
    EventType,
    Severity,
    get_bus,
    set_bus,
)


ANY_TYPE = list(EventType)[0]
OTHER_TYPE = list(EventType)[1]


@pytest.fixture
def bus():
    return EventBus()


# --------------------------------------------------------------------------
# Event as a value
# --------------------------------------------------------------------------


def test_an_event_carries_sensible_defaults():
    event = Event(type=ANY_TYPE)

    assert event.payload == {}
    assert event.source == "system"
    assert event.severity is Severity.INFO
    assert event.task_id is None
    assert event.seq == 0
    assert len(event.id) == 12


def test_events_get_distinct_ids():
    assert Event(type=ANY_TYPE).id != Event(type=ANY_TYPE).id


def test_an_event_serialises_flat_for_transport():
    event = Event(
        type=ANY_TYPE,
        payload={"k": 1},
        source="voice",
        severity=Severity.WARNING,
        task_id="t-1",
    )

    payload = event.to_dict()

    assert payload["type"] == ANY_TYPE.value
    assert payload["severity"] == "warning"
    assert payload["source"] == "voice"
    assert payload["task_id"] == "t-1"
    assert payload["payload"] == {"k": 1}
    assert payload["timestamp"].startswith("20")
    assert set(payload) == {
        "id",
        "seq",
        "type",
        "payload",
        "source",
        "severity",
        "task_id",
        "timestamp",
    }


# --------------------------------------------------------------------------
# Sequencing
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_published_events_are_numbered_monotonically(bus):
    """The HUD detects gaps by sequence, so numbering must never repeat."""
    first = await bus.emit(ANY_TYPE)
    second = await bus.emit(ANY_TYPE)
    third = await bus.emit(OTHER_TYPE)

    assert [first.seq, second.seq, third.seq] == [1, 2, 3]


@pytest.mark.asyncio
async def test_concurrent_publishing_does_not_reuse_a_sequence_number(bus):
    await asyncio.gather(*(bus.emit(ANY_TYPE) for _ in range(50)))

    sequences = [event.seq for event in bus.history(limit=50)]

    assert sorted(sequences) == list(range(1, 51))


# --------------------------------------------------------------------------
# Subscription
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_subscriber_receives_what_it_asked_for(bus):
    seen = []
    bus.subscribe(seen.append, ANY_TYPE)

    await bus.emit(ANY_TYPE)
    await bus.emit(OTHER_TYPE)

    assert [event.type for event in seen] == [ANY_TYPE]


@pytest.mark.asyncio
async def test_an_untyped_subscriber_receives_everything(bus):
    seen = []
    bus.subscribe(seen.append)

    await bus.emit(ANY_TYPE)
    await bus.emit(OTHER_TYPE)

    assert len(seen) == 2


@pytest.mark.asyncio
async def test_async_handlers_are_awaited(bus):
    seen = []

    async def handler(event):
        await asyncio.sleep(0)
        seen.append(event)

    bus.subscribe(handler)
    await bus.emit(ANY_TYPE)

    assert len(seen) == 1


@pytest.mark.asyncio
async def test_unsubscribing_stops_delivery(bus):
    seen = []
    unsubscribe = bus.subscribe(seen.append)

    await bus.emit(ANY_TYPE)
    unsubscribe()
    await bus.emit(ANY_TYPE)

    assert len(seen) == 1


@pytest.mark.asyncio
async def test_unsubscribing_twice_is_harmless(bus):
    unsubscribe = bus.subscribe(lambda event: None)

    unsubscribe()
    unsubscribe()

    await bus.emit(ANY_TYPE)


@pytest.mark.asyncio
async def test_one_broken_subscriber_does_not_break_the_emitter(bus):
    """A subscriber's bug must not become the caller's exception."""
    seen = []

    def explodes(event):
        raise RuntimeError("subscriber is broken")

    bus.subscribe(explodes)
    bus.subscribe(seen.append)

    event = await bus.emit(ANY_TYPE)

    assert event.seq == 1
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_a_broken_async_subscriber_is_also_contained(bus):
    async def explodes(event):
        raise RuntimeError("async subscriber is broken")

    bus.subscribe(explodes)

    assert await bus.emit(ANY_TYPE) is not None


def test_subscriber_count_includes_streams(bus):
    bus.subscribe(lambda event: None)
    bus.subscribe(lambda event: None, ANY_TYPE)
    bus.stream()

    assert bus.subscriber_count == 3


# --------------------------------------------------------------------------
# History and replay
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_late_subscriber_can_replay_what_it_missed(bus):
    """This is what lets a HUD opened mid-task render the current state."""
    await bus.emit(ANY_TYPE, {"step": 1})
    await bus.emit(ANY_TYPE, {"step": 2})

    replayed = bus.history()

    assert [event.payload["step"] for event in replayed] == [1, 2]


@pytest.mark.asyncio
async def test_history_is_oldest_first_and_limited_to_the_most_recent(bus):
    for index in range(10):
        await bus.emit(ANY_TYPE, {"i": index})

    recent = bus.history(limit=3)

    assert [event.payload["i"] for event in recent] == [7, 8, 9]


@pytest.mark.asyncio
async def test_history_can_be_filtered_by_type(bus):
    await bus.emit(ANY_TYPE)
    await bus.emit(OTHER_TYPE)
    await bus.emit(ANY_TYPE)

    assert len(bus.history(event_type=ANY_TYPE)) == 2
    assert len(bus.history(event_type=OTHER_TYPE)) == 1


@pytest.mark.asyncio
async def test_the_filter_is_applied_before_the_limit(bus):
    await bus.emit(ANY_TYPE, {"i": 0})
    for index in range(5):
        await bus.emit(OTHER_TYPE, {"i": index})
    await bus.emit(ANY_TYPE, {"i": 1})

    matching = bus.history(limit=2, event_type=ANY_TYPE)

    assert [event.payload["i"] for event in matching] == [0, 1]


@pytest.mark.asyncio
async def test_history_is_bounded_so_a_long_session_cannot_grow_forever():
    small = EventBus(history_size=5)

    for index in range(20):
        await small.emit(ANY_TYPE, {"i": index})

    kept = small.history(limit=100)

    assert len(kept) == 5
    assert [event.payload["i"] for event in kept] == [15, 16, 17, 18, 19]


@pytest.mark.asyncio
async def test_clearing_history_leaves_the_sequence_running(bus):
    await bus.emit(ANY_TYPE)
    bus.clear_history()

    assert bus.history() == []

    # Sequence numbers must not restart, or a HUD would see a false gap.
    assert (await bus.emit(ANY_TYPE)).seq == 2


def test_an_untouched_bus_has_no_history(bus):
    assert bus.history() == []


# --------------------------------------------------------------------------
# Streams
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_stream_receives_published_events(bus):
    queue = bus.stream()

    await bus.emit(ANY_TYPE, {"k": "v"})

    assert queue.get_nowait().payload == {"k": "v"}


@pytest.mark.asyncio
async def test_every_stream_gets_its_own_copy(bus):
    first, second = bus.stream(), bus.stream()

    await bus.emit(ANY_TYPE)

    assert first.qsize() == 1
    assert second.qsize() == 1


@pytest.mark.asyncio
async def test_a_closed_stream_stops_receiving(bus):
    queue = bus.stream()
    bus.close_stream(queue)

    await bus.emit(ANY_TYPE)

    assert queue.empty()


def test_closing_a_stream_twice_is_harmless(bus):
    queue = bus.stream()

    bus.close_stream(queue)
    bus.close_stream(queue)

    assert bus.subscriber_count == 0


@pytest.mark.asyncio
async def test_a_stalled_client_loses_its_own_events_not_everyone_elses(bus):
    """A full queue means a stalled WebSocket; the app must not block on it."""
    stalled = bus.stream(maxsize=1)
    healthy = bus.stream(maxsize=10)
    seen = []
    bus.subscribe(seen.append)

    for _ in range(5):
        await bus.emit(ANY_TYPE)

    assert stalled.qsize() == 1
    assert healthy.qsize() == 5
    assert len(seen) == 5
    assert len(bus.history()) == 5


# --------------------------------------------------------------------------
# The process-wide bus
# --------------------------------------------------------------------------


def test_the_global_bus_is_the_same_object_every_time():
    original = get_bus()
    try:
        assert get_bus() is original
    finally:
        set_bus(original)


def test_the_global_bus_can_be_replaced():
    original = get_bus()
    replacement = EventBus()
    try:
        set_bus(replacement)
        assert get_bus() is replacement
    finally:
        set_bus(original)
