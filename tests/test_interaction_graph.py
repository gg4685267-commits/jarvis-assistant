"""The Recent Interaction Graph: slots, ordering, retention, deletion.

The graph is the thing every contextual command reads, so the tests that
matter most are the ones about *which* event ends up in a slot. A graph that
merely stores events is easy; a graph that answers "the person I just
messaged" correctly when events arrive late, out of order, or from two
sources at once is the actual requirement.
"""

from __future__ import annotations

import time

import pytest

from jarvis.interaction.events import (
    Direction,
    EventKind,
    InteractionEvent,
    Source,
    summarize,
)
from jarvis.interaction.graph import (
    ALL_SLOTS,
    SLOT_CONTACTED_PERSON,
    SLOT_MESSAGE_RECEIVED,
    SLOT_MESSAGE_SENT,
    InteractionGraph,
)


def sent(who: str, *, at: float = None, source=Source.WHATSAPP) -> InteractionEvent:
    return InteractionEvent(
        kind=EventKind.MESSAGE_SENT,
        source=source,
        entity=who,
        direction=Direction.OUTGOING,
        timestamp=at if at is not None else time.time(),
    )


def received(who: str, *, at: float = None) -> InteractionEvent:
    return InteractionEvent(
        kind=EventKind.MESSAGE_RECEIVED,
        source=Source.WHATSAPP,
        entity=who,
        direction=Direction.INCOMING,
        timestamp=at if at is not None else time.time(),
    )


# ---- slots -----------------------------------------------------------------


def test_outgoing_message_fills_the_sent_and_contacted_slots():
    graph = InteractionGraph()
    graph.record(sent("Rahul"))

    assert graph.last_message_sent.entity == "Rahul"
    assert graph.last_contacted_person.entity == "Rahul"
    assert graph.last_whatsapp_conversation.entity == "Rahul"
    assert graph.last_message_received is None


def test_incoming_message_does_not_fill_last_contacted_person():
    """Being messaged is not contacting someone.

    If it did, "call the last person I contacted" would ring whoever last
    texted *you*, which is a different person and often a stranger.
    """
    graph = InteractionGraph()
    graph.record(received("Unknown Number"))

    assert graph.last_message_received.entity == "Unknown Number"
    assert graph.last_contacted_person is None
    assert graph.last_contact_interaction.entity == "Unknown Number"


def test_every_named_slot_is_reachable():
    """Each slot in ALL_SLOTS has a property, and the names agree."""
    graph = InteractionGraph()
    for name in ALL_SLOTS:
        assert hasattr(graph, name), f"{name} has no accessor"
        assert graph.slot(name) is None


def test_a_missed_call_lands_in_its_own_slot():
    graph = InteractionGraph()
    graph.record(
        InteractionEvent(kind=EventKind.CALL_MISSED, source=Source.PHONE, entity="Aman")
    )
    assert graph.last_missed_call.entity == "Aman"
    assert graph.last_call is None


def test_newest_wins_even_when_delivered_last():
    """A bridge reconnect replays a backlog; a slot must hold the newest event.

    Without the timestamp comparison in `record`, the replayed older event
    would overwrite the newer one and "just now" would silently become
    "an hour ago" - with no error anywhere.
    """
    graph = InteractionGraph()
    now = time.time()
    graph.record(sent("Newest", at=now))
    graph.record(sent("Replayed From The Backlog", at=now - 3600))

    assert graph.last_message_sent.entity == "Newest"


def test_a_single_event_can_fill_several_slots():
    graph = InteractionGraph()
    event = graph.record(sent("Rahul"))
    filled = [name for name in ALL_SLOTS if graph.slot(name) is event]
    assert set(filled) == {
        SLOT_MESSAGE_SENT,
        SLOT_CONTACTED_PERSON,
        "last_contact_interaction",
        "last_whatsapp_conversation",
    }


def test_an_event_with_no_person_fills_no_person_slot():
    graph = InteractionGraph()
    graph.record(
        InteractionEvent(
            kind=EventKind.APP_FOREGROUND, source=Source.PHONE, application="com.whatsapp"
        )
    )
    assert graph.last_active_app is not None
    assert graph.last_contacted_person is None
    assert graph.last_whatsapp_conversation is None


# ---- reading ---------------------------------------------------------------


def test_recent_is_newest_first_and_filters():
    graph = InteractionGraph()
    graph.record(sent("One"))
    graph.record(received("Two"))
    graph.record(sent("Three"))

    assert [e.entity for e in graph.recent()] == ["Three", "Two", "One"]
    outgoing = graph.recent(kinds=[EventKind.MESSAGE_SENT])
    assert [e.entity for e in outgoing] == ["Three", "One"]


def test_people_seen_keeps_the_most_recent_event_per_person():
    graph = InteractionGraph()
    now = time.time()
    graph.record(sent("Rahul", at=now - 100))
    graph.record(sent("Rahul", at=now - 1))
    graph.record(sent("Aman", at=now - 50))

    seen = graph.people_seen()
    assert set(seen) == {"rahul", "aman"}
    assert seen["rahul"].timestamp == pytest.approx(now - 1)


def test_slot_expires_past_the_retention_window():
    graph = InteractionGraph(retention_seconds=60)
    graph.record(sent("Rahul", at=time.time() - 120))
    assert graph.last_message_sent is None


# ---- deletion controls (§18, §25) ------------------------------------------


def test_forget_person_removes_them_and_rebuilds_the_slots():
    """The slot must fall back to the next real occupant, not go empty.

    A deletion control that leaves "nobody was ever messaged" behind has
    deleted more than was asked, and the next contextual command would
    silently ask "who?" instead of reaching the person who is still there.
    """
    graph = InteractionGraph()
    now = time.time()
    graph.record(sent("Rahul", at=now - 100))
    graph.record(sent("Aman", at=now - 1))

    removed = graph.forget_person("Aman")

    assert removed == 1
    assert graph.last_message_sent.entity == "Rahul"
    assert all(e.entity != "Aman" for e in graph.recent(limit=50))


def test_forget_person_is_case_insensitive():
    graph = InteractionGraph()
    graph.record(sent("Rahul Sharma"))
    assert graph.forget_person("rahul sharma") == 1
    assert graph.last_message_sent is None


def test_clear_empties_the_slots_too():
    graph = InteractionGraph()
    graph.record(sent("Rahul"))
    graph.clear()
    assert len(graph) == 0
    assert all(graph.slot(name) is None for name in ALL_SLOTS)


# ---- persistence -----------------------------------------------------------


def test_events_survive_a_restart(tmp_path):
    """The one fact the contextual-call feature turns on must outlive a crash."""
    db = str(tmp_path / "interactions.db")
    first = InteractionGraph(db_path=db)
    first.record(sent("Rahul Sharma"))

    second = InteractionGraph(db_path=db)
    assert second.last_message_sent is not None
    assert second.last_message_sent.entity == "Rahul Sharma"
    assert second.last_contacted_person.entity == "Rahul Sharma"


def test_reload_skips_events_past_retention(tmp_path):
    db = str(tmp_path / "interactions.db")
    first = InteractionGraph(db_path=db)
    first.record(sent("Ancient", at=time.time() - 86400 * 30))

    second = InteractionGraph(db_path=db, retention_seconds=3600)
    assert len(second) == 0


def test_an_unwritable_path_degrades_to_memory_rather_than_raising(tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    graph = InteractionGraph(db_path=str(blocker / "sub" / "i.db"))
    graph.record(sent("Rahul"))
    assert graph.last_message_sent.entity == "Rahul"


def test_forget_person_also_deletes_from_disk(tmp_path):
    db = str(tmp_path / "interactions.db")
    graph = InteractionGraph(db_path=db)
    graph.record(sent("Rahul"))
    graph.forget_person("Rahul")

    reloaded = InteractionGraph(db_path=db)
    assert len(reloaded) == 0


# ---- listeners -------------------------------------------------------------


def test_subscribers_see_events_and_can_unsubscribe():
    graph = InteractionGraph()
    seen = []
    unsubscribe = graph.subscribe(seen.append)
    graph.record(sent("Rahul"))
    unsubscribe()
    graph.record(sent("Aman"))

    assert [e.entity for e in seen] == ["Rahul"]


def test_a_raising_listener_does_not_stop_the_record():
    graph = InteractionGraph()

    def explode(event):
        raise RuntimeError("listener bug")

    graph.subscribe(explode)
    graph.record(sent("Rahul"))
    assert graph.last_message_sent.entity == "Rahul"


# ---- privacy (§25) ---------------------------------------------------------


def test_summarize_withholds_the_body_by_default():
    summary, redacted = summarize("meet me at the usual place at 6")
    assert redacted is True
    assert "usual place" not in summary
    assert summary == "[8 word message]"


def test_summarize_can_preview_when_explicitly_allowed():
    summary, redacted = summarize("on my way", allow_preview=True)
    assert redacted is False
    assert summary == "on my way"


@pytest.mark.parametrize(
    "text",
    [
        "482913 is your verification code",
        "Your OTP is 728311",
        "4111 1111 1111 1111",
        "password: hunter2",
    ],
)
def test_a_secret_is_never_previewed_even_when_previews_are_on(text):
    """Turning previews on must not turn them on for a one-time code.

    This is the string most worth not writing to a durable local store, and
    it arrives through exactly the same channel as an ordinary message.
    """
    summary, redacted = summarize(text, allow_preview=True)
    assert redacted is True
    assert summary.startswith("[")
    for fragment in ("482913", "728311", "4111", "hunter2"):
        assert fragment not in summary


def test_an_event_round_trips_through_its_dict_form():
    event = sent("Rahul")
    rebuilt = InteractionEvent.from_dict(event.to_dict())
    assert rebuilt.entity == event.entity
    assert rebuilt.kind is event.kind
    assert rebuilt.direction is event.direction


def test_a_row_with_an_unknown_enum_value_is_read_rather_than_raising():
    """One bad row must not take the graph down. Same rule as `load_contacts`."""
    rebuilt = InteractionEvent.from_dict(
        {"kind": "invented_by_a_later_version", "source": "mystery", "entity": "Rahul"}
    )
    assert rebuilt.entity == "Rahul"
    assert rebuilt.kind is EventKind.CONTACT_INTERACTION
