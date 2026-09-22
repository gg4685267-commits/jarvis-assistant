"""The Phone Link reader: it must read a real-shaped UIA tree, stay strictly
read-only, degrade honestly when nothing is there, and never invent a schema.

A real Phone Link window cannot be driven in CI, so the tree is faked - a
`FakeUIAChannel` returning scripted `UIAElement`s in the shape the real app
produces. The one test that matters most is structural: it greps the module for
any call that could simulate input, and there must be none.
"""

from __future__ import annotations

import inspect
import re

import pytest

from jarvis.control.uia import UIAElement
from jarvis.interaction.events import EventKind, Source
from jarvis.phone_link import reader as reader_module
from jarvis.phone_link import PhoneLinkReader


class FakeUIAChannel:
    """A UIAChannel stand-in: returns scripted elements for a matching window.

    Mirrors only the read surface the reader uses - list_elements and the two
    availability accessors. It deliberately has no invoke/set_value, so if the
    reader ever tried to write, it would fail loudly here.
    """

    def __init__(self, elements_by_title, *, backend="fake", available=True):
        self._by_title = elements_by_title
        self._backend = backend
        self._available = available
        self.calls = []

    def available(self):
        return self._available

    @property
    def backend_name(self):
        return self._backend

    def list_elements(self, window_title=None, max_items=300):
        self.calls.append((window_title, max_items))
        for title, elements in self._by_title.items():
            if window_title and window_title.lower() in title.lower():
                return elements[:max_items]
        return []


def text(name, ctype="Text"):
    return UIAElement(name=name, control_type=ctype)


# A tree shaped like a Phone Link window showing a WhatsApp notification and an
# open SMS thread, with the usual nav chrome around them.
PHONE_LINK_TREE = {
    "Phone Link": [
        text("Messages", "ListItem"),      # nav chrome
        text("Calls", "ListItem"),
        text("Photos", "ListItem"),
        text("WhatsApp", "Text"),          # a notification
        text("Rahul Sharma", "Text"),
        text("are you free this evening", "Text"),
        text("Messages", "Text"),          # an SMS
        text("Mom", "Text"),
        text("call me when you land", "Text"),
        text("Type a message", "Edit"),    # compose box - chrome, and read-only
        text("Send", "Button"),            # a button - not textual, skipped
    ]
}


@pytest.fixture
def reader():
    return PhoneLinkReader(channel=FakeUIAChannel(PHONE_LINK_TREE))


# ---- reading ---------------------------------------------------------------


def test_a_snapshot_reads_the_window(reader):
    snap = reader.snapshot()
    assert snap.available is True
    assert snap.window_title == "Phone Link"
    assert snap.backend == "fake"
    assert snap.scrape_ms >= 0


def test_chrome_and_non_text_controls_are_filtered_out(reader):
    lines = reader.snapshot().content_lines
    # Nav labels and the Send button are gone; message content remains.
    assert "Calls" not in lines
    assert "Send" not in lines
    assert "Photos" not in lines
    assert "are you free this evening" in lines
    assert "call me when you land" in lines


def test_only_textual_control_types_are_read(reader):
    # The Send *Button* is not a textual type and must never appear.
    assert all("Send" != line for line in reader.snapshot().content_lines)


def test_a_distinctive_app_notification_is_parsed(reader):
    notes = reader.notifications()
    by_sender = {n.sender: n for n in notes}
    assert "Rahul Sharma" in by_sender
    assert by_sender["Rahul Sharma"].app == "whatsapp"
    assert by_sender["Rahul Sharma"].preview == "are you free this evening"


def test_a_nav_colliding_app_label_is_not_guessed(reader):
    """Phone Link labels SMS 'Messages', which also names the nav. A blind
    scrape cannot tell them apart, so the SMS thread is deliberately NOT
    attributed - a missing notification beats one blamed on the wrong app.

    The raw content is still there; only the risky guess is withheld.
    """
    notes = reader.notifications()
    assert "Mom" not in {n.sender for n in notes}
    assert "call me when you land" in reader.snapshot().content_lines


def test_every_parsed_notification_is_low_confidence(reader):
    """A blind UI scrape is weaker evidence than a notification listener, and
    the events must say so - the graph weights on this."""
    for note in reader.notifications():
        assert note.confidence <= reader_module.SCRAPE_CONFIDENCE


def test_events_carry_the_phone_link_source_and_redact_bodies(reader):
    events = reader.to_events()
    assert events
    assert all(e.source is Source.PHONE_LINK for e in events)
    assert all(e.kind is EventKind.MESSAGE_RECEIVED for e in events)
    # §25: bodies are not stored by default, even from a scrape.
    assert all(e.redacted for e in events)
    assert all("are you free" not in (e.content_summary or "") for e in events)
    # Only the confidently-attributed WhatsApp message becomes an event.
    assert {e.entity for e in events} == {"Rahul Sharma"}


def test_a_preview_is_kept_only_when_explicitly_allowed(reader):
    events = reader.to_events(allow_preview=True)
    rahul = next(e for e in events if e.entity == "Rahul Sharma")
    assert rahul.redacted is False
    assert rahul.content_summary == "are you free this evening"


# ---- caching / performance -------------------------------------------------


def test_the_resolved_window_title_is_cached():
    """The second scrape must not re-probe every candidate title."""
    channel = FakeUIAChannel(PHONE_LINK_TREE)
    reader = PhoneLinkReader(channel=channel)
    reader.snapshot()
    first_calls = len(channel.calls)
    reader.snapshot()
    # Exactly one more list_elements call - straight to the cached title.
    assert len(channel.calls) == first_calls + 1
    assert channel.calls[-1][0] == "Phone Link"


def test_the_traversal_is_bounded():
    channel = FakeUIAChannel(PHONE_LINK_TREE)
    PhoneLinkReader(channel=channel, max_items=50).snapshot()
    assert channel.calls[0][1] == 50  # the cap is passed through to UIA


# ---- honest degradation ----------------------------------------------------


def test_no_backend_is_reported_not_crashed():
    reader = PhoneLinkReader(channel=FakeUIAChannel({}, available=False))
    snap = reader.snapshot()
    assert snap.available is False
    assert "no UIA backend" in snap.reason
    assert reader.notifications(snap) == []
    assert reader.to_events(snap) == []


def test_a_closed_window_is_reported_not_crashed():
    reader = PhoneLinkReader(channel=FakeUIAChannel({"Notepad": [text("x")]}))
    snap = reader.snapshot()
    assert snap.available is True
    assert snap.window_title is None
    assert "not found" in snap.reason


def test_the_cache_is_dropped_when_the_window_disappears():
    """A title that stops answering must not stay cached, or a reopened window
    under a different title would never be found."""
    channel = FakeUIAChannel(PHONE_LINK_TREE)
    reader = PhoneLinkReader(channel=channel)
    reader.snapshot()
    assert reader._resolved_title == "Phone Link"

    channel._by_title = {}  # the window closed
    reader.snapshot()
    assert reader._resolved_title is None


# ---- the boundary that matters: strictly read-only -------------------------


FORBIDDEN = re.compile(
    r"\b(invoke|set_value|SetValue|click|Click|type_keys|send_keys|SendKeys|"
    r"keybd_event|mouse_event|press|SetFocus|set_edit_text)\b"
)


def test_the_reader_module_contains_no_input_simulation():
    """Strict read-only, proven by inspection rather than asserted in prose.

    The reader must not contain a single call capable of pressing, typing,
    clicking, or changing app state. If someone adds one, this fails.
    """
    source = inspect.getsource(reader_module)
    # Strip the docstring, which legitimately *names* these to say it avoids them.
    body = source.split('"""', 2)[-1]
    offenders = sorted(set(FORBIDDEN.findall(body)))
    assert offenders == [], f"input-simulation calls found in reader: {offenders}"


def test_the_reader_only_uses_the_channels_read_surface():
    """It may hold a full UIAChannel, but must call only list_elements/read_text."""
    source = inspect.getsource(reader_module)
    body = source.split('"""', 2)[-1]
    # No write-surface method of UIAChannel is referenced.
    assert ".invoke(" not in body
    assert ".set_value(" not in body


def test_a_fake_channel_without_write_methods_suffices():
    """Proof by construction: the reader works against a channel that has no
    write methods at all, so it cannot be secretly relying on one."""
    channel = FakeUIAChannel(PHONE_LINK_TREE)
    assert not hasattr(channel, "invoke")
    assert not hasattr(channel, "set_value")
    reader = PhoneLinkReader(channel=channel)
    assert reader.to_events()  # full pipeline runs read-only
