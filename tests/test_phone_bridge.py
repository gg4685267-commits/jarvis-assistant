"""§7, §21, §29: the bridge's states, its dispatch, its recovery, its honesty.

Every test here runs against `tests/fake_phone.py`. That is not a compromise
forced by CI - the machine this was written on genuinely has no adb, no JDK
and no device, so a double is the only way any of this is verified at all.
The double speaks real `dumpsys` formats for exactly that reason: the parsers
are the part most likely to be wrong.
"""

from __future__ import annotations

import pytest

from fake_phone import (
    SPEAKER_UI,
    FakeDevice,
    fake_adb,
    incoming_call,
    missed_call,
    whatsapp_group,
    whatsapp_message,
)
from jarvis.interaction.events import EventKind
from jarvis.interaction.graph import InteractionGraph
from jarvis.phone.adb import (
    AudioState,
    CallState,
    normalize_number,
    parse_audio_state,
    parse_call_state,
    parse_devices,
    parse_notifications,
)
from jarvis.phone.bridge import BridgeState, FailureReason, PhoneBridge
from jarvis.phone.protocol import CommandKind


def bridge_for(device: FakeDevice, **kwargs) -> PhoneBridge:
    graph = kwargs.pop("graph", None)
    return PhoneBridge(fake_adb(device), graph=graph, **kwargs)


# ---- parsers (§6) ----------------------------------------------------------


@pytest.mark.parametrize(
    "dump,expected",
    [
        ("Phone Id=0\n  mCallState=0\n", CallState.IDLE),
        ("Phone Id=0\n  mCallState=1\n", CallState.RINGING),
        ("Phone Id=0\n  mCallState=2\n", CallState.OFFHOOK),
        ("  mCallState: RINGING\n", CallState.RINGING),
        ("  mCallState: ACTIVE\n", CallState.OFFHOOK),
    ],
)
def test_call_state_is_read_from_real_dump_shapes(dump, expected):
    assert parse_call_state(dump) is expected


@pytest.mark.parametrize("dump", ["", "no useful keys here", "mCallState=99"])
def test_an_unreadable_dump_is_UNKNOWN_and_never_IDLE(dump):
    """UNKNOWN and IDLE are different claims and must not be collapsed.

    Returning IDLE for an unparsed dump would make "the call did not start"
    and "we could not tell" the same string - and §11 turns on that difference.
    """
    assert parse_call_state(dump) is CallState.UNKNOWN


def test_audio_flags_are_tri_state():
    on = parse_audio_state("- mSpeakerphoneOn: true\n- mMicMuteFromApi: false\n")
    assert on.speakerphone is True
    assert on.mic_muted is False

    silent = parse_audio_state("- mMode: MODE_IN_CALL\n")
    assert silent.speakerphone is None
    assert silent.mic_muted is None
    assert silent.known is False


def test_audio_state_describes_unknown_as_unknown():
    assert "unknown" in AudioState().describe()


def test_notifications_are_scraped_tolerantly():
    dump = """Current Notification List:
  NotificationRecord(0x1: pkg=com.whatsapp user=0 id=1 tag=null key=0|com.whatsapp|1|null|10123)
    mPostTime=1700000000000
    extras={
      android.title=Rahul Sharma
      android.text=are you free
    }
  NotificationRecord(0x2: pkg=com.spotify.music user=0 id=2 key=0|com.spotify.music|2|null|1)
    extras={
      android.title=Now playing
    }
"""
    notes = parse_notifications(dump)
    assert [n.package for n in notes] == ["com.whatsapp", "com.spotify.music"]
    assert notes[0].title == "Rahul Sharma"
    assert notes[0].text == "are you free"
    assert notes[0].post_time_ms == 1700000000000


def test_a_record_that_cannot_be_read_contributes_nothing():
    assert parse_notifications("NotificationRecord(garbage with no pkg") == []
    assert parse_notifications("") == []


def test_device_states_are_distinguished():
    dump = "List of devices attached\nABC123\tdevice\nDEF456\tunauthorized\n"
    assert parse_devices(dump) == [("ABC123", "device"), ("DEF456", "unauthorized")]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("+91 98123-45678", "+919812345678"),
        ("(022) 1234 5678", "02212345678"),
        ("+919812345678", "+919812345678"),
    ],
)
def test_numbers_are_normalised(raw, expected):
    assert normalize_number(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", None, "not a number", "+91; rm -rf /", "12", "$(whoami)", "1234567890123456789012"],
)
def test_a_number_containing_anything_but_digits_is_rejected_not_escaped(raw):
    """There is no legitimate phone number with a shell metacharacter in it.

    Rejecting rather than escaping means there is no escaping bug to have.
    """
    assert normalize_number(raw) is None


def test_a_rejected_number_never_reaches_the_shell():
    device = FakeDevice()
    bridge = bridge_for(device)
    bridge.connect()
    result = bridge.dispatch(CommandKind.PLACE_CALL, number="+91; rm -rf /")

    assert result.ok is False
    assert result.reason is FailureReason.BAD_REQUEST
    assert not any("rm -rf" in c for c in device.commands)


# ---- connection states (§7, §29) -------------------------------------------


def test_a_healthy_device_connects():
    bridge = bridge_for(FakeDevice())
    assert bridge.connect() is BridgeState.CONNECTED
    assert bridge.online is True


def test_no_device_attached_is_DISCONNECTED_with_a_remedy():
    bridge = bridge_for(FakeDevice(attached=False))
    assert bridge.connect() is BridgeState.DISCONNECTED
    assert "adb connect" in bridge._offline_detail()


def test_an_unauthorized_device_says_so_specifically():
    """"Not plugged in" and "refused this computer's key" have different fixes."""
    bridge = bridge_for(FakeDevice(authorized=False))
    assert bridge.connect() is BridgeState.UNAUTHORIZED
    assert "Allow" in bridge._offline_detail()


def test_no_adb_at_all_is_ABSENT(monkeypatch):
    from jarvis.phone import adb
    from jarvis.phone.adb import AdbClient

    # adb_path=None means "look for it", and this laptop has platform-tools.
    monkeypatch.setattr(adb, "find_adb", lambda: None)
    bridge = PhoneBridge(AdbClient(adb_path=None, runner=lambda a, t: None))
    assert bridge.state is BridgeState.ABSENT
    assert "platform-tools" in bridge._offline_detail()


def test_repeated_failures_degrade_the_bridge():
    device = FakeDevice(unreachable_numbers=("+919812345678",))
    bridge = bridge_for(device)
    bridge.connect()
    for _ in range(3):
        bridge.dispatch(CommandKind.PLACE_CALL, number="+919812345678")
    assert bridge.state is BridgeState.DEGRADED


def test_a_success_clears_the_failure_count():
    device = FakeDevice(unreachable_numbers=("+919812345678",))
    bridge = bridge_for(device)
    bridge.connect()
    bridge.dispatch(CommandKind.PLACE_CALL, number="+919812345678")
    bridge.dispatch(CommandKind.PING)
    assert bridge._failures == 0


def test_a_recent_probe_is_trusted_so_the_hot_path_stays_cheap():
    """Re-running `adb devices` per command would be a spawn per dispatch."""
    device = FakeDevice()
    bridge = bridge_for(device)
    bridge.connect()
    before = len(device.commands)

    for _ in range(20):
        assert bridge.ensure_connected() is True

    assert len(device.commands) == before


def test_a_phone_unplugged_mid_session_is_noticed_once_the_probe_goes_stale():
    """§21 step 1-2: retry, then refresh device state.

    The first version cached "connected" forever, so an unplugged phone was
    only discovered when some later command failed - and the user's first
    signal was a call failure instead of "the phone isn't connected".
    """
    from jarvis.phone.bridge import CONNECTION_TTL

    clock = [1000.0]
    device = FakeDevice()
    bridge = PhoneBridge(fake_adb(device), clock=lambda: clock[0])
    bridge.connect()

    device.attached = False
    clock[0] += CONNECTION_TTL + 1
    assert bridge.ensure_connected() is False
    assert bridge.state is BridgeState.DISCONNECTED

    device.attached = True
    assert bridge.ensure_connected() is True
    assert bridge.online


def test_force_reprobes_immediately():
    device = FakeDevice()
    bridge = bridge_for(device)
    bridge.connect()
    device.attached = False
    assert bridge.ensure_connected(force=True) is False


# ---- dispatch --------------------------------------------------------------


def test_dispatch_never_raises_and_always_names_the_wall_it_hit():
    bridge = bridge_for(FakeDevice(attached=False))
    result = bridge.dispatch(CommandKind.PLACE_CALL, number="+919812345678")
    assert result.ok is False
    assert result.reason is FailureReason.PHONE_OFFLINE
    assert "adb connect" in result.detail


def test_dispatching_a_call_does_not_claim_the_call_started():
    """The intent was delivered. That is not the same as a call existing.

    This is the seam where a lesser implementation says "calling Rahul" and
    means "a process exited zero".
    """
    bridge = bridge_for(FakeDevice())
    bridge.connect()
    result = bridge.dispatch(CommandKind.PLACE_CALL, number="+919812345678")
    assert result.ok is True
    assert "not yet verified" in result.detail


def test_an_unimplemented_command_is_reported_as_unsupported():
    bridge = bridge_for(FakeDevice())
    bridge.connect()
    result = bridge.dispatch(CommandKind.SEND_TEXT, text="hi")
    assert result.reason is FailureReason.UNSUPPORTED


def test_call_state_command_reports_unsupported_on_a_silent_device():
    bridge = bridge_for(FakeDevice(reports_telephony=False))
    bridge.connect()
    result = bridge.dispatch(CommandKind.CALL_STATE)
    assert result.ok is False
    assert result.data["state"] == "unknown"


def test_audio_state_command_reports_unsupported_on_a_silent_device():
    bridge = bridge_for(FakeDevice(reports_audio=False))
    bridge.connect()
    result = bridge.dispatch(CommandKind.AUDIO_STATE)
    assert result.ok is False
    assert "does not report" in result.detail


def test_mutating_commands_are_audited_and_reads_are_not():
    recorded = []

    class Audit:
        def record(self, event="", detail="", **kw):
            recorded.append(event)

    bridge = bridge_for(FakeDevice(), audit=Audit())
    bridge.connect()
    bridge.dispatch(CommandKind.PLACE_CALL, number="+919812345678")
    bridge.dispatch(CommandKind.CALL_STATE)

    assert "phone_place_call" in recorded
    assert "phone_call_state" not in recorded


def test_every_dispatched_command_is_signed_and_self_verified():
    """The bridge opens its own envelope, so a signing bug surfaces here.

    It looks circular; it is not. It exercises the exact path an inbound
    command from a future WebSocket transport will take.
    """
    bridge = bridge_for(FakeDevice())
    bridge.connect()
    result = bridge.dispatch(CommandKind.PING)
    assert result.ok
    assert result.envelope_id


# ---- audio (§28C) ----------------------------------------------------------


def test_speakerphone_is_verified_by_readback():
    bridge = bridge_for(FakeDevice(dial_result_state=2))
    bridge.connect()
    result = bridge.dispatch(CommandKind.SET_SPEAKERPHONE, on=True)
    assert result.ok is True
    assert result.data["verified"] is True
    assert bridge.adb.audio_state().speakerphone is True


def test_a_device_that_cannot_report_audio_is_reported_not_claimed():
    bridge = bridge_for(FakeDevice(reports_audio=False, supports_audio_cmd=False))
    bridge.connect()
    result = bridge.dispatch(CommandKind.SET_SPEAKERPHONE, on=True)

    assert result.ok is False
    assert result.reason is FailureReason.SPEAKER_FAILED
    assert result.data["verified"] is False
    assert "does not report" in result.data["limitation"]


def test_a_command_that_returns_zero_but_changes_nothing_is_not_believed():
    """Some builds accept `cmd audio set-speaker-on` and do nothing.

    Trusting the exit code is how an assistant ends up insisting the speaker
    is on while the user holds the phone to their ear.
    """
    device = FakeDevice(audio_cmd_is_noop=True)
    bridge = bridge_for(device)
    bridge.connect()
    result = bridge.dispatch(CommandKind.SET_SPEAKERPHONE, on=True)

    assert result.ok is False
    assert result.data["applied"] is True
    assert result.data["verified"] is False


def test_the_ui_route_is_used_when_the_command_is_a_noop():
    device = FakeDevice(audio_cmd_is_noop=True, incall_ui=SPEAKER_UI)
    bridge = bridge_for(device)
    bridge.connect()
    result = bridge.dispatch(CommandKind.SET_SPEAKERPHONE, on=True)

    assert result.ok is True
    assert result.data["method"] == "in-call UI"
    assert any("input tap" in c for c in device.commands)


def test_already_in_the_requested_state_taps_nothing():
    """Tapping a toggle that is already on turns it off."""
    device = FakeDevice(speaker=True, incall_ui=SPEAKER_UI)
    bridge = bridge_for(device)
    bridge.connect()
    result = bridge.dispatch(CommandKind.SET_SPEAKERPHONE, on=True)

    assert result.ok is True
    assert not any("input tap" in c for c in device.commands)


def test_ui_automation_can_be_switched_off():
    device = FakeDevice(audio_cmd_is_noop=True, incall_ui=SPEAKER_UI)
    bridge = PhoneBridge(fake_adb(device), allow_ui_automation=False)
    bridge.connect()
    result = bridge.dispatch(CommandKind.SET_SPEAKERPHONE, on=True)

    assert result.ok is False
    assert not any("input tap" in c for c in device.commands)


# ---- the event channel (§6, §13) -------------------------------------------


def test_a_call_state_change_becomes_an_interaction_event():
    graph = InteractionGraph()
    device = FakeDevice()
    bridge = bridge_for(device, graph=graph)
    bridge.connect()
    bridge.poll_once()  # establishes IDLE

    device.call_state = 1
    assert bridge.poll_once() is True
    assert graph.recent()[0].kind is EventKind.CALL_STARTED


def test_ring_then_idle_without_offhook_is_a_missed_call():
    """The only way to see a missed call without reading the call log.

    Getting it wrong would put the caller in `last_call` instead of
    `last_missed_call`, and "call whoever I missed" would ring the wrong person.
    """
    graph = InteractionGraph()
    device = FakeDevice(call_state=1)
    bridge = bridge_for(device, graph=graph)
    bridge.connect()
    bridge.poll_once()

    device.call_state = 0
    bridge.poll_once()

    assert graph.last_missed_call is not None
    assert graph.last_missed_call.kind is EventKind.CALL_MISSED


def test_an_answered_call_is_not_a_missed_call():
    graph = InteractionGraph()
    device = FakeDevice(call_state=1)
    bridge = bridge_for(device, graph=graph)
    bridge.connect()
    bridge.poll_once()

    device.call_state = 2
    bridge.poll_once()
    device.call_state = 0
    bridge.poll_once()

    assert graph.last_missed_call is None
    assert graph.last_call.kind is EventKind.CALL_ENDED


def test_a_notification_is_seen_once_however_often_it_is_polled():
    """`dumpsys` re-reports everything still on the shade, every sweep."""
    graph = InteractionGraph()
    device = FakeDevice(notifications=[whatsapp_message("Rahul Sharma", "hey")])
    bridge = bridge_for(device, graph=graph)
    bridge.connect()

    assert bridge.poll_once() is True
    for _ in range(5):
        bridge.poll_once()

    whatsapp = [e for e in graph.recent(limit=50) if e.entity == "Rahul Sharma"]
    assert len(whatsapp) == 1


def test_subscribers_receive_phone_events():
    device = FakeDevice(notifications=[whatsapp_message("Rahul Sharma")])
    bridge = bridge_for(device, graph=InteractionGraph())
    bridge.connect()
    seen = []
    bridge.subscribe(seen.append)
    bridge.poll_once()
    assert seen


def test_the_seen_set_stays_bounded():
    device = FakeDevice()
    bridge = bridge_for(device, graph=InteractionGraph())
    bridge.connect()
    for i in range(2100):
        device.notifications = [whatsapp_message(f"Person {i}", key=f"k{i}")]
        bridge.poll_once()
    assert len(bridge._seen_notifications) <= 2000


def test_the_pump_starts_and_stops_cleanly():
    bridge = bridge_for(FakeDevice(), graph=InteractionGraph())
    assert bridge.start_events() is True
    assert bridge.snapshot()["pump_running"] is True
    bridge.stop_events()
    assert bridge.snapshot()["pump_running"] is False


def test_the_pump_does_not_start_without_a_device():
    bridge = bridge_for(FakeDevice(attached=False), graph=InteractionGraph())
    assert bridge.start_events() is False


# ---- diagnostics (§29) -----------------------------------------------------


def test_health_walks_the_whole_chain_on_a_good_device():
    bridge = bridge_for(FakeDevice())
    report = bridge.health()

    assert report.healthy is True
    assert report.telephony_readable is True
    assert report.audio_readable is True
    # "Can adb read the notification service", not "are there notifications".
    # An empty shade on a working phone is a working phone.
    assert report.notifications_readable is True
    assert report.whatsapp_visible is True
    assert report.device["model"] == "Pixel Fake"
    assert len(report.checks) >= 8


def test_health_stops_at_the_first_broken_link_and_gives_the_remedy():
    report = bridge_for(FakeDevice(authorized=False)).health()

    assert report.healthy is False
    assert report.device_attached is True
    assert report.device_authorized is False
    assert "USB debugging" in report.remedy
    # It does not go on to report telephony as broken - it never got there.
    assert report.telephony_readable is False


def test_health_names_the_audio_limitation_when_that_is_what_is_wrong():
    report = bridge_for(FakeDevice(reports_audio=False)).health()
    assert report.healthy is True
    assert report.audio_readable is False
    assert "will never be claimed as done" in report.remedy


def test_the_spoken_diagnostic_names_the_first_failure():
    from jarvis.speech.status import diagnostics_line

    report = bridge_for(FakeDevice(attached=False)).health()
    line = diagnostics_line(report)
    assert line.startswith("Boss,")
    assert "no phone is attached" in line.lower()


def test_snapshot_reports_what_the_hud_needs():
    bridge = bridge_for(FakeDevice())
    bridge.connect()
    bridge.dispatch(CommandKind.PING)
    snapshot = bridge.snapshot()

    assert snapshot["state"] == "connected"
    assert snapshot["online"] is True
    assert snapshot["dispatches"] == 1
    assert snapshot["session_expired"] is False


# ---- §22 / §23: a P0 action is not queued behind background indexing -------


def test_the_pump_stands_down_while_a_priority_action_is_in_flight():
    """Both share one `PersistentShell`, which serialises on a lock.

    A pump sweep runs `dumpsys notification` - a large dump - and a call-state
    read queued behind it waits for the whole thing. That is background
    indexing delaying the one measurement the user is waiting on.
    """
    device = FakeDevice(notifications=[whatsapp_message("Rahul Sharma", "hey")])
    bridge = bridge_for(device, graph=InteractionGraph())
    bridge.connect()

    with bridge.priority():
        assert bridge.deferred is True
        assert bridge.poll_once() is False

    assert bridge.deferred is False
    assert bridge.poll_once() is True


def test_priority_is_re_entrant():
    """Two overlapping critical sections: the inner one must not resume polling."""
    bridge = bridge_for(FakeDevice(), graph=InteractionGraph())
    bridge.connect()

    with bridge.priority():
        with bridge.priority():
            assert bridge.deferred is True
        assert bridge.deferred is True, "the inner exit released too early"
    assert bridge.deferred is False


def test_priority_is_released_even_if_the_body_raises():
    bridge = bridge_for(FakeDevice(), graph=InteractionGraph())
    with pytest.raises(RuntimeError):
        with bridge.priority():
            raise RuntimeError("boom")
    assert bridge.deferred is False


def test_the_call_lane_takes_priority_for_the_whole_dial():
    from jarvis.phone.calls import CallFastLane, CallProfile

    device = FakeDevice(dial_result_state=2)
    bridge = bridge_for(device, graph=InteractionGraph())
    bridge.connect()

    seen = []

    class Watching(CallFastLane):
        def _dispatch(self, attempt):
            seen.append(("dispatch", self.bridge.deferred))
            return super()._dispatch(attempt)

        def _finalise(self, attempt):
            seen.append(("finalise", self.bridge.deferred))
            return super()._finalise(attempt)

    lane = Watching(
        bridge,
        profile=CallProfile(speaker=False, mute=False, dial_timeout=0.2, answer_timeout=0.2),
        sleep=lambda s: None,
    )
    lane.call("call this", number="+919812345678", name="Rahul")

    assert seen == [("dispatch", True), ("finalise", True)]
    assert bridge.deferred is False
