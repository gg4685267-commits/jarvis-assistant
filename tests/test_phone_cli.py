"""`python -m jarvis.phone` - the setup command a person runs before trusting any of this.

Tested because it is the first thing that runs on a machine where the phone
leg has never worked, and it must be correct precisely when everything else
is not: no adb, no device, an unauthorised device. Getting the *diagnosis*
wrong at that moment sends the user to fix the wrong thing.
"""

from __future__ import annotations

import pytest

from fake_phone import FakeDevice, fake_adb, whatsapp_message
from jarvis.phone import __main__ as cli
from jarvis.phone.bridge import PhoneBridge


def test_setup_instructions_print_without_any_device(capsys):
    assert cli.main(["--setup"]) == 0
    out = capsys.readouterr().out
    assert "platform-tools" in out
    assert "USB debugging" in out
    # The authorisation is broad; the instructions say how to undo it.
    assert "Revoke" in out


def test_without_adb_it_says_so_and_prints_setup(monkeypatch, capsys):
    monkeypatch.setattr(cli, "find_adb", lambda: None)
    assert cli.main([]) == 1
    out = capsys.readouterr().out
    assert "adb is not installed" in out
    assert "platform-tools" in out


def test_describe_reports_a_healthy_device(capsys):
    bridge = PhoneBridge(fake_adb(FakeDevice()))
    assert cli._describe(bridge, as_json=False) == 0
    out = capsys.readouterr().out
    assert "Pixel Fake" in out
    assert "Boss, the phone is connected" in out


def test_describe_returns_nonzero_and_a_remedy_when_unauthorised(capsys):
    bridge = PhoneBridge(fake_adb(FakeDevice(authorized=False)))
    assert cli._describe(bridge, as_json=False) == 1
    out = capsys.readouterr().out
    assert "Remedy:" in out
    assert "Allow" in out


def test_describe_json_is_machine_readable(capsys):
    import json

    bridge = PhoneBridge(fake_adb(FakeDevice()))
    cli._describe(bridge, as_json=True)
    payload = json.loads(capsys.readouterr().out)
    assert payload["healthy"] is True
    assert payload["device"]["model"] == "Pixel Fake"


def test_a_test_call_prints_the_whole_state_machine(capsys):
    device = FakeDevice(dial_result_state=2)
    bridge = PhoneBridge(fake_adb(device))
    bridge.connect()

    assert cli._call(bridge, "+919812345678", speaker=True, mute=True) == 0
    out = capsys.readouterr().out

    assert "Execution timeline" in out
    assert "outgoing_call_started" in out
    assert "outcome : completed" in out
    assert "TOTAL" in out
    assert any("tel:+919812345678" in c for c in device.commands)


def test_a_failed_test_call_returns_nonzero_and_says_why(capsys):
    from jarvis.phone.calls import CallProfile

    device = FakeDevice(dial_result_state=0)  # dial "succeeds", nothing happens
    bridge = PhoneBridge(fake_adb(device))
    bridge.connect()

    result = cli._call(
        bridge,
        "+919812345678",
        speaker=True,
        mute=True,
        profile=CallProfile(dial_timeout=0.05, answer_timeout=0.05),
    )
    assert result == 1

    out = capsys.readouterr().out
    assert "outcome : failed" in out
    assert "couldn't start the call" in out


def test_watch_streams_events_and_then_shows_the_context_slots(capsys, monkeypatch):
    device = FakeDevice(notifications=[whatsapp_message("Rahul Sharma", "hey")])
    bridge = PhoneBridge(fake_adb(device))
    bridge.connect()

    # The pump runs on a thread; drive one sweep deterministically instead of
    # sleeping and hoping - this project has been bitten by Windows' 15.6 ms
    # timer resolution before.
    monkeypatch.setattr(bridge, "start_events", lambda: bridge.poll_once() or True)
    monkeypatch.setattr(bridge, "stop_events", lambda *a, **k: None)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)

    assert cli._watch(bridge, 0.0) == 0
    out = capsys.readouterr().out
    assert "Context slots now:" in out
    assert "Rahul Sharma" in out
