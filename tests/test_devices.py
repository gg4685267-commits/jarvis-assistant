"""Device abstractions: nothing acts before it proves who it is."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from jarvis.devices import (
    Capability,
    Connectivity,
    DeviceKind,
    DeviceRegistry,
    NotPaired,
    Presence,
    SyncClass,
)

LAPTOP = {Capability.SCREEN, Capability.EXECUTE_TASKS, Capability.BROWSER, Capability.VOICE}
PHONE = {Capability.NOTIFY, Capability.VOICE, Capability.CAMERA, Capability.LOCATION}


@pytest.fixture
def registry(tmp_path):
    return DeviceRegistry(path=tmp_path / "devices.json")


# ---- identity and pairing ---------------------------------------------------


def test_pairing_issues_a_unique_identity_and_secret(registry):
    a = registry.pair("Laptop", DeviceKind.LAPTOP, LAPTOP)
    b = registry.pair("Phone", DeviceKind.PHONE, PHONE)
    assert a.identity.device_id != b.identity.device_id
    assert a.identity.secret != b.identity.secret
    assert len(a.identity.secret) >= 32


def test_a_device_must_present_the_right_secret(registry):
    device = registry.pair("Laptop", DeviceKind.LAPTOP, LAPTOP)
    assert registry.authenticate(device.identity.device_id, device.identity.secret) is device
    with pytest.raises(NotPaired):
        registry.authenticate(device.identity.device_id, "guessed")


def test_an_unknown_device_can_do_nothing(registry):
    with pytest.raises(NotPaired):
        registry.authenticate("not-a-device", "whatever")


def test_unpairing_revokes_access(registry):
    device = registry.pair("Phone", DeviceKind.PHONE, PHONE)
    assert registry.unpair(device.identity.device_id) is True
    with pytest.raises(NotPaired):
        registry.authenticate(device.identity.device_id, device.identity.secret)


def test_the_secret_never_appears_in_a_description_or_repr(registry):
    device = registry.pair("Laptop", DeviceKind.LAPTOP, LAPTOP)
    secret = device.identity.secret
    assert secret not in json.dumps(device.to_dict())
    assert secret not in repr(device.identity)
    assert secret not in repr(device)


# ---- presence and reachability ---------------------------------------------


def test_presence_decays_to_away_not_to_gone(registry):
    device = registry.pair("Phone", DeviceKind.PHONE, PHONE)
    assert device.refresh_presence() is Presence.HERE
    device.last_seen = datetime.now() - timedelta(hours=1)
    assert device.refresh_presence() is Presence.AWAY
    assert device.identity.device_id in registry.devices


def test_a_never_seen_device_is_unknown_not_absent(registry):
    device = registry.pair("Tablet", DeviceKind.TABLET, {Capability.SCREEN})
    device.last_seen = None
    assert device.refresh_presence() is Presence.UNKNOWN


def test_check_in_marks_a_device_online(registry):
    device = registry.pair("Laptop", DeviceKind.LAPTOP, LAPTOP)
    assert device.reachable is False  # paired but not yet checked in
    registry.check_in(device.identity.device_id, device.identity.secret)
    assert device.reachable is True and device.connectivity is Connectivity.ONLINE


# ---- task routing -----------------------------------------------------------


def test_a_task_goes_only_to_a_device_that_can_take_it(registry):
    laptop = registry.pair("Laptop", DeviceKind.LAPTOP, LAPTOP)
    phone = registry.pair("Phone", DeviceKind.PHONE, PHONE)
    for device in (laptop, phone):
        registry.check_in(device.identity.device_id, device.identity.secret)

    browser_work = registry.endpoints_for({Capability.BROWSER})
    notify = registry.endpoints_for({Capability.NOTIFY})

    assert [e.device_id for e in browser_work] == [laptop.identity.device_id]
    assert [e.device_id for e in notify] == [phone.identity.device_id]


def test_an_offline_device_is_not_offered_work(registry):
    laptop = registry.pair("Laptop", DeviceKind.LAPTOP, LAPTOP)
    assert registry.endpoints_for({Capability.BROWSER}) == []
    registry.check_in(laptop.identity.device_id, laptop.identity.secret)
    assert registry.endpoints_for({Capability.BROWSER})


def test_a_busy_endpoint_is_skipped(registry):
    laptop = registry.pair("Laptop", DeviceKind.LAPTOP, LAPTOP)
    registry.check_in(laptop.identity.device_id, laptop.identity.secret)
    laptop.endpoint.running = laptop.endpoint.max_concurrent
    assert registry.best_endpoint({Capability.BROWSER}) is None


def test_no_capable_device_returns_nothing_rather_than_guessing(registry):
    phone = registry.pair("Phone", DeviceKind.PHONE, PHONE)
    registry.check_in(phone.identity.device_id, phone.identity.secret)
    assert registry.best_endpoint({Capability.EXECUTE_TASKS}) is None


# ---- what may cross the wire ------------------------------------------------


def test_raw_media_is_not_synced_by_default(registry):
    device = registry.pair("Phone", DeviceKind.PHONE, PHONE)
    assert device.may_sync(SyncClass.TASK_STATE) is True
    assert device.may_sync(SyncClass.MEMORY_REFERENCE) is True
    assert device.may_sync(SyncClass.RAW_MEDIA) is False


def test_an_unpaired_device_may_sync_nothing(registry):
    device = registry.pair("Phone", DeviceKind.PHONE, PHONE)
    device.paired = False
    assert all(device.may_sync(kind) is False for kind in SyncClass)


# ---- persistence ------------------------------------------------------------


def test_devices_persist_but_secrets_do_not(tmp_path):
    path = tmp_path / "devices.json"
    first = DeviceRegistry(path=path)
    device = first.pair("Laptop", DeviceKind.LAPTOP, LAPTOP)
    secret = device.identity.secret

    assert secret not in path.read_text(encoding="utf-8")

    second = DeviceRegistry(path=path)
    reloaded = second.devices[device.identity.device_id]
    assert reloaded.capabilities == LAPTOP
    assert reloaded.connectivity is Connectivity.OFFLINE
    # Without the secret on disk, the device must re-present it to act.
    with pytest.raises(NotPaired):
        second.authenticate(device.identity.device_id, secret)


def test_summary_counts_what_exists(registry):
    registry.pair("Laptop", DeviceKind.LAPTOP, LAPTOP)
    registry.pair("Phone", DeviceKind.PHONE, PHONE)
    summary = registry.summary()
    assert summary["devices"] == 2 and summary["paired"] == 2
    assert summary["kinds"] == ["laptop", "phone"]
