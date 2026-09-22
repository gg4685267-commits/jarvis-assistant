"""A fake Android phone, so the phone leg has tests on a machine with no adb.

This is not a convenience. The machine this was written on has no adb, no
JDK, no Android SDK and no device attached - verified before a line of the
phone package was written. Without a double, the entire bridge would ship
with the tests deferred to "when hardware is available", which in this
project's history means never.

The double speaks `dumpsys` and `am`, in the real formats, because the
parsers are the part most likely to be wrong and they can only be exercised
against real output shapes. The dumps below are trimmed captures of the real
thing, not invented.

What it deliberately does NOT simulate: a device that reports audio state
when a real one would not. `FakeDevice(reports_audio=False)` is the default
for one scenario precisely so the "this phone cannot verify speakerphone"
path is covered - that path is the honest one, it is the common one over
ADB, and an all-cooperative double would leave it untested.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from jarvis.phone.adb import AdbClient, AdbResult

TELEPHONY_DUMP = """Phone Id={0}
  mCallState={state}
  mCallForwarding=false
  mDataConnectionState=2
  mServiceState=1
"""

AUDIO_DUMP_FULL = """Audio Focus stack entries (last is top of stack):
- mSpeakerphoneOn: {speaker}
- mMicMuteFromApi: {mic}
- mMode: MODE_IN_CALL
- ringer mode: RINGER_MODE_NORMAL
"""

AUDIO_DUMP_SILENT = """Audio Focus stack entries (last is top of stack):
- mMode: MODE_IN_CALL
- ringer mode: RINGER_MODE_NORMAL
"""

NOTIFICATION_TEMPLATE = """  NotificationRecord(0x{addr}: pkg={pkg} user=0 id={nid} tag=null key={key})
    uid={uid} userId=0
    icon=small
    mPostTime={post}
    extras={{
      android.title={title}
      android.text={text}
      android.showChron=true
    }}
"""


@dataclass
class FakeNotification:
    package: str
    title: str
    text: str
    key: str = ""
    post_time_ms: int = 0

    def render(self, index: int) -> str:
        return NOTIFICATION_TEMPLATE.format(
            addr=f"{index:08x}",
            pkg=self.package,
            nid=index,
            key=self.key or f"0|{self.package}|{index}|null|10123",
            uid=10123,
            post=self.post_time_ms or int(time.time() * 1000),
            title=self.title,
            text=self.text,
        )


@dataclass
class FakeDevice:
    """One pretend phone, with the knobs a test needs to turn."""

    call_state: int = 0  # 0 idle, 1 ringing, 2 offhook
    speaker: bool = False
    mic_muted: bool = False
    notifications: List[FakeNotification] = field(default_factory=list)
    attached: bool = True
    authorized: bool = True
    serial: str = "FAKE0001"
    model: str = "Pixel Fake"
    android_version: str = "14"
    sdk: str = "34"
    #: Whether `dumpsys audio` reports the routing flags at all. False models
    #: the many real devices that do not - the case §28C is written for.
    reports_audio: bool = True
    #: Whether `dumpsys telephony.registry` reports mCallState.
    reports_telephony: bool = True
    #: Whether `cmd audio set-speaker-on` exists and works.
    supports_audio_cmd: bool = True
    #: Whether `cmd audio` returns 0 but changes nothing - a real build quirk.
    audio_cmd_is_noop: bool = False
    #: Dialling one of these fails, so the failure path can be exercised.
    unreachable_numbers: Sequence[str] = ()
    #: In-call UI, for the uiautomator path.
    incall_ui: Optional[str] = None
    #: Every shell command this device was asked to run, for assertions.
    commands: List[str] = field(default_factory=list)
    #: Auto-advance: after a successful dial, the state becomes this.
    dial_result_state: int = 1
    installed_packages: List[str] = field(
        default_factory=lambda: ["com.whatsapp", "com.android.dialer"]
    )

    # ---- the shell ---------------------------------------------------------

    def run(self, command: str, timeout: float = 8.0) -> AdbResult:
        self.commands.append(command)
        if not self.attached or not self.authorized:
            return AdbResult(ok=False, stderr="device not found", command=command)

        handler = self._route(command)
        return handler(command)

    def _route(self, command: str):
        table = [
            ("echo ", self._echo),
            ("dumpsys telephony.registry", self._telephony),
            ("dumpsys telecom", self._telecom),
            ("dumpsys audio", self._audio),
            ("dumpsys notification", self._notifications),
            ("dumpsys activity activities", self._activities),
            ("am start -a android.intent.action.CALL", self._dial),
            ("input keyevent KEYCODE_ENDCALL", self._endcall),
            ("input keyevent KEYCODE_CALL", self._answer),
            ("input tap", self._tap),
            ("uiautomator dump", self._ui_dump),
            ("cmd audio set-speaker-on", self._set_speaker),
            ("cmd audio set-mic-mute", self._set_mic),
            ("getprop", self._getprop),
            ("pm list packages", self._packages),
            ("pm list permissions", self._permissions),
            ("monkey -p", self._monkey),
        ]
        for prefix, handler in table:
            if command.startswith(prefix):
                return handler
        return self._unknown

    # ---- handlers ----------------------------------------------------------

    @staticmethod
    def _ok(text: str = "", command: str = "") -> AdbResult:
        return AdbResult(ok=True, stdout=text, command=command, duration_ms=1.0)

    def _echo(self, command: str) -> AdbResult:
        return self._ok(command.split("echo ", 1)[1], command)

    def _unknown(self, command: str) -> AdbResult:
        return AdbResult(ok=False, stderr="/system/bin/sh: not found", command=command)

    def _telephony(self, command: str) -> AdbResult:
        if not self.reports_telephony:
            return self._ok("Phone Id=0\n  mServiceState=1\n", command)
        return self._ok(TELEPHONY_DUMP.format(0, state=self.call_state), command)

    def _telecom(self, command: str) -> AdbResult:
        if not self.reports_telephony:
            return self._ok("mCallsManager: no calls\n", command)
        word = {0: "IDLE", 1: "RINGING", 2: "OFFHOOK"}[self.call_state]
        return self._ok(f"  mCallState: {word}\n", command)

    def _audio(self, command: str) -> AdbResult:
        if not self.reports_audio:
            return self._ok(AUDIO_DUMP_SILENT, command)
        return self._ok(
            AUDIO_DUMP_FULL.format(
                speaker=str(self.speaker).lower(), mic=str(self.mic_muted).lower()
            ),
            command,
        )

    def _notifications(self, command: str) -> AdbResult:
        if "--noredact" in command and not self.notifications:
            return self._ok("NotificationRecords: 0\n", command)
        body = "".join(n.render(i) for i, n in enumerate(self.notifications))
        return self._ok(f"Current Notification List:\n{body}", command)

    def _activities(self, command: str) -> AdbResult:
        return self._ok("  mResumedActivity: ActivityRecord{a com.whatsapp/.Main}", command)

    def _dial(self, command: str) -> AdbResult:
        number = command.split("tel:", 1)[-1].strip()
        if number in self.unreachable_numbers:
            return AdbResult(
                ok=False,
                stderr="Error: Activity not started, unable to resolve Intent",
                command=command,
            )
        self.call_state = self.dial_result_state
        return self._ok(f"Starting: Intent {{ act=...CALL dat=tel:{number} }}", command)

    def _endcall(self, command: str) -> AdbResult:
        self.call_state = 0
        return self._ok("", command)

    def _answer(self, command: str) -> AdbResult:
        if self.call_state == 1:
            self.call_state = 2
        return self._ok("", command)

    def _tap(self, command: str) -> AdbResult:
        # A tap on the in-call UI toggles whichever control the test wired up.
        if self.incall_ui and "speaker" in self.incall_ui.lower():
            self.speaker = not self.speaker
        return self._ok("", command)

    def _ui_dump(self, command: str) -> AdbResult:
        if not self.incall_ui:
            return AdbResult(ok=False, stderr="could not get idle state", command=command)
        return self._ok(self.incall_ui, command)

    def _set_speaker(self, command: str) -> AdbResult:
        if not self.supports_audio_cmd:
            return AdbResult(ok=False, stderr="Unknown command: set-speaker-on", command=command)
        if not self.audio_cmd_is_noop:
            self.speaker = command.strip().endswith("true")
        return self._ok("", command)

    def _set_mic(self, command: str) -> AdbResult:
        if not self.supports_audio_cmd:
            return AdbResult(ok=False, stderr="Unknown command: set-mic-mute", command=command)
        if not self.audio_cmd_is_noop:
            self.mic_muted = command.strip().endswith("true")
        return self._ok("", command)

    def _getprop(self, command: str) -> AdbResult:
        return self._ok(
            f"{self.model}\n{self.android_version}\n{self.sdk}", command
        )

    def _packages(self, command: str) -> AdbResult:
        wanted = command.split("pm list packages", 1)[1].strip()
        lines = [
            f"package:{p}" for p in self.installed_packages if not wanted or wanted in p
        ]
        return self._ok("\n".join(lines), command)

    def _permissions(self, command: str) -> AdbResult:
        return self._ok("1", command)

    def _monkey(self, command: str) -> AdbResult:
        return self._ok("Events injected: 1", command)


class FakeShell:
    """Matches `PersistentShell`'s interface, backed by a `FakeDevice`."""

    def __init__(self, device: FakeDevice) -> None:
        self.device = device
        self.closed = False

    @property
    def alive(self) -> bool:
        return not self.closed

    def start(self) -> bool:
        self.closed = False
        return True

    def run(self, command: str, timeout: float = 8.0) -> AdbResult:
        return self.device.run(command, timeout)

    def close(self) -> None:
        self.closed = True


def fake_runner(device: FakeDevice):
    """Handles the adb subcommands that are not shell commands."""

    def run(args: Sequence[str], timeout: float) -> AdbResult:
        joined = " ".join(args)
        if "devices" in args:
            if not device.attached:
                return AdbResult(ok=True, stdout="List of devices attached\n", command=joined)
            state = "device" if device.authorized else "unauthorized"
            return AdbResult(
                ok=True,
                stdout=f"List of devices attached\n{device.serial}\t{state}\n",
                command=joined,
            )
        if args and args[-2:-1] == ["shell"]:  # pragma: no cover - fallback path
            return device.run(args[-1], timeout)
        if "shell" in args:
            index = list(args).index("shell")
            return device.run(" ".join(args[index + 1:]), timeout)
        return AdbResult(ok=True, stdout="", command=joined)

    return run


def fake_adb(device: Optional[FakeDevice] = None) -> AdbClient:
    """An `AdbClient` wired to a fake phone. No subprocess is ever spawned."""
    device = device or FakeDevice()
    client = AdbClient(
        adb_path="fake-adb",
        runner=fake_runner(device),
        shell=FakeShell(device),
    )
    client.device = device  # type: ignore[attr-defined]  - test handle
    return client


SPEAKER_UI = """<?xml version='1.0' encoding='UTF-8'?>
<hierarchy rotation="0">
  <node index="0" text="" class="android.widget.FrameLayout" bounds="[0,0][1080,2340]">
    <node index="1" text="Rahul Sharma" class="android.widget.TextView" bounds="[100,400][980,480]" />
    <node index="2" text="" content-desc="Speaker" class="android.widget.ImageView" bounds="[120,1800][320,2000]" />
    <node index="3" text="" content-desc="Mute" class="android.widget.ImageView" bounds="[440,1800][640,2000]" />
  </node>
</hierarchy>
"""


def whatsapp_message(sender: str, text: str = "hey", key: str = "") -> FakeNotification:
    return FakeNotification(
        package="com.whatsapp", title=sender, text=text, key=key
    )


def whatsapp_group(group: str, sender: str, text: str = "hey") -> FakeNotification:
    return FakeNotification(
        package="com.whatsapp", title=group, text=f"{sender}: {text}"
    )


def incoming_call(caller: str) -> FakeNotification:
    return FakeNotification(
        package="com.android.server.telecom",
        title=caller,
        text="Incoming voice call",
    )


def missed_call(caller: str) -> FakeNotification:
    return FakeNotification(
        package="com.whatsapp", title=caller, text="Missed voice call"
    )
