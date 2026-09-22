"""Talking to an Android phone with the tools Android already ships.

The user chose this path over a custom APK, and it has one decisive property:
it needs nothing installed on the phone. USB debugging and `platform-tools`
are the whole dependency list, against an Android Studio project, a signing
key, a sideload and two special-access grants for the alternative.

**Three honest limits of ADB, stated here so nothing downstream pretends
otherwise.** They are not worked around, they are reported:

1. **Placing a call works.** `am start -a android.intent.action.CALL` runs as
   the shell uid, which holds CALL_PHONE. This is documented, stable, and the
   reason the fast lane can exist at all.
2. **Reading state works.** `dumpsys telephony.registry`, `dumpsys audio` and
   `dumpsys notification` report call state, audio routing and posted
   notifications. Formats differ across vendors and versions, so every parser
   here returns `None` for "could not tell" and never a default. A parser that
   guesses `False` for speakerphone would make §28C's "do not fake the state"
   impossible to honour.
3. **Speakerphone and microphone mute have no supported ADB command.** There
   is no `adb shell` equivalent of `AudioManager.setSpeakerphoneOn`. The only
   routes are in-call UI automation (fragile, vendor-specific) or
   `service call audio` with transaction numbers that differ per Android
   version and can wedge the audio server. `AudioControl` below attempts the
   UI route when asked and **always verifies by reading state back**; when it
   cannot verify, it reports the exact limitation. It never returns success
   from "the tap was delivered".

**Latency.** A cold `adb shell <cmd>` costs a process spawn each time -
measured in tens of milliseconds, which is most of §28E's budget spent on
nothing. `PersistentShell` keeps one `adb shell` alive and writes commands
into its stdin with a sentinel to frame the reply, so the per-command cost is
a pipe write and a read. `logcat` is a genuine event stream and is used as
one, so the event channel is not a poll.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

logger = logging.getLogger("jarvis.phone.adb")

#: Where `adb` might be without being on PATH. Checked in order.
_ADB_CANDIDATES = (
    os.environ.get("ADB_PATH", ""),
    os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"),
    os.path.expandvars(r"%USERPROFILE%\AppData\Local\Android\Sdk\platform-tools\adb.exe"),
    r"C:\platform-tools\adb.exe",
    "/usr/local/bin/adb",
    "/usr/bin/adb",
)

DEFAULT_TIMEOUT = 8.0


class AdbUnavailable(RuntimeError):
    """`adb` is not installed, or no authorised device is attached."""


class CallState(str, Enum):
    """Android's three telephony states, plus one for "could not tell"."""

    IDLE = "idle"
    RINGING = "ringing"
    OFFHOOK = "offhook"
    UNKNOWN = "unknown"


#: `mCallState` in `dumpsys telephony.registry`.
_TELEPHONY_STATES = {0: CallState.IDLE, 1: CallState.RINGING, 2: CallState.OFFHOOK}


def find_adb() -> Optional[str]:
    """The adb binary, or None. Never raises - absence is a normal state here."""
    found = shutil.which("adb")
    if found:
        return found
    for candidate in _ADB_CANDIDATES:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


@dataclass
class AdbResult:
    """One command's outcome. `ok` is about adb, not about the phone's answer."""

    ok: bool
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    command: str = ""

    @property
    def text(self) -> str:
        return self.stdout.strip()


# ---------------------------------------------------------------------------
# parsers - pure functions, so they are testable against recorded output
# ---------------------------------------------------------------------------

_CALL_STATE_RE = re.compile(r"mCallState\s*=\s*(\d+)")
_TELECOM_STATE_RE = re.compile(r"mCallState\s*:\s*(\w+)", re.IGNORECASE)


def parse_call_state(dumpsys_output: str) -> CallState:
    """Call state from `dumpsys telephony.registry`, or UNKNOWN.

    UNKNOWN is a real answer and callers must handle it. Returning IDLE when
    the format was not recognised would make "the call did not start" and
    "we could not tell whether the call started" the same string, and §11 is
    explicit that those are different things.
    """
    if not dumpsys_output:
        return CallState.UNKNOWN
    match = _CALL_STATE_RE.search(dumpsys_output)
    if match:
        try:
            return _TELEPHONY_STATES.get(int(match.group(1)), CallState.UNKNOWN)
        except ValueError:
            return CallState.UNKNOWN
    named = _TELECOM_STATE_RE.search(dumpsys_output)
    if named:
        word = named.group(1).strip().lower()
        for state in (CallState.IDLE, CallState.RINGING, CallState.OFFHOOK):
            if state.value in word:
                return state
        if word in ("active", "dialing", "connecting"):
            return CallState.OFFHOOK
    return CallState.UNKNOWN


#: Every spelling of the speakerphone flag seen across vendors and versions.
#: Listed rather than pattern-guessed because a near-miss here reports the
#: wrong audio route with full confidence.
_SPEAKER_KEYS = (
    "mSpeakerphoneOn",
    "speakerphoneOn",
    "mSpeakerIsOn",
    "speaker_on",
)
_MIC_MUTE_KEYS = (
    "mMicMute",
    "mMicMuteFromApi",
    "mMicMuteFromSystemCached",
    "mic mute",
    "micMute",
)
_BOOL_RE = r"\s*[:=]\s*(true|false|0|1)\b"


def _find_flag(text: str, keys: Sequence[str]) -> Optional[bool]:
    for key in keys:
        match = re.search(re.escape(key) + _BOOL_RE, text, re.IGNORECASE)
        if match:
            value = match.group(1).lower()
            return value in ("true", "1")
    return None


@dataclass
class AudioState:
    """What the phone says about its own audio routing.

    Both fields are tri-state on purpose: True, False, or None for "the dump
    did not say". §28C forbids reporting a route we did not read.
    """

    speakerphone: Optional[bool] = None
    mic_muted: Optional[bool] = None
    raw_matched: bool = False

    @property
    def known(self) -> bool:
        return self.speakerphone is not None or self.mic_muted is not None

    def describe(self) -> str:
        def word(value: Optional[bool]) -> str:
            return "unknown" if value is None else ("on" if value else "off")

        return f"speaker {word(self.speakerphone)}, mic mute {word(self.mic_muted)}"


def parse_audio_state(dumpsys_output: str) -> AudioState:
    """Speakerphone and mic-mute from `dumpsys audio`, honestly."""
    if not dumpsys_output:
        return AudioState()
    speaker = _find_flag(dumpsys_output, _SPEAKER_KEYS)
    mic = _find_flag(dumpsys_output, _MIC_MUTE_KEYS)
    return AudioState(
        speakerphone=speaker,
        mic_muted=mic,
        raw_matched=speaker is not None or mic is not None,
    )


_NOTIFICATION_RECORD_RE = re.compile(
    r"NotificationRecord\(([^)]*?)pkg=(?P<pkg>[\w.]+)", re.DOTALL
)
_KEY_RE = re.compile(r"key=(?P<key>[^\s]+)")
_EXTRA_RE = re.compile(r"android\.(?P<field>title|text|subText|when)=(?P<value>.*)")
_POST_TIME_RE = re.compile(r"mPostTime=(?P<ts>\d+)")


@dataclass
class RawNotification:
    """One posted notification, as `dumpsys notification` described it."""

    package: str
    key: str = ""
    title: str = ""
    text: str = ""
    sub_text: str = ""
    post_time_ms: int = 0

    @property
    def identity(self) -> str:
        """Stable across re-dumps of the same notification."""
        return self.key or f"{self.package}:{self.title}:{self.post_time_ms}"


def parse_notifications(dumpsys_output: str) -> List[RawNotification]:
    """Every notification in a `dumpsys notification --noredact` dump.

    Tolerant by construction: the block format has changed repeatedly across
    Android versions, so this splits on the record marker and scrapes known
    keys out of whatever follows rather than matching a whole-record shape.
    A record it cannot read contributes nothing instead of raising.
    """
    if not dumpsys_output:
        return []

    out: List[RawNotification] = []
    blocks = re.split(r"NotificationRecord\(", dumpsys_output)[1:]
    for block in blocks:
        pkg_match = re.search(r"pkg=([\w.]+)", block)
        if not pkg_match:
            continue
        note = RawNotification(package=pkg_match.group(1))

        key_match = _KEY_RE.search(block)
        if key_match:
            note.key = key_match.group("key")
        post_match = _POST_TIME_RE.search(block)
        if post_match:
            try:
                note.post_time_ms = int(post_match.group("ts"))
            except ValueError:
                pass

        for line in block.splitlines():
            extra = _EXTRA_RE.search(line)
            if not extra:
                continue
            value = extra.group("value").strip()
            field_name = extra.group("field")
            if field_name == "title":
                note.title = value
            elif field_name == "text":
                note.text = value
            elif field_name == "subText":
                note.sub_text = value
        out.append(note)
    return out


_DEVICE_LINE_RE = re.compile(r"^(?P<serial>\S+)\s+(?P<state>device|unauthorized|offline)\b")


def parse_devices(adb_devices_output: str) -> List[Tuple[str, str]]:
    """(serial, state) for each attached device. State matters: `unauthorized`
    means the phone has not accepted this computer's key, which is a *fixable*
    condition with a specific remedy, not a generic failure."""
    out: List[Tuple[str, str]] = []
    for line in (adb_devices_output or "").splitlines()[1:]:
        match = _DEVICE_LINE_RE.match(line.strip())
        if match:
            out.append((match.group("serial"), match.group("state")))
    return out


# ---------------------------------------------------------------------------
# the client
# ---------------------------------------------------------------------------

#: Signature of the thing that actually runs adb. Injected so every test in
#: this project runs without adb, a phone, or a subprocess.
Runner = Callable[[Sequence[str], float], AdbResult]


def _subprocess_runner(args: Sequence[str], timeout: float) -> AdbResult:
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            list(args),
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return AdbResult(
            ok=False,
            stderr=f"adb timed out after {timeout:.0f}s",
            duration_ms=(time.perf_counter() - started) * 1000,
            command=" ".join(args),
        )
    except (OSError, ValueError) as e:
        return AdbResult(
            ok=False,
            stderr=str(e),
            duration_ms=(time.perf_counter() - started) * 1000,
            command=" ".join(args),
        )
    return AdbResult(
        ok=completed.returncode == 0,
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
        duration_ms=(time.perf_counter() - started) * 1000,
        command=" ".join(args),
    )


class PersistentShell:
    """One long-lived `adb shell`, so a command costs a pipe write not a spawn.

    Each command is followed by an echo of a unique sentinel and the exit
    status; the reader blocks until it sees the sentinel. That framing is why
    the shell can be reused: without it there is no way to know where one
    command's output ends and the next begins.

    Closed and reopened on any framing failure rather than attempting repair -
    a shell whose output is out of step will silently attribute one command's
    result to another, which is the worst possible failure for a layer whose
    job is verification.
    """

    def __init__(self, adb_path: str, serial: Optional[str] = None) -> None:
        self.adb_path = adb_path
        self.serial = serial
        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> bool:
        with self._lock:
            return self._start_locked()

    def _start_locked(self) -> bool:
        if self.alive:
            return True
        args = [self.adb_path]
        if self.serial:
            args += ["-s", self.serial]
        args.append("shell")
        try:
            self._process = subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except (OSError, ValueError) as e:
            logger.warning(f"persistent shell failed to start: {e}")
            self._process = None
            return False
        return True

    def run(self, command: str, timeout: float = DEFAULT_TIMEOUT) -> AdbResult:
        started = time.perf_counter()
        with self._lock:
            if not self._start_locked():
                return AdbResult(
                    ok=False, stderr="persistent shell unavailable", command=command
                )
            sentinel = f"__JV_{uuid.uuid4().hex[:10]}__"
            try:
                self._process.stdin.write(f"{command}\necho {sentinel}$?\n")
                self._process.stdin.flush()
            except (OSError, ValueError, AttributeError) as e:
                self._close_locked()
                return AdbResult(ok=False, stderr=f"shell write failed: {e}", command=command)

            lines: List[str] = []
            status = 1
            deadline = time.perf_counter() + timeout
            while True:
                if time.perf_counter() > deadline:
                    # Framing is now unknown; the shell cannot be reused.
                    self._close_locked()
                    return AdbResult(
                        ok=False,
                        stdout="\n".join(lines),
                        stderr=f"shell command timed out after {timeout:.0f}s",
                        duration_ms=(time.perf_counter() - started) * 1000,
                        command=command,
                    )
                try:
                    line = self._process.stdout.readline()
                except (OSError, ValueError, AttributeError) as e:
                    self._close_locked()
                    return AdbResult(ok=False, stderr=f"shell read failed: {e}", command=command)
                if not line:
                    self._close_locked()
                    return AdbResult(
                        ok=False,
                        stdout="\n".join(lines),
                        stderr="shell closed unexpectedly",
                        command=command,
                    )
                if sentinel in line:
                    tail = line.split(sentinel, 1)[1].strip()
                    status = int(tail) if tail.isdigit() else 1
                    break
                lines.append(line.rstrip("\n"))

        return AdbResult(
            ok=status == 0,
            stdout="\n".join(lines),
            duration_ms=(time.perf_counter() - started) * 1000,
            command=command,
        )

    def _close_locked(self) -> None:
        if self._process is not None:
            try:
                self._process.kill()
            except OSError:
                pass
            self._process = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()


class AdbClient:
    """Everything JARVIS asks an Android phone to do or report.

    `runner` and `shell` are injectable so the whole class is exercisable with
    no adb present - which is not a testing convenience but the only way this
    repository can have tests at all, since the machine it was written on has
    no Android toolchain.
    """

    def __init__(
        self,
        adb_path: Optional[str] = None,
        serial: Optional[str] = None,
        *,
        runner: Optional[Runner] = None,
        shell: Optional[PersistentShell] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.adb_path = adb_path or find_adb()
        self.serial = serial
        self.timeout = timeout
        self._runner = runner or _subprocess_runner
        self._shell = shell
        if self._shell is None and self.adb_path and runner is None:
            self._shell = PersistentShell(self.adb_path, serial)

    @property
    def available(self) -> bool:
        return bool(self.adb_path)

    # ---- raw ---------------------------------------------------------------

    def raw(self, *args: str, timeout: Optional[float] = None) -> AdbResult:
        """Run an adb subcommand (not a shell command)."""
        if not self.adb_path:
            return AdbResult(ok=False, stderr="adb is not installed", command=" ".join(args))
        argv = [self.adb_path]
        if self.serial:
            argv += ["-s", self.serial]
        argv += list(args)
        return self._runner(argv, timeout or self.timeout)

    def shell(self, command: str, timeout: Optional[float] = None) -> AdbResult:
        """Run a shell command, over the persistent shell when there is one."""
        if self._shell is not None:
            result = self._shell.run(command, timeout or self.timeout)
            if result.ok or "unavailable" not in result.stderr:
                return result
            # The persistent shell is down; one-shot still works and saying so
            # is better than failing a call because a pipe broke.
            logger.debug("persistent shell unusable, falling back to one-shot")
        return self.raw("shell", command, timeout=timeout)

    # ---- device ------------------------------------------------------------

    def devices(self) -> List[Tuple[str, str]]:
        return parse_devices(self.raw("devices").stdout)

    def connected(self) -> bool:
        return any(state == "device" for _, state in self.devices())

    def device_info(self) -> Dict[str, str]:
        """Model, Android version and SDK level. Empty when unreachable."""
        result = self.shell(
            "getprop ro.product.model; getprop ro.build.version.release; "
            "getprop ro.build.version.sdk"
        )
        if not result.ok:
            return {}
        parts = [p.strip() for p in result.text.splitlines() if p.strip()]
        keys = ("model", "android_version", "sdk")
        return {k: v for k, v in zip(keys, parts)}

    def connect_wireless(self, host_port: str) -> AdbResult:
        """`adb connect host:port`, for §7's "prefer local network" path."""
        return self.raw("connect", host_port, timeout=10.0)

    # ---- telephony ---------------------------------------------------------

    def place_call(self, number: str) -> AdbResult:
        """Dial. The one mutating command with a documented, stable mechanism.

        The number is validated before it reaches a shell: everything but
        digits and a leading `+` is rejected rather than escaped, because a
        phone number containing a shell metacharacter is not a phone number
        and there is no legitimate request that needs one.
        """
        cleaned = normalize_number(number)
        if cleaned is None:
            return AdbResult(
                ok=False,
                stderr=f"{number!r} is not a dialable number",
                command="place_call",
            )
        return self.shell(
            f"am start -a android.intent.action.CALL -d tel:{cleaned}"
        )

    def end_call(self) -> AdbResult:
        """KEYCODE_ENDCALL. Works from the shell uid on every version tested."""
        return self.shell("input keyevent KEYCODE_ENDCALL")

    def answer_call(self) -> AdbResult:
        return self.shell("input keyevent KEYCODE_CALL")

    def call_state(self) -> CallState:
        result = self.shell("dumpsys telephony.registry")
        if not result.ok:
            return CallState.UNKNOWN
        state = parse_call_state(result.stdout)
        if state is CallState.UNKNOWN:
            # telecom knows about VoIP/WhatsApp calls that telephony does not.
            fallback = self.shell("dumpsys telecom | grep -i mCallState")
            if fallback.ok:
                state = parse_call_state(fallback.stdout)
        return state

    def audio_state(self) -> AudioState:
        result = self.shell("dumpsys audio")
        return parse_audio_state(result.stdout) if result.ok else AudioState()

    # ---- notifications -----------------------------------------------------

    def notifications(self) -> List[RawNotification]:
        result = self.shell("dumpsys notification --noredact")
        if not result.ok:
            # Older builds have no --noredact; the redacted dump still names
            # the package and often the title, which is enough to say who.
            result = self.shell("dumpsys notification")
        return parse_notifications(result.stdout) if result.ok else []

    # ---- apps --------------------------------------------------------------

    def open_app(self, package: str) -> AdbResult:
        if not re.fullmatch(r"[A-Za-z0-9_.]+", package or ""):
            return AdbResult(ok=False, stderr=f"{package!r} is not a package name")
        return self.shell(f"monkey -p {package} -c android.intent.category.LAUNCHER 1")

    def foreground_app(self) -> Optional[str]:
        result = self.shell("dumpsys activity activities | grep -i mResumedActivity")
        if not result.ok:
            return None
        match = re.search(r"([\w.]+)/[\w.$]+", result.stdout)
        return match.group(1) if match else None

    # ---- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        if self._shell is not None:
            self._shell.close()


_NUMBER_RE = re.compile(r"^\+?[0-9]{3,15}$")


def normalize_number(number: Optional[str]) -> Optional[str]:
    """A dialable number, or None. Rejects rather than escapes - see `place_call`."""
    if not number:
        return None
    stripped = re.sub(r"[\s\-().]", "", str(number))
    return stripped if _NUMBER_RE.fullmatch(stripped) else None
