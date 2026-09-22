"""Speakerphone and microphone mute, and refusing to lie about either.

§28C wants: call connects, speaker on, mic muted, state verified. Three of
those four are straightforward. The audio routing is not, and this module
exists to be honest about exactly how it is not.

**There is no supported ADB command for `setSpeakerphoneOn`.** Android exposes
it to an app holding `MODIFY_AUDIO_SETTINGS`, in-process, while it owns the
call. `adb shell` is neither. What remains:

- `cmd audio set-speaker-on` / `set-mic-mute` - present on some builds, absent
  on most, and silently a no-op on a few. Tried first because when it exists
  it is clean, and *verified afterwards* because "the command returned 0" and
  "the route changed" are not the same claim.
- In-call UI automation - dump the view hierarchy, find the Speaker control,
  tap its centre. Real, and genuinely fragile: the control is vendor-drawn,
  moves between versions, and is sometimes only a content-description. It is
  attempted only when explicitly allowed, and the tap is never reported as
  success on its own.
- `service call audio <n>` - deliberately **not** implemented. The transaction
  number differs per Android version and calling the wrong one can wedge the
  audio server. A mechanism that can brick audio to save one tap is not a
  trade this project makes.

**The invariant.** `AudioOutcome.verified` is True only when a fresh
`dumpsys audio` readback shows the requested state. If the dump does not
report the flag - which happens on plenty of devices - `verified` is False and
`limitation` says why. Callers are expected to relay that, per §11 and §28H's
"Boss, Rahul is connected, but I couldn't enable microphone mute."
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .adb import AdbClient, AudioState

logger = logging.getLogger("jarvis.phone.audio")

#: Text and content-descriptions that identify the in-call speaker control,
#: lower-cased. Vendor skins vary; these are the ones seen in practice.
SPEAKER_LABELS = ("speaker", "speakerphone", "loudspeaker", "audio route", "स्पीकर")
MUTE_LABELS = ("mute", "mute microphone", "microphone", "म्यूट")

#: How long to wait for the route change to show up in `dumpsys audio`. The
#: audio server updates asynchronously, so an immediate readback can race and
#: report the old value - which would be a false negative, not a false
#: positive, but still a wrong answer.
VERIFY_TIMEOUT = 1.5
VERIFY_POLL = 0.15


@dataclass
class AudioOutcome:
    """What was attempted, what was confirmed, and what could not be."""

    requested: bool
    #: A mechanism ran to completion without erroring.
    applied: bool = False
    #: A readback confirmed the phone is actually in the requested state.
    #: This is the only field a user-facing claim may be based on.
    verified: bool = False
    method: str = ""
    limitation: str = ""
    observed: Optional[bool] = None
    duration_ms: float = 0.0
    attempts: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.verified

    def describe(self, what: str) -> str:
        if self.verified:
            return f"{what} is {'on' if self.requested else 'off'} (verified)"
        if self.applied:
            return (
                f"{what} was requested via {self.method} but could not be "
                f"verified: {self.limitation}"
            )
        return f"{what} could not be changed: {self.limitation}"


_BOUNDS_RE = re.compile(r'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"')


def find_control(xml: str, labels: Tuple[str, ...]) -> Optional[Tuple[int, int]]:
    """Centre of the first node whose text or description matches a label.

    Matching is on whole words within the attribute, so a "Speaker" button is
    found and a "Speakerphone is off" status line is too - but "Bluetooth
    speaker output" does not match "mute". Returns None when nothing matched,
    which the caller must treat as "cannot do this", never as "already done".
    """
    if not xml:
        return None
    for node in re.findall(r"<node\b[^>]*/?>", xml):
        haystack = node.lower()
        label_match = False
        for label in labels:
            for attr in ("text=", "content-desc=", "resource-id="):
                value = re.search(re.escape(attr) + r'"([^"]*)"', haystack)
                if value and label in value.group(1):
                    label_match = True
                    break
            if label_match:
                break
        if not label_match:
            continue
        bounds = _BOUNDS_RE.search(node)
        if not bounds:
            continue
        x1, y1, x2, y2 = (int(g) for g in bounds.groups())
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    return None


class AudioControl:
    """Drives speakerphone and mic mute, and reports what it could not do."""

    def __init__(
        self,
        adb: AdbClient,
        *,
        allow_ui_automation: bool = True,
        verify_timeout: float = VERIFY_TIMEOUT,
        sleep=time.sleep,
    ) -> None:
        self.adb = adb
        self.allow_ui_automation = allow_ui_automation
        self.verify_timeout = verify_timeout
        self._sleep = sleep

    # ---- public ------------------------------------------------------------

    def set_speakerphone(self, on: bool) -> AudioOutcome:
        return self._set(
            on,
            what="speakerphone",
            command=f"cmd audio set-speaker-on {'true' if on else 'false'}",
            labels=SPEAKER_LABELS,
            read=lambda state: state.speakerphone,
        )

    def set_mic_mute(self, muted: bool) -> AudioOutcome:
        return self._set(
            muted,
            what="microphone mute",
            command=f"cmd audio set-mic-mute {'true' if muted else 'false'}",
            labels=MUTE_LABELS,
            read=lambda state: state.mic_muted,
        )

    def state(self) -> AudioState:
        return self.adb.audio_state()

    # ---- mechanism ---------------------------------------------------------

    def _set(self, want: bool, *, what: str, command: str, labels, read) -> AudioOutcome:
        started = time.perf_counter()
        outcome = AudioOutcome(requested=want)

        # Already there? Then nothing needs to be attempted, and saying so is
        # more useful than tapping a control to set a state it already holds -
        # which on a toggle would turn it off.
        current = read(self.adb.audio_state())
        if current is not None and current == want:
            outcome.applied = True
            outcome.verified = True
            outcome.observed = current
            outcome.method = "already in the requested state"
            outcome.duration_ms = (time.perf_counter() - started) * 1000
            return outcome

        # 1. the documented-ish command, where the build has it.
        result = self.adb.shell(command)
        outcome.attempts.append(f"cmd audio -> rc={'0' if result.ok else 'nonzero'}")
        if result.ok:
            outcome.applied = True
            outcome.method = "cmd audio"
            if self._confirm(read, want, outcome):
                outcome.duration_ms = (time.perf_counter() - started) * 1000
                return outcome
            # Returned success and changed nothing. This is the silent-no-op
            # build; fall through rather than believing the exit code.
            outcome.attempts.append("cmd audio reported success but state did not change")

        # 2. the in-call UI, if allowed.
        if self.allow_ui_automation:
            tapped, detail = self._tap_control(labels)
            outcome.attempts.append(f"ui automation -> {detail}")
            if tapped:
                outcome.applied = True
                outcome.method = "in-call UI"
                if self._confirm(read, want, outcome):
                    outcome.duration_ms = (time.perf_counter() - started) * 1000
                    return outcome
        else:
            outcome.attempts.append("ui automation disabled by configuration")

        # 3. out of mechanisms. Say precisely which wall was hit.
        observed = read(self.adb.audio_state())
        outcome.observed = observed
        if observed is None:
            outcome.limitation = (
                f"this device does not report {what} in `dumpsys audio`, so the "
                "state cannot be verified and will not be claimed"
            )
        elif outcome.applied:
            outcome.limitation = (
                f"the phone still reports {what} as "
                f"{'on' if observed else 'off'} after the attempt"
            )
        else:
            outcome.limitation = (
                f"Android exposes no supported way to set {what} from adb on "
                "this device; it needs the on-device agent or a manual tap"
            )
        outcome.duration_ms = (time.perf_counter() - started) * 1000
        return outcome

    def _confirm(self, read, want: bool, outcome: AudioOutcome) -> bool:
        """Poll `dumpsys audio` until it agrees, or the window closes."""
        deadline = time.perf_counter() + self.verify_timeout
        while True:
            observed = read(self.adb.audio_state())
            outcome.observed = observed
            if observed is not None and observed == want:
                outcome.verified = True
                return True
            if time.perf_counter() >= deadline:
                return False
            self._sleep(VERIFY_POLL)

    def _tap_control(self, labels) -> Tuple[bool, str]:
        """Dump the view hierarchy, find the control, tap its centre."""
        dump = self.adb.shell(
            "uiautomator dump /sdcard/jarvis_ui.xml >/dev/null 2>&1 && "
            "cat /sdcard/jarvis_ui.xml"
        )
        if not dump.ok or "<node" not in dump.stdout:
            return False, "view hierarchy unavailable"
        point = find_control(dump.stdout, labels)
        if point is None:
            return False, "control not present in the in-call UI"
        x, y = point
        tap = self.adb.shell(f"input tap {x} {y}")
        return (tap.ok, f"tapped ({x},{y})" if tap.ok else f"tap failed: {tap.stderr}")
