"""What JARVIS says, and the one rule about when it may say it.

§11 is the most important requirement in the brief and it is a phrasing
problem as much as an engineering one. "Done" is a claim about the world. If
the code has not verified the world, it must not produce that sentence - and
the reliable way to enforce that is to make the sentence unreachable, not to
remember not to type it.

So every function here takes the evidence and derives the wording from it.
There is no `say_done()`. `call_status` cannot produce "the call has started"
without being handed a verified call state, because the branch that returns
that string is behind the check. A caller that wants to overclaim has to lie
to this module first, which is a thing a reviewer can see.

**The register.** Short, direct, "Boss". No apologies, no explanation of what
JARVIS tried unless the trying is the answer ("the first attempt failed, I'm
retrying"). A failure always names the *remedy* where one exists, because
"I couldn't start the call" and "I couldn't start the call - the phone isn't
plugged in" cost the same breath and only one of them is useful.
"""

from __future__ import annotations

from typing import Optional

ADDRESS = "Boss"


def _sentence(text: str) -> str:
    """Capitalise a fragment so it reads as a sentence when appended.

    The remedies and limitations these functions splice in are written as
    lower-case fragments at their source, because they are also rendered in
    logs and in the HUD where a leading capital would look wrong. Fixing the
    case here keeps one copy of each string.
    """
    text = (text or "").strip()
    if not text:
        return ""
    return text[0].upper() + text[1:]


# ---------------------------------------------------------------------------
# calls
# ---------------------------------------------------------------------------


def calling(name: str) -> str:
    """In progress. Said before the call is verified, and says so by tense."""
    return f"{ADDRESS}, calling {name} now."


def call_started(name: str) -> str:
    """Only reachable with a verified OUTGOING/RINGING state."""
    return f"{ADDRESS}, the call to {name} has started."


def call_connected(name: str, *, speaker: bool = False, muted: bool = False) -> str:
    """§28H's success line. Mentions speaker and mute only when verified."""
    extras = []
    if speaker:
        extras.append("speaker is on")
    if muted:
        extras.append("microphone is muted")
    if not extras:
        return f"{ADDRESS}, {name} is on the call."
    return f"{ADDRESS}, {name} is on the call. {' and '.join(extras).capitalize()}."


def call_partially_configured(
    name: str, *, speaker_ok: bool, mute_ok: bool, limitation: str
) -> str:
    """Connected, but the audio configuration did not fully take.

    §28H asks for exactly this sentence and it is the one most likely to be
    quietly skipped, because the call *did* connect and saying so feels like
    enough. It is not: the user is about to speak into a microphone they
    believe is muted.
    """
    missing = []
    if not speaker_ok:
        missing.append("turn on the speaker")
    if not mute_ok:
        missing.append("mute the microphone")
    what = " or ".join(missing) if missing else "configure the call audio"
    tail = f" {_sentence(limitation)}" if limitation else ""
    return f"{ADDRESS}, {name} is connected, but I couldn't {what}.{tail}"


def call_failed(name: Optional[str], detail: str) -> str:
    who = f" to {name}" if name else ""
    return f"{ADDRESS}, I couldn't start the call{who}. {_sentence(detail)}"


def call_unverified(name: str) -> str:
    """The dial went out and the phone will not say whether it took.

    This is the sentence that stops the whole system being a liar on devices
    whose telephony state is not readable. It is deliberately not optimistic.
    """
    return (
        f"{ADDRESS}, I sent the call to {name}, but this phone won't report its "
        "call state, so I can't confirm it actually started."
    )


# ---------------------------------------------------------------------------
# bridge and permissions
# ---------------------------------------------------------------------------


def bridge_offline(remedy: str = "") -> str:
    base = f"{ADDRESS}, I understood the command, but the phone bridge is offline."
    return f"{base} {_sentence(remedy)}" if remedy else base


def permission_blocked(what: str) -> str:
    return f"{ADDRESS}, the phone is connected, but {what} permission is disabled."


def unavailable(what: str) -> str:
    return (
        f"{ADDRESS}, I understood the request, but the phone currently cannot {what}."
    )


def retrying(attempt: int = 2) -> str:
    ordinal = {1: "first", 2: "second", 3: "third"}.get(attempt - 1, "last")
    return f"{ADDRESS}, the {ordinal} attempt failed. I'm retrying through the phone bridge."


def timed_out(what: str, seconds: float) -> str:
    return f"{ADDRESS}, {what} didn't respond within {seconds:.0f} seconds."


# ---------------------------------------------------------------------------
# entity resolution
# ---------------------------------------------------------------------------


def which_one(names) -> str:
    """§28A: the shortest question that distinguishes them. No preamble."""
    names = [n for n in names if n]
    if len(names) >= 2:
        return f"{' or '.join(names[:3])}?"
    return f"{ADDRESS}, who do you mean?"


def who_to(action: str = "call") -> str:
    return f"{ADDRESS}, who should I {action}?"


def nobody_recent(action: str = "call") -> str:
    return (
        f"{ADDRESS}, I don't have anyone recent to {action}. Who do you mean?"
    )


# ---------------------------------------------------------------------------
# notifications (§32)
# ---------------------------------------------------------------------------


def notification_line(note, burst: int = 1) -> str:
    """One sentence for one notification, or for a burst from one person."""
    from ..notifications.parser import Category

    app = {
        "whatsapp": "WhatsApp",
        "telegram": "Telegram",
        "sms": "a text",
        "email": "an email",
        "phone": "phone",
    }.get(note.app, note.app)

    who = note.sender or note.conversation or "someone"

    if note.category is Category.INCOMING_CALL:
        return f"{ADDRESS}, {who} is calling."
    if note.category is Category.MISSED_CALL:
        return f"{ADDRESS}, you missed a call from {who}."
    if note.category is Category.ONGOING_CALL:
        return f"{ADDRESS}, there's a call in progress."

    if note.is_group and note.conversation:
        where = f" in {note.conversation}"
    else:
        where = ""

    if burst > 1:
        return f"{ADDRESS}, {who} sent you {burst} {app} messages{where}."

    if note.category is Category.MEDIA:
        return f"{ADDRESS}, {who} sent you something on {app}{where}."

    if app in ("a text", "an email"):
        return f"{ADDRESS}, {who} sent you {app}{where}."
    return f"{ADDRESS}, {who} sent you a {app} message{where}."


def offer_to_read(note) -> str:
    who = note.sender or note.conversation or "they"
    return f"{ADDRESS}, {who} sent an important message. Do you want me to read it?"


# ---------------------------------------------------------------------------
# generic
# ---------------------------------------------------------------------------


def complete() -> str:
    return f"{ADDRESS}, task complete."


def diagnostics_line(report) -> str:
    """§29: name the first broken link and its remedy, not the whole chain."""
    if report.healthy and not report.remedy:
        model = report.device.get("model") if report.device else None
        return f"{ADDRESS}, the phone is connected{f' ({model})' if model else ''}."
    if not report.adb_present:
        return f"{ADDRESS}, I can't reach any phone - adb isn't installed. {report.remedy}"
    if not report.device_attached:
        return f"{ADDRESS}, no phone is attached. {report.remedy}"
    if not report.device_authorized:
        return f"{ADDRESS}, the phone is attached but hasn't authorised this computer. {report.remedy}"
    if not report.shell_responsive:
        return f"{ADDRESS}, the phone is attached but not responding. {report.remedy}"
    return f"{ADDRESS}, the phone is connected, but {report.remedy}"
