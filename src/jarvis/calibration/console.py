"""Terminal presentation for calibration.

This is the first-run experience. It reads as a system coming online and
reporting what it has learned, with every fact reviewable before it is kept.
"""

from __future__ import annotations

import sys
import time
from typing import List, Optional

from .engine import CalibrationAborted
from .profile import (
    CalibrationFinding,
    FindingSource,
    Sensitivity,
    UserProfile,
)
from .stages import CalibrationStage

WIDTH = 74

DIM = "\033[2m"
BOLD = "\033[1m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"
GREEN = "\033[32m"
RESET = "\033[0m"


#: Box-drawing glyphs, with ASCII fallbacks for consoles stuck on a legacy
#: codepage. Windows terminals commonly default to cp1252, where printing the
#: unicode set raises UnicodeEncodeError.
GLYPHS_UNICODE = {
    "tl": "┌", "tr": "┐", "bl": "└", "br": "┘",
    "h": "─", "v": "│", "dot": "·", "warn": "⚠",
}
GLYPHS_ASCII = {
    "tl": "+", "tr": "+", "bl": "+", "br": "+",
    "h": "-", "v": "|", "dot": ".", "warn": "!",
}


def supports_color() -> bool:
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def supports_unicode() -> bool:
    """Whether the current stdout encoding can render box drawing."""
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        "".join(GLYPHS_UNICODE.values()).encode(encoding)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def enable_utf8_output() -> None:
    """Ask stdout for UTF-8 so box drawing survives a legacy codepage."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


class Style:
    """Colour helpers that degrade to plain text when piped."""

    def __init__(self, enabled: Optional[bool] = None, unicode: Optional[bool] = None):
        self.enabled = supports_color() if enabled is None else enabled
        self.g = GLYPHS_UNICODE if (
            supports_unicode() if unicode is None else unicode
        ) else GLYPHS_ASCII

    def _wrap(self, text: str, code: str) -> str:
        return f"{code}{text}{RESET}" if self.enabled else text

    def dim(self, t: str) -> str:
        return self._wrap(t, DIM)

    def bold(self, t: str) -> str:
        return self._wrap(t, BOLD)

    def cyan(self, t: str) -> str:
        return self._wrap(t, CYAN)

    def warn(self, t: str) -> str:
        return self._wrap(t, YELLOW)

    def alert(self, t: str) -> str:
        return self._wrap(t, RED)

    def ok(self, t: str) -> str:
        return self._wrap(t, GREEN)


def wrap(text: str, width: int, indent: str = "") -> List[str]:
    """Wrap text to width, indenting every line including the first."""
    words = str(text).split()
    if not words:
        return []

    lines: List[str] = []
    current = indent + words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if len(candidate) > width:
            lines.append(current)
            current = indent + word
        else:
            current = candidate
    lines.append(current)
    return lines


class ConsoleReviewer:
    """Interactive reviewer driving calibration from the terminal."""

    def __init__(self, style: Optional[Style] = None, animate: bool = True):
        self.s = style or Style()
        self.animate = animate and supports_color()
        self._accept_rest_of_stage = False

    # ---- chrome ------------------------------------------------------------

    def _pause(self, seconds: float) -> None:
        if self.animate:
            time.sleep(seconds)

    def banner(self, profile_exists: bool) -> None:
        s, g = self.s, self.s.g
        inner = WIDTH - 4
        print()
        print(s.cyan("  " + g["tl"] + g["h"] * inner + g["tr"]))
        title = (
            "J A R V I S"
            if not profile_exists
            else f"J A R V I S  {g['dot']}  recalibration"
        )
        print(s.cyan("  " + g["v"]) + s.bold(title.center(inner)) + s.cyan(g["v"]))
        subtitle = (
            "initial calibration" if not profile_exists else "updating your profile"
        )
        print(s.cyan("  " + g["v"]) + s.dim(subtitle.center(inner)) + s.cyan(g["v"]))
        print(s.cyan("  " + g["bl"] + g["h"] * inner + g["br"]))
        print()

        for line in [
            "I am going to learn how you work so I can be useful rather than generic.",
            "Everything I find is shown to you first. Nothing is stored until you accept it.",
        ]:
            for out in wrap(line, WIDTH - 4, "  "):
                print(s.dim(out))
            self._pause(0.15)
        print()
        print(s.dim("  " + s.g["dot"] * (WIDTH - 4)))
        print()

    def open_stage(self, stage: CalibrationStage, index: int, total: int) -> None:
        s = self.s
        self._accept_rest_of_stage = False
        marker = s.cyan(f"[{index}/{total}]")
        print(f"  {marker} {s.bold(stage.title.upper())}")
        for line in wrap(stage.purpose, WIDTH - 6, "      "):
            print(s.dim(line))
        print()
        self._pause(0.2)

    def close_stage(
        self, stage: CalibrationStage, findings: List[CalibrationFinding]
    ) -> None:
        kept = sum(1 for f in findings if f.is_committed)
        dot = self.s.g["dot"]
        print(self.s.dim(f"      {stage.title} set {dot} {kept}/{len(findings)} kept"))
        print()
        self._pause(0.15)

    # ---- review loop -------------------------------------------------------

    def review(
        self, stage: CalibrationStage, findings: List[CalibrationFinding]
    ) -> List[CalibrationFinding]:
        for finding in findings:
            if self._accept_rest_of_stage:
                finding.accept()
                continue
            self._review_one(finding)
        return findings

    def _review_one(self, finding: CalibrationFinding) -> None:
        s = self.s
        self._show_finding(finding)

        while True:
            choice = self._prompt(
                "      [enter] keep   [m] change   [r] skip   [A] keep all   [q] quit  > "
            ).strip()

            # Capital A is deliberately distinct from lowercase a: one accepts
            # this finding, the other accepts everything left in the stage.
            if choice == "A":
                finding.accept()
                self._accept_rest_of_stage = True
                print(s.ok("      keeping the rest of this section"))
                break
            if choice in ("", "a"):
                finding.accept()
                print(s.ok(f"      kept: {finding.render_value()}"))
                break
            if choice.lower() == "r":
                finding.reject()
                print(s.dim("      skipped - not stored"))
                break
            if choice.lower() == "m":
                new_value = self._ask_new_value(finding)
                if new_value is not None:
                    finding.modify(new_value)
                    print(s.ok(f"      changed to: {finding.render_value()}"))
                    break
                continue
            if choice.lower() == "q":
                raise CalibrationAborted()

            print(s.dim("      (unrecognized - press enter to keep it)"))
        print()

    def _show_finding(self, finding: CalibrationFinding) -> None:
        s = self.s

        tag = ""
        if finding.sensitivity == Sensitivity.SENSITIVE:
            tag = s.alert(f"  {s.g['warn']} sensitive")
        elif finding.sensitivity == Sensitivity.PERSONAL:
            tag = s.warn(f"  {s.g['dot']} personal")

        origin = s.dim(
            "detected" if finding.source == FindingSource.DETECTED else "your choice"
        )

        print(f"      {s.bold(finding.label)}{tag}   {origin}")

        value = finding.render_value()
        if isinstance(finding.value, (list, tuple)) and len(finding.value) > 4:
            shown = ", ".join(str(v) for v in list(finding.value)[:4])
            value = f"{shown}  (+{len(finding.value) - 4} more)"
        for line in wrap(value, WIDTH - 10, "        "):
            print(s.cyan(line))

        if finding.detail:
            for line in wrap(finding.detail, WIDTH - 10, "        "):
                print(s.dim(line))

        if finding.choices:
            options = "  |  ".join(finding.choices)
            for line in wrap(f"options: {options}", WIDTH - 10, "        "):
                print(s.dim(line))

    def _ask_new_value(self, finding: CalibrationFinding):
        """Read a replacement value, typed to match the original."""
        s = self.s

        if finding.choices:
            print()
            for i, option in enumerate(finding.choices, start=1):
                print(s.dim(f"        {i}) {option}"))
            raw = self._prompt("      pick a number, or type your own > ").strip()
            if not raw:
                return None
            if raw.isdigit() and 1 <= int(raw) <= len(finding.choices):
                return finding.choices[int(raw) - 1]
            return raw

        if isinstance(finding.value, bool):
            raw = self._prompt("      yes or no > ").strip().lower()
            if raw in ("y", "yes", "true"):
                return True
            if raw in ("n", "no", "false"):
                return False
            return None

        if isinstance(finding.value, int):
            raw = self._prompt("      new number > ").strip()
            try:
                return int(raw)
            except ValueError:
                print(s.dim("      (not a number)"))
                return None

        if isinstance(finding.value, list):
            print(s.dim("      comma separated; blank line keeps it empty"))
            raw = self._prompt("      new list > ").strip()
            return [item.strip() for item in raw.split(",") if item.strip()]

        raw = self._prompt("      new value > ").strip()
        return raw

    @staticmethod
    def _prompt(message: str) -> str:
        try:
            return input(message)
        except EOFError:
            raise CalibrationAborted()
        except KeyboardInterrupt:
            print()
            raise CalibrationAborted()

    # ---- closing -----------------------------------------------------------

    def summary(self, profile: UserProfile, result) -> None:
        s = self.s
        print(s.dim("  " + s.g["dot"] * (WIDTH - 4)))
        print()
        if result.aborted:
            print(s.warn("  Calibration cancelled. Nothing was saved."))
            print(s.dim("  Run 'jarvis calibrate' when you want to try again."))
            print()
            return

        print(f"  {s.bold('Calibration complete.')}  {s.dim(f'profile v{profile.version}')}")
        print()
        dot = s.g["dot"]
        print(
            s.dim(
                f"      {result.accepted} kept {dot} {result.modified} changed {dot} "
                f"{result.rejected} skipped"
            )
        )
        if profile.baseline:
            for line in wrap(profile.baseline.summary(), WIDTH - 10, "      "):
                print(s.dim(line))
        print()
        print(s.dim("      jarvis show-profile     see everything I know"))
        print(s.dim("      jarvis update-profile   change one thing"))
        print(s.dim("      jarvis recalibrate      redo a section"))
        print()


def render_profile(profile: UserProfile, style: Optional[Style] = None) -> None:
    """Print the stored profile for `jarvis show-profile`."""
    s = style or Style()

    print()
    print(f"  {s.bold('JARVIS profile')}  {s.dim(f'v{profile.version}')}")
    print(
        s.dim(
            f"  created {profile.created_at:%Y-%m-%d %H:%M} {s.g['dot']} "
            f"updated {profile.updated_at:%Y-%m-%d %H:%M}"
        )
    )
    if not profile.calibrated:
        print(s.warn("  incomplete - run 'jarvis calibrate'"))
    print()

    if profile.baseline:
        print(f"  {s.bold('system')}")
        for line in wrap(profile.baseline.summary(), WIDTH - 8, "      "):
            print(s.dim(line))
        print()

    for name, section in profile.sections.items():
        print(f"  {s.bold(name)}")
        if not section.values:
            print(s.dim("      (nothing kept)"))
        for key, value in section.values.items():
            if isinstance(value, list):
                shown = ", ".join(str(v) for v in value[:5])
                if len(value) > 5:
                    shown += f"  (+{len(value) - 5} more)"
                value = shown or "(none)"
            elif isinstance(value, bool):
                value = "yes" if value else "no"
            for line in wrap(f"{key}: {value}", WIDTH - 8, "      "):
                print(line)
        if section.rejected_keys:
            print(s.dim(f"      skipped: {', '.join(section.rejected_keys)}"))
        print()
