"""Post-action verification.

A tool returning success is a claim, not proof. Where a claim is cheaply
checkable against the real world, this checks it: the file it says it wrote
should exist, the window it says it opened should be present.

`UNVERIFIABLE` is a deliberate outcome and is never reported as success. If we
cannot confirm something, we say so instead of assuming.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

from ..tools.base import ToolResult

logger = logging.getLogger("jarvis.verification")


class VerificationOutcome(str, Enum):
    CONFIRMED = "confirmed"
    CONTRADICTED = "contradicted"
    UNVERIFIABLE = "unverifiable"


@dataclass
class Verification:
    outcome: VerificationOutcome
    detail: str

    @property
    def confirmed(self) -> bool:
        return self.outcome == VerificationOutcome.CONFIRMED

    @property
    def contradicted(self) -> bool:
        return self.outcome == VerificationOutcome.CONTRADICTED


class Verifier:
    """Checks that the world matches what a tool claimed."""

    def __init__(self) -> None:
        self.logger = logger

    def verify(
        self, tool: str, args: Dict[str, Any], result: ToolResult
    ) -> Verification:
        """Confirm a successful result against observable state."""
        if not result.ok:
            return Verification(
                VerificationOutcome.CONTRADICTED,
                f"tool reported {result.status.value}",
            )

        checker = getattr(self, f"_verify_{tool}", None)
        if checker is None:
            return Verification(
                VerificationOutcome.UNVERIFIABLE,
                f"no independent check exists for {tool}",
            )

        try:
            return checker(args, result)
        except Exception as e:
            self.logger.debug(f"verification of {tool} errored: {e}")
            return Verification(
                VerificationOutcome.UNVERIFIABLE, f"check failed to run: {e}"
            )

    # ---- files -------------------------------------------------------------

    def _verify_create_file(self, args, result) -> Verification:
        path = Path(result.output["path"])
        if not path.is_file():
            return Verification(
                VerificationOutcome.CONTRADICTED, f"{path} does not exist"
            )

        expected = str(args.get("content", ""))
        actual = path.read_text(encoding="utf-8", errors="replace")
        if actual != expected:
            return Verification(
                VerificationOutcome.CONTRADICTED,
                f"{path.name} exists but its contents differ",
            )
        return Verification(
            VerificationOutcome.CONFIRMED, f"{path.name} exists with expected contents"
        )

    def _verify_delete_file(self, args, result) -> Verification:
        path = Path(result.output["path"])
        if path.exists():
            return Verification(
                VerificationOutcome.CONTRADICTED, f"{path} still exists"
            )
        return Verification(VerificationOutcome.CONFIRMED, f"{path.name} is gone")

    def _verify_copy_file(self, args, result) -> Verification:
        destination = Path(result.output["destination"])
        if not destination.exists():
            return Verification(
                VerificationOutcome.CONTRADICTED, f"{destination} was not created"
            )
        return Verification(
            VerificationOutcome.CONFIRMED, f"{destination.name} exists"
        )

    def _verify_move_file(self, args, result) -> Verification:
        source = Path(result.output["source"])
        destination = Path(result.output["destination"])
        if source.exists():
            return Verification(
                VerificationOutcome.CONTRADICTED, f"{source} is still there"
            )
        if not destination.exists():
            return Verification(
                VerificationOutcome.CONTRADICTED, f"{destination} is missing"
            )
        return Verification(
            VerificationOutcome.CONFIRMED, f"moved to {destination.name}"
        )

    def _verify_read_file(self, args, result) -> Verification:
        path = Path(str(args["path"])).expanduser()
        if not path.is_file():
            return Verification(
                VerificationOutcome.CONTRADICTED, f"{path} is not readable"
            )
        return Verification(VerificationOutcome.CONFIRMED, f"read {path.name}")

    # ---- computer ----------------------------------------------------------

    def _verify_open_application(self, args, result) -> Verification:
        from ..tools.computer.windows import list_window_titles

        name = str(args.get("name", "")).strip().lower()
        titles = [t.lower() for t in list_window_titles()]

        if any(name in title for title in titles):
            return Verification(
                VerificationOutcome.CONFIRMED, f"a window matching {name!r} is open"
            )

        # Many apps have window titles unrelated to their name (calc.exe shows
        # "Calculator", chrome shows the page title), so absence is not proof.
        return Verification(
            VerificationOutcome.UNVERIFIABLE,
            f"launched, but no window title contains {name!r}",
        )

    def _verify_focus_window(self, args, result) -> Verification:
        from ..tools.computer.windows import active_window_title

        needle = str(args.get("title", "")).strip().lower()
        active = (active_window_title() or "").lower()

        if needle and needle in active:
            return Verification(
                VerificationOutcome.CONFIRMED, f"{active!r} is in front"
            )
        return Verification(
            VerificationOutcome.CONTRADICTED,
            f"expected {needle!r} in front but found {active!r}",
        )

    def _verify_screenshot(self, args, result) -> Verification:
        path = Path(result.output["path"])
        if not path.is_file() or path.stat().st_size == 0:
            return Verification(
                VerificationOutcome.CONTRADICTED, "screenshot file is missing or empty"
            )
        return Verification(
            VerificationOutcome.CONFIRMED,
            f"{path.name} written ({path.stat().st_size} bytes)",
        )

    def _verify_clipboard(self, args, result) -> Verification:
        if str(args.get("action")) != "write":
            return Verification(
                VerificationOutcome.UNVERIFIABLE, "reads are self-evident"
            )
        import pyperclip

        if pyperclip.paste() == str(args.get("text", "")):
            return Verification(
                VerificationOutcome.CONFIRMED, "clipboard holds the expected text"
            )
        return Verification(
            VerificationOutcome.CONTRADICTED, "clipboard does not match"
        )

    def _verify_close_application(self, args, result) -> Verification:
        import psutil

        name = str(args.get("name", "")).strip().lower()
        target = name if name.endswith(".exe") else f"{name}.exe"
        still_running = [
            p.info["pid"]
            for p in psutil.process_iter(["name", "pid"])
            if (p.info.get("name") or "").lower() == target
        ]
        if still_running:
            return Verification(
                VerificationOutcome.CONTRADICTED,
                f"{len(still_running)} '{name}' process(es) still running",
            )
        return Verification(VerificationOutcome.CONFIRMED, f"no '{name}' processes left")

    # ---- terminal ----------------------------------------------------------

    def _verify_run_powershell(self, args, result) -> Verification:
        code = result.output.get("exit_code")
        if code == 0:
            return Verification(VerificationOutcome.CONFIRMED, "exit code 0")
        return Verification(
            VerificationOutcome.CONTRADICTED, f"exit code {code}"
        )

    # ---- browser -----------------------------------------------------------

    def _verify_browser_navigate(self, args, result) -> Verification:
        from urllib.parse import urlparse

        requested = str(args.get("url", ""))
        landed = str(result.output.get("url", ""))

        wanted_host = urlparse(
            requested if "://" in requested else f"https://{requested}"
        ).netloc.lower().removeprefix("www.")
        actual_host = urlparse(landed).netloc.lower().removeprefix("www.")

        if wanted_host and wanted_host == actual_host:
            return Verification(VerificationOutcome.CONFIRMED, f"on {actual_host}")
        return Verification(
            VerificationOutcome.UNVERIFIABLE,
            f"asked for {wanted_host!r}, landed on {actual_host!r} (redirect?)",
        )

    def _verify_browser_download(self, args, result) -> Verification:
        path = Path(result.output["path"])
        if not path.is_file():
            return Verification(
                VerificationOutcome.CONTRADICTED, f"{path} is not on disk"
            )
        if path.stat().st_size == 0:
            return Verification(
                VerificationOutcome.CONTRADICTED, f"{path.name} is empty"
            )
        return Verification(
            VerificationOutcome.CONFIRMED,
            f"{path.name} on disk ({path.stat().st_size} bytes)",
        )
