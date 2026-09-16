"""Post-action verification: a tool claiming success is a claim, not proof.

The contract this file exists to defend is narrow and important. A tool that
says it wrote a file, but did not, must come back CONTRADICTED. And where no
independent check exists, the answer is UNVERIFIABLE - which must never be
readable as success.
"""

import pytest

from jarvis.tools.base import ExecutionStatus, ToolResult
from jarvis.verification.verifier import (
    Verification,
    VerificationOutcome,
    Verifier,
)


@pytest.fixture
def verifier():
    return Verifier()


def _ok(tool, output=None, observation=None) -> ToolResult:
    return ToolResult.success(tool, output=output, observation=observation)


# --------------------------------------------------------------------------
# The outcome type itself
# --------------------------------------------------------------------------


def test_unverifiable_is_not_success():
    """The whole point of the third outcome: absence of proof is not proof."""
    unverifiable = Verification(VerificationOutcome.UNVERIFIABLE, "no check exists")

    assert unverifiable.confirmed is False
    assert unverifiable.contradicted is False


def test_confirmed_and_contradicted_are_mutually_exclusive():
    confirmed = Verification(VerificationOutcome.CONFIRMED, "checked")
    contradicted = Verification(VerificationOutcome.CONTRADICTED, "wrong")

    assert (confirmed.confirmed, confirmed.contradicted) == (True, False)
    assert (contradicted.confirmed, contradicted.contradicted) == (False, True)


# --------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------


def test_a_failed_tool_is_contradicted_without_further_checking(verifier):
    result = ToolResult.failure("create_file", "disk full")

    verification = verifier.verify("create_file", {}, result)

    assert verification.outcome is VerificationOutcome.CONTRADICTED
    assert "failed" in verification.detail


@pytest.mark.parametrize(
    "status",
    [
        ExecutionStatus.TIMEOUT,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.DENIED,
        ExecutionStatus.BLOCKED,
    ],
)
def test_every_non_success_status_is_contradicted(verifier, status):
    result = ToolResult.failure("create_file", "nope", status=status)

    verification = verifier.verify("create_file", {}, result)

    assert verification.outcome is VerificationOutcome.CONTRADICTED
    assert status.value in verification.detail


def test_a_tool_with_no_checker_is_unverifiable_not_confirmed(verifier):
    verification = verifier.verify("summarize", {}, _ok("summarize"))

    assert verification.outcome is VerificationOutcome.UNVERIFIABLE
    assert "summarize" in verification.detail


def test_a_checker_that_explodes_degrades_to_unverifiable(verifier):
    # output is missing the "path" key the create_file checker reaches for.
    verification = verifier.verify("create_file", {}, _ok("create_file", output={}))

    assert verification.outcome is VerificationOutcome.UNVERIFIABLE
    assert "check failed to run" in verification.detail


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


def test_create_file_confirms_a_file_with_the_expected_contents(verifier, tmp_path):
    target = tmp_path / "note.txt"
    target.write_text("hello", encoding="utf-8")

    verification = verifier.verify(
        "create_file",
        {"content": "hello"},
        _ok("create_file", output={"path": str(target)}),
    )

    assert verification.outcome is VerificationOutcome.CONFIRMED
    assert "note.txt" in verification.detail


def test_create_file_catches_a_file_that_was_never_written(verifier, tmp_path):
    missing = tmp_path / "never-written.txt"

    verification = verifier.verify(
        "create_file",
        {"content": "hello"},
        _ok("create_file", output={"path": str(missing)}),
    )

    assert verification.outcome is VerificationOutcome.CONTRADICTED
    assert "does not exist" in verification.detail


def test_create_file_catches_contents_that_do_not_match_the_claim(verifier, tmp_path):
    target = tmp_path / "note.txt"
    target.write_text("something else entirely", encoding="utf-8")

    verification = verifier.verify(
        "create_file",
        {"content": "hello"},
        _ok("create_file", output={"path": str(target)}),
    )

    assert verification.outcome is VerificationOutcome.CONTRADICTED
    assert "contents differ" in verification.detail


def test_delete_file_confirms_only_when_the_file_is_actually_gone(verifier, tmp_path):
    survivor = tmp_path / "still-here.txt"
    survivor.write_text("x", encoding="utf-8")

    contradicted = verifier.verify(
        "delete_file", {}, _ok("delete_file", output={"path": str(survivor)})
    )
    assert contradicted.outcome is VerificationOutcome.CONTRADICTED

    survivor.unlink()
    confirmed = verifier.verify(
        "delete_file", {}, _ok("delete_file", output={"path": str(survivor)})
    )
    assert confirmed.outcome is VerificationOutcome.CONFIRMED


def test_copy_file_checks_the_destination_exists(verifier, tmp_path):
    destination = tmp_path / "copy.txt"

    missing = verifier.verify(
        "copy_file", {}, _ok("copy_file", output={"destination": str(destination)})
    )
    assert missing.outcome is VerificationOutcome.CONTRADICTED

    destination.write_text("x", encoding="utf-8")
    present = verifier.verify(
        "copy_file", {}, _ok("copy_file", output={"destination": str(destination)})
    )
    assert present.outcome is VerificationOutcome.CONFIRMED


def test_move_file_requires_both_halves_of_the_move(verifier, tmp_path):
    source = tmp_path / "from.txt"
    destination = tmp_path / "to.txt"
    source.write_text("x", encoding="utf-8")
    output = {"source": str(source), "destination": str(destination)}

    # Source still present - the move did not happen.
    left_behind = verifier.verify("move_file", {}, _ok("move_file", output=output))
    assert left_behind.outcome is VerificationOutcome.CONTRADICTED
    assert "still there" in left_behind.detail

    # Source gone but nothing at the destination - the file was lost.
    source.unlink()
    vanished = verifier.verify("move_file", {}, _ok("move_file", output=output))
    assert vanished.outcome is VerificationOutcome.CONTRADICTED
    assert "missing" in vanished.detail

    destination.write_text("x", encoding="utf-8")
    moved = verifier.verify("move_file", {}, _ok("move_file", output=output))
    assert moved.outcome is VerificationOutcome.CONFIRMED


def test_read_file_checks_the_path_it_was_asked_for(verifier, tmp_path):
    target = tmp_path / "readable.txt"
    target.write_text("x", encoding="utf-8")

    confirmed = verifier.verify(
        "read_file", {"path": str(target)}, _ok("read_file", output="x")
    )
    assert confirmed.outcome is VerificationOutcome.CONFIRMED

    contradicted = verifier.verify(
        "read_file", {"path": str(tmp_path / "gone.txt")}, _ok("read_file", output="")
    )
    assert contradicted.outcome is VerificationOutcome.CONTRADICTED


def test_a_directory_is_not_a_readable_file(verifier, tmp_path):
    verification = verifier.verify(
        "read_file", {"path": str(tmp_path)}, _ok("read_file", output="")
    )

    assert verification.outcome is VerificationOutcome.CONTRADICTED


# --------------------------------------------------------------------------
# Screenshots and terminal
# --------------------------------------------------------------------------


def test_screenshot_rejects_a_missing_or_empty_image(verifier, tmp_path):
    shot = tmp_path / "shot.png"

    missing = verifier.verify(
        "screenshot", {}, _ok("screenshot", output={"path": str(shot)})
    )
    assert missing.outcome is VerificationOutcome.CONTRADICTED

    shot.write_bytes(b"")
    empty = verifier.verify(
        "screenshot", {}, _ok("screenshot", output={"path": str(shot)})
    )
    assert empty.outcome is VerificationOutcome.CONTRADICTED
    assert "empty" in empty.detail

    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    written = verifier.verify(
        "screenshot", {}, _ok("screenshot", output={"path": str(shot)})
    )
    assert written.outcome is VerificationOutcome.CONFIRMED
    assert "bytes" in written.detail


@pytest.mark.parametrize(
    "exit_code, outcome",
    [
        (0, VerificationOutcome.CONFIRMED),
        (1, VerificationOutcome.CONTRADICTED),
        (127, VerificationOutcome.CONTRADICTED),
        (None, VerificationOutcome.CONTRADICTED),
    ],
)
def test_powershell_is_judged_by_its_exit_code(verifier, exit_code, outcome):
    result = _ok("run_powershell", output={"exit_code": exit_code})

    assert verifier.verify("run_powershell", {}, result).outcome is outcome


# --------------------------------------------------------------------------
# Browser
# --------------------------------------------------------------------------


def test_navigation_confirms_when_the_host_matches(verifier):
    result = _ok("browser_navigate", output={"url": "https://example.com/page"})

    verification = verifier.verify(
        "browser_navigate", {"url": "https://example.com"}, result
    )

    assert verification.outcome is VerificationOutcome.CONFIRMED


def test_navigation_ignores_a_www_prefix_and_a_missing_scheme(verifier):
    result = _ok("browser_navigate", output={"url": "https://www.example.com/"})

    verification = verifier.verify("browser_navigate", {"url": "example.com"}, result)

    assert verification.outcome is VerificationOutcome.CONFIRMED


def test_landing_somewhere_else_is_unverifiable_not_confirmed(verifier):
    result = _ok("browser_navigate", output={"url": "https://login.microsoft.com/"})

    verification = verifier.verify(
        "browser_navigate", {"url": "https://example.com"}, result
    )

    assert verification.outcome is VerificationOutcome.UNVERIFIABLE
    assert "redirect" in verification.detail


def test_download_requires_a_non_empty_file_on_disk(verifier, tmp_path):
    downloaded = tmp_path / "report.pdf"

    missing = verifier.verify(
        "browser_download", {}, _ok("browser_download", output={"path": str(downloaded)})
    )
    assert missing.outcome is VerificationOutcome.CONTRADICTED

    downloaded.write_bytes(b"")
    empty = verifier.verify(
        "browser_download", {}, _ok("browser_download", output={"path": str(downloaded)})
    )
    assert empty.outcome is VerificationOutcome.CONTRADICTED

    downloaded.write_bytes(b"%PDF-1.4")
    present = verifier.verify(
        "browser_download", {}, _ok("browser_download", output={"path": str(downloaded)})
    )
    assert present.outcome is VerificationOutcome.CONFIRMED


# --------------------------------------------------------------------------
# Windows and clipboard, with the machine stubbed out
# --------------------------------------------------------------------------


def test_clipboard_reads_are_self_evident(verifier):
    verification = verifier.verify(
        "clipboard", {"action": "read"}, _ok("clipboard", output="text")
    )

    assert verification.outcome is VerificationOutcome.UNVERIFIABLE
    assert "self-evident" in verification.detail


def test_open_application_confirms_from_the_window_list(verifier, monkeypatch):
    from jarvis.tools.computer import windows

    monkeypatch.setattr(windows, "list_window_titles", lambda: ["Untitled - Notepad"])

    verification = verifier.verify(
        "open_application", {"name": "notepad"}, _ok("open_application")
    )

    assert verification.outcome is VerificationOutcome.CONFIRMED


def test_a_launched_app_with_an_unrelated_title_is_unverifiable(verifier, monkeypatch):
    """Chrome shows the page title - absence of the name is not proof of failure."""
    from jarvis.tools.computer import windows

    monkeypatch.setattr(windows, "list_window_titles", lambda: ["Inbox - Gmail"])

    verification = verifier.verify(
        "open_application", {"name": "chrome"}, _ok("open_application")
    )

    assert verification.outcome is VerificationOutcome.UNVERIFIABLE
    assert "no window title contains" in verification.detail


def test_a_partial_name_match_still_counts(verifier, monkeypatch):
    """'calc' is inside 'Calculator', which is the point of the substring check."""
    from jarvis.tools.computer import windows

    monkeypatch.setattr(windows, "list_window_titles", lambda: ["Calculator"])

    verification = verifier.verify(
        "open_application", {"name": "calc"}, _ok("open_application")
    )

    assert verification.outcome is VerificationOutcome.CONFIRMED


def test_focus_is_contradicted_when_something_else_is_in_front(verifier, monkeypatch):
    from jarvis.tools.computer import windows

    monkeypatch.setattr(windows, "active_window_title", lambda: "Chrome")

    verification = verifier.verify(
        "focus_window", {"title": "Notepad"}, _ok("focus_window")
    )

    assert verification.outcome is VerificationOutcome.CONTRADICTED
    assert "chrome" in verification.detail.lower()


def test_focus_is_confirmed_when_the_right_window_is_in_front(verifier, monkeypatch):
    from jarvis.tools.computer import windows

    monkeypatch.setattr(windows, "active_window_title", lambda: "Untitled - Notepad")

    verification = verifier.verify(
        "focus_window", {"title": "notepad"}, _ok("focus_window")
    )

    assert verification.outcome is VerificationOutcome.CONFIRMED
