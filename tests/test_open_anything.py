"""'open X' where X is a Settings page, a folder, the newest file of a kind, or
a folder in a named app - each failed as an "app name" on 2026-10-08."""

from __future__ import annotations

import os
import subprocess
import time

import pytest

from jarvis.fastpath.intents import Intent, IntentClassifier
from jarvis.planner.planner import _translate_invented_tool
from jarvis.tools.computer import apps
from jarvis.tools.computer import open_targets as ot


def no_app(_name):
    return None


# ---- Settings pages ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text, uri",
    [
        ("bluetooth settings", "ms-settings:bluetooth"),
        ("wifi settings", "ms-settings:network-wifi"),
        ("settings for display", "ms-settings:display"),
        ("windows update settings", "ms-settings:windowsupdate"),
        ("windows update", "ms-settings:windowsupdate"),
        ("sound setting", "ms-settings:sound"),
    ],
)
def test_settings_pages(text, uri):
    request = ot.understand(text, no_app)
    assert request.kind == "settings" and request.target == uri


def test_unknown_settings_name_is_not_guessed():
    assert ot.understand("frobnicator settings", no_app) is None


# ---- folders --------------------------------------------------------------------------


def test_named_folder_found_ignoring_case_spaces_and_dashes(tmp_path):
    (tmp_path / "projects" / "jarvis-assistant").mkdir(parents=True)
    found = ot.find_named_folder("Jarvis Assistant", roots=[tmp_path])
    assert found == tmp_path / "projects" / "jarvis-assistant"


def test_named_folder_search_stops_at_depth(tmp_path):
    (tmp_path / "a" / "b" / "c" / "deep").mkdir(parents=True)
    assert ot.find_named_folder("deep", roots=[tmp_path], depth=2) is None


def test_bare_downloads_is_a_folder_but_photos_is_an_app(monkeypatch, tmp_path):
    monkeypatch.setattr(ot, "known_folder", lambda name: tmp_path if name in ("downloads", "photos") else None)
    assert ot.understand("downloads", no_app).kind == "folder"
    assert ot.understand("photos", no_app) is None  # the Photos app
    assert ot.understand("photos folder", no_app).kind == "folder"


# ---- newest file of a kind -----------------------------------------------------------


def make(folder, name, age_s):
    path = folder / name
    path.write_text("x")
    t = time.time() - age_s
    os.utime(path, (t, t))
    return path


def test_latest_pdf_in_downloads(monkeypatch, tmp_path):
    make(tmp_path, "old.pdf", 500)
    newest = make(tmp_path, "new.pdf", 10)
    make(tmp_path, "newer.docx", 1)          # wrong kind
    make(tmp_path, "partial.pdf.crdownload", 0)  # still downloading
    monkeypatch.setattr(ot, "known_folder", lambda name: tmp_path if name == "downloads" else None)
    request = ot.understand("the latest pdf in my downloads", no_app)
    assert request.kind == "file" and request.target == str(newest)


def test_latest_defaults_to_downloads(monkeypatch, tmp_path):
    shot = make(tmp_path, "shot.png", 5)
    monkeypatch.setattr(ot, "known_folder", lambda name: tmp_path if name == "downloads" else None)
    assert ot.understand("newest screenshot", no_app).target == str(shot)


def test_latest_of_a_kind_that_is_not_there_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(ot, "known_folder", lambda name: tmp_path)
    with pytest.raises(ot.NothingToOpen):
        ot.understand("latest video in downloads", no_app)


# ---- a folder in a named app ---------------------------------------------------------


def test_folder_in_app(monkeypatch, tmp_path):
    project = tmp_path / "jarvis-assistant"
    project.mkdir()
    monkeypatch.setattr(ot, "search_roots", lambda: [tmp_path])
    request = ot.understand("the jarvis-assistant folder in vs code", lambda n: "code.CMD" if n == "vs code" else None)
    assert request.kind == "in_app" and request.target == str(project) and request.app == "code.CMD"


def test_in_app_needs_both_a_real_app_and_a_real_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(ot, "search_roots", lambda: [tmp_path])
    assert ot.understand("the missing folder in vs code", lambda n: "code.CMD") is None
    assert ot.understand("music in my ears", no_app) is None


# ---- launching ------------------------------------------------------------------------


def test_cmd_launcher_runs_under_cmd_without_a_window(monkeypatch):
    seen = {}
    monkeypatch.setattr(apps.subprocess, "Popen", lambda cmd, **kw: seen.update(cmd=cmd, kw=kw))
    apps.launch(r"C:\VS Code\bin\code.CMD", [r"C:\screate\jarvis-assistant"])
    assert seen["cmd"][:3] == ["cmd.exe", "/c", r"C:\VS Code\bin\code.CMD"]
    assert seen["cmd"][3] == r"C:\screate\jarvis-assistant"
    assert seen["kw"]["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)


def test_program_missing_from_path_falls_back_to_the_shell(monkeypatch):
    opened = []

    def missing(*a, **kw):
        raise FileNotFoundError

    monkeypatch.setattr(apps.subprocess, "Popen", missing)
    monkeypatch.setattr(apps.os, "startfile", lambda target, **kw: opened.append(target), raising=False)
    apps.launch("chrome.exe")
    assert opened == ["chrome.exe"]


def test_known_app_resolves_to_its_full_path(monkeypatch):
    monkeypatch.setattr(apps.shutil, "which", lambda name: r"C:\bin\code.CMD" if name == "code" else None)
    assert apps.resolve_app("vs code") == r"C:\bin\code.CMD"


# ---- routing --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, folder",
    [
        ("open file explorer and go to downloads", "downloads folder"),
        ("file explorer open documents", "documents folder"),
        ("open explorer and show me the desktop folder", "desktop folder"),
    ],
)
def test_explorer_navigation_is_one_command(text, folder):
    match = IntentClassifier().classify(text)
    assert match.intent is Intent.OPEN_APP and match.slots == {"app": folder}


def test_google_apps_open_as_websites():
    assert "calendar.google.com" in apps.find_web_app("google calendar").home
    assert "drive.google.com" in apps.find_web_app("google drive").home


# ---- planner: invented tool names -----------------------------------------------------


def test_invented_typing_tool_becomes_type_text():
    tool, raw = _translate_invented_tool("write_file", {"tool": "write_file", "args": {"content": "buy milk"}})
    assert tool == "type_text" and raw["args"] == {"text": "buy milk"}


def test_write_file_with_a_path_becomes_create_file():
    tool, raw = _translate_invented_tool("write_file", {"tool": "write_file", "args": {"path": "a.txt", "text": "x"}})
    assert tool == "create_file" and raw["args"] == {"path": "a.txt", "content": "x"}


def test_unknown_tool_without_clear_meaning_is_left_to_be_refused():
    assert _translate_invented_tool("frobnicate", {"tool": "frobnicate"})[0] == "frobnicate"
    assert _translate_invented_tool("open_app", {"tool": "open_app", "args": {}})[0] == "open_app"


# ---- Teams: the new app, not the retired classic one ------------------------------


def test_teams_launches_the_new_store_app(monkeypatch):
    seen = []
    monkeypatch.setattr(apps.subprocess, "Popen", lambda cmd, **kw: seen.append(cmd))
    target = apps.resolve_app("teams")
    assert target.endswith("MSTeams_8wekyb3d8bbwe!MSTeams")
    apps.launch(target)
    assert seen == [["explorer.exe", target]]


# ---- typing never lands in a terminal by accident ---------------------------------


def typing_tool(monkeypatch, front_process, front_title="Window"):
    import asyncio

    from jarvis.tools.base import ToolContext, ToolError
    from jarvis.tools.computer import input as input_mod
    from jarvis.tools.computer import windows as win_mod

    typed = []
    monkeypatch.setattr(win_mod, "active_window_process", lambda: front_process)
    monkeypatch.setattr(win_mod, "active_window_title", lambda: front_title)
    monkeypatch.setattr(input_mod, "_pyautogui", lambda: type("P", (), {"write": staticmethod(lambda t, interval=0: typed.append(t))}))

    def run(args):
        return asyncio.run(input_mod.TypeTextTool().run(args, ToolContext()))

    return run, typed, ToolError


def test_refuses_to_type_into_a_terminal_in_front(monkeypatch):
    run, typed, ToolError = typing_tool(monkeypatch, "WindowsTerminal.exe", "Claude Code")
    with pytest.raises(ToolError, match="terminal"):
        run({"text": "buy milk"})
    assert typed == []


def test_types_into_an_ordinary_window_in_front(monkeypatch):
    run, typed, _ = typing_tool(monkeypatch, "Notepad.exe", "Untitled - Notepad")
    run({"text": "buy milk"})
    assert typed == ["buy milk"]


def test_named_window_that_cannot_be_brought_forward_gets_nothing(monkeypatch):
    from jarvis.tools.computer import windows as win_mod

    run, typed, ToolError = typing_tool(monkeypatch, "WindowsTerminal.exe", "Claude Code")
    monkeypatch.setattr(win_mod, "topmost_window", lambda needle: type("W", (), {"activate": lambda self: None})())
    with pytest.raises(ToolError, match="could not bring"):
        run({"text": "buy milk", "window": "Notepad"})
    assert typed == []


def test_named_window_already_in_front_is_typed_into_without_switching(monkeypatch):
    from jarvis.tools.computer import windows as win_mod

    run, typed, _ = typing_tool(monkeypatch, "Notepad.exe", "Untitled - Notepad")
    monkeypatch.setattr(win_mod, "topmost_window", lambda needle: pytest.fail("should not switch"))
    run({"text": "buy milk", "window": "Notepad"})
    assert typed == ["buy milk"]
