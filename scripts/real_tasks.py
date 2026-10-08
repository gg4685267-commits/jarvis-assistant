"""Run everyday commands through the running JARVIS and check the screen after each.

    python scripts/real_tasks.py            all tasks
    python scripts/real_tasks.py 3 7 12     only these task numbers
    python scripts/real_tasks.py --list     show the tasks

JARVIS must be running (API on 127.0.0.1:8787). Commands go to /api/command,
the same path as the island and typed input; a spoken command reaches the same
engine after transcription.

"Passed" means the effect is visible, not that no exception was raised: a new
or focused window from the right program with the right title, the volume
actually at the level asked, the typed text actually in the document. The
reply alone is never trusted except for questions.

Tasks are chosen to be safe to run on the real laptop: they open, navigate,
type into new documents and read. Nothing is sent, deleted, closed or bought.
Windows they open are left open. Results go to logs/real_tasks.jsonl.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:8787"
HEADERS = {"X-Jarvis-Client": "real-tasks"}


@dataclass
class Task:
    command: str
    proc: str = ""            # process that must own a new or focused window
    title: str = ""           # regex the window title must match
    text: str = ""            # text that must appear in that window's document
    volume: Optional[int] = None
    reply: str = ""           # regex the reply must match (questions only)
    group: str = ""
    wait: float = 8.0         # seconds the app may take to show its window


TASKS = [
    Task("open word", proc="WINWORD.EXE", group="office"),
    Task("open excel", proc="EXCEL.EXE", group="office"),
    Task("open powerpoint", proc="POWERPNT.EXE", group="office"),
    Task("open teams", proc="ms-teams.exe", group="office", wait=25),
    Task("open outlook", proc="olk.exe|OUTLOOK.EXE", group="office"),
    Task("open vs code", proc="Code.exe", group="coding"),
    Task("open the jarvis-assistant folder in vs code", proc="Code.exe", title="jarvis-assistant", group="coding"),
    Task("open cursor", proc="Cursor.exe", group="coding", wait=20),
    Task("open obsidian", proc="Obsidian.exe", group="study"),
    Task("open texstudio", proc="texstudio.exe", group="study"),
    Task("open the latest pdf in my downloads", title=r"\.pdf", group="study", wait=15),
    Task("open notepad and write buy milk", proc="Notepad.exe", text="buy milk", group="system"),
    Task("notepad kholo", proc="Notepad.exe", group="hinglish"),
    Task("open file explorer and go to downloads", proc="explorer.exe", title="Downloads", group="system"),
    Task("open bluetooth settings", proc="SystemSettings.exe|ApplicationFrameHost.exe", title="Settings|Bluetooth", group="system"),
    Task("set volume to 30", volume=30, group="system"),
    Task("what time is it", reply=r"\d{1,2}[:.]\d{2}|\d{1,2} ?(am|pm|baje)", group="system"),
    Task("search google for AI internships in delhi", proc="chrome.exe|msedge.exe", title="(?i)internship", group="browser"),
    Task("open gmail", proc="chrome.exe|msedge.exe", title="(?i)gmail|inbox", group="browser"),
    Task("open google calendar", proc="chrome.exe|msedge.exe", title="(?i)calendar", group="browser"),
]


# ---- what is on screen ------------------------------------------------------------

user32 = ctypes.windll.user32


def windows() -> Dict[int, Tuple[str, str]]:
    """Visible top-level windows: hwnd -> (process name, title)."""
    found: Dict[int, Tuple[str, str]] = {}

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def visit(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if not length:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        try:
            name = psutil.Process(pid.value).name()
        except Exception:
            name = "?"
        found[int(hwnd)] = (name, buf.value)
        return True

    user32.EnumWindows(visit, 0)
    return found


def foreground() -> int:
    return int(user32.GetForegroundWindow() or 0)


def window_text(hwnd: int) -> str:
    """The document text of a window, read through UI Automation."""
    try:
        import uiautomation as auto

        win = auto.ControlFromHandle(hwnd)
        for kind in (auto.DocumentControl, auto.EditControl):
            control = kind(searchFromControl=win, searchDepth=12)
            if control.Exists(1, 0.2):
                try:
                    return control.GetValuePattern().Value or ""
                except Exception:
                    try:
                        return control.GetTextPattern().DocumentRange.GetText(-1) or ""
                    except Exception:
                        continue
    except Exception:
        pass
    return ""


def volume_percent() -> Optional[int]:
    try:
        from pycaw.pycaw import AudioUtilities

        speakers = AudioUtilities.GetSpeakers()
        return round(speakers.EndpointVolume.GetMasterVolumeLevelScalar() * 100)
    except Exception:
        return None


# ---- one task ------------------------------------------------------------------


def check(task: Task, before: Dict[int, Tuple[str, str]], reply: str) -> Tuple[bool, str]:
    if task.reply:
        ok = bool(re.search(task.reply, reply, re.I))
        return ok, "reply matches" if ok else "reply does not answer"
    if task.volume is not None:
        level = volume_percent()
        return level == task.volume, f"volume is {level}%"

    deadline = time.time() + task.wait
    seen = ""
    while time.time() < deadline:
        now, front = windows(), foreground()
        for hwnd, (proc, title) in now.items():
            if task.proc and not re.fullmatch(task.proc, proc, re.I):
                continue
            if task.title and not re.search(task.title, title):
                continue
            fresh = hwnd not in before or before[hwnd][1] != title
            if not (fresh or hwnd == front):
                continue
            seen = f"{proc}: {title[:60]}"
            if task.text:
                if task.text.lower() in window_text(hwnd).lower():
                    return True, f"{seen} contains {task.text!r}"
                continue
            return True, seen
        time.sleep(0.5)
    if seen:
        return False, f"{seen}, but {task.text!r} not in it"
    front = windows().get(foreground(), ("?", "?"))
    return False, f"no matching window; in front: {front[0]}: {front[1][:50]}"


def run(numbers) -> int:
    try:
        httpx.get(f"{API}/health", timeout=3).raise_for_status()
    except Exception:
        print("JARVIS is not running (no answer on 127.0.0.1:8787). Start it first.")
        return 2

    log = (ROOT / "logs" / "real_tasks.jsonl").open("a", encoding="utf-8")
    passed = 0
    chosen = [(i, t) for i, t in enumerate(TASKS, 1) if not numbers or i in numbers]
    for i, task in chosen:
        before = windows()
        started = time.perf_counter()
        try:
            r = httpx.post(f"{API}/api/command", json={"text": task.command}, headers=HEADERS, timeout=120)
            body = r.json()
            reply = str(body.get("result") or body.get("error") or "")
        except Exception as e:
            reply = f"request failed: {e}"
        seconds = time.perf_counter() - started
        ok, why = check(task, before, reply)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {i:2d} {task.command:<45} {seconds:5.1f}s  {why}")
        print(f"         reply: {reply[:110]!r}")
        log.write(json.dumps({
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "n": i, "group": task.group,
            "command": task.command, "ok": ok, "why": why, "reply": reply[:500],
            "seconds": round(seconds, 2),
        }, ensure_ascii=False) + "\n")
        log.flush()
        time.sleep(2)
    print(f"\n{passed}/{len(chosen)} passed")
    return 0 if passed == len(chosen) else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--list" in args:
        for i, t in enumerate(TASKS, 1):
            print(f"{i:2d} [{t.group}] {t.command}")
        sys.exit(0)
    sys.exit(run({int(a) for a in args if a.isdigit()}))
