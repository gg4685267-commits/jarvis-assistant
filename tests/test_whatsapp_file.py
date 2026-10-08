"""whatsapp_desktop_send_file: right chat first, then the file; never a guess.

Every key press and clipboard change is faked: the order of actions and the
refusals are what is checked. Not yet run against the real app (no contact
had a phone number when written, 2026-10-08).
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from types import SimpleNamespace

from jarvis.tools.base import ToolContext
from jarvis.tools.computer import open_targets as ot
from jarvis.tools.whatsapp_file import VK_A, VK_BACK, VK_CONTROL, VK_RETURN, VK_V, WhatsAppDesktopSendFileTool


class People:
    def __init__(self, phone="+91 98123 45678"):
        self.phone = phone

    def resolve(self, name):
        person = SimpleNamespace(canonical_name="Rahul", phone=self.phone)
        return SimpleNamespace(resolved=True, person=person, question=lambda: "")


def make(tmp_path, box="File: notes.pdf", titles=None, phone="+91 98123 45678", file_exists=True):
    doc = tmp_path / "notes.pdf"
    if file_exists:
        doc.write_bytes(b"%PDF")
    log = []
    titles = list(titles or [])

    def title():
        return titles.pop(0) if titles else "WhatsApp"

    tool = WhatsAppDesktopSendFileTool(
        people=People(phone),
        opener=lambda url: log.append(("open", url)),
        title=title,
        compose=lambda: box,
        keys=lambda *k: log.append(("keys", k)),
        put_file=lambda p: log.append(("clip-file", p)),
        read_clip=lambda: "user's text",
        put_text=lambda t: log.append(("clip-text", t)),
        find=lambda d: doc if (file_exists and "notes" in d) else None,
        wait_s=0.3, poll_s=0.01, confirm_s=0.1, preview_s=0.01,
    )
    return tool, log, doc


def send(tool, file="notes.pdf"):
    return asyncio.run(tool.run({"recipient": "rahul", "file": file}, ToolContext()))


def test_opens_the_chat_by_number_then_attaches_and_sends(tmp_path):
    tool, log, doc = make(tmp_path)
    result = send(tool)
    assert result.ok and result.output["file"] == str(doc)
    assert "phone=919812345678" in log[0][1]
    actions = [entry for entry in log if entry[0] != "open"]
    assert actions == [
        ("clip-file", str(doc)),  # verified on the clipboard before any key
        ("keys", (VK_CONTROL, VK_A)),
        ("keys", (VK_BACK,)),
        ("keys", (VK_CONTROL, VK_V)),
        ("keys", (VK_RETURN,)),
        ("clip-text", "user's text"),  # the user's clipboard is put back
    ]


def test_wrong_chat_gets_nothing(tmp_path):
    tool, log, _ = make(tmp_path, box="an old draft to someone else")
    result = send(tool)
    assert not result.ok and "did NOT attach" in result.error
    assert not any(entry[0] in ("keys", "clip-file") for entry in log)


def test_focus_leaving_whatsapp_stops_before_send(tmp_path):
    # In front while opening and confirming, then something steals focus.
    tool, log, _ = make(tmp_path, titles=["WhatsApp", "WhatsApp", "Notepad"])
    result = send(tool)
    assert not result.ok
    assert ("keys", (VK_RETURN,)) not in log
    assert log[-1] == ("clip-text", "user's text")  # clipboard restored even so


def test_missing_file_sends_nothing(tmp_path):
    tool, log, _ = make(tmp_path, file_exists=False)
    result = send(tool, file="report.docx")
    assert not result.ok and "could not find" in result.error and log == []


def test_contact_without_a_number_sends_nothing(tmp_path):
    tool, log, _ = make(tmp_path, phone="")
    result = send(tool)
    assert not result.ok and "number" in result.error and log == []


def test_dry_run_touches_nothing(tmp_path):
    tool, log, _ = make(tmp_path)
    asyncio.run(tool.run({"recipient": "rahul", "file": "notes.pdf"}, ToolContext(dry_run=True)))
    assert log == []


# ---- which file "the word file I just made" means -------------------------------------


def place(folder: Path, name: str, age_s: float) -> Path:
    path = folder / name
    path.write_text("x")
    t = time.time() - age_s
    os.utime(path, (t, t))
    return path


def finder_with(monkeypatch, docs, downloads):
    folders = {"documents": docs, "desktop": None, "downloads": downloads}
    monkeypatch.setattr(ot, "known_folder", lambda name: folders.get(name))


def test_newest_of_the_kind_across_folders(monkeypatch, tmp_path):
    docs, downloads = tmp_path / "docs", tmp_path / "dl"
    docs.mkdir(), downloads.mkdir()
    place(downloads, "old.docx", 500)
    fresh = place(docs, "essay.docx", 5)
    place(downloads, "newer.pdf", 1)  # newer, but not a Word file
    finder_with(monkeypatch, docs, downloads)
    assert ot.find_recent_file("the word file I just made") == fresh


def test_named_file_is_found_by_name_or_not_at_all(monkeypatch, tmp_path):
    docs, downloads = tmp_path / "docs", tmp_path / "dl"
    docs.mkdir(), downloads.mkdir()
    named = place(downloads, "Report.docx", 100)
    place(docs, "other.docx", 1)
    finder_with(monkeypatch, docs, downloads)
    assert ot.find_recent_file("report.docx") == named
    assert ot.find_recent_file("missing.docx") is None  # never a different file


def test_words_naming_no_kind_of_file_find_nothing(monkeypatch, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    place(docs, "anything.docx", 1)
    finder_with(monkeypatch, docs, None)
    assert ot.find_recent_file("send it") is None


def test_shortcuts_are_never_files_to_send(monkeypatch, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    real = place(docs, "real.txt", 100)
    place(docs, "Brave.lnk", 1)
    finder_with(monkeypatch, docs, None)
    assert ot.find_recent_file("latest file") == real


def test_a_whole_earlier_output_is_read_for_its_path():
    from jarvis.tools.whatsapp_file import _path_in

    assert _path_in({"path": "C:/x/notes.pdf", "title": "Notes"}) == "C:/x/notes.pdf"
    assert _path_in('{"path": "C:/x/notes.pdf", "title": "Notes"}') == "C:/x/notes.pdf"
    assert _path_in("the latest pdf") == "the latest pdf"


def test_planner_grounds_invented_recipient_and_path_in_the_request():
    import logging

    from jarvis.planner.planner import _ground_send_file

    log = logging.getLogger("t")
    fixed = _ground_send_file(
        {"recipient": "+919876543210", "file": r"C:\Users\John\Documents\my_report.docx"},
        "send the word file i just made to rahul on whatsapp", log)
    assert fixed == {"recipient": "rahul", "file": "send the word file i just made to rahul on whatsapp"}
    chained = _ground_send_file({"recipient": "+91", "file": "{{step1.output}}"},
                                "make a pdf on photosynthesis and send it to rahul on whatsapp", log)
    assert chained == {"recipient": "rahul", "file": "{{step1.output}}"}  # references are kept
    assert _ground_send_file({"recipient": "x", "file": "notes"}, "notes ko rahul ko bhej do", log)["recipient"] == "rahul"


def test_clipboard_that_cannot_be_set_means_no_key_is_pressed(tmp_path):
    # 2026-10-08: the clipboard silently kept the user's API key, and Ctrl+V
    # pasted it into a friend's box. A failed write must stop everything.
    from jarvis.tools.clipboard_win import ClipboardError

    tool, log, _ = make(tmp_path)

    def broken(path):
        raise ClipboardError("the clipboard did not take the file")

    tool.put_file = broken
    result = send(tool)
    assert not result.ok and "nothing was pasted" in result.error
    assert not any(entry[0] == "keys" for entry in log)
    assert log[-1] == ("clip-text", "user's text")


def test_dropfiles_payload_shape():
    import struct

    from jarvis.tools.clipboard_win import dropfiles

    data = dropfiles([r"C:\a.pdf"])
    assert struct.unpack("<IiiII", data[:20]) == (20, 0, 0, 0, 1)
    assert data[20:].decode("utf-16-le") == "C:\\a.pdf\0\0"
