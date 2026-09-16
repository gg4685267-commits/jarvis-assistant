"""The WhatsApp bridge tool: what it refuses, and what it never assumes.

No live bridge is needed. A real SQLite file stands in for the message store,
and sends are captured rather than performed - the interesting behaviour here
is the refusals, and a refusal is testable without a network.
"""

from __future__ import annotations

import asyncio
import sqlite3

import pytest

from jarvis.tools.base import ToolContext
from jarvis.tools.whatsapp import (
    BridgeContract,
    BridgeUnavailable,
    ChatMatch,
    RecipientUnresolved,
    WhatsAppBridge,
    WhatsAppSendTool,
)


def make_db(path, rows, table="chats", jid_col="jid", name_col="name"):
    conn = sqlite3.connect(str(path))
    conn.execute(f'CREATE TABLE "{table}" ("{jid_col}" TEXT, "{name_col}" TEXT)')
    conn.executemany(f'INSERT INTO "{table}" VALUES (?, ?)', rows)
    conn.commit()
    conn.close()
    return str(path)


@pytest.fixture
def db(tmp_path):
    return make_db(
        tmp_path / "messages.db",
        [
            ("91555000001@s.whatsapp.net", "Mata Shri"),
            ("91555000002@s.whatsapp.net", "Rahul Sharma"),
            ("91555000003@s.whatsapp.net", "Rahul Verma"),
        ],
    )


@pytest.fixture
def bridge(db):
    return WhatsAppBridge(BridgeContract(db_path=db))


def run(coro):
    return asyncio.run(coro)


# ---- introspection ----------------------------------------------------------


def test_describe_finds_the_schema_without_being_told(bridge):
    report = bridge.describe()
    assert report["db_exists"] is True
    assert report["chat_table"] == "chats"
    assert report["jid_column"] == "jid"
    assert report["name_column"] == "name"


def test_describe_reports_a_missing_store_rather_than_raising(tmp_path):
    bridge = WhatsAppBridge(BridgeContract(db_path=str(tmp_path / "nope.db")))
    report = bridge.describe()
    assert report["db_exists"] is False
    assert report["chat_table"] is None


def test_unusual_column_names_are_still_discovered(tmp_path):
    path = make_db(
        tmp_path / "m.db",
        [("x@s.whatsapp.net", "Someone")],
        table="contacts",
        jid_col="chat_jid",
        name_col="display_name",
    )
    report = WhatsAppBridge(BridgeContract(db_path=path)).describe()
    assert report["chat_table"] == "contacts"
    assert report["jid_column"] == "chat_jid"
    assert report["name_column"] == "display_name"


def test_unrecognised_schema_is_reported_not_guessed(tmp_path):
    conn = sqlite3.connect(str(tmp_path / "m.db"))
    conn.execute("CREATE TABLE junk (a TEXT, b TEXT)")
    conn.commit()
    conn.close()
    bridge = WhatsAppBridge(BridgeContract(db_path=str(tmp_path / "m.db")))
    ok, detail = bridge.health()
    assert ok is False
    assert "JID" in detail or "jid" in detail


def test_health_fails_when_the_store_is_absent(tmp_path):
    bridge = WhatsAppBridge(BridgeContract(db_path=str(tmp_path / "gone.db")))
    ok, detail = bridge.health()
    assert ok is False
    assert "no message store" in detail


# ---- lookup -----------------------------------------------------------------


def test_find_chats_matches_case_insensitively(bridge):
    assert [m.name for m in bridge.find_chats("mata")] == ["Mata Shri"]


def test_resolve_jid_returns_the_single_match(bridge):
    match = bridge.resolve_jid("Mata Shri")
    assert match.jid == "91555000001@s.whatsapp.net"


def test_resolve_jid_refuses_when_several_match(bridge):
    """Two Rahuls: the tool must not pick one."""
    with pytest.raises(RecipientUnresolved) as exc:
        bridge.resolve_jid("Rahul")
    assert "nothing sent" in str(exc.value)
    assert "Rahul Sharma" in str(exc.value)
    assert "Rahul Verma" in str(exc.value)


def test_resolve_jid_prefers_an_exact_name_over_substrings(bridge):
    match = bridge.resolve_jid("Rahul Verma")
    assert match.jid == "91555000003@s.whatsapp.net"


def test_resolve_jid_refuses_when_nothing_matches(bridge):
    with pytest.raises(RecipientUnresolved):
        bridge.resolve_jid("Nobody At All")


# ---- the tool ---------------------------------------------------------------


class CapturingBridge(WhatsAppBridge):
    """A bridge whose HTTP half is replaced by a recorder."""

    def __init__(self, contract):
        super().__init__(contract)
        self.sent = []

    def health(self):
        return True, "test bridge"

    def send(self, jid, message):
        self.sent.append((jid, message))
        return {"status": 200, "body": "ok", "jid": jid}


@pytest.fixture
def tool(db):
    return WhatsAppSendTool(CapturingBridge(BridgeContract(db_path=db)))


def test_tool_is_always_confirmed_and_high_risk():
    assert WhatsAppSendTool.always_confirm is True
    assert WhatsAppSendTool.capability == "send_message"
    assert WhatsAppSendTool.risk.value == "high"


def test_send_addresses_a_jid(tool):
    result = run(tool.run(
        {"recipient": "Mata Shri", "message": "on my way"}, ToolContext()
    ))
    assert result.ok
    assert tool.bridge.sent == [("91555000001@s.whatsapp.net", "on my way")]
    assert "Mata Shri" in result.observation


def test_resolve_only_sends_nothing(tool):
    result = run(tool.run(
        {"recipient": "Mata Shri", "message": "hello", "resolve_only": True},
        ToolContext(),
    ))
    assert result.ok
    assert result.output["sent"] is False
    assert tool.bridge.sent == []
    assert "NOT sent" in result.observation


def test_dry_run_sends_nothing(tool):
    result = run(tool.run(
        {"recipient": "Mata Shri", "message": "hello"}, ToolContext(dry_run=True)
    ))
    assert result.output["sent"] is False
    assert tool.bridge.sent == []


def test_ambiguous_recipient_sends_nothing(tool):
    with pytest.raises(RecipientUnresolved):
        run(tool.run({"recipient": "Rahul", "message": "hi"}, ToolContext()))
    assert tool.bridge.sent == []


def test_empty_recipient_sends_nothing(tool):
    with pytest.raises(RecipientUnresolved):
        run(tool.run({"recipient": "", "message": "hi"}, ToolContext()))
    assert tool.bridge.sent == []


def test_empty_message_is_refused(tool):
    with pytest.raises(Exception):
        run(tool.run({"recipient": "Mata Shri", "message": "   "}, ToolContext()))
    assert tool.bridge.sent == []


def test_a_raw_jid_is_taken_at_face_value(tool):
    result = run(tool.run(
        {"recipient": "91555000009@s.whatsapp.net", "message": "hi"}, ToolContext()
    ))
    assert result.ok
    assert tool.bridge.sent[0][0] == "91555000009@s.whatsapp.net"


def test_an_unhealthy_bridge_sends_nothing(db):
    class Dead(CapturingBridge):
        def health(self):
            return False, "bridge not answering"

    tool = WhatsAppSendTool(Dead(BridgeContract(db_path=db)))
    with pytest.raises(BridgeUnavailable) as exc:
        run(tool.run({"recipient": "Mata Shri", "message": "hi"}, ToolContext()))
    assert "nothing sent" in str(exc.value)
    assert tool.bridge.sent == []


def test_chat_match_reads_clearly():
    assert str(ChatMatch("j@x", "Mata Shri")) == "Mata Shri <j@x>"
