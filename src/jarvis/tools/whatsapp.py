"""Sending WhatsApp messages by address instead of by whatever chat is open.

The existing path (`tools/apps/tools.py`) drives WhatsApp Web through
Playwright: it types into the composer of the conversation that happens to be
focused. That is the mechanism behind the 2026-09-11 incident - a message
intended for the user appeared in his mother's chat - and no amount of
confirmation text fixes it, because the confirmation describes the *message*
and the bug is in the *destination*.

This tool addresses a JID. A JID is not "the front window"; it is a specific
conversation, chosen before anything is typed and carried through to the send
call. If the JID cannot be determined the tool refuses. That is the whole
reason it exists, and it is why `resolve_only` is worth having: the safe half
of the operation can be run and inspected without the dangerous half.

**What is not verified here.** The bridge is an external program
(github.com/lharries/whatsapp-mcp - a Go process that speaks to WhatsApp Web
and keeps a local SQLite message store). Its HTTP routes and table names were
not available to inspect when this module was written, so nothing about them
is assumed silently: `BridgeContract` holds every guess in one place,
`describe()` reports what the running bridge actually exposes, and `health()`
refuses to proceed when the contract does not match. Run
`scripts/setup_whatsapp_mcp.ps1`, then `python -m jarvis.tools.whatsapp --describe`,
and correct the contract from what it prints. Better a loud mismatch at setup
than a quiet one at send time.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.types import RiskLevel
from .base import Tool, ToolContext, ToolError, ToolResult

logger = logging.getLogger("jarvis.tool.whatsapp")

#: Where the Go bridge listens. Overridable so a port clash does not require
#: a code change.
DEFAULT_BASE_URL = os.environ.get("JARVIS_WHATSAPP_BRIDGE", "http://127.0.0.1:8080")

#: The bridge's local message store. Read-only from here, always. The bridge
#: writes `store/messages.db` relative to its own directory, and
#: scripts/setup_whatsapp_mcp.ps1 clones it under vendor/.
DEFAULT_DB_PATH = os.environ.get(
    "JARVIS_WHATSAPP_DB", "./vendor/whatsapp-mcp/whatsapp-bridge/store/messages.db"
)

#: How long to wait on the bridge before calling it unreachable.
TIMEOUT_SECONDS = 8.0


@dataclass
class BridgeContract:
    """Every assumption this module makes about the external bridge.

    Collected in one object on purpose. When the bridge changes, or when the
    guesses below turn out to be wrong, exactly one thing needs editing and
    `health()` will have said so first.
    """

    base_url: str = DEFAULT_BASE_URL
    db_path: str = DEFAULT_DB_PATH
    send_path: str = "/api/send"
    #: Column names that plausibly hold a JID, tried in order against whichever
    #: table `describe()` found.
    jid_columns: Tuple[str, ...] = ("jid", "chat_jid", "id")
    #: Column names that plausibly hold a human-readable name.
    name_columns: Tuple[str, ...] = ("name", "display_name", "push_name", "subject")
    #: Tables that plausibly hold the contact/chat list.
    chat_tables: Tuple[str, ...] = ("chats", "contacts", "chat")


class BridgeUnavailable(ToolError):
    """The bridge is not running, or does not look the way we expect."""


class RecipientUnresolved(ToolError):
    """A specific conversation could not be identified. Nothing was sent."""


@dataclass
class ChatMatch:
    """One candidate conversation."""

    jid: str
    name: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.name} <{self.jid}>"


class WhatsAppBridge:
    """A thin, suspicious client for the local bridge process."""

    def __init__(self, contract: Optional[BridgeContract] = None) -> None:
        self.contract = contract or BridgeContract()
        self._schema: Optional[Dict[str, List[str]]] = None

    # ---- introspection ------------------------------------------------------

    def _discover(self) -> Dict[str, Any]:
        """Schema discovery only - no network, cached after the first call.

        Kept separate from `describe()` because looking a contact up must not
        cost an HTTP round trip. Resolving a recipient is on the hot path; the
        bridge's liveness is not, and is checked once in `health()` before a
        send rather than once per name lookup.
        """
        if self._schema is not None:
            return self._schema

        found: Dict[str, Any] = {
            "db_exists": os.path.exists(self.contract.db_path),
            "tables": {},
            "chat_table": None,
            "jid_column": None,
            "name_column": None,
        }
        if found["db_exists"]:
            found["tables"] = self._schema_of(self.contract.db_path)
            picked = self._pick_chat_table(found["tables"])
            if picked:
                found["chat_table"], found["jid_column"], found["name_column"] = picked

        # Only cache a schema we actually understood; a store that has not been
        # created yet must not be remembered as permanently broken.
        if found["chat_table"]:
            self._schema = found
        return found

    def describe(self) -> Dict[str, Any]:
        """Report what the bridge actually exposes, without assuming anything.

        This is the function to run first. It does not send, does not write,
        and answers the only question that matters at setup: do the guesses in
        `BridgeContract` match reality?
        """
        report: Dict[str, Any] = {
            "base_url": self.contract.base_url,
            "db_path": self.contract.db_path,
            "http_reachable": False,
            **self._discover(),
        }

        try:
            with urllib.request.urlopen(
                self.contract.base_url, timeout=TIMEOUT_SECONDS
            ) as response:
                report["http_reachable"] = 200 <= response.status < 500
        except (urllib.error.URLError, OSError) as exc:
            report["http_error"] = str(exc)

        return report

    @staticmethod
    def _schema_of(db_path: str) -> Dict[str, List[str]]:
        """Table -> column names, read-only."""
        tables: Dict[str, List[str]] = {}
        uri = f"file:{db_path}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=TIMEOUT_SECONDS)
        except sqlite3.Error as exc:
            logger.warning("cannot open %s read-only: %s", db_path, exc)
            return tables
        try:
            names = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            ]
            for name in names:
                cols = [row[1] for row in conn.execute(f'PRAGMA table_info("{name}")')]
                tables[name] = cols
        finally:
            conn.close()
        return tables

    def _pick_chat_table(
        self, tables: Dict[str, List[str]]
    ) -> Optional[Tuple[str, str, str]]:
        """Find a table that carries both a JID and a name."""
        candidates = list(self.contract.chat_tables) + [
            t for t in tables if t not in self.contract.chat_tables
        ]
        for table in candidates:
            cols = tables.get(table)
            if not cols:
                continue
            lowered = {c.lower(): c for c in cols}
            jid = next((lowered[c] for c in self.contract.jid_columns if c in lowered), None)
            name = next(
                (lowered[c] for c in self.contract.name_columns if c in lowered), None
            )
            if jid and name:
                return table, jid, name
        return None

    def health(self) -> Tuple[bool, str]:
        """True only when the bridge is reachable AND the schema is understood."""
        local = self._discover()
        if not local["db_exists"]:
            return False, f"no message store at {self.contract.db_path}"
        if not local["chat_table"]:
            return (
                False,
                "could not find a table with both a JID and a name column; "
                f"tables seen: {sorted(local['tables'])}",
            )

        report = self.describe()
        if not report["http_reachable"]:
            return False, (
                f"bridge not answering on {self.contract.base_url} "
                f"({report.get('http_error', 'no detail')})"
            )
        return True, f"bridge ready; chats in {report['chat_table']!r}"

    # ---- lookup -------------------------------------------------------------

    def find_chats(self, query: str, limit: int = 10) -> List[ChatMatch]:
        """Every conversation whose name matches `query`. Never guesses one."""
        found = self._discover()
        table, jid_col, name_col = (
            found["chat_table"],
            found["jid_column"],
            found["name_column"],
        )
        if not table:
            raise BridgeUnavailable(
                "cannot search chats: the bridge schema was not recognised. "
                "Run with --describe and correct BridgeContract."
            )

        uri = f"file:{self.contract.db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=TIMEOUT_SECONDS)
        try:
            rows = conn.execute(
                f'SELECT "{jid_col}", "{name_col}" FROM "{table}" '
                f'WHERE lower("{name_col}") LIKE ? LIMIT ?',
                (f"%{query.strip().lower()}%", int(limit)),
            ).fetchall()
        finally:
            conn.close()

        return [ChatMatch(jid=str(r[0]), name=str(r[1] or "")) for r in rows if r[0]]

    def resolve_jid(self, name: str) -> ChatMatch:
        """Exactly one conversation, or an error. There is no third outcome."""
        matches = self.find_chats(name)
        if not matches:
            raise RecipientUnresolved(f"no WhatsApp chat matches {name!r}; nothing sent")

        exact = [m for m in matches if m.name.strip().lower() == name.strip().lower()]
        if len(exact) == 1:
            return exact[0]
        if len(matches) == 1:
            return matches[0]

        listed = ", ".join(str(m) for m in matches[:5])
        raise RecipientUnresolved(
            f"{len(matches)} WhatsApp chats match {name!r} ({listed}); "
            "nothing sent - name the exact chat or pass a jid"
        )

    # ---- sending ------------------------------------------------------------

    def send(self, jid: str, message: str) -> Dict[str, Any]:
        """POST one message to one JID. The only method here that changes anything."""
        payload = json.dumps({"recipient": jid, "message": message}).encode("utf-8")
        request = urllib.request.Request(
            self.contract.base_url.rstrip("/") + self.contract.send_path,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                body = response.read().decode("utf-8", "replace")
                return {"status": response.status, "body": body, "jid": jid}
        except urllib.error.HTTPError as exc:
            raise BridgeUnavailable(
                f"bridge refused the send ({exc.code}): "
                f"{exc.read().decode('utf-8', 'replace')[:200]}"
            ) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise BridgeUnavailable(f"bridge unreachable: {exc}") from exc


class WhatsAppSendTool(Tool):
    """Send a WhatsApp message to a named conversation."""

    name = "whatsapp_send"
    description = (
        "Send a WhatsApp message to a specific conversation via the local "
        "bridge. Addresses a JID directly - it does not depend on which chat "
        "is open on screen. Set resolve_only to look up the recipient and "
        "report what would be sent, without sending."
    )
    parameters = {
        "type": "object",
        "properties": {
            "recipient": {
                "type": "string",
                "description": "Chat name, or a raw JID if you already have one",
            },
            "message": {"type": "string", "description": "What to send"},
            "confirm_text": {
                "type": "string",
                "description": "What you expect to be sent, for the approval prompt",
            },
            "resolve_only": {
                "type": "boolean",
                "description": "Resolve and report only; send nothing",
            },
        },
        "required": ["recipient", "message"],
    }
    #: Irreversible and attributable, exactly like `app_send`. The capability
    #: tag puts this in ALWAYS_CONFIRM_CATEGORIES, so no permission level makes
    #: it automatic - see `permissions/policy.py`.
    risk = RiskLevel.HIGH
    capability = "send_message"
    always_confirm = True
    category = "communication"

    def __init__(self, bridge: Optional[WhatsAppBridge] = None) -> None:
        super().__init__()
        self.bridge = bridge or WhatsAppBridge()

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        recipient = str(args.get("recipient", "")).strip()
        message = str(args.get("message", ""))
        resolve_only = bool(args.get("resolve_only", False))

        if not recipient:
            raise RecipientUnresolved("no recipient given; nothing sent")
        if not message.strip() and not resolve_only:
            raise ToolError("refusing to send an empty message")

        ok, detail = self.bridge.health()
        if not ok:
            raise BridgeUnavailable(f"{detail}; nothing sent")

        # A raw JID is taken at face value; anything else must resolve to
        # exactly one conversation.
        if "@" in recipient:
            match = ChatMatch(jid=recipient, name=recipient)
        else:
            match = self.bridge.resolve_jid(recipient)

        if resolve_only or ctx.dry_run:
            return ToolResult.success(
                self.name,
                output={"jid": match.jid, "name": match.name, "sent": False},
                observation=(
                    f"would send to {match.name} <{match.jid}> - NOT sent "
                    f"({len(message)} chars)"
                ),
            )

        result = self.bridge.send(match.jid, message)
        return ToolResult.success(
            self.name,
            output={"jid": match.jid, "name": match.name, "sent": True, **result},
            observation=f"sent {len(message)} chars to {match.name} <{match.jid}>",
        )


def _main(argv: Optional[Sequence[str]] = None) -> int:  # pragma: no cover - CLI
    """`python -m jarvis.tools.whatsapp --describe` - the setup verifier."""
    import argparse

    parser = argparse.ArgumentParser(description="Inspect the local WhatsApp bridge")
    parser.add_argument("--describe", action="store_true", help="report what it exposes")
    parser.add_argument("--find", metavar="NAME", help="list matching chats")
    args = parser.parse_args(argv)

    bridge = WhatsAppBridge()
    if args.find:
        for match in bridge.find_chats(args.find):
            print(match)
        return 0

    report = bridge.describe()
    print(json.dumps(report, indent=2, default=str))
    ok, detail = bridge.health()
    print(f"\nhealth: {'OK' if ok else 'NOT READY'} - {detail}")
    return 0 if ok else 1


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(_main())
