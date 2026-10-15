"""JARVIS as an MCP server, so Hermes (or any MCP client) can ask JARVIS to act.

`python -m jarvis.mcp_server` speaks MCP over stdio (one JSON message per line)
and exposes two tools:

- `jarvis_command(text)`: run one command through the *running* JARVIS, the
  same way typing it into the HUD would;
- `jarvis_status()`: is JARVIS up, and what does it report.

Why a bridge to the running JARVIS instead of importing its tools: every
command then passes through JARVIS's own front door - the fast path, the
permission policy, the emergency stop, the payment block and the approval
prompts. Hermes gets JARVIS's abilities and none of its own power to skip
JARVIS's rules. If JARVIS is not running, the tools say so; they never start
a second, unguarded copy.

The protocol is spoken directly (about forty lines) rather than through the
`mcp` package: the copy in this machine's system Python was left half-upgraded
and does not import, and a bridge should not depend on that. stdout carries
only protocol; anything else goes to stderr.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, TextIO

DEFAULT_HUD_URL = "http://127.0.0.1:8787"
CLIENT_NAME = "hermes-mcp"
DEFAULT_PROTOCOL = "2025-06-18"
#: A command can wait on a person's approval or a slow model, so allow a while.
COMMAND_TIMEOUT_S = 180.0
STATUS_TIMEOUT_S = 5.0
MAX_COMMAND_CHARS = 2000


def hud_url() -> str:
    return os.environ.get("JARVIS_HUD_URL", DEFAULT_HUD_URL).rstrip("/")


def _request(path: str, payload: Optional[Dict[str, Any]], timeout: float) -> Dict[str, Any]:
    url = hud_url() + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"X-Jarvis-Client": CLIENT_NAME}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:300]
        return {"ok": False, "error": f"JARVIS answered HTTP {e.code}: {detail}"}
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        return {"ok": False, "error": f"JARVIS is not reachable at {hud_url()} ({type(e).__name__}). Start JARVIS first."}
    try:
        parsed = json.loads(body)
    except ValueError:
        return {"ok": False, "error": f"JARVIS sent something that is not JSON: {body[:200]!r}"}
    return parsed if isinstance(parsed, dict) else {"ok": True, "result": parsed}


def run_command(text: Any) -> Dict[str, Any]:
    text = (text or "").strip() if isinstance(text, str) else ""
    if not text:
        return {"ok": False, "error": "empty command"}
    if len(text) > MAX_COMMAND_CHARS:
        return {"ok": False, "error": f"command too long (max {MAX_COMMAND_CHARS} characters)"}
    return _request("/api/command", {"text": text, "label": CLIENT_NAME}, COMMAND_TIMEOUT_S)


def read_status() -> Dict[str, Any]:
    return _request("/health", None, STATUS_TIMEOUT_S)


def jarvis_command(text: Any) -> str:
    result = run_command(text)
    if result.get("ok") is False:
        return f"JARVIS did not do it: {result.get('error', 'unknown error')}"
    return str(result.get("result") or result)


def jarvis_status() -> str:
    result = read_status()
    if result.get("ok") is False:
        return f"JARVIS is not available: {result.get('error', 'unknown error')}"
    return json.dumps(result)[:1500]


TOOLS = [
    {
        "name": "jarvis_command",
        "description": (
            "Ask the running JARVIS to do one thing, in plain language. Examples: "
            "'open notepad', 'play some music', 'search google for X', 'set volume to 30', "
            "'take a screenshot'. JARVIS applies its own permission rules; a risky action may "
            "be refused or wait for the owner's approval. Returns JARVIS's reply, including "
            "whether each step was verified."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "The command, in plain language"}},
            "required": ["text"],
        },
    },
    {
        "name": "jarvis_status",
        "description": "Report whether JARVIS is running and what it says about itself.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

_HANDLERS = {
    "jarvis_command": lambda args: jarvis_command(args.get("text")),
    "jarvis_status": lambda args: jarvis_status(),
}


def _error(message_id: Any, code: int, text: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": text}}


def handle(message: Any) -> Optional[Dict[str, Any]]:
    """One JSON-RPC message in, the reply out (None for notifications)."""
    if not isinstance(message, dict):
        return _error(None, -32600, "invalid request")
    message_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}
    if message_id is None:  # notification, e.g. notifications/initialized
        return None
    if method == "initialize":
        version = params.get("protocolVersion") if isinstance(params, dict) else None
        result = {
            "protocolVersion": version or DEFAULT_PROTOCOL,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "jarvis", "version": "1.0.0"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name = params.get("name") if isinstance(params, dict) else None
        arguments = (params.get("arguments") if isinstance(params, dict) else None) or {}
        handler = _HANDLERS.get(name)
        if handler is None:
            return _error(message_id, -32602, f"unknown tool: {name!r}")
        text = handler(arguments if isinstance(arguments, dict) else {})
        failed = text.startswith(("JARVIS did not do it", "JARVIS is not available"))
        result = {"content": [{"type": "text", "text": text}], "isError": failed}
    else:
        return _error(message_id, -32601, f"method not found: {method}")
    return {"jsonrpc": "2.0", "id": message_id, "result": result}


def serve(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            reply: Optional[Dict[str, Any]] = _error(None, -32700, "parse error")
        else:
            try:
                reply = handle(message)
            except Exception as e:  # never let one bad message end the session
                print(f"jarvis mcp: {type(e).__name__}: {e}", file=sys.stderr)
                reply = _error(message.get("id") if isinstance(message, dict) else None, -32603, "internal error")
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()


def main() -> None:
    serve()


if __name__ == "__main__":
    main()
