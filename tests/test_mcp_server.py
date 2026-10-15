"""The Hermes -> JARVIS bridge goes through JARVIS's own HTTP front door."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from jarvis import mcp_server


class FakeHud(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *args):  # keep test output quiet
        pass

    def _reply(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        FakeHud.seen.append(("GET", self.path, self.headers.get("X-Jarvis-Client"), None))
        self._reply(200, {"status": "ok", "phase": "idle"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        FakeHud.seen.append(("POST", self.path, self.headers.get("X-Jarvis-Client"), body))
        if not self.headers.get("X-Jarvis-Client"):
            return self._reply(403, {"ok": False, "error": "forbidden"})
        self._reply(200, {"ok": True, "result": f"Done. All 1 steps verified. {body['text']}"})


@pytest.fixture()
def hud(monkeypatch):
    FakeHud.seen = []
    server = HTTPServer(("127.0.0.1", 0), FakeHud)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("JARVIS_HUD_URL", f"http://127.0.0.1:{server.server_port}")
    yield server
    server.shutdown()


def test_command_reaches_the_hud_with_the_client_header(hud):
    result = mcp_server.run_command("set volume to 30")
    assert result["ok"] is True
    method, path, client, body = FakeHud.seen[-1]
    assert (method, path) == ("POST", "/api/command")
    assert client == "hermes-mcp", "the HUD refuses commands without X-Jarvis-Client"
    assert body["text"] == "set volume to 30"


def test_tool_returns_jarvis_reply_text(hud):
    reply = mcp_server.jarvis_command("take a screenshot")
    assert reply.startswith("Done. All 1 steps verified.")


def test_status_reads_health(hud):
    assert "idle" in mcp_server.jarvis_status()
    assert FakeHud.seen[-1][1] == "/health"


def test_jarvis_down_is_reported_not_started(monkeypatch):
    monkeypatch.setenv("JARVIS_HUD_URL", "http://127.0.0.1:9")  # nothing listens here
    reply = mcp_server.jarvis_command("open notepad")
    assert reply.startswith("JARVIS did not do it")
    assert "not reachable" in reply and "Start JARVIS first" in reply
    assert mcp_server.jarvis_status().startswith("JARVIS is not available")


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_command_is_refused_before_any_request(hud, text):
    assert mcp_server.run_command(text)["ok"] is False
    assert FakeHud.seen == []


def test_oversized_command_is_refused(hud):
    assert mcp_server.run_command("x" * 2001)["ok"] is False
    assert FakeHud.seen == []


def test_exposes_exactly_two_tools():
    reply = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert {t["name"] for t in reply["result"]["tools"]} == {"jarvis_command", "jarvis_status"}


def test_initialize_echoes_the_clients_protocol_version():
    reply = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                               "params": {"protocolVersion": "2025-03-26"}})
    assert reply["result"]["protocolVersion"] == "2025-03-26"
    assert "tools" in reply["result"]["capabilities"]


def test_notifications_get_no_reply():
    assert mcp_server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_unknown_tool_and_method_are_protocol_errors():
    assert mcp_server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                              "params": {"name": "format_c"}})["error"]["code"] == -32602
    assert mcp_server.handle({"jsonrpc": "2.0", "id": 3, "method": "nope"})["error"]["code"] == -32601


def test_tool_call_marks_a_down_jarvis_as_an_error(monkeypatch):
    monkeypatch.setenv("JARVIS_HUD_URL", "http://127.0.0.1:9")
    reply = mcp_server.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                               "params": {"name": "jarvis_command", "arguments": {"text": "open notepad"}}})
    assert reply["result"]["isError"] is True


def test_real_subprocess_speaks_clean_protocol_on_stdout(tmp_path):
    """The whole stdio loop, as Hermes would run it: only JSON lines on stdout."""
    import subprocess
    import sys
    from pathlib import Path

    src = str(Path(mcp_server.__file__).resolve().parents[1])
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "jarvis.mcp_server"],
        input="\n".join(json.dumps(m) for m in lines) + "\nnot json\n",
        capture_output=True, text=True, timeout=30, env={**__import__("os").environ, "PYTHONPATH": src},
    )
    out = [json.loads(x) for x in proc.stdout.splitlines()]
    assert [o.get("id") for o in out] == [1, 2, None]  # init, list, then the parse error for "not json"
    assert out[2]["error"]["code"] == -32700
    assert len(out[1]["result"]["tools"]) == 2
