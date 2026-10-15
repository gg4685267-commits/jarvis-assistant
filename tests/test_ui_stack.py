"""The Stack panel's data: metadata only, cheap, and honest when things are down."""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from jarvis.ui import stack


@pytest.fixture(autouse=True)
def _fresh_cache():
    stack._cache.update(at=0.0, key=None, value=None)


def make_vault(tmp_path):
    vault = tmp_path / "vault"
    (vault / "REA").mkdir(parents=True, exist_ok=True)
    (vault / "Lessons").mkdir(exist_ok=True)
    (vault / ".obsidian").mkdir(exist_ok=True)
    (vault / ".obsidian" / "workspace.md").write_text("hidden", encoding="utf-8")
    (vault / "REA" / "old.md").write_text("SECRET-CONTENT-1", encoding="utf-8")
    (vault / "Lessons" / "new.md").write_text("SECRET-CONTENT-2", encoding="utf-8")
    (vault / "readme.txt").write_text("not a note", encoding="utf-8")
    os.utime(vault / "REA" / "old.md", (1000, 1000))
    os.utime(vault / "Lessons" / "new.md", (2000, 2000))
    return vault


def collect(tmp_path, **overrides):
    kwargs = dict(
        vault=make_vault(tmp_path),
        hermes_binary=tmp_path / "hermes.exe",
        hermes_config=tmp_path / "config.yaml",
        rea_tools=tmp_path / "tools",
        colibri_url="",
        ttl=0.0,
    )
    kwargs.update(overrides)
    return stack.collect_stack(**kwargs)


def test_vault_counts_notes_newest_first_and_skips_hidden_folders(tmp_path):
    vault = collect(tmp_path)["vault"]
    assert vault["exists"] and vault["notes"] == 2
    assert [n["name"] for n in vault["recent"]] == ["new", "old"]
    assert vault["recent"][0]["folder"] == "Lessons"


def test_note_contents_never_appear_in_the_result(tmp_path):
    text = json.dumps(collect(tmp_path))
    assert "SECRET-CONTENT" not in text and "hidden" not in text


def test_missing_vault_is_reported_not_raised(tmp_path):
    result = collect(tmp_path, vault=tmp_path / "nope")
    assert result["vault"] == {"path": str(tmp_path / "nope"), "exists": False, "notes": 0, "recent": []}


def test_hermes_reports_only_server_names_never_credentials(tmp_path):
    (tmp_path / "hermes.exe").write_text("x")
    (tmp_path / "config.yaml").write_text(
        "api_key: sk-VERYSECRET123456\nmcp_servers:\n  rea:\n    command: cmd\n    env: {TOKEN: abc-SECRET}\n  jarvis:\n    command: py\n",
        encoding="utf-8",
    )
    result = collect(tmp_path)
    assert result["hermes"] == {"installed": True, "mcp_servers": ["jarvis", "rea"]}
    assert "SECRET" not in json.dumps(result)


def test_broken_hermes_config_degrades_quietly(tmp_path):
    (tmp_path / "config.yaml").write_text("mcp_servers: [unclosed", encoding="utf-8")
    assert collect(tmp_path)["hermes"]["mcp_servers"] == []


def test_rea_tools_are_detected_from_disk(tmp_path):
    tools = tmp_path / "tools"
    (tools / "jdk-21.0.1").mkdir(parents=True)
    (tools / "ghidra_12.1.4_PUBLIC").mkdir()
    assert collect(tmp_path)["rea"] == {"jdk": True, "ghidra": True, "jadx": False}
    (tools / "jadx-headless-mcp-0.7.1-all.jar").write_bytes(b"x")
    stack._cache.update(at=0.0, key=None, value=None)
    assert collect(tmp_path)["rea"]["jadx"] is True


class Health(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()


def test_colibri_up_down_and_unconfigured(tmp_path):
    assert collect(tmp_path)["colibri"] == {"configured": False, "up": False}
    server = HTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert collect(tmp_path, colibri_url=f"http://127.0.0.1:{server.server_port}/v1")["colibri"] == \
            {"configured": True, "up": True}
    finally:
        server.shutdown()
    assert collect(tmp_path, colibri_url="http://127.0.0.1:9/v1")["colibri"] == {"configured": True, "up": False}


def test_result_is_cached_so_polling_stays_cheap(tmp_path):
    first = collect(tmp_path, ttl=60.0)
    (tmp_path / "vault" / "Lessons" / "later.md").write_text("x", encoding="utf-8")
    again = collect(tmp_path, ttl=60.0)
    assert again is first and again["vault"]["notes"] == 2


def test_the_endpoint_serves_it():
    from starlette.testclient import TestClient

    from jarvis.ui.server import create_app

    body = TestClient(create_app()).get("/api/stack").json()
    assert body["ok"] is True
    assert set(body) >= {"vault", "hermes", "rea", "colibri"}
