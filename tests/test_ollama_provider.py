"""Ollama as the preferred local brain, and pinning it in VRAM.

Unit tests use a fake client. The `live` tests talk to the real Ollama on
this machine and are skipped when it is not running, so they prove the wire
format against the actual server rather than against our own assumptions.
"""

from __future__ import annotations

import json
import urllib.request
from types import SimpleNamespace

import pytest

from jarvis.brain.models import (
    LMStudioProvider,
    ModelRouter,
    OllamaProvider,
    Status,
    _keep_alive_value,
    build_default_router,
)


class FakeModels:
    def __init__(self, ids, fail=False):
        self.ids, self.fail = ids, fail

    async def list(self):
        if self.fail:
            raise ConnectionError("refused")
        return SimpleNamespace(data=[SimpleNamespace(id=i) for i in self.ids])


def provider_with(ids, fail=False, model="qwen3:4b-instruct"):
    p = OllamaProvider(model=model)
    p._client = SimpleNamespace(models=FakeModels(ids, fail))
    return p


# ---- status ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_configured_model_installed_is_used_even_if_not_first():
    p = provider_with(["qwen3:8b", "nomic-embed-text:latest", "qwen3:4b-instruct"])
    assert await p.status() is Status.AVAILABLE
    assert p.model == "qwen3:4b-instruct"


@pytest.mark.asyncio
async def test_missing_model_falls_back_to_an_installed_chat_model():
    p = provider_with(["nomic-embed-text:latest", "qwen3:8b"], model="llama9:1b")
    assert await p.status() is Status.AVAILABLE
    assert p.model == "qwen3:8b"
    assert "not installed" in p.detail


@pytest.mark.asyncio
async def test_only_embedding_models_is_unsupported_and_says_what_to_pull():
    p = provider_with(["nomic-embed-text:latest"])
    assert await p.status() is Status.UNSUPPORTED
    assert "ollama pull qwen3:4b-instruct" in p.detail


@pytest.mark.asyncio
async def test_server_down_is_unavailable():
    p = provider_with([], fail=True)
    assert await p.status() is Status.UNAVAILABLE


# ---- residency ---------------------------------------------------------------


def test_native_url_strips_v1():
    assert OllamaProvider(base_url="http://localhost:11434/v1").native_url == "http://localhost:11434"
    assert OllamaProvider(base_url="http://h:1/v1/").native_url == "http://h:1"
    assert OllamaProvider(base_url="http://h:1").native_url == "http://h:1"


@pytest.mark.parametrize("raw, value", [("-1", -1), ("0", 0), ("30m", "30m"), (" 300 ", 300)])
def test_keep_alive_value(raw, value):
    assert _keep_alive_value(raw) == value


class Recorder(OllamaProvider):
    def __init__(self):
        super().__init__(keep_alive="-1")
        self.sent = []

    async def _set_residency(self, keep_alive):
        self.sent.append(keep_alive)
        return True


@pytest.mark.asyncio
async def test_pin_sends_keep_alive_and_release_sends_zero():
    p = Recorder()
    assert await p.pin()
    assert await p.release()
    assert p.sent == [-1, 0]


@pytest.mark.asyncio
async def test_router_pins_and_releases_only_available_residency_providers():
    pinned, other = Recorder(), LMStudioProvider()
    down = Recorder()
    down.name = "ollama-down"
    router = ModelRouter(providers=[pinned, other, down])
    router._availability = {"ollama": True, "lmstudio": True, "ollama-down": False}

    assert await router.pin_local() == ["ollama"]
    assert await router.release_local() == ["ollama"]
    assert pinned.sent == [-1, 0]
    assert down.sent == []


@pytest.mark.asyncio
async def test_unreachable_server_pin_returns_false_not_raises():
    p = OllamaProvider(base_url="http://127.0.0.1:9/v1")
    assert await p.pin() is False


# ---- registration ------------------------------------------------------------


def test_default_router_prefers_ollama_then_lmstudio():
    names = [p.name for p in build_default_router().providers]
    assert names.index("ollama") < names.index("lmstudio")


def test_ollama_can_be_disabled_by_config(monkeypatch):
    from jarvis.config import Config

    monkeypatch.setenv("JARVIS_OLLAMA", "0")
    names = [p.name for p in build_default_router(config=Config(env_file="__none__")).providers]
    assert "ollama" not in names


def test_config_reads_the_settings_yaml_section(monkeypatch):
    from jarvis.config import Config

    for key in ("JARVIS_OLLAMA", "JARVIS_OLLAMA_MODEL", "JARVIS_OLLAMA_BASE_URL", "JARVIS_OLLAMA_KEEP_ALIVE"):
        monkeypatch.delenv(key, raising=False)
    cfg = Config(env_file="__none__", config_file="__none__")
    cfg.settings = {"ollama": {"model": "qwen3:8b", "keep_alive": "30m"}}
    got = cfg.get_ollama_config()
    assert got["model"] == "qwen3:8b"
    assert got["keep_alive"] == "30m"
    assert got["base_url"] == "http://localhost:11434/v1"
    assert got["enabled"] is True


def test_env_overrides_settings_yaml(monkeypatch):
    from jarvis.config import Config

    monkeypatch.setenv("JARVIS_OLLAMA_MODEL", "qwen3:8b")
    cfg = Config(env_file="__none__", config_file="__none__")
    cfg.settings = {"ollama": {"model": "qwen3:4b-instruct"}}
    assert cfg.get_ollama_config()["model"] == "qwen3:8b"


# ---- live: the real server on this machine ----------------------------------


def _ollama_has(model: str) -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1) as r:
            return any(m["name"] == model for m in json.load(r)["models"])
    except Exception:
        return False


live = pytest.mark.skipif(
    not _ollama_has("qwen3:4b-instruct"), reason="Ollama with qwen3:4b-instruct not running"
)


def _loaded() -> list:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=2) as r:
        return [m["name"] for m in json.load(r)["models"]]


@live
@pytest.mark.asyncio
async def test_live_status_and_completion():
    from jarvis.brain.models import Message

    p = OllamaProvider()
    assert await p.status() is Status.AVAILABLE
    done = await p.complete([Message(role="user", content="Reply with the single word: pong")], max_tokens=5, temperature=0)
    assert "pong" in done.text.lower()
    assert done.provider == "ollama"


@live
@pytest.mark.asyncio
async def test_live_pin_loads_and_release_unloads():
    p = OllamaProvider()
    assert await p.pin()
    assert "qwen3:4b-instruct" in _loaded()
    assert await p.release()
    assert "qwen3:4b-instruct" not in _loaded()
