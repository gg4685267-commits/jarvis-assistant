"""colibri is an opt-in local fallback: registered only when configured, after Ollama."""

from jarvis.brain.models import ColibriProvider, OllamaProvider, build_default_router


def _names(router):
    return [p.name for p in router.providers]


def test_colibri_absent_unless_configured(monkeypatch):
    monkeypatch.delenv("JARVIS_COLIBRI_BASE_URL", raising=False)
    assert "colibri" not in _names(build_default_router())


def test_colibri_registered_from_env_and_after_ollama(monkeypatch):
    monkeypatch.setenv("JARVIS_COLIBRI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("JARVIS_COLIBRI_MODEL", "qwen3.6-colibri")
    names = _names(build_default_router())
    assert "colibri" in names
    assert names.index("ollama") < names.index("colibri"), "Ollama stays the fast path"


def test_colibri_is_a_local_openai_compatible_provider():
    provider = ColibriProvider()
    assert provider.local is True
    assert provider.base_url == "http://127.0.0.1:8000/v1"
    assert isinstance(provider, OllamaProvider.__mro__[1])  # the OpenAI-compatible base
