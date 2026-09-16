"""The OpenRouter provider: configuration, timeouts, and honest failures.

Nothing here talks to OpenRouter. The suite runs offline by policy
(`tests/conftest.py`), so the transport is faked and what is tested is the
part that is ours: when the provider declares itself usable, what it does
with a slow call, and what it refuses to pass off as an answer.
"""

from __future__ import annotations

import asyncio

import pytest

from jarvis.brain.models import (
    Capability,
    Completion,
    Message,
    ModelRouter,
    ModelUnavailable,
    OpenRouterProvider,
    ProviderTimeout,
    Status,
    Tier,
)

KEY = "sk-or-v1-0000000000000000000000000000000000000000000000000000000000000000"


def provider(**kwargs) -> OpenRouterProvider:
    kwargs.setdefault("api_key", KEY)
    kwargs.setdefault("model", "openai/gpt-4o-mini")
    return OpenRouterProvider(**kwargs)


# ---- configuration ---------------------------------------------------------


@pytest.mark.asyncio
async def test_a_missing_key_is_misconfigured_not_unavailable():
    """Two different problems with two different fixes."""
    p = OpenRouterProvider(api_key="", model="openai/gpt-4o-mini")

    assert await p.status() is Status.MISCONFIGURED
    assert "OPENROUTER_API_KEY" in p.detail


@pytest.mark.asyncio
async def test_a_key_of_the_wrong_shape_is_named_as_such():
    p = OpenRouterProvider(api_key="sk-proj-not-openrouter", model="m")

    assert await p.status() is Status.MISCONFIGURED
    assert "does not look like" in p.detail


@pytest.mark.asyncio
async def test_no_model_is_refused_rather_than_guessed():
    """OpenRouter's catalog moves; a guessed id is a 404 dressed as an outage."""
    p = OpenRouterProvider(api_key=KEY, model="")

    assert await p.status() is Status.MISCONFIGURED
    assert "OPENROUTER_MODEL" in p.detail


@pytest.mark.asyncio
async def test_key_and_model_present_is_available():
    p = provider()

    assert await p.status() is Status.AVAILABLE
    assert await p.available() is True


def test_configuration_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-5")

    p = OpenRouterProvider()

    assert p.api_key == KEY
    assert p.model == "anthropic/claude-sonnet-5"


def test_explicit_arguments_beat_the_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "from/env")

    assert OpenRouterProvider(api_key=KEY, model="from/call").model == "from/call"


# ---- the latency guard -----------------------------------------------------


@pytest.mark.asyncio
async def test_a_slow_provider_raises_rather_than_hanging_the_turn():
    p = provider(timeout=0.05)

    class SlowClient:
        class chat:
            class completions:
                @staticmethod
                async def create(**kwargs):
                    await asyncio.sleep(5)

    p._client = SlowClient()

    with pytest.raises(ProviderTimeout) as caught:
        await p.complete([Message(role="user", content="hello")])

    assert "did not answer within" in str(caught.value)


@pytest.mark.asyncio
async def test_the_timeout_is_bounded_by_the_configured_value():
    p = provider(timeout=0.05)

    class SlowClient:
        class chat:
            class completions:
                @staticmethod
                async def create(**kwargs):
                    await asyncio.sleep(5)

    p._client = SlowClient()

    started = asyncio.get_event_loop().time()
    with pytest.raises(ProviderTimeout):
        await p.complete([Message(role="user", content="hello")])
    elapsed = asyncio.get_event_loop().time() - started

    assert elapsed < 1.0, f"the 50ms timeout took {elapsed:.2f}s to fire"


@pytest.mark.asyncio
async def test_a_timeout_fails_over_to_another_provider():
    """The graceful fallback is the router's existing failover, not a fake answer."""

    class Slow(OpenRouterProvider):
        async def complete(self, *a, **kw):
            raise ProviderTimeout("openrouter did not answer within 45s")

    class Working(OpenRouterProvider):
        name = "working"

        async def complete(self, *a, **kw):
            return Completion(text="real answer", provider="working", model="m",
                              tier=Tier.DEEP)

    router = ModelRouter(providers=[Slow(api_key=KEY, model="m"),
                                    Working(api_key=KEY, model="m")])
    await router.refresh_availability()

    result = await router.complete([Message(role="user", content="hi")],
                                   capability=Capability.TEXT, tier=Tier.DEEP)

    assert result.text == "real answer"
    assert router.availability["openrouter"] is False


# ---- what it refuses to call an answer -------------------------------------


@pytest.mark.asyncio
async def test_an_empty_choices_body_is_an_error_not_a_blank_answer():
    """OpenRouter returns 200 with an error body when a vendor refuses.

    Passing that on as empty text would hand the planner a blank plan and
    report success.
    """
    p = provider()

    class ErrorBody:
        choices = []
        error = "upstream refused"

    class Client:
        class chat:
            class completions:
                @staticmethod
                async def create(**kwargs):
                    return ErrorBody()

    p._client = Client()

    with pytest.raises(ModelUnavailable) as caught:
        await p.complete([Message(role="user", content="hello")])

    assert "upstream refused" in str(caught.value)


@pytest.mark.asyncio
async def test_a_normal_response_is_returned_with_its_accounting():
    p = provider()

    class Message_:
        content = "the answer"

    class Choice:
        message = Message_()

    class Usage:
        prompt_tokens, completion_tokens = 11, 22

    class Response:
        choices = [Choice()]
        usage = Usage()

    class Client:
        class chat:
            class completions:
                @staticmethod
                async def create(**kwargs):
                    return Response()

    p._client = Client()

    completion = await p.complete([Message(role="user", content="hello")])

    assert completion.text == "the answer"
    assert completion.provider == "openrouter"
    assert completion.tokens_in == 11 and completion.tokens_out == 22
    assert completion.latency_ms >= 0


# ---- registration ----------------------------------------------------------


def test_the_default_router_registers_it_without_a_key():
    """Registering costs nothing: with no key it never becomes a candidate."""
    from jarvis.brain.models import build_default_router

    names = [p.name for p in build_default_router().providers]

    assert "openrouter" in names


@pytest.mark.asyncio
async def test_an_unconfigured_openrouter_never_becomes_a_candidate():
    router = ModelRouter(providers=[OpenRouterProvider(api_key="", model="")])
    await router.refresh_availability()

    assert router.availability["openrouter"] is False
    with pytest.raises(ModelUnavailable):
        await router.complete([Message(role="user", content="hi")])
