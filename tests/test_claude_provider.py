"""The Claude provider's request shape, checked without a key or network.

Written 2026-10-08 when the provider was found sending `temperature` (which
current Claude models reject with a 400) to a previous-generation model.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from jarvis.brain import models
from jarvis.brain.models import AnthropicProvider, Message, ModelUnavailable


def fake_response(text="hello", stop_reason="end_turn", category=None, model="claude-opus-5-5"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=category) if category else None,
        model=model,
        usage=SimpleNamespace(input_tokens=10, output_tokens=20),
    )


def provider_with(responses, monkeypatch=None):
    p = AnthropicProvider(api_key="sk-ant-test")
    sent = []

    async def stream(kwargs):
        sent.append(dict(kwargs))
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    p._stream = stream
    return p, sent


def run(coro):
    return asyncio.run(coro)


MSGS = [Message(role="system", content="be brief"), Message(role="user", content="plan it")]


def test_request_uses_current_model_effort_and_no_sampling_params():
    p, sent = provider_with([fake_response()])
    completion = run(p.complete(MSGS, None, 2048, 0.3))
    body = sent[0]
    assert body["model"] == "claude-opus-5-5"
    assert "temperature" not in body and "top_p" not in body
    assert body["output_config"] == {"effort": "medium"}
    assert body["max_tokens"] >= models.MIN_CLAUDE_MAX_TOKENS  # thinking counts toward it
    assert body["system"] == "be brief"
    assert body["messages"] == [{"role": "user", "content": "plan it"}]
    assert completion.text == "hello"  # thinking blocks are not part of the answer


def test_refusal_fallback_is_on_by_default():
    p, sent = provider_with([fake_response()])
    run(p.complete(MSGS))
    assert sent[0]["fallbacks"] == "default"
    assert sent[0]["betas"] == [models.CLAUDE_FALLBACK_BETA]


def test_fallback_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("JARVIS_CLAUDE_FALLBACKS", "0")
    p, sent = provider_with([fake_response()])
    run(p.complete(MSGS))
    assert "fallbacks" not in sent[0] and sent[0]["betas"] == []


def test_per_call_effort_for_long_documents():
    p, sent = provider_with([fake_response()])
    run(p.complete(MSGS, None, 32000, 0.3, effort="high"))
    assert sent[0]["output_config"] == {"effort": "high"} and sent[0]["max_tokens"] == 32000


def test_model_and_effort_from_environment(monkeypatch):
    monkeypatch.setenv("JARVIS_CLAUDE_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("JARVIS_CLAUDE_EFFORT", "low")
    p = AnthropicProvider(api_key="sk-ant-test")
    assert (p.model, p.effort) == ("claude-sonnet-5-5", "low")


def test_refusal_raises_so_the_router_tries_another_provider():
    p, _ = provider_with([fake_response(stop_reason="refusal", category="cyber")])
    with pytest.raises(ModelUnavailable, match="cyber"):
        run(p.complete(MSGS))


def test_rejected_fallback_option_retries_once_without_it():
    import anthropic
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    bad = anthropic.BadRequestError(
        "fallbacks: unknown parameter", response=httpx2.Response(400, request=request), body=None
    )
    p, sent = provider_with([bad, fake_response(text="ok")])
    assert run(p.complete(MSGS)).text == "ok"
    assert "fallbacks" in sent[0] and "fallbacks" not in sent[1]


def test_other_bad_requests_are_not_retried():
    import anthropic
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    bad = anthropic.BadRequestError("prompt too long", response=httpx2.Response(400, request=request), body=None)
    p, sent = provider_with([bad])
    with pytest.raises(anthropic.BadRequestError):
        run(p.complete(MSGS))
    assert len(sent) == 1
