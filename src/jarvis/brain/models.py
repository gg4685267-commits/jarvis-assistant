"""Provider-independent model layer with task-based routing.

The system never names a vendor. It asks for a *capability* at a *tier* and the
router picks whatever provider is actually available. That means the same code
runs on a local 7B, on a cloud model, or on both, and degrades honestly when a
provider is missing rather than crashing.

Routing policy, given a 6GB GPU:
- FAST work (intent classification, short answers) prefers local: it is free
  and a 7B is good enough.
- DEEP work (multi-step planning over 27 tools) prefers cloud: small local
  models produce broken plans, and a broken plan is worse than a slow one.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger("jarvis.brain.models")


class Capability(str, Enum):
    """What kind of model is needed."""

    TEXT = "text"
    VISION = "vision"
    EMBEDDING = "embedding"
    SPEECH_TO_TEXT = "speech_to_text"
    TEXT_TO_SPEECH = "text_to_speech"


class Tier(str, Enum):
    """How hard the thinking is."""

    FAST = "fast"  # cheap, low latency, simple judgement
    DEEP = "deep"  # multi-step reasoning, planning, code


@dataclass
class Message:
    role: str  # system | user | assistant
    content: str


@dataclass
class Completion:
    """A model response, with provenance so the HUD can show what answered."""

    text: str
    provider: str
    model: str
    tier: Tier
    latency_ms: float = 0.0
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)


class ModelUnavailable(RuntimeError):
    """No provider could serve the request."""


class Status(str, Enum):
    """Why a provider can or cannot be used, distinguished precisely.

    "Not working" is four different problems with four different fixes, and
    collapsing them into a boolean is what makes a local setup frustrating to
    debug. A server that is up but serving only an embedding model is not
    "unavailable"; it is UNSUPPORTED, and the fix is to load a chat model.
    """

    AVAILABLE = "available"          # ready to serve requests
    UNAVAILABLE = "unavailable"      # nothing listening / cannot connect
    MISCONFIGURED = "misconfigured"  # reachable but no usable credentials
    UNSUPPORTED = "unsupported"      # reachable, but cannot do what is asked

    @property
    def usable(self) -> bool:
        return self is Status.AVAILABLE


class Provider(ABC):
    """One model backend."""

    name: str = ""
    capabilities: tuple[Capability, ...] = (Capability.TEXT,)
    #: True when inference happens on this machine
    local: bool = False

    #: Set by status() so callers can explain a failure, not just report one.
    detail: str = ""

    @abstractmethod
    async def available(self) -> bool:
        """Whether this provider can currently be used."""

    async def status(self) -> "Status":
        """Precise reason this provider is or is not usable."""
        return Status.AVAILABLE if await self.available() else Status.UNAVAILABLE

    @abstractmethod
    async def complete(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
        **options: Any,
    ) -> Completion:
        """Produce a completion."""

    def supports(self, capability: Capability) -> bool:
        return capability in self.capabilities


class LMStudioProvider(Provider):
    """Local models served by LM Studio's OpenAI-compatible endpoint."""

    name = "lmstudio"
    local = True
    capabilities = (Capability.TEXT,)

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1234/v1",
        model: str = "qwen2.5-7b-instruct",
    ):
        self.base_url = base_url
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key="not-needed", base_url=self.base_url)
        return self._client

    async def available(self) -> bool:
        return (await self.status()) is Status.AVAILABLE

    async def status(self) -> Status:
        """Distinguish "server down" from "server up, but no chat model".

        An embedding-only server answers /v1/models happily and then fails
        every completion, so capability is checked here rather than discovered
        at the first real request.
        """
        try:
            served = [m.id for m in (await self._get_client().models.list()).data]
        except Exception as e:
            self.detail = f"no server at {self.base_url} ({type(e).__name__})"
            return Status.UNAVAILABLE

        chat = [m for m in served if "embed" not in m.lower()]
        if not chat:
            self.detail = (
                f"server up, but only embedding models loaded ({', '.join(served) or 'none'}); "
                "load a chat model"
            )
            return Status.UNSUPPORTED

        # Follow whatever is actually loaded rather than a stale config name.
        if self.model not in chat:
            self.detail = f"configured model not loaded; using {chat[0]}"
            self.model = chat[0]
        else:
            self.detail = f"serving {self.model}"
        return Status.AVAILABLE

    async def complete(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Completion:
        import time

        started = time.perf_counter()
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
        # Constrained decoding beats parsing hope: a schema makes malformed
        # output impossible rather than merely recoverable.
        if response_format:
            kwargs["response_format"] = response_format

        response = await self._get_client().chat.completions.create(**kwargs)
        message = response.choices[0].message

        calls = []
        for call in getattr(message, "tool_calls", None) or []:
            import json

            calls.append(
                {
                    "id": call.id,
                    "name": call.function.name,
                    "args": json.loads(call.function.arguments or "{}"),
                }
            )

        usage = getattr(response, "usage", None)
        return Completion(
            text=message.content or "",
            provider=self.name,
            model=self.model,
            tier=Tier.FAST,
            latency_ms=(time.perf_counter() - started) * 1000,
            tokens_in=getattr(usage, "prompt_tokens", None),
            tokens_out=getattr(usage, "completion_tokens", None),
            tool_calls=calls,
        )


def _keep_alive_value(raw: Any) -> Any:
    """Ollama takes seconds as a number or a duration string ("30m")."""
    text = str(raw).strip()
    try:
        return int(text)
    except ValueError:
        return text


class ColibriProvider(LMStudioProvider):
    """A colibri engine serving its OpenAI-compatible /v1 (the `coli` server).

    colibri streams model weights from disk, so it is slower than Ollama and is
    a *fallback for deep work*, not the fast path. (Speed on this laptop: measured
    after the first run, not assumed.) It is only
    registered when JARVIS_COLIBRI_BASE_URL is set, so nothing changes for
    users who do not run it.
    """

    name = "colibri"

    def __init__(self, base_url: str = "http://127.0.0.1:8000/v1", model: str = "qwen3.6-colibri"):
        super().__init__(base_url=base_url, model=model)


class OllamaProvider(LMStudioProvider):
    """Local models served by Ollama, through its OpenAI-compatible /v1.

    Same wire protocol as LM Studio, with two differences that matter:

    - Ollama's /v1/models lists every *installed* model, not what is loaded.
      LM Studio's "follow whatever is loaded" fallback would therefore pick an
      arbitrary installed model; here the configured one is used whenever it
      is installed, and the fallback only applies when it is not.
    - Residency is set on the native API, not /v1. `pin()` loads the model
      with `keep_alive` (-1 = until released), so the first token stays at
      the warm figure - measured 66 ms for qwen3:4b on this RTX 3050, against
      3.7 s from cold. `release()` unloads it at shutdown and gives the VRAM
      back, so pinning never outlives JARVIS.
    """

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "qwen3:4b-instruct",
        keep_alive: str = "-1",
    ):
        super().__init__(base_url=base_url, model=model)
        self.keep_alive = keep_alive

    @property
    def native_url(self) -> str:
        url = self.base_url.rstrip("/")
        return url[: -len("/v1")] if url.endswith("/v1") else url

    async def status(self) -> Status:
        try:
            installed = [m.id for m in (await self._get_client().models.list()).data]
        except Exception as e:
            self.detail = f"no server at {self.base_url} ({type(e).__name__})"
            return Status.UNAVAILABLE

        if self.model in installed:
            self.detail = f"serving {self.model}"
            return Status.AVAILABLE

        chat = [m for m in installed if "embed" not in m.lower()]
        if not chat:
            self.detail = (
                f"server up, but no chat model installed ({', '.join(installed) or 'none'}); "
                f"run: ollama pull {self.model}"
            )
            return Status.UNSUPPORTED
        self.detail = f"{self.model!r} not installed; using {chat[0]}"
        self.model = chat[0]
        return Status.AVAILABLE

    async def _set_residency(self, keep_alive: Any) -> bool:
        """POST /api/generate with no prompt: loads (or unloads) and nothing else."""
        import httpx

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(
                    f"{self.native_url}/api/generate",
                    json={"model": self.model, "keep_alive": keep_alive},
                )
            return response.status_code == 200
        except Exception as e:
            logger.debug(f"ollama residency change failed: {e}")
            return False

    async def pin(self) -> bool:
        """Keep the model in VRAM for `keep_alive` (until release by default)."""
        return await self._set_residency(_keep_alive_value(self.keep_alive))

    async def release(self) -> bool:
        """Unload now. Called at shutdown so VRAM is not held after JARVIS exits."""
        return await self._set_residency(0)


#: The cloud brain for hard work (planning, long documents). Gautam chose on
#: 2026-10-08: hard tasks go to Claude, everything else stays on the laptop.
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
#: Thinking is always on for this model and is counted in max_tokens, so a
#: small cap cuts the answer off mid-thought. Streaming keeps big caps safe.
MIN_CLAUDE_MAX_TOKENS = 16000
#: On a policy refusal the API re-runs the request on a fallback model by
#: itself. JARVIS_CLAUDE_FALLBACKS=0 turns this off.
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider(Provider):
    """Claude, for planning and writing that a small local model cannot do reliably."""

    name = "anthropic"
    local = False
    capabilities = (Capability.TEXT, Capability.VISION)

    def __init__(self, api_key: Optional[str] = None, model: str = ""):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.model = model or os.getenv("JARVIS_CLAUDE_MODEL", "") or DEFAULT_CLAUDE_MODEL
        #: low | medium | high | xhigh | max. Medium keeps voice-driven planning
        #: quick; long documents ask for "high" per call.
        self.effort = os.getenv("JARVIS_CLAUDE_EFFORT", "") or "medium"
        self.fallbacks = os.getenv("JARVIS_CLAUDE_FALLBACKS", "1") != "0"
        self._client = None

    def _get_client(self):
        if self._client is None:
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic(api_key=self.api_key)
        return self._client

    async def available(self) -> bool:
        return (await self.status()) is Status.AVAILABLE

    async def status(self) -> Status:
        if not self.api_key:
            self.detail = "ANTHROPIC_API_KEY is not set"
            return Status.MISCONFIGURED
        try:
            import anthropic  # noqa: F401
        except ImportError:
            self.detail = "the anthropic package is not installed"
            return Status.UNSUPPORTED
        self.detail = f"key present, model {self.model}"
        return Status.AVAILABLE

    def _request(self, messages: List[Message], max_tokens: int, effort: Optional[str]) -> Dict[str, Any]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role in ("user", "assistant")
        ]
        # No temperature: current Claude models reject sampling parameters
        # with a 400. Effort is the control instead.
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max(int(max_tokens or 0), MIN_CLAUDE_MAX_TOKENS),
            "output_config": {"effort": effort or self.effort},
            "messages": turns or [{"role": "user", "content": "continue"}],
            "betas": [],
        }
        if system:
            kwargs["system"] = system
        if self.fallbacks:
            kwargs["betas"] = [CLAUDE_FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    async def _stream(self, kwargs: Dict[str, Any]):
        async with self._get_client().beta.messages.stream(**kwargs) as stream:
            return await stream.get_final_message()

    async def complete(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
        effort: Optional[str] = None,
    ) -> Completion:
        import time

        import anthropic

        started = time.perf_counter()
        kwargs = self._request(messages, max_tokens, effort)
        try:
            response = await self._stream(kwargs)
        except anthropic.BadRequestError as e:
            # Untested against his account when written (no key yet): if the
            # fallback option itself is what was refused, ask once without it.
            if "fallback" not in str(e).lower() or "fallbacks" not in kwargs:
                raise
            logger.warning("Claude refused the fallback option; retrying without it")
            kwargs.pop("fallbacks")
            kwargs["betas"] = []
            response = await self._stream(kwargs)

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise ModelUnavailable(
                f"Claude declined this request ({getattr(details, 'category', None) or 'no category given'})"
            )
        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )
        if response.stop_reason == "max_tokens":
            logger.warning(f"Claude hit max_tokens ({kwargs['max_tokens']}); the answer may be cut short")

        return Completion(
            text=text,
            provider=self.name,
            model=getattr(response, "model", None) or self.model,
            tier=Tier.DEEP,
            latency_ms=(time.perf_counter() - started) * 1000,
            tokens_in=response.usage.input_tokens,
            tokens_out=response.usage.output_tokens,
        )


class OpenAIProvider(Provider):
    """OpenAI, already used for speech; also usable for planning."""

    name = "openai"
    local = False
    capabilities = (
        Capability.TEXT,
        Capability.VISION,
        Capability.EMBEDDING,
        Capability.SPEECH_TO_TEXT,
        Capability.TEXT_TO_SPEECH,
    )

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client

    async def available(self) -> bool:
        return (await self.status()) is Status.AVAILABLE

    async def status(self) -> Status:
        if not self.api_key:
            self.detail = "OPENAI_API_KEY is not set"
            return Status.MISCONFIGURED
        if not self.api_key.startswith("sk-"):
            self.detail = "OPENAI_API_KEY does not look like a key"
            return Status.MISCONFIGURED
        self.detail = f"key present, model {self.model}"
        return Status.AVAILABLE

    async def complete(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> Completion:
        import time

        started = time.perf_counter()
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools

        response = await self._get_client().chat.completions.create(**kwargs)
        usage = getattr(response, "usage", None)

        return Completion(
            text=response.choices[0].message.content or "",
            provider=self.name,
            model=self.model,
            tier=Tier.DEEP,
            latency_ms=(time.perf_counter() - started) * 1000,
            tokens_in=getattr(usage, "prompt_tokens", None),
            tokens_out=getattr(usage, "completion_tokens", None),
        )


class ProviderTimeout(TimeoutError):
    """A remote provider took longer than it is allowed to.

    Raised rather than returned so `ModelRouter.complete` marks the provider
    down and tries the next one - the failover path that already exists.
    A "mock error state" that looked like a completion would be worse than
    the timeout: the planner cannot tell a fabricated answer from a real one,
    and would build a plan on it.
    """


class OpenRouterProvider(Provider):
    """Many vendors' models behind one OpenAI-compatible endpoint.

    The model is read from configuration rather than hardcoded. OpenRouter's
    catalog is the product - ids appear, move and retire on their own
    schedule - so a constant here becomes a 404 that looks like an outage.
    With no model configured the provider reports MISCONFIGURED and names the
    variable to set, instead of guessing an id that may not exist today.
    """

    name = "openrouter"
    local = False
    capabilities = (Capability.TEXT,)

    #: Ceiling for one remote call. Past this the request has already failed
    #: as far as a person is concerned, and holding the turn open only delays
    #: the fallback to a provider that might answer.
    REQUEST_TIMEOUT_SECONDS = 45.0

    #: Bound on the network handshake specifically, so an unreachable host
    #: fails in seconds rather than occupying the whole request budget.
    CONNECT_TIMEOUT_SECONDS = 5.0

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "",
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: Optional[float] = None,
    ):
        self.api_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        self.model = model or os.getenv("OPENROUTER_MODEL", "")
        self.base_url = base_url
        self.timeout = float(timeout or self.REQUEST_TIMEOUT_SECONDS)
        self._client = None

    def _get_client(self):
        if self._client is None:
            import httpx
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=httpx.Timeout(
                    self.timeout, connect=self.CONNECT_TIMEOUT_SECONDS
                ),
                max_retries=0,  # the router's failover is the retry
            )
        return self._client

    async def available(self) -> bool:
        return (await self.status()) is Status.AVAILABLE

    async def status(self) -> Status:
        """Checked from configuration alone - no network call.

        Every other cloud provider here probes the same way. A status() that
        opened a connection would put a remote round trip on the startup path
        of a system whose whole design is to avoid exactly that.
        """
        if not self.api_key:
            self.detail = "OPENROUTER_API_KEY is not set"
            return Status.MISCONFIGURED
        if not self.api_key.startswith("sk-or-"):
            self.detail = "OPENROUTER_API_KEY does not look like an OpenRouter key"
            return Status.MISCONFIGURED
        if not self.model:
            self.detail = "OPENROUTER_MODEL is not set (no default is guessed)"
            return Status.MISCONFIGURED
        self.detail = f"key present, model {self.model}"
        return Status.AVAILABLE

    async def complete(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
        **options: Any,
    ) -> Completion:
        import asyncio
        import time

        started = time.perf_counter()
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools

        try:
            response = await asyncio.wait_for(
                self._get_client().chat.completions.create(**kwargs),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as e:
            raise ProviderTimeout(
                f"openrouter did not answer within {self.timeout:.0f}s "
                f"(model {self.model})"
            ) from e

        usage = getattr(response, "usage", None)
        choices = getattr(response, "choices", None) or []
        if not choices:
            # OpenRouter returns an error body with a 200 when an upstream
            # vendor refuses. Treating that as an empty answer would hand the
            # planner a blank plan and call it success.
            raise ModelUnavailable(
                f"openrouter returned no choices for {self.model}: "
                f"{getattr(response, 'error', '') or 'no detail given'}"
            )

        return Completion(
            text=choices[0].message.content or "",
            provider=self.name,
            model=self.model,
            tier=Tier.DEEP,
            latency_ms=(time.perf_counter() - started) * 1000,
            tokens_in=getattr(usage, "prompt_tokens", None),
            tokens_out=getattr(usage, "completion_tokens", None),
        )


class ModelRouter:
    """Chooses a provider per request and reports what it chose."""

    def __init__(self, providers: Optional[List[Provider]] = None, bus=None):
        self.providers: List[Provider] = providers or []
        self.bus = bus
        self._availability: Dict[str, bool] = {}
        self._status: Dict[str, Status] = {}
        #: When each provider last failed, so a transient outage expires.
        self._failed_at: Dict[str, float] = {}
        self.logger = logger

    def register(self, provider: Provider) -> None:
        self.providers.append(provider)

    async def refresh_availability(self) -> Dict[str, bool]:
        """Probe every provider. Cached until called again."""
        for provider in self.providers:
            try:
                state = await provider.status()
            except Exception as e:
                self.logger.debug(f"{provider.name} probe failed: {e}")
                provider.detail, state = f"probe raised {type(e).__name__}", Status.UNAVAILABLE
            self._status[provider.name] = state
            self._availability[provider.name] = state.usable
        return dict(self._availability)

    @property
    def availability(self) -> Dict[str, bool]:
        return dict(self._availability)

    @staticmethod
    def choose_tier(
        request: str = "",
        risk: str = "safe",
        steps: int = 1,
        retry: bool = False,
        visual: bool = False,
    ) -> Tier:
        """How hard to think about this, from what is actually at stake.

        Spending maximum reasoning on "open notepad" wastes seconds the user
        notices; spending minimum on a multi-step plan that deletes things
        produces a confident wrong answer. Effort follows uncertainty and
        consequence, not request length.

        This changes only which model answers. It has no bearing on whether the
        answer is allowed to run - that stays entirely with the policy, which
        never consults the model or its confidence.
        """
        if risk in ("high", "critical") or retry or visual or steps > 2:
            return Tier.DEEP

        words = len(str(request).split())
        multi = any(
            marker in str(request).lower()
            for marker in (" then ", " and then ", " after ", "first ", "finally ")
        )
        return Tier.DEEP if (multi or words > 25) else Tier.FAST

    def _candidates(self, capability: Capability, tier: Tier) -> List[Provider]:
        usable = [
            p
            for p in self.providers
            if p.supports(capability) and self._availability.get(p.name, False)
        ]
        # Prefer local for fast work, cloud for deep work; fall back either way
        # rather than failing when the preferred kind is missing.
        usable.sort(key=lambda p: (not p.local) if tier == Tier.FAST else p.local)
        return usable

    async def complete(
        self,
        messages: List[Message],
        tier: Tier = Tier.FAST,
        capability: Capability = Capability.TEXT,
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
        purpose: str = "",
        **options: Any,
    ) -> Completion:
        """Route to the best available provider, trying alternatives on failure."""
        if not self._availability:
            await self.refresh_availability()

        candidates = self._candidates(capability, tier)
        if not candidates and self._worth_reprobing():
            # Everything is marked down, but a marked-down provider is a
            # memory of one failure, not proof of a permanent one. LM Studio
            # unloading an idle model looks identical to a server that is gone,
            # and only re-probing tells them apart.
            self.logger.info("no provider available; re-probing before giving up")
            await self.refresh_availability()
            candidates = self._candidates(capability, tier)

        if not candidates:
            raise ModelUnavailable(
                f"no provider available for {capability.value}/{tier.value}. "
                f"Checked: {', '.join(p.name for p in self.providers) or 'none registered'}"
            )

        errors = []
        for provider in candidates:
            try:
                if self.bus is not None:
                    from ..events.bus import EventType

                    await self.bus.emit(
                        EventType.MODEL_SELECTED,
                        {
                            "provider": provider.name,
                            "model": provider.model,
                            "tier": tier.value,
                            "local": provider.local,
                            "purpose": purpose,
                        },
                        source="model_router",
                    )

                completion = await self._call(
                    provider, messages, tools, max_tokens, temperature, options
                )
                completion.tier = tier
                return completion

            except Exception as e:
                self.logger.warning(f"{provider.name} failed: {e}")
                errors.append(f"{provider.name}: {e}")
                # Mark it down, but remember when: a provider that blipped once
                # must not stay dead for the life of the process.
                self._availability[provider.name] = False
                self._failed_at[provider.name] = time.monotonic()

        raise ModelUnavailable(f"every provider failed - {'; '.join(errors)}")

    async def chat_completion(
        self,
        messages: List[Any],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
        tier: Tier = Tier.DEEP,
        **options: Any,
    ) -> Dict[str, Any]:
        """LMStudioClient-compatible interface, so the router is a drop-in.

        The planner and any other caller written against the old client keep
        working while gaining local-first/cloud-fallback routing underneath.
        Planning is DEEP by default: a small local model produces broken plans,
        and a broken plan is worse than a slow one.
        """
        converted = [
            m
            if isinstance(m, Message)
            else Message(
                role=getattr(getattr(m, "role", None), "value", None)
                or str(getattr(m, "role", "user")),
                content=str(getattr(m, "content", m)),
            )
            for m in messages
        ]

        completion = await self.complete(
            converted, tier=tier, tools=tools, purpose="planning", **options
        )
        return {
            "content": completion.text,
            "finish_reason": "stop",
            "tool_calls": completion.tool_calls,
            "provider": completion.provider,
            "model": completion.model,
            "latency_ms": completion.latency_ms,
        }

    async def health_check(self) -> bool:
        """True when at least one provider can serve a request."""
        availability = await self.refresh_availability()
        return any(availability.values())

    async def pin_local(self) -> List[str]:
        """Pin every usable provider that supports residency (Ollama).

        Returns the names pinned. Called after `warm`: warming pays the load,
        pinning stops the server unloading the model again after its default
        five idle minutes - which would turn the next command back into a
        multi-second cold start.
        """
        pinned = []
        for provider in self.providers:
            pin = getattr(provider, "pin", None)
            if pin is not None and self._availability.get(provider.name, False):
                if await pin():
                    pinned.append(provider.name)
        return pinned

    async def release_local(self) -> List[str]:
        """Undo `pin_local`: unload, so VRAM is free once JARVIS has stopped."""
        released = []
        for provider in self.providers:
            release = getattr(provider, "release", None)
            if release is not None and self._availability.get(provider.name, False):
                if await release():
                    released.append(provider.name)
        return released

    async def warm(self, timeout: float = 120.0) -> Dict[str, Any]:
        """Force the chosen model to actually load, before a user is waiting.

        `health_check` only proves the server answers; a local server answers
        instantly while its weights are still on disk. The first real request
        then pays the load - measured here at 40s on a 4B model - which is
        indistinguishable from a hang to someone who just spoke a command.

        Paying it at startup turns a mysterious first-command stall into a
        known, reported few seconds of setup.
        """
        import time as _time

        if not self._availability:
            await self.refresh_availability()

        started = _time.perf_counter()
        try:
            completion = await asyncio.wait_for(
                self.complete(
                    [Message(role="user", content="ok")],
                    tier=Tier.FAST,
                    max_tokens=1,
                    purpose="warmup",
                ),
                timeout=timeout,
            )
        except Exception as e:
            elapsed = (_time.perf_counter() - started) * 1000
            self.logger.warning(f"model warm-up failed after {elapsed:.0f}ms: {e}")
            return {"warmed": False, "ms": round(elapsed, 1), "error": str(e)[:200]}

        elapsed = (_time.perf_counter() - started) * 1000
        self.logger.info(
            f"Model warm: {completion.provider}/{completion.model} ready in "
            f"{elapsed / 1000:.1f}s"
        )
        return {
            "warmed": True,
            "ms": round(elapsed, 1),
            "provider": completion.provider,
            "model": completion.model,
        }

    def _worth_reprobing(self, cooldown: float = 20.0) -> bool:
        """Whether enough time has passed since the last failure to try again.

        Without a cooldown a dead server would be re-probed on every request,
        turning one outage into a stream of connection timeouts.
        """
        if not self._failed_at:
            return True
        return (time.monotonic() - max(self._failed_at.values())) >= cooldown

    @staticmethod
    async def _call(provider, messages, tools, max_tokens, temperature, options):
        """Pass optional kwargs only to providers that accept them.

        Providers are third-party-shaped and evolve independently, so an option
        one supports must not break another that has never heard of it.
        """
        try:
            return await provider.complete(
                messages, tools, max_tokens, temperature, **options
            )
        except TypeError as e:
            if options and "unexpected keyword" in str(e):
                logger.debug(f"{provider.name} ignores {list(options)}")
                return await provider.complete(messages, tools, max_tokens, temperature)
            raise

    def describe(self) -> Dict[str, Any]:
        """Router state for the HUD."""
        return {
            "providers": [
                {
                    "name": p.name,
                    "model": getattr(p, "model", ""),
                    "local": p.local,
                    "available": self._availability.get(p.name, False),
                    "status": self._status.get(p.name, Status.UNAVAILABLE).value,
                    "detail": p.detail,
                    "capabilities": [c.value for c in p.capabilities],
                }
                for p in self.providers
            ],
            "any_available": any(self._availability.values()),
        }


def build_default_router(bus=None, config=None) -> ModelRouter:
    """Router with every provider that could plausibly work here."""
    router = ModelRouter(bus=bus)

    # Ollama first: on this machine it is the measured fast path (qwen3:4b,
    # 100% GPU, 66 ms to first token warm). LM Studio stays registered after
    # it, so whichever local server is actually running is the one used.
    ollama = config.get_ollama_config() if config is not None else {"enabled": True}
    if ollama["enabled"]:
        router.register(
            OllamaProvider(
                **{k: ollama[k] for k in ("base_url", "model", "keep_alive") if k in ollama}
            )
        )

    # colibri (opt-in): registered after Ollama, so it only serves when the
    # faster local servers are down or the request asks for the deep tier.
    colibri_url = os.environ.get("JARVIS_COLIBRI_BASE_URL", "").strip()
    if colibri_url:
        router.register(
            ColibriProvider(
                base_url=colibri_url,
                model=os.environ.get("JARVIS_COLIBRI_MODEL", "qwen3.6-colibri").strip(),
            )
        )

    base_url = "http://127.0.0.1:1234/v1"
    model = "qwen2.5-7b-instruct"
    if config is not None:
        lm = config.get_lm_studio_config()
        base_url, model = lm["base_url"], lm["model"]

    router.register(LMStudioProvider(base_url=base_url, model=model))
    router.register(AnthropicProvider())
    router.register(OpenAIProvider())

    # OpenRouter last: it is the broadest fallback, not a preference. With no
    # key or no model configured it reports MISCONFIGURED and never enters
    # the candidate list, so registering it unconditionally costs nothing.
    if config is not None:
        settings = config.get_openrouter_config()
        router.register(
            OpenRouterProvider(
                api_key=settings["api_key"],
                model=settings["model"],
                base_url=settings["base_url"],
            )
        )
    else:
        router.register(OpenRouterProvider())
    return router
