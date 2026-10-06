"""ask_ai: "Jarvis, ask Claude / ChatGPT <question>" - in his own browser.

Gautam's brief wanted the question injected into the AI site's prompt box
over Chrome's debugging port 9222. That port cannot be opened on his real
profile any more (Chrome 136+ refuses it, to stop cookie theft) and his
default browser is Edge. The sites already take the question in the URL, so
it opens there - signed in, nothing injected, nothing to break when a page
is redesigned:

    claude      https://claude.ai/new?q=...
    chatgpt     https://chatgpt.com/?q=...
    perplexity  https://www.perplexity.ai/search?q=...
    gemini      Google's AI Mode (https://www.google.com/search?udm=50&q=...) -
                Gemini's own page takes no question in its URL

Only the question he spoke leaves the machine, to the site he named.
"""

from __future__ import annotations

import asyncio
import webbrowser
from typing import Any, Callable, Dict
from urllib.parse import quote, quote_plus

from ..core.types import RiskLevel
from .base import Tool, ToolContext, ToolResult

SERVICES: Dict[str, Callable[[str], str]] = {
    "claude": lambda q: f"https://claude.ai/new?q={quote(q)}",
    "chatgpt": lambda q: f"https://chatgpt.com/?q={quote(q)}",
    "perplexity": lambda q: f"https://www.perplexity.ai/search?q={quote_plus(q)}",
    "gemini": lambda q: f"https://www.google.com/search?udm=50&q={quote_plus(q)}",
}
ALIASES = {"chat gpt": "chatgpt", "gpt": "chatgpt", "openai": "chatgpt", "cloud": "claude",
           "clod": "claude", "claud": "claude", "google ai": "gemini", "bard": "gemini",
           "ai": "claude", "": "claude"}


def service_of(name: str) -> str:
    key = (name or "").strip().lower()
    return key if key in SERVICES else ALIASES.get(key, "claude")


class AskAITool(Tool):
    name = "ask_ai"
    description = ("Ask an AI assistant website a question in the user's own browser: "
                   "claude (default), chatgpt, perplexity or gemini.")
    parameters = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "What to ask"},
            "service": {"type": "string", "description": "claude, chatgpt, perplexity or gemini"},
        },
        "required": ["question"],
    }
    risk = RiskLevel.LOW
    category = "web"
    timeout_seconds = 15.0

    def __init__(self, opener: Callable[[str], Any] = webbrowser.open) -> None:
        self.opener = opener

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        question = str(args.get("question") or "").strip()
        if not question:
            return ToolResult.failure(self.name, "no question to ask")
        service = service_of(str(args.get("service") or ""))
        url = SERVICES[service](question)
        if ctx.dry_run:
            return ToolResult.success(self.name, output={"url": url}, observation=f"would ask {service}")
        await asyncio.to_thread(self.opener, url)
        return ToolResult.success(self.name, output={"url": url, "service": service},
                                  observation=f"Asked {service.title()}: {question}")
