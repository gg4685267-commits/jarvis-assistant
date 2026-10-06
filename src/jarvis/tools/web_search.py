"""web_search: "search google for X" - a Google results page in his own browser.

Before this existed, "search google for weather in delhi" was matched as a
file search and JARVIS looked on the laptop's disk for "google for weather in
delhi". The default browser is used (his profile, signed in), never the
automation browser, which died whenever its window was closed.
"""

from __future__ import annotations

import asyncio
import webbrowser
from typing import Any, Callable, Dict
from urllib.parse import quote_plus

from ..core.types import RiskLevel
from .base import Tool, ToolContext, ToolResult


def search_url(query: str) -> str:
    return f"https://www.google.com/search?q={quote_plus(query)}"


class WebSearchTool(Tool):
    name = "web_search"
    description = "Search the web (Google) in the user's default browser and show the results page."
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "What to search for"}},
        "required": ["query"],
    }
    risk = RiskLevel.LOW
    category = "web"
    timeout_seconds = 15.0

    def __init__(self, opener: Callable[[str], Any] = webbrowser.open) -> None:
        super().__init__()
        self.opener = opener

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolResult.failure(self.name, "nothing to search for")
        url = search_url(query)
        if ctx.dry_run:
            return ToolResult.success(self.name, output={"url": url}, observation=f"would search for {query}")
        await asyncio.to_thread(self.opener, url)
        return ToolResult.success(self.name, output={"url": url},
                                  observation=f"Searched Google for {query}.")
