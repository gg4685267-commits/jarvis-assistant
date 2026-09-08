"""Browser automation tools backed by a shared Playwright session."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import quote_plus, urlparse

from ...core.types import RiskLevel
from ..base import Tool, ToolContext, ToolError, ToolResult
from .session import BrowserSession

MAX_TEXT_CHARS = 20_000
ALLOWED_SCHEMES = {"http", "https"}

#: Bing's organic result headings. DuckDuckGo's endpoints now serve an
#: anti-bot challenge to automated browsers, so they are not usable here.
RESULT_SELECTOR = ".b_algo h2 a"

#: Text that means we got a challenge page rather than results.
BOT_BLOCK_MARKERS = ("bots use", "unusual traffic", "verify you are human", "captcha")


#: A leading "scheme:" that is not a host:port pair. Checked before any
#: https:// is prepended - otherwise "javascript:alert(1)" would be rewritten
#: to "https://javascript:alert(1)" and sail through as a valid host.
_SCHEME_PREFIX = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*):(?!\d)")


def normalize_url(raw: str) -> str:
    """Accept 'example.com' as well as a full URL. Rejects non-web schemes."""
    candidate = (raw or "").strip()
    if not candidate:
        raise ToolError("url must not be empty")

    scheme_match = _SCHEME_PREFIX.match(candidate)
    if scheme_match:
        scheme = scheme_match.group(1).lower()
        if scheme not in ALLOWED_SCHEMES:
            raise ToolError(
                f"refusing to open a {scheme!r} URL; only http and https are allowed"
            )
    else:
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise ToolError(
            f"refusing to open a {parsed.scheme!r} URL; only http and https are allowed"
        )
    if not parsed.netloc:
        raise ToolError(f"not a usable URL: {raw!r}")
    return candidate


class BrowserTool(Tool):
    """Base for tools that share one browser session."""

    category = "browser"
    #: Playwright plus a downloaded browser binary. Declared once here; every
    #: browser tool inherits it, so none can be offered to the planner on a
    #: machine where `playwright install chromium` has not been run.
    requires = ("playwright",)

    def __init__(self, session: BrowserSession):
        super().__init__()
        self.session = session


class OpenBrowserTool(BrowserTool):
    name = "open_browser"
    description = (
        "Start the JARVIS browser, optionally at a URL. This is a separate "
        "browser from your everyday Chrome and keeps its own logins."
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Optional URL to open"}
        },
        "required": [],
    }
    risk = RiskLevel.LOW
    timeout_seconds = 90.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        url = args.get("url")

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=url, observation="would start the browser"
            )

        try:
            page = await self.session.page()
        except RuntimeError as e:
            raise ToolError(str(e))

        if url:
            target = normalize_url(str(url))
            await page.goto(target, wait_until="domcontentloaded")

        return ToolResult.success(
            self.name,
            output={"url": page.url, "title": await page.title()},
            observation=f"browser open at {page.url}",
        )


class NavigateTool(BrowserTool):
    name = "browser_navigate"
    description = "Navigate the browser to a URL and report the page title."
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL to open"},
            "wait_for": {
                "type": "string",
                "description": "Optional CSS selector to wait for",
            },
        },
        "required": ["url"],
    }
    risk = RiskLevel.LOW
    timeout_seconds = 90.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = normalize_url(str(args["url"]))

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=target, observation=f"would navigate to {target}"
            )

        page = await self.session.page()
        try:
            await page.goto(target, wait_until="domcontentloaded")
        except Exception as e:
            raise ToolError(f"could not load {target}: {e}")

        selector = args.get("wait_for")
        if selector:
            try:
                await page.wait_for_selector(str(selector), timeout=15_000)
            except Exception:
                raise ToolError(
                    f"loaded {page.url} but {selector!r} never appeared"
                )

        title = await page.title()
        return ToolResult.success(
            self.name,
            output={"url": page.url, "title": title},
            observation=f"loaded {page.url} ({title!r})",
        )


class WebSearchTool(BrowserTool):
    name = "browser_search"
    description = (
        "Search the web and return the top result titles and links. Use this "
        "before navigating when you do not already know the URL."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for"},
            "limit": {"type": "integer", "description": "Max results (default 8)"},
        },
        "required": ["query"],
    }
    risk = RiskLevel.LOW
    timeout_seconds = 90.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args["query"]).strip()
        if not query:
            raise ToolError("query must not be empty")
        limit = max(1, min(int(args.get("limit", 8)), 20))

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=query, observation=f"would search for {query!r}"
            )

        page = await self.session.page()
        url = f"https://www.bing.com/search?q={quote_plus(query)}"
        try:
            await page.goto(url, wait_until="domcontentloaded")
        except Exception as e:
            raise ToolError(f"search failed to load: {e}")

        results = await page.evaluate(
            """(limit) => {
                const out = [];
                const seen = new Set();
                for (const el of document.querySelectorAll(SELECTOR)) {
                    if (out.length >= limit) break;
                    const title = (el.textContent || '').trim();
                    const href = el.href;
                    if (!title || !href || seen.has(href)) continue;
                    seen.add(href);
                    out.push({ title, url: href });
                }
                return out;
            }""".replace("SELECTOR", repr(RESULT_SELECTOR)),
            limit,
        )

        if not results:
            # Distinguish "nothing matched" from "we were blocked", because the
            # fix is completely different and silently returning [] hides it.
            body = (await page.evaluate("() => document.body.innerText") or "").lower()
            if any(marker in body for marker in BOT_BLOCK_MARKERS):
                raise ToolError(
                    "the search engine served an anti-bot challenge instead of "
                    "results; try navigating to a site directly"
                )
            raise ToolError(f"no results found for {query!r}")

        return ToolResult.success(
            self.name,
            output=results,
            observation=f"{len(results)} results for {query!r}",
        )


class ExtractPageTool(BrowserTool):
    name = "browser_extract"
    description = (
        "Read a page in JARVIS's own browser session: its visible text, or the "
        "links matching a CSS selector. Only works after open_browser. This is "
        "NOT the user's screen or their everyday browser - to read what the "
        "user is looking at, use ui_read."
    )
    parameters = {
        "type": "object",
        "properties": {
            "what": {
                "type": "string",
                "enum": ["text", "links", "html"],
                "description": "What to extract (default text)",
            },
            "selector": {
                "type": "string",
                "description": "Optional CSS selector to narrow the extraction",
            },
        },
        "required": [],
    }
    risk = RiskLevel.LOW
    timeout_seconds = 45.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        what = str(args.get("what", "text")).lower()
        selector = args.get("selector")

        page = await self.session.page()

        if what == "links":
            links = await page.evaluate(
                """(sel) => {
                    const root = sel ? document.querySelector(sel) : document;
                    if (!root) return null;
                    return [...root.querySelectorAll('a[href]')]
                        .map(a => ({ text: (a.textContent || '').trim(), url: a.href }))
                        .filter(l => l.text)
                        .slice(0, 200);
                }""",
                selector,
            )
            if links is None:
                raise ToolError(f"selector {selector!r} matched nothing")
            return ToolResult.success(
                self.name, output=links, observation=f"{len(links)} links on {page.url}"
            )

        if what == "html":
            html = await page.content()
            return ToolResult.success(
                self.name,
                output=html[:MAX_TEXT_CHARS],
                observation=f"{len(html)} chars of HTML from {page.url}",
            )

        if selector:
            element = await page.query_selector(str(selector))
            if element is None:
                raise ToolError(f"selector {selector!r} matched nothing")
            text = await element.inner_text()
        else:
            text = await page.evaluate("() => document.body.innerText")

        text = (text or "").strip()
        if not text:
            raise ToolError("page has no readable text")

        return ToolResult.success(
            self.name,
            output=text[:MAX_TEXT_CHARS],
            observation=f"read {len(text)} chars from {page.url}",
        )


class BrowserClickTool(BrowserTool):
    name = "browser_click"
    description = (
        "Click an element on the page by CSS selector or visible text. "
        "Prefer this over screen-coordinate clicking."
    )
    parameters = {
        "type": "object",
        "properties": {
            "selector": {"type": "string", "description": "CSS selector"},
            "text": {"type": "string", "description": "Visible text to click instead"},
        },
        "required": [],
    }
    risk = RiskLevel.MEDIUM
    timeout_seconds = 45.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        selector = args.get("selector")
        text = args.get("text")
        if not selector and not text:
            raise ToolError("give either 'selector' or 'text'")

        page = await self.session.page()
        before = page.url

        if ctx.dry_run:
            return ToolResult.success(
                self.name,
                output=selector or text,
                observation=f"would click {selector or text!r}",
            )

        locator = (
            page.locator(str(selector))
            if selector
            else page.get_by_text(str(text), exact=False).first
        )

        try:
            await locator.click(timeout=15_000)
        except Exception as e:
            raise ToolError(f"could not click {selector or text!r}: {e}")

        await page.wait_for_timeout(800)
        moved = page.url != before

        return ToolResult.success(
            self.name,
            output={"clicked": selector or text, "url": page.url},
            observation=(
                f"clicked {selector or text!r}; "
                + (f"navigated to {page.url}" if moved else "page did not navigate")
            ),
        )


class BrowserTypeTool(BrowserTool):
    name = "browser_type"
    description = "Type text into a field on the page, identified by CSS selector."
    parameters = {
        "type": "object",
        "properties": {
            "selector": {"type": "string", "description": "CSS selector of the field"},
            "text": {"type": "string", "description": "Text to enter"},
            "submit": {
                "type": "boolean",
                "description": "Press Enter afterwards (default false)",
            },
        },
        "required": ["selector", "text"],
    }
    risk = RiskLevel.MEDIUM
    timeout_seconds = 45.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        selector = str(args["selector"])
        text = str(args["text"])
        submit = bool(args.get("submit", False))

        page = await self.session.page()

        if ctx.dry_run:
            return ToolResult.success(
                self.name,
                output={"selector": selector},
                observation=f"would type into {selector!r}",
            )

        try:
            await page.fill(selector, text, timeout=15_000)
            if submit:
                await page.press(selector, "Enter")
                await page.wait_for_timeout(1200)
        except Exception as e:
            raise ToolError(f"could not type into {selector!r}: {e}")

        return ToolResult.success(
            self.name,
            output={"selector": selector, "chars": len(text)},
            observation=(
                f"typed {len(text)} chars into {selector!r}"
                + (f" and submitted; now at {page.url}" if submit else "")
            ),
        )


class BrowserDownloadTool(BrowserTool):
    name = "browser_download"
    description = (
        "Click something that triggers a download and save the file. Requires "
        "confirmation because it writes to disk from the internet."
    )
    parameters = {
        "type": "object",
        "properties": {
            "selector": {
                "type": "string",
                "description": "CSS selector of the download link or button",
            },
            "directory": {
                "type": "string",
                "description": "Where to save (default your Downloads folder)",
            },
        },
        "required": ["selector"],
    }
    risk = RiskLevel.HIGH
    capability = "external_account"
    timeout_seconds = 300.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        selector = str(args["selector"])
        directory = Path(
            args.get("directory") or (Path.home() / "Downloads")
        ).expanduser()

        if ctx.dry_run:
            return ToolResult.success(
                self.name,
                output=selector,
                observation=f"would download via {selector!r}",
            )

        page = await self.session.page()
        directory.mkdir(parents=True, exist_ok=True)

        try:
            async with page.expect_download(timeout=120_000) as download_info:
                await page.click(selector, timeout=15_000)
            download = await download_info.value
        except Exception as e:
            raise ToolError(f"no download started from {selector!r}: {e}")

        target = directory / download.suggested_filename
        try:
            await download.save_as(str(target))
        except Exception as e:
            raise ToolError(f"could not save the download: {e}")

        if not target.is_file():
            raise ToolError("download completed but the file is missing")

        size = target.stat().st_size
        return ToolResult.success(
            self.name,
            output={"path": str(target), "bytes": size},
            observation=f"downloaded {target.name} ({size} bytes)",
        )


class CloseBrowserTool(BrowserTool):
    name = "close_browser"
    description = "Close the JARVIS browser."
    parameters = {"type": "object", "properties": {}, "required": []}
    risk = RiskLevel.LOW

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        was_open = self.session.is_open
        await self.session.close()
        return ToolResult.success(
            self.name,
            output={"was_open": was_open},
            observation="browser closed" if was_open else "browser was not running",
        )


def browser_tools(session: Optional[BrowserSession] = None) -> list[Tool]:
    """All browser tools sharing one session."""
    session = session or BrowserSession()
    return [
        OpenBrowserTool(session),
        NavigateTool(session),
        WebSearchTool(session),
        ExtractPageTool(session),
        BrowserClickTool(session),
        BrowserTypeTool(session),
        BrowserDownloadTool(session),
        CloseBrowserTool(session),
    ]
