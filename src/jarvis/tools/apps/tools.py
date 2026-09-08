"""Application skills: open, read, search, draft, send.

Built on the existing browser session, so everything runs in JARVIS's own
profile - never the user's everyday browser - and a login done once persists.

The split that matters is between reading and sending. Reading someone's own
feed is private and reversible, so it runs unattended. Sending is neither: a
posted tweet or a sent message cannot be recalled, so every send carries the
`send_message` capability and stops at the confirmation gate, at every
permission level. That is the user's stated rule - confirm public, auto
private - expressed where it cannot be bypassed.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from ...core.types import RiskLevel
from ..base import Tool, ToolContext, ToolError, ToolResult
from ..browser.session import BrowserSession
from .catalog import APPS, WebApp, known, resolve

#: How long to let a social page settle. These sites hydrate slowly and reading
#: too early returns an empty shell.
SETTLE_SECONDS = 2.5


class AppTool(Tool):
    """Base for app skills; shares the browser session."""

    category = "apps"
    requires = ("playwright",)
    timeout_seconds = 90.0

    def __init__(self, session: BrowserSession):
        super().__init__()
        self.session = session

    @staticmethod
    def _app(name: str) -> WebApp:
        app = resolve(name)
        if app is None:
            raise ToolError(
                f"I do not have a skill for {name!r}. I know: {', '.join(known())}"
            )
        return app

    async def _page(self, app: WebApp, surface: Optional[str] = None):
        """Bring the app's surface up, reusing the tab when already there."""
        page = await self.session.page()
        target = app.url_for(surface)
        if not page.url.startswith(target.split("#")[0].rstrip("/")):
            await page.goto(target, wait_until="domcontentloaded")
            await asyncio.sleep(SETTLE_SECONDS)
        return page

    @staticmethod
    async def _first(page, selectors, timeout: float = 2500):
        """First selector that actually resolves. None when the page changed."""
        for selector in selectors:
            try:
                element = page.locator(selector).first
                await element.wait_for(state="visible", timeout=timeout)
                return element
            except Exception:
                continue
        return None

    async def _signed_in(self, page, app: WebApp) -> bool:
        """Whether this looks like a signed-in session.

        The URL is the strongest signal and is checked first: asking for
        /feed/ and landing on /login/ means signed out, in every language and
        every A/B variant. Page text is the fallback, because the wording of a
        sign-in prompt is the least stable thing on any of these sites.
        """
        import re

        current = page.url.rstrip("/") + ("/" if page.url.endswith("/") else "")
        for pattern in app.signed_out_urls:
            if pattern.endswith("$"):
                if re.search(pattern.rstrip("$") + r"/?$", page.url):
                    return False
            elif pattern in page.url:
                return False

        body = ""
        try:
            body = (await page.inner_text("body"))[:4000]
        except Exception:
            pass

        for marker in app.signed_out:
            if marker.startswith(("input", "div", "button", "[", "canvas")):
                if await self._first(page, (marker,), timeout=800) is not None:
                    return False
            elif marker.lower() in body.lower():
                return False
        return True


class OpenAppTool(AppTool):
    name = "app_open"
    description = (
        "Open a known application in JARVIS's browser - linkedin, x, instagram, "
        "whatsapp, gmail, youtube, github - optionally at a surface such as "
        "'messages', 'feed' or 'notifications'. Reports whether you are signed in."
    )
    parameters = {
        "type": "object",
        "properties": {
            "app": {"type": "string", "description": "linkedin, x, instagram, ..."},
            "surface": {
                "type": "string",
                "description": "feed | messages | notifications | profile",
            },
        },
        "required": ["app"],
    }
    risk = RiskLevel.LOW

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        app = self._app(str(args["app"]))
        page = await self._page(app, args.get("surface"))
        signed_in = await self._signed_in(page, app)

        return ToolResult.success(
            self.name,
            output={
                "app": app.name,
                "url": page.url,
                "signed_in": signed_in,
                "notes": app.notes,
            },
            observation=(
                f"{app.name} open at {page.url}"
                if signed_in
                else f"{app.name} is open but signed out - log in once in this "
                     f"browser window and the session will persist"
            ),
        )


class ReadAppTool(AppTool):
    name = "app_read"
    description = (
        "Read what an application is showing - your feed, messages, or "
        "notifications. Returns the visible text so it can be summarised or "
        "searched. Does not send or change anything."
    )
    parameters = {
        "type": "object",
        "properties": {
            "app": {"type": "string"},
            "surface": {"type": "string", "description": "feed | messages | notifications"},
            "max_chars": {"type": "number", "description": "Default 6000"},
        },
        "required": ["app"],
    }
    #: Reading your own account is private and changes nothing.
    risk = RiskLevel.LOW

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        app = self._app(str(args["app"]))
        limit = int(args.get("max_chars") or 6000)
        page = await self._page(app, args.get("surface"))

        if not await self._signed_in(page, app):
            raise ToolError(
                f"not signed in to {app.name}; log in once in JARVIS's browser "
                "and the session will be remembered"
            )

        element = await self._first(page, app.content or ("body",), timeout=6000)
        text = ""
        try:
            text = await (element.inner_text() if element else page.inner_text("body"))
        except Exception as e:
            raise ToolError(f"could not read {app.name}: {e}")

        cleaned = "\n".join(
            line.strip() for line in text.splitlines() if line.strip()
        )[:limit]
        if not cleaned:
            raise ToolError(f"{app.name} returned an empty page; it may still be loading")

        # Everything read from a page is somebody else's writing.
        from ...perception.untrusted import Untrusted

        observed = Untrusted(cleaned, f"{app.name}:{args.get('surface') or 'feed'}")
        return ToolResult.success(
            self.name,
            output={
                "app": app.name,
                "surface": args.get("surface") or "feed",
                "text": cleaned,
                "chars": len(cleaned),
                "untrusted": True,
                "flagged": observed.suspicions,
            },
            observation=(
                f"read {len(cleaned)} chars from {app.name}"
                + (f" (content flagged: {', '.join(observed.suspicions)})"
                   if observed.looks_hostile else "")
            ),
        )


class SearchAppTool(AppTool):
    name = "app_search"
    description = (
        "Search inside an application - people or posts on LinkedIn, tweets on "
        "X, a conversation in WhatsApp, mail in Gmail. Returns what the search "
        "shows; sends nothing."
    )
    parameters = {
        "type": "object",
        "properties": {
            "app": {"type": "string"},
            "query": {"type": "string"},
            "max_chars": {"type": "number"},
        },
        "required": ["app", "query"],
    }
    risk = RiskLevel.LOW

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        app = self._app(str(args["app"]))
        query = str(args["query"])
        page = await self._page(app)

        if not await self._signed_in(page, app):
            raise ToolError(f"not signed in to {app.name}")

        box = await self._first(page, app.search_box, timeout=6000)
        if box is None:
            raise ToolError(
                f"could not find the search box on {app.name}; the page layout "
                "has probably changed"
            )

        await box.click()
        await box.fill(query) if hasattr(box, "fill") else None
        await page.keyboard.press("Enter")
        await asyncio.sleep(SETTLE_SECONDS)

        element = await self._first(page, app.content or ("body",), timeout=6000)
        text = await (element.inner_text() if element else page.inner_text("body"))
        cleaned = "\n".join(l.strip() for l in text.splitlines() if l.strip())
        limit = int(args.get("max_chars") or 4000)

        return ToolResult.success(
            self.name,
            output={"app": app.name, "query": query, "url": page.url,
                    "text": cleaned[:limit], "untrusted": True},
            observation=f"searched {app.name} for {query!r}: {len(cleaned)} chars",
        )


class DraftAppTool(AppTool):
    name = "app_draft"
    description = (
        "Type a post or message into an application WITHOUT sending it, so you "
        "can read it first. Always prefer this over app_send when the wording "
        "has not been agreed."
    )
    parameters = {
        "type": "object",
        "properties": {
            "app": {"type": "string"},
            "text": {"type": "string", "description": "What to write"},
            "surface": {"type": "string"},
        },
        "required": ["app", "text"],
    }
    #: Typing into a composer is reversible and sends nothing.
    risk = RiskLevel.MEDIUM

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        app = self._app(str(args["app"]))
        text = str(args["text"])
        page = await self._page(app, args.get("surface"))

        if not await self._signed_in(page, app):
            raise ToolError(f"not signed in to {app.name}")

        composer = await self._first(page, app.composer, timeout=8000)
        if composer is None:
            raise ToolError(
                f"could not find the composer on {app.name}; open the compose "
                "view first, or the page layout has changed"
            )

        await composer.click()
        await asyncio.sleep(0.4)
        # Some composers are contenteditable rather than inputs, where fill()
        # does nothing; typing works for both.
        await page.keyboard.type(text, delay=12)
        await asyncio.sleep(0.4)

        return ToolResult.success(
            self.name,
            output={"app": app.name, "drafted": text, "sent": False, "url": page.url},
            observation=(
                f"drafted {len(text)} chars in {app.name} - NOT sent. "
                f"Use app_send to publish it."
            ),
        )


class SendAppTool(AppTool):
    name = "app_send"
    description = (
        "Publish or send what is currently drafted in an application - post the "
        "tweet, send the message, submit the comment. This is irreversible and "
        "goes out under your name, so it always asks you first."
    )
    parameters = {
        "type": "object",
        "properties": {
            "app": {"type": "string"},
            "confirm_text": {
                "type": "string",
                "description": "What you expect to be sent, for the approval prompt",
            },
        },
        "required": ["app"],
    }
    #: Irreversible and attributable. The capability tag puts this in
    #: ALWAYS_CONFIRM_CATEGORIES, so no permission level can make it automatic.
    risk = RiskLevel.HIGH
    capability = "send_message"
    always_confirm = True

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        app = self._app(str(args["app"]))

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output={"app": app.name, "sent": False},
                observation=f"would send in {app.name}",
            )

        page = await self._page(app)
        if not await self._signed_in(page, app):
            raise ToolError(f"not signed in to {app.name}")

        button = await self._first(page, app.send_button, timeout=8000)
        if button is None:
            raise ToolError(
                f"could not find the send button on {app.name}; nothing was sent"
            )

        before = page.url
        await button.click()
        await asyncio.sleep(SETTLE_SECONDS)

        return ToolResult.success(
            self.name,
            output={"app": app.name, "sent": True, "url": page.url, "was": before},
            observation=f"sent in {app.name} (approved by you)",
        )


class ListAppsTool(Tool):
    name = "app_list"
    description = (
        "List the applications JARVIS has a skill for, and what it can do in "
        "each. Use when unsure whether an app is supported."
    )
    parameters = {"type": "object", "properties": {}, "required": []}
    risk = RiskLevel.SAFE
    category = "apps"

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        rows = [
            {
                "app": key,
                "name": app.name,
                "surfaces": sorted(app.surfaces),
                "can_post": bool(app.send_button),
                "public": app.publishes_publicly,
                "notes": app.notes,
            }
            for key, app in sorted(APPS.items())
        ]
        return ToolResult.success(
            self.name,
            output={"apps": rows, "count": len(rows)},
            observation=f"{len(rows)} application skills: {', '.join(sorted(APPS))}",
        )


def app_tools(session: Optional[BrowserSession] = None) -> List[Tool]:
    """App skills. Needs a browser session; without one only listing works."""
    if session is None:
        return [ListAppsTool()]
    return [
        ListAppsTool(),
        OpenAppTool(session),
        ReadAppTool(session),
        SearchAppTool(session),
        DraftAppTool(session),
        SendAppTool(session),
    ]
