"""The automation browser comes back after Gautam closes its window."""

import pytest

from jarvis.tools.browser.session import BrowserSession


class _DeadContext:
    def __init__(self):
        self.pages, self.handlers = [], {}

    def on(self, event, handler):
        self.handlers[event] = handler

    async def new_page(self):
        raise RuntimeError("TargetClosedError: BrowserContext.new_page: Target page, context or browser has been closed")


class _LiveContext(_DeadContext):
    async def new_page(self):
        return "fresh page"


@pytest.mark.asyncio
async def test_a_closed_browser_window_is_reopened_on_the_next_step(tmp_path, monkeypatch):
    """Seen 2026-10-04: after Gautam closed the window, every browser step failed."""
    session = BrowserSession(tmp_path / "profile")
    contexts = [_DeadContext(), _LiveContext()]

    async def ensure_open():
        if session._context is None:
            session._context = contexts.pop(0)
        return session._context

    monkeypatch.setattr(session, "ensure_open", ensure_open)
    assert await session.page() == "fresh page"
    assert contexts == []


def test_the_close_event_forgets_the_context(tmp_path):
    session = BrowserSession(tmp_path / "profile")
    context = _LiveContext()
    session._context = context
    session._forget(context)
    assert session._context is None and not session.is_open
