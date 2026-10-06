"""Playwright browser session.

Uses a dedicated JARVIS profile directory rather than your everyday Chrome
profile, so it never fights Chrome for the profile lock and never inherits
sessions you did not deliberately give it. Log into a site once inside this
browser and the session persists across runs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger("jarvis.browser.session")

DEFAULT_PROFILE_DIR = Path("data/browser-profile")


class BrowserSession:
    """Owns the browser lifecycle. One instance is shared by all browser tools."""

    def __init__(
        self,
        profile_dir: Path = DEFAULT_PROFILE_DIR,
        headless: bool = False,
    ):
        self.profile_dir = Path(profile_dir)
        self.headless = headless
        self._context = None
        self._playwright = None
        self.logger = logger

    @property
    def is_open(self) -> bool:
        return self._context is not None

    async def ensure_open(self):
        """Start the browser if it is not already running. Returns the context."""
        if self._context is not None:
            return self._context

        try:
            from playwright.async_api import async_playwright
        except ImportError as e:
            raise RuntimeError(
                "playwright is not installed - run: pip install playwright "
                "&& python -m playwright install chromium"
            ) from e

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        if self._playwright is None:  # warm_driver() may have started it already
            self._playwright = await async_playwright().start()

        try:
            self._context = await self._playwright.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir.resolve()),
                headless=self.headless,
                args=["--no-first-run", "--no-default-browser-check"],
            )
        except Exception:
            await self._playwright.stop()
            self._playwright = None
            raise

        context = self._context
        # Gautam closes this window by hand. Without this, the session kept the
        # dead context and every later browser step failed with
        # TargetClosedError until JARVIS restarted (seen 2026-10-04, 6 times).
        context.on("close", lambda *_: self._forget(context))
        self.logger.info(f"Browser started (profile: {self.profile_dir})")
        return self._context

    def _forget(self, context) -> None:
        """The browser window went away: the next step starts a fresh one."""
        if self._context is context:
            self._context = None
            self.logger.info("Browser window was closed; it will reopen on the next browser step")

    async def warm_driver(self) -> bool:
        """Start only the automation driver - no browser, no window.

        The driver is the larger half of a cold start here (measured 4.9 s
        against 2.4 s for Chromium itself), and starting it shows nothing on
        screen, so it is safe to do on a guess: if the browser is never
        needed, the cost was an idle background process. Returns True when the
        driver is (now) running.
        """
        if self._playwright is not None:
            return True
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            return False
        self._playwright = await async_playwright().start()
        self.logger.info("Browser driver warmed (no window opened)")
        return True

    async def page(self):
        """The active page, creating one if the browser has none.

        A context that died without its close event (a crash, a killed
        process) surfaces here as an error on new_page: forget it and launch
        once more rather than failing every step after it.
        """
        for attempt in (1, 2):
            context = await self.ensure_open()
            try:
                pages = [p for p in context.pages if not p.is_closed()]
                return pages[-1] if pages else await context.new_page()
            except Exception as e:
                if attempt == 2 or "closed" not in str(e).lower():
                    raise
                self.logger.info(f"browser context was dead ({e.__class__.__name__}); relaunching")
                self._forget(context)

    async def close(self) -> None:
        """Shut the browser down. Safe to call when already closed."""
        if self._context is not None:
            try:
                await self._context.close()
            except Exception as e:
                self.logger.debug(f"Error closing context: {e}")
            self._context = None

        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception as e:
                self.logger.debug(f"Error stopping playwright: {e}")
            self._playwright = None

        self.logger.info("Browser closed")
