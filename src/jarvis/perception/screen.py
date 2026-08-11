"""JARVIS Screen Perception - Always-on visual context and OCR."""

import asyncio
import logging
from datetime import datetime
from typing import Optional

import mss
import numpy as np

from ..core.types import ScreenContext


logger = logging.getLogger(__name__)


class ScreenPerception:
    """Continuous screen capture and analysis."""

    def __init__(
        self,
        capture_interval_ms: int = 3000,
        enabled: bool = True,
        ocr_enabled: bool = True,
    ):
        self.capture_interval_ms = capture_interval_ms
        self.enabled = enabled
        self.ocr_enabled = ocr_enabled
        self.logger = logging.getLogger("jarvis.perception.screen")
        self.last_context: Optional[ScreenContext] = None
        self._running = False

    async def start(self) -> None:
        """Start continuous screen perception."""
        if not self.enabled:
            self.logger.info("Screen perception disabled")
            return

        self._running = True
        self.logger.info("Starting continuous screen perception")

        while self._running:
            try:
                await self.capture()
                await asyncio.sleep(self.capture_interval_ms / 1000)
            except Exception as e:
                self.logger.error(f"Screen capture error: {e}")

    async def stop(self) -> None:
        """Stop continuous perception."""
        self._running = False
        self.logger.info("Stopped screen perception")

    async def capture(self) -> ScreenContext:
        """Capture current screen state."""
        if not self.enabled:
            return self.last_context or ScreenContext()

        try:
            # mss handles are not thread-safe, so build one per capture rather
            # than sharing an instance across the executor threads that call this.
            with mss.MSS() as sct:
                monitor = sct.monitors[1] if len(sct.monitors) > 1 else None
                if not monitor:
                    self.logger.warning("No monitor detected")
                    return self.last_context or ScreenContext()

                screenshot = sct.grab(monitor)
                screenshot_bytes = getattr(screenshot, "rgb", None)

            # Get active window (platform-specific)
            active_window = self._get_active_window()

            # Create context
            context = ScreenContext(
                screenshot=screenshot_bytes,
                active_window=active_window,
                timestamp=datetime.now(),
            )

            # Perform OCR if enabled
            if self.ocr_enabled:
                try:
                    context.ocr_text = await self._perform_ocr(screenshot_bytes)
                except Exception as e:
                    self.logger.debug(f"OCR failed: {e}")

            # Detect changes
            if self.last_context:
                context.changed_since_last = self._detect_change(
                    self.last_context, context
                )

            self.last_context = context
            return context

        except Exception as e:
            self.logger.error(f"Capture error: {e}")
            return self.last_context or ScreenContext()

    async def _perform_ocr(self, screenshot_bytes: Optional[bytes]) -> Optional[str]:
        """Extract text from screenshot using OCR."""
        if not screenshot_bytes or not self.ocr_enabled:
            return None

        try:
            # Placeholder for OCR integration (pytesseract, etc.)
            # For now, return None as pytesseract requires system tesseract binary
            self.logger.debug("OCR placeholder - implement with pytesseract")
            return None
        except Exception as e:
            self.logger.debug(f"OCR error: {e}")
            return None

    def _get_active_window(self) -> Optional[str]:
        """Get currently active window title."""
        try:
            import pygetwindow

            active = pygetwindow.getActiveWindow()
            if active:
                return active.title
        except Exception as e:
            self.logger.debug(f"Get active window error: {e}")
        return None

    def _detect_change(
        self, prev_context: ScreenContext, new_context: ScreenContext
    ) -> bool:
        """Detect if screen has changed significantly."""
        # Simple heuristic: different active window or title change
        if prev_context.active_window != new_context.active_window:
            return True
        return False

    def get_current_context(self) -> Optional[ScreenContext]:
        """Get the last captured screen context."""
        return self.last_context

    def pause(self) -> None:
        """Pause perception."""
        self._running = False
        self.logger.info("Screen perception paused")

    def resume(self) -> None:
        """Resume perception."""
        self._running = True
        self.logger.info("Screen perception resumed")
