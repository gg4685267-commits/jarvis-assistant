"""JARVIS Screen Perception - Always-on visual context and OCR."""

import asyncio
import logging
from datetime import datetime
from typing import Optional

import mss
import numpy as np

from ...core.types import ScreenContext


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
        #: Set once when OCR proves unavailable, so we warn a single time.
        self._ocr_unavailable = False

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
                frame_size = (screenshot.width, screenshot.height)

            active_window = self._get_active_window()

            context = ScreenContext(
                screenshot=screenshot_bytes,
                active_window=active_window,
                active_window_title=active_window,
                timestamp=datetime.now(),
            )

            if self.ocr_available and screenshot_bytes:
                try:
                    context.ocr_text = await self._perform_ocr(
                        _RawFrame(screenshot_bytes, frame_size)
                    )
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

    async def _perform_ocr(self, image) -> Optional[str]:
        """Extract on-screen text.

        Tesseract is optional and often absent, so this degrades in stages
        rather than failing: if the engine or its Python binding is missing,
        OCR turns itself off for the rest of the session and says so once.
        Callers get None, never an exception.
        """
        if image is None or not self.ocr_enabled:
            return None

        if self._ocr_unavailable:
            return None

        def _extract() -> Optional[str]:
            try:
                import pytesseract
                from PIL import Image
            except ImportError as e:
                self._disable_ocr(f"{e}; install pytesseract and pillow")
                return None

            try:
                frame = (
                    image
                    if isinstance(image, Image.Image)
                    else Image.frombytes("RGB", image.size, image.rgb)
                )
                text = pytesseract.image_to_string(frame)
                return text.strip() or None
            except Exception as e:
                # Missing the tesseract binary raises at call time, not import.
                if "tesseract" in str(e).lower():
                    self._disable_ocr(
                        "the tesseract binary is not on PATH; "
                        "install it to enable screen text"
                    )
                    return None
                self.logger.debug(f"OCR failed: {e}")
                return None

        return await asyncio.get_running_loop().run_in_executor(None, _extract)

    def _disable_ocr(self, reason: str) -> None:
        """Turn OCR off for the session, warning exactly once."""
        if not self._ocr_unavailable:
            self.logger.warning(f"OCR disabled: {reason}")
        self._ocr_unavailable = True

    @property
    def ocr_available(self) -> bool:
        return self.ocr_enabled and not self._ocr_unavailable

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
        """Whether the screen changed meaningfully since the last capture.

        Window changes are the strongest signal. Failing that, compare a cheap
        digest of the pixels so a repaint inside the same window (a new page, a
        test run finishing) is not invisible the way a title-only check makes it.
        """
        if prev_context.active_window != new_context.active_window:
            return True

        previous, current = prev_context.screenshot, new_context.screenshot
        if not previous or not current:
            return False
        if len(previous) != len(current):
            return True
        return _digest(previous) != _digest(current)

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


class _RawFrame:
    """Minimal stand-in for an mss screenshot, so OCR can rebuild the image."""

    __slots__ = ("rgb", "size")

    def __init__(self, rgb: bytes, size):
        self.rgb = rgb
        self.size = size


def _digest(raw: bytes, samples: int = 4096) -> str:
    """Cheap perceptual-ish digest: hash a fixed sample of the pixels.

    Hashing whole frames every few seconds is wasteful, so this samples evenly
    across the buffer - enough to notice real repaints, cheap enough to run
    continuously.
    """
    import hashlib

    if len(raw) <= samples:
        return hashlib.blake2b(raw, digest_size=16).hexdigest()
    stride = len(raw) // samples
    return hashlib.blake2b(raw[::stride], digest_size=16).hexdigest()
