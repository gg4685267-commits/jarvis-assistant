"""Persistent screen state, deltas, and a cost-ordered escalation ladder.

The naive design - screenshot, send to a model, forget - is expensive, slow, and
amnesiac. This keeps *state*: what is on screen now, what was there before, and
what changed between them, so "what changed?" is answered from a diff rather
than by asking a model to compare two pictures.

Information is gathered cheapest-first:

    L0 WINDOW    active app, title, geometry      microseconds, always on
    L1 UI_TEXT   real text from native controls   milliseconds, no extra deps
    L2 OCR       rendered text                    ~100ms, needs tesseract
    L3 PIXELS    region diff / change digest      ~10ms
    L4 VISION    a vision model                   seconds + tokens

Escalation only happens when a cheaper source cannot answer the question, so an
idle desktop costs almost nothing and a genuine "what is this error?" gets the
detail it needs.

Everything read from the screen is `Untrusted`.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence

from .untrusted import Untrusted

logger = logging.getLogger("jarvis.perception.screen")

#: How many past states to keep. Bounded on purpose: unbounded screen history is
#: both a memory leak and a privacy liability.
HISTORY_LIMIT = 24


class Source(IntEnum):
    """Where an observation came from, ordered by cost."""

    WINDOW = 0
    UI_TEXT = 1
    OCR = 2
    PIXELS = 3
    VISION = 4

    @property
    def label(self) -> str:
        return self.name.lower()


@dataclass
class ScreenState:
    """What was true on screen at one moment."""

    active_app: Optional[str] = None
    window_title: Optional[str] = None
    geometry: Optional[tuple] = None
    process: Optional[str] = None
    #: Text read from the screen. Always untrusted.
    visible_text: Optional[Untrusted] = None
    #: Cheap digest of the pixels, for change detection without keeping images.
    pixel_digest: Optional[str] = None
    sources: List[Source] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def age_seconds(self) -> float:
        return (datetime.now() - self.timestamp).total_seconds()

    def is_stale(self, seconds: float = 5.0) -> bool:
        return self.age_seconds > seconds

    def summary(self) -> str:
        app = self.active_app or "unknown app"
        title = f" - {self.window_title}" if self.window_title else ""
        return f"{app}{title}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "active_app": self.active_app,
            "window_title": self.window_title,
            "process": self.process,
            "geometry": self.geometry,
            "has_text": bool(self.visible_text and self.visible_text.content),
            "sources": [s.label for s in self.sources],
            "timestamp": self.timestamp.isoformat(),
            "age_s": round(self.age_seconds, 2),
        }


@dataclass
class ScreenDelta:
    """What changed between two states, and how significant it was."""

    previous: Optional[ScreenState]
    current: ScreenState
    application_changed: bool = False
    title_changed: bool = False
    pixels_changed: bool = False
    added_text: List[str] = field(default_factory=list)
    removed_text: List[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return any(
            (
                self.application_changed,
                self.title_changed,
                self.pixels_changed,
                self.added_text,
                self.removed_text,
            )
        )

    @property
    def significance(self) -> float:
        """0.0-1.0. Drives whether this is worth an event or a memory."""
        return min(
            1.0,
            0.6 * self.application_changed
            + 0.25 * self.title_changed
            + 0.1 * self.pixels_changed
            + min(0.4, 0.04 * len(self.added_text)),
        )

    def describe(self) -> str:
        """A sentence a person would accept as an answer to "what changed?"."""
        if not self.changed:
            return "Nothing has changed on screen."

        parts: List[str] = []
        if self.application_changed:
            was = self.previous.summary() if self.previous else "nothing"
            parts.append(f"You switched from {was} to {self.current.summary()}")
        elif self.title_changed:
            parts.append(f"The window changed to {self.current.window_title!r}")

        if self.added_text:
            preview = "; ".join(line[:80] for line in self.added_text[:3])
            parts.append(f"new text appeared: {preview}")
        elif self.pixels_changed and not parts:
            parts.append(f"the contents of {self.current.summary()} changed")

        return ". ".join(parts) + "."

    def to_dict(self) -> Dict[str, Any]:
        return {
            "application_changed": self.application_changed,
            "title_changed": self.title_changed,
            "pixels_changed": self.pixels_changed,
            "added_text": self.added_text[:20],
            "significance": round(self.significance, 2),
            "description": self.describe(),
        }


def _digest(raw: bytes, samples: int = 2048) -> str:
    """Cheap change signature: hash an even sample of the frame."""
    if not raw:
        return ""
    stride = max(1, len(raw) // samples)
    return hashlib.blake2b(raw[::stride], digest_size=12).hexdigest()


def _lines(text: Optional[Untrusted]) -> List[str]:
    return (
        [line.strip() for line in text.content.splitlines() if line.strip()]
        if text and text.content
        else []
    )


class ScreenObserver:
    """Maintains live screen state and answers questions from it.

    Reused rather than rebuilt: raw capture and OCR come from the existing
    `ScreenPerception`; this adds the temporal layer, the escalation policy and
    the trust boundary around what it reads.
    """

    def __init__(self, perception=None, history_limit: int = HISTORY_LIMIT, bus=None):
        self._perception = perception
        self.history: List[ScreenState] = []
        self.history_limit = history_limit
        self.bus = bus
        self.last_delta: Optional[ScreenDelta] = None
        self.paused = False
        self.logger = logger
        #: Set when a source proves unusable, so we stop paying for it.
        self._unavailable: set = set()

    # ---- capture -----------------------------------------------------------

    @property
    def perception(self):
        """The raw capture backend, built lazily so importing costs nothing."""
        if self._perception is None:
            from ..planner.perception.screen import ScreenPerception

            self._perception = ScreenPerception(enabled=True, ocr_enabled=True)
        return self._perception

    @property
    def current(self) -> Optional[ScreenState]:
        return self.history[-1] if self.history else None

    @property
    def previous(self) -> Optional[ScreenState]:
        return self.history[-2] if len(self.history) > 1 else None

    def available_sources(self) -> List[Source]:
        return [s for s in Source if s not in self._unavailable]

    async def observe(self, upto: Source = Source.PIXELS) -> ScreenState:
        """Build a new state, gathering sources up to the requested level."""
        if self.paused:
            return self.current or ScreenState()

        state = ScreenState()
        await self._window(state)

        if upto >= Source.UI_TEXT and Source.UI_TEXT not in self._unavailable:
            await self._ui_text(state)
        if (
            upto >= Source.OCR
            and Source.OCR not in self._unavailable
            and not (state.visible_text and state.visible_text.content)
        ):
            await self._ocr(state)
        if upto >= Source.PIXELS:
            await self._pixels(state)

        self._push(state)
        return state

    def _push(self, state: ScreenState) -> None:
        previous = self.current
        self.history.append(state)
        del self.history[: max(0, len(self.history) - self.history_limit)]
        self.last_delta = self.diff(previous, state)

    # ---- sources -----------------------------------------------------------

    async def _window(self, state: ScreenState) -> None:
        """L0: which window is in front. Cheap enough to run constantly."""
        try:
            import win32gui
            import win32process

            handle = win32gui.GetForegroundWindow()
            state.window_title = win32gui.GetWindowText(handle) or None
            state.geometry = win32gui.GetWindowRect(handle)
            state.process = self._process_name(handle, win32process)
            state.active_app = state.process or state.window_title
            state.sources.append(Source.WINDOW)
        except Exception as e:
            self.logger.debug(f"window source failed: {e}")
            await self._window_fallback(state)

    @staticmethod
    def _process_name(handle, win32process) -> Optional[str]:
        try:
            import psutil

            _, pid = win32process.GetWindowThreadProcessId(handle)
            return psutil.Process(pid).name().removesuffix(".exe")
        except Exception:
            return None

    async def _window_fallback(self, state: ScreenState) -> None:
        try:
            import pygetwindow

            active = pygetwindow.getActiveWindow()
            if active:
                state.window_title = active.title
                state.active_app = active.title
                state.sources.append(Source.WINDOW)
        except Exception as e:
            self.logger.debug(f"window fallback failed: {e}")

    async def _ui_text(self, state: ScreenState) -> None:
        """L1: the accessibility tree - exact text, no pixels, no OCR guesswork.

        UI Automation is the right source here: Electron apps, browsers and
        native windows all publish their content through it, so this reads what
        the screen actually says rather than what a recogniser thinks it says.
        Win32 child-window text is kept as a fallback for the rare window that
        exposes no UIA tree.

        Bounded by node count and depth - a full tree walk of a busy editor can
        take seconds, and perception must never be the slow part of the system.
        """
        def _read() -> tuple[List[str], str]:
            try:
                import uiautomation as auto
            except ImportError:
                return self._win32_text(), "ui-controls"

            found: List[str] = []
            try:
                window = auto.GetForegroundControl()
                budget = 400
                stack = [(window, 0)]
                while stack and budget > 0:
                    node, depth = stack.pop()
                    budget -= 1
                    if depth > 12:
                        continue
                    try:
                        text = (node.Name or "").strip()
                        if text and len(text) > 1:
                            found.append(text)
                        if node.ControlTypeName in ("EditControl", "DocumentControl"):
                            pattern = node.GetValuePattern() if node.IsValuePatternAvailable() else None
                            if pattern and pattern.Value:
                                found.append(pattern.Value.strip())
                        stack.extend((child, depth + 1) for child in node.GetChildren())
                    except Exception:
                        continue
            except Exception:
                return self._win32_text(), "ui-controls"
            return (found, "uia") if found else (self._win32_text(), "ui-controls")

        try:
            texts, kind = await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(None, _read), timeout=4.0
            )
        except (asyncio.TimeoutError, Exception) as e:
            self.logger.debug(f"ui text failed: {e}")
            return

        if texts:
            state.visible_text = Untrusted(
                content="\n".join(dict.fromkeys(texts))[:8000],
                source=f"{kind}:{state.active_app or 'unknown'}",
            )
            state.sources.append(Source.UI_TEXT)

    @staticmethod
    def _win32_text() -> List[str]:
        """Fallback: visible child-window captions."""
        import win32gui

        found: List[str] = []

        def _walk(child, _):
            try:
                if win32gui.IsWindowVisible(child):
                    text = win32gui.GetWindowText(child)
                    if text and text.strip():
                        found.append(text.strip())
            except Exception:
                pass
            return True

        try:
            win32gui.EnumChildWindows(win32gui.GetForegroundWindow(), _walk, None)
        except Exception:
            pass
        return found

    async def _ocr(self, state: ScreenState) -> None:
        """L2: rendered text, for windows that expose no accessibility tree.

        Uses Windows' own OCR engine, which needs no external binary and never
        leaves the machine. Electron apps and browsers publish little or nothing
        through UI Automation, so without this level JARVIS would be blind to
        exactly the applications people spend their day in.
        """
        try:
            text = await self._windows_ocr()
        except Exception as e:
            self.logger.debug(f"ocr failed: {e}")
            text = None

        if text is None:
            # Fall back to whatever the capture backend can manage, then stop
            # paying for a level that has proven it cannot answer.
            try:
                snapshot = await self.perception.capture()
                text = snapshot.ocr_text
            except Exception:
                text = None
            if not text:
                self._unavailable.add(Source.OCR)
                self.logger.info("OCR unavailable; relying on window and UI text")
                return

        if text.strip():
            state.visible_text = Untrusted(
                content=text[:8000], source=f"ocr:{state.active_app or 'screen'}"
            )
            state.sources.append(Source.OCR)

    async def _windows_ocr(self) -> Optional[str]:
        """Recognise text in the foreground window using the OS OCR engine."""
        def _run() -> Optional[str]:
            import asyncio as _asyncio
            import io

            import mss
            import win32gui
            from PIL import Image
            from winsdk.windows.graphics.imaging import (
                BitmapDecoder,
                BitmapPixelFormat,
            )
            from winsdk.windows.media.ocr import OcrEngine
            from winsdk.windows.storage.streams import (
                DataWriter,
                InMemoryRandomAccessStream,
            )

            engine = OcrEngine.try_create_from_user_profile_languages()
            if engine is None:
                return None

            left, top, right, bottom = win32gui.GetWindowRect(
                win32gui.GetForegroundWindow()
            )
            if right - left < 10 or bottom - top < 10:
                return None

            with mss.mss() as sct:
                shot = sct.grab(
                    {"left": left, "top": top,
                     "width": right - left, "height": bottom - top}
                )
            buffer = io.BytesIO()
            Image.frombytes("RGB", shot.size, shot.rgb).save(buffer, format="BMP")
            payload = buffer.getvalue()

            async def _recognise() -> str:
                stream = InMemoryRandomAccessStream()
                writer = DataWriter(stream)
                writer.write_bytes(payload)
                await writer.store_async()
                await writer.flush_async()
                stream.seek(0)

                decoder = await BitmapDecoder.create_async(stream)
                bitmap = await decoder.get_software_bitmap_async(
                    BitmapPixelFormat.BGRA8, decoder.bitmap_alpha_mode
                )
                result = await engine.recognize_async(bitmap)
                return result.text or ""

            return _asyncio.run(_recognise())

        return await asyncio.wait_for(
            asyncio.get_running_loop().run_in_executor(None, _run), timeout=12.0
        )

    async def _pixels(self, state: ScreenState) -> None:
        """L3: a digest that detects change without retaining images."""
        try:
            snapshot = await self.perception.capture()
            if snapshot.screenshot:
                state.pixel_digest = _digest(snapshot.screenshot)
                state.sources.append(Source.PIXELS)
        except Exception as e:
            self.logger.debug(f"pixel source failed: {e}")

    # ---- deltas ------------------------------------------------------------

    @staticmethod
    def diff(previous: Optional[ScreenState], current: ScreenState) -> ScreenDelta:
        """Compare two states. Text diffing is line-set based, which is enough
        to answer "what appeared?" without a full sequence alignment."""
        if previous is None:
            return ScreenDelta(previous=None, current=current, application_changed=True)

        before, after = set(_lines(previous.visible_text)), set(_lines(current.visible_text))
        return ScreenDelta(
            previous=previous,
            current=current,
            application_changed=previous.active_app != current.active_app,
            title_changed=previous.window_title != current.window_title,
            pixels_changed=bool(
                previous.pixel_digest
                and current.pixel_digest
                and previous.pixel_digest != current.pixel_digest
            ),
            added_text=sorted(after - before)[:40],
            removed_text=sorted(before - after)[:40],
        )

    def since(self, seconds: float) -> Optional[ScreenDelta]:
        """Delta between now and the oldest state within a time window."""
        if not self.current:
            return None
        cutoff = self.current.timestamp.timestamp() - seconds
        older = [s for s in self.history if s.timestamp.timestamp() <= cutoff]
        return self.diff(older[-1] if older else None, self.current)

    # ---- answering ---------------------------------------------------------

    async def read(self, refresh_after: float = 2.0) -> ScreenState:
        """Current state, refreshed only if what we hold has gone stale."""
        if self.current is None or self.current.is_stale(refresh_after):
            return await self.observe(upto=Source.OCR)
        return self.current

    async def describe(self) -> Dict[str, Any]:
        """Answer "what is on my screen?" from live state.

        Returns the fenced observation separately from the metadata so callers
        put untrusted content in exactly one place in the prompt.
        """
        state = await self.read()
        from .untrusted import fence

        return {
            "summary": state.summary(),
            "state": state.to_dict(),
            "observation": fence(state.visible_text) if state.visible_text else "",
            "hostile": bool(state.visible_text and state.visible_text.looks_hostile),
            "sources": [s.label for s in state.sources],
            "delta": self.last_delta.to_dict() if self.last_delta else None,
        }

    def needs_vision(self, question: str = "") -> bool:
        """Whether the cheap sources cannot answer, so vision is justified.

        Deliberately conservative: a vision call is seconds and tokens, so it
        must be earned by an actual gap, not by a vague-sounding request.
        """
        state = self.current
        if state is None:
            return False
        has_text = bool(state.visible_text and state.visible_text.content.strip())
        visual_question = bool(
            re.search(
                r"\b(look|image|picture|screenshot|colou?r|chart|diagram|icon|layout)\b",
                question.lower(),
            )
        )
        return visual_question or not has_text
