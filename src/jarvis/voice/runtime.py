"""The persistent voice runtime: microphone in, verified action out.

What this replaces was not a runtime at all. `main.py` recorded on a hotkey
press, transcribed, reasoned and spoke, in one straight line, with no state
anyone could observe, no wake word, and an "interrupt" that cancelled an
asyncio task while the audio kept playing. `perception/voice.py` had a nicer
state machine but nothing called it. This module is the loop that was missing,
built out of the pieces that already exist - `AudioCapture` for the
microphone, `FastPathRouter` for routing, `LatencyTracker` for the numbers.

The pipeline, and where each stage's cost is paid:

    MIC -> VAD -------------------- free, local, always on
        -> WAKE ------------------- one short local transcription
        -> COMMAND ---------------- reuses that same transcription
        -> ROUTE ------------------ microseconds, no model
        -> EXECUTE ---------------- a tool, or the planner if it must
        -> VERIFY ----------------- the existing engine's verifier
        -> TTS -------------------- one synthesis, interruptible

The single biggest latency win here is not a faster model. It is that
"jarvis, open chrome" is transcribed *once*: the wake detector already has
the words after the wake phrase, so there is no second listen and no second
transcription. A wake word that costs an extra round trip is a wake word that
makes the assistant feel slower than a keyboard.

The second win is that barge-in is real. While speech is playing, a VAD
monitor listens on the microphone; the instant it hears the user, it calls
`AudioPlayer.stop()`, which aborts the output stream rather than politely
asking a background thread to finish.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..fastpath.latency import LatencyTracker
from .commands import RouteKind, VoiceCommandRouter, VoiceIntent, VoiceRoute
from .eager import EagerTranscriber
from .player import AudioPlayer, PlaybackResult
from .vad import FRAME_SAMPLES, SAMPLE_RATE, SpeechSegmenter, StreamingVAD, VadConfig

logger = logging.getLogger("jarvis.voice.runtime")


class VoicePhase(str, Enum):
    """Every state the runtime can be observed in, including the bad ones."""

    IDLE = "idle"
    LISTENING = "listening"
    WAKE_DETECTED = "wake_detected"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    EXECUTING = "executing"
    SPEAKING = "speaking"
    BARGE_IN = "barge_in"
    CANCELLED = "cancelled"
    ERROR = "error"

    @property
    def interruptible(self) -> bool:
        return self in (VoicePhase.SPEAKING, VoicePhase.THINKING, VoicePhase.EXECUTING)


@dataclass
class VoiceLoopConfig:
    """Tuning that a person might reasonably want to change."""

    require_wake: bool = True
    #: After JARVIS replies, listen briefly without needing the wake word
    #: again - a conversation should not require re-addressing every sentence.
    follow_up_seconds: float = 8.0
    max_utterance_seconds: float = 30.0
    barge_in: bool = True
    #: Longest a reply may play before the barge-in monitor gives up waiting.
    max_speech_seconds: float = 60.0
    reconnect_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 15.0


@dataclass
class TurnLatency:
    """The numbers the performance gate actually asks for, per turn."""

    wake_to_transcript_ms: float = 0.0
    transcript_to_first_action_ms: float = 0.0
    first_action_to_verified_ms: float = 0.0
    tts_ms: float = 0.0
    barge_in_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {k: round(v, 1) for k, v in self.__dict__.items() if v}


@dataclass
class VoiceTurn:
    """One utterance, from audio to spoken answer."""

    transcript: str = ""
    route: Optional[VoiceRoute] = None
    reply: Optional[str] = None
    latency: TurnLatency = field(default_factory=TurnLatency)
    ok: bool = False
    error: Optional[str] = None
    woke: bool = True
    model_calls: int = 0
    phases: Tuple[str, ...] = ()
    at: datetime = field(default_factory=datetime.now)

    @property
    def instant(self) -> bool:
        return bool(self.route and self.route.instant)


class SoundDeviceMicrophone:
    """The real microphone, wrapping the `AudioCapture` that already exists.

    `AudioCapture` records an utterance and stops on silence, which is exactly
    what a command needs. It has no notion of "is anyone talking right now",
    which is exactly what barge-in needs, so that half is added here as a
    short-lived stream that is opened only while JARVIS is speaking.
    """

    def __init__(self, capture: Any = None, vad_config: Optional[VadConfig] = None):
        self.capture = capture
        self.vad_config = vad_config or VadConfig()
        self.logger = logger
        self._stop_monitor = False
        #: An EagerTranscriber, when set: transcribes during the closing silence.
        self.eager: Any = None

    @classmethod
    def build(cls, vad_config: Optional[VadConfig] = None) -> Optional["SoundDeviceMicrophone"]:
        """Build against real hardware, or return None and say why."""
        try:
            from ..audio.capture import AudioCapture

            config = vad_config or VadConfig()
            return cls(
                AudioCapture(
                    speech_threshold=config.speech_threshold,
                    silence_duration_ms=config.silence_ms,
                    start_timeout_ms=config.start_timeout_ms,
                ),
                config,
            )
        except Exception as e:
            logger.warning(f"microphone unavailable: {e}")
            return None

    async def record_utterance(self, max_seconds: float = 30.0) -> Any:
        eager = self.eager
        if eager is None:
            audio = await self.capture.record_until_silence(max_duration_seconds=int(max_seconds))
        else:
            eager.forget()
            eager.bind(asyncio.get_running_loop())
            audio = await self.capture.record_until_silence(
                max_duration_seconds=int(max_seconds),
                on_pause=eager.start,
                on_resume=eager.cancel,
            )
        return audio if audio is not None and len(audio) else None

    async def wait_for_speech(self, timeout_seconds: float) -> bool:
        """True as soon as the user starts talking, False if they never do."""
        return await asyncio.get_running_loop().run_in_executor(
            None, self._monitor_blocking, timeout_seconds
        )

    def _monitor_blocking(self, timeout_seconds: float) -> bool:  # pragma: no cover - hardware
        import sounddevice as sd

        vad = StreamingVAD(self.vad_config)
        deadline = time.monotonic() + timeout_seconds
        self._stop_monitor = False
        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, blocksize=FRAME_SAMPLES, dtype="float32"
            ) as stream:
                consecutive = 0
                while time.monotonic() < deadline and not self._stop_monitor:
                    frame, _ = stream.read(FRAME_SAMPLES)
                    if vad.is_speech(frame.reshape(-1)):
                        consecutive += 1
                        if consecutive >= self.vad_config.trigger_frames:
                            return True
                    else:
                        consecutive = 0
        except Exception as e:
            self.logger.debug(f"barge-in monitor stopped: {e}")
        return False

    def stop_monitor(self) -> None:
        self._stop_monitor = True


class VoiceLoop:
    """Voice as a persistent, observable, interruptible runtime."""

    def __init__(
        self,
        *,
        mic: Any = None,
        transcriber: Any = None,
        tts: Any = None,
        player: Optional[AudioPlayer] = None,
        wake: Any = None,
        router: Optional[VoiceCommandRouter] = None,
        bus: Any = None,
        on_command: Optional[Callable] = None,
        config: Optional[VoiceLoopConfig] = None,
        latency: Optional[LatencyTracker] = None,
        speaker: Any = None,
        telemetry: Any = None,
        face: Any = None,
        focus: Any = None,
        on_ambient: Optional[Callable] = None,
    ):
        self.mic = mic
        self.transcriber = transcriber
        self.tts = tts
        self.player = player or AudioPlayer()
        self.wake = wake
        self.router = router or VoiceCommandRouter()
        self.bus = bus
        self.on_command = on_command
        self.config = config or VoiceLoopConfig()
        self.latency = latency or LatencyTracker()
        self.logger = logger
        self._speech_cancel = asyncio.Event()

        self.phase = VoicePhase.IDLE
        self.turns: List[VoiceTurn] = []
        self.last_reply: Optional[str] = None
        self.running = False
        self.errors = 0
        self.reconnects = 0
        self.barge_ins = 0
        self._cancel = asyncio.Event()
        self._stop = asyncio.Event()
        self._phase_history: List[str] = []
        #: The voice lock (voice/speaker.py). None, or not enrolled: open.
        self.speaker = speaker
        #: The face fallback (perception/face.py), tried only when the voice
        #: lock refuses. None, or not enrolled: no fallback.
        self.face = face
        #: The HUD/island hub, for the "wake", "clap" and "verified" pops.
        self.telemetry = telemetry
        #: Until this monotonic time, the next utterance needs no wake word:
        #: set by a double clap (`arm`).
        self._armed_until = 0.0
        self.speaker_rejections = 0
        #: Owner focus (voice/focus.py): mutes other voices in an addressed
        #: utterance. None: the whole utterance is used, as before.
        self.focus = focus
        self.focus_rewrites = 0
        #: Called with (audio, transcript) for every utterance that was NOT
        #: addressed to JARVIS - the song listener's ears. Its text is the
        #: wake pass's, so this costs no extra transcription.
        self.on_ambient = on_ambient
        self._ambient_tasks: set = set()
        self._register_controls()

    # ---- state -------------------------------------------------------------

    async def _to(self, phase: VoicePhase) -> None:
        if phase is self.phase:
            return
        previous, self.phase = self.phase, phase
        self._phase_history.append(phase.value)
        del self._phase_history[:-200]
        self.logger.debug(f"voice {previous.value} -> {phase.value}")
        if self.bus is None:
            return
        try:
            from ..events.bus import EventType

            await self.bus.emit(
                EventType.VOICE_STATE_CHANGED,
                {"from": previous.value, "to": phase.value},
                source="voice",
            )
        except Exception as e:
            self.logger.debug(f"voice event failed: {e}")

    def _pop(self, intent: str, detail: str, idle: bool = False) -> None:
        """Tell the island what just happened. Never raises into the loop."""
        if self.telemetry is None:
            return
        try:
            from ..ui.hub import Phase

            self.telemetry.publish(
                Phase.IDLE if idle else Phase.PERCEIVE, intent=intent, detail=detail
            )
        except Exception as e:
            self.logger.debug(f"island pop failed: {e}")

    def arm(self, seconds: float = 8.0) -> None:
        """A double clap: listen for the next sentence without the wake word.

        Called from the clap listener's thread via the event loop, so it only
        sets a deadline - the loop itself does the listening.
        """
        self._armed_until = time.monotonic() + seconds
        self._pop("clap", "Listening - say your command")

    @property
    def armed(self) -> bool:
        return time.monotonic() < self._armed_until

    async def _voice_is_owner(self, audio: Any, turn: "VoiceTurn") -> bool:
        """The voice lock. True when no lock is set up, or the voice is his."""
        speaker = self.speaker
        if speaker is None or not getattr(speaker, "enrolled", False):
            return True
        try:
            verdict = await asyncio.to_thread(speaker.verify, audio)
        except Exception as e:
            # A broken model must not silently open the lock.
            self.logger.error(f"voice check failed, ignoring command: {e}")
            verdict = None
        if verdict is not None and verdict.accepted:
            self._pop("verified", self._verified_detail(verdict))
            return True
        score = "" if verdict is None else f" (score {verdict.score} < {verdict.threshold})"
        tried_face = self.face is not None and getattr(self.face, "enrolled", False)
        if tried_face and await self._face_is_owner():
            self.logger.info(f"voice not recognised{score}, face recognised: command allowed")
            return True
        self.speaker_rejections += 1
        turn.error = "speaker_rejected"
        self.logger.info(f"voice not recognised, command ignored{score}")
        self._pop(
            "locked",
            "Voice and face not recognised" if tried_face else "Voice not recognised",
            idle=True,
        )
        await self._to(VoicePhase.IDLE)
        return False

    @staticmethod
    def _verified_detail(verdict: Any) -> str:
        """The island's "Voice verified", plus lock v2's confidence and condition."""
        detail = "Voice verified"
        confidence = getattr(verdict, "confidence", 0.0)
        if confidence:
            detail += f" · {confidence:.0%}"
        condition = getattr(verdict, "condition", "normal")
        if condition not in ("normal", "recent", "unknown", "none"):
            detail += f" · {condition}"
        return detail

    @property
    def _lock_active(self) -> bool:
        return self.speaker is not None and bool(getattr(self.speaker, "enrolled", False))

    async def _focus_owner(self, audio: Any, transcript: str) -> Tuple[Any, str]:
        """Mute other voices and re-read only his words (voice/focus.py)."""
        focus = self.focus
        if focus is None or not transcript:
            return audio, transcript  # nothing asked yet: nothing to clean
        try:
            result = await asyncio.to_thread(focus.isolate, audio)
        except Exception as e:
            self.logger.debug(f"owner focus failed, using the whole utterance: {e}")
            return audio, transcript
        if not result.changed:
            return audio, transcript
        from .focus import FOCUS_MIN_KEPT

        if result.kept_fraction <= FOCUS_MIN_KEPT:
            # Mostly someone else. With the lock on, the gated audio makes it
            # refuse; with it off (test mode), keep what was heard.
            return (result.audio if self._lock_active else audio), transcript
        try:
            text = await self.transcriber.transcribe(result.audio)
        except Exception as e:
            self.logger.debug(f"re-transcription after focus failed: {e}")
            text = None
        if not text:
            return result.audio, transcript
        from .commands import strip_wake_word

        self.focus_rewrites += 1
        focused = strip_wake_word(text).strip() or transcript
        self.logger.info(f"owner focus: muted other voices; heard {focused!r} (was {transcript!r})")
        return result.audio, focused

    def _offer_ambient(self, audio: Any, transcript: str) -> None:
        """Hand an unaddressed utterance to the ambient listener, never blocking."""
        if self.on_ambient is None:
            return
        try:
            result = self.on_ambient(audio, transcript)
        except Exception as e:
            self.logger.debug(f"ambient listener failed: {e}")
            return
        if asyncio.iscoroutine(result):
            task = asyncio.create_task(result)
            self._ambient_tasks.add(task)
            task.add_done_callback(self._ambient_done)

    def _ambient_done(self, task: "asyncio.Task") -> None:
        self._ambient_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            self.logger.warning(f"ambient listener failed: {task.exception()}")

    async def _face_is_owner(self) -> bool:
        """The fallback when the voice is refused: his face, turning, on the
        camera. Any failure - no camera, a broken model - keeps the lock shut."""
        self._pop("face", "Voice not matched - look at the camera, turn your head left and right")
        try:
            verdict = await asyncio.to_thread(self.face.check)
        except Exception as e:
            self.logger.error(f"face check failed, ignoring command: {e}")
            return False
        if verdict.accepted:
            self._pop("verified", "Face verified")
            return True
        self.logger.info(f"face check refused: {verdict.reason}")
        return False

    def cancel(self) -> bool:
        """Abandon the current turn. Returns whether there was one to abandon."""
        if self.phase in (VoicePhase.IDLE, VoicePhase.CANCELLED):
            return False
        self._cancel.set()
        self.player.stop()
        self.logger.info(f"voice turn cancelled during {self.phase.value}")
        return True

    def blocked_reason(self) -> Optional[str]:
        """Why the loop cannot run, checked rather than assumed."""
        if self.mic is None:
            return "no microphone source configured"
        if self.transcriber is None:
            return "no transcription available (install faster-whisper or set OPENAI_API_KEY)"
        return None

    # ---- the loop ----------------------------------------------------------

    async def run(self) -> None:
        """Listen continuously until stopped. Survives device failures."""
        blocked = self.blocked_reason()
        if blocked:
            self.logger.error(f"voice loop not started: {blocked}")
            await self._to(VoicePhase.ERROR)
            return

        self.running = True
        self._stop.clear()
        backoff = self.config.reconnect_backoff_seconds
        self.logger.info("voice loop online")

        try:
            while self.running and not self._stop.is_set():
                try:
                    spoke = await self._one_exchange()
                    backoff = self.config.reconnect_backoff_seconds
                    if not spoke:
                        await asyncio.sleep(0)  # yield; stay responsive
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    self.errors += 1
                    self.reconnects += 1
                    self.logger.error(f"voice loop error ({self.errors}): {e}")
                    await self._to(VoicePhase.ERROR)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, self.config.max_backoff_seconds)
                    await self._to(VoicePhase.IDLE)
        finally:
            self.running = False
            await self._to(VoicePhase.IDLE)
            self.logger.info("voice loop stopped")

    async def stop(self) -> None:
        self.running = False
        self._stop.set()
        self.player.stop()

    async def _one_exchange(self) -> bool:
        """One listen-act-speak cycle. True if anything was actually said."""
        await self._to(VoicePhase.LISTENING)
        audio = await self.mic.record_utterance(self.config.max_utterance_seconds)
        if audio is None:
            await self._to(VoicePhase.IDLE)
            return False

        turn = await self.handle_utterance(audio)
        if turn.reply:
            outcome = await self.say(turn.reply)
            # A reply invites an answer: keep listening without the wake word,
            # unless the user already cut in (in which case we are mid-turn).
            if outcome.completed and self.config.follow_up_seconds > 0:
                await self._follow_up()
        await self._to(VoicePhase.IDLE)
        return bool(turn.transcript)

    async def _follow_up(self) -> None:
        """A short wake-free window right after speaking."""
        try:
            await self._to(VoicePhase.LISTENING)
            audio = await asyncio.wait_for(
                self.mic.record_utterance(self.config.follow_up_seconds),
                timeout=self.config.follow_up_seconds + 2.0,
            )
        except (asyncio.TimeoutError, Exception):
            return
        if audio is None:
            return
        turn = await self.handle_utterance(audio, require_wake=False)
        if turn.reply:
            await self.say(turn.reply)

    # ---- one utterance -----------------------------------------------------

    async def handle_utterance(
        self, audio: Any, *, require_wake: Optional[bool] = None
    ) -> VoiceTurn:
        """Wake-check, transcribe, route, execute. The testable core."""
        self._cancel.clear()
        mark = len(self._phase_history)
        started = time.perf_counter()
        turn = VoiceTurn()
        needs_wake = self.config.require_wake if require_wake is None else require_wake
        if self.armed:
            needs_wake = False
            self._armed_until = 0.0

        try:
            transcript = await self._transcribe(audio, needs_wake, turn, started)
            if transcript is None:
                turn.phases = tuple(self._phase_history[mark:])
                return turn
            turn.transcript = transcript

            # Someone talking over him: keep his windows, re-read his words.
            audio, transcript = await self._focus_owner(audio, transcript)
            turn.transcript = transcript

            # Only speech already addressed to JARVIS reaches the voice lock,
            # so room conversation is never embedded, and a stranger's
            # command stops here: no routing, no reply, nothing run.
            if not await self._voice_is_owner(audio, turn):
                turn.transcript = transcript
                turn.phases = tuple(self._phase_history[mark:])
                return turn

            if self._cancel.is_set():
                await self._to(VoicePhase.CANCELLED)
                turn.error = "cancelled"
                turn.phases = tuple(self._phase_history[mark:])
                return turn

            await self._to(VoicePhase.THINKING)
            route = self.router.route(transcript)
            turn.route = route
            turn.model_calls = 1 if route.model_call_needed else 0
            turn.latency.transcript_to_first_action_ms = (
                time.perf_counter() - started
            ) * 1000 - turn.latency.wake_to_transcript_ms

            action_started = time.perf_counter()
            turn.reply = await self._act(route)
            turn.latency.first_action_to_verified_ms = (
                time.perf_counter() - action_started
            ) * 1000
            turn.ok = True
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.errors += 1
            self.logger.error(f"voice turn failed: {e}")
            await self._to(VoicePhase.ERROR)
            turn.error = str(e)
            turn.reply = "Something went wrong handling that."
        finally:
            turn.latency.total_ms = (time.perf_counter() - started) * 1000
            turn.phases = tuple(self._phase_history[mark:])
            self._record(turn)

        return turn

    async def _transcribe(
        self, audio: Any, needs_wake: bool, turn: VoiceTurn, started: float
    ) -> Optional[str]:
        """Get the command text, spending as few transcriptions as possible."""
        if needs_wake and self.wake is not None:
            available, why = self.wake.available()
            if available:
                result = await self.wake.evaluate(audio)
                turn.woke = result.woke
                if not result.woke:
                    self.logger.debug(f"not addressed to JARVIS: {result.reason}")
                    self._offer_ambient(audio, result.transcript)
                    await self._to(VoicePhase.IDLE)
                    return None
                await self._to(VoicePhase.WAKE_DETECTED)
                self._pop("wake", "Listening")
                turn.latency.wake_to_transcript_ms = (time.perf_counter() - started) * 1000
                # The wake pass already transcribed this audio locally. Reusing
                # its text is the difference between one hop and three.
                if result.command:
                    return result.command
                if result.transcript:
                    return ""  # addressed, but nothing asked yet
            else:
                self.logger.debug(f"wake check skipped: {why}")

        await self._to(VoicePhase.TRANSCRIBING)
        text = await self.transcriber.transcribe(audio)
        turn.latency.wake_to_transcript_ms = (time.perf_counter() - started) * 1000
        return (text or "").strip() or None

    async def _act(self, route: VoiceRoute) -> Optional[str]:
        """Answer locally, run a control handler, or hand off to the engine."""
        if route.kind is RouteKind.SPOKEN_REPLY:
            return route.reply

        if route.kind is RouteKind.CONTROL:
            handler = self.router.handler_for(route.intent)
            if handler is None:
                return "I don't have that wired up yet."
            await self._to(VoicePhase.EXECUTING)
            result = handler(route)
            if asyncio.iscoroutine(result):
                result = await result
            return str(result) if result else None

        if self.on_command is None:
            return "I can't act on that right now."

        await self._to(VoicePhase.EXECUTING)
        result = self.on_command(route)
        if asyncio.iscoroutine(result):
            result = await result
        return str(result) if result else None

    # ---- speaking, interruptibly -------------------------------------------

    async def say(self, text: str) -> PlaybackResult:
        """Speak, and stop the instant the user talks over it."""
        if not text or self.tts is None:
            return PlaybackResult(played=False, reason="nothing to say")

        await self._to(VoicePhase.SPEAKING)
        self.last_reply = text
        self._speech_cancel = asyncio.Event()
        synth_started = time.perf_counter()
        rest = None
        try:
            # A streaming engine yields one sentence at a time: speak the
            # first while the rest render, instead of waiting for all of it.
            stream = getattr(self.tts, "stream", None)
            if stream is not None:
                rest = stream(text).__aiter__()
                try:
                    audio = await rest.__anext__()
                except StopAsyncIteration:
                    audio = None
            else:
                audio = await self.tts.synthesize(text)
        except Exception as e:
            self.logger.error(f"synthesis failed: {e}")
            await self._to(VoicePhase.ERROR)
            return PlaybackResult(played=False, reason=str(e))

        if not audio:
            return PlaybackResult(played=False, reason="synthesis returned nothing")
        tts_ms = (time.perf_counter() - synth_started) * 1000
        # With streaming this is time-to-first-audio - what the user waits.
        self.latency.record("tts", tts_ms)

        speak = self._play_stream(audio, rest) if rest is not None else self.player.play(audio)
        if not (self.config.barge_in and hasattr(self.mic, "wait_for_speech")):
            return await speak

        playback = asyncio.create_task(speak)
        monitor = asyncio.create_task(self.mic.wait_for_speech(self.config.max_speech_seconds))

        done, _ = await asyncio.wait({playback, monitor}, return_when=asyncio.FIRST_COMPLETED)

        if monitor in done and not playback.done():
            interrupted = False
            try:
                interrupted = bool(monitor.result())
            except Exception as e:
                self.logger.debug(f"barge-in monitor failed: {e}")
            if interrupted:
                stop_started = time.perf_counter()
                self._speech_cancel.set()  # also stops sentences not yet started
                self.player.stop()
                barge_ms = (time.perf_counter() - stop_started) * 1000
                self.barge_ins += 1
                self.latency.record("barge_in", barge_ms)
                await self._to(VoicePhase.BARGE_IN)
                result = await playback
                result.stopped = True
                result.reason = "interrupted by user"
                self.logger.info(f"barge-in honoured in {barge_ms:.1f} ms")
                return result

        if not monitor.done():
            if hasattr(self.mic, "stop_monitor"):
                self.mic.stop_monitor()
            monitor.cancel()
        result = await playback
        try:
            await monitor
        except (asyncio.CancelledError, Exception):
            pass
        return result

    async def _play_stream(self, first: bytes, rest: Any) -> PlaybackResult:
        """Play sentence N while sentence N+1 renders.

        A producer task pulls rendered sentences into a small queue; playback
        consumes it. Both run on worker threads, so synthesis and playback
        overlap. `_speech_cancel` (set on barge-in) stops before the next
        sentence - `player.stop()` alone only aborts the one now playing.
        """
        queue: asyncio.Queue = asyncio.Queue(maxsize=2)

        async def produce() -> None:
            try:
                async for audio in rest:
                    await queue.put(audio)
            except Exception as e:
                self.logger.error(f"streamed synthesis failed: {e}")
            finally:
                await queue.put(None)

        producer = asyncio.create_task(produce())
        try:
            result = await self.player.play(first)
            while not (result.stopped or self._speech_cancel.is_set()):
                audio = await queue.get()
                if audio is None:
                    break
                spoken = result.duration_ms
                result = await self.player.play(audio)
                result.duration_ms += spoken
            if self._speech_cancel.is_set():
                result.stopped = True
            return result
        finally:
            producer.cancel()
            try:
                await producer
            except (asyncio.CancelledError, Exception):
                pass

    # ---- runtime controls --------------------------------------------------

    def _register_controls(self) -> None:
        """Assistant-level commands the loop can answer about itself."""
        self.router.register_control(VoiceIntent.REPEAT, self._repeat)
        self.router.register_control(VoiceIntent.CANCEL, self._cancel_control)

    def _repeat(self, _route: VoiceRoute) -> str:
        return self.last_reply or "I haven't said anything yet."

    def _cancel_control(self, _route: VoiceRoute) -> str:
        return "Cancelled." if self.cancel() else "Nothing to cancel."

    # ---- reporting ---------------------------------------------------------

    def _record(self, turn: VoiceTurn) -> None:
        self.turns.append(turn)
        del self.turns[:-50]
        latency = turn.latency
        if latency.wake_to_transcript_ms:
            self.latency.record("wake_to_transcript", latency.wake_to_transcript_ms)
        if latency.transcript_to_first_action_ms:
            self.latency.record(
                "transcript_to_first_action", latency.transcript_to_first_action_ms
            )
        if latency.first_action_to_verified_ms:
            self.latency.record(
                "first_action_to_verified", latency.first_action_to_verified_ms
            )
        if latency.total_ms:
            self.latency.record("voice_turn", latency.total_ms)

    def status(self) -> Dict[str, Any]:
        return {
            "phase": self.phase.value,
            "running": self.running,
            "blocked": self.blocked_reason(),
            "turns": len(self.turns),
            "errors": self.errors,
            "reconnects": self.reconnects,
            "barge_ins": self.barge_ins,
            "wake": self.wake.stats() if self.wake is not None else None,
            "voice_lock": self.speaker.stats() if self.speaker is not None else None,
            "face_lock": self.face.stats() if self.face is not None else None,
            "focus": self.focus.stats() if hasattr(self.focus, "stats") else None,
            "focus_rewrites": self.focus_rewrites,
            "speaker_rejections": self.speaker_rejections,
            "routing": self.router.stats(),
        }

    def metrics(self) -> Dict[str, Any]:
        """The performance-gate numbers, measured rather than estimated."""
        answered = [t for t in self.turns if t.transcript]
        model_calls = sum(t.model_calls for t in answered)
        return {
            "latency_ms": self.latency.summary(),
            "turns": len(answered),
            "model_calls": model_calls,
            "model_calls_per_turn": (
                round(model_calls / len(answered), 3) if answered else 0.0
            ),
            "instant_turns": sum(1 for t in answered if t.instant),
            "barge_ins": self.barge_ins,
            "errors": self.errors,
            "early_transcription": (
                self.transcriber.stats() if isinstance(self.transcriber, EagerTranscriber) else None
            ),
        }
