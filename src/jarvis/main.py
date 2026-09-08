"""JARVIS Main - Entry point and orchestration bootstrap."""

import asyncio
import io
import logging
import sys
from pathlib import Path

from .audio.capture import AudioCapture
from .brain.models import build_default_router
from .calibration import build_engine
from .calibration.console import ConsoleReviewer, enable_utf8_output
from .commands.actions import console_confirm
from .config import Config
from .events.bus import EventType, get_bus
from .hotkey.pushtotalk import PushToTalkHotkey
from .planner.perception.screen import ScreenPerception
from .speech.stt import SpeechToText
from .speech.tts import TextToSpeech
from .tasks.action_engine import ActionEngine


PROJECT_ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger("jarvis.main")


def configure_logging(level: str = "INFO") -> None:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / "jarvis.log", encoding="utf-8"),
        ],
    )


class JARVIS:
    """Main JARVIS application."""

    def __init__(self):
        self.logger = logging.getLogger("jarvis.main")
        self.config = Config(
            env_file=str(PROJECT_ROOT / ".env"),
            config_file=str(PROJECT_ROOT / "config" / "settings.yaml"),
        )
        self.running = False

        self.stt: SpeechToText | None = None
        self.tts: TextToSpeech | None = None
        self.audio: AudioCapture | None = None
        self.actions: ActionEngine | None = None
        self.perception: ScreenPerception | None = None
        self.hotkey: PushToTalkHotkey | None = None
        self.bus = get_bus()

        self.calibration = build_engine(PROJECT_ROOT)
        self.profile = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._busy = False

    async def ensure_calibrated(self) -> bool:
        """Run first-run calibration if needed. False means the user backed out."""
        if not self.calibration.needs_calibration():
            self.profile = self.calibration.load_profile()
            return True

        enable_utf8_output()
        reviewer = ConsoleReviewer()
        reviewer.banner(profile_exists=False)

        result = await self.calibration.calibrate(reviewer)
        reviewer.summary(result.profile, result)

        if result.aborted:
            return False

        self.profile = result.profile
        return True

    def preference(self, section: str, key: str, default=None):
        """Read a calibrated preference, falling back when uncalibrated."""
        if self.profile is None:
            return default
        value = self.profile.get(section, key, None)
        return default if value is None else value

    async def initialize(self) -> bool:
        """Initialize all components. Returns False if anything required is unavailable."""
        self.logger.info("=" * 60)
        self.logger.info("JARVIS Initializing...")
        self.logger.info("=" * 60)

        try:
            if not self.config.validate():
                self.logger.error("Configuration validation failed (is OPENAI_API_KEY set?)")
                return False

            # Provider-independent brain: local first, cloud fallback. Any one
            # working provider is enough, so a missing LM Studio is not fatal.
            self.llm = build_default_router(bus=self.bus, config=self.config)
            if not await self.llm.health_check():
                self.logger.error(
                    "No model provider is reachable. Start LM Studio "
                    "(Developer -> Start Server) or set ANTHROPIC_API_KEY/"
                    "OPENAI_API_KEY in .env."
                )
                return False
            self.logger.info(f"Brain providers: {self.llm.describe()}")

            openai_key = self.config.get_openai_key()
            voice_config = self.config.get_voice_config()

            # Calibrated preferences win over config defaults.
            self.stt = SpeechToText(
                api_key=openai_key,
                model=voice_config["stt_model"],
                language=self._stt_language(),
            )
            self.tts = TextToSpeech(
                api_key=openai_key,
                model=voice_config["tts_model"],
                voice=self.preference("voice", "tts_voice", voice_config["tts_voice"]),
            )

            self.audio = AudioCapture(
                vad_enabled=True,
                silence_duration_ms=self.preference("voice", "silence_ms", 700),
            )
            if not await self.audio.test_device():
                self.logger.error("Microphone unavailable")
                return False

            # Screen perception only when calibration permitted it.
            screen_config = self.config.get_screen_config()
            if self.preference("environment", "screen_perception", False):
                self.perception = ScreenPerception(
                    capture_interval_ms=screen_config.get("capture_interval_ms", 3000),
                    enabled=True,
                    ocr_enabled=screen_config.get("ocr_enabled", True),
                )

            # The one execution path: plan -> permission -> tools -> verify.
            self.actions = ActionEngine(
                llm=self.llm,
                profile=self.profile,
                project_root=PROJECT_ROOT,
                confirmation_handler=console_confirm,
                perception=self.perception,
                bus=self.bus,
            )
            self.logger.info(
                f"{len(self.actions.registry.tools)} tools available to voice"
            )

            self.hotkey = PushToTalkHotkey(
                hotkey_combo=self.preference(
                    "voice", "hotkey", voice_config["hotkey"]
                ),
                on_pressed=self._on_hotkey_pressed,
            )

            self.logger.info("JARVIS initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Initialization failed: {e}", exc_info=True)
            return False

    async def run(self) -> None:
        """Run the JARVIS main loop."""
        if not await self.ensure_calibrated():
            self.logger.info("Calibration cancelled; not starting")
            return

        if not await self.initialize():
            self.logger.error("Failed to initialize JARVIS")
            sys.exit(1)

        self._loop = asyncio.get_running_loop()
        self.running = True
        hotkey_task = asyncio.create_task(self.hotkey.start_async())

        name = self.preference("identity", "preferred_name", "")
        greeting = f"JARVIS online{f', {name}' if name else ''}."
        self.logger.info(
            f"{greeting} Press {self.hotkey.hotkey} to talk, Ctrl+C to quit."
        )

        try:
            while self.running:
                await asyncio.sleep(0.1)
        except (KeyboardInterrupt, asyncio.CancelledError):
            self.logger.info("Shutting down...")
        finally:
            self.running = False
            self.hotkey.stop()
            hotkey_task.cancel()
            self.logger.info("JARVIS stopped")

    def _on_hotkey_pressed(self) -> None:
        """Hotkey callback. Runs on pynput's listener thread, not the event loop."""
        if self._busy:
            self.logger.info("Already handling a request, ignoring hotkey")
            return
        if self._loop is None:
            return
        asyncio.run_coroutine_threadsafe(self._handle_voice_input(), self._loop)

    async def _handle_voice_input(self) -> None:
        """Record → transcribe → reason → speak."""
        self._busy = True
        try:
            self.logger.info("Listening...")
            audio_data = await self.audio.record_until_silence(max_duration_seconds=30)
            if len(audio_data) == 0:
                self.logger.warning("No audio captured")
                return

            transcript = await self.stt.transcribe(audio_data)
            if not transcript:
                self.logger.warning("Transcription failed or returned empty")
                return
            self.logger.info(f"User: {transcript}")
            await self.bus.emit(
                EventType.USER_SPOKE
                if hasattr(EventType, "USER_SPOKE")
                else EventType.VOICE_STATE_CHANGED,
                {"transcript": transcript},
                source="voice",
            )

            reply = await self._respond_to(transcript)
            if not reply:
                self.logger.warning("No reply produced")
                return

            self.logger.info(f"JARVIS: {reply}")
            audio_bytes = await self.tts.synthesize(reply)
            if audio_bytes:
                await self._play_audio(audio_bytes)

        except Exception as e:
            self.logger.error(f"Voice interaction failed: {e}", exc_info=True)
        finally:
            self._busy = False

    async def _respond_to(self, transcript: str) -> str | None:
        """Route a spoken request through the unified execution path.

        Recall questions are answered from recorded state; everything else is
        planned and executed under the same permission gate the CLI uses. Voice
        gains no authority the keyboard does not have.
        """
        lowered = transcript.lower().strip()

        if any(
            phrase in lowered
            for phrase in ("what was i doing", "what did i do", "where was i")
        ):
            return (await self.actions.what_was_i_doing())["summary"]

        if any(
            phrase in lowered
            for phrase in ("continue my work", "resume my work", "pick up where")
        ):
            return (await self.actions.continue_my_work())["summary"]

        task = await self.actions.execute(transcript)
        return self._spoken_result(task)

    @staticmethod
    def _spoken_result(task) -> str:
        """Say what actually happened, never more than was verified."""
        succeeded = sum(1 for step in task.steps if step.ok)

        if task.status.value == "succeeded":
            if not task.steps:
                return task.intent or "Done."
            done = task.steps[-1].result
            detail = done.observation if done and done.observation else ""
            return f"Done. {succeeded} of {len(task.steps)} steps verified. {detail}".strip()

        if task.status.value == "cancelled":
            return "Cancelled."

        failed = next(
            (s for s in task.steps if s.status.value in ("failed", "denied")), None
        )
        if failed and failed.status.value == "denied":
            return f"You declined {failed.tool}, so I stopped there."
        if failed:
            reason = failed.result.error if failed.result else task.error
            return (
                f"I got {succeeded} of {len(task.steps)} steps done, "
                f"then {failed.tool} failed: {reason}"
            )
        return f"I could not do that: {task.error or 'no plan was produced'}"

    def _stt_language(self) -> str:
        """Map the calibrated language preference to a transcription hint.

        Hinglish is deliberately sent as Hindi: the transcriber handles
        code-switched Hindi/English far better under 'hi' than under 'en',
        which tends to mangle Hindi words into English near-homophones.
        """
        preference = str(self.preference("language", "primary_language", "English"))
        lowered = preference.lower()
        if "hinglish" in lowered or "hindi" in lowered:
            return "hi"
        return "en"

    @staticmethod
    def _final_reply(task_state) -> str | None:
        """Last assistant message, ignoring trailing tool/system output."""
        for msg in reversed(task_state.conversation_history):
            if msg.role == ConversationRole.ASSISTANT and msg.content.strip():
                return msg.content
        return None

    async def _play_audio(self, audio_bytes: bytes) -> None:
        """Play synthesized speech."""
        import sounddevice as sd
        import soundfile as sf

        def _play() -> None:
            data, samplerate = sf.read(io.BytesIO(audio_bytes))
            sd.play(data, samplerate)
            sd.wait()

        try:
            await asyncio.get_running_loop().run_in_executor(None, _play)
        except Exception as e:
            self.logger.error(f"Audio playback error: {e}")


async def main() -> None:
    configure_logging()
    await JARVIS().run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
