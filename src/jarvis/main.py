"""JARVIS Main - Entry point and orchestration bootstrap."""

import asyncio
import io
import logging
import sys
from pathlib import Path

from .agents.general import GeneralAgent
from .audio.capture import AudioCapture
from .calibration import build_engine
from .calibration.console import ConsoleReviewer, enable_utf8_output
from .config import Config
from .core.types import AgentType, ConversationRole
from .hotkey.pushtotalk import PushToTalkHotkey
from .llm.client import LMStudioClient
from .memory.store import MemoryStore
from .orchestrator.orchestrator import Orchestrator
from .permissions.confirmation import PermissionManager
from .speech.stt import SpeechToText
from .speech.tts import TextToSpeech
from .tools.registry import ToolRegistry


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

        self.llm: LMStudioClient | None = None
        self.stt: SpeechToText | None = None
        self.tts: TextToSpeech | None = None
        self.audio: AudioCapture | None = None
        self.tools: ToolRegistry | None = None
        self.permissions: PermissionManager | None = None
        self.memory: MemoryStore | None = None
        self.orchestrator: Orchestrator | None = None
        self.hotkey: PushToTalkHotkey | None = None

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

            lm_config = self.config.get_lm_studio_config()
            self.llm = LMStudioClient(
                base_url=lm_config["base_url"],
                model=lm_config["model"],
            )
            if not await self.llm.health_check():
                self.logger.error(
                    f"LM Studio not reachable at {lm_config['base_url']} — "
                    "start the server and load a model."
                )
                return False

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

            memory_config = self.config.get_memory_config()
            db_path = PROJECT_ROOT / memory_config["db_path"]
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self.memory = MemoryStore(db_path=str(db_path))

            self.permissions = PermissionManager()
            self.tools = ToolRegistry()

            self.orchestrator = Orchestrator(
                llm_client=self.llm,
                tool_registry=self.tools,
                permission_manager=self.permissions,
                memory_store=self.memory,
            )
            self.orchestrator.register_agent(GeneralAgent())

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

            task_state = await self.orchestrator.execute_command(
                transcript, agent_type=AgentType.GENERAL
            )

            reply = self._final_reply(task_state)
            if not reply:
                self.logger.warning(f"No reply produced (task {task_state.status.value})")
                return

            self.logger.info(f"JARVIS: {reply}")
            audio_bytes = await self.tts.synthesize(reply)
            if audio_bytes:
                await self._play_audio(audio_bytes)

        except Exception as e:
            self.logger.error(f"Voice interaction failed: {e}", exc_info=True)
        finally:
            self._busy = False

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
