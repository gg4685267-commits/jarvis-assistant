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
from .automation import AutomationEngine
from .perception import PerceptionRuntime
from .perception.voice import VoiceRuntime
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

        self.llm = None
        self.warmup: dict = {}
        self.stt: SpeechToText | None = None
        self.tts: TextToSpeech | None = None
        self.audio: AudioCapture | None = None
        self.actions: ActionEngine | None = None
        self.perception: PerceptionRuntime | None = None
        self.automation: AutomationEngine | None = None
        self.voice: VoiceRuntime | None = None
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
            # Load the weights now rather than making the user's first command
            # wait for them. On a cold local model this is tens of seconds.
            self.warmup = await self.llm.warm()
            if self.warmup.get("warmed"):
                self.logger.info(
                    f"Brain ready: {self.warmup['provider']}/{self.warmup['model']} "
                    f"({self.warmup['ms'] / 1000:.1f}s to load)"
                )
            else:
                self.logger.warning(
                    "Model answered discovery but not a request; the first "
                    "command may be slow"
                )

            openai_key = self.config.get_openai_key()
            voice_config = self.config.get_voice_config()

            # Calibrated preferences win over config defaults.
            self.stt = self._build_stt(openai_key, voice_config)
            self.tts = (
                TextToSpeech(
                    api_key=openai_key,
                    model=voice_config["tts_model"],
                    voice=self.preference(
                        "voice", "tts_voice", voice_config["tts_voice"]
                    ),
                )
                if openai_key
                else None
            )

            self.audio = AudioCapture(
                vad_enabled=True,
                silence_duration_ms=self.preference("voice", "silence_ms", 700),
            )
            microphone = await self.audio.test_device()
            if not microphone:
                # A missing microphone disables voice, not JARVIS: every other
                # surface (CLI, automation, perception) still works.
                self.logger.warning("Microphone unavailable - voice disabled")

            # Perception runs continuously, but only with calibrated consent.
            if self.preference("environment", "screen_perception", False):
                self.perception = PerceptionRuntime(bus=self.bus)
            else:
                self.logger.info(
                    "Screen perception is off (not permitted during calibration)"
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
            if self.perception is not None:
                self.perception.memory = self.actions.memory

            self.voice = VoiceRuntime(
                audio=self.audio if microphone else None,
                stt=self.stt,
                tts=self.tts,
                bus=self.bus,
                on_utterance=self._respond_to,
            )
            if self.perception is not None:
                self.perception.voice = self.voice

            # Automations: those configured by hand, plus every habit the user
            # has explicitly approved. Nothing self-arms.
            self.automation = AutomationEngine(
                self.actions, perception=self.perception, poll_seconds=5.0
            )
            for rule in self._automation_rules():
                self.automation.add(rule)

            self.hotkey = PushToTalkHotkey(
                hotkey_combo=self.preference(
                    "voice", "hotkey", voice_config["hotkey"]
                ),
                on_pressed=self._on_hotkey_pressed,
            )

            self.logger.info(self.health_report())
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
        self._install_signal_handlers()

        # Every long-lived worker is tracked so shutdown can cancel all of them
        # and nothing is left running after the process is asked to stop.
        self._workers = [asyncio.create_task(self.hotkey.start_async(), name="hotkey")]

        if self.perception is not None:
            await self.perception.start()
        if self.automation is not None and self.automation.rules:
            self._workers.append(
                asyncio.create_task(self.automation.run(), name="automation")
            )

        name = self.preference("identity", "preferred_name", "")
        self.logger.info(
            f"JARVIS online{f', {name}' if name else ''}. "
            f"Press {self.hotkey.hotkey} to talk, Ctrl+C to quit."
        )

        try:
            # The runtime is event-driven: perception, automation and the hotkey
            # each own a worker. This waits on a stop signal rather than polling.
            await self._stop.wait()
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            await self.shutdown()

    def _install_signal_handlers(self) -> None:
        """Stop cleanly on Ctrl+C and on termination, where the OS allows it."""
        import signal

        self._stop = asyncio.Event()
        for name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, name, None)
            if sig is None:
                continue
            try:
                self._loop.add_signal_handler(sig, self._stop.set)
            except (NotImplementedError, RuntimeError):
                # Windows has no add_signal_handler for the proactor loop; the
                # KeyboardInterrupt path covers it.
                signal.signal(sig, lambda *_: self._stop.set())

    async def shutdown(self) -> None:
        """Bring everything down in reverse order, leaking nothing."""
        if not self.running:
            return
        self.running = False
        self.logger.info("Shutting down...")

        if self.voice is not None:
            self.voice.interrupt()
        if self.perception is not None:
            await self.perception.stop()
        if self.automation is not None:
            self.automation.stop()
        if self.actions is not None:
            self.actions.engine.cancel_all()
            self.actions.metrics.save(PROJECT_ROOT / "logs" / "metrics.json")

        if self.hotkey is not None:
            self.hotkey.stop()
        for task in getattr(self, "_workers", []):
            task.cancel()
        if getattr(self, "_workers", None):
            await asyncio.gather(*self._workers, return_exceptions=True)

        if self.actions is not None:
            await self.actions.close()

        self.logger.info("JARVIS stopped")

    def health_report(self) -> str:
        """What is actually ready, checked rather than assumed."""
        registry = self.actions.registry if self.actions else None
        capability = registry.capability_report() if registry else {}

        def line(label: str, ready: bool, detail: str = "") -> str:
            return f"  {label:<12} {'READY' if ready else 'CONFIG REQUIRED'}" + (
                f"  {detail}" if detail else ""
            )

        rows = [
            "",
            "JARVIS HEALTH",
            line("MODEL", bool(self.llm), self._model_summary()),
            line("PLANNER", bool(self.actions)),
            line("MEMORY", bool(self.actions and self.actions.memory),
                 self.actions.memory.embedder.name if self.actions and self.actions.memory else ""),
            line("SCREEN", self.perception is not None,
                 "not permitted" if self.perception is None else "live"),
            line("VOICE", self.voice is not None and not self.voice.blocked_reason(),
                 (self.voice.blocked_reason() or "") if self.voice else "no runtime"),
            line("CAMERA", False, "no camera subsystem (by design)"),
        ]
        for category in sorted(capability):
            counts = capability[category]
            rows.append(
                f"  {category.upper():<12} {counts['ready']}/{counts['total']} TOOLS READY"
                + (f"  missing: {list(counts['missing'])}" if counts["missing"] else "")
            )
        rows += [
            line("AUTOMATION", self.automation is not None,
                 f"{len(self.automation.rules)} rule(s)" if self.automation else ""),
            line("EVENT BUS", self.bus is not None),
            line("SECURITY", bool(self.actions), "policy + estop + audit"),
            line("TASK STATE", bool(self.actions and self.actions.task_store), "durable"),
            "",
        ]
        return "\n".join(rows)

    def _model_summary(self) -> str:
        """Which providers answered the last probe."""
        if self.llm is None or not hasattr(self.llm, "describe"):
            return "no router"
        live = [p for p in self.llm.describe()["providers"] if p["available"]]
        return f"{live[0]['name']}/{live[0]['model']}" if live else "no provider reachable"

    def _automation_rules(self) -> list:
        """Hand-written rules plus every habit the user approved."""
        from .commands.actions import load_automation_rules

        rules = []
        try:
            rules.extend(load_automation_rules(PROJECT_ROOT))
        except Exception as e:
            self.logger.warning(f"could not load automations.json: {e}")
        try:
            rules.extend(self.actions.habits.rules())
        except Exception as e:
            self.logger.warning(f"could not arm approved habits: {e}")
        return rules

    def _build_stt(self, openai_key: str, voice_config: dict):
        """Prefer local transcription; fall back to the cloud when configured.

        Local is the better default for an always-available assistant: no key,
        no per-minute cost, and speech never leaves the machine.
        """
        try:
            from .speech.local_stt import LocalSpeechToText

            if LocalSpeechToText.available():
                self.logger.info("Speech-to-text: local faster-whisper")
                return LocalSpeechToText(
                    model_size=self.preference("voice", "stt_model_size", "base"),
                    language=self._stt_language(),
                )
        except Exception as e:
            self.logger.debug(f"local STT unavailable: {e}")

        if openai_key:
            self.logger.info("Speech-to-text: OpenAI")
            return SpeechToText(
                api_key=openai_key,
                model=voice_config["stt_model"],
                language=self._stt_language(),
            )

        self.logger.warning(
            "No transcription available: install faster-whisper or set OPENAI_API_KEY"
        )
        return None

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
