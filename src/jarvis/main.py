"""JARVIS Main - Entry point and orchestration bootstrap."""

import asyncio
import io
import logging
import os
import socket
import sys
from datetime import datetime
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
from .voice.player import AudioPlayer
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
        self.player = AudioPlayer()
        self.voice_loop = None

        self.calibration = build_engine(PROJECT_ROOT)
        self.profile = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._busy = False
        self._hud_server = None
        self._wake_transcriber = None
        self.anticipator = None
        self.upkeep = None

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
                    "No model provider is reachable. Start Ollama (it serves "
                    "qwen3:4b-instruct), or LM Studio, or set ANTHROPIC_API_KEY/"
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
                # Keep it loaded while JARVIS runs; released in shutdown().
                pinned = await self.llm.pin_local()
                if pinned:
                    self.logger.info(f"Pinned in VRAM until shutdown: {', '.join(pinned)}")
            else:
                self.logger.warning(
                    "Model answered discovery but not a request; the first "
                    "command may be slow"
                )

            openai_key = self.config.get_openai_key()
            voice_config = self.config.get_voice_config()

            # Calibrated preferences win over config defaults.
            self.stt = self._build_stt(openai_key, voice_config)
            self.tts = self._build_tts(openai_key, voice_config)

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
            self._attach_anticipator()

            self.voice = VoiceRuntime(
                audio=self.audio if microphone else None,
                stt=self.stt,
                tts=self.tts,
                bus=self.bus,
                on_utterance=self._respond_to,
            )
            if self.perception is not None:
                self.perception.voice = self.voice

            self.voice_loop = self._build_voice_loop(microphone)
            await self._warm_speech_models()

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

        # Always-on listening only when a local wake word can gate it; the
        # hotkey stays available either way.
        if self.voice_loop is not None and self.voice_loop.config.require_wake:
            self._workers.append(
                asyncio.create_task(self.voice_loop.run(), name="voice")
            )
            self.logger.info("Voice loop listening for the wake word")
            self._start_clap_listener()
            speaker = self.voice_loop.speaker
            if speaker is not None and speaker.enrolled:
                # Load the model now, not on the first command (2.7 s).
                self._workers.append(
                    asyncio.create_task(asyncio.to_thread(speaker.warm), name="voice-lock-warm")
                )
            face = self.voice_loop.face
            if face is not None:
                self._workers.append(
                    asyncio.create_task(asyncio.to_thread(face.warm), name="face-lock-warm")
                )
            focus = self.voice_loop.focus
            if focus is not None and hasattr(focus, "warm"):
                # Owner focus's model, now - not on the first command (~3 s).
                self._workers.append(
                    asyncio.create_task(asyncio.to_thread(focus.warm), name="focus-warm")
                )
        if self.automation is not None and self.automation.rules:
            self._workers.append(
                asyncio.create_task(self.automation.run(), name="automation")
            )
        await self._start_hud_server()
        if self.anticipator is not None:
            self._workers.append(
                asyncio.create_task(self._anticipate_loop(), name="anticipate")
            )
        self._start_upkeep()

        name = self.preference("identity", "preferred_name", "")
        self.logger.info(
            f"JARVIS online{f', {name}' if name else ''}. "
            f"Press {self.hotkey.hotkey_combo} to talk, Ctrl+C to quit."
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
        if getattr(self, "_clap", None) is not None:
            self._clap.stop()
        if self.voice_loop is not None:
            await self.voice_loop.stop()
        if self.perception is not None:
            await self.perception.stop()
        if self.automation is not None:
            self.automation.stop()
        if self.actions is not None:
            self.actions.engine.cancel_all()
            self.actions.metrics.save(PROJECT_ROOT / "logs" / "metrics.json")

        if self.hotkey is not None:
            self.hotkey.stop()
        if self._hud_server is not None:
            self._hud_server.should_exit = True
        for task in getattr(self, "_workers", []):
            task.cancel()
        if getattr(self, "_workers", None):
            await asyncio.gather(*self._workers, return_exceptions=True)

        if self.actions is not None:
            await self.actions.close()

        if self.anticipator is not None:
            self.anticipator.save()

        # Give the GPU back: a pinned model would otherwise sit in VRAM after
        # JARVIS is gone, starving whatever the user runs next.
        if self.llm is not None:
            try:
                await self.llm.release_local()
            except Exception as e:
                self.logger.debug(f"model release skipped: {e}")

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
            line("PAYMENT", bool(self.actions), "HARD DENY - financial guard ahead of every tool"),
            line("FAST PATH", bool(self.actions and getattr(self.actions, "fastpath", None)),
                 "deterministic intents, no model call"),
            line("CONTROL", bool(self.actions and getattr(self.actions, "controller", None)),
                 "browser > UIA > app > window > OS input (arbitrated)"),
            line("TASTE", bool(self.actions and getattr(self.actions, "taste", None)),
                 "evidence-weighted preferences"),
            line("WAKE", bool(self.voice_loop and self.voice_loop.config.require_wake),
                 self._wake_summary()),
            line("BARGE-IN", bool(self.voice_loop and self.voice_loop.config.barge_in),
                 "VAD monitor stops playback mid-sentence"),
            line("TASK STATE", bool(self.actions and self.actions.task_store), "durable"),
            "",
        ]
        return "\n".join(rows)

    def _wake_summary(self) -> str:
        """What the wake word is, or precisely why there isn't one."""
        if self.voice_loop is None or self.voice_loop.wake is None:
            return "no voice loop"
        ok, why = self.voice_loop.wake.available()
        return ", ".join(self.voice_loop.wake.config.words) if ok else why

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
            from .speech.local_stt import LocalSpeechToText, choose_device, recommended_model

            if LocalSpeechToText.available():
                device = choose_device()
                # A calibrated choice wins; otherwise the measured best for
                # this hardware (turbo on the GPU, base on the CPU).
                size = self.preference("voice", "stt_model_size", None) or recommended_model(device)
                stt = LocalSpeechToText(
                    model_size=size,
                    device=device,
                    language=self._stt_language(),
                    **self._speech_vocabulary(),
                )
                self.logger.info(
                    f"Speech-to-text: local faster-whisper {stt.model_size} "
                    f"on {stt.device} ({stt.compute_type})"
                )
                return stt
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

    async def _warm_speech_models(self) -> None:
        """Load the local speech models now, so the first command does not.

        Both the wake model and the command model are lazy by design; left
        that way, the first thing the user says pays seconds of model load.
        Only models already on disk are loaded - see LocalSpeechToText.warm.
        """
        seen = set()
        for model in (self._wake_transcriber, self.stt):
            warm = getattr(model, "warm", None)
            if warm is None or id(model) in seen:
                continue
            seen.add(id(model))
            try:
                ms = await warm()
            except Exception as e:
                self.logger.warning(f"speech model warm-up failed: {e}")
                continue
            if ms is not None:
                self.logger.info(f"Speech model {model.model_size!r} ready ({ms:.0f} ms to load)")

    def _build_tts(self, openai_key: str, voice_config: dict, choice: str = ""):
        """Kokoro (natural, local) by default; Windows voice and OpenAI as options.

        JARVIS_TTS=kokoro (default) | windows | openai | auto.
        - kokoro: neural voice, local, no key. Voice JARVIS_TTS_VOICE, default
          bm_lewis - the user's pick from played samples. Streams by sentence.
        - windows: WinRT voices, ~30 ms, robotic-sounding.
        - elevenlabs: cloud voice (ELEVENLABS_API_KEY, JARVIS_ELEVENLABS_VOICE),
          with the Kokoro/Windows engine speaking any utterance it cannot.
        - openai / auto: the cloud voice when a key is configured.
        A missing engine degrades to the next rather than leaving JARVIS mute.
        """
        from .speech import elevenlabs_tts, kokoro_tts, local_tts

        choice = (choice or os.environ.get("JARVIS_TTS", "kokoro")).strip().lower()
        if choice == "local":
            choice = "windows"  # earlier name for the WinRT engine

        if choice == "elevenlabs":
            fallback = self._build_tts(openai_key, voice_config, choice="kokoro")
            key = elevenlabs_tts.api_key()
            if not elevenlabs_tts.key_looks_valid(key):
                self.logger.warning(
                    "JARVIS_TTS=elevenlabs but ELEVENLABS_API_KEY is missing or is the key ID "
                    "(the secret key starts with sk_); using the local voice"
                )
                return fallback
            engine = elevenlabs_tts.ElevenLabsTextToSpeech(
                key,
                voice_id=os.environ.get("JARVIS_ELEVENLABS_VOICE", ""),
                model=os.environ.get("JARVIS_ELEVENLABS_MODEL", ""),
                fallback=fallback,
            )
            self.logger.info(f"Voice: {engine.voice_name}")
            return engine

        if choice == "kokoro" and kokoro_tts.available():
            try:
                engine = kokoro_tts.KokoroTextToSpeech(
                    voice=os.environ.get("JARVIS_TTS_VOICE", ""),
                    speed=float(os.environ.get("JARVIS_TTS_RATE", "1.0") or 1.0),
                )
                self.logger.info(f"Voice: {engine.voice_name} (local neural TTS)")
                return engine
            except Exception as e:
                self.logger.warning(f"Kokoro voice unavailable ({e}); falling back")
        cloud = None
        if openai_key and choice in ("openai", "auto"):
            cloud = TextToSpeech(
                api_key=openai_key,
                model=voice_config["tts_model"],
                voice=self.preference("voice", "tts_voice", voice_config["tts_voice"]),
            )
            return cloud

        if local_tts.available():
            engine = local_tts.WindowsTextToSpeech(
                voice="" if choice == "kokoro" else os.environ.get("JARVIS_TTS_VOICE", ""),
                rate=float(os.environ.get("JARVIS_TTS_RATE", "1.0") or 1.0),
            )
            self.logger.info(f"Voice: local Windows TTS ({engine.voice_name})")
            return engine

        if openai_key:
            self.logger.warning("Local TTS unavailable; using the OpenAI voice")
            return TextToSpeech(
                api_key=openai_key,
                model=voice_config["tts_model"],
                voice=self.preference("voice", "tts_voice", voice_config["tts_voice"]),
            )
        self.logger.warning("No TTS engine available - JARVIS will not speak")
        return None

    def _build_voice_loop(self, microphone: bool):
        """Wire the persistent voice runtime out of the pieces already built.

        Wake detection deliberately requires a *local* transcriber: gating the
        room on a cloud API would mean streaming ambient audio off the machine.
        When only cloud STT is configured the loop still works, but on
        push-to-talk rather than always-on listening, and says so.
        """
        from .voice.commands import VoiceCommandRouter, VoiceIntent
        from .voice.runtime import SoundDeviceMicrophone, VoiceLoop, VoiceLoopConfig
        from .voice.wake import WakeConfig, WakeWordDetector

        from .voice.vad import VadConfig

        # The calibrated end-of-speech silence used to reach only the legacy
        # capture path; the loop always ran on VadConfig's 700 ms default.
        vad = VadConfig(silence_ms=int(self.preference("voice", "silence_ms", 700)))
        mic = SoundDeviceMicrophone.build(vad) if microphone else None

        local = None
        try:
            from .speech.local_stt import LocalSpeechToText

            if (
                isinstance(self.stt, LocalSpeechToText)
                and self.stt.device == "cuda"
                and not self.preference("voice", "wake_model_size", None)
            ):
                # On the GPU the command model is fast enough (~0.4 s) to be
                # the wake model too. The wake pass's text is reused as the
                # command, so this makes the *best* model decide what was
                # said, instead of `tiny` - and loads one model, not two.
                local = self.stt
            elif LocalSpeechToText.available():
                local = LocalSpeechToText(
                    model_size=self.preference("voice", "wake_model_size", "tiny"),
                    language=self._stt_language(),
                    # The wake pass's text is reused as the command, so it
                    # gets the same vocabulary as the command model.
                    **self._speech_vocabulary(),
                )
        except Exception as e:
            self.logger.debug(f"local wake transcriber unavailable: {e}")

        # One model serves wake and command on the GPU, so it can start on
        # the command during the closing silence: see voice/eager.py.
        eager = None
        if mic is not None and local is not None and local is self.stt:
            from .voice.eager import EagerTranscriber

            eager = EagerTranscriber(self.stt, max_tail_samples=16 * (vad.silence_ms + 100))
            mic.eager = eager
            local = eager

        wake = WakeWordDetector(
            WakeConfig(
                words=tuple(
                    self.preference("voice", "wake_words", ["jarvis", "hey jarvis"])
                ),
                enabled=bool(self.preference("voice", "wake_enabled", True)),
            ),
            transcriber=local,
            path=PROJECT_ROOT / "data" / "wake.json",
        )

        router = VoiceCommandRouter(
            fastpath=self.actions.fastpath if self.actions else None
        )
        router.register_control(VoiceIntent.PAUSE_PERCEPTION, self._voice_pause_perception)
        router.register_control(VoiceIntent.RESUME_PERCEPTION, self._voice_resume_perception)
        router.register_control(VoiceIntent.TASK_STATUS, self._voice_task_status)
        router.register_control(VoiceIntent.STOP_TASK, self._voice_stop_task)
        router.register_control(VoiceIntent.EMERGENCY_STOP, self._voice_emergency_stop)
        router.register_control(VoiceIntent.RELEASE_STOP, self._voice_release_stop)
        router.register_control(VoiceIntent.CONTINUE_TASK, self._voice_continue_task)
        router.register_control(VoiceIntent.IDENTIFY_SONG, self._voice_identify_song)
        router.register_control(VoiceIntent.SONG_LISTEN_ON, self._voice_song_listen_on)
        router.register_control(VoiceIntent.SONG_LISTEN_OFF, self._voice_song_listen_off)

        speaker = self._build_voice_lock()
        self._song_listener = self._build_song_listener(speaker)

        loop = VoiceLoop(
            mic=mic,
            transcriber=eager or self.stt,
            tts=self.tts,
            player=self.player,
            wake=wake,
            router=router,
            bus=self.bus,
            on_command=self._run_voice_route,
            config=VoiceLoopConfig(
                require_wake=wake.available()[0],
                follow_up_seconds=float(
                    self.preference("voice", "follow_up_seconds", 8.0)
                ),
            ),
            # One tracker for engine and voice, so voice spans (tts,
            # wake_to_transcript, voice_turn) reach /api/latency and the HUD.
            latency=self.actions.latency if self.actions else None,
            speaker=speaker,
            face=self._build_face_lock(),
            telemetry=self.actions.telemetry if self.actions else None,
            focus=self._build_voice_focus(speaker),
            on_ambient=self._song_listener.on_ambient if self._song_listener else None,
        )
        self._wake_transcriber = local
        blocked = loop.blocked_reason()
        if blocked:
            self.logger.warning(f"Voice loop degraded: {blocked}")
        return loop

    def _build_voice_lock(self):
        """Gautam's voice lock, or None when unavailable.

        A v2 profile (voice/lock.py - knows him with a cold, two networks,
        structural check) wins; otherwise the v1 lock (voice/speaker.py) runs
        exactly as before. Not enrolled yet means no lock - and it is said,
        not hidden: run `python -m jarvis.voice.calibrate`.
        """
        from .voice.lock import read_version
        from .voice.speaker import SpeakerVerifier

        if os.environ.get("JARVIS_VOICE_LOCK", "1") == "0":
            return None
        store = PROJECT_ROOT / "data" / "voiceprint.json"
        if read_version(store) == 2:
            lock = self._voice_lock_v2()
            if lock.problem:
                self.logger.error(f"Voice lock v2 is CLOSED: {lock.problem} (face fallback still works)")
            else:
                self.logger.info(f"Voice lock v2 on (fast threshold {lock.threshold:.3f})")
            return lock
        if not SpeakerVerifier.available():
            return None
        verifier = SpeakerVerifier(store)
        if verifier.enrolled:
            self.logger.info(f"Voice lock on (threshold {verifier.threshold})")
        else:
            self.logger.warning(
                "Voice lock OFF: no voiceprint yet. Enroll with "
                "`python -m jarvis.voice.enroll`."
            )
        return verifier

    def _voice_lock_v2(self):
        """Lock v2 from its profile. If it cannot even be built (a package or
        the D: drive gone) it comes back as a ClosedLock: enrolled and always
        refusing - never silently no lock at all."""
        from .voice.lock import ClosedLock

        try:
            from .voice import stack
            from .voice.embedders import EcapaEmbedder, WeSpeakerEmbedder
            from .voice.lock import VoiceLockV2
            from .voice.vault import Vault

            stack.ensure_pylib()

            def aligner(audio):
                model = getattr(self, "_wake_transcriber", None)
                return model.words_sync(audio) if hasattr(model, "words_sync") else []

            return VoiceLockV2(
                PROJECT_ROOT / "data" / "voiceprint.json",
                vault=Vault(stack.vault_key(), create=False),
                models_path=stack.models_dir() / "lock_v2.bin",
                ecapa=EcapaEmbedder(PROJECT_ROOT / "data" / "models" / "spkrec-ecapa",
                                    onnx_path=stack.ecapa_onnx()),
                wespeaker=WeSpeakerEmbedder(stack.wespeaker_model()),
                word_aligner=aligner,
            )
        except Exception as e:
            return ClosedLock(f"voice lock v2 could not be built: {e}")

    def _build_voice_focus(self, speaker):
        """Owner focus (voice/focus.py): mute other voices in his commands.

        Runs whenever a v2 profile exists - also in test mode with the locks
        off, where it only cleans transcripts. JARVIS_VOICE_FOCUS=0 turns it off.
        """
        from .voice.lock import read_version

        if os.environ.get("JARVIS_VOICE_FOCUS", "1") == "0":
            return None
        if not hasattr(speaker, "make_focus"):
            if read_version(PROJECT_ROOT / "data" / "voiceprint.json") != 2:
                return None
            speaker = self._voice_lock_v2()
        try:
            focus = speaker.make_focus()
        except Exception as e:
            self.logger.warning(f"owner focus unavailable: {e}")
            return None
        if focus is not None:
            self.logger.info("Owner focus on: other voices are muted in your commands")
        return focus

    def _voice_calibration(self) -> dict:
        """data/voice_calibration.json, if present and its signature checks out."""
        cached = getattr(self, "_voice_calibration_cache", None)
        if cached is not None:
            return cached
        data: dict = {}
        path = PROJECT_ROOT / "data" / "voice_calibration.json"
        if path.is_file():
            try:
                from .voice import calibration_file, stack
                from .voice.vault import Vault

                data = calibration_file.load(path, Vault(stack.vault_key(), create=False))
            except Exception as e:
                self.logger.warning(f"voice calibration not read: {e}")
        self._voice_calibration_cache = data
        return data

    def _build_song_listener(self, speaker):
        """Always listening for his singing; plays the song (music/listener.py).

        JARVIS_SONG_LISTEN=0 turns it off. With the voice lock on, only his
        singing counts; with it off (test mode), anyone's does.
        """
        if os.environ.get("JARVIS_SONG_LISTEN", "1") == "0":
            return None
        try:
            from .music.listener import SongListener, SystemAudioMeter
            from .music.play import YouTubePlayer
            from .music.recognize import build_recognizer, demucs_vocals, lyrics_transcriber
            from .music.singing import SingingDetector
            from .voice import stack
            from .voice.frontend import denoise_offline

            stack.ensure_pylib()
            calibration = self._voice_calibration()
            detector = SingingDetector(threshold=float(calibration.get("singing_threshold", 0.5)))
            recognizer = build_recognizer(lyrics_transcriber(self.stt), separator=demucs_vocals,
                                          cleaner=denoise_offline)
            owner_check = None
            if speaker is not None and hasattr(speaker, "verify_singing"):
                def owner_check(clip):
                    return asyncio.to_thread(speaker.verify_singing, clip)
            listener = SongListener(
                detector, recognizer, YouTubePlayer(),
                meter=SystemAudioMeter(),
                owner_check=owner_check,
                announce=self._announce_text,
                pop=self._pop_song,
                audit_path=PROJECT_ROOT / "logs" / "audit.log",
                # Auto-play opens the browser itself, outside the tool path the
                # emergency stop guards - so it asks the stop directly.
                blocked=lambda: bool(self.actions and self.actions.estop.engaged),
            )
        except Exception as e:
            self.logger.warning(f"song listener unavailable: {e}")
            return None
        self.logger.info(f"Song listener on ({', '.join(recognizer.names) or 'no recognisers'}): "
                         "sing and I'll play it")
        return listener

    async def _announce_text(self, text: str) -> None:
        from types import SimpleNamespace

        await self._announce(SimpleNamespace(text=text))

    def _pop_song(self, detail: str, idle: bool = False) -> None:
        telemetry = self.actions.telemetry if self.actions else None
        if telemetry is None:
            return
        try:
            from .ui.hub import Phase

            telemetry.publish(Phase.IDLE if idle else Phase.PERCEIVE, intent="song", detail=detail)
        except Exception as e:
            self.logger.debug(f"song pop failed: {e}")

    async def _voice_identify_song(self, _route) -> str:
        listener = getattr(self, "_song_listener", None)
        if listener is None:
            return "Song recognition isn't set up."
        from .music.listener import record_seconds

        self._pop_song("Listening for the song - 10 seconds")
        audio = await asyncio.to_thread(record_seconds, 10.0)
        return await listener.identify_now(audio)

    def _voice_song_listen_on(self, _route) -> str:
        listener = getattr(self, "_song_listener", None)
        return listener.set_enabled(True) if listener else "Song recognition isn't set up."

    def _voice_song_listen_off(self, _route) -> str:
        listener = getattr(self, "_song_listener", None)
        return listener.set_enabled(False) if listener else "Song recognition isn't set up."

    def _build_face_lock(self):
        """The face fallback for the voice lock (perception/face.py), or None.

        Tried only when the voice lock refuses a voice. Not enrolled yet means
        no fallback: run `python -m jarvis.perception.face_enroll`.
        """
        from .perception.face import FaceVerifier

        if os.environ.get("JARVIS_FACE_LOCK", "1") == "0" or not FaceVerifier.available():
            return None
        verifier = FaceVerifier(PROJECT_ROOT / "data" / "faceprint.json")
        if not (verifier.enrolled and verifier.models_present):
            self.logger.info(
                "Face fallback off: no faceprint yet. Enroll with "
                "`python -m jarvis.perception.face_enroll`."
            )
            return None
        self.logger.info(f"Face fallback on (threshold {verifier.threshold})")
        return verifier

    def _start_clap_listener(self) -> None:
        """Two claps arm the voice loop for one command (voice/clap.py)."""
        from .voice import calibration_file
        from .voice.clap import ClapListener

        calibration = self._voice_calibration()
        mode = calibration.get("trigger_mode") or self.preference("voice", "trigger_mode", None)
        if (
            os.environ.get("JARVIS_CLAP", "1") == "0"
            or self.voice_loop is None
            or not ClapListener.available()
            or not calibration_file.clap_enabled(mode)
        ):
            return
        loop = asyncio.get_running_loop()
        voice = self.voice_loop
        # Clap loudness and gap fitted to his own claps (calibration step 3).
        config = calibration_file.clap_config(calibration)
        self._clap = ClapListener(lambda: loop.call_soon_threadsafe(voice.arm), config)
        self._clap.start()
        self.logger.info("Clap listener on: clap twice, then speak")

    async def _run_voice_route(self, route):
        """Execute a routed voice command through the one execution path."""
        from .voice.commands import RouteKind

        if self.actions is None:
            return "My execution engine isn't up yet."

        if route.kind is RouteKind.TOOL and route.tool_name:
            # Already resolved to a tool, so skip context assembly and the
            # planner - but still go through policy, verification and audit,
            # and still feed the reflex arc. This shortcut carries the fast
            # path's most frequent commands; skipping it would train the net
            # only on the slow requests it is least able to help with.
            self.actions.observe_route(route.text, route.fastpath_intent)
            result = await self.actions.run_tool(route.tool_name, route.tool_args)
            if result.ok:
                return result.observation or result.summary or "Done."
            return f"That didn't work: {result.error or 'unknown failure'}"

        task = await self.actions.execute(route.text)
        return self._spoken_result(task)

    # ---- voice controls, answered by the runtime itself ---------------------

    def _voice_pause_perception(self, _route) -> str:
        if self.perception is None:
            return "Screen perception isn't running."
        self.perception.pause("voice command")
        return "Perception paused."

    def _voice_resume_perception(self, _route) -> str:
        if self.perception is None:
            return "Screen perception isn't running."
        self.perception.resume()
        return "Perception resumed."

    def _voice_task_status(self, _route) -> str:
        active = self.actions.active_tasks() if self.actions else []
        if not active:
            return "Nothing running right now."
        return "; ".join(task.brief() for task in active[:3])

    def _voice_stop_task(self, _route) -> str:
        """Plain "stop": cancel what is running, and stay usable."""
        if self.actions is None:
            return "Nothing to stop."
        stopped = self.actions.cancel_running("voice command")
        return f"Stopped {stopped} action(s)." if stopped else "Nothing was running."

    def _voice_emergency_stop(self, _route) -> str:
        """"Emergency stop": cancel, and refuse every action until released."""
        if self.actions is None:
            return "Nothing to stop."
        stopped = self.actions.emergency_stop("voice command")
        return (f"Emergency stop. Stopped {stopped} action(s). "
                "Say 'release the emergency stop' when you want me back.")

    def _voice_release_stop(self, _route) -> str:
        if self.actions is None:
            return "Nothing to release."
        if not self.actions.estop.engaged:
            return "The emergency stop isn't on."
        self.actions.resume()
        return "Emergency stop released. I'm listening."

    async def _voice_continue_task(self, _route) -> str:
        if self.actions is None:
            return "Nothing to continue."
        return (await self.actions.continue_my_work())["summary"]

    def _attach_anticipator(self) -> None:
        """Pattern memory: learn tools and apps, persist, warm, keep score.

        Fed by verified task steps (ActionEngine) and, when screen perception
        is permitted, by application switches. Persisted to
        data/cognitive_cache.json. Its only warmer starts the browser driver -
        invisible, and harmless when the guess is wrong.
        """
        if os.environ.get("JARVIS_ANTICIPATE", "1") == "0" or self.actions is None:
            return
        from .predict.anticipate import Anticipator, PatternStore

        self.anticipator = Anticipator(
            store=PatternStore(PROJECT_ROOT / "data" / "cognitive_cache.json"),
            warmers={"browser": self.actions.browser.warm_driver},
        )
        loaded = self.anticipator.load()
        self.actions.anticipator = self.anticipator
        self.logger.info(f"Pattern memory: {loaded} past observations loaded")

        if self.perception is not None:
            from .ui.glance import app_label

            last = {"app": None}

            def on_world(world) -> None:
                screen = getattr(world, "screen", None)
                app = app_label(getattr(screen, "active_app", None) or "").lower()
                if app and app != last["app"]:
                    last["app"] = app
                    self.anticipator.observe("app", app)

            self.perception.subscribe(on_world)

    async def _anticipate_loop(self) -> None:
        """Once a minute: expire stale warms, warm for what is due now."""
        while True:
            await asyncio.sleep(60)
            try:
                await self.anticipator.tick()
            except Exception as e:
                self.logger.debug(f"anticipation tick failed: {e}")

    def _glance_extras(self) -> dict:
        """What the island shows beyond the machine's own numbers."""
        extras: dict = {}
        if self.anticipator is not None:
            extras["anticipate"] = self.anticipator.stats()
        if self.upkeep is not None:
            extras.update(self.upkeep.glance())
        return extras

    def _start_upkeep(self) -> None:
        """Track app use and close what has gone unused (upkeep/watcher.py).

        Off with JARVIS_UPKEEP=0. Safe-list apps (browsers, music, chat) are
        closed after an hour unused; everything else is only announced.
        """
        from .upkeep import tracker as upkeep_tracker
        from .upkeep.watcher import UpkeepWatcher, enabled

        if not enabled() or sys.platform != "win32":
            return
        from .ui.glance import WindowsMediaReader

        usage = upkeep_tracker.UsageTracker(PROJECT_ROOT / "data" / "app_usage.json")
        restored = usage.load()
        upkeep_tracker.set_tracker(usage)
        self.upkeep = UpkeepWatcher(
            usage, self._announce, media=WindowsMediaReader()
        )
        self._workers.append(asyncio.create_task(self.upkeep.run(), name="upkeep"))
        self.logger.info(f"Upkeep watching app use ({restored} apps restored from today)")

    async def _announce(self, notice) -> None:
        """Say an upkeep notice aloud - unless a turn is in progress.

        The island shows it either way (via `_glance_extras`); speech waits
        for nobody, so talking over a task in progress is simply skipped.
        """
        if self._busy or self.tts is None:
            return
        try:
            audio = await self.tts.synthesize(notice.text)
            if audio:
                await self._play_audio(audio)
        except Exception as e:
            self.logger.debug(f"upkeep notice not spoken: {e}")

    async def _start_hud_server(self) -> None:
        """Serve telemetry and the command endpoint on loopback.

        Without this the engine publishes into a hub that nothing serves, and
        the HUD and the island can only ever show `--demo` data. Off with
        JARVIS_HUD_SERVER=0. A missing fastapi or a taken port is logged and
        skipped: the display is optional, the assistant is not.
        """
        if os.environ.get("JARVIS_HUD_SERVER", "1") == "0" or self.actions is None:
            return
        from .ui.server import DEFAULT_HOST, DEFAULT_PORT, serve_in_background

        # uvicorn calls sys.exit when it cannot bind, which would take the
        # whole assistant down with it. Probe first and skip politely.
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind((DEFAULT_HOST, DEFAULT_PORT))
        except OSError:
            self.logger.warning(
                f"HUD server not started: {DEFAULT_HOST}:{DEFAULT_PORT} is in use"
            )
            return
        finally:
            probe.close()

        try:
            server, task = await serve_in_background(
                hub=self.actions.telemetry,
                latency=self.actions.latency,
                bus=self.bus,
                root=PROJECT_ROOT,
                engine=self.actions,
                on_command=self._command_from_ui,
                glance_extras=self._glance_extras,
            )
        except ImportError as e:
            self.logger.warning(f"HUD server not started: {e}")
            return
        self._hud_server = server
        self._workers.append(task)
        self.logger.info(f"HUD server on http://{DEFAULT_HOST}:{DEFAULT_PORT}")

    async def _command_from_ui(self, text: str) -> str:
        """A typed request from an AutoHotkey hotkey or the island.

        Same path as a spoken one - `_respond_to`, the same permission gate -
        and the same one-turn-at-a-time rule: a hotkey pressed mid-task is
        refused rather than racing the task already running.
        """
        if self._busy:
            raise RuntimeError("busy with another request")
        self._busy = True
        try:
            self.logger.info(f"User (typed): {text}")
            instant = await self._instant_answer(text)
            if instant is not None:
                return instant
            return await self._respond_to(text) or ""
        finally:
            self._busy = False

    async def _instant_answer(self, text: str) -> str | None:
        """What the voice router answers locally - the time, task status,
        stop - answered the same way when typed.

        Seen 2026-10-08: typed "what time is it" took 7-35 s through the
        planner, while the spoken one never reached a model. Anything that is
        not instant returns None and takes the usual path.
        """
        from .voice.commands import RouteKind

        router = getattr(self.voice_loop, "router", None)
        if router is None:
            return None
        route = router.route(text)
        if route.kind is RouteKind.SPOKEN_REPLY:
            return route.reply
        if route.kind is RouteKind.CONTROL:
            handler = router.handler_for(route.intent)
            if handler is None:
                return None
            result = handler(route)
            if asyncio.iscoroutine(result):
                result = await result
            return str(result) if result else None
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
        """Push-to-talk: one turn through the same runtime the loop uses.

        The hotkey skips the wake word - pressing the key *is* the address -
        but everything after it is the shared path, so a push-to-talk turn and
        an always-on turn produce the same states, metrics and barge-in.
        """
        if self.voice_loop is not None and self.voice_loop.blocked_reason() is None:
            self._busy = True
            try:
                audio = await self.voice_loop.mic.record_utterance(30.0)
                if audio is None:
                    self.logger.warning("No audio captured")
                    return
                turn = await self.voice_loop.handle_utterance(audio, require_wake=False)
                if turn.transcript:
                    self.logger.info(f"User: {turn.transcript}")
                if turn.reply:
                    self.logger.info(f"JARVIS: {turn.reply}")
                    await self.voice_loop.say(turn.reply)
            except Exception as e:
                self.logger.error(f"Voice turn failed: {e}")
            finally:
                self._busy = False
            return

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
        verified = sum(1 for step in task.steps if step.verified)

        if task.status.value == "succeeded":
            if not task.steps:
                return task.intent or "Done."
            done = task.steps[-1].result
            detail = done.observation if done and done.observation else ""
            # Only claim verification for the steps a checker actually
            # confirmed; the rest ran without contradiction, which is a
            # weaker statement and is phrased as one.
            # The opening word must match the evidence: "Done." on a run that
            # nothing confirmed told the user it worked. (Blind-user study,
            # arXiv 2609.00524: termination failures are a distinct category.)
            if verified == len(task.steps):
                return f"Done. All {verified} steps verified. {detail}".strip()
            if verified:
                return (f"Partly verified: {succeeded} steps ran, {verified} confirmed. "
                        f"{detail}").strip()
            return (f"I ran {succeeded} step{'s' if succeeded != 1 else ''}, but nothing "
                    f"independently confirms it. {detail}").strip()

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

    def _speech_vocabulary(self) -> dict:
        """initial_prompt + hotwords from contacts and known apps."""
        from .speech import vocabulary
        from .tools.computer.apps import KNOWN_APPS

        try:
            return vocabulary.for_jarvis(PROJECT_ROOT, apps=list(KNOWN_APPS)[:15])
        except Exception as e:
            self.logger.debug(f"speech vocabulary unavailable: {e}")
            return {}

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

    async def _play_audio(self, audio_bytes: bytes) -> None:
        """Play synthesized speech through the interruptible player.

        This used to import `soundfile`, which is in requirements.txt but is
        not installed here - so every reply raised ModuleNotFoundError and
        JARVIS was silently mute. The player decodes WAV with the standard
        library and, unlike the old `sd.wait()` in a thread, can be stopped.
        """
        result = await self.player.play(audio_bytes)
        if not result.played:
            self.logger.error(f"Audio playback failed: {result.reason}")


async def main() -> None:
    configure_logging()
    await JARVIS().run()


def _run_logged() -> int:
    """Run JARVIS so that a death always leaves a reason behind.

    On 2026-10-05 it stopped with nothing in jarvis.log: an exception from
    asyncio.run only reached the console window. Python errors now go to the
    log with a traceback, native crashes (audio/ONNX drivers) are dumped by
    faulthandler to logs/crash.log, and the exit code tells
    `jarvis.supervise` whether to start it again.
    """
    import faulthandler

    crash_log = None
    try:
        log_dir = Path(__file__).resolve().parents[2] / "logs"
        log_dir.mkdir(exist_ok=True)
        crash_log = open(log_dir / "crash.log", "a", encoding="utf-8")
        crash_log.write(f"\n--- JARVIS started {datetime.now().isoformat(timespec='seconds')} ---\n")
        crash_log.flush()
        faulthandler.enable(file=crash_log, all_threads=True)
    except OSError:
        pass
    try:
        asyncio.run(main())
        logging.getLogger("jarvis").info("JARVIS exited normally")
        return 0
    except KeyboardInterrupt:
        return 0
    except BaseException:
        logging.getLogger("jarvis").critical("JARVIS crashed", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(_run_logged())
