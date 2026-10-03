"""JARVIS Configuration - Load and manage settings."""

import logging
import os
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv


logger = logging.getLogger(__name__)


class Config:
    """Central configuration loader."""

    def __init__(self, env_file: str = ".env", config_file: str = "config/settings.yaml"):
        self.env_file = env_file
        self.config_file = config_file
        self.logger = logging.getLogger("jarvis.config")

        # Load environment
        load_dotenv(env_file)

        # Load YAML config
        self.settings = self._load_yaml()

    def _load_yaml(self) -> Dict[str, Any]:
        """Load YAML configuration."""
        if not os.path.exists(self.config_file):
            self.logger.warning(f"Config file not found: {self.config_file}")
            return {}

        try:
            with open(self.config_file, "r") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            self.logger.error(f"Error loading config: {e}")
            return {}

    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value."""
        # Check environment first
        env_key = key.upper()
        if env_key in os.environ:
            return os.environ[env_key]

        # Check YAML
        keys = key.split(".")
        value = self.settings
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default

        return value if value is not None else default

    def get_openai_key(self) -> str:
        """The OpenAI key, or empty when there isn't one.

        Absence is no longer an error: speech can run locally and reasoning can
        come from LM Studio, so raising here would refuse to start a system that
        works perfectly well. Callers decide what a missing key costs them.
        """
        return os.environ.get("OPENAI_API_KEY", "")

    def get_lm_studio_config(self) -> Dict[str, str]:
        """Get LM Studio configuration."""
        return {
            "base_url": self.get("LM_STUDIO_BASE_URL", "http://localhost:1234/v1"),
            "model": self.get("LM_STUDIO_MODEL", "qwen2.5-7b-instruct"),
        }

    def get_ollama_config(self) -> Dict[str, Any]:
        """Ollama settings: JARVIS_OLLAMA_* in the environment, else the
        `ollama:` section of settings.yaml, else these defaults.

        Read with explicit env names and dotted YAML keys - unlike the
        LM_STUDIO_* lookup above, which only ever matches the environment
        because settings.yaml has no top-level LM_STUDIO_* keys.
        """
        enabled = os.environ.get("JARVIS_OLLAMA", self.get("ollama.enabled", True))
        return {
            "enabled": str(enabled).strip().lower() not in ("0", "false", "no", "off"),
            "base_url": os.environ.get("JARVIS_OLLAMA_BASE_URL")
            or self.get("ollama.base_url", "http://localhost:11434/v1"),
            "model": os.environ.get("JARVIS_OLLAMA_MODEL")
            or self.get("ollama.model", "qwen3:4b-instruct"),
            "keep_alive": str(
                os.environ.get("JARVIS_OLLAMA_KEEP_ALIVE") or self.get("ollama.keep_alive", "-1")
            ),
        }

    def get_openrouter_config(self) -> Dict[str, str]:
        """OpenRouter settings, read from the same `.env` as everything else.

        The model is configuration rather than a constant because OpenRouter's
        whole point is that the model is a routing decision: the catalog moves
        weekly, and a hardcoded id becomes a 404 without warning.
        """
        return {
            "api_key": os.environ.get("OPENROUTER_API_KEY", ""),
            "base_url": self.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            "model": self.get("OPENROUTER_MODEL", ""),
        }

    def get_voice_config(self) -> Dict[str, Any]:
        """Get voice configuration."""
        return {
            "wake_word": self.get("VOICE_WAKE_WORD", "jarvis"),
            "hotkey": self.get("VOICE_HOTKEY", "shift+j"),
            "stt_model": self.get("VOICE_STT_MODEL", "gpt-4o-transcribe"),
            "tts_model": self.get("VOICE_TTS_MODEL", "gpt-4o-mini-tts"),
            "tts_voice": self.get("VOICE_TTS_VOICE", "alloy"),
        }

    def get_screen_config(self) -> Dict[str, Any]:
        """Get screen perception configuration."""
        return {
            "enabled": self.get("SCREEN_PERCEPTION_ENABLED", True),
            "capture_interval_ms": int(self.get("SCREEN_CAPTURE_INTERVAL_MS", 3000)),
            "ocr_enabled": self.get("SCREEN_OCR_ENABLED", False),
        }

    def get_memory_config(self) -> Dict[str, Any]:
        """Get memory configuration."""
        return {
            "db_path": self.get("MEMORY_DB_PATH", "./data/memory.db"),
            "enable_semantic_search": self.get("ENABLE_SEMANTIC_SEARCH", True),
        }

    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return {
            "level": self.get("LOG_LEVEL", "INFO"),
            "audit_log_path": self.get("AUDIT_LOG_PATH", "./logs/audit.log"),
        }

    def validate(self) -> bool:
        """Check that JARVIS has *some* way to think and *some* way to hear.

        Nothing here is a hard requirement any more. Speech can be local
        (faster-whisper) or cloud (OpenAI), and reasoning can be local (LM
        Studio) or cloud - so demanding a specific API key would refuse to start
        a system that is perfectly able to run. Missing pieces are reported as
        reduced capability, and the startup health report shows exactly which.
        """
        import importlib.util

        has_key = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))
        has_local_stt = importlib.util.find_spec("faster_whisper") is not None

        if not has_key and not has_local_stt:
            self.logger.warning(
                "No speech provider: install faster-whisper for local "
                "transcription, or set OPENAI_API_KEY. Voice will be disabled; "
                "everything else still runs."
            )

        # Whether a model is reachable is decided by probing the router, not by
        # the presence of an environment variable.
        return True
