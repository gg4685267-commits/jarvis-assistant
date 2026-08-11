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
        """Get OpenAI API key."""
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY not set in environment")
        return key

    def get_lm_studio_config(self) -> Dict[str, str]:
        """Get LM Studio configuration."""
        return {
            "base_url": self.get("LM_STUDIO_BASE_URL", "http://localhost:1234/v1"),
            "model": self.get("LM_STUDIO_MODEL", "qwen2.5-7b-instruct"),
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
        """Validate required configuration."""
        required = ["OPENAI_API_KEY"]
        missing = [k for k in required if k not in os.environ]

        if missing:
            self.logger.error(f"Missing required config: {missing}")
            return False

        return True
