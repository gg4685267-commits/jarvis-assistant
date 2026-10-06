"""`data/voice_calibration.json`: what calibration measured, signed.

Not secret - noise floor, clap timing, singing threshold, trigger mode - but
trusted: a forged clap or singing threshold changes how JARVIS behaves. So
it carries an HMAC (voice/vault.py). A file that fails the check is ignored
and JARVIS runs on its defaults, saying so in the log. (The voice lock's own
thresholds live in voiceprint.json, where a failed check keeps the lock
*closed* instead - a different failure for a different stake.)
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger("jarvis.voice.calibration")

#: The trigger modes the calibration engine's VoiceStage already offers.
TRIGGER_MODES = ("push-to-talk hotkey", "wake word", "wake word + clap", "all three")


def load(path: Path, vault: Any) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as e:
        logger.warning(f"voice calibration unreadable, using defaults: {e}")
        return {}
    try:
        trusted = vault.verify(payload)
    except Exception as e:
        logger.warning(f"voice calibration could not be checked ({e}); using defaults")
        return {}
    if not trusted:
        logger.warning(f"{path.name} failed its integrity check - ignored, using defaults")
        return {}
    return {k: v for k, v in payload.items() if k != "hmac"}


def save(path: Path, vault: Any, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(vault.sign(data), indent=1), "utf-8")
    os.replace(tmp, path)


def clap_config(calibration: Dict[str, Any]) -> Any:
    """A ClapConfig with calibration's fitted numbers, defaults elsewhere."""
    from .clap import ClapConfig

    fitted = calibration.get("clap") or {}
    known = {k: float(fitted[k]) for k in ("min_rms", "min_gap_s", "max_gap_s") if k in fitted}
    return ClapConfig(**known)


def clap_enabled(trigger_mode: Any) -> bool:
    """The clap listener runs unless the chosen mode leaves claps out.

    Only the clap half of `trigger_mode` is honoured: switching the wake word
    off would turn the always-on loop into one that acts on everything said,
    which is not what "push-to-talk" means. Unknown or unset: on, as today.
    """
    return str(trigger_mode or "") not in ("push-to-talk hotkey", "wake word")
