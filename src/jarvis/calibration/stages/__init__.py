"""Calibration stages.

Stage order is the onboarding order. Add a stage by writing a module here and
appending it to DEFAULT_STAGES - the engine needs no changes.
"""

from .base import CalibrationStage
from .environment import EnvironmentStage
from .identity import IdentityStage
from .interaction import InteractionStage
from .language import LanguageStage
from .memory import MemoryStage
from .preferences import PreferencesStage
from .security import SecurityStage
from .voice import VoiceStage
from .workflow import WorkflowStage


def default_stages() -> list[CalibrationStage]:
    """The standard onboarding sequence.

    Environment runs before workflow and preferences because those stages read
    detected hardware and tools to make better suggestions.
    """
    return [
        IdentityStage(),
        VoiceStage(),
        LanguageStage(),
        InteractionStage(),
        EnvironmentStage(),
        WorkflowStage(),
        PreferencesStage(),
        SecurityStage(),
        MemoryStage(),
    ]


__all__ = [
    "CalibrationStage",
    "EnvironmentStage",
    "IdentityStage",
    "InteractionStage",
    "LanguageStage",
    "MemoryStage",
    "PreferencesStage",
    "SecurityStage",
    "VoiceStage",
    "WorkflowStage",
    "default_stages",
]
