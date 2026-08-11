"""JARVIS - Voice-controlled AI desktop agent.

The package root stays import-light on purpose: importing a type or the tool
registry must not pull in audio, input, or capture hardware libraries.
Import JARVIS from jarvis.main directly.
"""

__version__ = "0.1.0"
