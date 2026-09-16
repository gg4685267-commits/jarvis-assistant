"""Wake word: fires when addressed, stays idle when unsure, never uploads."""

from __future__ import annotations

import asyncio
import json

import pytest

from jarvis.voice.wake import (
    WakeConfig,
    WakeDecision,
    WakeWordDetector,
    normalise,
    similarity,
)


class FakeTranscriber:
    def __init__(self, text=""):
        self.text, self.calls = text, 0

    async def transcribe(self, audio):
        self.calls += 1
        return self.text


def detector(text="", **config):
    return WakeWordDetector(WakeConfig(**config), FakeTranscriber(text))


# ---- normalisation ----------------------------------------------------------


def test_normalise_folds_case_punctuation_and_accents():
    assert normalise("  Jarvis, OPEN it! ") == "jarvis open it"
    assert normalise("Jarvís") == "jarvis"
    assert normalise(None) == ""


def test_similarity_is_a_ratio():
    assert similarity("jarvis", "jarvis") == 1.0
    assert 0.5 < similarity("jarvis", "jervis") < 1.0


# ---- the decision -----------------------------------------------------------


@pytest.mark.parametrize(
    "said",
    ["jarvis", "Jarvis!", "hey jarvis", "jarvis, open chrome", "Hey Jarvis - what time is it?"],
)
def test_addressed_utterances_wake(said):
    assert detector().match_text(said).decision is WakeDecision.DETECTED


@pytest.mark.parametrize("said", ["jervis open chrome", "javis open chrome"])
def test_near_misses_from_a_small_model_still_wake(said):
    """A local model mis-spells two syllables constantly; exact match would never fire."""
    assert detector().match_text(said).woke is True


@pytest.mark.parametrize(
    "said",
    [
        "what do you want for dinner tonight",
        "the meeting is at four",
        "",
        "i think we should ship it",
    ],
)
def test_ambient_speech_is_rejected(said):
    assert detector().match_text(said).decision is WakeDecision.REJECTED


@pytest.mark.parametrize("said", ["jars", "jarv"])
def test_uncertain_stays_idle_rather_than_guessing(said):
    """Close enough to be plausible, not close enough to interrupt someone."""
    result = detector().match_text(said)
    assert result.decision is WakeDecision.UNCERTAIN
    assert result.woke is False
    assert "staying idle" in result.reason
    assert detector().config.uncertain_floor <= result.confidence < detector().config.threshold


def test_wake_word_buried_in_a_long_sentence_is_penalised():
    """Overheard speech that happens to contain the name is not an address."""
    said = (
        "so anyway i told him that the whole jarvis thing was never going to "
        "work out for the team in the end honestly"
    )
    assert detector().match_text(said).woke is False


def test_command_is_extracted_so_no_second_listen_is_needed():
    result = detector().match_text("hey jarvis open chrome and search for flights")
    assert result.woke is True
    assert result.command == "open chrome and search for flights"


def test_bare_wake_word_yields_no_command():
    assert detector().match_text("jarvis").command == ""


def test_custom_wake_words_are_honoured():
    result = WakeWordDetector(WakeConfig(words=("computer",)), FakeTranscriber()).match_text(
        "computer, read the screen"
    )
    assert result.woke is True and result.command == "read the screen"


# ---- availability and privacy ----------------------------------------------


def test_unavailable_without_a_local_transcriber():
    ok, why = WakeWordDetector(WakeConfig(), transcriber=None).available()
    assert ok is False
    assert "faster-whisper" in why and "leaves this machine" in why


def test_disabled_config_reports_unavailable():
    ok, why = detector(enabled=False).available()
    assert ok is False and "disabled" in why


def test_evaluate_without_transcriber_never_calls_out():
    result = asyncio.run(WakeWordDetector(WakeConfig(), None).evaluate(object()))
    assert result.decision is WakeDecision.UNAVAILABLE


def test_evaluate_uses_the_local_transcriber_once():
    fake = FakeTranscriber("jarvis open chrome")
    result = asyncio.run(WakeWordDetector(WakeConfig(), fake).evaluate(object()))
    assert result.woke and result.command == "open chrome"
    assert fake.calls == 1


def test_transcription_failure_is_reported_not_swallowed():
    class Boom:
        async def transcribe(self, audio):
            raise RuntimeError("model gone")

    result = asyncio.run(WakeWordDetector(WakeConfig(), Boom()).evaluate(object()))
    assert result.decision is WakeDecision.UNAVAILABLE and "model gone" in result.reason


# ---- persistence and measurement -------------------------------------------


def test_config_round_trips_through_disk(tmp_path):
    path = tmp_path / "wake.json"
    first = WakeWordDetector(WakeConfig(words=("computer",), threshold=0.7), path=path)
    assert first.save() is True
    reloaded = WakeWordDetector(path=path)
    assert reloaded.config.words == ("computer",)
    assert reloaded.config.threshold == 0.7


def test_corrupt_config_does_not_crash_the_detector(tmp_path):
    path = tmp_path / "wake.json"
    path.write_text("{not json", encoding="utf-8")
    assert WakeWordDetector(path=path).config.words == ("jarvis", "hey jarvis")


def test_false_activation_rate_is_measured():
    d = detector()
    d.match_text("jarvis open chrome")
    d.match_text("what is for dinner")
    d.report_false_activation()
    stats = d.stats()
    assert stats["detections"] == 1 and stats["rejections"] == 1
    assert stats["false_activation_rate"] == 1.0
