"""Tests for calibration console rendering."""

from jarvis.calibration.console import (
    GLYPHS_ASCII,
    GLYPHS_UNICODE,
    Style,
    wrap,
)


def test_wrap_indents_every_line_including_the_first():
    lines = wrap("alpha beta gamma delta epsilon", width=20, indent="    ")

    assert len(lines) > 1
    assert all(line.startswith("    ") for line in lines)


def test_wrap_respects_width():
    lines = wrap("a " * 40, width=20, indent="  ")

    assert all(len(line) <= 20 for line in lines)


def test_wrap_handles_empty_and_single_word():
    assert wrap("", 20, "  ") == []
    assert wrap("   ", 20, "  ") == []
    assert wrap("word", 20, "  ") == ["  word"]


def test_wrap_does_not_split_a_word_longer_than_width():
    lines = wrap("supercalifragilistic", width=10, indent="  ")

    assert lines == ["  supercalifragilistic"]


def test_wrap_accepts_non_string_values():
    assert wrap(42, 20, "  ") == ["  42"]


def test_ascii_style_emits_no_unicode_glyphs():
    style = Style(enabled=False, unicode=False)

    assert style.g is GLYPHS_ASCII
    "".join(style.g.values()).encode("cp1252")  # must not raise


def test_unicode_style_uses_box_drawing():
    assert Style(enabled=False, unicode=True).g is GLYPHS_UNICODE


def test_style_disabled_returns_plain_text():
    style = Style(enabled=False)

    assert style.bold("hi") == "hi"
    assert style.cyan("hi") == "hi"


def test_style_enabled_wraps_in_escape_codes():
    style = Style(enabled=True)

    assert style.bold("hi").startswith("\033[")
    assert style.bold("hi").endswith("\033[0m")
