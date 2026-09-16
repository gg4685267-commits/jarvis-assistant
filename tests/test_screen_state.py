"""Tests for incremental live screen state and the escalation policy.

The whole point of this module is a latency/cost win: most samples should
need nothing more than the cheapest sensor, and VISION should be rare. These
tests lock in the delta maths, the visual cache, and that rarity.
"""

from __future__ import annotations

import pytest

from jarvis.perception.screen_state import (
    Escalation,
    EscalationPolicy,
    LiveScreenState,
    ScreenDelta,
    ScreenState,
    VisualCache,
    WindowSnapshot,
)


def window(title="planner.py", process="Code", handle=1) -> WindowSnapshot:
    return WindowSnapshot(title=title, process=process, handle=handle, is_foreground=True)


def state(
    title="planner.py",
    process="Code",
    handle=1,
    text="def main(): pass",
    layout="layoutA",
    windows=None,
    source="uia",
) -> ScreenState:
    w = window(title=title, process=process, handle=handle)
    return ScreenState(
        active_window=w,
        windows=windows if windows is not None else (w,),
        ocr_text=text,
        uia_elements=(text,) if text else (),
        text_hash=ScreenState.compute_text_hash(text, (text,) if text else ()),
        layout_hash=layout,
        source=source,
    )


# ---- delta detection --------------------------------------------------------


def test_first_update_reports_app_changed_with_no_previous_state():
    live = LiveScreenState()
    delta = live.update(state())
    assert delta.app_changed
    assert delta.changed


def test_app_change_is_detected():
    live = LiveScreenState()
    live.update(state(process="Code", title="a.py"))
    delta = live.update(state(process="chrome", title="Inbox"))
    assert delta.app_changed
    assert not delta.window_changed  # app_changed already covers it


def test_window_change_within_same_app_is_detected():
    live = LiveScreenState()
    live.update(state(process="Code", title="a.py"))
    delta = live.update(state(process="Code", title="b.py", handle=2))
    assert not delta.app_changed
    assert delta.window_changed


def test_text_change_is_detected_independent_of_window():
    live = LiveScreenState()
    live.update(state(text="hello"))
    delta = live.update(state(text="goodbye"))
    assert not delta.app_changed
    assert not delta.window_changed
    assert delta.text_changed


def test_layout_change_is_detected():
    live = LiveScreenState()
    live.update(state(layout="layoutA"))
    delta = live.update(state(layout="layoutB"))
    assert delta.layout_changed


def test_appeared_and_disappeared_windows():
    live = LiveScreenState()
    w1, w2 = window(title="a.py"), window(title="b.py", handle=2)
    live.update(state(windows=(w1,)))
    delta = live.update(state(windows=(w2,)))
    assert delta.appeared == ("b.py",)
    assert delta.disappeared == ("a.py",)


def test_repeating_identical_state_is_a_no_change_delta():
    live = LiveScreenState()
    s = state()
    live.update(s)
    delta = live.update(state())  # same content, fresh object
    assert not delta.changed
    assert delta.changed_ratio == 0.0
    assert delta.appeared == ()
    assert delta.disappeared == ()


# ---- changed_ratio maths -----------------------------------------------------


def test_changed_ratio_is_weighted_sum_of_flags():
    live = LiveScreenState()
    live.update(state(process="Code", title="a.py", text="x", layout="L1"))

    # Only text changes -> weight 0.25
    delta = live.update(state(process="Code", title="a.py", text="y", layout="L1"))
    assert delta.changed_ratio == pytest.approx(0.25)


def test_changed_ratio_is_full_when_app_and_text_and_layout_change():
    live = LiveScreenState()
    live.update(state(process="Code", title="a.py", text="x", layout="L1"))
    delta = live.update(state(process="chrome", title="Inbox", text="y", layout="L2"))
    # app_changed(0.40) + text_changed(0.25) + layout_changed(0.20); window_changed
    # is suppressed because app_changed already covers it.
    assert delta.changed_ratio == pytest.approx(0.85)
    assert not delta.window_changed


def test_changed_ratio_never_exceeds_one():
    live = LiveScreenState()
    live.update(state(process="Code", title="a.py", handle=1, text="x", layout="L1"))
    delta = live.update(state(process="chrome", title="Inbox", handle=2, text="y", layout="L2"))
    assert delta.changed_ratio <= 1.0


# ---- visual cache ------------------------------------------------------------


def test_visual_cache_hit_and_miss():
    cache = VisualCache(max_size=2)
    hit, value = cache.get("layoutA")
    assert not hit and value is None

    cache.put("layoutA", "an editor with a file tree on the left")
    hit, value = cache.get("layoutA")
    assert hit
    assert value == "an editor with a file tree on the left"


def test_visual_cache_evicts_least_recently_used():
    cache = VisualCache(max_size=2)
    cache.put("A", 1)
    cache.put("B", 2)
    cache.get("A")  # touch A so it is fresher than B
    cache.put("C", 3)  # should evict B, not A

    assert cache.contains("A")
    assert not cache.contains("B")
    assert cache.contains("C")


def test_live_screen_state_cache_stats_and_layout_known_flag():
    live = LiveScreenState()
    live.update(state(layout="L1"))
    assert live.cache_get("L1") is None  # miss: never analysed
    live.cache_put("L1", "understood")

    delta = live.update(state(layout="L1"))
    assert delta.layout_known  # peeking for the delta doesn't touch stats
    assert live.cache_get("L1") == "understood"  # explicit lookup: a hit

    stats = live.stats()
    assert stats["updates"] == 2
    assert stats["cache_hits"] == 1
    assert stats["cache_misses"] == 1


# ---- escalation policy --------------------------------------------------------


def test_no_change_and_no_question_needs_no_escalation():
    live = LiveScreenState()
    live.update(state())
    delta = live.update(state())  # identical -> no change
    policy = EscalationPolicy()
    assert policy.decide(delta) is Escalation.NONE


def test_app_change_only_needs_event():
    live = LiveScreenState()
    live.update(state(process="Code"))
    delta = live.update(state(process="chrome", title="Inbox"))
    policy = EscalationPolicy()
    assert policy.decide(delta) is Escalation.EVENT


def test_button_question_escalates_to_uia_not_vision():
    live = LiveScreenState()
    live.update(state())
    delta = live.update(state(text="same"))  # no structural change
    policy = EscalationPolicy()
    assert policy.decide(delta, question="is the submit button enabled?") is Escalation.UIA


def test_button_question_falls_back_to_ocr_without_uia():
    live = LiveScreenState()
    live.update(state())
    delta = live.update(state(text="same"))
    policy = EscalationPolicy()
    result = policy.decide(delta, question="is the submit button enabled?", uia_available=False)
    assert result is Escalation.OCR


def test_text_change_escalates_to_uia_then_ocr_without_uia():
    live = LiveScreenState()
    live.update(state(text="hello"))
    delta = live.update(state(text="goodbye"))
    policy = EscalationPolicy()
    assert policy.decide(delta) is Escalation.UIA
    assert policy.decide(delta, uia_available=False) is Escalation.OCR


def test_vision_only_for_unfamiliar_layout_with_high_change_ratio():
    """Same app/window throughout (so EVENT never short-circuits the decision) -
    only the content and layout are new, and the layout has never been cached."""
    live = LiveScreenState()
    live.update(state(process="Code", title="a.py", text="x", layout="L1"))
    delta = live.update(state(process="Code", title="a.py", text="y", layout="NEW"))
    policy = EscalationPolicy()

    assert not delta.app_changed and not delta.window_changed
    assert not delta.layout_known
    assert delta.changed_ratio >= policy.unfamiliar_ratio_threshold
    assert policy.decide(delta) is Escalation.VISION


def test_familiar_layout_never_escalates_to_vision_even_with_high_ratio():
    live = LiveScreenState()
    live.update(state(process="Code", title="a.py", text="x", layout="L1"))
    # Layout "L2" was already understood before this delta was even computed.
    live.cache_put("L2", "already understood this layout")
    delta = live.update(state(process="Code", title="a.py", text="z", layout="L2"))

    assert not delta.app_changed and not delta.window_changed
    assert delta.layout_known
    policy = EscalationPolicy()
    assert policy.decide(delta) is not Escalation.VISION


def test_visual_question_escalates_to_vision():
    live = LiveScreenState()
    live.update(state())
    delta = live.update(state(text="same"))
    policy = EscalationPolicy()
    assert policy.decide(delta, question="what colour is the icon?") is Escalation.VISION


# ---- vision_calls_avoided over a realistic sequence ---------------------------


def test_vision_calls_avoided_over_a_realistic_twenty_sample_sequence():
    """A plausible 20-sample session: mostly typing in one app, a couple of
    tab switches, one real question about a control, and exactly one moment
    that is genuinely a new, unfamiliar, heavily-changed layout. Vision should
    be reserved for that single moment - everything else is cheaper."""
    live = LiveScreenState()
    policy = EscalationPolicy()

    def sample(s: ScreenState, question=None) -> Escalation:
        delta = live.update(s)
        result = policy.decide(delta, question=question)
        # A real caller remembers whatever it just learned about this layout
        # (cheap or not), so seeing the same layout again doesn't cost twice.
        live.cache_put(s.layout_hash, f"understood via {result.value}")
        return result

    # 1: first observation ever.
    sample(state(process="Code", title="a.py", text="v0", layout="L1"))

    # 2-8: seven samples of quiet typing in the same window/layout.
    for i in range(7):
        sample(state(process="Code", title="a.py", text=f"v{i+1}", layout="L1"))

    # 9: switch to the browser (app change).
    sample(state(process="chrome", title="Inbox", handle=2, text="v8", layout="L2"))

    # 10-13: four quiet samples in the browser, same familiar layout.
    for i in range(4):
        sample(state(process="chrome", title="Inbox", handle=2, text=f"v{i+9}", layout="L2"))

    # 14: a genuine question about a control - cheap (UIA), not vision.
    result14 = sample(
        state(process="chrome", title="Inbox", handle=2, text="v13", layout="L2"),
        question="is the send button enabled?",
    )
    assert result14 is Escalation.UIA

    # 15: back to the editor.
    sample(state(process="Code", title="a.py", handle=1, text="v14", layout="L1"))

    # 16: one genuinely new, unfamiliar layout with a lot changing at once -
    # e.g. an installer dialog nobody has seen before. This is the one sample
    # that should need VISION.
    result16 = sample(
        state(process="Code", title="a.py", handle=1, text="v15", layout="NEVER_SEEN_BEFORE")
    )
    assert result16 is Escalation.VISION

    # 17-20: four more quiet samples, back to the now-familiar editor layout.
    for i in range(4):
        sample(state(process="Code", title="a.py", handle=1, text=f"v{i+16}", layout="L1"))

    stats = policy.stats()
    assert stats["total"] == 20
    assert stats["by_level"][Escalation.VISION.value] == 1
    assert stats["vision_calls_avoided"] == 19
    assert stats["vision_calls_avoided_ratio"] == pytest.approx(0.95)
