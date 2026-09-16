"""Tests for the app-skill lifecycle: phase policy, the confirm gate, deny,
and registry coverage counting.

No real app here - a tiny stand-in skill with one capability per phase is
enough to prove the framework enforces its own rules, independent of Gmail.
"""

from __future__ import annotations

import pytest

from jarvis.skills.lifecycle import (
    AppSkill,
    Phase,
    PHASE_POLICY,
    PhasePolicy,
    PhaseResult,
    SkillCapability,
    SkillRegistry,
)


class _Counter:
    """Counts calls so a test can prove a handler never ran."""

    def __init__(self):
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        return {"kwargs": kwargs, "calls": self.calls}


class _StubSkill(AppSkill):
    """One capability per phase, each backed by its own counting handler."""

    service = "stub"

    def __init__(self, financial_phase: Phase = Phase.SEND):
        self.handlers = {phase: _Counter() for phase in Phase}
        self._financial_phase = financial_phase
        super().__init__()

    def capabilities(self):
        caps = []
        for phase, handler in self.handlers.items():
            risk = "financial" if phase == self._financial_phase else "normal"
            caps.append(SkillCapability(phase=phase, name=phase.value, handler=handler, risk=risk))
        return caps


# ---- phase policy table -----------------------------------------------------


def test_every_phase_has_a_declared_policy():
    for phase in Phase:
        assert phase in PHASE_POLICY


def test_read_open_draft_are_automatic():
    for phase in (Phase.READ, Phase.OPEN, Phase.DRAFT):
        assert PHASE_POLICY[phase] is PhasePolicy.AUTOMATIC


def test_prepare_is_safe_automatic():
    assert PHASE_POLICY[Phase.PREPARE] is PhasePolicy.SAFE_AUTOMATIC


def test_send_is_explicit_confirmation():
    assert PHASE_POLICY[Phase.SEND] is PhasePolicy.EXPLICIT_CONFIRMATION


# ---- automatic phases actually run ------------------------------------------


def test_automatic_phase_executes_immediately():
    skill = _StubSkill(financial_phase=Phase.SEND)
    result = skill.run(Phase.READ, thread_id="t-1")

    assert result.ok
    assert skill.handlers[Phase.READ].calls == 1
    assert result.output["kwargs"] == {"thread_id": "t-1"}


# ---- explicit confirmation blocks, then allows --------------------------


def test_explicit_confirmation_blocks_until_confirmed():
    skill = _StubSkill(financial_phase=Phase.DISCOVER)  # keep SEND non-financial here

    blocked = skill.run(Phase.SEND, draft_id="d-1")
    assert blocked.needs_confirmation is True
    assert blocked.ok is False
    assert skill.handlers[Phase.SEND].calls == 0, "handler must not run before confirmation"

    confirmed = skill.confirm(Phase.SEND)
    assert confirmed.ok is True
    assert skill.handlers[Phase.SEND].calls == 1
    assert confirmed.output["kwargs"] == {"draft_id": "d-1"}, "confirm() replays the pending kwargs"


def test_confirm_accepts_its_own_kwargs_instead_of_replaying():
    skill = _StubSkill(financial_phase=Phase.DISCOVER)

    skill.run(Phase.SEND, draft_id="stale")
    result = skill.confirm(Phase.SEND, draft_id="fresh")

    assert result.ok is True
    assert result.output["kwargs"] == {"draft_id": "fresh"}


def test_confirming_without_a_prior_run_and_no_kwargs_is_refused():
    skill = _StubSkill(financial_phase=Phase.DISCOVER)

    result = skill.confirm(Phase.SEND)

    assert result.ok is False
    assert skill.handlers[Phase.SEND].calls == 0


# ---- deny never executes, from run() or confirm() ---------------------------


def test_deny_never_executes_via_run():
    skill = _StubSkill(financial_phase=Phase.DRAFT)

    result = skill.run(Phase.DRAFT, to="x", subject="y", body="z")

    assert result.ok is False
    assert result.denied is True
    assert skill.handlers[Phase.DRAFT].calls == 0


def test_deny_never_executes_via_confirm_either():
    """Confirming is not a loophole around a financial deny."""
    skill = _StubSkill(financial_phase=Phase.SEND)

    skill.run(Phase.SEND, draft_id="d-1")
    result = skill.confirm(Phase.SEND, draft_id="d-1")

    assert result.ok is False
    assert result.denied is True
    assert skill.handlers[Phase.SEND].calls == 0


def test_deny_falls_back_cleanly_when_safety_financial_is_unavailable():
    """jarvis.safety.financial does not exist yet in this environment; the
    denial must still be produced, worded, and shaped correctly."""
    skill = _StubSkill(financial_phase=Phase.VERIFY)

    result = skill.run(Phase.VERIFY, message_id="m-1")

    assert result.denied is True
    assert "financial" in result.reason or "money" in result.reason


# ---- registry coverage -------------------------------------------------------


def test_registry_coverage_counts_only_implemented_phases():
    class _PartialSkill(AppSkill):
        service = "partial"

        def capabilities(self):
            return [
                SkillCapability(Phase.OPEN, "open", lambda: "opened"),
                SkillCapability(Phase.READ, "read", lambda: "read"),
            ]

    registry = SkillRegistry()
    registry.register(_PartialSkill())
    registry.register(_StubSkill())

    coverage = registry.coverage()

    assert coverage["partial"] == [Phase.OPEN, Phase.READ]
    assert len(coverage["stub"]) == len(list(Phase)) == 10
    assert registry.services() == ["partial", "stub"]
    assert registry.get("partial") is not None
    assert registry.get("nonexistent") is None


def test_supports_reflects_declared_capabilities():
    class _PartialSkill(AppSkill):
        service = "partial"

        def capabilities(self):
            return [SkillCapability(Phase.OPEN, "open", lambda: "opened")]

    skill = _PartialSkill()

    assert skill.supports(Phase.OPEN) is True
    assert skill.supports(Phase.SEND) is False


def test_unsupported_phase_fails_honestly_without_raising():
    class _PartialSkill(AppSkill):
        service = "partial"

        def capabilities(self):
            return []

    result = _PartialSkill().run(Phase.OPEN)

    assert result.ok is False
    assert "no" in result.error.lower()


def test_handler_exception_is_captured_not_raised():
    class _Boom(AppSkill):
        service = "boom"

        def capabilities(self):
            def _raise():
                raise ValueError("kaboom")
            return [SkillCapability(Phase.OPEN, "open", _raise)]

    result = _Boom().run(Phase.OPEN)

    assert result.ok is False
    assert "kaboom" in (result.error or "")


@pytest.mark.parametrize("phase", list(Phase))
def test_phase_result_is_returned_for_every_phase_kind(phase):
    """Whatever policy applies, run() always returns a PhaseResult - it never
    raises out to the caller for a supported phase."""
    skill = _StubSkill(financial_phase=Phase.PREPARE)

    result = skill.run(phase)

    assert isinstance(result, PhaseResult)
    assert result.phase is phase
