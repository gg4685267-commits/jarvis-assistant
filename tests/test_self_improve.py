"""The closed self-improvement loop: it must adopt small safe wins by itself,
queue everything large or risky, and never touch a protected capability.

The governance is the part that has to be provably right, so most of this file
is about the boundary between "applies itself" and "asks first" - and about the
one direction that boundary is allowed to fail (toward asking, never toward
acting). Timing is injected everywhere, so eligibility turns on the rules, not
on the machine.
"""

from __future__ import annotations

import pytest

from jarvis.optimize.experiment import ExperimentConfig, Outcome
from jarvis.optimize.self_improve import (
    AUTONOMOUS_MIN_CASES,
    Adoption,
    AutonomyDecision,
    FastReject,
    Governor,
    ImplementationRegistry,
    LoopConfig,
    Memoize,
    OptimizationTarget,
    Retriever,
    SelfImprovementLoop,
    Transform,
    TransformRisk,
)

FAST = ExperimentConfig(rounds=40, warmup=4, resamples=300)


def scripted_measure(base_ms, cand_ms):
    """Time the target's current impl at base_ms and everything else at cand_ms.

    The loop builds the candidate from the transform, so we cannot key on
    identity ahead of time; instead we key on 'is this the registered baseline'.
    """
    def make(registry, name):
        baseline = registry.get(name)

        def measure(fn, case):
            return fn(case), (base_ms if fn is baseline else cand_ms)

        return measure

    return make


def green(selection):
    return True, "2000 passed"


def red(selection):
    return False, "1 failed, 1999 passed"


# A pure, autonomous-eligible target: squares a number, with a fast-reject
# predicate (0 and 1 square to themselves, so reject on those with the identity
# result... no - use a genuine reject: negatives never occur, so predicate is
# "case is None" -> negative_result None). Keep it simple and correct.
def build_square_target(registry, *, autonomous=True, caps=frozenset(), tests=("t.py",)):
    registry.register("square", lambda c: c * c)
    return OptimizationTarget(
        name="square",
        registry=registry,
        cases=lambda: [2, 3, 4, 5, 2, 3, 4, 5, 2, 3],  # repeats -> memoize can win
        pure=True,
        hashable_args=True,
        equivalent=None,
        # A sound reject predicate: None never appears in the cases, so the
        # fast path is never wrongly taken - the predicate is honest, which is
        # what keeps FastReject equivalent. This makes both transforms apply.
        reject_predicate=lambda c: c is None,
        negative_result=None,
        capability_tags=caps,
        autonomous=autonomous,
        test_selection=tests,
        priority=1.0,
    )


# ---- transforms ------------------------------------------------------------


def test_memoize_only_applies_to_a_pure_hashable_target():
    reg = ImplementationRegistry()
    pure = build_square_target(reg)
    impure = OptimizationTarget("x", reg, cases=lambda: [1], pure=False, hashable_args=True)
    assert Memoize().applies_to(pure) is True
    assert Memoize().applies_to(impure) is False


def test_fast_reject_only_applies_when_a_predicate_is_supplied():
    reg = ImplementationRegistry()
    reg.register("f", lambda c: c)
    with_pred = OptimizationTarget(
        "f", reg, cases=lambda: [1], reject_predicate=lambda c: c is None
    )
    without = OptimizationTarget("f", reg, cases=lambda: [1])
    assert FastReject().applies_to(with_pred) is True
    assert FastReject().applies_to(without) is False


def test_memoize_preserves_behaviour():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    candidate = Memoize().build(target)
    for case in target.cases():
        assert candidate(case) == case * case


def test_fast_reject_preserves_behaviour_when_the_predicate_is_sound():
    reg = ImplementationRegistry()
    reg.register("f", lambda c: c * 10)
    target = OptimizationTarget(
        "f", reg, cases=lambda: [1, 2, None, 3],
        reject_predicate=lambda c: c is None, negative_result=None,
    )
    candidate = FastReject().build(target)
    for case in target.cases():
        assert candidate(case) == (None if case is None else case * 10)


# ---- the registry ----------------------------------------------------------


def test_a_swap_is_reversible():
    reg = ImplementationRegistry()
    reg.register("f", lambda c: "old")
    swap = reg.install("f", lambda c: "new")
    assert reg.get("f")(0) == "new"
    assert reg.revert(swap) is True
    assert reg.get("f")(0) == "old"


def test_reverting_a_superseded_swap_is_refused():
    """Blindly restoring a two-versions-old impl is a worse surprise than a no-op."""
    reg = ImplementationRegistry()
    reg.register("f", lambda c: "v1")
    first = reg.install("f", lambda c: "v2")
    reg.install("f", lambda c: "v3")
    assert reg.revert(first) is False  # v2 is no longer live
    assert reg.get("f")(0) == "v3"


def test_a_swap_reverts_only_once():
    reg = ImplementationRegistry()
    reg.register("f", lambda c: "old")
    swap = reg.install("f", lambda c: "new")
    assert reg.revert(swap) is True
    assert reg.revert(swap) is False


# ---- the governor: the safety boundary -------------------------------------


def eligible_result(**over):
    """An ExperimentResult that clears every autonomous bar unless overridden."""
    from jarvis.optimize.experiment import ExperimentResult, Significance

    defaults = dict(
        name="t",
        outcome=Outcome.ADOPT,
        reason="",
        significance=Significance(True, False, 0.999, 0.30, 0.15),
        equivalent=True,
        tests_green=True,
        cases_checked=AUTONOMOUS_MIN_CASES,
    )
    defaults.update(over)
    return ExperimentResult(**defaults)


def test_a_fully_eligible_win_auto_adopts():
    reg = ImplementationRegistry()
    target = build_square_target(reg, autonomous=True)
    gov = Governor()
    g = gov.decide(target, FastReject(), eligible_result())
    assert g.decision is AutonomyDecision.AUTO_ADOPT


def test_a_protected_capability_never_auto_adopts():
    """The rule the whole design serves: a fast wrong call is worse than a slow
    right one, and autonomy does not get to reopen that."""
    reg = ImplementationRegistry()
    target = build_square_target(reg, caps=frozenset({"place_call"}))
    g = Governor().decide(target, FastReject(), eligible_result())
    assert g.decision is AutonomyDecision.PROPOSE
    assert "place_call" in g.reason


def test_a_non_autonomous_target_only_proposes():
    reg = ImplementationRegistry()
    target = build_square_target(reg, autonomous=False)
    g = Governor().decide(target, FastReject(), eligible_result())
    assert g.decision is AutonomyDecision.PROPOSE


def test_a_structural_transform_never_auto_adopts():
    class Structural(Transform):
        name = "rewrite"
        risk = TransformRisk.STRUCTURAL
        def applies_to(self, t): return True
        def build(self, t): return t.current()

    reg = ImplementationRegistry()
    target = build_square_target(reg)
    g = Governor().decide(target, Structural(), eligible_result())
    assert g.decision is AutonomyDecision.PROPOSE
    assert "structural" in g.reason


def test_an_unverified_oracle_blocks_autonomy():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    g = Governor().decide(target, FastReject(), eligible_result(equivalent=None))
    assert g.decision is AutonomyDecision.PROPOSE


def test_too_few_verified_cases_block_autonomy():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    g = Governor().decide(target, FastReject(), eligible_result(cases_checked=3))
    assert g.decision is AutonomyDecision.PROPOSE


def test_a_missing_test_gate_blocks_autonomy():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    g = Governor().decide(target, FastReject(), eligible_result(tests_green=None))
    assert g.decision is AutonomyDecision.PROPOSE
    assert "test gate" in g.reason


def test_a_gain_under_the_autonomous_bar_only_proposes():
    from jarvis.optimize.experiment import Significance

    reg = ImplementationRegistry()
    target = build_square_target(reg)
    # 8% is a real win a human would take, but under the 15% autonomous bar.
    small = eligible_result(significance=Significance(True, False, 0.999, 0.08, 0.05))
    g = Governor().decide(target, FastReject(), small)
    assert g.decision is AutonomyDecision.PROPOSE


def test_a_non_win_is_refused_outright():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    g = Governor().decide(target, FastReject(), eligible_result(outcome=Outcome.REJECT_NOISE))
    assert g.decision is AutonomyDecision.REFUSE


# ---- the loop: autonomy on and off -----------------------------------------


def test_the_master_switch_off_queues_even_an_eligible_win():
    """'Small changes are autonomous' is a standing permission, not a default.

    With the switch off, a change that clears every bar still only queues.
    """
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    retriever = Retriever([target], transforms=[FastReject()])
    loop = SelfImprovementLoop(
        retriever,
        config=LoopConfig(autonomous_enabled=False, experiment=FAST),
        measure=scripted_measure(10.0, 4.0)(reg, "square"),
        test_runner=green,
    )
    loop.run()

    assert loop.adoptions == []
    assert len(loop.pending) == 1
    assert "queued instead" in loop.pending[0].reason
    # The live implementation is untouched.
    assert reg.get("square")(9) == 81


def test_the_master_switch_on_auto_adopts_a_small_safe_win():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    retriever = Retriever([target], transforms=[FastReject()])
    loop = SelfImprovementLoop(
        retriever,
        config=LoopConfig(autonomous_enabled=True, experiment=FAST),
        measure=scripted_measure(10.0, 4.0)(reg, "square"),
        test_runner=green,
    )
    loop.run()

    autonomous = [a for a in loop.adoptions if a.autonomous]
    assert len(autonomous) == 1
    assert loop.report()["auto_adopted"] == 1
    # And it is reversible.
    assert autonomous[0].revert() is True


def test_a_red_suite_stops_autonomy_even_with_the_switch_on():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    retriever = Retriever([target], transforms=[FastReject()])
    loop = SelfImprovementLoop(
        retriever,
        config=LoopConfig(autonomous_enabled=True, experiment=FAST),
        measure=scripted_measure(10.0, 4.0)(reg, "square"),
        test_runner=red,
    )
    loop.run()

    assert loop.adoptions == []  # the suite went red; nothing applied


def test_a_non_equivalent_candidate_is_neither_adopted_nor_proposed():
    """A behaviour change is not a slow win to queue - it is simply wrong."""
    reg = ImplementationRegistry()
    reg.register("f", lambda c: c * c)
    target = OptimizationTarget(
        "f", reg, cases=lambda: [2, 3, 4, 5, 6, 7, 8, 9],
        # A predicate that lies: claims 4 rejects to 0, but 4*4 is 16.
        reject_predicate=lambda c: c == 4, negative_result=0,
        pure=True, hashable_args=True, autonomous=True, test_selection=("t.py",),
    )
    retriever = Retriever([target], transforms=[FastReject()])
    loop = SelfImprovementLoop(
        retriever,
        config=LoopConfig(autonomous_enabled=True, experiment=FAST),
        measure=scripted_measure(10.0, 1.0)(reg, "f"),
        test_runner=green,
    )
    loop.run()

    assert loop.adoptions == []
    assert loop.pending == []  # NOT_EQUIVALENT is a refusal, not a proposal
    assert any(s.outcome is Outcome.NOT_EQUIVALENT for s in loop.steps)


def test_approving_a_proposal_applies_it():
    reg = ImplementationRegistry()
    target = build_square_target(reg, autonomous=False)  # forces a proposal
    retriever = Retriever([target], transforms=[FastReject()])
    loop = SelfImprovementLoop(
        retriever,
        config=LoopConfig(autonomous_enabled=True, experiment=FAST),
        measure=scripted_measure(10.0, 4.0)(reg, "square"),
        test_runner=green,
    )
    loop.run()

    assert len(loop.pending) == 1
    adoption = loop.approve(loop.pending[0])
    assert isinstance(adoption, Adoption)
    assert adoption.autonomous is False
    assert loop.pending == []
    assert loop.report()["approved"] == 1


def test_revert_all_is_the_panic_button():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    retriever = Retriever([target], transforms=[FastReject(), Memoize()])
    loop = SelfImprovementLoop(
        retriever,
        config=LoopConfig(autonomous_enabled=True, experiment=FAST),
        measure=scripted_measure(10.0, 4.0)(reg, "square"),
        test_runner=green,
    )
    loop.run()
    assert loop.adoptions
    original = 81
    reverted = loop.revert_all()
    assert reverted >= 1
    assert reg.get("square")(9) == original


def test_pausing_halts_the_loop():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    retriever = Retriever([target], transforms=[FastReject()])
    loop = SelfImprovementLoop(
        retriever,
        config=LoopConfig(autonomous_enabled=True, experiment=FAST),
        measure=scripted_measure(10.0, 4.0)(reg, "square"),
        test_runner=green,
    )
    loop.paused = True
    assert loop.step() is None
    assert loop.adoptions == []


# ---- the retriever: the loop's self-prompting ------------------------------


def test_the_retriever_offers_each_applicable_pair_once_then_stops():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    retriever = Retriever([target], transforms=[FastReject(), Memoize()])

    seen = []
    while True:
        pick = retriever.next()
        if pick is None:
            break
        seen.append((pick[0].name, pick[1].name))

    assert set(seen) == {("square", "fast_reject"), ("square", "memoize")}
    assert retriever.next() is None  # exhausted


def test_the_retriever_skips_inapplicable_transforms():
    reg = ImplementationRegistry()
    reg.register("f", lambda c: c)
    # No predicate and impure -> neither transform applies.
    target = OptimizationTarget("f", reg, cases=lambda: [1], pure=False)
    retriever = Retriever([target], transforms=[FastReject(), Memoize()])
    assert retriever.next() is None


def test_the_retriever_ranks_hot_targets_first():
    reg = ImplementationRegistry()
    reg.register("hot", lambda c: c)
    reg.register("cold", lambda c: c)
    hot = OptimizationTarget("hot", reg, cases=lambda: [1], reject_predicate=lambda c: False)
    cold = OptimizationTarget("cold", reg, cases=lambda: [1], reject_predicate=lambda c: False)

    class Tracker:
        def summary(self):
            return {"hot": {"p50": 500.0, "count": 300},
                    "cold": {"p50": 0.1, "count": 300}}

    retriever = Retriever([cold, hot], transforms=[FastReject()], tracker=Tracker())
    first, _ = retriever.next()
    assert first.name == "hot"


def test_the_loop_reports_its_own_state():
    reg = ImplementationRegistry()
    target = build_square_target(reg)
    retriever = Retriever([target], transforms=[FastReject()])
    loop = SelfImprovementLoop(
        retriever,
        config=LoopConfig(autonomous_enabled=False, experiment=FAST),
        measure=scripted_measure(10.0, 4.0)(reg, "square"),
        test_runner=green,
    )
    loop.run()
    report = loop.report()
    assert report["autonomy_enabled"] is False
    assert report["pending"] == 1
    assert report["ledger"]["total"] >= 1
