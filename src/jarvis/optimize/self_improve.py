"""A closed self-improvement loop: it finds its own work, proves it, and adopts
the small safe wins by itself - while large or risky changes wait for a yes.

This is what turns the Option-B harness (`experiment.py`) from a tool you point
at a function into a system that points itself. The operator asked for
continuous self-improvement without a prompt per change: small, provably-safe
optimizations should apply themselves; anything large should still need
permission. That governance is the whole design, and it rests on four hard
boundaries, because "an AI that rewrites itself unattended" is exactly the
shape of thing that goes wrong quietly.

**Boundary 1 - the search space is declared, not invented.** Candidates are not
free-form code an LLM dreamed up. They are a fixed library of *proven-equivalent
transforms* (memoization, fast-reject, ...) applied to *registered targets*
whose owner supplied the ingredients each transform needs. A human decides
which functions may be optimized and how; the machine only searches and
validates inside that box. This is the same lever AlphaEvolve-style systems
pull to stay safe - bound the space - taken to the point where no model is
needed at all, so the loop runs on a machine with no LLM.

**Boundary 2 - adoption is a reversible runtime swap, never a disk edit.** A
win installs a new implementation into an in-memory registry and returns an
undo token. Nothing here writes source, and every swap can be reverted in one
call. An autonomous system that edits its own files and re-executes them is a
footgun; an autonomous system that flips a reversible pointer between two tested
functions is a feature.

**Boundary 3 - correctness is never the thing being optimized.** Every
candidate passes the equivalence oracle and (for autonomy) a green test gate
before it can win. Latency is the gradient; correctness is a floor the loop
cannot lower. The worst a bad candidate can do is be rejected and logged.

**Boundary 4 - autonomy is off until the operator turns it on, once, and never
reaches a protected capability.** `autonomous_enabled` defaults False - even
eligible wins queue as proposals until the master switch is set. And a target
tagged with anything the project already guards (send_message, place_call,
money, file deletion, security) can never auto-adopt, whatever the numbers say.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .experiment import (
    Experiment,
    ExperimentConfig,
    ExperimentResult,
    Ledger,
    Measure,
    Outcome,
    TestGate,
    TestRunner,
    _wall_clock,
    slowest_span,
)

logger = logging.getLogger("jarvis.optimize.self_improve")

#: Capabilities a change may never auto-adopt near, whatever the measurement
#: says. Mirrors the project's always-confirm / hard-deny posture: the whole
#: reason those lists exist is that a fast wrong send or a fast wrong call is
#: worse than a slow right one. Autonomy does not get to reopen that.
SACRED_CAPABILITIES: frozenset = frozenset(
    {
        "send_message",
        "place_call",
        "financial_transaction",
        "file_delete",
        "security_settings",
        "external_account",
        "power",
    }
)

#: Autonomy demands a bigger, surer win than a human-reviewed one, because no
#: one is looking. A change a person would wave through at 5% needs 15% and
#: near-certainty to apply itself.
AUTONOMOUS_MIN_GAIN = 0.15
AUTONOMOUS_MIN_CONFIDENCE = 0.99
AUTONOMOUS_MIN_CASES = 8


# ---------------------------------------------------------------------------
# the reversible implementation registry
# ---------------------------------------------------------------------------


@dataclass
class Swap:
    """One installed change, holding what it replaced so it can be undone."""

    name: str
    previous: Callable[[Any], Any]
    installed: Callable[[Any], Any]
    reverted: bool = False


class ImplementationRegistry:
    """Holds the live implementation of each registered target.

    Real call sites call through `dispatch(name)`, so swapping an entry changes
    behaviour everywhere at once, and reverting a swap undoes it everywhere at
    once. The registry is the seam that makes adoption reversible; without it,
    "adopt" would have to mean "edit the caller", which is the disk edit this
    module refuses to do.
    """

    def __init__(self) -> None:
        self._impls: Dict[str, Callable[[Any], Any]] = {}

    def register(self, name: str, impl: Callable[[Any], Any]) -> None:
        self._impls[name] = impl

    def get(self, name: str) -> Callable[[Any], Any]:
        return self._impls[name]

    def dispatch(self, name: str) -> Callable[[Any], Any]:
        """The current implementation, resolved at call time. Call sites use this."""
        return lambda case: self._impls[name](case)

    def install(self, name: str, impl: Callable[[Any], Any]) -> Swap:
        previous = self._impls[name]
        self._impls[name] = impl
        return Swap(name=name, previous=previous, installed=impl)

    def revert(self, swap: Swap) -> bool:
        """Undo one swap, but only if it is still the installed one.

        Refuses to revert a swap that a later swap has already superseded -
        blindly restoring `previous` would silently resurrect a two-versions-old
        implementation, which is a worse surprise than doing nothing.
        """
        if swap.reverted:
            return False
        if self._impls.get(swap.name) is not swap.installed:
            logger.debug("refusing to revert %s: no longer the live impl", swap.name)
            return False
        self._impls[swap.name] = swap.previous
        swap.reverted = True
        return True


# ---------------------------------------------------------------------------
# targets and transforms
# ---------------------------------------------------------------------------


@dataclass
class OptimizationTarget:
    """A function the loop is allowed to optimize, and everything it needs to.

    The owner of a target declares the *space*: which transforms may touch it
    (by supplying their ingredients), what counts as equivalent, what inputs are
    realistic, whether it is pure, which capabilities it sits near, and whether
    it may adopt autonomously at all. The loop searches only what is declared.
    """

    name: str
    registry: ImplementationRegistry
    #: Realistic inputs. The equivalence oracle and the timing both use these,
    #: so they must look like production, not like a microbenchmark.
    cases: Callable[[], Sequence[Any]]
    #: How outputs are compared. Defaults to ==; floats/unordered need their own.
    equivalent: Optional[Callable[[Any, Any], bool]] = None
    #: True only if the function has no side effects and depends on nothing but
    #: its argument. Gates the memoization transform - caching an impure function
    #: is a correctness bug the oracle might not catch on a small sample.
    pure: bool = False
    hashable_args: bool = False
    #: Ingredients for `FastReject`: a cheap predicate that is *certain* the
    #: result is `negative_result`, used to skip the expensive path.
    reject_predicate: Optional[Callable[[Any], bool]] = None
    negative_result: Any = None
    #: Capabilities this target sits near. Any overlap with SACRED_CAPABILITIES
    #: bars autonomy permanently.
    capability_tags: frozenset = frozenset()
    #: Whether the owner opted this target into autonomous adoption at all.
    autonomous: bool = False
    #: pytest node-ids covering this target. Required for autonomy - a change
    #: with no test gate never auto-adopts.
    test_selection: Tuple[str, ...] = ()
    #: Higher runs first when telemetry cannot rank. Lets an owner say "this one
    #: matters" without waiting for it to show up hot.
    priority: float = 0.0

    def current(self) -> Callable[[Any], Any]:
        return self.registry.get(self.name)


class TransformRisk(str, Enum):
    """How much a transform can surprise you. Governs whether it may auto-adopt."""

    #: Wraps the function without changing its logic - a cache in front, a cheap
    #: skip before. Reversible and local. Eligible for autonomy.
    PURE_WRAP = "pure_wrap"
    #: Reorders or rewrites the logic itself. Real, but never autonomous - a
    #: human looks at a structural change.
    STRUCTURAL = "structural"


class Transform(ABC):
    """A model-free way to derive a candidate from a target. Verified, not trusted.

    A transform *intends* to produce an equivalent-but-faster implementation.
    It is never believed: the harness checks equivalence on real cases and
    significance on real timings before anything it builds can win.
    """

    name: str = ""
    risk: TransformRisk = TransformRisk.STRUCTURAL

    @abstractmethod
    def applies_to(self, target: OptimizationTarget) -> bool:
        """Whether this target supplied what the transform needs to be safe."""

    @abstractmethod
    def build(self, target: OptimizationTarget) -> Callable[[Any], Any]:
        """Produce the candidate implementation."""


class Memoize(Transform):
    """Cache results by argument. A win when cases repeat; safe only when pure."""

    name = "memoize"
    risk = TransformRisk.PURE_WRAP

    def applies_to(self, target: OptimizationTarget) -> bool:
        return target.pure and target.hashable_args

    def build(self, target: OptimizationTarget) -> Callable[[Any], Any]:
        impl = target.current()
        cache: Dict[Any, Any] = {}

        def memoized(case: Any) -> Any:
            try:
                if case in cache:
                    return cache[case]
            except TypeError:
                return impl(case)  # an unhashable case bypasses the cache entirely
            result = impl(case)
            try:
                cache[case] = result
            except TypeError:
                pass
            return result

        return memoized


class FastReject(Transform):
    """Skip the expensive path when a cheap predicate is certain of the answer."""

    name = "fast_reject"
    risk = TransformRisk.PURE_WRAP

    def applies_to(self, target: OptimizationTarget) -> bool:
        return target.reject_predicate is not None

    def build(self, target: OptimizationTarget) -> Callable[[Any], Any]:
        impl = target.current()
        predicate = target.reject_predicate
        negative = target.negative_result

        def fast(case: Any) -> Any:
            if predicate(case):
                return negative
            return impl(case)

        return fast


#: The library. Adding a transform is a deliberate, reviewed act - it widens the
#: space every autonomous loop may search, so it is not something the loop does
#: to itself.
DEFAULT_TRANSFORMS: Tuple[Transform, ...] = (FastReject(), Memoize())


# ---------------------------------------------------------------------------
# the autonomy governor - small self-applies, large asks
# ---------------------------------------------------------------------------


class AutonomyDecision(str, Enum):
    AUTO_ADOPT = "auto_adopt"      # small, pure, verified, tested, high-confidence
    PROPOSE = "propose"            # a real win, but a person must approve it
    REFUSE = "refuse"              # not a win at all; nothing to adopt


@dataclass(frozen=True)
class Governance:
    decision: AutonomyDecision
    reason: str


class Governor:
    """Decides whether a winning candidate may apply itself.

    The rule is conservative by construction: AUTO_ADOPT requires *every* safety
    condition; the absence of any one downgrades to PROPOSE. There is no path
    where uncertainty resolves toward acting. That asymmetry is the point - the
    cost of a wrongly-queued win is a review; the cost of a wrongly-adopted one
    is a silent regression in a running assistant.
    """

    def __init__(
        self,
        *,
        min_gain: float = AUTONOMOUS_MIN_GAIN,
        min_confidence: float = AUTONOMOUS_MIN_CONFIDENCE,
        min_cases: int = AUTONOMOUS_MIN_CASES,
        sacred: frozenset = SACRED_CAPABILITIES,
    ) -> None:
        self.min_gain = min_gain
        self.min_confidence = min_confidence
        self.min_cases = min_cases
        self.sacred = sacred

    def decide(
        self, target: OptimizationTarget, transform: Transform, result: ExperimentResult
    ) -> Governance:
        if result.outcome is not Outcome.ADOPT:
            return Governance(AutonomyDecision.REFUSE, f"not a win: {result.outcome.value}")

        # Protected capabilities are never autonomous - this is checked first so
        # nothing below can talk its way past it.
        touching = target.capability_tags & self.sacred
        if touching:
            return Governance(
                AutonomyDecision.PROPOSE,
                f"sits near protected capability {sorted(touching)}; approval required",
            )
        if not target.autonomous:
            return Governance(
                AutonomyDecision.PROPOSE, "target is not opted into autonomy"
            )
        if transform.risk is not TransformRisk.PURE_WRAP:
            return Governance(
                AutonomyDecision.PROPOSE,
                f"{transform.name} is a structural change; a person reviews those",
            )
        if result.equivalent is not True:
            return Governance(
                AutonomyDecision.PROPOSE,
                "equivalence was not verified; will not auto-adopt on an unchecked oracle",
            )
        if result.cases_checked < self.min_cases:
            return Governance(
                AutonomyDecision.PROPOSE,
                f"only {result.cases_checked} cases verified, under {self.min_cases}",
            )
        if result.tests_green is not True:
            return Governance(
                AutonomyDecision.PROPOSE, "no green test gate; autonomy requires one"
            )
        sig = result.significance
        if sig is None or sig.point_gain < self.min_gain or sig.confidence < self.min_confidence:
            gain = sig.point_gain if sig else 0.0
            return Governance(
                AutonomyDecision.PROPOSE,
                f"gain {gain:+.1%} at confidence {sig.confidence:.1%} is under the "
                f"autonomous bar ({self.min_gain:.0%} at {self.min_confidence:.0%})",
            )
        return Governance(
            AutonomyDecision.AUTO_ADOPT,
            f"pure, {result.cases_checked} cases verified, suite green, "
            f"{sig.point_gain:+.1%} at {sig.confidence:.1%} confidence",
        )


# ---------------------------------------------------------------------------
# the retriever - the loop's "self-prompting": it picks its own next task
# ---------------------------------------------------------------------------


class Retriever:
    """Chooses the next (target, transform) to try - the loop's own objective.

    This is the piece that replaces a human prompt per change. It ranks targets
    by live telemetry when a tracker is attached (the actually-hottest span
    first) and by declared priority otherwise, then offers the first applicable
    transform not already tried on that target. A tried pair is never re-offered
    within a run, so the loop makes progress instead of re-litigating a settled
    question.
    """

    def __init__(
        self,
        targets: Sequence[OptimizationTarget],
        transforms: Sequence[Transform] = DEFAULT_TRANSFORMS,
        *,
        tracker: Any = None,
    ) -> None:
        self.targets = list(targets)
        self.transforms = list(transforms)
        self.tracker = tracker
        self._tried: Set[Tuple[str, str]] = set()

    def _rank(self) -> List[OptimizationTarget]:
        hotness: Dict[str, float] = {}
        if self.tracker is not None:
            try:
                summary = self.tracker.summary()
                for name, stats in summary.items():
                    hotness[name] = float(stats.get("p50", 0.0))
            except Exception:  # pragma: no cover - defensive
                hotness = {}
        return sorted(
            self.targets,
            key=lambda t: (hotness.get(t.name, 0.0), t.priority),
            reverse=True,
        )

    def next(self) -> Optional[Tuple[OptimizationTarget, Transform]]:
        for target in self._rank():
            for transform in self.transforms:
                pair = (target.name, transform.name)
                if pair in self._tried:
                    continue
                if not transform.applies_to(target):
                    self._tried.add(pair)  # inapplicable is settled, not retried
                    continue
                self._tried.add(pair)
                return target, transform
        return None

    def reset(self) -> None:
        self._tried.clear()


# ---------------------------------------------------------------------------
# proposals and adoptions
# ---------------------------------------------------------------------------


@dataclass
class Proposal:
    """A real win awaiting a human yes. Carries everything needed to apply it."""

    target: OptimizationTarget
    transform: Transform
    candidate: Callable[[Any], Any]
    result: ExperimentResult
    reason: str

    def describe(self) -> str:
        return (
            f"{self.target.name} via {self.transform.name}: "
            f"{self.result.speak()} - {self.reason}"
        )


@dataclass
class Adoption:
    """An applied change and the token that undoes it."""

    target: OptimizationTarget
    transform: Transform
    result: ExperimentResult
    swap: Swap
    autonomous: bool

    def revert(self) -> bool:
        return self.target.registry.revert(self.swap)


@dataclass
class Step:
    """One iteration of the loop, for the record and the report."""

    target: str
    transform: str
    outcome: Outcome
    decision: AutonomyDecision
    reason: str


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------


@dataclass
class LoopConfig:
    #: The master switch. False means even eligible wins queue as proposals -
    #: the operator flips this on once to grant standing permission for small
    #: changes, and it is off by default so nothing self-applies unasked.
    autonomous_enabled: bool = False
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)


class SelfImprovementLoop:
    """Finds its own work, proves it, and adopts the small safe wins itself."""

    def __init__(
        self,
        retriever: Retriever,
        *,
        registry: Optional[ImplementationRegistry] = None,
        governor: Optional[Governor] = None,
        ledger: Optional[Ledger] = None,
        config: Optional[LoopConfig] = None,
        measure: Measure = _wall_clock,
        test_runner: Optional[TestRunner] = None,
    ) -> None:
        self.retriever = retriever
        self.governor = governor or Governor()
        self.ledger = ledger or Ledger()
        self.config = config or LoopConfig()
        self.measure = measure
        self.test_runner = test_runner
        #: A hard stop. Set it and every `step` returns None until it is cleared -
        #: the equivalent of the project's EmergencyStop for this loop.
        self.paused = False
        self.adoptions: List[Adoption] = []
        self.pending: List[Proposal] = []
        self.steps: List[Step] = []

    def step(self) -> Optional[Step]:
        """One retrieve -> prove -> govern -> apply-or-queue iteration."""
        if self.paused:
            return None
        pick = self.retriever.next()
        if pick is None:
            return None
        target, transform = pick

        candidate = transform.build(target)
        gate = None
        if target.test_selection and self.test_runner is not None:
            gate = TestGate(selection=target.test_selection, runner=self.test_runner)

        result = Experiment(
            f"{target.name}::{transform.name}",
            target.current(),
            candidate,
            cases=target.cases(),
            config=self.config.experiment,
            equivalent=target.equivalent,
            test_gate=gate,
            measure=self.measure,
        ).run()
        self.ledger.record(result)

        governance = self.governor.decide(target, transform, result)
        decision = governance.decision

        if decision is AutonomyDecision.AUTO_ADOPT and not self.config.autonomous_enabled:
            # Eligible, but the master switch is off. Downgrade to a proposal
            # rather than acting - "small changes are autonomous" is a standing
            # permission the operator grants, not a default they must disable.
            decision = AutonomyDecision.PROPOSE
            governance = Governance(
                decision, governance.reason + " (autonomy disabled; queued instead)"
            )

        if decision is AutonomyDecision.AUTO_ADOPT:
            swap = target.registry.install(target.name, candidate)
            self.adoptions.append(
                Adoption(target, transform, result, swap, autonomous=True)
            )
            logger.info("auto-adopted %s via %s: %s",
                        target.name, transform.name, governance.reason)
        elif decision is AutonomyDecision.PROPOSE:
            self.pending.append(
                Proposal(target, transform, candidate, result, governance.reason)
            )

        step = Step(target.name, transform.name, result.outcome, decision, governance.reason)
        self.steps.append(step)
        return step

    def run(self, max_steps: int = 64) -> List[Step]:
        """Run until the retriever is exhausted or the budget is spent."""
        taken: List[Step] = []
        for _ in range(max_steps):
            step = self.step()
            if step is None:
                break
            taken.append(step)
        return taken

    # ---- the human half ----------------------------------------------------

    def approve(self, proposal: Proposal) -> Adoption:
        """Apply a queued proposal. This is the 'permission' half of the design."""
        if proposal in self.pending:
            self.pending.remove(proposal)
        swap = proposal.target.registry.install(proposal.target.name, proposal.candidate)
        adoption = Adoption(
            proposal.target, proposal.transform, proposal.result, swap, autonomous=False
        )
        self.adoptions.append(adoption)
        logger.info("approved %s via %s", proposal.target.name, proposal.transform.name)
        return adoption

    def reject(self, proposal: Proposal) -> None:
        if proposal in self.pending:
            self.pending.remove(proposal)

    def revert_all(self) -> int:
        """Undo every adoption this loop made. The panic button."""
        reverted = 0
        for adoption in reversed(self.adoptions):
            if adoption.revert():
                reverted += 1
        return reverted

    def report(self) -> Dict[str, Any]:
        return {
            "steps": len(self.steps),
            "auto_adopted": sum(1 for a in self.adoptions if a.autonomous),
            "approved": sum(1 for a in self.adoptions if not a.autonomous),
            "pending": len(self.pending),
            "autonomy_enabled": self.config.autonomous_enabled,
            "paused": self.paused,
            "ledger": self.ledger.summary(),
            "proposals": [p.describe() for p in self.pending],
        }
