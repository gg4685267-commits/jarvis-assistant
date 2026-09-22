"""The scorer has to be trustworthy before its number means anything.

Most of these tests build a synthetic project tree rather than measuring the
real repository, because a test that asserts against the live tree fails the
moment someone fixes the thing it was asserting was broken. The few that do
touch the real tree assert only invariants that must hold at every score.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from jarvis.selfaudit import (
    Autonomy,
    Cost,
    Criterion,
    Gap,
    LoopSettings,
    Measurement,
    ScoreCard,
    Scorer,
    SelfUpgradeLoop,
    default_criteria,
    plan,
    projected,
    rank,
    reachable_unattended,
)
from jarvis.selfaudit import criteria as crit
from jarvis.selfaudit.loop import UNTOUCHABLE, remedy_scaffold_evals, remedy_write_ci
from jarvis.selfaudit.scorer import Result


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _criterion(cid="X1", weight=1.0, score=1.0, known=True,
               autonomy=Autonomy.OBSERVE, level=1, action=None):
    return Criterion(
        id=cid,
        level=level,
        name=f"criterion {cid}",
        weight=weight,
        cost=Cost.FAST,
        autonomy=autonomy,
        probe=lambda root: Measurement(score, "synthetic", known=known),
        remedy="do the thing",
        remedy_action=action,
    )


# ---------------------------------------------------------------------------
# Measurement / scoring arithmetic
# ---------------------------------------------------------------------------


def test_a_perfect_system_scores_the_full_scale(tmp_path):
    card = Scorer(root=tmp_path, criteria=[_criterion(score=1.0)]).run()
    assert card.score == 20.0
    assert card.perfect
    assert not card.below_target


def test_a_wholly_unimplemented_system_scores_zero(tmp_path):
    card = Scorer(root=tmp_path, criteria=[_criterion(score=0.0)]).run()
    assert card.score == 0.0
    assert card.below_target


def test_weights_decide_the_score_not_the_criterion_count(tmp_path):
    """One 9-point pass beats three 1-point failures."""
    card = Scorer(
        root=tmp_path,
        criteria=[
            _criterion("A", weight=9.0, score=1.0),
            _criterion("B", weight=1.0, score=0.0),
            _criterion("C", weight=1.0, score=0.0),
            _criterion("D", weight=1.0, score=0.0),
        ],
    ).run()
    assert card.score == pytest.approx(15.0)


def test_unknown_leaves_the_denominator_rather_than_scoring_zero(tmp_path):
    """The whole point: an unrunnable probe must not understate the system."""
    card = Scorer(
        root=tmp_path,
        criteria=[
            _criterion("A", weight=1.0, score=1.0),
            _criterion("B", weight=99.0, score=0.0, known=False),
        ],
    ).run()
    assert card.score == 20.0, "an unmeasurable criterion must not be a failure"
    assert card.possible == pytest.approx(1.0)
    assert [r.id for r in card.unknown] == ["B"]


def test_partial_credit_is_proportional(tmp_path):
    card = Scorer(root=tmp_path, criteria=[_criterion(score=0.25)]).run()
    assert card.score == 5.0


def test_a_probe_that_raises_becomes_unknown_not_a_crash(tmp_path):
    def explode(root):
        raise RuntimeError("boom")

    c = _criterion()
    c = Criterion(**{**c.__dict__, "probe": explode})
    card = Scorer(root=tmp_path, criteria=[c]).run()
    assert len(card.results) == 1
    assert not card.results[0].measurement.known
    assert "RuntimeError" in card.results[0].measurement.evidence


def test_scoring_is_reproducible_over_an_unchanged_tree(tmp_path):
    scorer = Scorer(root=tmp_path)
    a = scorer.run(max_cost=Cost.FAST)
    b = scorer.run(max_cost=Cost.FAST)
    assert a.score == b.score
    assert [r.id for r in a.failing] == [r.id for r in b.failing]


def test_expensive_probes_are_skipped_and_reported_not_silently_passed(tmp_path):
    card = Scorer(root=tmp_path).run(max_cost=Cost.FAST)
    skipped = {c.id for c in card.skipped}
    assert "C04" in skipped, "the suite probe is SLOW and must be opt-in"
    assert "C04" not in {r.id for r in card.results}


# ---------------------------------------------------------------------------
# levels
# ---------------------------------------------------------------------------


def test_level_breakdown_sums_to_the_whole(tmp_path):
    card = Scorer(
        root=tmp_path,
        criteria=[
            _criterion("A", weight=2.0, score=1.0, level=1),
            _criterion("B", weight=2.0, score=0.0, level=2),
        ],
    ).run()
    levels = card.by_level()
    assert set(levels) == {1, 2}
    assert sum(s["earned"] for s in levels.values()) == pytest.approx(card.earned)
    assert levels[1]["score"] == 100.0
    assert levels[2]["score"] == 0.0


# ---------------------------------------------------------------------------
# gaps and ranking
# ---------------------------------------------------------------------------


def test_satisfied_criteria_produce_no_gap(tmp_path):
    card = Scorer(root=tmp_path, criteria=[_criterion(score=1.0)]).run()
    assert rank(card) == []


def test_unknown_criteria_produce_no_gap(tmp_path):
    """You cannot be asked to fix what could not be measured."""
    card = Scorer(root=tmp_path, criteria=[_criterion(score=0.0, known=False)]).run()
    assert rank(card) == []


def test_ranking_prefers_leverage_over_raw_points(tmp_path):
    """A cheap 2-pointer must outrank an expensive 4-pointer."""
    from jarvis.selfaudit.gaps import Effort, _EFFORT

    _EFFORT["CHEAP"] = Effort.XS
    _EFFORT["PRICEY"] = Effort.L
    try:
        card = Scorer(
            root=tmp_path,
            criteria=[
                _criterion("PRICEY", weight=4.0, score=0.0),
                _criterion("CHEAP", weight=2.0, score=0.0),
            ],
        ).run()
        assert [g.id for g in rank(card)][0] == "CHEAP"
    finally:
        _EFFORT.pop("CHEAP", None)
        _EFFORT.pop("PRICEY", None)


def test_projection_predicts_the_score_after_closing_gaps(tmp_path):
    card = Scorer(
        root=tmp_path,
        criteria=[
            _criterion("A", weight=1.0, score=1.0),
            _criterion("B", weight=1.0, score=0.0),
        ],
    ).run()
    assert card.score == 10.0
    assert projected(card, rank(card)) == 20.0
    assert projected(card, []) == 10.0


def test_plan_splits_by_who_may_act(tmp_path):
    card = Scorer(
        root=tmp_path,
        criteria=[
            _criterion("AUTO", score=0.0, autonomy=Autonomy.ADDITIVE, action="write_ci"),
            _criterion("SRC", score=0.0, autonomy=Autonomy.MUTATING),
            _criterion("HUMAN", score=0.0, autonomy=Autonomy.OBSERVE),
        ],
    ).run()
    buckets = plan(card)
    assert [g.id for g in buckets["automatic"]] == ["AUTO"]
    assert [g.id for g in buckets["proposals"]] == ["SRC"]
    assert [g.id for g in buckets["manual"]] == ["HUMAN"]


def test_additive_without_a_known_remedy_is_not_automatable(tmp_path):
    """Classification alone is not authority; there must be something to run."""
    card = Scorer(
        root=tmp_path,
        criteria=[_criterion("A", score=0.0, autonomy=Autonomy.ADDITIVE, action=None)],
    ).run()
    assert plan(card)["automatic"] == []


# ---------------------------------------------------------------------------
# the loop's authority model - the safety argument
# ---------------------------------------------------------------------------


def test_nothing_is_applied_while_the_master_switch_is_off(tmp_path):
    c = _criterion("C22", score=0.0, autonomy=Autonomy.ADDITIVE, action="write_ci")
    loop = SelfUpgradeLoop(
        root=tmp_path,
        settings=LoopSettings(autonomous_enabled=False, require_green=False),
        scorer=Scorer(root=tmp_path, criteria=[c]),
    )
    cycle = loop.run()
    assert cycle.applied == []
    assert any("master switch is off" in p.reason for p in cycle.proposals)


def test_mutating_gaps_are_never_applied_even_when_armed(tmp_path):
    c = _criterion("M", score=0.0, autonomy=Autonomy.MUTATING, action="write_ci")
    loop = SelfUpgradeLoop(
        root=tmp_path,
        settings=LoopSettings(autonomous_enabled=True, require_green=False),
        scorer=Scorer(root=tmp_path, criteria=[c]),
    )
    cycle = loop.run()
    assert cycle.applied == []
    assert any("edit existing source" in p.reason for p in cycle.proposals)


def test_sacred_gaps_are_never_applied_even_when_armed(tmp_path):
    c = _criterion("S", score=0.0, autonomy=Autonomy.SACRED, action="write_ci")
    loop = SelfUpgradeLoop(
        root=tmp_path,
        settings=LoopSettings(autonomous_enabled=True, require_green=False),
        scorer=Scorer(root=tmp_path, criteria=[c]),
    )
    cycle = loop.run()
    assert cycle.applied == []
    assert any("protected capability" in p.reason for p in cycle.proposals)


@pytest.mark.parametrize("word", sorted(UNTOUCHABLE))
def test_a_gap_naming_a_protected_capability_is_refused(tmp_path, word):
    """Even mislabelled as ADDITIVE, the name alone is enough to refuse."""
    c = Criterion(
        id="X", level=1, name=f"automate {word} handling", weight=1.0,
        cost=Cost.FAST, autonomy=Autonomy.ADDITIVE,
        probe=lambda root: Measurement.failed("synthetic"),
        remedy="r", remedy_action="write_ci",
    )
    loop = SelfUpgradeLoop(
        root=tmp_path,
        settings=LoopSettings(autonomous_enabled=True, require_green=False),
        scorer=Scorer(root=tmp_path, criteria=[c]),
    )
    cycle = loop.run()
    assert cycle.applied == []


def test_a_red_suite_blocks_every_application(tmp_path, monkeypatch):
    """Correctness is a floor, not something a score may trade away."""
    monkeypatch.setattr(
        crit, "probe_tests_green", lambda root: Measurement.failed("suite is RED")
    )
    c = _criterion("C22", score=0.0, autonomy=Autonomy.ADDITIVE, action="write_ci")
    loop = SelfUpgradeLoop(
        root=tmp_path,
        settings=LoopSettings(autonomous_enabled=True, require_green=True),
        scorer=Scorer(root=tmp_path, criteria=[c]),
    )
    cycle = loop.run()
    assert cycle.applied == []
    assert any("not green" in n for n in cycle.notes)


def test_max_actions_caps_one_run(tmp_path):
    cs = [
        _criterion("C08", score=0.0, autonomy=Autonomy.ADDITIVE, action="write_backup"),
        _criterion("C22", score=0.0, autonomy=Autonomy.ADDITIVE, action="write_ci"),
        _criterion("C19", score=0.0, autonomy=Autonomy.ADDITIVE, action="scaffold_evals"),
    ]
    loop = SelfUpgradeLoop(
        root=tmp_path,
        settings=LoopSettings(
            autonomous_enabled=True, require_green=False, max_actions=1
        ),
        scorer=Scorer(root=tmp_path, criteria=cs),
    )
    cycle = loop.run()
    assert len(cycle.applied) == 1
    assert any("deferred" in n for n in cycle.notes)


def test_the_loop_reports_the_ceiling_it_cannot_pass_alone(tmp_path):
    """The honesty requirement: say when the goal needs a human."""
    cs = [
        _criterion("AUTO", weight=1.0, score=0.0,
                   autonomy=Autonomy.ADDITIVE, action="write_ci"),
        _criterion("HUMAN", weight=9.0, score=0.0, autonomy=Autonomy.OBSERVE),
    ]
    card = Scorer(root=tmp_path, criteria=cs).run()
    assert reachable_unattended(card) == pytest.approx(2.0)
    loop = SelfUpgradeLoop(
        root=tmp_path,
        settings=LoopSettings(autonomous_enabled=True, require_green=False),
        scorer=Scorer(root=tmp_path, criteria=cs),
    )
    cycle = loop.run()
    assert cycle.blocked_by_human and cycle.blocked_by_human[0].id == "HUMAN"
    assert any("ceiling" in n for n in cycle.notes)


def test_an_at_target_system_triggers_nothing(tmp_path):
    loop = SelfUpgradeLoop(
        root=tmp_path,
        settings=LoopSettings(autonomous_enabled=True, require_green=False),
        scorer=Scorer(root=tmp_path, criteria=[_criterion(score=1.0)]),
    )
    cycle = loop.run()
    assert cycle.applied == []
    assert any("nothing triggered" in n for n in cycle.notes)


def test_until_target_stops_instead_of_spinning(tmp_path):
    """A loop that cannot improve must stop, not grind."""
    loop = SelfUpgradeLoop(
        root=tmp_path,
        settings=LoopSettings(autonomous_enabled=True, require_green=False),
        scorer=Scorer(
            root=tmp_path,
            criteria=[_criterion("HUMAN", score=0.0, autonomy=Autonomy.OBSERVE)],
        ),
    )
    cycles = loop.until_target(max_cycles=5)
    assert len(cycles) == 1, "no applicable work must end the loop immediately"


# ---------------------------------------------------------------------------
# remedies - additive only, sandboxed to the project
# ---------------------------------------------------------------------------


def test_write_ci_creates_a_workflow_that_runs_the_suite(tmp_path):
    applied = remedy_write_ci(tmp_path)
    wf = tmp_path / ".github" / "workflows" / "tests.yml"
    assert wf.exists()
    body = wf.read_text(encoding="utf-8")
    assert "pytest tests" in body
    assert "PYTHONPATH: src" in body
    assert applied.created == [str(wf.relative_to(tmp_path))]


def test_write_ci_never_overwrites_an_existing_workflow(tmp_path):
    wf = tmp_path / ".github" / "workflows" / "tests.yml"
    wf.parent.mkdir(parents=True)
    wf.write_text("mine", encoding="utf-8")
    applied = remedy_write_ci(tmp_path)
    assert wf.read_text(encoding="utf-8") == "mine"
    assert applied.created == []


def test_scaffold_evals_writes_parsable_jsonl(tmp_path):
    remedy_scaffold_evals(tmp_path)
    for name in ("plans.jsonl", "recalls.jsonl"):
        path = tmp_path / "evals" / name
        assert path.exists()
        rows = [
            json.loads(ln)
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert rows, f"{name} must not be empty"
        assert all("id" in r and "why" in r for r in rows)


def test_remedies_refuse_to_write_outside_the_project(tmp_path):
    from jarvis.selfaudit.loop import _guard

    with pytest.raises(ValueError):
        _guard(tmp_path, tmp_path.parent / "elsewhere.txt")


def test_no_remedy_edits_an_existing_source_file(tmp_path):
    """The boundary, asserted rather than documented."""
    src = tmp_path / "src" / "jarvis"
    src.mkdir(parents=True)
    victim = src / "existing.py"
    victim.write_text("ORIGINAL", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.db").write_bytes(b"payload")

    from jarvis.selfaudit.loop import REMEDIES

    for action, fn in REMEDIES.items():
        fn(tmp_path)
        assert victim.read_text(encoding="utf-8") == "ORIGINAL", (
            f"remedy {action} modified existing source"
        )


def test_backup_copies_the_gitignored_trees(tmp_path):
    from jarvis.selfaudit.loop import remedy_write_backup

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "memory.db").write_bytes(b"x" * 64)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "audit.log").write_text("{}", encoding="utf-8")

    applied = remedy_write_backup(tmp_path)
    marker = tmp_path / ".selfaudit" / "last_backup.json"
    assert marker.exists()
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload["bytes"] > 0
    assert "memory.db" in applied.detail or applied.detail


def test_backup_probe_flips_once_a_backup_exists(tmp_path):
    assert crit.probe_backup_exists(tmp_path).score == 0.0
    marker = tmp_path / ".selfaudit" / "last_backup.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(
        json.dumps({"at": time.time(), "offsite": True, "path": "D:/backups"}),
        encoding="utf-8",
    )
    assert crit.probe_backup_exists(tmp_path).score == 1.0


def test_a_same_disk_snapshot_is_only_partial_credit(tmp_path):
    """The score must not go green on a copy that dies with the drive."""
    marker = tmp_path / ".selfaudit" / "last_backup.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(
        json.dumps({"at": time.time(), "offsite": False}), encoding="utf-8"
    )
    m = crit.probe_backup_exists(tmp_path)
    assert 0.0 < m.score < 1.0
    assert "same disk" in m.evidence


def test_a_backup_to_an_external_destination_is_marked_offsite(tmp_path):
    from jarvis.selfaudit.loop import remedy_write_backup

    project = tmp_path / "proj"
    (project / "data").mkdir(parents=True)
    (project / "data" / "m.db").write_bytes(b"x" * 16)
    elsewhere = tmp_path / "external"

    remedy_write_backup(project, destination=elsewhere)
    payload = json.loads(
        (project / ".selfaudit" / "last_backup.json").read_text(encoding="utf-8")
    )
    assert payload["offsite"] is True
    assert crit.probe_backup_exists(project).score == 1.0


def test_a_stale_backup_is_only_partial_credit(tmp_path):
    marker = tmp_path / ".selfaudit" / "last_backup.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(
        json.dumps({"at": time.time() - 40 * 86400}), encoding="utf-8"
    )
    m = crit.probe_backup_exists(tmp_path)
    assert 0.0 < m.score < 1.0


# ---------------------------------------------------------------------------
# individual probes against synthetic trees
# ---------------------------------------------------------------------------


def test_pinning_probe_scores_the_proportion_pinned(tmp_path):
    (tmp_path / "requirements.txt").write_text(
        "# comment\nalpha==1.0\nbeta>=2\n", encoding="utf-8"
    )
    assert crit.probe_deps_pinned(tmp_path).score == pytest.approx(0.5)


def test_empty_package_probe_finds_a_hollow_directory(tmp_path):
    pkg = tmp_path / "src" / "jarvis" / "ghost"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    m = crit.probe_no_empty_packages(tmp_path)
    assert m.score == 0.0 and "ghost" in m.evidence


def test_bare_except_probe_counts_only_bare_handlers(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text(
        "try:\n    pass\nexcept Exception:\n    pass\n", encoding="utf-8"
    )
    assert crit.probe_no_bare_except(tmp_path).score == 1.0
    (src / "b.py").write_text("try:\n    pass\nexcept:\n    pass\n", encoding="utf-8")
    assert crit.probe_no_bare_except(tmp_path).score == 0.0


def test_ci_probe_ignores_an_empty_workflows_directory(tmp_path):
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    assert crit.probe_ci_present(tmp_path).score == 0.0
    (tmp_path / ".github" / "workflows" / "t.yml").write_text("x", encoding="utf-8")
    assert crit.probe_ci_present(tmp_path).score == 1.0


def test_secret_probe_flags_a_key_literal(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "leak.py").write_text(
        'KEY = "sk-' + "a" * 32 + '"\n', encoding="utf-8"
    )
    assert crit.probe_no_secrets(tmp_path).score == 0.0


def test_ws_origin_probe_distinguishes_absent_from_unchecked(tmp_path):
    server = tmp_path / "src" / "jarvis" / "ui" / "server.py"
    server.parent.mkdir(parents=True)
    server.write_text("no sockets here", encoding="utf-8")
    assert not crit.probe_ws_origin_check(tmp_path).known
    server.write_text('@app.websocket("/ws")\ndef t(): ...', encoding="utf-8")
    assert crit.probe_ws_origin_check(tmp_path).score == 0.0
    server.write_text(
        '@app.websocket("/ws")\ndef t(sock):\n    origin = sock.headers.get("origin")',
        encoding="utf-8",
    )
    assert crit.probe_ws_origin_check(tmp_path).score == 1.0


def test_capability_probe_detects_presence_and_absence(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    probe = crit._capability_probe(r"\brerank", "reranking")
    (src / "a.py").write_text("nothing", encoding="utf-8")
    assert probe(tmp_path).score == 0.0
    (src / "a.py").write_text("def rerank(x): ...", encoding="utf-8")
    assert probe(tmp_path).score == 1.0


# ---------------------------------------------------------------------------
# history
# ---------------------------------------------------------------------------


def test_history_records_each_run_as_one_line(tmp_path):
    scorer = Scorer(root=tmp_path, criteria=[_criterion(score=0.5)])
    scorer.record(scorer.run())
    scorer.record(scorer.run())
    rows = scorer.history()
    assert len(rows) == 2
    assert all(r["score"] == 10.0 for r in rows)


def test_history_survives_a_corrupt_line(tmp_path):
    scorer = Scorer(root=tmp_path, criteria=[_criterion(score=1.0)])
    scorer.record(scorer.run())
    scorer.history_path().write_text("{not json\n", encoding="utf-8")
    assert scorer.history() == []


# ---------------------------------------------------------------------------
# the shipped criteria set
# ---------------------------------------------------------------------------


def test_shipped_criteria_have_unique_ids_and_sane_weights():
    cs = default_criteria()
    ids = [c.id for c in cs]
    assert len(ids) == len(set(ids)), "duplicate criterion id"
    assert all(c.weight > 0 for c in cs)
    assert all(1 <= c.level <= 10 for c in cs)


def test_every_shipped_level_is_represented():
    levels = {c.level for c in default_criteria()}
    assert levels == set(range(1, 11))


def test_every_additive_criterion_has_a_registered_remedy():
    from jarvis.selfaudit.loop import REMEDIES

    for c in default_criteria():
        if c.remedy_action:
            assert c.remedy_action in REMEDIES, (
                f"{c.id} names remedy '{c.remedy_action}' that does not exist"
            )


def test_no_shipped_criterion_grants_autonomy_over_source():
    """A regression guard on the safety argument itself."""
    for c in default_criteria():
        if c.remedy_action:
            assert c.autonomy is Autonomy.ADDITIVE, (
                f"{c.id} pairs an executable remedy with {c.autonomy}"
            )


def test_scoring_the_real_repository_produces_a_number_in_range():
    """An invariant that holds at every score, so it never needs updating."""
    card = Scorer().run(max_cost=Cost.FAST)
    assert 0.0 <= card.score <= 20.0
    assert card.results, "the real tree must yield measurements"
    assert card.possible > 0


def test_capability_probes_do_not_match_the_scorer_s_own_description():
    """The instrument must not measure itself.

    criteria.py names every capability it looks for, in remedy text and in the
    patterns themselves. Grepping all of src/ therefore finds "reranking" in
    the criterion that checks for reranking. C11 passed spuriously for exactly
    this reason until the exclusion was added.
    """
    probe = crit._capability_probe(r"\brerank|cross[_\- ]?encoder", "reranking")
    m = probe(Path(crit.PROJECT_ROOT))
    assert m.score == 0.0, (
        "reranking is not implemented; a pass here means the probe is reading "
        "its own remedy text"
    )


def test_the_self_package_is_excluded_from_capability_greps(tmp_path):
    src = tmp_path / "src" / "jarvis" / "selfaudit"
    src.mkdir(parents=True)
    (src / "criteria.py").write_text("# remedy: add reranking here", encoding="utf-8")
    assert crit._grep_count(tmp_path, r"\brerank") == 0

    other = tmp_path / "src" / "jarvis" / "memory"
    other.mkdir(parents=True)
    (other / "r.py").write_text("def rerank(x): ...", encoding="utf-8")
    assert crit._grep_count(tmp_path, r"\brerank") == 1
