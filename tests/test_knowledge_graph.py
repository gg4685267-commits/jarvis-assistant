"""The graph refuses to assert anything it cannot back with evidence."""

from __future__ import annotations

import pytest

from jarvis.graph import EntityType, KnowledgeGraph, Node, Relation
from jarvis.graph.knowledge import EvidenceRequired

USER = Node(EntityType.USER, "gautam")
JARVIS = Node(EntityType.PROJECT, "jarvis-assistant")
VSCODE = Node(EntityType.APPLICATION, "VS Code")
REPORT = Node(EntityType.FILE, "report.md")
MORNING = Node(EntityType.WORKFLOW, "morning-startup")


@pytest.fixture
def graph(tmp_path):
    g = KnowledgeGraph(db_path=str(tmp_path / "graph.db"))
    yield g
    g.close()


def test_an_edge_without_evidence_is_refused(graph):
    with pytest.raises(EvidenceRequired):
        graph.relate(USER, Relation.WORKS_ON, JARVIS, evidence="")
    assert graph.edges() == []


def test_relating_records_both_nodes_and_the_edge(graph):
    edge = graph.relate(USER, Relation.WORKS_ON, JARVIS, evidence="opened the repo")
    assert edge.source == USER and edge.target == JARVIS
    assert edge.observations == 1
    assert graph.summary() == {"nodes": 2, "edges": 1, "confident_edges": 0}


def test_repeated_observations_strengthen_rather_than_duplicate(graph):
    for day in range(4):
        graph.relate(JARVIS, Relation.USES, VSCODE, evidence=f"day {day}")
    edges = graph.edges(source=JARVIS)
    assert len(edges) == 1 and edges[0].observations == 4
    assert edges[0].confident is True


def test_a_single_observation_is_not_yet_a_fact(graph):
    graph.relate(JARVIS, Relation.USES, VSCODE, evidence="once")
    assert graph.edges()[0].confident is False
    assert graph.confident_edges() == []


def test_evidence_is_kept_but_bounded(graph):
    for i in range(15):
        graph.relate(JARVIS, Relation.USES, VSCODE, evidence=f"observation {i}")
    edge = graph.edges()[0]
    assert edge.observations == 15
    assert len(edge.evidence) <= 10  # the count is the signal, not the log


def test_queries_filter_by_source_relation_and_target(graph):
    graph.relate(USER, Relation.WORKS_ON, JARVIS, evidence="a")
    graph.relate(JARVIS, Relation.USES, VSCODE, evidence="b")
    graph.relate(JARVIS, Relation.PRODUCES, REPORT, evidence="c")

    assert len(graph.edges(source=JARVIS)) == 2
    assert len(graph.edges(relation=Relation.USES)) == 1
    assert len(graph.edges(target=REPORT)) == 1


def test_neighbours_look_both_ways(graph):
    graph.relate(USER, Relation.WORKS_ON, JARVIS, evidence="a")
    graph.relate(JARVIS, Relation.USES, VSCODE, evidence="b")
    names = {n.name for n in graph.neighbours(JARVIS)}
    assert names == {"gautam", "VS Code"}


def test_a_path_connects_entities_through_evidence(graph):
    graph.relate(USER, Relation.WORKS_ON, JARVIS, evidence="a")
    graph.relate(JARVIS, Relation.USES, VSCODE, evidence="b")

    path = graph.path(USER, VSCODE)

    assert [edge.relation for edge in path] == [Relation.WORKS_ON, Relation.USES]
    assert graph.path(VSCODE, USER) == []  # edges are directed


def test_a_path_that_does_not_exist_is_empty_not_invented(graph):
    graph.relate(USER, Relation.WORKS_ON, JARVIS, evidence="a")
    assert graph.path(USER, REPORT) == []


def test_workflow_triggers_are_first_class(graph):
    graph.relate(MORNING, Relation.TRIGGERS, VSCODE, evidence="ran on Monday")
    graph.relate(MORNING, Relation.TRIGGERS, VSCODE, evidence="ran on Tuesday")
    assert graph.confident_edges(relation=Relation.TRIGGERS)[0].target == VSCODE


def test_forgetting_removes_an_edge(graph):
    graph.relate(JARVIS, Relation.USES, VSCODE, evidence="a")
    assert graph.forget(JARVIS, Relation.USES, VSCODE) is True
    assert graph.edges() == []
    assert graph.forget(JARVIS, Relation.USES, VSCODE) is False


def test_the_graph_survives_a_reopen(tmp_path):
    path = str(tmp_path / "graph.db")
    first = KnowledgeGraph(db_path=path)
    first.relate(USER, Relation.PREFERS, VSCODE, evidence="chose it twice")
    first.relate(USER, Relation.PREFERS, VSCODE, evidence="chose it again")
    first.close()

    second = KnowledgeGraph(db_path=path)
    try:
        edge = second.confident_edges(source=USER)[0]
        assert edge.target == VSCODE and edge.observations == 2
        assert edge.describe() == "gautam prefers VS Code (2x)"
    finally:
        second.close()
