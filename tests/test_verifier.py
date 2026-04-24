"""Tests for the CausalVerifier and CausalGraph."""

import pytest

from causallens.extractor import CausalClaim
from causallens.graph import CausalGraph
from causallens.verifier import (
    CausalVerifier,
    VERDICT_CAUSAL,
    VERDICT_CONTRADICTED,
    VERDICT_CORRELATION,
    VERDICT_UNVERIFIABLE,
)


def _claim(cause, effect, cue="causes", conf=0.8):
    return CausalClaim(
        cause=cause,
        effect=effect,
        cue=cue,
        sentence=f"{cause} {cue} {effect}.",
        confidence=conf,
    )


def test_graph_builds_from_claims():
    claims = [
        _claim("smoking", "cancer"),
        _claim("smoking", "yellow teeth"),
    ]
    g = CausalGraph.from_claims(claims)
    assert len(g.nodes) == 3
    assert len(g.edges) == 2
    assert g.has_edge("smoking", "cancer")
    assert g.has_edge("smoking", "yellow_teeth")


def test_graph_detects_cycle():
    claims = [_claim("a", "b"), _claim("b", "a")]
    g = CausalGraph.from_claims(claims)
    assert g.has_cycle() is True


def test_graph_gml_export_includes_nodes_and_edges():
    claims = [_claim("smoking", "cancer")]
    g = CausalGraph.from_claims(claims)
    gml = g.to_gml_string()
    assert "graph [" in gml
    assert "directed 1" in gml
    assert "smoking" in gml
    assert "cancer" in gml


def test_verify_flags_cycle_as_unverifiable():
    claims = [_claim("a", "b"), _claim("b", "a")]
    g = CausalGraph.from_claims(claims)
    verifier = CausalVerifier()
    verdicts = verifier.verify(g)
    assert len(verdicts) == 2
    for v in verdicts:
        assert v.verdict == VERDICT_UNVERIFIABLE


def test_verify_empty_graph_returns_empty():
    verifier = CausalVerifier()
    assert verifier.verify(CausalGraph()) == []


def test_verify_returns_verdict_per_claim():
    claims = [_claim("smoking", "cancer"), _claim("exercise", "fitness")]
    g = CausalGraph.from_claims(claims)
    verifier = CausalVerifier(sample_size=200, random_state=1)
    verdicts = verifier.verify(g)
    assert len(verdicts) == 2
    allowed = {
        VERDICT_CAUSAL,
        VERDICT_CORRELATION,
        VERDICT_CONTRADICTED,
        VERDICT_UNVERIFIABLE,
    }
    for v in verdicts:
        assert v.verdict in allowed


def test_contradicted_when_edge_missing():
    claims = [_claim("a", "b")]
    g = CausalGraph.from_claims(claims)
    # Inject a claim that was not actually added to the graph.
    rogue = _claim("c", "d")
    verifier = CausalVerifier()
    verdict = verifier._verify_one(rogue, g, verifier._synthesize_data(g))
    assert verdict.verdict == VERDICT_CONTRADICTED


def test_normalize_creates_identifier_names():
    assert CausalGraph._normalize("Yellow Teeth!") == "yellow_teeth"
    assert CausalGraph._normalize("  CO2 levels  ") == "co2_levels"
    assert CausalGraph._normalize("a/b") == "a_b"
