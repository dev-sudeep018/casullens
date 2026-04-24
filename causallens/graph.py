"""Build a NetworkX directed graph of extracted causal claims."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

try:
    import networkx as nx
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "networkx is required for CausalLens. Install it with `pip install networkx`."
    ) from exc

from causallens.extractor import CausalClaim


class CausalGraph:
    """Directed graph where each node is a cause/effect variable and
    each edge is a causal claim with an attached confidence score.

    The graph uses :class:`networkx.MultiDiGraph` so that multiple
    claims asserting the same edge (e.g. from different sentences) are
    preserved rather than collapsed.
    """

    def __init__(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._claims: List[CausalClaim] = []

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_claims(cls, claims: Iterable[CausalClaim]) -> "CausalGraph":
        g = cls()
        for claim in claims:
            g.add_claim(claim)
        return g

    def add_claim(self, claim: CausalClaim) -> None:
        cause = self._normalize(claim.cause)
        effect = self._normalize(claim.effect)
        if not cause or not effect or cause == effect:
            return
        self.graph.add_node(cause, label=claim.cause)
        self.graph.add_node(effect, label=claim.effect)
        self.graph.add_edge(
            cause,
            effect,
            cue=claim.cue,
            sentence=claim.sentence,
            confidence=claim.confidence,
        )
        self._claims.append(claim)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    @property
    def claims(self) -> List[CausalClaim]:
        return list(self._claims)

    @property
    def nodes(self) -> List[str]:
        return list(self.graph.nodes)

    @property
    def edges(self) -> List[Tuple[str, str, Dict]]:
        return [(u, v, d) for u, v, d in self.graph.edges(data=True)]

    def has_edge(self, cause: str, effect: str) -> bool:
        return self.graph.has_edge(self._normalize(cause), self._normalize(effect))

    def has_cycle(self) -> bool:
        """Whether the directed graph contains a cycle.

        DoWhy requires an acyclic graph. Claims that introduce cycles
        (e.g. A causes B and B causes A) will get flagged by the
        verifier instead of silently treated as a DAG.
        """
        try:
            return not nx.is_directed_acyclic_graph(self.graph)
        except Exception:
            return True

    # ------------------------------------------------------------------
    # Export helpers
    # ------------------------------------------------------------------
    def to_gml_string(self) -> str:
        """Return the graph in DoWhy-compatible GML format.

        DoWhy accepts a GML string for its ``graph`` argument when
        constructing a :class:`CausalModel`.
        """
        lines = ["graph ["]
        lines.append("  directed 1")
        for node in self.graph.nodes:
            lines.append("  node [")
            lines.append(f"    id \"{node}\"")
            lines.append(f"    label \"{node}\"")
            lines.append("  ]")
        for u, v, _ in self.graph.edges(data=True):
            lines.append("  edge [")
            lines.append(f"    source \"{u}\"")
            lines.append(f"    target \"{v}\"")
            lines.append("  ]")
        lines.append("]")
        return "\n".join(lines)

    def to_dot(self) -> str:
        """Graphviz DOT representation for visualization."""
        lines = ["digraph CausalLens {"]
        for u, v, data in self.graph.edges(data=True):
            conf = data.get("confidence", 0.0)
            cue = data.get("cue", "")
            lines.append(f'  "{u}" -> "{v}" [label="{cue} ({conf:.2f})"];')
        lines.append("}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(name: str) -> str:
        """DoWhy prefers identifier-friendly node names."""
        if name is None:
            return ""
        cleaned = name.strip().lower()
        # Replace whitespace / punctuation with underscores so the node
        # names can round-trip through GML and pandas column names.
        out = []
        for ch in cleaned:
            if ch.isalnum():
                out.append(ch)
            elif ch in (" ", "-", "/", "_"):
                out.append("_")
        collapsed = "".join(out).strip("_")
        while "__" in collapsed:
            collapsed = collapsed.replace("__", "_")
        return collapsed
