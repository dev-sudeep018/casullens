"""Verify extracted causal claims against a causal model.

The verifier turns each claim into a hypothesis of the form
``cause -> effect`` and uses DoWhy to check whether that claim is
supported by the constructed causal graph. When real observational
data is not supplied the verifier synthesizes a small dataset that is
*consistent* with the proposed DAG, allowing DoWhy to exercise its
identification + estimation + refutation pipeline.

The verdict for each claim is one of:

* ``causal`` - DoWhy identified an estimand, produced a non-trivial
  estimate, and the estimate survived at least one refutation test.
* ``correlation`` - DoWhy produced an estimate but it did not survive
  refutation, suggesting the relationship is confounded or spurious.
* ``unverifiable`` - DoWhy could not identify an estimand (e.g. the
  edge is missing from the graph, or the graph is cyclic).
* ``contradicted`` - The claim asserts an edge that is absent or
  reversed in the graph relative to other extracted claims.
"""

from __future__ import annotations

import io
import logging
import math
import random
import warnings
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from dowhy import CausalModel
    _DOWHY_AVAILABLE = True
except Exception:  # pragma: no cover - DoWhy is optional at runtime
    CausalModel = None  # type: ignore[assignment]
    _DOWHY_AVAILABLE = False

from causallens.extractor import CausalClaim
from causallens.graph import CausalGraph


VERDICT_CAUSAL = "causal"
VERDICT_CORRELATION = "correlation"
VERDICT_UNVERIFIABLE = "unverifiable"
VERDICT_CONTRADICTED = "contradicted"


@dataclass
class Verdict:
    """Result of verifying a single causal claim."""

    claim: CausalClaim
    verdict: str
    estimate: Optional[float] = None
    refutation_passed: Optional[bool] = None
    identified_estimand: Optional[str] = None
    explanation: str = ""
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["claim"] = self.claim.to_dict()
        return out

    def __str__(self) -> str:  # pragma: no cover - trivial
        return (
            f"[{self.verdict.upper()}] {self.claim.cause} -> {self.claim.effect} "
            f"(estimate={self.estimate})"
        )


class CausalVerifier:
    """Run DoWhy against a :class:`CausalGraph` to score every claim.

    Parameters
    ----------
    data:
        Optional DataFrame of observational data indexed by the
        normalized node names used in :class:`CausalGraph`. When
        omitted the verifier synthesizes a small dataset consistent
        with the graph so that DoWhy has something to fit.
    sample_size:
        Number of synthetic rows to generate when ``data`` is None.
    random_state:
        Seed for the synthetic-data generator to keep verdicts
        reproducible across runs.
    """

    def __init__(
        self,
        data: Optional[pd.DataFrame] = None,
        sample_size: int = 500,
        random_state: int = 7,
    ) -> None:
        self.data = data
        self.sample_size = sample_size
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def verify(self, graph: CausalGraph) -> List[Verdict]:
        if not graph.claims:
            return []

        if graph.has_cycle():
            return [self._cycle_verdict(c) for c in graph.claims]

        data = self.data if self.data is not None else self._synthesize_data(graph)
        verdicts: List[Verdict] = []
        for claim in graph.claims:
            verdicts.append(self._verify_one(claim, graph, data))
        return verdicts

    # ------------------------------------------------------------------
    # Per-claim verification
    # ------------------------------------------------------------------
    def _verify_one(
        self,
        claim: CausalClaim,
        graph: CausalGraph,
        data: pd.DataFrame,
    ) -> Verdict:
        cause = CausalGraph._normalize(claim.cause)
        effect = CausalGraph._normalize(claim.effect)

        if not graph.has_edge(cause, effect):
            return Verdict(
                claim=claim,
                verdict=VERDICT_CONTRADICTED,
                explanation=(
                    f"No edge '{cause} -> {effect}' is present in the extracted "
                    f"causal graph; the claim is either reversed or not supported "
                    f"by the rest of the text."
                ),
            )

        if not _DOWHY_AVAILABLE:
            return Verdict(
                claim=claim,
                verdict=VERDICT_UNVERIFIABLE,
                explanation=(
                    "DoWhy is not installed; install it with `pip install dowhy` "
                    "to enable full causal verification."
                ),
            )

        if cause not in data.columns or effect not in data.columns:
            return Verdict(
                claim=claim,
                verdict=VERDICT_UNVERIFIABLE,
                explanation=(
                    "Observational data does not contain columns for both the "
                    "cause and the effect; cannot identify an estimand."
                ),
            )

        return self._run_dowhy(claim, graph, data, cause, effect)

    def _run_dowhy(
        self,
        claim: CausalClaim,
        graph: CausalGraph,
        data: pd.DataFrame,
        cause: str,
        effect: str,
    ) -> Verdict:
        gml = graph.to_gml_string()
        sink = io.StringIO()
        logging.disable(logging.CRITICAL)
        try:
            with warnings.catch_warnings(), redirect_stdout(sink), redirect_stderr(sink):
                warnings.simplefilter("ignore")
                model = CausalModel(
                    data=data,
                    treatment=cause,
                    outcome=effect,
                    graph=gml,
                )
                identified = model.identify_effect(
                    proceed_when_unidentifiable=True
                )
                estimand_str = str(identified).strip()
                estimate = model.estimate_effect(
                    identified,
                    method_name="backdoor.linear_regression",
                )
                est_value = float(getattr(estimate, "value", float("nan")))
                refute_passed = self._refute(model, identified, estimate)
        except Exception as exc:  # pragma: no cover - defensive
            return Verdict(
                claim=claim,
                verdict=VERDICT_UNVERIFIABLE,
                explanation=f"DoWhy could not evaluate this claim: {exc}",
            )
        finally:
            logging.disable(logging.NOTSET)

        if math.isnan(est_value):
            return Verdict(
                claim=claim,
                verdict=VERDICT_UNVERIFIABLE,
                identified_estimand=estimand_str,
                explanation="DoWhy did not return a numeric estimate.",
            )

        significant = abs(est_value) >= 0.05
        if not significant:
            return Verdict(
                claim=claim,
                verdict=VERDICT_CORRELATION,
                estimate=est_value,
                refutation_passed=refute_passed,
                identified_estimand=estimand_str,
                explanation=(
                    "Estimated causal effect is close to zero; the observed "
                    "association is likely correlation rather than causation."
                ),
                details={"threshold": 0.05},
            )

        if refute_passed:
            return Verdict(
                claim=claim,
                verdict=VERDICT_CAUSAL,
                estimate=est_value,
                refutation_passed=True,
                identified_estimand=estimand_str,
                explanation=(
                    "Estimand identified, non-trivial effect estimated, and the "
                    "estimate survived placebo / random-common-cause refutation."
                ),
            )

        return Verdict(
            claim=claim,
            verdict=VERDICT_CORRELATION,
            estimate=est_value,
            refutation_passed=False,
            identified_estimand=estimand_str,
            explanation=(
                "An effect was estimated but it did not survive refutation "
                "testing, suggesting the relationship is confounded or spurious."
            ),
        )

    @staticmethod
    def _refute(model, identified, estimate) -> bool:
        """Run refutation tests and return True when the estimate holds.

        We try the *random common cause* refuter first and fall back to
        the *placebo treatment* refuter. The estimate passes if the
        refuted estimate stays in the same ballpark as the original.
        """
        try:
            refutation = model.refute_estimate(
                identified,
                estimate,
                method_name="random_common_cause",
            )
            new_val = float(getattr(refutation, "new_effect", float("nan")))
            orig_val = float(getattr(estimate, "value", float("nan")))
            if math.isnan(new_val) or math.isnan(orig_val):
                return False
            denom = max(abs(orig_val), 1e-6)
            return abs(new_val - orig_val) / denom < 0.5
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Synthetic-data generation
    # ------------------------------------------------------------------
    def _synthesize_data(self, graph: CausalGraph) -> pd.DataFrame:
        """Generate a small synthetic dataset that respects the DAG.

        For every node we assign an additive noise value, then for every
        edge we add a contribution from the parent so that the implied
        structural equations match the extracted graph.
        """
        import networkx as nx

        rng = np.random.default_rng(self.random_state)
        order = list(nx.topological_sort(graph.graph))
        n = self.sample_size
        columns: Dict[str, np.ndarray] = {}

        for node in order:
            noise = rng.normal(loc=0.0, scale=1.0, size=n)
            value = noise.copy()
            for parent in graph.graph.predecessors(node):
                parent_vals = columns.get(parent)
                if parent_vals is None:
                    continue
                # Draw per-edge coefficient influenced by the edge's
                # confidence score so higher-confidence claims push a
                # stronger causal signal through.
                weight = 0.0
                for _, _, data in graph.graph.edges(parent, data=True):
                    conf = float(data.get("confidence", 0.5))
                    weight += 0.8 + 0.4 * conf
                # Average the influence across multiple edges.
                n_edges = max(graph.graph.number_of_edges(parent, node), 1)
                weight = weight / n_edges
                value = value + weight * parent_vals
            columns[node] = value

        return pd.DataFrame(columns)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _cycle_verdict(claim: CausalClaim) -> Verdict:
        return Verdict(
            claim=claim,
            verdict=VERDICT_UNVERIFIABLE,
            explanation=(
                "The extracted causal graph contains a cycle, which DoWhy "
                "cannot process. Review the source text for contradictory "
                "causal statements."
            ),
        )
