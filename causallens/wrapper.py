"""User-facing :class:`CausalLens` wrapper.

This is the single public entry point of the library. It composes the
extractor, graph builder, and verifier into a one-call pipeline that
takes raw text and returns the original text plus a structured report
of every causal claim that was found along with its verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import pandas as pd

from causallens.extractor import CausalClaim, ClaimExtractor
from causallens.graph import CausalGraph
from causallens.verifier import (
    CausalVerifier,
    Verdict,
    VERDICT_CAUSAL,
    VERDICT_CORRELATION,
    VERDICT_CONTRADICTED,
    VERDICT_UNVERIFIABLE,
)


@dataclass
class VerificationResult:
    """Structured output of :meth:`CausalLens.verify`.

    Attributes:
        text: The original, unmodified input text.
        claims: Every causal claim extracted from ``text``.
        verdicts: Per-claim verdict from the verifier (aligned 1:1 with
            ``claims``).
        graph: The :class:`CausalGraph` built from ``claims``.
        report: Human-readable summary of the verification.
        summary: Counts of each verdict category.
    """

    text: str
    claims: List[CausalClaim]
    verdicts: List[Verdict]
    graph: CausalGraph
    report: str
    summary: Dict[str, int] = field(default_factory=dict)

    # Aliases requested by the public API docs -----------------------
    @property
    def original_text(self) -> str:
        return self.text

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "claims": [c.to_dict() for c in self.claims],
            "verdicts": [v.to_dict() for v in self.verdicts],
            "summary": self.summary,
            "report": self.report,
        }


class CausalLens:
    """Wrap any LLM call and verify the causal claims in its output.

    Example
    -------
    >>> from causallens import CausalLens
    >>> cl = CausalLens()
    >>> result = cl.verify("smoking causes cancer and also causes yellow teeth")
    >>> result.claims            # list[CausalClaim]
    >>> result.report            # str
    """

    def __init__(
        self,
        extractor: Optional[ClaimExtractor] = None,
        verifier: Optional[CausalVerifier] = None,
        spacy_model: str = "en_core_web_sm",
        data: Optional[pd.DataFrame] = None,
    ) -> None:
        self.extractor = extractor or ClaimExtractor(model=spacy_model)
        self.verifier = verifier or CausalVerifier(data=data)

    # ------------------------------------------------------------------
    # One-shot verification
    # ------------------------------------------------------------------
    def verify(self, text: str) -> VerificationResult:
        """Extract and verify every causal claim in ``text``."""
        claims = self.extractor.extract(text)
        graph = CausalGraph.from_claims(claims)
        verdicts = self.verifier.verify(graph)
        summary = self._summarize(verdicts)
        used_synthetic = self.verifier.data is None and bool(claims)
        report = self._format_report(text, verdicts, summary, used_synthetic=used_synthetic)
        return VerificationResult(
            text=text,
            claims=claims,
            verdicts=verdicts,
            graph=graph,
            report=report,
            summary=summary,
        )

    # ------------------------------------------------------------------
    # LLM-wrapping convenience
    # ------------------------------------------------------------------
    def wrap(self, llm_fn: Callable[..., str]) -> Callable[..., VerificationResult]:
        """Turn an ``LLM(prompt) -> text`` function into a verifying one.

        The returned function has the same signature as ``llm_fn`` but
        yields a :class:`VerificationResult` instead of a raw string.
        """

        def wrapped(*args, **kwargs) -> VerificationResult:
            text = llm_fn(*args, **kwargs)
            if not isinstance(text, str):
                raise TypeError(
                    "CausalLens.wrap expects the wrapped function to return str; "
                    f"got {type(text).__name__}."
                )
            return self.verify(text)

        wrapped.__name__ = f"causallens_{getattr(llm_fn, '__name__', 'wrapped')}"
        wrapped.__doc__ = (llm_fn.__doc__ or "") + "\n\nWrapped by CausalLens."
        return wrapped

    # ------------------------------------------------------------------
    # Reporting helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _summarize(verdicts: List[Verdict]) -> Dict[str, int]:
        summary: Dict[str, int] = {
            VERDICT_CAUSAL: 0,
            VERDICT_CORRELATION: 0,
            VERDICT_CONTRADICTED: 0,
            VERDICT_UNVERIFIABLE: 0,
        }
        for v in verdicts:
            summary[v.verdict] = summary.get(v.verdict, 0) + 1
        return summary

    @staticmethod
    def _format_report(
        text: str,
        verdicts: List[Verdict],
        summary: Dict[str, int],
        used_synthetic: bool = False,
    ) -> str:
        lines: List[str] = []
        lines.append("CausalLens verification report")
        lines.append("=" * 40)
        lines.append(f"Input length: {len(text)} characters")
        lines.append(f"Claims found: {len(verdicts)}")
        if used_synthetic:
            lines.append("")
            lines.append(
                "WARNING: No real observational data supplied. Verdicts are based on "
                "synthetic data generated from the extracted graph structure and do "
                "not reflect real-world causal evidence. Pass a DataFrame to "
                "CausalVerifier(data=...) for meaningful results."
            )
        if not verdicts:
            lines.append("")
            lines.append("No causal claims detected.")
            return "\n".join(lines)

        lines.append("")
        lines.append("Summary:")
        for key in (
            VERDICT_CAUSAL,
            VERDICT_CORRELATION,
            VERDICT_CONTRADICTED,
            VERDICT_UNVERIFIABLE,
        ):
            lines.append(f"  {key:15s} {summary.get(key, 0)}")
        lines.append("")
        lines.append("Claim-by-claim:")
        for i, v in enumerate(verdicts, 1):
            est = f"{v.estimate:.3f}" if v.estimate is not None else "n/a"
            lines.append(
                f"  {i}. [{v.verdict.upper()}] {v.claim.cause} -> {v.claim.effect}"
                f"  (cue='{v.claim.cue}', estimate={est})"
            )
            if v.explanation:
                lines.append(f"       {v.explanation}")
        return "\n".join(lines)
