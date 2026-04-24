"""Extract causal claims from natural language text.

Uses spaCy dependency parsing plus a set of causal-language patterns
(``causes``, ``leads to``, ``results in``, ``because of``, ``due to``,
``triggers``, ``produces``) to pull (cause, effect) pairs out of free
text produced by an LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Iterable, List, Optional, Sequence, Tuple

try:
    import spacy
    from spacy.language import Language
    from spacy.matcher import Matcher
    from spacy.tokens import Doc, Span, Token
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "spaCy is required for CausalLens. Install it with `pip install spacy` "
        "and download the English model with `python -m spacy download en_core_web_sm`."
    ) from exc


# Cue phrases grouped by direction.
#   "forward"  => cause CUE effect   (e.g. "smoking causes cancer")
#   "backward" => effect CUE cause   (e.g. "cancer because of smoking")
CAUSAL_CUES: dict = {
    "forward": [
        "causes",
        "cause",
        "caused",
        "causing",
        "leads to",
        "lead to",
        "led to",
        "leading to",
        "results in",
        "result in",
        "resulted in",
        "resulting in",
        "triggers",
        "trigger",
        "triggered",
        "triggering",
        "produces",
        "produce",
        "produced",
        "producing",
        "induces",
        "induce",
        "induced",
        "inducing",
        "brings about",
        "brought about",
        "gives rise to",
        "giving rise to",
        "contributes to",
        "contribute to",
    ],
    "backward": [
        "because of",
        "due to",
        "owing to",
        "caused by",
        "as a result of",
        "resulting from",
        "stems from",
        "stemming from",
    ],
}


@dataclass
class CausalClaim:
    """A single causal claim extracted from text.

    Attributes:
        cause: The phrase identified as the cause.
        effect: The phrase identified as the effect.
        cue: The trigger phrase that flagged this as a causal claim.
        sentence: The sentence the claim was drawn from.
        confidence: Extractor-side confidence in the extraction (0-1).
    """

    cause: str
    effect: str
    cue: str
    sentence: str
    confidence: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.cause} --[{self.cue}]--> {self.effect}"


class ClaimExtractor:
    """Extract :class:`CausalClaim` objects from text.

    The extractor loads a spaCy English model on construction. If the
    requested model is unavailable it falls back to spaCy's blank English
    pipeline, which is still good enough for pattern matching.
    """

    def __init__(self, model: str = "en_core_web_sm", nlp: Optional[Language] = None):
        self.model_name = model
        if nlp is not None:
            self.nlp = nlp
        else:
            self.nlp = self._load_pipeline(model)
        self._matcher = self._build_matcher(self.nlp)

    # ------------------------------------------------------------------
    # Pipeline setup
    # ------------------------------------------------------------------
    @staticmethod
    def _load_pipeline(model: str) -> Language:
        import warnings

        try:
            return spacy.load(model)
        except OSError:
            warnings.warn(
                f"spaCy model '{model}' not found; falling back to rule-based "
                "extraction (lower accuracy). Install the model with:\n"
                f"  python -m spacy download {model}",
                UserWarning,
                stacklevel=3,
            )
            nlp = spacy.blank("en")
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            return nlp

    @staticmethod
    def _build_matcher(nlp: Language) -> Matcher:
        matcher = Matcher(nlp.vocab)
        for direction, cues in CAUSAL_CUES.items():
            for cue in cues:
                tokens = cue.split()
                pattern = [{"LOWER": tok.lower()} for tok in tokens]
                matcher.add(f"{direction}:{cue}", [pattern])
        return matcher

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def extract(self, text: str) -> List[CausalClaim]:
        """Extract causal claims from ``text``.

        Returns an empty list when no claims are found. Duplicate claims
        (same cause + effect + cue) are collapsed.
        """

        if not text or not text.strip():
            return []

        doc = self.nlp(text)
        claims: List[CausalClaim] = []
        seen: set = set()

        for sent in doc.sents:
            for claim in self._extract_from_sentence(sent):
                key = (claim.cause.lower(), claim.effect.lower(), claim.cue.lower())
                if key in seen:
                    continue
                seen.add(key)
                claims.append(claim)

        return claims

    # ------------------------------------------------------------------
    # Sentence-level extraction
    # ------------------------------------------------------------------
    def _extract_from_sentence(self, sent: Span) -> Iterable[CausalClaim]:
        sent_doc = sent.as_doc()
        raw_matches = self._matcher(sent_doc)
        if not raw_matches:
            return []

        sentence_text = sent.text.strip()

        # Normalize matches to (start, end, direction, cue) tuples and
        # drop any match that overlaps with a longer one. Without this
        # filter "lead to" would overlap "leading to" etc., producing
        # spurious duplicate claims.
        norm = []
        for match_id, start, end in raw_matches:
            label = self.nlp.vocab.strings[match_id]
            direction, cue = label.split(":", 1)
            norm.append((start, end, direction, cue))
        norm = self._drop_overlaps(norm)
        norm.sort(key=lambda t: t[0])

        # Precompute cue boundaries so each cue's argument span is
        # clipped against its neighbors instead of stretching across
        # the whole sentence.
        cue_bounds = [(s, e) for s, e, _, _ in norm]

        out: List[CausalClaim] = []
        last_cause_by_dir: dict = {}
        last_effect_by_dir: dict = {}
        for i, (start, end, direction, cue) in enumerate(norm):
            prev_end = cue_bounds[i - 1][1] if i > 0 else 0
            next_start = cue_bounds[i + 1][0] if i + 1 < len(cue_bounds) else len(sent_doc)

            left_span = sent_doc[prev_end:start]
            right_span = sent_doc[end:next_start]

            if direction == "forward":
                cause_span, effect_span = left_span, right_span
            else:
                effect_span, cause_span = left_span, right_span

            cause_text = self._clean_phrase(cause_span)
            effect_text = self._clean_phrase(effect_span)

            # Skip backward cues whose effect span overlaps the immediately
            # preceding forward cue's effect — these are in-sentence mechanism
            # annotations ("A causes B due to C"), not independent claims.
            if direction == "backward":
                last_fwd_effect = last_effect_by_dir.get("forward", "")
                if last_fwd_effect and effect_text:
                    e_low = effect_text.lower().strip()
                    f_low = last_fwd_effect.lower().strip()
                    if e_low == f_low or e_low in f_low or f_low in e_low:
                        continue

            # Coordination with the previous same-direction cue, e.g.
            # "X causes A and also causes B" => cause of the 2nd cue is X.
            left_stripped = left_span.text.strip().lower()
            coord_tail = any(
                left_stripped.endswith(t)
                for t in (" and also", " and", " or", ",", " and then")
            )
            if coord_tail and direction in last_cause_by_dir:
                if direction == "forward":
                    cause_text = last_cause_by_dir[direction]
                else:
                    effect_text = last_effect_by_dir[direction]

            if not cause_text or not effect_text:
                continue

            cue_text = sent_doc[start:end].text.lower()
            produced = False
            for c in self._split_coordinations(cause_text):
                for e in self._split_coordinations(effect_text):
                    if not c or not e:
                        continue
                    out.append(
                        CausalClaim(
                            cause=c,
                            effect=e,
                            cue=cue_text,
                            sentence=sentence_text,
                            confidence=self._score(direction, cue_text, c, e),
                        )
                    )
                    produced = True

            if produced:
                last_cause_by_dir[direction] = cause_text
                last_effect_by_dir[direction] = effect_text
        return out

    @staticmethod
    def _drop_overlaps(matches: List[tuple]) -> List[tuple]:
        """Remove matches whose token range is covered by a longer one."""
        if not matches:
            return []
        # Sort longest-first so longer cue phrases win.
        by_length = sorted(matches, key=lambda m: (m[1] - m[0]), reverse=True)
        kept: List[tuple] = []
        for m in by_length:
            s, e = m[0], m[1]
            overlap = any(not (e <= ks or s >= ke) for ks, ke, *_ in kept)
            if not overlap:
                kept.append(m)
        return kept

    # ------------------------------------------------------------------
    # Argument-span helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _left_argument(sent: Span, cue_start_idx: int) -> Span:
        """Slice of the sentence to the left of the cue."""
        if cue_start_idx <= 0:
            return sent[0:0]
        return sent[0:cue_start_idx]

    @staticmethod
    def _right_argument(sent: Span, cue_end_idx: int) -> Span:
        """Slice of the sentence to the right of the cue."""
        if cue_end_idx >= len(sent):
            return sent[len(sent) : len(sent)]
        return sent[cue_end_idx:]

    @staticmethod
    def _clean_phrase(span: Span) -> str:
        if span is None or len(span) == 0:
            return ""
        text = span.text.strip(" ,.;:!?\"'()[]")
        # Drop trailing coordinators left over from coordination splits.
        for _ in range(3):
            lowered = text.lower().rstrip()
            changed = False
            for junk in (
                " and also",
                " and then",
                " and",
                " or",
                " but",
                " also",
                ",",
            ):
                if lowered.endswith(junk):
                    text = text[: len(text) - len(junk)].rstrip(" ,")
                    changed = True
                    break
            if not changed:
                break
        return text

    @staticmethod
    def _split_coordinations(phrase: str) -> List[str]:
        """Split phrases like 'cancer and yellow teeth' into two claims."""
        if not phrase:
            return []
        # Simple top-level split; avoids parsing nested noun phrases.
        parts: List[str] = []
        current = phrase
        for sep in [" and also ", " and ", ", "]:
            if sep in current:
                parts = [p.strip() for p in current.split(sep) if p.strip()]
                break
        return parts or [phrase]

    @staticmethod
    def _score(direction: str, cue: str, cause: str, effect: str) -> float:
        """Very light heuristic confidence."""
        base = 0.7 if direction == "forward" else 0.6
        # Longer cue phrases ("as a result of") are more specific.
        bonus = min(len(cue.split()) * 0.05, 0.15)
        # Very short arguments tend to be less reliable.
        if len(cause.split()) < 1 or len(effect.split()) < 1:
            base -= 0.2
        return round(max(0.1, min(1.0, base + bonus)), 3)
