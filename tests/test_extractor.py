"""Tests for the ClaimExtractor."""

import pytest

from causallens.extractor import CausalClaim, ClaimExtractor


@pytest.fixture(scope="module")
def extractor() -> ClaimExtractor:
    return ClaimExtractor()


def _pairs(claims):
    return {(c.cause.lower(), c.effect.lower()) for c in claims}


def test_extracts_simple_forward_claim(extractor):
    claims = extractor.extract("Smoking causes cancer.")
    assert claims, "expected at least one claim"
    assert any(
        "smoking" in c.cause.lower() and "cancer" in c.effect.lower()
        for c in claims
    )


def test_extracts_coordinated_effects(extractor):
    claims = extractor.extract(
        "Smoking causes cancer and also causes yellow teeth."
    )
    pairs = _pairs(claims)
    assert any("smoking" in c and "cancer" in e for c, e in pairs)
    assert any("smoking" in c and "yellow teeth" in e for c, e in pairs)


def test_extracts_backward_cue(extractor):
    claims = extractor.extract(
        "Higher sea levels occur because of rising global temperatures."
    )
    assert claims
    # Cause should be the phrase to the right of "because of".
    assert any("temperatures" in c.cause.lower() for c in claims)
    assert any("sea levels" in c.effect.lower() for c in claims)


def test_extracts_multi_cue_sentence(extractor):
    claims = extractor.extract(
        "Exercise leads to weight loss. Weight loss results in lower blood pressure."
    )
    pairs = _pairs(claims)
    assert any("exercise" in c and "weight loss" in e for c, e in pairs)
    assert any("weight loss" in c and "blood pressure" in e for c, e in pairs)


def test_handles_no_claims(extractor):
    assert extractor.extract("The sky is blue.") == []


def test_handles_empty_text(extractor):
    assert extractor.extract("") == []
    assert extractor.extract("   ") == []


def test_claim_dataclass_fields(extractor):
    claims = extractor.extract("Rain causes wet sidewalks.")
    assert claims
    claim = claims[0]
    assert isinstance(claim, CausalClaim)
    assert claim.cue
    assert claim.sentence
    assert 0.0 <= claim.confidence <= 1.0
    d = claim.to_dict()
    for key in ("cause", "effect", "cue", "sentence", "confidence"):
        assert key in d


def test_dedupes_identical_claims(extractor):
    claims = extractor.extract(
        "Smoking causes cancer. Smoking causes cancer."
    )
    pairs = _pairs(claims)
    smoking_cancer = [
        p for p in pairs if "smoking" in p[0] and "cancer" in p[1]
    ]
    assert len(smoking_cancer) == 1
