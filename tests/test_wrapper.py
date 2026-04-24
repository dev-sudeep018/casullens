"""Tests for the top-level CausalLens wrapper."""

import pytest

from causallens import CausalLens, VerificationResult


@pytest.fixture(scope="module")
def cl() -> CausalLens:
    return CausalLens()


def test_verify_returns_verification_result(cl):
    result = cl.verify("Smoking causes cancer.")
    assert isinstance(result, VerificationResult)
    assert result.text == "Smoking causes cancer."
    assert result.claims, "expected claims list to be populated"
    assert len(result.verdicts) == len(result.claims)


def test_original_text_preserved(cl):
    original = "Exercise leads to better health because of improved circulation."
    result = cl.verify(original)
    assert result.original_text == original
    assert result.text == original


def test_report_is_human_readable(cl):
    result = cl.verify("Rain causes wet sidewalks.")
    assert "CausalLens verification report" in result.report
    assert "Claims found:" in result.report


def test_empty_input_yields_empty_report(cl):
    result = cl.verify("")
    assert result.claims == []
    assert result.verdicts == []
    assert "No causal claims detected." in result.report


def test_summary_counts_are_consistent(cl):
    result = cl.verify(
        "Smoking causes cancer and also causes yellow teeth. "
        "Exercise leads to fitness."
    )
    total = sum(result.summary.values())
    assert total == len(result.verdicts)


def test_to_dict_roundtrip(cl):
    result = cl.verify("Rain causes wet sidewalks.")
    d = result.to_dict()
    assert d["text"] == "Rain causes wet sidewalks."
    assert isinstance(d["claims"], list)
    assert isinstance(d["verdicts"], list)
    assert "summary" in d and "report" in d


def test_wrap_decorates_llm_function(cl):
    def fake_llm(prompt: str) -> str:
        return f"In response to '{prompt}': smoking causes cancer."

    wrapped = cl.wrap(fake_llm)
    result = wrapped("why is smoking bad?")
    assert isinstance(result, VerificationResult)
    assert result.claims


def test_wrap_rejects_non_string_return(cl):
    def bad_llm(prompt: str):
        return 42

    wrapped = cl.wrap(bad_llm)
    with pytest.raises(TypeError):
        wrapped("hello")


def test_verify_example_from_readme(cl):
    result = cl.verify(
        "smoking causes cancer and also causes yellow teeth"
    )
    effects = {v.claim.effect.lower() for v in result.verdicts}
    assert any("cancer" in e for e in effects)
    assert any("yellow teeth" in e for e in effects)
