"""Medical example: catching a false causal claim in an AI response.

This example simulates a response from a medical chatbot that mixes a
well-supported causal claim (smoking causes lung cancer) with a
confounded one (coffee consumption causes lung cancer - it does not;
heavy smokers just happen to drink more coffee).

We feed CausalLens both the text *and* a small observational dataset
where smoking is the common cause of both coffee consumption and lung
cancer. CausalLens builds the causal graph, runs DoWhy, and flags the
coffee claim as ``correlation`` rather than ``causal``.

Run with:

    python examples/medical_example.py
"""

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from causallens import CausalLens
from causallens.verifier import CausalVerifier


SIMULATED_LLM_RESPONSE = (
    "Smoking causes lung cancer. "
    "Smoking causes coffee consumption. "
    "Coffee consumption causes lung cancer. "
    "Exercise leads to lower blood pressure."
)


def _build_observational_data(n: int = 800, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    smoking = rng.normal(size=n)
    # Heavy smokers drink more coffee, so the two are correlated.
    coffee_consumption = 0.6 * smoking + rng.normal(size=n)
    # Smoking causes cancer; coffee on its own has zero effect.
    lung_cancer = 1.0 * smoking + 0.0 * coffee_consumption + rng.normal(size=n)
    exercise = rng.normal(size=n)
    lower_blood_pressure = 0.9 * exercise + rng.normal(size=n)
    return pd.DataFrame(
        {
            "smoking": smoking,
            "coffee_consumption": coffee_consumption,
            "lung_cancer": lung_cancer,
            "exercise": exercise,
            "lower_blood_pressure": lower_blood_pressure,
        }
    )


def main() -> None:
    data = _build_observational_data()
    cl = CausalLens(verifier=CausalVerifier(data=data))
    result = cl.verify(SIMULATED_LLM_RESPONSE)

    print("Simulated medical AI response:")
    print(f"  {SIMULATED_LLM_RESPONSE}\n")

    print("Every causal claim discovered, with verdict:")
    for v in result.verdicts:
        est = f"{v.estimate:.3f}" if v.estimate is not None else "n/a"
        print(
            f"  - [{v.verdict.upper():14s}] "
            f"{v.claim.cause}  ->  {v.claim.effect}  (estimate={est})"
        )
    print()

    suspect = [
        v for v in result.verdicts
        if v.verdict in ("correlation", "contradicted", "unverifiable")
    ]
    if suspect:
        print("WARNING: the following claims are NOT supported as causal:")
        for v in suspect:
            print(f"  * {v.claim.cause} -> {v.claim.effect} ({v.verdict})")
    else:
        print("All claims appear causally sound.")

    print()
    print(result.report)


if __name__ == "__main__":
    main()
