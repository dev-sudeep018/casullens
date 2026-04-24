"""Basic CausalLens demo.

Run this with:

    python examples/basic_usage.py

It extracts and verifies the causal claims from a short piece of
LLM-style text and prints both the structured claim list and the
human-readable report.
"""

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from causallens import CausalLens


def main() -> None:
    text = (
        "Smoking causes cancer and also causes yellow teeth. "
        "Daily exercise leads to better cardiovascular health "
        "because of improved circulation."
    )

    cl = CausalLens()
    result = cl.verify(text)

    print("Input text:")
    print(f"  {text}\n")

    print("Extracted claims:")
    for i, claim in enumerate(result.claims, 1):
        print(f"  {i}. {claim}")
    print()

    print("Summary:")
    for verdict, count in result.summary.items():
        print(f"  {verdict:15s} {count}")
    print()

    print("Full report:")
    print(result.report)


if __name__ == "__main__":
    main()
