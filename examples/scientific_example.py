"""Scientific example: verifying a climate-science causal chain.

A typical explainer from an LLM links greenhouse-gas emissions to a
chain of downstream effects. CausalLens builds the causal graph from
the text and verifies that the chain holds together as a DAG rather
than a tangle of correlations.

Run with:

    python examples/scientific_example.py
"""

import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from causallens import CausalLens


CLIMATE_TEXT = (
    "Burning fossil fuels produces carbon dioxide emissions. "
    "Carbon dioxide emissions lead to higher atmospheric CO2 concentrations. "
    "Higher atmospheric CO2 concentrations cause increased global temperatures "
    "due to the greenhouse effect. Increased global temperatures result in "
    "rising sea levels because of thermal expansion and ice melt."
)


def main() -> None:
    cl = CausalLens()
    result = cl.verify(CLIMATE_TEXT)

    print("Climate-science text:")
    print(f"  {CLIMATE_TEXT}\n")

    print("Extracted causal chain:")
    for edge in result.graph.edges:
        src, dst, data = edge
        print(f"  {src}  --[{data.get('cue')}]-->  {dst}")
    print()

    print("DAG check:")
    print(f"  nodes:  {len(result.graph.nodes)}")
    print(f"  edges:  {len(result.graph.edges)}")
    print(f"  cycle?  {result.graph.has_cycle()}")
    print()

    print("Per-claim verdicts:")
    for v in result.verdicts:
        est = f"{v.estimate:.3f}" if v.estimate is not None else "n/a"
        print(
            f"  [{v.verdict.upper():14s}] {v.claim.cause} -> {v.claim.effect} "
            f"(estimate={est})"
        )

    print()
    print("DOT representation (pipe into Graphviz to render):")
    print(result.graph.to_dot())

    print()
    print(result.report)


if __name__ == "__main__":
    main()
