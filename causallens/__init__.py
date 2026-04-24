"""CausalLens: verify causal claims in LLM outputs.

Middleware that sits between any LLM and any application, extracting
causal claims from generated text and testing whether each claim is
causally sound or merely correlational.
"""

from causallens.extractor import CausalClaim, ClaimExtractor
from causallens.graph import CausalGraph
from causallens.verifier import CausalVerifier, Verdict
from causallens.wrapper import CausalLens, VerificationResult

__version__ = "0.1.0"

__all__ = [
    "CausalLens",
    "VerificationResult",
    "CausalClaim",
    "ClaimExtractor",
    "CausalGraph",
    "CausalVerifier",
    "Verdict",
    "__version__",
]
