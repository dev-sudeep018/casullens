"""Package metadata for CausalLens."""

from pathlib import Path

from setuptools import find_packages, setup

HERE = Path(__file__).parent
LONG_DESCRIPTION = (HERE / "README.md").read_text(encoding="utf-8")


def _read_requirements() -> list:
    req_path = HERE / "requirements.txt"
    lines = req_path.read_text(encoding="utf-8").splitlines()
    return [
        line.strip()
        for line in lines
        if line.strip() and not line.strip().startswith("#")
    ]


setup(
    name="causallens",
    version="0.1.0",
    description=(
        "Middleware that verifies causal claims in LLM outputs using "
        "spaCy, NetworkX, and DoWhy."
    ),
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author="CausalLens contributors",
    url="https://github.com/dev-sudeep018/casullens",
    license="MIT",
    packages=find_packages(exclude=("tests", "tests.*", "examples", "examples.*")),
    python_requires=">=3.9",
    install_requires=_read_requirements(),
    extras_require={
        "dev": ["pytest>=7.0", "pytest-cov>=4.0"],
    },
    # spaCy language models are not pip-installable as normal packages.
    # After installation run: python -m spacy download en_core_web_sm
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords=[
        "causal inference",
        "llm",
        "verification",
        "hallucination",
        "dowhy",
        "spacy",
        "networkx",
    ],
    project_urls={
        "Source": "https://github.com/dev-sudeep018/casullens",
        "Issues": "https://github.com/dev-sudeep018/casullens/issues",
    },
    include_package_data=True,
)
