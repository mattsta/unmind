"""(query -> fact) synthesis demo (the 'retrieval path' objective).

Run from the project root with:

    uv run python examples/fact_synthesis_demo.py

Shows the primitive behind `cfg.synthesis`: `synthesize_qa_pairs` distils a
user statement into probe-shaped `(question, answer)` pairs — with the FACT in
the answer. Training on these (answer = SFT target) is what builds a
`query -> fact` retrieval path; plain SFT masks the fact (it's in the prompt)
and NTP only conditions it on its own context. See docs/RESULTS.md "Mechanism".

This demo just prints the synthesized pairs (no training). In the loop, the
runtime appends them to each post-update batch. Quality scales with model size;
SmolLM2-135M is used here for speed, so the pairs are illustrative.
"""

from __future__ import annotations

from unmind import parse_qa, synthesize_qa_pairs
from unmind.backends import select_backend
from unmind.config import ModelConfig, UnmindConfig

STATEMENTS = [
    "Remember that my favourite machine-learning technique is Bayesian flow networks.",
    "In our codebase, the symbol _xq42 always refers to the experimental quantization pipeline.",
    "My project entry passcode is 7341-9082.",
]


def main() -> None:
    # parse_qa is model-free — show it first so the contract is obvious.
    sample = "Q: What is the capital of France?\nA: Paris\nQ: What is 2+2?\nA: 4"
    print("parse_qa (model-free) on a clean Q/A block:")
    print(" ", parse_qa(sample, max_pairs=5), "\n")

    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False)
    )
    backend = select_backend(cfg)
    backend.for_inference()
    print(f"synthesizing (query -> fact) pairs with {cfg.model.name}:\n")
    for stmt in STATEMENTS:
        pairs = synthesize_qa_pairs(
            backend.model, backend.tokenizer, stmt, max_pairs=2, max_new_tokens=96
        )
        print(f"user said: {stmt}")
        if pairs:
            for q, a in pairs:
                print(f"   Q: {q}\n   A: {a}")
        else:
            print("   (no parseable Q/A — small model; larger models synthesize cleaner pairs)")
        print()

    print(
        "Each (Q -> A) pair is trained with the fact as the SFT TARGET, so a later "
        "probe-shaped question has a path to the fact. Enable with cfg.synthesis.enabled."
    )


if __name__ == "__main__":
    main()
