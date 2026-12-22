"""Hypernetwork-generated LoRAs.

A small MLP that predicts LoRA `(B, A)` matrices from a fixed-dimensional
"summary embedding" of the conversation history. Forward-only adaptation:
no backprop through the base model at inference time.

This module ships the **scaffolding** — clean abstractions, dimension
math, and test coverage of the contracts. Training the hypernet itself
is a separate project (collect SGD-derived adapter targets, fit the MLP
on them). The architecture is deliberately minimal so users can fork it.

Design:

  - `HypernetSpec` carries the target-layer dimensions; `Hypernet` is a
    `torch.nn.Module` parameterised by the spec. Decoupling the spec
    from the module makes it cheap to test shape correctness without
    training data.
  - `summary_embedding(model, tokenizer, history)` is a pure utility —
    pools the base model's input-embedding layer over the chat history.
    No torch.nn.Module wrapping; testable as a function.
  - `predict_lora_pair(hypernet, embedding) -> (A, B)` is the inference
    primitive: one forward pass through the hypernet, reshape into the
    target LoRA matrices.
  - `blend_lora(existing_state, layer_name, A, B, alpha)` adds the
    predicted delta on top of any existing LoRA weights at strength `alpha`.
    Pure function over state dicts — `Runtime` integration is a thin
    wrapper around it.

We export everything as a simple module so future implementations can
swap the MLP for a transformer, attention pool, learned summary, or any
combination — without changing the runtime hooks.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class HypernetSpec:
    """Dimension contract for one hypernet head.

    Each hypernet head maps `embedding_dim` → a flattened vector that
    reshapes to `(out_dim, rank) + (rank, in_dim)` — i.e. one LoRA
    `(B, A)` pair for ONE named layer.

    For a multi-layer setup, instantiate one `Hypernet` per target layer
    (or a single Hypernet that outputs the concatenated multi-layer
    flat vector — the latter is more parameter-efficient but harder to
    test in isolation).
    """

    target_layer: str  # e.g. "q_proj", "v_proj"
    embedding_dim: int  # input dim — pooled summary embedding size
    in_dim: int  # the target layer's input dimension
    out_dim: int  # the target layer's output dimension
    rank: int  # LoRA rank (matches the corresponding LoRAConfig.r)
    hidden_dim: int = 256  # MLP hidden width

    @property
    def output_dim(self) -> int:
        """Flat output: enough scalars for both A (rank, in) and B (out, rank)."""
        return self.rank * (self.in_dim + self.out_dim)


class Hypernet(nn.Module):
    """MLP: summary embedding → flattened LoRA `(B, A)` pair for one layer.

    Architecture: `Linear → GELU → Linear → GELU → Linear`. Conservative
    by default — small models with small hidden dim are stable and don't
    blow up params. Users with bigger compute budgets can subclass and
    swap in deeper / wider blocks.

    Initialization: zero the final layer (lora_B-style) so a freshly-built
    Hypernet predicts zeros for both A and B. With deltas at zero, the
    base adapter is unchanged → "no harm" guarantee until training.
    """

    def __init__(self, spec: HypernetSpec):
        super().__init__()
        self.spec = spec
        self.net = nn.Sequential(
            nn.Linear(spec.embedding_dim, spec.hidden_dim),
            nn.GELU(),
            nn.Linear(spec.hidden_dim, spec.hidden_dim),
            nn.GELU(),
            nn.Linear(spec.hidden_dim, spec.output_dim),
        )
        # Zero-init final layer for "no-op at start" semantics.
        with torch.no_grad():
            self.net[-1].weight.zero_()
            if self.net[-1].bias is not None:
                self.net[-1].bias.zero_()

    def forward(self, embedding: Tensor) -> Tensor:
        """Predict the flat output. Input shape: (..., embedding_dim).

        Output shape: (..., output_dim) — same leading dims as input.
        """
        if embedding.shape[-1] != self.spec.embedding_dim:
            raise ValueError(
                f"embedding last dim must be {self.spec.embedding_dim}, got {embedding.shape[-1]}"
            )
        return self.net(embedding)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def predict_lora_pair(hypernet: Hypernet, embedding: Tensor) -> tuple[Tensor, Tensor]:
    """Run the hypernet and reshape into `(A, B)` LoRA matrices.

    Returns `(A, B)` where:
      - A has shape `(rank, in_dim)`  — corresponds to peft's lora_A
      - B has shape `(out_dim, rank)` — corresponds to peft's lora_B

    `embedding` should be the (..., embedding_dim) summary; we drop any
    leading batch dims by selecting the first sample if present. (For
    typical use one summary → one prediction.)
    """
    if embedding.dim() > 1:
        # Take the first sample — caller can vmap if they want batched preds.
        embedding = embedding[0]
    flat = hypernet(embedding)
    spec = hypernet.spec
    a_size = spec.rank * spec.in_dim
    b_size = spec.out_dim * spec.rank
    assert flat.numel() == a_size + b_size, (flat.numel(), a_size + b_size)
    a = flat[:a_size].reshape(spec.rank, spec.in_dim)
    b = flat[a_size : a_size + b_size].reshape(spec.out_dim, spec.rank)
    return a, b


def summary_embedding(
    model: nn.Module,
    tokenizer,
    history: list[dict[str, str]],
    *,
    max_tokens: int = 1024,
) -> Tensor:
    """Pool the base model's input embeddings over the chat history.

    Concatenates `history` into a single chat-formatted prompt, tokenises
    (truncated to `max_tokens` for safety), looks up the embeddings,
    and mean-pools across the sequence. Returns a 1-D tensor of shape
    `(embedding_dim,)` matching the model's hidden size.

    This is a deliberately simple summariser — sufficient as input to
    the hypernet scaffolding. Production users can swap in a learned
    pooler or a small encoder.
    """
    prompt_text = tokenizer.apply_chat_template(
        history, tokenize=False, add_generation_prompt=False
    )
    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=max_tokens).to(
        model.device
    )
    embed_layer = model.get_input_embeddings()
    with torch.no_grad():
        token_embeddings = embed_layer(inputs["input_ids"])  # (1, T, H)
    mask = inputs["attention_mask"].unsqueeze(-1).float()  # (1, T, 1)
    summed = (token_embeddings * mask).sum(dim=1)  # (1, H)
    counts = mask.sum(dim=1).clamp(min=1.0)  # (1, 1)
    pooled = (summed / counts).squeeze(0)  # (H,)
    return pooled.detach().to("cpu")


def blend_lora(
    state_dict: dict[str, Tensor],
    layer_name_substring: str,
    delta_a: Tensor,
    delta_b: Tensor,
    *,
    alpha: float = 1.0,
) -> dict[str, Tensor]:
    """Add `(delta_A, delta_B)` to every matching LoRA pair in `state_dict`.

    We match keys whose name CONTAINS `layer_name_substring` AND has a
    `.lora_A.` or `.lora_B.` segment — peft's standard naming. The
    blend is `existing + alpha * delta`, dtype-preserving on output.

    Returns a NEW dict — `state_dict` is not mutated. If no matching
    layers are found, returns a copy of the input unchanged.
    """
    out: dict[str, Tensor] = {k: v for k, v in state_dict.items()}
    for key, tensor in state_dict.items():
        if layer_name_substring not in key:
            continue
        if ".lora_A." in key:
            if tensor.shape != delta_a.shape:
                continue  # silently skip — caller is responsible for shape match
            out[key] = (tensor.to(torch.float32) + alpha * delta_a.to(torch.float32)).to(
                tensor.dtype
            )
        elif ".lora_B." in key:
            if tensor.shape != delta_b.shape:
                continue
            out[key] = (tensor.to(torch.float32) + alpha * delta_b.to(torch.float32)).to(
                tensor.dtype
            )
    return out
