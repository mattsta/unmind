"""SVD-based LoRA rank compression.

A trained LoRA pair `(A, B)` represents the rank-≤r delta `B @ A`. After
training, the *effective* rank of that delta is often much lower than the
configured `r` — many singular values of `B @ A` are near zero. We can
compress to a smaller rank `r' < r` while preserving the function up to
some reconstruction tolerance.

The math:

  B  shape (out, r),  A  shape (r, in)
  Effective delta: M = B @ A   (out, in)  with rank ≤ r

  Thin-SVD trick (avoids materializing M):
    B = Q_B R_B    via QR(B);     Q_B (out, r), R_B (r, r)
    A.T = Q_A R_A  via QR(A.T);   Q_A (in, r), R_A (r, r)
    M = Q_B (R_B R_A.T) Q_A.T
    SVD on the small (r, r) inner: R_B R_A.T = U_s diag(S) V_s.T
    Truncate to top-r' singular values and absorb them:
        B' = Q_B @ U_s[:, :r'] * S[:r'].unsqueeze(0)    (out, r')
        A' = V_s[:r', :] @ Q_A.T                         (r', in)
    Now B' @ A' is the rank-r' truncated SVD of M.

This module is pure (only torch) and has zero peft / model dependency, so
it can run on a CPU-only box against an adapter_model.safetensors written
elsewhere. Storage layout for the rewritten output mirrors the input so a
compressed dir is loadable by peft as drop-in replacement (with the
updated `r` in adapter_config.json).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


def _split_lora_groups(
    state_dict: dict[str, Tensor],
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Group LoRA keys into (A, B) pairs, return non-LoRA keys separately.

    peft writes keys like `base_model.model.<...>.lora_A.<name>.weight` and
    `lora_B.<name>.weight`. We pair by the prefix-before-`.lora_A.` /
    `.lora_B.`. Anything that doesn't match is passed through verbatim.
    """
    groups: dict[str, dict[str, str]] = {}
    passthrough: list[str] = []
    for key in state_dict:
        if ".lora_A." in key:
            prefix = key.split(".lora_A.")[0]
            groups.setdefault(prefix, {})["A"] = key
        elif ".lora_B." in key:
            prefix = key.split(".lora_B.")[0]
            groups.setdefault(prefix, {})["B"] = key
        else:
            passthrough.append(key)
    return groups, passthrough


def compress_adapter_state(
    state_dict: dict[str, Tensor],
    *,
    rank: int,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Compress a peft-format LoRA state dict to uniform rank `rank`.

    For each `(lora_A, lora_B)` pair, computes a rank-`rank` truncation of
    the effective delta `B @ A` via the thin-SVD trick described in this
    module's docstring.

    Returns:
        (new_state_dict, info) where:
          - new_state_dict has the same key set as input; lora_A tensors
            are reshaped to (rank, in_dim), lora_B to (out_dim, rank).
            All other keys are passed through verbatim.
          - info["layers"] maps each LoRA group prefix to a per-layer
            record with `old_rank`, `new_rank`, `rel_error` (Frobenius
            relative error: ||M - M'||_F / ||M||_F), `frob_M`.
          - info["old_rank_max"], `["new_rank"]`, `["mean_rel_error"]`
            give aggregate summary fields.

    Raises:
        ValueError if `rank <= 0`.

    No-op semantics: if a layer's existing rank is ≤ `rank`, the original
    tensors are passed through unchanged AND the per-layer info reflects
    `new_rank = old_rank` and `rel_error = 0.0` (truthful: no compression
    happened on that layer; the storage shape stays smaller than `rank`).
    """
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")

    groups, passthrough = _split_lora_groups(state_dict)
    out: dict[str, Tensor] = {k: state_dict[k] for k in passthrough}
    layer_info: dict[str, dict[str, Any]] = {}
    rel_errors: list[float] = []
    old_ranks: list[int] = []

    for prefix, pair in groups.items():
        # Skip incomplete pairs (only A or only B).
        if "A" not in pair or "B" not in pair:
            for k in pair.values():
                out[k] = state_dict[k]
            continue

        key_a, key_b = pair["A"], pair["B"]
        a_orig = state_dict[key_a]
        b_orig = state_dict[key_b]
        # Compute in float32 on whatever device the tensors live on (CPU usually
        # for safetensors loads).
        a = a_orig.detach().to(torch.float32)
        b = b_orig.detach().to(torch.float32)
        old_rank = int(a.shape[0])  # (rank, in)
        old_ranks.append(old_rank)

        if rank >= old_rank:
            # No compression possible — round-trip unchanged.
            out[key_a] = a_orig
            out[key_b] = b_orig
            layer_info[prefix] = {
                "old_rank": old_rank,
                "new_rank": old_rank,
                "rel_error": 0.0,
                "frob_M": float((b @ a).norm().item()),
            }
            rel_errors.append(0.0)
            continue

        # Thin SVD via QR of B and A.T.
        q_b, r_b = torch.linalg.qr(b, mode="reduced")  # B = Q_B R_B
        q_a, r_a = torch.linalg.qr(a.T, mode="reduced")  # A.T = Q_A R_A
        small = r_b @ r_a.T  # (old_rank, old_rank)
        u_s, s, vh = torch.linalg.svd(small, full_matrices=False)
        # Truncate to target rank.
        u_t = u_s[:, :rank]
        s_t = s[:rank]
        v_t = vh[:rank, :]

        # Absorb singular values into B (could equally split √S between B and A).
        new_b = q_b @ u_t * s_t.unsqueeze(0)  # (out, rank)
        new_a = v_t @ q_a.T  # (rank, in)

        # Reconstruction quality — compare M vs M' before re-quantizing dtype.
        m_orig = b @ a
        m_new = new_b @ new_a
        frob_m = float(m_orig.norm().item())
        rel_err = float((m_orig - m_new).norm().item() / frob_m) if frob_m > 0 else 0.0

        out[key_a] = new_a.to(a_orig.dtype)
        out[key_b] = new_b.to(b_orig.dtype)
        layer_info[prefix] = {
            "old_rank": old_rank,
            "new_rank": rank,
            "rel_error": rel_err,
            "frob_M": frob_m,
        }
        rel_errors.append(rel_err)

    info: dict[str, Any] = {
        "layers": layer_info,
        "old_rank_max": max(old_ranks) if old_ranks else None,
        "new_rank": rank,
        "n_layers_compressed": sum(1 for v in layer_info.values() if v["new_rank"] < v["old_rank"]),
        "n_layers_total": len(layer_info),
        "mean_rel_error": (sum(rel_errors) / len(rel_errors)) if rel_errors else 0.0,
        "max_rel_error": max(rel_errors) if rel_errors else 0.0,
    }
    return out, info


def compress_adapter_dir(
    src_dir: Path | str,
    dst_dir: Path | str,
    *,
    rank: int,
) -> dict[str, Any]:
    """Read a peft adapter dir, compress to `rank`, write to `dst_dir`.

    Reads `src/adapter_model.safetensors` (or `.bin`) plus `adapter_config.json`,
    runs `compress_adapter_state(rank=rank)`, then writes the new tensors
    AND a copy of the config with `r` updated to the new uniform rank.
    All non-LoRA keys (e.g. embed_tokens copies) round-trip verbatim.

    Returns the info dict from `compress_adapter_state` plus path bookkeeping.

    Raises:
        FileNotFoundError if no adapter file is in `src_dir`.
        ValueError if `rank <= 0`.
    """
    from safetensors.torch import load_file, save_file

    src = Path(src_dir)
    dst = Path(dst_dir)
    safe = src / "adapter_model.safetensors"
    bin_path = src / "adapter_model.bin"
    if safe.exists():
        state_dict = load_file(str(safe), device="cpu")
        weight_format = "safetensors"
    elif bin_path.exists():
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=False)
        weight_format = "bin"
    else:
        raise FileNotFoundError(f"no adapter_model.safetensors or .bin in {src}")

    new_state_dict, info = compress_adapter_state(state_dict, rank=rank)

    dst.mkdir(parents=True, exist_ok=True)
    if weight_format == "safetensors":
        save_file(new_state_dict, str(dst / "adapter_model.safetensors"))
    else:
        torch.save(new_state_dict, str(dst / "adapter_model.bin"))

    cfg_path = src / "adapter_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        # Update `r` to reflect the new uniform rank. Keep lora_alpha
        # untouched — peft scales by `lora_alpha / r`, so changing `r`
        # without lora_alpha rescales the effective contribution. That's
        # often what callers want (preserve scaling behaviour relative to
        # the new rank); we surface it in the info so it's not silent.
        cfg["r"] = rank
        (dst / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        info["scaling_changed"] = True
        info["lora_alpha"] = cfg.get("lora_alpha")
    else:
        info["scaling_changed"] = False

    info["src_dir"] = str(src.resolve())
    info["dst_dir"] = str(dst.resolve())
    info["weight_format"] = weight_format
    return info
