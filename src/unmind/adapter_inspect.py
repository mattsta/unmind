"""Standalone adapter introspection — read peft-format LoRA dirs without the model.

This module is the analysis primitive behind the `unmind inspect` CLI. It's
deliberately decoupled from the CLI/Rich rendering so the same routine can:

  1. Power `unmind inspect` (single adapter)
  2. Drive per-tier inspection in multi-tier mode (iterate tier dirs)
  3. Be called from notebooks / scripts / tests without spinning up a model

What it does: load `<dir>/adapter_model.safetensors`, compute per-tensor
Frobenius norms, mean/max abs values, and (for 2-D tensors) leading
singular values via `torch.linalg.svdvals`. Sort layers by norm, return a
plain-dict summary that downstream code can render or aggregate.

Single responsibility, no I/O beyond reading the requested directory, no
console output. Failures (missing safetensors, bad config) raise — the
caller decides how to surface them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def summarize_adapter_dir(
    adapter_dir: Path | str,
    *,
    top_layers: int = 8,
    top_singular: int = 4,
) -> dict[str, Any]:
    """Compute per-layer statistics for a peft-format adapter directory.

    Returns a dict with:
        adapter_path:    absolute path to the safetensors file
        saved_config:    a slice of the adapter_config.json (r, lora_alpha,
                         lora_dropout, target_modules, bias)
        total_tensors:   how many parameter tensors are in the safetensors
        total_params:    sum of numel across all tensors
        frobenius_total: sqrt(sum(||t||^2)) — overall drift magnitude
        top_layers:      list of `top_layers` highest-norm layers, each
                         with key, shape, numel, frobenius, mean_abs,
                         max_abs, singular_top, effective_rank

    Raises:
        FileNotFoundError: no `adapter_model.safetensors` (or `.bin`)
            present in `adapter_dir`.
    """
    import torch
    from safetensors.torch import load_file

    adir = Path(adapter_dir)
    safe = adir / "adapter_model.safetensors"
    bin_path = adir / "adapter_model.bin"
    if safe.exists():
        state_dict = load_file(str(safe), device="cpu")
        weight_path = safe
    elif bin_path.exists():
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=False)
        weight_path = bin_path
    else:
        raise FileNotFoundError(f"no adapter_model.safetensors or .bin in {adir}")

    cfg_path = adir / "adapter_config.json"
    saved_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    rows: list[dict] = []
    for key, tensor in state_dict.items():
        t = tensor.detach().to(torch.float32)
        flat = t.reshape(-1)
        info: dict[str, Any] = {
            "key": key,
            "shape": list(t.shape),
            "numel": int(t.numel()),
            "frobenius": float(t.norm().item()),
            "mean_abs": float(flat.abs().mean().item()),
            "max_abs": float(flat.abs().max().item()),
        }
        if t.dim() == 2 and min(t.shape) > 0:
            try:
                # Singular values in float32 on CPU regardless of saved
                # dtype — small cost, safer numerics on bf16 weights.
                s = torch.linalg.svdvals(t)
                info["singular_top"] = [float(x) for x in s[:top_singular].tolist()]
                info["effective_rank"] = float((s.sum() / s[0]).item()) if s[0] > 0 else 0.0
            except (RuntimeError, torch._C._LinAlgError):
                # Some param shapes (e.g., bias vectors stored 2-D) may
                # misbehave inside SVD — drop the field, continue.
                pass
        rows.append(info)

    rows.sort(key=lambda r: r["frobenius"], reverse=True)

    return {
        "adapter_path": str(weight_path.resolve()),
        "saved_config": {
            k: saved_cfg.get(k)
            for k in ("r", "lora_alpha", "lora_dropout", "target_modules", "bias")
        },
        "total_tensors": len(rows),
        "total_params": sum(r["numel"] for r in rows),
        "frobenius_total": sum(r["frobenius"] ** 2 for r in rows) ** 0.5,
        "top_layers": rows[:top_layers],
    }


def _load_adapter_state_dict(adapter_dir: Path) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    safe = adapter_dir / "adapter_model.safetensors"
    bin_path = adapter_dir / "adapter_model.bin"
    if safe.exists():
        return load_file(str(safe), device="cpu")
    if bin_path.exists():
        return torch.load(bin_path, map_location="cpu", weights_only=False)
    raise FileNotFoundError(f"no adapter_model.safetensors or .bin in {adapter_dir}")


def diff_adapter_dirs(
    a_dir: Path | str,
    b_dir: Path | str,
    *,
    top_layers: int = 8,
) -> dict[str, Any]:
    """Compare two peft-format adapters tensor-by-tensor.

    Computes per-layer cosine similarity between A's and B's flattened
    weight vectors and the Frobenius norm of `(A - B)`. Useful for asking:

      - "Are user X and user Y drifting in similar directions?"
      - "How much has this adapter moved between two snapshots?"
      - "Is the cold tier still close to its pristine init?"

    Returns a dict with:
        a_path, b_path:        absolute paths
        common_keys:           layer names present in both adapters
        a_only_keys, b_only_keys: keys missing on the other side
        total_frob_diff:       sqrt(sum_layer(||A_l - B_l||²))
        total_frob_a, _b:      reference magnitudes
        ratio_diff_to_a:       total_frob_diff / total_frob_a (∞ if A is 0)
        mean_cos_sim:          mean cosine similarity across common layers
        top_layers:            list of `top_layers` most-divergent layers
                               (highest frob_diff first), each with cos_sim,
                               frob_diff, frob_a, frob_b, shape, numel.

    Raises FileNotFoundError if either dir lacks an adapter_model file.
    The function does NOT require the two adapters to have identical key
    sets — a_only_keys / b_only_keys surface mismatches without raising.
    """
    import torch

    a = Path(a_dir)
    b = Path(b_dir)
    sd_a = _load_adapter_state_dict(a)
    sd_b = _load_adapter_state_dict(b)

    keys_a = set(sd_a.keys())
    keys_b = set(sd_b.keys())
    common = sorted(keys_a & keys_b)
    a_only = sorted(keys_a - keys_b)
    b_only = sorted(keys_b - keys_a)

    rows: list[dict] = []
    sum_diff_sq = 0.0
    sum_a_sq = 0.0
    sum_b_sq = 0.0
    cos_sims: list[float] = []
    for key in common:
        ta = sd_a[key].detach().to(torch.float32).reshape(-1)
        tb = sd_b[key].detach().to(torch.float32).reshape(-1)
        if ta.shape != tb.shape:
            # Same key but mismatched numel — surface but don't crash.
            rows.append(
                {
                    "key": key,
                    "shape_a": list(sd_a[key].shape),
                    "shape_b": list(sd_b[key].shape),
                    "frob_diff": None,
                    "cos_sim": None,
                    "shape_mismatch": True,
                }
            )
            continue
        diff = ta - tb
        frob_diff = float(diff.norm().item())
        frob_a = float(ta.norm().item())
        frob_b = float(tb.norm().item())
        # Cosine similarity on flattened weights. Both-zero vectors → NaN
        # which we surface as None for JSON friendliness.
        denom = frob_a * frob_b
        cos = float((ta @ tb).item() / denom) if denom > 0 else None
        rows.append(
            {
                "key": key,
                "shape": list(sd_a[key].shape),
                "numel": int(ta.numel()),
                "frob_a": frob_a,
                "frob_b": frob_b,
                "frob_diff": frob_diff,
                "cos_sim": cos,
            }
        )
        sum_diff_sq += frob_diff**2
        sum_a_sq += frob_a**2
        sum_b_sq += frob_b**2
        if cos is not None:
            cos_sims.append(cos)

    total_frob_diff = sum_diff_sq**0.5
    total_frob_a = sum_a_sq**0.5
    total_frob_b = sum_b_sq**0.5
    rows.sort(key=lambda r: r.get("frob_diff") or -1.0, reverse=True)

    return {
        "a_path": str(a.resolve()),
        "b_path": str(b.resolve()),
        "common_keys": common,
        "a_only_keys": a_only,
        "b_only_keys": b_only,
        "total_frob_diff": total_frob_diff,
        "total_frob_a": total_frob_a,
        "total_frob_b": total_frob_b,
        "ratio_diff_to_a": (
            float("inf")
            if total_frob_a == 0 and total_frob_diff > 0
            else (total_frob_diff / total_frob_a if total_frob_a > 0 else 0.0)
        ),
        "mean_cos_sim": (sum(cos_sims) / len(cos_sims)) if cos_sims else None,
        "top_layers": rows[:top_layers],
    }
