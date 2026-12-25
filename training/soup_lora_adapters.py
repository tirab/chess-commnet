#!/usr/bin/env python3
"""Algebraically exact block-diagonal LoRA weight soup (zero cross-terms).

Combines two compatible LoRA adapters trained from the same base model:
    W_soup = W_base + w1 * (scale1 * B1.T @ A1.T) + w2 * (scale2 * B2.T @ A2.T)

When scale_out = scale1 (and scale1 == scale2):
    A_soup = cat([sqrt(w1) * A1, sqrt(w2) * A2], axis=1)  # (in_dim, 2r)
    B_soup = cat([sqrt(w1) * B1, sqrt(w2) * B2], axis=0)  # (2r, out_dim)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a1", type=Path, required=True)
    parser.add_argument("--w1", type=float, default=0.65)
    parser.add_argument("--a2", type=Path, required=True)
    parser.add_argument("--w2", type=float, default=0.35)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg1 = json.loads((args.a1 / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((args.a2 / "adapter_config.json").read_text(encoding="utf-8"))
    r1 = int(cfg1["lora_parameters"]["rank"])
    r2 = int(cfg2["lora_parameters"]["rank"])
    s1 = float(cfg1["lora_parameters"]["scale"])
    s2 = float(cfg2["lora_parameters"]["scale"])
    assert math.isclose(s1, s2), f"Expected equal LoRA scales, got {s1} vs {s2}"

    t1 = mx.load(str(args.a1 / "adapters.safetensors"))
    t2 = mx.load(str(args.a2 / "adapters.safetensors"))
    k1, k2 = set(t1.keys()), set(t2.keys())
    if k1 != k2:
        raise RuntimeError(
            f"Adapter key mismatch: only_in_1={len(k1-k2)}, only_in_2={len(k2-k1)}"
        )

    c1 = math.sqrt(args.w1)
    c2 = math.sqrt(args.w2)
    out_tensors: dict[str, mx.array] = {}
    for k in sorted(k1):
        v1 = t1[k]
        v2 = t2[k]
        if v1.shape != v2.shape:
            raise RuntimeError(f"Shape mismatch on {k}: {v1.shape} vs {v2.shape}")
        if k.endswith(".lora_a"):
            cat = mx.concatenate(
                [(v1.astype(mx.float32) * c1), (v2.astype(mx.float32) * c2)],
                axis=1,
            ).astype(v1.dtype)
        elif k.endswith(".lora_b"):
            cat = mx.concatenate(
                [(v1.astype(mx.float32) * c1), (v2.astype(mx.float32) * c2)],
                axis=0,
            ).astype(v1.dtype)
        else:
            raise RuntimeError(f"Unexpected non-LoRA tensor key: {k}")
        out_tensors[k] = cat

    # Mathematical exactness check on layer 0 q_proj
    mod = "model.layers.0.self_attn.q_proj"
    assert f"{mod}.lora_a" in out_tensors and f"{mod}.lora_b" in out_tensors
    a1_f, b1_f = t1[f"{mod}.lora_a"].astype(mx.float32), t1[f"{mod}.lora_b"].astype(mx.float32)
    a2_f, b2_f = t2[f"{mod}.lora_a"].astype(mx.float32), t2[f"{mod}.lora_b"].astype(mx.float32)
    as_f, bs_f = out_tensors[f"{mod}.lora_a"].astype(mx.float32), out_tensors[f"{mod}.lora_b"].astype(mx.float32)

    ref_delta = args.w1 * (b1_f.T @ a1_f.T) + args.w2 * (b2_f.T @ a2_f.T)
    soup_delta = bs_f.T @ as_f.T
    max_diff = mx.max(mx.abs(ref_delta - soup_delta)).item()
    print(f"Loaded {len(k1)} tensors from each adapter (rank {r1} + {r2} -> {r1+r2}, scale={s1})")
    print(f"Weights: w1={args.w1} ({args.a1.name}) + w2={args.w2} ({args.a2.name})")
    print(f"Exactness check on {mod} (B^T @ A^T): max_abs_diff={max_diff:.6e}")
    assert max_diff < 1e-5, f"Soup exactness check failed: {max_diff}"

    args.out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(args.out / "adapters.safetensors"), out_tensors)

    out_cfg = json.loads(json.dumps(cfg1))
    out_cfg["adapter_path"] = str(args.out)
    out_cfg["lora_parameters"]["rank"] = r1 + r2
    out_cfg["lora_parameters"]["scale"] = s1
    out_cfg["soup_sources"] = {
        str(args.a1): args.w1,
        str(args.a2): args.w2,
    }
    (args.out / "adapter_config.json").write_text(json.dumps(out_cfg, indent=4) + "\n", encoding="utf-8")
    print(f"Saved exact rank-{r1+r2} souped adapter to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
