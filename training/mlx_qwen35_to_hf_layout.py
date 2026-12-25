#!/usr/bin/env python3
"""Convert a fused MLX-layout Qwen3.5 checkpoint back to HF layout so that
llama.cpp's convert_hf_to_gguf.py handles it correctly.

MLX's qwen3_5 sanitize() bakes in two transforms that the GGUF converter also
applies, so they would be applied twice:
  1. RMSNorm weights get +1.0 (HF stores zero-centered norms; converter adds +1).
  2. conv1d weights get moveaxis(2, 1) (converter squeezes, so harmless, but we
     restore HF shape anyway).
We also drop the vision tower (text-only GGUF) and rename keys to HF names.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


def hf_name(k: str) -> str:
    if k.startswith("language_model.model."):
        return "model.language_model." + k[len("language_model.model."):]
    if k.startswith("language_model.lm_head"):
        return k[len("language_model."):]
    return k


def is_shifted_norm(k: str) -> bool:
    return k.endswith(NORM_SUFFIXES) and "linear_attn.norm" not in k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    args = ap.parse_args()

    idx_path = args.dir / "model.safetensors.index.json"
    index = json.loads(idx_path.read_text())
    shards = sorted(set(index["weight_map"].values()))

    new_map: dict[str, str] = {}
    total = 0
    dropped = shifted = conv = 0
    norm_means: list[float] = []
    for shard in shards:
        p = args.dir / shard
        tensors = load_file(str(p))
        out: dict[str, torch.Tensor] = {}
        for k, v in tensors.items():
            if k.startswith("vision_tower") or "visual" in k:
                dropped += 1
                continue
            nk = hf_name(k)
            if is_shifted_norm(nk) and v.ndim == 1:
                norm_means.append(float(v.float().mean()))
                v = (v.float() - 1.0).to(v.dtype)
                shifted += 1
            elif "conv1d.weight" in nk and v.ndim == 3 and v.shape[-1] == 1:
                v = v.permute(0, 2, 1).contiguous()  # (C, K, 1) -> (C, 1, K)
                conv += 1
            out[nk] = v.contiguous()
        if out:
            save_file(out, str(p), metadata={"format": "pt"})
            for nk, v in out.items():
                new_map[nk] = shard
                total += v.numel() * v.element_size()
        else:
            p.unlink()
        del tensors, out

    mean_of_means = sum(norm_means) / max(len(norm_means), 1)
    print(f"dropped vision tensors={dropped}, norms shifted(-1)={shifted} "
          f"(pre-shift mean={mean_of_means:.3f}), conv1d restored={conv}")
    assert mean_of_means > 0.5, "Norms do not look +1-shifted; refusing to subtract!"

    index = {"metadata": {"total_size": total}, "weight_map": new_map}
    idx_path.write_text(json.dumps(index, indent=2) + "\n")

    print(f"Rewrote {len(new_map)} tensors in HF layout at {args.dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
