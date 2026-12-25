#!/usr/bin/env python3
"""
Low-memory streaming fuse + dequantize for MLX QLoRA models (fits 16 GB Macs).

Reads the quantized base safetensors lazily on CPU layer-by-layer, applies
LoRA deltas using the exact mlx_lm formula:
    weight = mx.dequantize(...) + ((scale * lora_b.T) @ lora_a.T).astype(dtype)
casts to bfloat16, and streams ~3.5 GB HF shards to --save-path with
model.safetensors.index.json + clean config.json + tokenizer files.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm.tuner.lora import LoRALinear
from safetensors import safe_open
from safetensors.torch import save_file as torch_save_file
import torch


def resolve_model_dir(model_arg: str) -> Path:
    p = Path(model_arg)
    if p.is_dir():
        return p
    return Path(snapshot_download(model_arg))


def torch_to_mx(t: torch.Tensor) -> mx.array:
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.uint16).numpy()).view(mx.bfloat16)
    if t.dtype == torch.uint32:
        return mx.array(t.view(torch.int32).numpy()).view(mx.uint32)
    return mx.array(t.numpy())


def fuse_one_tensor(
    module_prefix: str,
    w_t: torch.Tensor,
    scales_t: torch.Tensor | None,
    biases_t: torch.Tensor | None,
    lora_weights: dict[str, mx.array],
    scale: float,
    group_size: int,
    bits: int,
    mode: str,
) -> torch.Tensor:
    w = torch_to_mx(w_t)
    if scales_t is not None:
        scales = torch_to_mx(scales_t)
        biases = torch_to_mx(biases_t) if biases_t is not None else None
        weight = mx.dequantize(
            w,
            scales,
            biases,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
    else:
        weight = w

    la_key = f"{module_prefix}.lora_a"
    lb_key = f"{module_prefix}.lora_b"
    if la_key in lora_weights and lb_key in lora_weights:
        lora_a = lora_weights[la_key]
        lora_b = lora_weights[lb_key]
        delta = ((scale * lora_b.T) @ lora_a.T).astype(weight.dtype)
        weight = weight + delta

    out_bf16 = weight if weight.dtype == mx.bfloat16 else weight.astype(mx.bfloat16)
    mx.eval(out_bf16)
    u16_np = np.array(out_bf16.view(mx.uint16), copy=True)
    return torch.from_numpy(u16_np).view(torch.bfloat16)


def verify_layer0_equivalence(
    model_dir: Path,
    lora_weights: dict[str, mx.array],
    scale: float,
    group_size: int,
    bits: int,
    mode: str,
) -> None:
    st_files = sorted(model_dir.glob("*.safetensors"))
    assert st_files, f"No safetensors in {model_dir}"
    target = None
    for candidate in [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.gate_proj",
    ]:
        for sf in st_files:
            with safe_open(sf, framework="pt") as f:
                keys = set(f.keys())
                if f"{candidate}.weight" in keys and f"{candidate}.scales" in keys:
                    target = (sf, candidate)
                    break
        if target is not None:
            break
    if target is None:
        raise RuntimeError("Could not find quantized layer-0 projection for equivalence test.")

    sf_path, mod = target
    with safe_open(sf_path, framework="pt") as f:
        w_t = f.get_tensor(f"{mod}.weight")
        s_t = f.get_tensor(f"{mod}.scales")
        b_t = f.get_tensor(f"{mod}.biases") if f"{mod}.biases" in f.keys() else None

    # Reference mlx_lm.tuner.lora.LoRALinear.fuse(dequantize=True)
    w_mx = torch_to_mx(w_t)
    s_mx = torch_to_mx(s_t)
    b_mx = torch_to_mx(b_t) if b_t is not None else None
    deq_shape = mx.dequantize(w_mx, s_mx, b_mx, group_size=group_size, bits=bits, mode=mode).shape
    out_dims, in_dims = deq_shape
    ql = nn.QuantizedLinear(in_dims, out_dims, bias=False, group_size=group_size, bits=bits, mode=mode)
    ql.weight = w_mx
    ql.scales = s_mx
    if b_mx is not None:
        ql.biases = b_mx

    rank = int(lora_weights[f"{mod}.lora_a"].shape[1]) if f"{mod}.lora_a" in lora_weights else 16
    lora_lin = LoRALinear.from_base(ql, r=rank, dropout=0.0, scale=scale)
    if f"{mod}.lora_a" in lora_weights:
        lora_lin.lora_a = lora_weights[f"{mod}.lora_a"]
        lora_lin.lora_b = lora_weights[f"{mod}.lora_b"]
    ref_fused = lora_lin.fuse(dequantize=True).weight.astype(mx.float32)

    stream_t = fuse_one_tensor(mod, w_t, s_t, b_t, lora_weights, scale, group_size, bits, mode)
    stream_f32 = torch_to_mx(stream_t).astype(mx.float32)
    diff = mx.max(mx.abs(ref_fused - stream_f32)).item()
    print(f"Layer-0 LoRA equivalence check on {mod}: max_abs_diff={diff:.6e}")
    assert diff < 1e-3, f"Equivalence check failed: max_abs_diff={diff}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--save-path", type=Path, required=True)
    parser.add_argument("--shard-max-gb", type=float, default=3.5)
    parser.add_argument("--verify-layer0", action="store_true")
    args = parser.parse_args()

    mx.set_default_device(mx.cpu)

    model_dir = resolve_model_dir(args.model)
    cfg_path = model_dir / "config.json"
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    q_cfg = config.get("quantization") or config.get("quantization_config") or {}
    group_size = int(q_cfg.get("group_size", 64))
    bits = int(q_cfg.get("bits", 4))
    mode = str(q_cfg.get("mode", "affine"))

    adapter_cfg = json.loads((args.adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(adapter_cfg.get("lora_parameters", {}).get("scale", 20.0))
    lora_weights = mx.load(str(args.adapter_path / "adapters.safetensors"))

    print(f"Streaming fuse on CPU: bits={bits}, group_size={group_size}, mode={mode}, lora_scale={scale}")
    if args.verify_layer0:
        verify_layer0_equivalence(model_dir, lora_weights, scale, group_size, bits, mode)

    args.save_path.mkdir(parents=True, exist_ok=True)
    st_files = sorted(model_dir.glob("*.safetensors"))

    handles = [safe_open(sf, framework="pt") for sf in st_files]
    try:
        grouped: dict[str, tuple[int, set[str]]] = defaultdict(lambda: (-1, set()))
        ordered_modules: list[str] = []
        for h_idx, h in enumerate(handles):
            for k in h.keys():
                if k.endswith(".weight") or k.endswith(".scales") or k.endswith(".biases"):
                    mod = k.rsplit(".", 1)[0]
                    suffix = k.rsplit(".", 1)[1]
                else:
                    mod = k
                    suffix = "__raw__"
                if mod not in grouped:
                    ordered_modules.append(mod)
                grouped[mod][1].add(suffix)
                grouped[mod] = (h_idx, grouped[mod][1])

        shard_limit = int(args.shard_max_gb * (1024 ** 3))
        pending: dict[str, torch.Tensor] = {}
        pending_bytes = 0
        shard_records: list[tuple[Path, list[str]]] = []
        total_bytes = 0

        def flush_shard() -> None:
            nonlocal pending, pending_bytes
            if not pending:
                return
            tmp_name = f"tmp_shard_{len(shard_records) + 1:05d}.safetensors"
            tmp_path = args.save_path / tmp_name
            torch_save_file(pending, str(tmp_path))
            shard_records.append((tmp_path, list(pending.keys())))
            print(f"  wrote {tmp_name} ({pending_bytes / (1024**3):.2f} GiB, {len(pending)} tensors)")
            pending.clear()
            pending_bytes = 0

        for idx, mod in enumerate(ordered_modules):
            h_idx, suffixes = grouped[mod]
            h = handles[h_idx]
            if "__raw__" in suffixes:
                t = h.get_tensor(mod).contiguous().clone()
                if t.dtype in (torch.float32, torch.float16):
                    t = t.to(torch.bfloat16)
                out_key = mod
            else:
                w_t = h.get_tensor(f"{mod}.weight")
                s_t = h.get_tensor(f"{mod}.scales") if "scales" in suffixes else None
                b_t = h.get_tensor(f"{mod}.biases") if "biases" in suffixes else None
                t = fuse_one_tensor(mod, w_t, s_t, b_t, lora_weights, scale, group_size, bits, mode)
                out_key = f"{mod}.weight"

            t_bytes = t.numel() * t.element_size()
            if pending_bytes > 0 and pending_bytes + t_bytes > shard_limit:
                flush_shard()
            pending[out_key] = t
            pending_bytes += t_bytes
            total_bytes += t_bytes

            if (idx + 1) % 60 == 0:
                mx.clear_cache()

        flush_shard()

        n_shards = len(shard_records)
        weight_map: dict[str, str] = {}
        for i, (tmp_path, keys) in enumerate(shard_records, start=1):
            final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            tmp_path.rename(args.save_path / final_name)
            for k in keys:
                weight_map[k] = final_name

        index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (args.save_path / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        for h in handles:
            del h

    config.pop("quantization", None)
    config.pop("quantization_config", None)
    config["torch_dtype"] = "bfloat16"
    (args.save_path / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    for fname in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "generation_config.json",
    ]:
        src = model_dir / fname
        if src.is_file():
            shutil.copy2(src, args.save_path / fname)

    print(f"Fused HF checkpoint saved to {args.save_path} ({total_bytes / (1024**3):.2f} GiB across {n_shards} shards)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
