#!/usr/bin/env python3
"""Memory-efficient MLX QLoRA trainer for Qwen3.5-9B on 16 GB Apple Silicon.

Computes lm_head ONLY on unmasked assistant tokens (tail-only cross-entropy),
which is mathematically identical to mask_prompt=True while saving ~2.5 GB of
248K-vocab logits + gradient memory per step.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers


def encode_dataset(path: Path, tok, max_seq_len: int) -> list[tuple[list[int], int]]:
    rows: list[tuple[list[int], int]] = []
    skipped_long = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            msgs = json.loads(line)["messages"]
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            full_ids = tok.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=False
            )
            prompt_ids = tok.apply_chat_template(
                msgs[:-1], tokenize=True, add_generation_prompt=True
            )
            if len(full_ids) > max_seq_len or len(full_ids) <= len(prompt_ids) + 1:
                skipped_long += 1
                continue
            rows.append((full_ids, len(prompt_ids)))
    print(f"Loaded {path}: kept={len(rows)}, skipped(>{max_seq_len} tok or short)={skipped_long}")
    return rows


def get_lm_head(model):
    if hasattr(model, "lm_head"):
        return model.lm_head
    if hasattr(model, "language_model") and hasattr(model.language_model, "lm_head"):
        return model.language_model.lm_head
    raise AttributeError("Could not locate lm_head on model")


def forward_tail_loss(model, ids: list[int], prompt_len: int) -> mx.array:
    x = mx.array([ids[:-1]], dtype=mx.int32)
    # Assistant target tokens start at index prompt_len in ids -> index prompt_len-1 in x/h
    start = max(0, prompt_len - 1)
    targets = mx.array([ids[start + 1 :]], dtype=mx.int32)
    h = model.model(x)
    tail_h = h[:, start:, :]
    logits = get_lm_head(model)(tail_h)
    return nn.losses.cross_entropy(logits, targets, reduction="mean")


def eval_loss(model, valid_rows: list[tuple[list[int], int]], n_batches: int) -> float:
    model.eval()
    total = 0.0
    count = 0
    for ids, plen in valid_rows[:n_batches]:
        loss = forward_tail_loss(model, ids, plen)
        mx.eval(loss)
        total += float(loss.item())
        count += 1
    model.train()
    return total / max(count, 1)


def save_adapter(model, out_dir: Path, filename: str) -> None:
    flat = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(out_dir / filename), flat)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    parser.add_argument("--data", type=Path, default=Path("data/sft_v7"))
    parser.add_argument("--adapter-path", type=Path, default=Path("data/adapters/chess-commnet-qwen35-9b-v7"))
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=float, default=16.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--max-seq-length", type=int, default=768)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4.0e-5)
    parser.add_argument("--min-lr", type=float, default=4.0e-6)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--report-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.adapter_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model}...", flush=True)
    model, tok = load(args.model)
    model.freeze()
    lora_params = {"rank": args.rank, "scale": args.scale, "dropout": args.dropout}
    linear_to_lora_layers(model, args.num_layers, lora_params)
    grad_checkpoint(model.layers[0])

    n_trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(
        f"Configured LoRA: num_layers={args.num_layers}, rank={args.rank}, scale={args.scale}, "
        f"trainable={n_trainable/1e6:.2f}M, max_seq={args.max_seq_length}, active={mx.get_active_memory()/1e9:.2f}GB",
        flush=True,
    )

    # Write mlx_lm-compatible adapter_config.json
    adapter_cfg = {
        "model": args.model,
        "fine_tune_type": "lora",
        "num_layers": args.num_layers,
        "lora_parameters": lora_params,
        "max_seq_length": args.max_seq_length,
        "iters": args.iters,
        "grad_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
    }
    (args.adapter_path / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=4) + "\n", encoding="utf-8"
    )

    train_rows = encode_dataset(args.data / "train.jsonl", tok, args.max_seq_length)
    valid_rows = encode_dataset(args.data / "valid.jsonl", tok, args.max_seq_length)
    rng.shuffle(train_rows)

    def lr_for_step(step: int) -> float:
        if step < args.warmup:
            return 1e-6 + (args.lr - 1e-6) * (step / max(args.warmup, 1))
        prog = (step - args.warmup) / max(args.iters - args.warmup, 1)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)
    loss_and_grad = nn.value_and_grad(model, forward_tail_loss)

    t0 = time.time()
    v0 = eval_loss(model, valid_rows, args.val_batches)
    print(f"iter   0 | val_loss {v0:.4f} | peak {mx.get_peak_memory()/1e9:.2f}GB | {time.time()-t0:.1f}s", flush=True)
    mx.clear_cache()

    best_val = v0
    best_iter = 0
    row_idx = 0
    running_loss = 0.0
    running_n = 0
    t_rep = time.time()

    model.train()
    for step in range(1, args.iters + 1):
        optimizer.learning_rate = lr_for_step(step)
        accum_grads = None
        step_loss = 0.0

        for _ in range(args.grad_accum):
            if row_idx >= len(train_rows):
                rng.shuffle(train_rows)
                row_idx = 0
            ids, plen = train_rows[row_idx]
            row_idx += 1

            loss, grads = loss_and_grad(model, ids, plen)
            mx.eval(loss, grads)
            step_loss += float(loss.item())
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
                mx.eval(accum_grads)

        inv_ga = 1.0 / args.grad_accum
        accum_grads = tree_map(lambda g: g * inv_ga, accum_grads)
        optimizer.update(model, accum_grads)
        mx.eval(model.trainable_parameters(), optimizer.state)

        running_loss += step_loss * inv_ga
        running_n += 1

        if step % 4 == 0:
            mx.clear_cache()

        if step % args.report_every == 0:
            avg = running_loss / max(running_n, 1)
            dt = time.time() - t_rep
            print(
                f"iter {step:3d}/{args.iters} | train_loss {avg:.4f} | lr {lr_for_step(step):.2e} "
                f"| peak {mx.get_peak_memory()/1e9:.2f}GB | {dt:.1f}s",
                flush=True,
            )
            running_loss = 0.0
            running_n = 0
            t_rep = time.time()

        if step % args.eval_every == 0 or step == args.iters:
            mx.clear_cache()
            vl = eval_loss(model, valid_rows, args.val_batches)
            ckpt = f"{step:07d}_adapters.safetensors"
            save_adapter(model, args.adapter_path, ckpt)
            tag = ""
            if vl < best_val:
                best_val = vl
                best_iter = step
                save_adapter(model, args.adapter_path, "adapters.safetensors")
                tag = "  <-- NEW BEST"
            print(
                f"iter {step:3d}/{args.iters} | val_loss {vl:.4f} | saved {ckpt}{tag}",
                flush=True,
            )
            mx.clear_cache()

    print(
        f"DONE in {(time.time()-t0)/60:.1f} min | best_iter={best_iter} (val_loss={best_val:.4f}) "
        f"saved to {args.adapter_path}/adapters.safetensors",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
