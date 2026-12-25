#!/usr/bin/env python3
"""
Pure-MLX ORPO (Odds Ratio Preference Optimization) trainer for Apple Silicon (16 GB M4).

Resumes from ChessCommNet-Qwen3-8B-FT-v3's winning LoRA adapter (`best400`) and
optimizes the reference-free ORPO loss on ACT-Eval `(chosen=PASS, rejected=FAIL)` pairs:

    L_ORPO = L_SFT(y_w | x) + beta * (-log sigmoid(log_odds(y_w | x) - log_odds(y_l | x)))

Prompt tokens are masked out so both SFT and odds-ratio margins are computed strictly
over assistant commentary tokens. Uses gradient checkpointing + gradient accumulation
to fit comfortably in 16 GB unified memory.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers


def encode_pair(tokenizer, prompt_msgs: list[dict], response: str, max_len: int) -> tuple[list[int], int]:
    prompt_str = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    full_msgs = prompt_msgs + [{"role": "assistant", "content": response}]
    full_str = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False
    )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    full_ids = tokenizer.encode(full_str, add_special_tokens=False)
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
    prompt_len = min(len(prompt_ids), max(1, len(full_ids) - 2))
    return full_ids, prompt_len


def avg_response_logp(model, tokens: list[int], prompt_len: int) -> mx.array:
    x = mx.array([tokens[:-1]], dtype=mx.int32)
    y = mx.array([tokens[1:]], dtype=mx.int32)
    logits = model(x)
    # Cast logits to float32 for numerical stability in log-softmax
    logits = logits.astype(mx.float32)
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    # Gather target token log-probs: shape [1, seq_len]
    target_lp = mx.take_along_axis(log_probs, y[:, :, None], axis=-1).squeeze(-1)

    seq_len = len(tokens) - 1
    start = max(0, prompt_len - 1)
    resp_lp = target_lp[0, start:seq_len]
    return mx.mean(resp_lp)


def orpo_scalar_and_weights(lp_w: float, lp_l: float, beta: float) -> tuple[float, float, float, float]:
    """Computes exact ORPO scalar loss, log-odds margin, and chain-rule multipliers (w_w, w_l)
    so chosen and rejected backward passes can run sequentially at half the Metal peak RAM."""
    eps = 1e-6
    pw = min(math.exp(min(lp_w, -eps)), 1.0 - eps)
    pl = min(math.exp(min(lp_l, -eps)), 1.0 - eps)
    lo_w = lp_w - math.log(1.0 - pw)
    lo_l = lp_l - math.log(1.0 - pl)
    margin = lo_w - lo_l
    # Numerically stable log-sigmoid & sigmoid
    if margin >= 0.0:
        sig = 1.0 / (1.0 + math.exp(-margin))
        or_loss = math.log1p(math.exp(-margin))
    else:
        em = math.exp(margin)
        sig = em / (1.0 + em)
        or_loss = -margin + math.log1p(em)
    total_loss = -lp_w + beta * or_loss
    d_or_d_margin = -beta * (1.0 - sig)
    w_w = -1.0 + d_or_d_margin / (1.0 - pw)
    w_l = -d_or_d_margin / (1.0 - pl)
    return total_loss, margin, w_w, w_l


def evaluate(model, val_pairs: list[tuple], beta: float) -> tuple[float, float, float]:
    tot_loss = 0.0
    tot_margin = 0.0
    wins = 0
    for c_ids, c_pl, r_ids, r_pl in val_pairs:
        lp_w_arr = avg_response_logp(model, c_ids, c_pl)
        mx.eval(lp_w_arr)
        lp_l_arr = avg_response_logp(model, r_ids, r_pl)
        mx.eval(lp_l_arr)
        loss, margin, _, _ = orpo_scalar_and_weights(float(lp_w_arr.item()), float(lp_l_arr.item()), beta)
        tot_loss += loss
        tot_margin += margin
        if margin > 0.0:
            wins += 1
    mx.clear_cache()
    n = max(1, len(val_pairs))
    return tot_loss / n, tot_margin / n, (wins * 100.0) / n


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-MLX ORPO preference tuning for Chess CommNet")
    ap.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
    ap.add_argument("--resume-adapter", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out-adapter", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=8e-6)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1280)
    args = ap.parse_args()

    raw_rows = [json.loads(l) for l in args.pairs.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(raw_rows) < 10:
        raise ValueError(f"Too few ORPO pairs ({len(raw_rows)}) in {args.pairs}")

    print(f"Loading base model {args.model} + resuming LoRA from {args.resume_adapter}…")
    model, tokenizer = load(args.model)

    cfg = json.loads((args.resume_adapter / "adapter_config.json").read_text(encoding="utf-8"))
    model.freeze()
    linear_to_lora_layers(
        model,
        cfg.get("num_layers", -1),
        cfg["lora_parameters"],
        use_dora=False,
    )
    model.load_weights(str(args.resume_adapter / "adapters.safetensors"), strict=False)
    model.train()

    # Enable gradient checkpointing ONCE on the layer class (patches all layers of that type!)
    from mlx_lm.tuner.trainer import grad_checkpoint
    grad_checkpoint(model.layers[0])

    encoded = []
    for r in raw_rows:
        c_ids, c_pl = encode_pair(tokenizer, r["prompt_messages"], r["chosen"], args.max_len)
        r_ids, r_pl = encode_pair(tokenizer, r["prompt_messages"], r["rejected"], args.max_len)
        encoded.append((c_ids, c_pl, r_ids, r_pl))

    rng = random.Random(42)
    rng.shuffle(encoded)
    val_n = max(8, len(encoded) // 6)
    val_pairs = encoded[:val_n]
    train_pairs = encoded[val_n:]
    print(f"Encoded {len(encoded)} ACT-Eval ORPO pairs -> train={len(train_pairs)}, valid={len(val_pairs)}")

    base_val_loss, base_margin, base_acc = evaluate(model, val_pairs, args.beta)
    print(f"[epoch 0] val_loss={base_val_loss:.4f} | val_margin={base_margin:+.3f} | val_pair_acc={base_acc:.1f}%")

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)
    logp_and_grad = nn.value_and_grad(model, avg_response_logp)

    args.out_adapter.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.resume_adapter / "adapter_config.json", args.out_adapter / "adapter_config.json")

    best_score = (base_acc, -base_val_loss)
    mx.save_safetensors(
        str(args.out_adapter / "adapters.safetensors"),
        dict(tree_flatten(model.trainable_parameters())),
    )

    t0 = time.time()
    step = 0
    accum_grads = None
    accum_count = 0

    for ep in range(1, args.epochs + 1):
        rng.shuffle(train_pairs)
        ep_loss = 0.0
        ep_margin = 0.0
        for idx, (c_ids, c_pl, r_ids, r_pl) in enumerate(train_pairs, start=1):
            lp_w_arr, grad_w = logp_and_grad(model, c_ids, c_pl)
            mx.eval(lp_w_arr, grad_w)
            lp_l_arr, grad_l = logp_and_grad(model, r_ids, r_pl)
            mx.eval(lp_l_arr, grad_l)

            loss_val, margin_val, w_w, w_l = orpo_scalar_and_weights(
                float(lp_w_arr.item()), float(lp_l_arr.item()), args.beta
            )
            pair_grads = tree_map(lambda gw, gl: w_w * gw + w_l * gl, grad_w, grad_l)
            if accum_grads is None:
                accum_grads = pair_grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, pair_grads)
            mx.eval(accum_grads)
            del grad_w, grad_l, pair_grads
            accum_count += 1
            ep_loss += loss_val
            ep_margin += margin_val

            if accum_count >= args.grad_accum or idx == len(train_pairs):
                inv = 1.0 / accum_count
                avg_grads = tree_map(lambda g: g * inv, accum_grads)
                optimizer.update(model, avg_grads)
                mx.eval(model.parameters(), optimizer.state)
                accum_grads = None
                accum_count = 0
                step += 1
                mx.clear_cache()

            if idx % 5 == 0 or idx == len(train_pairs):
                print(
                    f"  ep {ep} [{idx}/{len(train_pairs)}] step={step} "
                    f"loss={ep_loss/idx:.4f} margin={ep_margin/idx:+.3f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

        val_loss, val_margin, val_acc = evaluate(model, val_pairs, args.beta)
        print(
            f"[epoch {ep}] val_loss={val_loss:.4f} | val_margin={val_margin:+.3f} | val_pair_acc={val_acc:.1f}%",
            flush=True,
        )
        score = (val_acc, -val_loss)
        if score >= best_score:
            best_score = score
            mx.save_safetensors(
                str(args.out_adapter / "adapters.safetensors"),
                dict(tree_flatten(model.trainable_parameters())),
            )
            print(f"  -> saved new best ORPO adapter to {args.out_adapter}", flush=True)

    print(f"ORPO training complete in {time.time()-t0:.1f}s. Best val_pair_acc={best_score[0]:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
