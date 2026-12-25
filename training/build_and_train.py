#!/usr/bin/env python3
"""
Apple Silicon QLoRA trainer for Chess CommNet using mlx-lm.

Run directly via uv without polluting your system Python:
  uv run --with mlx-lm training/build_and_train.py \
      --data data/sft --model mlx-community/Qwen3-4B-4bit --iters 300 --fuse
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def validate_jsonl(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Export it first from Chess CommNet -> Bench & Train -> Export Verified SFT Dataset."
        )
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 3:
                raise ValueError(f"{path}:{idx}: expected at least 3 chat messages")
            count += 1
    if count == 0:
        raise ValueError(f"{path} contains 0 training examples")
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Chess CommNet on Apple Silicon with mlx-lm QLoRA")
    parser.add_argument("--data", type=Path, default=Path("data/sft"), help="Directory containing train.jsonl & valid.jsonl")
    parser.add_argument("--model", default="mlx-community/Qwen3-4B-4bit", help="Base MLX model repo or local path")
    parser.add_argument("--iters", type=int, default=280, help="LoRA optimization steps")
    parser.add_argument("--batch-size", type=int, default=2, help="Micro-batch size (2 fits cleanly in 16 GB unified memory)")
    parser.add_argument("--num-layers", type=int, default=16, help="Number of transformer layers to adapt")
    parser.add_argument("--lr", default="5e-5", help="Learning rate")
    parser.add_argument("--steps-per-eval", type=int, default=50, help="Run validation every N steps")
    parser.add_argument("--val-batches", type=int, default=16, help="Number of validation batches per eval")
    parser.add_argument(
        "--mask-prompt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask prompt tokens so loss is computed only on assistant responses",
    )
    parser.add_argument("--adapter-path", type=Path, default=Path("data/adapters/chess-commnet-qwen3-4b"), help="Where to save LoRA weights")
    parser.add_argument("--fuse", action="store_true", help="Fuse LoRA weights into a standalone de-quantized checkpoint ready for GGUF conversion")
    parser.add_argument("--fused-path", type=Path, default=Path("data/fused/chess-commnet-4b"), help="Destination for fused checkpoint")
    args = parser.parse_args()

    train_count = validate_jsonl(args.data / "train.jsonl")
    valid_count = validate_jsonl(args.data / "valid.jsonl")
    print(f"Verified SFT dataset: train={train_count} rows, valid={valid_count} rows")

    args.adapter_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        args.model,
        "--train",
        "--data",
        str(args.data),
        "--iters",
        str(args.iters),
        "--batch-size",
        str(args.batch_size),
        "--num-layers",
        str(args.num_layers),
        "--learning-rate",
        args.lr,
        "--steps-per-eval",
        str(args.steps_per_eval),
        "--val-batches",
        str(args.val_batches),
        "--adapter-path",
        str(args.adapter_path),
    ]
    if args.mask_prompt:
        cmd.append("--mask-prompt")
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    if args.fuse:
        args.fused_path.parent.mkdir(parents=True, exist_ok=True)
        fuse_cmd = [
            sys.executable,
            "-m",
            "mlx_lm",
            "fuse",
            "--model",
            args.model,
            "--adapter-path",
            str(args.adapter_path),
            "--save-path",
            str(args.fused_path),
            "--dequantize",
        ]
        print("Fusing adapter:", " ".join(fuse_cmd))
        subprocess.run(fuse_cmd, check=True)
        print(
            "\nFused model saved to:",
            args.fused_path,
            "\nTo convert & quantize to GGUF for in-app Metal loading in Chess CommNet:\n"
            f"  python3 convert_hf_to_gguf.py {args.fused_path} --outfile models/chess-commnet-4b-ft-f16.gguf\n"
            "  llama-quantize models/chess-commnet-4b-ft-f16.gguf models/chess-commnet-4b-ft-q4_k_m.gguf Q4_K_M\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
