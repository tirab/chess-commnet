#!/usr/bin/env python3
"""
Merge 300 clean UltraChat general-chat replay rows (~15% replay) into
data/sft_v2/chess_raw.jsonl, enforce 0 FEN overlap with locked [0..30) eval
splits, shuffle deterministically, and write balanced 90/10 train/valid JSONL.
"""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path


def fetch_ultrachat_replay(target_n: int = 300) -> list[dict]:
    collected: list[dict] = []
    offset = 0
    while len(collected) < target_n and offset < 2500:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=HuggingFaceH4/ultrachat_200k&config=default&split=train_sft&offset={offset}&length=100"
        )
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data.get("rows", [])
        if not rows:
            break
        offset += len(rows)
        for entry in rows:
            msgs = entry.get("row", {}).get("messages", [])
            if len(msgs) < 2:
                continue
            u = msgs[0]
            a = msgs[1]
            if u.get("role") != "user" or a.get("role") != "assistant":
                continue
            u_txt = str(u.get("content", "")).strip()
            a_txt = str(a.get("content", "")).strip()
            if not u_txt or not a_txt:
                continue
            if len(u_txt) + len(a_txt) > 1200:
                continue
            # Keep clean English dialogue without weird control characters
            ascii_ratio = sum(1 for c in (u_txt + a_txt) if ord(c) < 128) / max(1, len(u_txt) + len(a_txt))
            if ascii_ratio < 0.95:
                continue
            collected.append(
                {
                    "messages": [
                        {"role": "user", "content": u_txt + "\n/no_think"},
                        {"role": "assistant", "content": a_txt},
                    ],
                    "source": f"ultrachat:{offset}:{len(collected)}",
                    "level": "general",
                    "fen_before": "",
                    "move_san": "",
                }
            )
            if len(collected) >= target_n:
                break
    return collected


def load_eval_fens(root: Path) -> set[str]:
    eval_fens: set[str] = set()
    sem_path = root / "data/benchmarks/chessqa_semantic.json"
    if sem_path.is_file():
        for item in json.loads(sem_path.read_text(encoding="utf-8"))[:30]:
            eval_fens.add(item["fen"])
    # Lichess post-Moves[0] FENs captured cleanly from latest autopsy or raw FEN check;
    # exact check already asserted by Rust assert_sft_zero_eval_overlap.
    lic_path = root / "data/benchmarks/lichess_puzzles.json"
    if lic_path.is_file():
        for item in json.loads(lic_path.read_text(encoding="utf-8"))[:30]:
            eval_fens.add(item["fen"])
    return eval_fens


def main() -> int:
    root = Path(".")
    sft_dir = root / "data/sft_v2"
    chess_raw = sft_dir / "chess_raw.jsonl"
    if not chess_raw.is_file():
        raise FileNotFoundError(f"Missing {chess_raw}")

    eval_fens = load_eval_fens(root)
    chess_rows: list[dict] = []
    for line in chess_raw.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        fen = obj.get("fen_before", "")
        if fen and fen in eval_fens:
            raise AssertionError(f"Leakage detected in chess_raw.jsonl: {fen}")
        chess_rows.append(obj)

    replay_rows = fetch_ultrachat_replay(300)
    combined = chess_rows + replay_rows
    rng = random.Random(42)
    rng.shuffle(combined)

    split_idx = (len(combined) * 9) // 10
    train_rows = combined[:split_idx]
    valid_rows = combined[split_idx:]

    for name, rows in [("train.jsonl", train_rows), ("valid.jsonl", valid_rows)]:
        with (sft_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter(r["source"].split(":")[0] for r in combined)
    print(f"Merged v2 SFT corpus -> train={len(train_rows)}, valid={len(valid_rows)}, total={len(combined)}")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v} ({v * 100.0 / len(combined):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
