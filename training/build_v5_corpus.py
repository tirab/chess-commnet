#!/usr/bin/env python3
"""
Build sft_v5 corpus: combine Waterhorse 4-tier synthetic Grounded MC + Pointwise +
Symmetric Pairwise rows (378 fresh GM positions) with ChessQA [30..100) grounded rows
and sft_v2 commentary/polish/counterfactual/replay rows.

Enforces 0 FEN overlap against all locked Stratified n=120 ChessQA + Lichess-30 eval
positions and splits 90/10 grouped strictly by board position (`fen_key`).
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from build_v3_corpus import fen_key, load_locked_eval_fens


def main() -> int:
    root = Path(".")
    v5_dir = root / "data/sft_v5"
    wh_path = v5_dir / "waterhorse_v5_enriched.jsonl"
    v3_sem_path = root / "data/sft_v3/chessqa_v3_grounded.jsonl"
    if not wh_path.is_file():
        raise FileNotFoundError(f"Missing {wh_path}")
    if not v3_sem_path.is_file():
        raise FileNotFoundError(f"Missing {v3_sem_path}")

    locked = load_locked_eval_fens(root)
    rows: list[dict] = []

    def add_jsonl(path: Path, skip_prefix: str | None = None, strict_leak: bool = True) -> None:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            src = obj.get("source", "")
            if skip_prefix and src.startswith(skip_prefix):
                continue
            fen = obj.get("fen_before", "")
            if fen and (fen in locked or fen_key(fen) in locked):
                if strict_leak:
                    raise AssertionError(f"LEAKAGE DETECTED in {path}: {src} {fen}")
                continue
            rows.append(obj)

    # 1. Non-MC commentary, Fact-Locked polish, counterfactual QA, and UltraChat replay from sft_v2
    for split in ("train.jsonl", "valid.jsonl"):
        add_jsonl(root / "data/sft_v2" / split, skip_prefix="chessqa_mc_v2:", strict_leak=False)

    # 2. Strictly out-of-sample ChessQA [30..100) grounded MC + raw MC + pointwise rows (70 positions)
    add_jsonl(v3_sem_path, strict_leak=True)

    # 3. Waterhorse 4-tier synthetic Grounded MC + balanced Pointwise + Symmetric Pairwise (378 fresh positions)
    add_jsonl(wh_path, strict_leak=True)

    # 4. Group strictly by board position (`fen_key`) for 90/10 train/valid split
    groups: dict[str, list[dict]] = defaultdict(list)
    for idx, r in enumerate(rows):
        fk = fen_key(r.get("fen_before", ""))
        key = fk if fk else f"__nogroup_{idx}"
        groups[key].append(r)

    group_keys = sorted(groups.keys())
    rng = random.Random(42)
    rng.shuffle(group_keys)

    valid_target = max(1, len(rows) // 10)
    valid_rows: list[dict] = []
    train_rows: list[dict] = []
    for gk in group_keys:
        if len(valid_rows) < valid_target:
            valid_rows.extend(groups[gk])
        else:
            train_rows.extend(groups[gk])

    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)

    for name, data in (("train.jsonl", train_rows), ("valid.jsonl", valid_rows)):
        with (v5_dir / name).open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter(r.get("source", "").split(":")[0] for r in rows)
    print(f"Built sft_v5 corpus -> train={len(train_rows)}, valid={len(valid_rows)}, total={len(rows)}")
    print(f"Locked eval FEN keys checked: {len(locked)} (0 overlaps)")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v} ({v * 100.0 / len(rows):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
