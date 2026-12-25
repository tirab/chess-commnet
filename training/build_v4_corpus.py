#!/usr/bin/env python3
"""
Build sft_v4 corpus: combine strictly out-of-sample symmetric Pairwise Comparison rows
(BETTER: 1 / BETTER: 2) with balanced replay from sft_v3 (commentary, polish, pointwise,
grounded MC, general replay), asserting 0 FEN overlap against all locked eval FENs and
splitting 90/10 grouped by board position.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from build_v3_corpus import fen_key, load_locked_eval_fens


def main() -> int:
    root = Path(".")
    v4_dir = root / "data/sft_v4"
    pw_path = v4_dir / "chessqa_v4_pairwise.jsonl"
    if not pw_path.is_file():
        raise FileNotFoundError(f"Missing {pw_path}")

    locked = load_locked_eval_fens(root)

    # 1. Load all v4 symmetric pairwise rows (assert 0 leakage)
    pair_rows: list[dict] = []
    for line in pw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        fen = obj.get("fen_before", "")
        if fen and (fen in locked or fen_key(fen) in locked):
            raise AssertionError(f"LEAKAGE DETECTED in v4 pairwise row: {obj.get('source')} {fen}")
        pair_rows.append(obj)

    # 2. Sample balanced replay from sft_v3 (~1,400 rows) to preserve commentary, polish, MC, and pointwise
    v3_all: list[dict] = []
    for split in ("train.jsonl", "valid.jsonl"):
        p = root / "data/sft_v3" / split
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            fen = obj.get("fen_before", "")
            if fen and (fen in locked or fen_key(fen) in locked):
                raise AssertionError(f"LEAKAGE DETECTED in v3 replay row: {obj.get('source')} {fen}")
            v3_all.append(obj)

    rng = random.Random(42)
    rng.shuffle(v3_all)
    replay_caps = {
        "waterhorse_human": 350,
        "polish_v2": 187,
        "counterfactual_qa": 100,
        "ultrachat": 150,
        "chessqa_gm": 55,
        "chessqa_v3_mc_grounded": 280,
        "chessqa_v3_pw_yes": 140,
        "chessqa_v3_pw_no": 240,
        "chessqa_v3_mc_raw": 100,
    }
    replay_counts: Counter[str] = Counter()
    replay_rows: list[dict] = []
    for r in v3_all:
        src = r.get("source", "").split(":")[0]
        cap = replay_caps.get(src, 0)
        if replay_counts[src] < cap:
            replay_rows.append(r)
            replay_counts[src] += 1

    combined = pair_rows + replay_rows

    # 3. Group by board position (fen_key) for strict out-of-position 90/10 train/valid split
    groups: dict[str, list[dict]] = defaultdict(list)
    for idx, r in enumerate(combined):
        fk = fen_key(r.get("fen_before", ""))
        key = fk if fk else f"__nogroup_{idx}"
        groups[key].append(r)

    group_keys = sorted(groups.keys())
    rng.shuffle(group_keys)

    valid_target = max(1, len(combined) // 10)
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
        with (v4_dir / name).open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter(r.get("source", "").split(":")[0] for r in combined)
    print(f"Built sft_v4 corpus -> train={len(train_rows)}, valid={len(valid_rows)}, total={len(combined)}")
    print(f"Locked eval FEN keys checked: {len(locked)} (0 overlaps)")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v} ({v * 100.0 / len(combined):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
