#!/usr/bin/env python3
"""
Merge strictly out-of-sample v3 Grounded ChessQA Semantic (MC + Pointwise Yes/No) rows
with non-MC sft_v2 commentary/polish/replay rows, enforce 0 FEN overlap with all
Stratified n=120 ChessQA and Lichess-30 eval positions, and split 90/10 grouped by
board position into data/sft_v3/{train,valid}.jsonl.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def fen_key(fen: str) -> str:
    parts = fen.strip().split()
    return " ".join(parts[:2]) if len(parts) >= 2 else fen.strip()


def load_locked_eval_fens(root: Path) -> set[str]:
    locked: set[str] = set()
    # All 30 easy_random eval FENs (also shared across keyword/piece_stage/embedding [0..30))
    for rel in [
        "data/benchmarks/chessqa_semantic.json",
        "data/benchmarks/chessqa_semantic_keyword_30.json",
        "data/benchmarks/chessqa_semantic_piece_stage_30.json",
        "data/benchmarks/chessqa_semantic_embedding_30.json",
    ]:
        p = root / rel
        if p.is_file():
            for item in json.loads(p.read_text(encoding="utf-8"))[:30]:
                f = item.get("fen", "")
                if f:
                    locked.add(f)
                    locked.add(fen_key(f))

    # Also check train_chessqa_semantic_o50.json eval slices used by load_stratified_chessqa_semantic_120
    o50 = root / "data/benchmarks/train_chessqa_semantic_o50.json"
    if o50.is_file():
        items = json.loads(o50.read_text(encoding="utf-8"))
        for start in (50, 150, 250):
            for item in items[start : start + 30]:
                f = item.get("fen", "")
                if f:
                    locked.add(f)
                    locked.add(fen_key(f))

    lic = root / "data/benchmarks/lichess_puzzles.json"
    if lic.is_file():
        for item in json.loads(lic.read_text(encoding="utf-8"))[:30]:
            f = item.get("fen", "")
            if f:
                locked.add(f)
                locked.add(fen_key(f))
    return locked


def main() -> int:
    root = Path(".")
    v3_dir = root / "data/sft_v3"
    v3_sem_path = v3_dir / "chessqa_v3_grounded.jsonl"
    if not v3_sem_path.is_file():
        raise FileNotFoundError(f"Missing {v3_sem_path}")

    locked = load_locked_eval_fens(root)

    rows: list[dict] = []

    # 1. Load all non-MC sft_v2 rows (commentary, polish, counterfactual QA, general replay)
    for split in ("train.jsonl", "valid.jsonl"):
        p = root / "data/sft_v2" / split
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            src = obj.get("source", "")
            # Drop old ungrounded chessqa_mc_v2 so there is zero format conflict with v3 MC
            if src.startswith("chessqa_mc_v2:"):
                continue
            fen = obj.get("fen_before", "")
            if fen and (fen in locked or fen_key(fen) in locked):
                continue
            rows.append(obj)

    # 2. Load strictly out-of-sample v3 grounded ChessQA Semantic rows (MC + Pointwise)
    for line in v3_sem_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        fen = obj.get("fen_before", "")
        if fen and (fen in locked or fen_key(fen) in locked):
            raise AssertionError(f"LEAKAGE DETECTED in v3 semantic row: {obj.get('source')} {fen}")
        rows.append(obj)

    # 3. Group by board position (fen_key) so train/valid split has ZERO shared positions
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
        with (v3_dir / name).open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter(r.get("source", "").split(":")[0] for r in rows)
    print(f"Built sft_v3 corpus -> train={len(train_rows)}, valid={len(valid_rows)}, total={len(rows)}")
    print(f"Locked eval FEN keys checked: {len(locked)} (0 overlaps)")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v} ({v * 100.0 / len(rows):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
