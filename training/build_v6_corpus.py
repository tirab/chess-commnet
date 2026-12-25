#!/usr/bin/env python3
"""Build data/sft_v6/train.jsonl and valid.jsonl:
- Keeps 100% of sft_v3 non-Waterhorse rows (ChessQA MC/PW + UltraChat + Polish + Counterfactual + ChessQA GM)
- Replaces noisy waterhorse_human rows with Stockfish 19 + ACT-Eval verified GM book commentary
- Caps per-book contribution (max 350/book) and balances opening vs middlegame/endgame
- Enforces 0 FEN overlap with locked_eval_fens.json and between train/valid
"""
import json
import os
import random
from collections import Counter, defaultdict

SEED = 42
MAX_PER_BOOK = 350
MAX_OPENING_ROWS = 800  # Keep opening <= ~20% of GM book slice so middlegame/endgame dominate
VALID_FRAC = 0.08

os.makedirs("data/sft_v6", exist_ok=True)
rng = random.Random(SEED)

with open("data/sft_books/locked_eval_fens.json") as f:
    locked_fens = set(json.load(f))

def fen4(fen: str) -> str:
    parts = (fen or "").strip().split()
    return " ".join(parts[:4]) if len(parts) >= 4 else ""

def load_jsonl(path: str):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

# 1. Load sft_v3 (excluding noisy waterhorse_human)
v3_train = [r for r in load_jsonl("data/sft_v3/train.jsonl") if not r.get("source", "").startswith("waterhorse_human")]
v3_valid = [r for r in load_jsonl("data/sft_v3/valid.jsonl") if not r.get("source", "").startswith("waterhorse_human")]

v3_valid_fens = {fen4(r.get("fen_before", "")) for r in v3_valid if r.get("fen_before")}

# 2. Load verified GM books (rich + sft aligned)
gm_rich = load_jsonl("data/sft_books/gm_books_verified.jsonl")
gm_sft = load_jsonl("data/sft_books/gm_books_sft.jsonl")
assert len(gm_rich) == len(gm_sft), "Mismatch between verified rich and sft jsonl"

# Filter locked eval FENs and v3_valid FENs, group by book
by_book = defaultdict(list)
dropped_locked = 0
for rich, sft in zip(gm_rich, gm_sft):
    fk = fen4(rich.get("fen_before", ""))
    if fk in locked_fens or fk in v3_valid_fens:
        dropped_locked += 1
        continue
    # Ensure complete sentence ending and clean length
    comment = sft["messages"][-1]["content"].strip()
    if len(comment) < 45 or comment[-1] not in ".!?\"')":
        continue
    # Enrich source tag cleanly
    sft["source"] = f"gm_book:{rich.get('source', 'epub')}:{rich.get('book_title', 'unknown')[:40]}"
    by_book[rich["book_title"]].append((rich, sft))

# Cap per book, prioritizing middlegame/endgame + turning-point moves (Mistake/Blunder/Inaccuracy)
selected = []
for book, items in sorted(by_book.items()):
    # Sort so middlegame/endgame and non-trivial moves come first, with seeded shuffle within priority
    rng.shuffle(items)
    items.sort(key=lambda x: (
        0 if x[0].get("ply", 0) > 16 else 1,  # middlegame/endgame first
        0 if x[0].get("move_quality") in ("Blunder", "Mistake", "Inaccuracy") else 1,
        -min(len(x[0].get("comment", "")), 350),
    ))
    selected.extend(items[:MAX_PER_BOOK])

# Balance opening vs middlegame/endgame
opening = [x for x in selected if x[0].get("ply", 0) <= 16]
mid_end = [x for x in selected if x[0].get("ply", 0) > 16]
rng.shuffle(opening)
opening = opening[:MAX_OPENING_ROWS]

gm_pool = mid_end + opening
rng.shuffle(gm_pool)

# Split GM pool into train / valid by unique 4-field FEN (zero FEN leakage across splits)
n_val_target = int(len(gm_pool) * VALID_FRAC)
gm_valid_fens = set()
gm_train_rows = []
gm_valid_rows = []

for rich, sft in gm_pool:
    fk = fen4(rich.get("fen_before", ""))
    if len(gm_valid_rows) < n_val_target and fk not in gm_valid_fens:
        gm_valid_fens.add(fk)
        gm_valid_rows.append(sft)
    elif fk in gm_valid_fens:
        gm_valid_rows.append(sft)
    else:
        gm_train_rows.append(sft)

# Combine & shuffle
final_train = v3_train + gm_train_rows
final_valid = v3_valid + gm_valid_rows
rng.shuffle(final_train)
rng.shuffle(final_valid)

# Verify zero eval FEN overlap
train_fens = {fen4(r.get("fen_before", "")) for r in final_train if r.get("fen_before")}
valid_fens = {fen4(r.get("fen_before", "")) for r in final_valid if r.get("fen_before")}
assert len(train_fens & locked_fens) == 0, f"Eval leak in train: {len(train_fens & locked_fens)}"
assert len(valid_fens & locked_fens) == 0, f"Eval leak in valid: {len(valid_fens & locked_fens)}"

with open("data/sft_v6/train.jsonl", "w") as f:
    for r in final_train:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

with open("data/sft_v6/valid.jsonl", "w") as f:
    for r in final_valid:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Built data/sft_v6:")
print(f"  train.jsonl: {len(final_train)} rows (sft_v3 non-WH={len(v3_train)}, gm_books={len(gm_train_rows)})")
print(f"  valid.jsonl: {len(final_valid)} rows (sft_v3 non-WH={len(v3_valid)}, gm_books={len(gm_valid_rows)})")
print(f"  GM pool breakdown: mid/end={len(mid_end)}, opening={len(opening)}, dropped_locked={dropped_locked}")
print(f"  Eval FEN overlap: train={len(train_fens & locked_fens)}, valid={len(valid_fens & locked_fens)}")

src_counts = Counter(r.get("source", "?").split(":")[0] for r in final_train)
print("  Train source breakdown:")
for k, v in src_counts.most_common():
    print(f"    {k:26s}: {v:4d} ({v/len(final_train)*100:.1f}%)")
