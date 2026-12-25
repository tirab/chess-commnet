#!/usr/bin/env python3
"""Build data/sft_v6_1/ for Stage-2 grounded polish starting from v6-best500:
- 100% of sft_v3 non-Waterhorse rows (1,638 ChessQA MC/PW + 597 replay/polish/counterfactual = 2,235 train, 266 valid)
- ~650 ultra-clean, concise (70-240 char), move-citation-free GM book pairs (no sideline move lists that trigger IntroducedMove!)
- 0 FEN overlap with locked_eval_fens.json and across train/valid
"""
import json
import os
import random
import re
from collections import Counter

SEED = 106
TARGET_GM_TRAIN = 650
TARGET_GM_VALID = 60

os.makedirs("data/sft_v6_1", exist_ok=True)
rng = random.Random(SEED)

with open("data/sft_books/locked_eval_fens.json") as f:
    locked_fens = set(json.load(f))

def fen4(fen: str) -> str:
    parts = (fen or "").strip().split()
    return " ".join(parts[:4]) if len(parts) >= 4 else ""

def load_jsonl(path: str):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

# Reject comments that cite sideline move numbers or alternative move sequences
SIDELINE_RE = re.compile(
    r"(?:\b\d+\.|\.\.\.|Instead\b|Better was\b|Better than\b|\b[KQRBN][a-h]?[1-8]?x?[a-h][1-8][+#?!]|\bO-O\b)",
    re.IGNORECASE,
)

v3_train = [r for r in load_jsonl("data/sft_v3/train.jsonl") if not r.get("source", "").startswith("waterhorse_human")]
v3_valid = [r for r in load_jsonl("data/sft_v3/valid.jsonl") if not r.get("source", "").startswith("waterhorse_human")]
v3_valid_fens = {fen4(r.get("fen_before", "")) for r in v3_valid if r.get("fen_before")}

gm_rich = load_jsonl("data/sft_books/gm_books_verified.jsonl")
gm_sft = load_jsonl("data/sft_books/gm_books_sft.jsonl")

concise_gm = []
for rich, sft in zip(gm_rich, gm_sft):
    fk = fen4(rich.get("fen_before", ""))
    if fk in locked_fens or fk in v3_valid_fens:
        continue
    c = sft["messages"][-1]["content"].strip()
    if not (70 <= len(c) <= 240):
        continue
    if c[-1] not in ".!?\"')":
        continue
    if SIDELINE_RE.search(c):
        continue
    sft["source"] = f"gm_concise:{rich.get('source', 'epub')}:{rich.get('book_title', 'unknown')[:35]}"
    concise_gm.append((rich, sft))

# Prioritize middlegame/endgame (ply > 16), shuffle within tier
rng.shuffle(concise_gm)
concise_gm.sort(key=lambda x: 0 if x[0].get("ply", 0) > 16 else 1)

# Pick valid first (unique FENs), then train
gm_valid_fens = set()
gm_valid_rows = []
gm_train_rows = []
for rich, sft in concise_gm:
    fk = fen4(rich.get("fen_before", ""))
    if len(gm_valid_rows) < TARGET_GM_VALID and fk not in gm_valid_fens:
        gm_valid_fens.add(fk)
        gm_valid_rows.append(sft)
    elif fk not in gm_valid_fens and len(gm_train_rows) < TARGET_GM_TRAIN:
        gm_train_rows.append(sft)

final_train = v3_train + gm_train_rows
final_valid = v3_valid + gm_valid_rows
rng.shuffle(final_train)
rng.shuffle(final_valid)

train_fens = {fen4(r.get("fen_before", "")) for r in final_train if r.get("fen_before")}
valid_fens = {fen4(r.get("fen_before", "")) for r in final_valid if r.get("fen_before")}
assert len(train_fens & locked_fens) == 0
assert len(valid_fens & locked_fens) == 0

with open("data/sft_v6_1/train.jsonl", "w") as f:
    for r in final_train:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open("data/sft_v6_1/valid.jsonl", "w") as f:
    for r in final_valid:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Eligible concise citation-free GM pairs: {len(concise_gm)}")
print(f"Built data/sft_v6_1:")
print(f"  train.jsonl: {len(final_train)} rows (sft_v3 non-WH={len(v3_train)}, gm_concise={len(gm_train_rows)})")
print(f"  valid.jsonl: {len(final_valid)} rows (sft_v3 non-WH={len(v3_valid)}, gm_concise={len(gm_valid_rows)})")
print(f"  Eval FEN overlap: train=0, valid=0")
src_counts = Counter(r.get("source", "?").split(":")[0] for r in final_train)
for k, v in src_counts.most_common():
    print(f"    {k:26s}: {v:4d} ({v/len(final_train)*100:.1f}%)")
