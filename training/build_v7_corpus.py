#!/usr/bin/env python3
"""Build data/sft_v7/train.jsonl and valid.jsonl:
- 100% of sft_v3 non-Waterhorse rows (1,638 ChessQA MC/PW + 597 replay/polish/counterfactual = 2,235 train, 266 valid)
- 3,000 Stockfish 19 + ACT-Eval GM-book Grounded MC/PW rows across 500 unique GM positions (90% train = 2,700 / 10% valid = 300, split by unique FEN)
- 950 concise, sideline-citation-free GM-book Writer rows (70-240 chars, replaces noisy waterhorse_human) + 80 held-out valid
- Strictly 0 FEN overlap with locked_eval_fens.json and across train/valid
"""
import json
import os
import random
import re
from collections import Counter, defaultdict

SEED = 707
TARGET_GM_WRITER_TRAIN = 950
TARGET_GM_WRITER_VALID = 80
MC_PW_VALID_FENS = 50  # 50 of 500 unique FENs (300 rows) held out in valid

os.makedirs("data/sft_v7", exist_ok=True)
rng = random.Random(SEED)

with open("data/sft_books/locked_eval_fens.json") as f:
    locked_fens = set(json.load(f))

def fen4(fen: str) -> str:
    parts = (fen or "").strip().split()
    return " ".join(parts[:4]) if len(parts) >= 4 else ""

def load_jsonl(path: str):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

SIDELINE_RE = re.compile(
    r"(?:\b\d+\.|\.\.\.|Instead\b|Better was\b|Better than\b|\b[KQRBN][a-h]?[1-8]?x?[a-h][1-8][+#?!]|\bO-O\b)",
    re.IGNORECASE,
)

# 1. Load sft_v3 (excluding noisy waterhorse_human)
v3_train = [r for r in load_jsonl("data/sft_v3/train.jsonl") if not r.get("source", "").startswith("waterhorse_human")]
v3_valid = [r for r in load_jsonl("data/sft_v3/valid.jsonl") if not r.get("source", "").startswith("waterhorse_human")]
v3_train_fens = {fen4(r.get("fen_before", "")) for r in v3_train if r.get("fen_before")}
v3_valid_fens = {fen4(r.get("fen_before", "")) for r in v3_valid if r.get("fen_before")}

# 2. Load 3,000 GM-book MC/PW rows grouped by unique 4-field FEN
mc_pw_rows = load_jsonl("data/sft_books/gm_books_mc_pw.jsonl")
by_fen = defaultdict(list)
for r in mc_pw_rows:
    fk = fen4(r.get("fen_before", ""))
    assert fk not in locked_fens and fk not in v3_valid_fens, f"Unexpected overlap for {fk}"
    by_fen[fk].append(r)

all_mc_pw_fens = sorted(by_fen.keys())
rng.shuffle(all_mc_pw_fens)
val_eligible_mc_pw = [fk for fk in all_mc_pw_fens if fk not in v3_train_fens]
val_mc_pw_fens = set(val_eligible_mc_pw[:MC_PW_VALID_FENS])
train_mc_pw_fens = set(all_mc_pw_fens) - val_mc_pw_fens

gm_mc_pw_train = [r for fk in train_mc_pw_fens for r in by_fen[fk]]
gm_mc_pw_valid = [r for fk in val_mc_pw_fens for r in by_fen[fk]]

# 3. Load concise citation-free GM-book Writer rows (disjoint from MC/PW FENs, valid FENs, locked FENs)
gm_rich = load_jsonl("data/sft_books/gm_books_verified.jsonl")
gm_sft = load_jsonl("data/sft_books/gm_books_sft.jsonl")
assert len(gm_rich) == len(gm_sft), f"Length mismatch: {len(gm_rich)} vs {len(gm_sft)}"
excluded_writer_fens = locked_fens | v3_valid_fens | set(all_mc_pw_fens)

concise_gm = []
for rich, sft in zip(gm_rich, gm_sft):
    fk = fen4(rich.get("fen_before", ""))
    if fk in excluded_writer_fens:
        continue
    c = sft["messages"][-1]["content"].strip()
    if not (70 <= len(c) <= 240) or c[-1] not in ".!?\"')":
        continue
    if SIDELINE_RE.search(c):
        continue
    sft["source"] = f"gm_writer:{rich.get('source', 'epub')}:{rich.get('book_title', 'unknown')[:35]}"
    concise_gm.append((rich, sft))

print(f"Eligible concise citation-free GM Writer rows: {len(concise_gm)}")
if len(concise_gm) < 700:
    raise RuntimeError(f"Too few eligible GM Writer rows: {len(concise_gm)} < 700")

rng.shuffle(concise_gm)
concise_gm.sort(key=lambda x: 0 if x[0].get("ply", 0) > 16 else 1)

writer_valid_fens = set()
gm_writer_valid = []
gm_writer_train = []
for rich, sft in concise_gm:
    fk = fen4(rich.get("fen_before", ""))
    if len(gm_writer_valid) < TARGET_GM_WRITER_VALID and fk not in writer_valid_fens and fk not in v3_train_fens:
        writer_valid_fens.add(fk)
        gm_writer_valid.append(sft)
    elif fk not in writer_valid_fens and len(gm_writer_train) < TARGET_GM_WRITER_TRAIN:
        gm_writer_train.append(sft)

# 4. Combine, shuffle, verify zero overlap
final_train = v3_train + gm_mc_pw_train + gm_writer_train
final_valid = v3_valid + gm_mc_pw_valid + gm_writer_valid
rng.shuffle(final_train)
rng.shuffle(final_valid)

train_fens = {fen4(r.get("fen_before", "")) for r in final_train if r.get("fen_before")}
valid_fens = {fen4(r.get("fen_before", "")) for r in final_valid if r.get("fen_before")}
assert len(train_fens & locked_fens) == 0, "Eval leak in train!"
assert len(valid_fens & locked_fens) == 0, "Eval leak in valid!"
assert len(train_fens & valid_fens) == 0, f"Train/valid FEN overlap: {len(train_fens & valid_fens)}"

with open("data/sft_v7/train.jsonl", "w") as f:
    for r in final_train:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open("data/sft_v7/valid.jsonl", "w") as f:
    for r in final_valid:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Built data/sft_v7:")
print(f"  train.jsonl: {len(final_train)} rows (sft_v3={len(v3_train)}, gm_mc_pw={len(gm_mc_pw_train)}, gm_writer={len(gm_writer_train)})")
print(f"  valid.jsonl: {len(final_valid)} rows (sft_v3={len(v3_valid)}, gm_mc_pw={len(gm_mc_pw_valid)}, gm_writer={len(gm_writer_valid)})")
print(f"  Eval overlap: train=0, valid=0 | Train/Valid FEN overlap: 0")
src_counts = Counter(r.get("source", "?").split(":")[0] for r in final_train)
for k, v in src_counts.most_common():
    print(f"    {k:26s}: {v:4d} ({v/len(final_train)*100:.1f}%)")
