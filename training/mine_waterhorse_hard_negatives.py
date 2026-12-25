#!/usr/bin/env python3
"""
Mine 4-tier synthetic ChessQA-style hard negatives (`easy_random`, `keyword`,
`piece_stage`, `embedding`) from clean 3rd-person analytical GM comments in
`data/sft_v2/{train,valid}.jsonl` (Waterhorse/chess_data).

Enforces 0 FEN overlap against all locked Stratified n=120 ChessQA + Lichess-30
eval FENs, and writes `data/sft_v5/waterhorse_synthetic_semantic.json` for
Stockfish 19 PositionFactSheet enrichment in Rust.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from build_v3_corpus import fen_key, load_locked_eval_fens

FIRST_PERSON_RE = re.compile(r"\b(i|my|me|we|our|myself)\b", re.I)
CHESS_TERMS_RE = re.compile(
    r"\b(white|black|king|queen|rook|bishop|knight|pawn|center|centre|file|diagonal|"
    r"square|attack|defen\w*|threat\w*|pin\w*|fork\w*|sacrific\w*|endgame|opening|"
    r"castl\w*|tempo|initiative|counterplay|advantage|position|structure|outpost|"
    r"exchange|trade|check\w*|mate\w*|blunder|mistake|weakness|control|develop\w*|"
    r"active|passive|kingside|queenside|passed|doubled|isolated|rank|tactic\w*)\b",
    re.I,
)
WORD_RE = re.compile(r"[a-z]{3,}", re.I)
STOPWORDS = {
    "the", "and", "that", "this", "with", "for", "from", "but", "not", "are", "was",
    "were", "have", "has", "had", "will", "would", "could", "should", "can", "into",
    "out", "about", "there", "their", "then", "than", "also", "very", "just", "more",
    "most", "some", "any", "all", "its", "his", "her", "only", "now", "here", "after",
    "before", "when", "where", "which", "while", "what", "who", "how", "why", "too",
}


def moved_piece_from_san(san: str) -> str:
    s = san.strip()
    if s.startswith("O-O"):
        return "King"
    if s and s[0] in "KQRBN":
        return {"K": "King", "Q": "Queen", "R": "Rook", "B": "Bishop", "N": "Knight"}[s[0]]
    return "Pawn"


def phase_from_fen(fen: str) -> str:
    parts = fen.split()
    board = parts[0] if parts else ""
    fullmove = int(parts[5]) if len(parts) >= 6 and parts[5].isdigit() else 15
    weights = {"q": 9, "r": 5, "b": 3, "n": 3}
    mat = sum(weights.get(ch.lower(), 0) for ch in board)
    if mat <= 26:
        return "Endgame"
    if fullmove <= 10 and mat >= 54:
        return "Opening"
    return "Middlegame"


def extract_features(text: str) -> Counter[str]:
    low = text.lower()
    words = [w for w in WORD_RE.findall(low) if w not in STOPWORDS]
    feats: Counter[str] = Counter()
    for w in words:
        feats[f"w:{w}"] += 1
    for a, b in zip(words, words[1:]):
        feats[f"b:{a}_{b}"] += 1
    # Character 4-grams capture morphological & phrase similarity closely like dense embeddings
    compact = re.sub(r"\s+", " ", low)
    for i in range(max(0, len(compact) - 3)):
        feats[f"c:{compact[i:i+4]}"] += 1
    return feats


def extract_keywords(text: str) -> set[str]:
    return {m.group(0).lower() for m in CHESS_TERMS_RE.finditer(text)}


def cosine_sim(v1: dict[str, float], n1: float, v2: dict[str, float], n2: float) -> float:
    if n1 <= 0.0 or n2 <= 0.0:
        return 0.0
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    dot = sum(val * v2.get(k, 0.0) for k, val in v1.items())
    return dot / (n1 * n2)


def main() -> int:
    root = Path(".")
    out_dir = root / "data/sft_v5"
    out_dir.mkdir(parents=True, exist_ok=True)
    locked = load_locked_eval_fens(root)

    # 1. Load clean 3rd-person analytical Waterhorse GM comments (deduplicated by fen_key + comment)
    pool: list[dict] = []
    seen_fens: set[str] = set()
    seen_texts: set[str] = set()

    for split in ("train.jsonl", "valid.jsonl"):
        p = root / "data/sft_v2" / split
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if not obj.get("source", "").startswith("waterhorse_human"):
                continue
            fen = obj.get("fen_before", "").strip()
            san = obj.get("move_san", "").strip()
            txt = obj["messages"][-1]["content"].strip()
            if not fen or not san or not txt:
                continue
            fk = fen_key(fen)
            if fen in locked or fk in locked:
                continue
            if not (65 <= len(txt) <= 380):
                continue
            if FIRST_PERSON_RE.search(txt):
                continue
            if len(CHESS_TERMS_RE.findall(txt)) < 2:
                continue
            if fk in seen_fens or txt.lower() in seen_texts:
                continue
            seen_fens.add(fk)
            seen_texts.add(txt.lower())
            pool.append(
                {
                    "id": obj.get("source", f"wh:{len(pool)}"),
                    "fen": fen,
                    "move_san": san,
                    "comment": txt,
                    "piece": moved_piece_from_san(san),
                    "phase": phase_from_fen(fen),
                    "keywords": extract_keywords(txt),
                    "raw_feats": extract_features(txt),
                }
            )

    n = len(pool)
    print(f"Extracted {n} clean, leak-free Waterhorse GM positions (0 eval overlaps).")

    # 2. Build TF-IDF vectors for embedding-tier nearest-neighbor mining
    df: Counter[str] = Counter()
    for item in pool:
        for feat in item["raw_feats"]:
            df[feat] += 1

    vecs: list[dict[str, float]] = []
    norms: list[float] = []
    for item in pool:
        vec = {
            k: (1.0 + math.log(cnt)) * math.log((n + 1.0) / (df[k] + 1.0))
            for k, cnt in item["raw_feats"].items()
        }
        norm = math.sqrt(sum(v * v for v in vec.values()))
        vecs.append(vec)
        norms.append(norm)

    # 3. For each position, mine 4 tiers of 3 distractors each (mirroring ChessQA)
    rng = random.Random(2026)
    letters = ["A", "B", "C", "D"]
    synthetic_items: list[dict] = []

    for idx, item in enumerate(pool):
        others = [j for j in range(n) if j != idx]

        # Precompute cosine & keyword Jaccard against all other items
        sim_scores = []
        kw_scores = []
        kw_i = item["keywords"]
        for j in others:
            s = cosine_sim(vecs[idx], norms[idx], vecs[j], norms[j])
            sim_scores.append((s, j))
            kw_j = pool[j]["keywords"]
            inter = len(kw_i & kw_j)
            union = max(1, len(kw_i | kw_j))
            kw_scores.append((inter / union, inter, j))

        # Tier 1: easy_random (3 random distractors)
        easy_d = rng.sample(others, 3)

        # Tier 2: keyword (top lexical/chess-keyword overlap, excluding near-duplicate >0.85)
        kw_scores.sort(key=lambda x: (x[0], x[1]), reverse=True)
        kw_d = [j for _, _, j in kw_scores[:10] if cosine_sim(vecs[idx], norms[idx], vecs[j], norms[j]) < 0.85][:3]
        if len(kw_d) < 3:
            kw_d = [j for _, _, j in kw_scores[:3]]

        # Tier 3: piece_stage (same moved piece AND same game phase, ranked by similarity)
        same_ps = [
            (cosine_sim(vecs[idx], norms[idx], vecs[j], norms[j]), j)
            for j in others
            if pool[j]["piece"] == item["piece"] and pool[j]["phase"] == item["phase"]
        ]
        if len(same_ps) < 3:
            same_ps = [
                (cosine_sim(vecs[idx], norms[idx], vecs[j], norms[j]), j)
                for j in others
                if pool[j]["piece"] == item["piece"] or pool[j]["phase"] == item["phase"]
            ]
        same_ps.sort(reverse=True)
        ps_d = [j for s, j in same_ps if s < 0.85][:3]
        if len(ps_d) < 3:
            ps_d = [j for _, j in same_ps[:3]]

        # Tier 4: embedding (top-3 cosine nearest neighbors)
        sim_scores.sort(reverse=True)
        emb_d = [j for s, j in sim_scores if s < 0.85][:3]
        if len(emb_d) < 3:
            emb_d = [j for _, j in sim_scores[:3]]

        for tier_name, dist_idxs in [
            ("easy_random", easy_d),
            ("keyword", kw_d),
            ("piece_stage", ps_d),
            ("embedding", emb_d),
        ]:
            opts = [(True, item["comment"])] + [(False, pool[j]["comment"]) for j in dist_idxs]
            rng.shuffle(opts)
            gold_letter = letters[[is_g for is_g, _ in opts].index(True)]
            opts_block = "\n".join(f"{letters[k]}. {txt}" for k, (_, txt) in enumerate(opts))
            question = (
                f"Given the chess position (FEN): {item['fen']}\n"
                f"A player makes the move: {item['move_san']}\n\n"
                f"Which of the following commentary options best describes this move?\n\n"
                f"Options:\n{opts_block}"
            )
            synthetic_items.append(
                {
                    "task_id": f"wh_syn_{tier_name}_{idx:04d}",
                    "tier": tier_name,
                    "fen": item["fen"],
                    "move_san": item["move_san"],
                    "question": question,
                    "correct_answer": gold_letter,
                }
            )

    out_path = out_dir / "waterhorse_synthetic_semantic.json"
    out_path.write_text(json.dumps(synthetic_items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(synthetic_items)} synthetic 4-tier items to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
