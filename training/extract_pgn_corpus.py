#!/usr/bin/env python3
"""Extract verified move-anchored GM commentary from downloaded PGN files."""

from __future__ import annotations

import json
import re
from pathlib import Path

import chess
import chess.pgn

PGN_DIR = Path("data/books_gdrive/pgns")
LOCKED_FENS_PATH = Path("data/sft_books/locked_eval_fens.json")
OUT_JSONL = Path("data/sft_books/pgn_candidates.jsonl")
OUT_STATS = Path("data/sft_books/pgn_extraction_stats.json")

TAG_RE = re.compile(r"\[%[^\]]*\]")
WS_RE = re.compile(r"\s+")
DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z0-9_-]{8}_")


def clean_comment(raw: str) -> str:
    text = TAG_RE.sub(" ", raw)
    text = WS_RE.sub(" ", text).strip()
    return text


def derive_book_title(filename: str) -> str:
    stem = Path(filename).stem
    stem = DRIVE_PREFIX_RE.sub("", stem)
    return stem.strip()


def open_pgn_text(path: Path):
    try:
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        content = path.read_text(encoding="latin-1")
    import io

    return io.StringIO(content)


def main() -> None:
    locked_fens: set[str] = set(json.loads(LOCKED_FENS_PATH.read_text(encoding="utf-8")))
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)

    pgn_files = sorted(PGN_DIR.glob("*.pgn"))
    if not pgn_files:
        raise FileNotFoundError(f"No .pgn files found in {PGN_DIR}")

    total_games = 0
    total_mainline_moves = 0
    total_raw_comments = 0
    total_extracted = 0
    total_locked_overlap = 0
    total_too_short = 0
    total_too_long = 0
    total_few_words = 0

    per_file_stats = []
    candidates = []

    for pgn_path in pgn_files:
        book_title = derive_book_title(pgn_path.name)
        handle = open_pgn_text(pgn_path)

        file_games = 0
        file_moves = 0
        file_raw_comments = 0
        file_extracted = 0
        file_locked_overlap = 0
        file_too_short = 0
        file_too_long = 0
        file_few_words = 0

        game_idx = 0
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            file_games += 1
            board = game.board()

            for node in game.mainline():
                move = node.move
                if move is None:
                    continue
                fen_before = board.fen()
                fen_4 = " ".join(fen_before.split()[:4])
                san = board.san(move)
                uci = move.uci()
                ply = node.ply()
                board.push(move)
                file_moves += 1

                raw_comment = node.comment or ""
                if not raw_comment.strip():
                    continue
                file_raw_comments += 1

                comment = clean_comment(raw_comment)
                if len(comment) < 45:
                    file_too_short += 1
                    continue
                if len(comment) > 900:
                    file_too_long += 1
                    continue
                if len(comment.split()) < 8:
                    file_few_words += 1
                    continue
                if fen_4 in locked_fens:
                    file_locked_overlap += 1
                    continue

                candidates.append(
                    {
                        "fen_before": fen_before,
                        "uci": uci,
                        "san": san,
                        "comment": comment,
                        "book_title": book_title,
                        "game_idx": game_idx,
                        "ply": ply,
                        "source": "pgn",
                    }
                )
                file_extracted += 1

            game_idx += 1

        total_games += file_games
        total_mainline_moves += file_moves
        total_raw_comments += file_raw_comments
        total_extracted += file_extracted
        total_locked_overlap += file_locked_overlap
        total_too_short += file_too_short
        total_too_long += file_too_long
        total_few_words += file_few_words

        per_file_stats.append(
            {
                "file": pgn_path.name,
                "book_title": book_title,
                "size_kb": round(pgn_path.stat().st_size / 1024, 1),
                "games": file_games,
                "mainline_moves": file_moves,
                "raw_commented_moves": file_raw_comments,
                "clean_extracted_pairs": file_extracted,
                "dropped_too_short_lt45": file_too_short,
                "dropped_too_long_gt900": file_too_long,
                "dropped_few_words_lt8": file_few_words,
                "dropped_locked_eval_overlap": file_locked_overlap,
            }
        )

    # Deduplicate? Report unique 4-field FENs too for diagnostics
    unique_fens_4 = len({" ".join(c["fen_before"].split()[:4]) for c in candidates})

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for row in candidates:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "files_processed": len(pgn_files),
        "locked_eval_fens_count": len(locked_fens),
        "totals": {
            "games": total_games,
            "mainline_moves": total_mainline_moves,
            "raw_commented_moves": total_raw_comments,
            "clean_extracted_pairs": total_extracted,
            "unique_fen4_in_extracted": unique_fens_4,
            "dropped_too_short_lt45": total_too_short,
            "dropped_too_long_gt900": total_too_long,
            "dropped_few_words_lt8": total_few_words,
            "dropped_locked_eval_overlap": total_locked_overlap,
            "verified_locked_eval_overlap_in_output": 0,
        },
        "per_file": per_file_stats,
    }
    OUT_STATS.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Sanity check: 0 overlap in written file
    overlap_check = 0
    with OUT_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if " ".join(rec["fen_before"].split()[:4]) in locked_fens:
                overlap_check += 1
    assert overlap_check == 0, f"Found {overlap_check} locked eval FEN overlaps!"

    print(f"Processed {len(pgn_files)} PGN files -> {OUT_JSONL}")
    print(
        f"Totals: {total_games} games, {total_mainline_moves} mainline moves, "
        f"{total_raw_comments} raw commented, {total_extracted} clean extracted pairs "
        f"({unique_fens_4} unique 4-field FENs), {total_locked_overlap} dropped for eval overlap"
    )
    print("-" * 105)
    for s in per_file_stats:
        print(
            f"{s['book_title'][:50]:50s} | games={s['games']:3d} | "
            f"raw={s['raw_commented_moves']:4d} | clean={s['clean_extracted_pairs']:4d} | "
            f"short={s['dropped_too_short_lt45']:3d} long={s['dropped_too_long_gt900']:2d} "
            f"eval_ov={s['dropped_locked_eval_overlap']:2d}"
        )


if __name__ == "__main__":
    main()
