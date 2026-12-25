#!/usr/bin/env python3
"""Empirically probe stratified sample PDFs for text extractability, font garbling, and move-comment density."""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

import chess
import fitz  # pymupdf

PDF_DIR = Path("data/books_gdrive/pdf_sample")
OUT_JSON = Path("data/sft_books/pdf_sample_probe.json")

MOVE_NUM_SAN_RE = re.compile(
    r"\b\d{1,3}\.\s*(?:\.\.\.\s*)?(?:[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|O-O-O|O-O|0-0-0|0-0)"
)
SAN_PIECE_RE = re.compile(r"\b[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?\b")
UNICODE_FIG_RE = re.compile(r"[\u2654-\u265f]")
PUA_RE = re.compile(r"[\uf000-\uf8ff]")
GARBLED_PIECE_RE = re.compile(
    r"[£¢¤¥§©®«»¶†‡°±²³µ¼½¾¿¦¨¬¯´¸¹ºÐÑ×ØÝÞßàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿ]\s*x?[a-h][1-8]"
)
CHESS_FONT_RE = re.compile(
    r"(chess|figur|inform|merida|alpha|linar|caso|berlin|fritz|marq|skak|zurich|cb_|diag|algeb|hastings|mayfair|gambit|everyman|nic)",
    re.IGNORECASE,
)

# For legality probe: find move tokens inside a page text
TOKEN_RE = re.compile(
    r"(\b\d{1,3}\.(?:\.\.)?|\b(?:O-O-O|O-O|0-0-0|0-0)\b|\b[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#!?]*\b)"
)
STRIP_ANNOT_RE = re.compile(r"[!?]+$")


def normalize_san(tok: str) -> str:
    t = STRIP_ANNOT_RE.sub("", tok.strip())
    if t == "0-0-0":
        return "O-O-O"
    if t == "0-0":
        return "O-O"
    return t


def normalize_figurines(text: str) -> str:
    # Map standard Unicode white/black chess figurines to SAN letters for probing
    fig_map = {
        "\u2654": "K",
        "\u2655": "Q",
        "\u2656": "R",
        "\u2657": "B",
        "\u2658": "N",
        "\u2659": "",
        "\u265a": "K",
        "\u265b": "Q",
        "\u265c": "R",
        "\u265d": "B",
        "\u265e": "N",
        "\u265f": "",
    }
    return "".join(fig_map.get(ch, ch) for ch in text)


def probe_page_mainline_legality(text: str) -> dict:
    """Quickly parse mainline games starting from '1. <move>' on a single page."""
    clean = normalize_figurines(text)
    clean = re.sub(r"\s+", " ", clean)

    # Locate candidate game starts "1. "
    starts = [m.start() for m in re.finditer(r"(?<!\d)1\.\s*(?:[a-h][2-4]|[RN][a-h][1-3]|[a-h][1-8])", clean)]
    games_started = 0
    total_legal_plies = 0
    longest_chain = 0
    comment_pairs = 0

    for start_pos in starts[:6]:
        board = chess.Board()
        pos = start_pos
        chain_plies = 0
        last_move_end = pos
        game_started = False

        # Walk tokens greedily; allow prose between moves up to 900 chars if next token is legal
        for m in TOKEN_RE.finditer(clean, pos):
            if m.start() - last_move_end > 950 and game_started:
                break
            tok = m.group(1)
            # Ignore pure move numbers
            if re.match(r"^\d+\.(?:\.\.)?$", tok):
                continue
            cand = normalize_san(tok)
            try:
                move = board.parse_san(cand)
            except ValueError:
                # Could be a stray token in prose (e.g. "a1" or "e4" reference); skip only if already in game
                if not game_started:
                    break
                continue

            if game_started:
                between = clean[last_move_end : m.start()].strip()
                # Strip leading move number like "12. " or "12..."
                between = re.sub(r"^\d+\.\s*(?:\.\.\.\s*)?", "", between).strip()
                between = re.sub(r"\s*\d+\.\s*(?:\.\.\.\s*)?$", "", between).strip()
                if 45 <= len(between) <= 900 and len(between.split()) >= 8:
                    comment_pairs += 1
            else:
                game_started = True
                games_started += 1

            board.push(move)
            chain_plies += 1
            total_legal_plies += 1
            last_move_end = m.end()
            if chain_plies >= 120:
                break

        if chain_plies > longest_chain:
            longest_chain = chain_plies

    return {
        "games_started": games_started,
        "legal_plies": total_legal_plies,
        "longest_chain": longest_chain,
        "comment_pairs": comment_pairs,
    }


def classify_pdf(chars_per_page: float, full_page_img_ratio: float) -> str:
    if chars_per_page < 100:
        return "image_scan"
    if full_page_img_ratio >= 0.50:
        return "ocr_layer"
    if chars_per_page > 400:
        return "native_text"
    return "sparse_text"


def probe_pdf(pdf_path: Path) -> dict:
    doc = fitz.open(pdf_path)
    n_pages = len(doc)
    size_mb = round(pdf_path.stat().st_size / (1024 * 1024), 2)

    page_texts: list[str] = []
    page_char_counts: list[int] = []
    full_page_img_pages = 0
    chess_font_names: set[str] = set()
    all_font_names: set[str] = set()

    for i, page in enumerate(doc):
        txt = page.get_text("text") or ""
        page_texts.append(txt)
        page_char_counts.append(len(txt.strip()))

        page_area = max(page.rect.width * page.rect.height, 1.0)
        has_full_img = False
        try:
            for info in page.get_image_info(xrefs=False):
                bbox = fitz.Rect(info["bbox"])
                cov = (bbox.width * bbox.height) / page_area
                if cov >= 0.50:
                    has_full_img = True
                    break
        except Exception:
            pass
        if has_full_img:
            full_page_img_pages += 1

        if i < 20 or i % 25 == 0:
            try:
                for font in page.get_fonts():
                    fname = font[3] or ""
                    if fname:
                        all_font_names.add(fname)
                        if CHESS_FONT_RE.search(fname):
                            chess_font_names.add(fname)
            except Exception:
                pass

    total_chars = sum(page_char_counts)
    chars_per_page = total_chars / max(n_pages, 1)
    median_chars = statistics.median(page_char_counts) if page_char_counts else 0
    pct_pages_ge100 = sum(1 for c in page_char_counts if c >= 100) / max(n_pages, 1)
    pct_pages_ge400 = sum(1 for c in page_char_counts if c >= 400) / max(n_pages, 1)
    full_img_ratio = full_page_img_pages / max(n_pages, 1)

    classification = classify_pdf(chars_per_page, full_img_ratio)

    full_text = "\n".join(page_texts)
    move_num_matches = len(MOVE_NUM_SAN_RE.findall(full_text))
    san_piece_matches = len(SAN_PIECE_RE.findall(full_text))
    unicode_fig_matches = len(UNICODE_FIG_RE.findall(full_text))
    pua_matches = len(PUA_RE.findall(full_text))
    garbled_matches = len(GARBLED_PIECE_RE.findall(full_text))

    # Extract a short sample of garbled matches if any
    garbled_examples = list(dict.fromkeys(GARBLED_PIECE_RE.findall(full_text)))[:8]

    # Sample up to 10 pages between 15% and 85% for python-chess legality probe
    legality_probe = {
        "pages_probed": 0,
        "games_started": 0,
        "total_legal_plies": 0,
        "max_legal_chain": 0,
        "estimated_comment_pairs_on_probed_pages": 0,
        "extrapolated_comment_pairs_book": 0.0,
    }
    if chars_per_page >= 100 and n_pages > 0:
        lo = int(n_pages * 0.15)
        hi = max(lo + 1, int(n_pages * 0.85))
        span = hi - lo
        n_probe = min(10, span)
        step = max(span / n_probe, 1)
        indices = sorted({min(n_pages - 1, int(lo + k * step)) for k in range(n_probe)})

        for idx in indices:
            res = probe_page_mainline_legality(page_texts[idx])
            legality_probe["pages_probed"] += 1
            legality_probe["games_started"] += res["games_started"]
            legality_probe["total_legal_plies"] += res["legal_plies"]
            legality_probe["max_legal_chain"] = max(
                legality_probe["max_legal_chain"], res["longest_chain"]
            )
            legality_probe["estimated_comment_pairs_on_probed_pages"] += res["comment_pairs"]

        if legality_probe["pages_probed"] > 0:
            rate = (
                legality_probe["estimated_comment_pairs_on_probed_pages"]
                / legality_probe["pages_probed"]
            )
            legality_probe["extrapolated_comment_pairs_book"] = round(rate * n_pages, 1)

    # Grab a short move snippet around the first move-number match for human verification
    snippet = ""
    m_snip = MOVE_NUM_SAN_RE.search(full_text)
    if m_snip:
        s = max(0, m_snip.start() - 20)
        e = min(len(full_text), m_snip.end() + 120)
        snippet = re.sub(r"\s+", " ", full_text[s:e]).strip()

    font_garbled_flag = (pua_matches > 20) or (
        garbled_matches > 30 and garbled_matches > 0.05 * max(san_piece_matches, 1)
    )

    doc.close()
    return {
        "file": pdf_path.name,
        "size_mb": size_mb,
        "pages": n_pages,
        "total_chars": total_chars,
        "chars_per_page": round(chars_per_page, 1),
        "median_chars_per_page": round(median_chars, 1),
        "pct_pages_ge100": round(pct_pages_ge100 * 100, 1),
        "pct_pages_ge400": round(pct_pages_ge400 * 100, 1),
        "full_page_img_ratio_pct": round(full_img_ratio * 100, 1),
        "classification": classification,
        "chess_notation": {
            "move_num_san_matches": move_num_matches,
            "san_piece_matches": san_piece_matches,
            "unicode_figurine_matches": unicode_fig_matches,
            "pua_char_matches": pua_matches,
            "garbled_piece_matches": garbled_matches,
            "garbled_examples": garbled_examples,
            "font_garbled_flag": font_garbled_flag,
            "chess_fonts_detected": sorted(chess_font_names)[:10],
            "total_fonts_sampled": len(all_font_names),
        },
        "legality_probe": legality_probe,
        "sample_snippet": snippet[:160],
    }


def main() -> None:
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No .pdf files found in {PDF_DIR}")

    results = []
    for p in pdf_files:
        print(f"Probing {p.name} ...")
        results.append(probe_pdf(p))

    summary = {
        "sample_count": len(results),
        "by_classification": {
            cls: sum(1 for r in results if r["classification"] == cls)
            for cls in ["native_text", "ocr_layer", "sparse_text", "image_scan"]
        },
        "font_garbled_count": sum(1 for r in results if r["chess_notation"]["font_garbled_flag"]),
        "results": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 125)
    print(
        f"{'File':42s} | {'MB':>5s} | {'Pgs':>4s} | {'Ch/Pg':>6s} | {'Img%':>5s} | "
        f"{'Class':11s} | {'Garb':>5s} | {'PUA':>5s} | {'SAN':>6s} | {'EstPair':>7s}"
    )
    print("-" * 125)
    for r in results:
        cn = r["chess_notation"]
        lp = r["legality_probe"]
        print(
            f"{r['file'][:42]:42s} | {r['size_mb']:5.1f} | {r['pages']:4d} | "
            f"{r['chars_per_page']:6.0f} | {r['full_page_img_ratio_pct']:5.1f} | "
            f"{r['classification']:11s} | {cn['garbled_piece_matches']:5d} | "
            f"{cn['pua_char_matches']:5d} | {cn['san_piece_matches']:6d} | "
            f"{lp['extrapolated_comment_pairs_book']:7.1f}"
        )


if __name__ == "__main__":
    main()
