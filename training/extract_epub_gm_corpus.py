#!/usr/bin/env python3
"""Extract a high-precision, move-anchored GM commentary dataset from chess EPUBs.

Outputs:
  - data/sft_books/epub_candidates.jsonl
  - data/sft_books/epub_extraction_stats.json
"""

from __future__ import annotations

import json
import os
import re
import time
import warnings
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import chess
from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

EPUB_DIR = Path("data/books_gdrive/epubs")
LOCKED_FENS_PATH = Path("data/sft_books/locked_eval_fens.json")
OUT_JSONL = Path("data/sft_books/epub_candidates.jsonl")
OUT_STATS = Path("data/sft_books/epub_extraction_stats.json")

# Verified inline piece-image filename -> SAN piece letter mappings.
# Keys are lowercased basenames without path.
IMG_PIECE_MAP: dict[str, str] = {
    # Fischer - My 60 Memorable Games
    "king.jpg": "K",
    "queen.jpg": "Q",
    "rook.jpg": "R",
    "bis.jpg": "B",
    "hars.jpg": "N",
    # Soltis - 100 Chess Master Trade Secrets
    "kniw1.jpg": "K",
    "quew.jpg": "Q",
    "bishw.jpg": "B",
    "kniw.jpg": "N",
    # Littlewood - Chess Tactics
    "bishop.jpg": "B",
    "knight.jpg": "N",
    # Edward Lasker - The Complete Self Tutor
    "k.jpg": "K",
    "q.jpg": "Q",
    "ele.jpg": "R",
    "s.jpg": "B",
    "h.jpg": "N",
    # Occasional png variants
    "king.png": "K",
    "queen.png": "Q",
    "rook.png": "R",
    "bishop.png": "B",
    "knight.png": "N",
    "q.png": "Q",
}

UNICODE_FIGURINE_MAP = str.maketrans({
    "\u2654": "K",  # ♔
    "\u2655": "Q",  # ♕
    "\u2656": "R",  # ♖
    "\u2657": "B",  # ♗
    "\u2658": "N",  # ♘
    "\u2659": "",   # ♙
    "\u265a": "K",  # ♚
    "\u265b": "Q",  # ♛
    "\u265c": "R",  # ♜
    "\u265d": "B",  # ♝
    "\u265e": "N",  # ♞
    "\u265f": "",   # ♟
    "\u00d7": "x",  # ×
    "\u00a0": " ",  # nbsp
    "\u2009": " ",  # thin space
    "\u2002": " ",
    "\u2003": " ",
    "\u200b": "",
    "\ufeff": "",
    "\u2013": "-",  # en dash
    "\u2014": " - ",  # em dash
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
    "\u00bd": "1/2",
})

# Tokens that mark a prose variation rather than a mainline continuation
VARIATION_TRIGGERS = {
    "if", "or", "after", "instead", "better", "not", "try", "tried", "trying",
    "also", "against", "compare", "like", "whereas", "e.g.", "eg", "say",
    "perhaps", "maybe", "avoiding", "preventing", "meeting", "threatening",
    "answering", "stopping", "allowing", "since", "because", "though",
    "although", "even", "should", "would", "could", "might", "must",
    "playable", "possible", "worse", "inferior", "losing", "wins", "winning",
    "draws", "drawing", "leads", "led", "failed", "fails", "meets", "met",
    "answered", "rather", "preferable", "stronger", "weaker", "natural",
    "simpler", "interesting", "dangerous", "note", "cf", "cf.", "see",
}

# Patterns that disqualify a comment as boilerplate / TOC / bibliography
BAD_COMMENT_RE = re.compile(
    r"(?:ISBN\s*[\d-]+|All rights reserved|Copyright\s*(?:©|\(c\)|\d{4})|"
    r"Published by|Table of Contents|www\.|https?://|@|"
    r"Everyman Chess|Quality Chess|Gambit Publications|New In Chess|"
    r"Batsford|Dover Publications|Russell Enterprises|"
    r"Printed in|Library of Congress|Cataloging-in-Publication|"
    r"First published|Reprinted\s+\d{4}|pp\.\s*\d+)",
    re.I,
)

GAME_HEADER_RE = re.compile(
    r"^\s*(?:Game\s+\d+|No\.\s*\d+|Part\s+[IVX\d]+|Chapter\s+\d+|"
    r"Round\s+\d+|Example\s+\d+|Exercise\s+\d+|Puzzle\s+\d+|"
    r"Study\s+\d+|Solution(?:\s+\d+)?)\b",
    re.I,
)

RESULT_RE = re.compile(r"^(?:1-0|0-1|1/2-1/2|\*)$")

# Matches a move number prefix: "12.", "12...", "12", or "12…" (already normalized to ...)
MOVE_NUM_RE = re.compile(r"^(\d{1,3})(\.\.\.|\.|)$")

# Matches a candidate SAN token (with optional trailing !?+# annotations)
SAN_TOKEN_RE = re.compile(
    r"^(?:O-O-O|0-0-0|O-O|0-0|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?)"
    r"[+#]?[!?]{0,2}$"
)

# Combined move-with-number token like "12.Nf3", "12...Nf6", "1.e4"
NUM_AND_SAN_RE = re.compile(
    r"^(\d{1,3})(\.\.\.|\.)((?:O-O-O|0-0-0|O-O|0-0|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?)[+#]?[!?]{0,2})$"
)

# For filtering out pure move lists from comments
MOVE_LIST_TOKEN_RE = re.compile(
    r"^(?:\d{1,3}\.{0,3})?(?:O-O-O|0-0-0|O-O|0-0|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?)[+#]?[!?]{0,2}[.,;:]?$"
)

ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")

# Legal first moves for White to start a new game
WHITE_OPENING_MOVES = {
    "e4", "d4", "c4", "Nf3", "f4", "b3", "g3", "Nc3",
    "e3", "d3", "b4", "c3", "f3", "g4", "a3", "a4", "h3", "h4", "Nh3", "Na3",
}

COMMON_BLACK_REPLIES = {
    "e5", "c5", "e6", "c6", "d5", "d6", "g6", "b6", "Nf6", "Nc6", "f5", "g5", "a6", "h6",
}


def normalize_san(raw: str) -> str:
    """Normalize a raw SAN token for python-chess parsing."""
    s = raw.strip().rstrip(".,;:")
    s = s.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    # Strip trailing evaluation glyphs !, ?
    s = re.sub(r"[!?]+$", "", s)
    return s


def normalize_text(text: str) -> str:
    text = text.translate(UNICODE_FIGURINE_MAP)
    # Collapse spaces around castling dashes already handled by translate
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_book_title(filename: str) -> str:
    name = Path(filename).stem
    # Strip leading 8-char gdrive id prefix + underscore
    name = re.sub(r"^[A-Za-z0-9_-]{8}_", "", name)
    name = name.replace("_", " ").strip()
    name = re.sub(r"\s+", " ", name)
    return name


def clean_comment(raw: str) -> str:
    """Clean extracted prose commentary."""
    s = raw.translate(UNICODE_FIGURINE_MAP)
    # Remove diagram/figure captions
    s = re.sub(r"\b(?:Diagram|Diag\.?|Figure|Fig\.?)\s*\d+[a-z]?\b[:.\-]?", " ", s, flags=re.I)
    # Remove (D) / [D] diagram markers
    s = re.sub(r"[\(\[]\s*D\s*[\)\]]", " ", s)
    # Remove footnote markers like [1], [12]
    s = re.sub(r"\[\d{1,3}\]", " ", s)
    # Remove trailing game results
    s = re.sub(r"\s*(?:1-0|0-1|1/2-1/2)\s*$", " ", s)
    # Remove stray trailing unpunctuated move stub like " 11... f4" or " 12. Nf3"
    s = re.sub(r"\s+\d{1,3}\.{1,3}\s*(?:O-O-O|O-O|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?[!?]{0,2})\s*$", "", s)
    # Join split figurine+square inside comment prose (e.g. "6.Q e2+" -> "6.Qe2+")
    s = re.sub(r"\b(\d{1,3}\.{1,3})?([KQRBN])\s+([a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?[!?]{0,2})", r"\1\2\3", s)
    # Remove bare engine evals like (+1.25), -0.84, [+2.1]
    s = re.sub(r"[\(\[]?\s*[+-]\d+\.\d{1,2}\s*[\)\]]?", " ", s)
    # Remove chess eval symbols
    s = re.sub(r"[±∓=∞⩲⩱→↑↓∆∇□○]+", " ", s)
    # Remove leading move annotation punctuation & stray numbering
    s = re.sub(r"^[\s!?.,;:\-–—'\"()\[\]]+", "", s)
    # Remove stray leading page numbers
    s = re.sub(r"^\d{1,4}\s+(?=[A-Z])", "", s)
    # Remove unbalanced trailing parenthesis fragment
    s = re.sub(r"\s+", " ", s).strip()
    # Fix space before punctuation
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    return s.strip()


def is_valid_comment(comment: str) -> bool:
    """Apply quality filters to a cleaned comment."""
    n = len(comment)
    if n < 45 or n > 900:
        return False
    if BAD_COMMENT_RE.search(comment):
        return False
    words = ALPHA_WORD_RE.findall(comment)
    if len(words) < 8:
        return False
    # Check it's not mostly a move list
    tokens = comment.split()
    if not tokens:
        return False
    move_like = sum(1 for t in tokens if MOVE_LIST_TOKEN_RE.match(t) or t in {"...", "1.", "2.", "3."})
    if move_like / len(tokens) > 0.42:
        return False
    # Ensure enough real English words (length >= 3 and not all-caps SAN-like)
    real_words = [w for w in words if len(w) >= 3 and not re.match(r"^[KQRBN][a-h][1-8]$", w)]
    if len(real_words) < 6:
        return False
    return True


def comment_score(comment: str) -> tuple[int, int]:
    """Higher score = richer/cleaner comment for deduplication."""
    words = len(ALPHA_WORD_RE.findall(comment))
    ends_cleanly = 1 if comment and comment[-1] in ".!?" else 0
    # Slightly prefer sweet spot 100-450 chars
    length_bonus = 1 if 100 <= len(comment) <= 450 else 0
    return (ends_cleanly + length_bonus, words)


def get_spine_htmls(z: zipfile.ZipFile) -> list[str]:
    """Return XHTML/HTML paths in exact EPUB reading order via OPF spine."""
    names = z.namelist()
    name_set = set(names)
    try:
        container_xml = z.read("META-INF/container.xml")
        root = ET.fromstring(container_xml)
        ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
        rf = root.find(".//c:rootfile", ns)
        if rf is None:
            rf = root.find(".//{*}rootfile")
        opf_path = rf.attrib["full-path"]
        opf_dir = str(Path(opf_path).parent)
        if opf_dir == ".":
            opf_dir = ""
        opf_xml = z.read(opf_path)
        opf_root = ET.fromstring(opf_xml)

        manifest: dict[str, str] = {}
        for item in opf_root.findall(".//{*}manifest/{*}item"):
            iid = item.attrib.get("id")
            href = item.attrib.get("href", "")
            mt = item.attrib.get("media-type", "")
            if iid and href and ("html" in mt or href.lower().endswith((".xhtml", ".html", ".htm"))):
                full = f"{opf_dir}/{href}" if opf_dir else href
                # Normalize any .. segments
                parts = []
                for part in full.split("/"):
                    if part == "..":
                        if parts:
                            parts.pop()
                    elif part and part != ".":
                        parts.append(part)
                norm = "/".join(parts)
                if norm in name_set:
                    manifest[iid] = norm

        spine_files: list[str] = []
        for itemref in opf_root.findall(".//{*}spine/{*}itemref"):
            idref = itemref.attrib.get("idref")
            if idref in manifest:
                spine_files.append(manifest[idref])
        if spine_files:
            return spine_files
    except Exception:
        pass

    return sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))


def is_bold_tag(tag: Tag) -> bool:
    if tag.name in ("b", "strong"):
        return True
    cls = " ".join(tag.get("class", [])).lower()
    if "bold" in cls:
        return True
    style = (tag.get("style") or "").lower()
    if "font-weight" in style and ("bold" in style or "700" in style or "600" in style):
        return True
    return False


def replace_inline_images(soup: BeautifulSoup) -> None:
    """Replace inline piece-figurine <img> tags with ASCII SAN piece letters."""
    for img in soup.find_all("img"):
        src = img.get("src") or ""
        fname = Path(src).name.lower()
        piece = IMG_PIECE_MAP.get(fname)
        if piece:
            img.replace_with(NavigableString(piece))
        else:
            img.decompose()


def extract_spans(elem: Tag, bold: bool = False) -> list[tuple[str, bool]]:
    """Flatten an HTML block element into (text, is_bold) spans."""
    spans: list[tuple[str, bool]] = []
    for child in elem.children:
        if isinstance(child, NavigableString):
            txt = str(child)
            if txt:
                spans.append((txt, bold))
        elif isinstance(child, Tag):
            name = child.name.lower() if child.name else ""
            if name in ("script", "style", "sup", "nav"):
                continue
            if name == "br":
                spans.append((" ", bold))
                continue
            child_bold = bold or is_bold_tag(child)
            spans.extend(extract_spans(child, child_bold))
    return spans


def tokenize_spans(spans: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """Tokenize (text, is_bold) spans into word/punctuation tokens preserving bold flag.

    Handles inline figurine splits like:
      <b>1.e4 e5 2.</b><span>♘</span><b>f3</b>
    by gluing adjacent non-whitespace tokens together when there is no whitespace between spans.
    """
    raw_chunks: list[tuple[str, bool]] = []
    for txt, is_b in spans:
        t = txt.translate(UNICODE_FIGURINE_MAP)
        # Split keeping whitespace vs non-whitespace runs
        for m in re.finditer(r"\s+|\S+", t):
            part = m.group(0)
            if part.isspace():
                raw_chunks.append((" ", False))
            else:
                raw_chunks.append((part, is_b))

    # Merge contiguous non-space chunks (fixes <span>N</span><b>f3</b> -> Nf3!)
    merged: list[tuple[str, bool]] = []
    cur_txt = ""
    cur_bold = False
    for part, is_b in raw_chunks:
        if part == " ":
            if cur_txt:
                merged.append((cur_txt, cur_bold))
                cur_txt = ""
                cur_bold = False
        else:
            if cur_txt:
                cur_txt += part
                cur_bold = cur_bold or is_b
            else:
                cur_txt = part
                cur_bold = is_b
    if cur_txt:
        merged.append((cur_txt, cur_bold))

    # Now split parentheses cleanly out of tokens so "(12.Nf3" -> "(", "12.Nf3"
    split_toks: list[tuple[str, bool]] = []
    for tok, is_b in merged:
        for piece in re.findall(r"[\(\)\[\]]|[^\(\)\[\]]+", tok):
            if piece:
                split_toks.append((piece, is_b))

    # Join split piece-letter tokens like ("Q", "e2+") or ("6.Q", "e2+") -> ("6.Qe2+")
    out: list[tuple[str, bool]] = []
    j = 0
    while j < len(split_toks):
        tok, is_b = split_toks[j]
        if (
            j + 1 < len(split_toks)
            and re.match(r"^(?:\d{1,3}\.{1,3})?[KQRBN]$", tok)
            and re.match(r"^[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?[!?]{0,2}[.,;:]?$", split_toks[j + 1][0])
        ):
            nxt_tok, nxt_b = split_toks[j + 1]
            out.append((tok + nxt_tok, is_b or nxt_b))
            j += 2
            continue
        out.append((tok, is_b))
        j += 1
    return out


def extract_blocks_from_html(html_bytes: bytes) -> list[tuple[str, list[tuple[str, bool]]]]:
    """Return list of (block_kind, spans) where block_kind is 'heading' or 'text'."""
    soup = BeautifulSoup(html_bytes, "lxml")
    for bad in soup.find_all(["head", "script", "style", "nav"]):
        bad.decompose()
    replace_inline_images(soup)

    body = soup.body or soup
    blocks: list[tuple[str, list[tuple[str, bool]]]] = []
    block_tags = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "blockquote"}

    def walk(node: Tag) -> None:
        for child in node.children:
            if not isinstance(child, Tag):
                continue
            name = child.name.lower() if child.name else ""
            if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                spans = extract_spans(child, bold=True)
                if spans:
                    blocks.append(("heading", spans))
            elif name == "tr":
                # Keep table rows together (e.g., Fischer move tables)
                spans: list[tuple[str, bool]] = []
                for td in child.find_all(["td", "th"], recursive=False):
                    td_spans = extract_spans(td, bold=is_bold_tag(td))
                    if td_spans:
                        spans.extend(td_spans)
                        spans.append((" ", False))
                if spans:
                    blocks.append(("text", spans))
            elif name in ("p", "li", "blockquote"):
                # If paragraph contains nested block elements, recurse
                if child.find(["p", "table", "ul", "ol", "h1", "h2", "h3"]):
                    walk(child)
                else:
                    spans = extract_spans(child, bold=is_bold_tag(child))
                    if spans:
                        blocks.append(("text", spans))
            elif name == "div":
                # Leaf div (no nested block children) behaves like a paragraph
                if child.find(["p", "div", "table", "ul", "ol", "h1", "h2", "h3", "h4", "blockquote"]):
                    walk(child)
                else:
                    spans = extract_spans(child, bold=is_bold_tag(child))
                    if spans:
                        blocks.append(("text", spans))
            else:
                walk(child)

    walk(body)
    return blocks


def try_parse_legal_move(board: chess.Board, raw_tok: str) -> chess.Move | None:
    cand = normalize_san(raw_tok)
    if not cand or not SAN_TOKEN_RE.match(cand):
        return None
    try:
        return board.parse_san(cand)
    except (chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError, ValueError):
        return None


def looks_like_game_start(
    tokens: list[tuple[str, bool]],
    idx: int,
    board: chess.Board | None,
    pending_reset: bool,
) -> tuple[bool, int, str]:
    """Check if tokens[idx] starts a new chess game from startpos (1. <white_move>).

    Returns (is_start, next_idx_after_white_move, white_san_raw).
    """
    tok, is_b = tokens[idx]
    m_comb = NUM_AND_SAN_RE.match(tok.rstrip(".,;:"))
    if m_comb and m_comb.group(1) == "1" and m_comb.group(2) == ".":
        white_raw = m_comb.group(3)
        next_i = idx + 1
    else:
        m_num = MOVE_NUM_RE.match(tok)
        if not m_num or m_num.group(1) != "1" or m_num.group(2) == "...":
            return False, idx, ""
        if idx + 1 >= len(tokens):
            return False, idx, ""
        white_raw = tokens[idx + 1][0]
        is_b = is_b or tokens[idx + 1][1]
        next_i = idx + 2

    white_san = normalize_san(white_raw)
    if white_san not in WHITE_OPENING_MOVES:
        return False, idx, ""

    # Confirm it's a genuine game start rather than a prose mention of "1. e4"
    # If we are already at startpos or pending_reset, accept if bold OR followed by a legal Black reply
    has_reply = False
    if next_i < len(tokens):
        reply_san = normalize_san(tokens[next_i][0])
        if reply_san in COMMON_BLACK_REPLIES or SAN_TOKEN_RE.match(reply_san):
            test_b = chess.Board()
            try:
                test_b.push_san(white_san)
                test_b.parse_san(reply_san)
                has_reply = True
            except Exception:
                has_reply = False

    if board is None or pending_reset or board.ply() == 0:
        if is_b or has_reply:
            return True, next_i, white_raw
        return False, idx, ""

    # Mid-game: require strong evidence (bold + reply, or bold with move number period)
    if is_b and (has_reply or tok.endswith(".") or (next_i < len(tokens) and tokens[next_i][1])):
        return True, next_i, white_raw
    if has_reply and next_i + 1 < len(tokens):
        # e.g. "1 e4 e5 2 Nf3"
        t2 = tokens[next_i + 1][0]
        if t2.startswith("2"):
            return True, next_i, white_raw
    return False, idx, ""


def extract_book(epub_path_str: str, locked_fens: set[str]) -> dict[str, Any]:
    """Parse a single EPUB file and extract move-anchored commentary."""
    epub_path = Path(epub_path_str)
    book_title = clean_book_title(epub_path.name)
    records: list[dict[str, Any]] = []
    games_parsed = 0
    total_moves = 0
    overlap_filtered = 0
    errors: str | None = None

    try:
        with zipfile.ZipFile(epub_path, "r") as z:
            spine = get_spine_htmls(z)

            board: chess.Board | None = None
            game_idx = 0
            pending_reset = True
            paren_depth = 0
            paren_blocks = 0
            comment_buf: list[str] = []
            last_move_rec: dict[str, Any] | None = None
            moves_since_last_prose = 0
            # Track if the current book/game commonly uses bold for mainline moves
            bold_move_count = 0

            def flush_comment() -> None:
                nonlocal comment_buf, last_move_rec, overlap_filtered
                if last_move_rec is not None and comment_buf:
                    raw = " ".join(comment_buf)
                    cleaned = clean_comment(raw)
                    if is_valid_comment(cleaned):
                        fen4 = " ".join(last_move_rec["fen_before"].split()[:4])
                        if fen4 in locked_fens:
                            overlap_filtered += 1
                        else:
                            rec = dict(last_move_rec)
                            rec["comment"] = cleaned
                            records.append(rec)
                comment_buf = []

            for html_name in spine:
                # Skip obvious front/back matter by filename (do NOT skip calibre's index_split_*.html!)
                low = Path(html_name).name.lower()
                if "index_split_" not in low and any(
                    k in low for k in ("cover", "titlepage", "copyright", "index_", "biblio", "toc", "nav", "contents")
                ):
                    continue
                try:
                    raw_html = z.read(html_name)
                except Exception:
                    continue

                blocks = extract_blocks_from_html(raw_html)
                for kind, spans in blocks:
                    tokens = tokenize_spans(spans)
                    if not tokens:
                        continue

                    plain_line = " ".join(t for t, _ in tokens)
                    if kind == "heading" or GAME_HEADER_RE.match(plain_line):
                        if kind == "heading" or len(plain_line) < 90:
                            flush_comment()
                            last_move_rec = None
                            pending_reset = True
                            paren_depth = 0
                            paren_blocks = 0
                            continue

                    # Guard against unclosed parenthesis drifting across many paragraphs
                    if paren_depth > 0:
                        paren_blocks += 1
                        if paren_blocks > 4:
                            paren_depth = 0
                            paren_blocks = 0

                    # Detect prose variation lead-in for this paragraph
                    in_variation_sentence = False
                    i = 0
                    while i < len(tokens):
                        tok, is_b = tokens[i]

                        if tok in ("(", "["):
                            paren_depth += 1
                            paren_blocks = 0
                            i += 1
                            continue
                        if tok in (")", "]"):
                            if paren_depth > 0:
                                paren_depth -= 1
                                if paren_depth == 0:
                                    paren_blocks = 0
                            i += 1
                            continue

                        if paren_depth > 0:
                            i += 1
                            continue

                        # Check game result token -> end current game
                        if board is not None and board.ply() >= 4 and RESULT_RE.match(tok.rstrip(".,;:")):
                            flush_comment()
                            last_move_rec = None
                            board = None
                            pending_reset = True
                            i += 1
                            continue

                        # Check for start of a new game ("1. e4 ...")
                        # Avoid resetting mid-prose after a variation trigger word
                        prev_word = tokens[i - 1][0].lower().rstrip(".,;:") if i > 0 else ""
                        if prev_word not in VARIATION_TRIGGERS:
                            is_start, next_i, white_raw = looks_like_game_start(tokens, i, board, pending_reset)
                            if is_start:
                                flush_comment()
                                board = chess.Board()
                                game_idx += 1
                                games_parsed += 1
                                pending_reset = False
                                in_variation_sentence = False
                                fen_before = board.fen()
                                mv = try_parse_legal_move(board, white_raw)
                                if mv is not None:
                                    san_std = board.san(mv)
                                    board.push(mv)
                                    total_moves += 1
                                    last_move_rec = {
                                        "fen_before": fen_before,
                                        "uci": mv.uci(),
                                        "san": san_std,
                                        "book_title": book_title,
                                        "game_idx": game_idx,
                                        "ply": board.ply(),
                                        "source": "epub",
                                    }
                                    comment_buf = []
                                    moves_since_last_prose = 1
                                    if is_b:
                                        bold_move_count += 1
                                    i = next_i
                                    continue

                        # If no active game, just skip
                        if board is None:
                            i += 1
                            continue

                        # Try parsing a mainline move at the current board position
                        matched_move: chess.Move | None = None
                        advance = 1

                        # Case 1: Combined number + SAN ("12.Nf3", "12...Nf6")
                        m_comb = NUM_AND_SAN_RE.match(tok.rstrip(".,;:"))
                        if m_comb and (is_b or not in_variation_sentence):
                            m_num = int(m_comb.group(1))
                            m_sep = m_comb.group(2)
                            m_san = m_comb.group(3)
                            expected_turn = chess.BLACK if m_sep == "..." else chess.WHITE
                            if m_num == board.fullmove_number and board.turn == expected_turn:
                                mv = try_parse_legal_move(board, m_san)
                                if mv is not None and (is_b or prev_word not in VARIATION_TRIGGERS):
                                    matched_move = mv
                                    advance = 1

                        # Case 2: Separate move number + SAN ("12." "Nf3", "12" "Nf3", "12..." "Nf6")
                        if matched_move is None and i + 1 < len(tokens) and (is_b or not in_variation_sentence):
                            m_num_obj = MOVE_NUM_RE.match(tok)
                            if m_num_obj:
                                m_num = int(m_num_obj.group(1))
                                m_sep = m_num_obj.group(2)
                                next_tok, next_b = tokens[i + 1]
                                is_any_bold = is_b or next_b
                                # Handle "12 ... Nf6" split across 3 tokens
                                if next_tok == "..." and i + 2 < len(tokens):
                                    cand_tok, cand_b = tokens[i + 2]
                                    if m_num == board.fullmove_number and board.turn == chess.BLACK:
                                        mv = try_parse_legal_move(board, cand_tok)
                                        if mv is not None and (is_any_bold or cand_b or prev_word not in VARIATION_TRIGGERS):
                                            matched_move = mv
                                            advance = 3
                                else:
                                    turn_ok = (
                                        (m_sep == "..." and board.turn == chess.BLACK)
                                        or (m_sep == "." and board.turn == chess.WHITE)
                                        or (m_sep == "" and board.turn == chess.WHITE)
                                    )
                                    if m_num == board.fullmove_number and turn_ok:
                                        mv = try_parse_legal_move(board, next_tok)
                                        if mv is not None and (is_any_bold or prev_word not in VARIATION_TRIGGERS):
                                            matched_move = mv
                                            advance = 2

                        # Case 3: Unnumbered move (e.g. Black's reply "Nc6" right after "12. Nf3", or bold move)
                        if matched_move is None:
                            mv = try_parse_legal_move(board, tok)
                            if mv is not None:
                                allow_unnumbered = False
                                if is_b and not in_variation_sentence:
                                    allow_unnumbered = True
                                elif (
                                    moves_since_last_prose >= 1
                                    and not in_variation_sentence
                                    and prev_word not in VARIATION_TRIGGERS
                                    and bold_move_count == 0
                                ):
                                    allow_unnumbered = True
                                elif (
                                    moves_since_last_prose >= 1
                                    and board.turn == chess.BLACK
                                    and prev_word not in VARIATION_TRIGGERS
                                    and not comment_buf
                                ):
                                    allow_unnumbered = True
                                if allow_unnumbered:
                                    matched_move = mv
                                    advance = 1

                        if matched_move is not None:
                            flush_comment()
                            fen_before = board.fen()
                            san_std = board.san(matched_move)
                            board.push(matched_move)
                            total_moves += 1
                            last_move_rec = {
                                "fen_before": fen_before,
                                "uci": matched_move.uci(),
                                "san": san_std,
                                "book_title": book_title,
                                "game_idx": game_idx,
                                "ply": board.ply(),
                                "source": "epub",
                            }
                            comment_buf = []
                            moves_since_last_prose += 1
                            in_variation_sentence = False
                            if is_b:
                                bold_move_count += 1
                            i += advance
                            continue

                        # Otherwise, treat token as commentary prose
                        low_tok = tok.lower().rstrip(".,;:")
                        if low_tok in VARIATION_TRIGGERS and not is_b:
                            in_variation_sentence = True
                        elif tok.endswith((".", "!", "?")):
                            # Sentence boundary resets variation flag
                            if not re.match(r"^(?:e\.g\.|cf\.|no\.|dr\.|mr\.|st\.)$", low_tok + "."):
                                in_variation_sentence = False

                        comment_buf.append(tok)
                        moves_since_last_prose = 0
                        i += 1

                    # Preserve sentence breaks between paragraphs when accumulating prose
                    if comment_buf and comment_buf[-1][-1:] not in ".!?":
                        pass

            flush_comment()

    except Exception as e:
        errors = f"{type(e).__name__}: {e}"

    return {
        "book_title": book_title,
        "file": epub_path.name,
        "games_parsed": games_parsed,
        "total_moves": total_moves,
        "raw_records": len(records),
        "overlap_filtered": overlap_filtered,
        "errors": errors,
        "records": records,
    }


def main() -> None:
    t0 = time.time()
    locked_raw = json.loads(LOCKED_FENS_PATH.read_text(encoding="utf-8"))
    locked_fens = {" ".join(f.split()[:4]) for f in locked_raw}
    epubs = sorted(EPUB_DIR.glob("*.epub"))
    print(f"Found {len(epubs)} EPUBs; loaded {len(locked_fens)} locked eval FENs.")

    workers = min(os.cpu_count() or 4, 10)
    per_book: list[dict[str, Any]] = []
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    total_overlap_filtered = 0
    total_raw_records = 0
    total_games = 0
    total_moves = 0

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(extract_book, str(p), locked_fens): p for p in epubs}
        for fut in as_completed(futs):
            res = fut.result()
            recs = res.pop("records")
            per_book.append(res)
            total_games += res["games_parsed"]
            total_moves += res["total_moves"]
            total_raw_records += res["raw_records"]
            total_overlap_filtered += res["overlap_filtered"]

            for rec in recs:
                fen4 = " ".join(rec["fen_before"].split()[:4])
                key = (fen4, rec["uci"])
                if key not in dedup or comment_score(rec["comment"]) > comment_score(dedup[key]["comment"]):
                    dedup[key] = rec

            print(
                f"  [{res['raw_records']:4d} comments | {res['games_parsed']:3d} games | "
                f"{res['total_moves']:5d} moves] {res['book_title'][:58]}"
                + (f"  ERR={res['errors']}" if res["errors"] else "")
            )

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    # Write sorted for reproducibility
    final_records = sorted(
        dedup.values(),
        key=lambda r: (r["book_title"], r["game_idx"], r["ply"], r["uci"]),
    )
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in final_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    per_book_sorted = sorted(per_book, key=lambda b: b["raw_records"], reverse=True)
    # Verify 0 overlap on final output
    final_overlap = sum(
        1 for r in final_records if " ".join(r["fen_before"].split()[:4]) in locked_fens
    )

    stats = {
        "total_books": len(epubs),
        "total_games_parsed": total_games,
        "total_legal_mainline_moves": total_moves,
        "total_raw_clean_comments": total_raw_records,
        "total_dedup_comments": len(final_records),
        "overlap_filtered_count": total_overlap_filtered,
        "final_locked_eval_overlap": final_overlap,
        "elapsed_seconds": round(time.time() - t0, 2),
        "top_10_books_by_yield": [
            {
                "book_title": b["book_title"],
                "raw_comments": b["raw_records"],
                "games_parsed": b["games_parsed"],
                "total_moves": b["total_moves"],
            }
            for b in per_book_sorted[:10]
        ],
        "per_book": per_book_sorted,
    }
    OUT_STATS.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"DONE in {stats['elapsed_seconds']}s")
    print(f"Books processed:          {stats['total_books']}")
    print(f"Games parsed:             {stats['total_games_parsed']}")
    print(f"Legal mainline moves:     {stats['total_legal_mainline_moves']}")
    print(f"Raw clean move-comments:  {stats['total_raw_clean_comments']}")
    print(f"Deduped move-comments:    {stats['total_dedup_comments']}")
    print(f"Overlap filtered:         {stats['overlap_filtered_count']}")
    print(f"Final locked eval overlap:{stats['final_locked_eval_overlap']}")
    print(f"Wrote: {OUT_JSONL}")
    print(f"Wrote: {OUT_STATS}")


if __name__ == "__main__":
    main()
