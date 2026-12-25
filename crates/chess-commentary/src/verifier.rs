#![forbid(unsafe_code)]

use std::sync::OnceLock;

use chess_core::{MotifKind, MoveQuality, PositionFactSheet, parse_fen};
use regex::Regex;
use shakmaty::san::San;
use shakmaty::uci::UciMove;
use shakmaty::{Chess, Color, Position, Role, Square};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViolationKind {
    WrongPieceLocation,
    IllegalCitedMove,
    WrongCaptureOrCheckClaim,
    WrongSideForMove,
    WrongCaptureTarget,
    EvalPolarityMismatch,
    MetaChatterOrTruncated,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimViolation {
    pub kind: ViolationKind,
    pub claim: String,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerificationReport {
    pub passed: bool,
    pub violations: Vec<ClaimViolation>,
}

fn piece_square_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:(white|black)(?:'s|’s)?\s+)?(king|queen|rook|bishop|knight|pawn)\s+(?:(?:is\s+(?:now\s+)?|remains\s+|sits\s+|stays\s+)?(?:on|at)|from)\s+([a-h][1-8])\b")
            .expect("valid piece-square regex")
    })
}

fn sacrifice_role_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\bsacrific(?:es?|ed|ing)\s+(?:(?:the|a|an)\s+)?(?:(white|black)(?:'s|’s)?\s+)?(pawn|knight|bishop|rook|queen)\b")
            .expect("valid sacrifice role regex")
    })
}

fn san_token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Match explicit piece SAN, capture SAN, castling, or pawn-check SAN including trailing '+'/'#'.
        // We check the following char in Rust instead of trailing '\b' so '+'/'#' are preserved cleanly
        // even when adjacent moves like "Qb4+ Qxb4" are separated by a single space.
        Regex::new(r"\b(O-O-O[+#]?|O-O[+#]?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#])")
            .expect("valid SAN token regex")
    })
}

fn side_attribution_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(white|black)\s+(?:plays?|repli(?:es|ed)|follows?\s+up(?:\s+immediately)?\s+with|responds?\s+with|answers?\s+with|captures?\s+(?:back\s+)?with|can\s+(?:play|reply(?:\s+with)?|capture(?:\s+with)?|take(?:\s+with)?|answer(?:\s+with)?)|could\s+(?:play|have\s+played)|should\s+(?:play|have\s+played)|would\s+(?:play|reply(?:\s+with)?)|has|meets?\s+it\s+with)\s*(?:\d+\.\.\.\s*|\d+\.\s*)?$")
            .expect("valid side attribution regex")
    })
}

fn capture_target_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:captur(?:es?|ed|ing)|takes?|took|taking|grabs?|grabbed|grabbing)\s+(?:(?:the|a)\s+)?(?:(white|black)(?:'s|’s)?\s+)?(pawn|knight|bishop|rook|queen)\s+(?:on|at)\s+([a-h][1-8])\b")
            .expect("valid capture target regex")
    })
}

/// ACT-Eval-inspired deterministic verifier checking atomic board claims,
/// cited SAN moves, side attribution, check/mate suffixes, capture targets,
/// evaluation polarity, and conversational/truncation artifacts against `shakmaty`.
pub fn verify_commentary(text: &str, sheet: &PositionFactSheet) -> VerificationReport {
    let mut violations = Vec::new();

    let Ok(pos_before) = parse_fen(&sheet.fen_before) else {
        return VerificationReport {
            passed: true,
            violations,
        };
    };
    let Ok(pos_after) = parse_fen(&sheet.fen_after) else {
        return VerificationReport {
            passed: true,
            violations,
        };
    };

    check_meta_and_completeness(text, &mut violations);
    check_piece_locations(text, &pos_before, &pos_after, sheet, &mut violations);
    check_cited_moves(text, &pos_before, &pos_after, sheet, &mut violations);
    check_capture_targets(text, &pos_before, &pos_after, sheet, &mut violations);
    check_sacrifice_role(text, &pos_before, sheet, &mut violations);
    check_phantom_tactics(text, sheet, &mut violations);
    check_capture_and_check_claims(text, &pos_before, sheet, &mut violations);
    check_geometry_and_self_attack(text, &mut violations);
    check_eval_polarity(text, sheet, &mut violations);

    VerificationReport {
        passed: violations.is_empty(),
        violations,
    }
}

fn parse_role(s: &str) -> Option<Role> {
    match s.to_ascii_lowercase().as_str() {
        "king" => Some(Role::King),
        "queen" => Some(Role::Queen),
        "rook" => Some(Role::Rook),
        "bishop" => Some(Role::Bishop),
        "knight" => Some(Role::Knight),
        "pawn" => Some(Role::Pawn),
        _ => None,
    }
}

fn parse_color(s: &str) -> Option<Color> {
    match s.to_ascii_lowercase().as_str() {
        "white" => Some(Color::White),
        "black" => Some(Color::Black),
        _ => None,
    }
}

fn color_word(c: Color) -> &'static str {
    match c {
        Color::White => "White",
        Color::Black => "Black",
    }
}

fn check_meta_and_completeness(text: &str, violations: &mut Vec<ClaimViolation>) {
    let trimmed = text.trim();
    if trimmed.is_empty() || !trimmed.ends_with(['.', '!', '?', '"', '\'', '”']) {
        violations.push(ClaimViolation {
            kind: ViolationKind::MetaChatterOrTruncated,
            claim: trimmed.chars().rev().take(32).collect::<String>().chars().rev().collect(),
            reason: "Commentary is empty or cut off mid-sentence (must finish with punctuation).".into(),
        });
    }

    let normalized = trimmed.replace('’', "'").to_ascii_lowercase();
    let banned_meta = [
        "apologies",
        "i apologize",
        "sorry for",
        "let's refine",
        "fact-check",
        "as an ai",
        "corrected commentary",
        "revised commentary",
        "here is the",
        "here's the",
        "oversight",
    ];
    for phrase in banned_meta {
        if normalized.contains(phrase) {
            violations.push(ClaimViolation {
                kind: ViolationKind::MetaChatterOrTruncated,
                claim: phrase.to_string(),
                reason: format!(
                    "Remove meta-chatter/apology phrase '{phrase}'; output only direct chess coaching prose."
                ),
            });
            break;
        }
    }

    let banned_debug = [
        "cp loss",
        "centipawn",
        "scored +",
        "scored -",
        "fen before",
        "fen after",
        "factsheet",
        "multipv",
    ];
    for phrase in banned_debug {
        if normalized.contains(phrase) {
            violations.push(ClaimViolation {
                kind: ViolationKind::MetaChatterOrTruncated,
                claim: phrase.to_string(),
                reason: format!(
                    "Remove internal engine debug phrasing '{phrase}' and explain in natural chess language."
                ),
            });
            break;
        }
    }
}

fn sentence_start_before(text: &str, pos: usize) -> usize {
    let bytes = text.as_bytes();
    let mut i = pos.min(bytes.len());
    while i > 0 {
        i -= 1;
        let b = bytes[i];
        if matches!(b, b'!' | b'?' | b'\n') {
            return i + 1;
        }
        if b == b'.' {
            // Skip move-number dots like "24. Rxf4" or "24... Ne3".
            let mut j = i;
            while j > 0 && bytes[j - 1] == b'.' {
                j -= 1;
            }
            if j > 0 && bytes[j - 1].is_ascii_digit() {
                i = j;
                continue;
            }
            return i + 1;
        }
    }
    0
}

fn sentence_slice_around(text: &str, start: usize, end: usize) -> &str {
    let s = sentence_start_before(text, start);
    let bytes = text.as_bytes();
    let mut e = text.len();
    let mut i = end.min(bytes.len());
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b'!' | b'?' | b'\n') {
            e = i + 1;
            break;
        }
        if b == b'.' {
            let mut j = i;
            while j > 0 && bytes[j - 1] == b'.' {
                j -= 1;
            }
            if !(j > 0 && bytes[j - 1].is_ascii_digit()) {
                e = i + 1;
                break;
            }
        }
        i += 1;
    }
    &text[s..e]
}

fn check_piece_locations(
    text: &str,
    pos_before: &Chess,
    pos_after: &Chess,
    sheet: &PositionFactSheet,
    violations: &mut Vec<ClaimViolation>,
) {
    let pos_best = sheet
        .best_move_uci
        .parse::<UciMove>()
        .ok()
        .and_then(|u| u.to_move(pos_before).ok())
        .map(|mv| {
            let mut p = pos_before.clone();
            p.play_unchecked(&mv);
            p
        });
    let mut pv_after_positions: Vec<Chess> = Vec::new();
    {
        let mut cur = pos_after.clone();
        for san_s in sheet.after_move_pv.iter().take(4) {
            let clean = san_s.trim_end_matches(['+', '#']);
            if let Ok(san) = clean.parse::<San>()
                && let Ok(mv) = san.to_move(&cur)
            {
                cur.play_unchecked(&mv);
                pv_after_positions.push(cur.clone());
            } else {
                break;
            }
        }
    }
    let best_lower = sheet.best_move_san.to_ascii_lowercase();

    for cap in piece_square_regex().captures_iter(text) {
        let full_m = cap.get(0).expect("capture group 0");
        let full = full_m.as_str().to_string();
        let color_str = cap.get(1).map(|m| m.as_str().to_ascii_lowercase());
        let Some(role) = parse_role(&cap[2]) else {
            continue;
        };
        let Ok(sq) = cap[3].to_ascii_lowercase().parse::<Square>() else {
            continue;
        };

        let matches_pos = |pos: &Chess| -> bool {
            let Some(p) = pos.board().piece_at(sq) else {
                return false;
            };
            if p.role != role {
                return false;
            }
            match color_str.as_deref() {
                Some("white") => p.color == Color::White,
                Some("black") => p.color == Color::Black,
                _ => true,
            }
        };

        let sentence = sentence_slice_around(text, full_m.start(), full_m.end()).to_ascii_lowercase();
        let prefix_lower = clause_prefix_before(text, full_m.start()).to_ascii_lowercase();
        let requires_post_move = prefix_lower.contains("leaving ")
            || prefix_lower.contains("leaves ")
            || prefix_lower.contains("lands on")
            || prefix_lower.contains("remains ")
            || prefix_lower.contains("sits ")
            || prefix_lower.contains("now ");
        let is_counterfactual_sentence = sheet.played_move_uci != sheet.best_move_uci
            && (sentence.contains(&best_lower)
                || sentence.contains("instead")
                || sentence.contains("would")
                || sentence.contains("missed")
                || sentence.contains("had "));
        let sentence_cites_pv = sheet.after_move_pv.iter().take(4).any(|s| {
            let clean = s.trim_end_matches(['+', '#']).to_ascii_lowercase();
            !clean.is_empty() && sentence.contains(&clean)
        });

        // If the sentence cites PV moves *before* this `<piece> on <sq>` claim and transitions
        // into a post-PV state ("after ...", "now", "remains", "with ...", "threatens", "but",
        // "then", etc.), verify the piece against the board state *after* those cited PV moves
        // — not stale `pos_after`. Scan the full sentence prefix (across commas), not just the
        // local clause after a comma.
        let post_pv_state: Option<Chess> = if sentence_cites_pv {
            let sent_start = sentence_start_before(text, full_m.start());
            let sent_prefix_lower = text[sent_start..full_m.start()].to_ascii_lowercase();
            let mut max_pv_ply = 0usize;
            for (idx, pv_san) in sheet.after_move_pv.iter().take(4).enumerate() {
                let clean = pv_san.trim_end_matches(['+', '#']).to_ascii_lowercase();
                if !clean.is_empty() && sent_prefix_lower.contains(&clean) {
                    max_pv_ply = idx + 1;
                }
            }
            let has_post_pv_cue = sent_prefix_lower.trim_start().starts_with("after ")
                || sent_prefix_lower.contains(" after ")
                || sent_prefix_lower.contains(" now ")
                || sent_prefix_lower.contains("remains ")
                || sent_prefix_lower.contains("with the ")
                || sent_prefix_lower.contains("with their ")
                || sent_prefix_lower.contains("threaten")
                || sent_prefix_lower.contains("win the ")
                || sent_prefix_lower.contains("wins the ")
                || sent_prefix_lower.contains("attacking the ")
                || sent_prefix_lower.contains("attacks the ")
                || sent_prefix_lower.contains("but ")
                || sent_prefix_lower.contains("then ")
                || sent_prefix_lower.contains("followed by ")
                || requires_post_move;
            if max_pv_ply > 0 && has_post_pv_cue {
                pv_after_positions.get(max_pv_ply - 1).cloned()
            } else {
                None
            }
        } else {
            None
        };

        let valid = if let Some(ref pv_pos) = post_pv_state {
            matches_pos(pv_pos)
        } else {
            (!requires_post_move && matches_pos(pos_before))
                || matches_pos(pos_after)
                || (is_counterfactual_sentence && pos_best.as_ref().is_some_and(matches_pos))
                || (sentence_cites_pv && pv_after_positions.iter().any(matches_pos))
        };

        if !valid {
            let actual_after = pos_after
                .board()
                .piece_at(sq)
                .map(|p| format!("{:?} {:?}", p.color, p.role))
                .unwrap_or_else(|| "empty".to_string());
            let actual_before = pos_before
                .board()
                .piece_at(sq)
                .map(|p| format!("{:?} {:?}", p.color, p.role))
                .unwrap_or_else(|| "empty".to_string());
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongPieceLocation,
                claim: full.clone(),
                reason: format!(
                    "You claimed '{full}', which is false: on {sq} there is {actual_after} after the move (and {actual_before} before the move)."
                ),
            });
        }
    }
}

/// Builds the tight set of relevant positions for validating cited SAN moves:
/// `pos_before` + first 4 plies of PV #1, `pos_after` + first 4 plies of `after_move_pv`,
/// and `pos_before` after the first move of PV #2 and PV #3.
fn relevant_pv_positions(pos_before: &Chess, pos_after: &Chess, sheet: &PositionFactSheet) -> Vec<Chess> {
    let mut positions = vec![pos_before.clone(), pos_after.clone()];

    if let Some(pv1) = sheet.principal_variations.first() {
        let mut cur = pos_before.clone();
        for uci_s in pv1.uci_moves.iter().take(4) {
            if let Ok(uci) = uci_s.parse::<UciMove>()
                && let Ok(mv) = uci.to_move(&cur)
            {
                cur.play_unchecked(&mv);
                positions.push(cur.clone());
            } else {
                break;
            }
        }
    }

    {
        let mut cur = pos_after.clone();
        for san_s in sheet.after_move_pv.iter().take(4) {
            let clean = san_s.trim_end_matches(['+', '#']);
            if let Ok(san) = clean.parse::<San>()
                && let Ok(mv) = san.to_move(&cur)
            {
                cur.play_unchecked(&mv);
                positions.push(cur.clone());
            } else {
                break;
            }
        }
    }

    for pv in sheet.principal_variations.iter().skip(1).take(2) {
        if let Some(uci_s) = pv.uci_moves.first()
            && let Ok(uci) = uci_s.parse::<UciMove>()
            && let Ok(mv) = uci.to_move(pos_before)
        {
            let mut cur = pos_before.clone();
            cur.play_unchecked(&mv);
            positions.push(cur);
        }
    }

    positions
}

fn clause_prefix_before(text: &str, byte_idx: usize) -> &str {
    let min_start = byte_idx.saturating_sub(64);
    let mut safe_start = min_start;
    while safe_start < byte_idx && !text.is_char_boundary(safe_start) {
        safe_start += 1;
    }
    let slice = &text[safe_start..byte_idx];
    if let Some(rel) = slice.rfind(['.', '!', '?', '\n']) {
        &slice[rel + 1..]
    } else {
        slice
    }
}

fn check_cited_moves(
    text: &str,
    pos_before: &Chess,
    pos_after: &Chess,
    sheet: &PositionFactSheet,
    violations: &mut Vec<ClaimViolation>,
) {
    let pv_positions = relevant_pv_positions(pos_before, pos_after, sheet);

    for cap in san_token_regex().captures_iter(text) {
        let m = cap.get(1).expect("capture group 1");
        if let Some(next_ch) = text[m.end()..].chars().next()
            && (next_ch.is_alphanumeric() || next_ch == '+' || next_ch == '#')
        {
            continue;
        }

        let token = m.as_str();
        let clean = token.trim_end_matches(['+', '#']);
        let Ok(san) = clean.parse::<San>() else {
            continue;
        };

        let mut transitions: Vec<(Color, Chess)> = Vec::new();
        for p in &pv_positions {
            if let Ok(mv) = san.to_move(p) {
                let mover_color = p.turn();
                let mut next = p.clone();
                next.play_unchecked(&mv);
                transitions.push((mover_color, next));
            }
        }

        if transitions.is_empty() {
            violations.push(ClaimViolation {
                kind: ViolationKind::IllegalCitedMove,
                claim: token.to_string(),
                reason: format!(
                    "Cited move '{token}' is not legal before/after {} or in the immediate engine continuation.",
                    sheet.played_move_san
                ),
            });
            continue;
        }

        if token.ends_with('#') && !transitions.iter().any(|(_, nxt)| nxt.is_checkmate()) {
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongCaptureOrCheckClaim,
                claim: token.to_string(),
                reason: format!("Cited '{token}' as checkmate, but it is not checkmate."),
            });
        } else if token.ends_with('+') && !transitions.iter().any(|(_, nxt)| nxt.is_check()) {
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongCaptureOrCheckClaim,
                claim: token.to_string(),
                reason: format!("Cited '{token}' as a check ('+'), but it does not give check."),
            });
        }

        // When '+' or '#' is explicitly written, restrict side-attribution checks to transitions
        // that actually deliver check or checkmate (avoids false ties like non-check Qb6xd8).
        let effective_transitions: Vec<&(Color, Chess)> = if token.ends_with('#') {
            let m: Vec<_> = transitions.iter().filter(|(_, nxt)| nxt.is_checkmate()).collect();
            if m.is_empty() { transitions.iter().collect() } else { m }
        } else if token.ends_with('+') {
            let m: Vec<_> = transitions.iter().filter(|(_, nxt)| nxt.is_check()).collect();
            if m.is_empty() { transitions.iter().collect() } else { m }
        } else {
            transitions.iter().collect()
        };

        // 1. Move-number dot polarity check: "65..." must be Black, "65." must be White.
        let before_tok = &text[..m.start()];
        if trailing_black_move_num_regex().is_match(before_tok) {
            if !effective_transitions.iter().any(|(c, _)| *c == Color::Black) {
                violations.push(ClaimViolation {
                    kind: ViolationKind::WrongSideForMove,
                    claim: format!("... {token}"),
                    reason: format!(
                        "Move notation '...' denotes Black's move, but White plays {token} in this line."
                    ),
                });
            }
        } else if trailing_white_move_num_regex().is_match(before_tok)
            && !effective_transitions.iter().any(|(c, _)| *c == Color::White)
        {
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongSideForMove,
                claim: format!(". {token}"),
                reason: format!(
                    "Move notation '.' denotes White's move, but Black plays {token} in this line."
                ),
            });
        }

        let prefix = clause_prefix_before(text, m.start());
        if let Some(attr) = side_attribution_regex().captures(prefix)
            && let Some(named_color) = parse_color(&attr[1])
        {
            let valid_for_side = effective_transitions.iter().any(|(c, _)| *c == named_color);
            if !valid_for_side {
                let actual_side = color_word(!named_color);
                violations.push(ClaimViolation {
                    kind: ViolationKind::WrongSideForMove,
                    claim: format!("{} ... {token}", &attr[1]),
                    reason: format!(
                        "You wrote that {} plays {token}, which is wrong: {actual_side} plays {token} in this line.",
                        color_word(named_color)
                    ),
                });
            }
        }
    }

    let colors_for = |tok: &str| -> Vec<Color> {
        let clean = tok.trim_end_matches(['+', '#']);
        let Ok(san) = clean.parse::<San>() else {
            return Vec::new();
        };
        let mut all_matches: Vec<(Color, Chess)> = Vec::new();
        for p in &pv_positions {
            if let Ok(mv) = san.to_move(p) {
                let mut nxt = p.clone();
                nxt.play_unchecked(&mv);
                all_matches.push((p.turn(), nxt));
            }
        }
        let filtered: Vec<(Color, Chess)> = if tok.ends_with('#') {
            all_matches.iter().filter(|(_, n)| n.is_checkmate()).cloned().collect()
        } else if tok.ends_with('+') {
            all_matches.iter().filter(|(_, n)| n.is_check()).cloned().collect()
        } else {
            Vec::new()
        };
        let chosen = if filtered.is_empty() { &all_matches } else { &filtered };
        let mut out = Vec::new();
        for (c, _) in chosen {
            if !out.contains(c) {
                out.push(*c);
            }
        }
        out
    };

    // 2. "With <SAN>, <Side> <verb>" attribution check
    for cap in with_move_side_regex().captures_iter(text) {
        let tok = &cap[1];
        let Some(named_color) = parse_color(&cap[2]) else {
            continue;
        };
        let colors = colors_for(tok);
        if !colors.is_empty() && !colors.contains(&named_color) {
            let actual_side = color_word(!named_color);
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongSideForMove,
                claim: cap.get(0).expect("match").as_str().to_string(),
                reason: format!(
                    "You attributed {tok} to {}, but {actual_side} plays {tok}.",
                    color_word(named_color)
                ),
            });
        }
    }

    // 3. "SAN1 or SAN2" collapse check: reject opposite-side moves (e.g. "Qxd8 or Bxd8")
    //    AND sequential same-side moves from a single line (e.g. "Ke1 or Kd2", "Qa1+ or h6").
    for cap in san_or_san_regex().captures_iter(text) {
        let tok1 = &cap[1];
        let tok2 = &cap[2];
        let c1 = colors_for(tok1);
        let c2 = colors_for(tok2);
        if c1.len() == 1 && c2.len() == 1 && c1[0] != c2[0] {
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongSideForMove,
                claim: format!("{tok1} or {tok2}"),
                reason: format!(
                    "'{tok1} or {tok2}' conflates alternating {} and {} moves as options for one side.",
                    color_word(c1[0]),
                    color_word(c2[0])
                ),
            });
            continue;
        }
        if !c1.is_empty()
            && !c2.is_empty()
            && let (Ok(s1), Ok(s2)) = (
                tok1.trim_end_matches(['+', '#']).parse::<San>(),
                tok2.trim_end_matches(['+', '#']).parse::<San>(),
            )
        {
            let simultaneously_legal = pv_positions
                .iter()
                .any(|p| s1.to_move(p).is_ok() && s2.to_move(p).is_ok());
            if !simultaneously_legal {
                violations.push(ClaimViolation {
                    kind: ViolationKind::WrongSideForMove,
                    claim: format!("{tok1} or {tok2}"),
                    reason: format!(
                        "'{tok1} or {tok2}' conflates sequential moves in the continuation as simultaneous alternatives."
                    ),
                });
            }
        }
    }

    // 4. Same-subject "respond/play/follow up with SAN1 and (later|then) SAN2" opposite-side check
    for cap in same_subject_and_san_regex().captures_iter(text) {
        let tok1 = &cap[1];
        let tok2 = &cap[2];
        let c1 = colors_for(tok1);
        let c2 = colors_for(tok2);
        if c1.len() == 1 && c2.len() == 1 && c1[0] != c2[0] {
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongSideForMove,
                claim: format!("{tok1} and {tok2}"),
                reason: format!(
                    "'{tok1} and {tok2}' attributes alternating {} and {} moves to the same side.",
                    color_word(c1[0]),
                    color_word(c2[0])
                ),
            });
        }
    }
}

fn same_subject_and_san_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:respond(?:s|ing)?\s+with|play(?:s|ing)?|follow(?:s|ing)?\s+up\s+with|continue(?:s|ing)?\s+with)\s+(?:\d+(?:\.\.\.|\.)\s*)?(O-O-O[+#]?|O-O[+#]?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?)\s+and\s+(?:(?:later|then|next)\s+)?(?:\d+(?:\.\.\.|\.)\s*)?(O-O-O[+#]?|O-O[+#]?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?)\b",
        )
        .expect("valid same-subject-and-san regex")
    })
}

fn self_attack_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\battack(?:s|ed|ing)\s+(?:(?:white|black)(?:'s|’s)|his|her|their|its)\s+own\b",
        )
        .expect("valid self-attack regex")
    })
}

fn check_geometry_and_self_attack(text: &str, violations: &mut Vec<ClaimViolation>) {
    if let Some(m) = self_attack_regex().find(text) {
        violations.push(ClaimViolation {
            kind: ViolationKind::WrongCaptureOrCheckClaim,
            claim: m.as_str().to_string(),
            reason: "A chess move cannot attack its own piece; clarify which side is attacking which.".into(),
        });
    }

    for sentence in text.split(['.', '!', '?']) {
        let lower = sentence.to_ascii_lowercase();
        if lower.contains("diagonal")
            && lower.contains("rook")
            && !lower.contains("bishop")
            && !lower.contains("queen")
        {
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongCaptureOrCheckClaim,
                claim: "rook on diagonal".to_string(),
                reason: "Rooks move along files and ranks, never along diagonals.".into(),
            });
            break;
        }
        if (lower.contains("open file") || lower.contains("semi-open file"))
            && (lower.contains("bishop") || lower.contains("knight"))
            && !lower.contains("rook")
            && !lower.contains("queen")
        {
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongCaptureOrCheckClaim,
                claim: "minor piece on open file".to_string(),
                reason: "Only rooks and queens control open files; describe diagonals/outposts for bishops and knights.".into(),
            });
            break;
        }
    }
}

fn trailing_black_move_num_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b\d+\.\.\.\s*$").expect("valid black move-num regex"))
}

fn trailing_white_move_num_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b\d+\.\s*$").expect("valid white move-num regex"))
}

fn with_move_side_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\bwith\s+(?:\d+(?:\.\.\.|\.)\s*)?(O-O-O[+#]?|O-O[+#]?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?)\s*,\s*(white|black)\s+(?:plays?|prepares?|gains?|secures?|maintains?|follows?|forces?|takes?|gets?|creates?|controls?|threatens?|opens?|activates?|loses?|achieves?|builds?|keeps?)\b",
        )
        .expect("valid with-move-side regex")
    })
}

fn san_or_san_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\b(O-O-O[+#]?|O-O[+#]?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?)\s+or\s+(O-O-O[+#]?|O-O[+#]?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?)\b",
        )
        .expect("valid san-or-san regex")
    })
}

fn check_capture_targets(
    text: &str,
    pos_before: &Chess,
    pos_after: &Chess,
    sheet: &PositionFactSheet,
    violations: &mut Vec<ClaimViolation>,
) {
    // Collect actual captures (mover_color, captured_role, target_sq) along played move, PV#1, after_move_pv, and top alternatives.
    let mut actual_captures: Vec<(Color, Role, Square)> = Vec::new();
    let mut record_move_capture = |pos: &Chess, mv: &shakmaty::Move| {
        if mv.is_capture() {
            let cap_role = pos.board().role_at(mv.to()).unwrap_or(Role::Pawn);
            actual_captures.push((pos.turn(), cap_role, mv.to()));
        }
    };

    if let Ok(uci) = sheet.played_move_uci.parse::<UciMove>()
        && let Ok(mv) = uci.to_move(pos_before)
    {
        record_move_capture(pos_before, &mv);
    }
    if let Some(pv1) = sheet.principal_variations.first() {
        let mut cur = pos_before.clone();
        for uci_s in pv1.uci_moves.iter().take(4) {
            if let Ok(uci) = uci_s.parse::<UciMove>()
                && let Ok(mv) = uci.to_move(&cur)
            {
                record_move_capture(&cur, &mv);
                cur.play_unchecked(&mv);
            } else {
                break;
            }
        }
    }
    {
        let mut cur = pos_after.clone();
        for san_s in sheet.after_move_pv.iter().take(4) {
            let clean = san_s.trim_end_matches(['+', '#']);
            if let Ok(san) = clean.parse::<San>()
                && let Ok(mv) = san.to_move(&cur)
            {
                record_move_capture(&cur, &mv);
                cur.play_unchecked(&mv);
            } else {
                break;
            }
        }
    }
    for pv in sheet.principal_variations.iter().skip(1).take(2) {
        if let Some(uci_s) = pv.uci_moves.first()
            && let Ok(uci) = uci_s.parse::<UciMove>()
            && let Ok(mv) = uci.to_move(pos_before)
        {
            record_move_capture(pos_before, &mv);
        }
    }

    let mover_side = pos_before.turn();
    for cap in capture_target_regex().captures_iter(text) {
        let m = cap.get(0).expect("capture group 0");
        let owner_color = cap.get(1).and_then(|c| parse_color(c.as_str()));
        let Some(claimed_role) = parse_role(&cap[2]) else {
            continue;
        };
        let Ok(sq) = cap[3].to_ascii_lowercase().parse::<Square>() else {
            continue;
        };

        let matching = |&(cap_mover, role, target_sq): &(Color, Role, Square)| {
            target_sq == sq
                && role == claimed_role
                && owner_color.is_none_or(|oc| !cap_mover == oc)
        };

        let valid_anywhere = actual_captures.iter().any(matching);
        // Also ensure that if the clause references the played square/move without an opponent recapture,
        // it matches the piece actually captured on played_to.
        let clause = clause_prefix_before(text, m.start()).to_ascii_lowercase();
        let mentions_played = clause.contains(&sheet.played_move_san.to_ascii_lowercase())
            || (owner_color.is_none()
                && sq == sheet.played_to.inner()
                && !clause.contains(color_word(!mover_side).to_ascii_lowercase().as_str()));

        let contradicted_on_played = mentions_played
            && sq == sheet.played_to.inner()
            && !actual_captures.iter().any(|&(cm, r, s)| {
                cm == mover_side && r == claimed_role && s == sq
            });

        if !valid_anywhere || contradicted_on_played {
            let actual_before = pos_before
                .board()
                .piece_at(sq)
                .map(|p| format!("{} {:?}", color_word(p.color), p.role))
                .unwrap_or_else(|| "empty".to_string());
            let played_cap_hint = sheet
                .played_captured_role
                .as_ref()
                .map(|r| format!(" {} captured a {r} on {}.", sheet.played_move_san, sheet.played_to))
                .unwrap_or_default();
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongCaptureTarget,
                claim: m.as_str().to_string(),
                reason: format!(
                    "You wrote '{}', which is false: before the move {sq} held {actual_before}.{played_cap_hint}",
                    m.as_str()
                ),
            });
        }
    }

    // Reject invented "trade of queens" / "queen trade" when no queen is captured in the move or PV.
    let lower_text = text.to_ascii_lowercase();
    let claims_queen_trade = lower_text.contains("trade of queens")
        || lower_text.contains("queen trade")
        || lower_text.contains("exchange of queens")
        || lower_text.contains("queen exchange");
    if claims_queen_trade && !actual_captures.iter().any(|&(_, r, _)| r == Role::Queen) {
        violations.push(ClaimViolation {
            kind: ViolationKind::WrongCaptureTarget,
            claim: "trade of queens".to_string(),
            reason: "You claimed a trade/exchange of queens, but no queen is captured in this move or continuation.".to_string(),
        });
    }
}

fn check_sacrifice_role(
    text: &str,
    pos_before: &Chess,
    sheet: &PositionFactSheet,
    violations: &mut Vec<ClaimViolation>,
) {
    if !sheet.move_character.contains("sacrifice") {
        return;
    }
    let Ok(uci) = sheet.played_move_uci.parse::<UciMove>() else {
        return;
    };
    let Ok(mv) = uci.to_move(pos_before) else {
        return;
    };
    let moved_role = mv.role();
    let cap_role = sheet.played_captured_role.as_deref();

    for cap in sacrifice_role_regex().captures_iter(text) {
        let full = cap.get(0).expect("capture group 0").as_str();
        let Some(claimed_role) = parse_role(&cap[2]) else {
            continue;
        };
        if claimed_role != moved_role {
            let moved_word = match moved_role {
                Role::Pawn => "pawn",
                Role::Knight => "knight",
                Role::Bishop => "bishop",
                Role::Rook => "rook",
                Role::Queen => "queen",
                Role::King => "king",
            };
            let cap_note = cap_role
                .map(|c| format!("{} captured a {c} and sacrificed the {moved_word}", sheet.side_to_move))
                .unwrap_or_else(|| format!("{} sacrificed the {moved_word}", sheet.side_to_move));
            violations.push(ClaimViolation {
                kind: ViolationKind::WrongCaptureTarget,
                claim: full.to_string(),
                reason: format!(
                    "You wrote '{full}', which is false: {cap_note} on {}.",
                    sheet.played_to
                ),
            });
        }
    }
}

fn fork_claim_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\b(?:forks?|forking)\b").expect("valid fork regex"))
}

fn pin_claim_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\b(?:pins?|pinning|pinned)\b").expect("valid pin regex"))
}

fn skewer_claim_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\b(?:skewers?|skewering)\b").expect("valid skewer regex"))
}

fn back_rank_claim_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bback[- ]rank\b").expect("valid back-rank regex"))
}

fn check_phantom_tactics(
    text: &str,
    sheet: &PositionFactSheet,
    violations: &mut Vec<ClaimViolation>,
) {
    let has_motif = |kind: MotifKind, concept_sub: &str, prefix_lower: &str| {
        if sheet
            .motifs_after
            .iter()
            .chain(sheet.pv_motifs_after.iter())
            .any(|m| m.kind == kind)
            || sheet
                .prioritized_concepts
                .iter()
                .any(|c| c.name.contains(concept_sub))
        {
            return true;
        }
        let sub_lower = concept_sub.to_ascii_lowercase();
        let resolves_threat = prefix_lower.contains("neutraliz")
            || prefix_lower.contains("resolv")
            || prefix_lower.contains("prevent")
            || prefix_lower.contains("escap")
            || prefix_lower.contains("stop")
            || prefix_lower.contains("defend")
            || prefix_lower.contains("threat");
        resolves_threat
            && sheet
                .resolved_motifs
                .iter()
                .any(|r| r.to_ascii_lowercase().contains(&sub_lower))
    };

    let checks: [(&Regex, MotifKind, &str, &str); 4] = [
        (fork_claim_regex(), MotifKind::Fork, "Fork", "fork"),
        (pin_claim_regex(), MotifKind::Pin, "Pin", "pin"),
        (
            skewer_claim_regex(),
            MotifKind::Skewer,
            "Skewer",
            "skewer",
        ),
        (
            back_rank_claim_regex(),
            MotifKind::BackRankWeakness,
            "Back-Rank",
            "back-rank weakness",
        ),
    ];

    for (re, kind, concept_sub, label) in checks {
        if let Some(m) = re.find(text) {
            let prefix = clause_prefix_before(text, m.start()).to_ascii_lowercase();
            if has_motif(kind, concept_sub, &prefix) {
                continue;
            }
            let negated = prefix.contains("no ")
                || prefix.contains("not ")
                || prefix.contains("without ")
                || prefix.contains("avoid");
            if !negated {
                violations.push(ClaimViolation {
                    kind: ViolationKind::WrongCaptureOrCheckClaim,
                    claim: m.as_str().to_string(),
                    reason: format!(
                        "You claimed a '{label}', but there is no {label} motif in this position."
                    ),
                });
            }
        }
    }
}

fn check_capture_and_check_claims(
    text: &str,
    pos_before: &Chess,
    sheet: &PositionFactSheet,
    violations: &mut Vec<ClaimViolation>,
) {
    let lower = text.to_ascii_lowercase();
    let Ok(uci) = sheet.played_move_uci.parse::<UciMove>() else {
        return;
    };
    let Ok(mv) = uci.to_move(pos_before) else {
        return;
    };
    let mut pos_after = pos_before.clone();
    pos_after.play_unchecked(&mv);

    let played_lower = sheet.played_move_san.to_ascii_lowercase();
    // Only check direct claims attributing check/mate to the played move itself when it clearly didn't give check.
    if !pos_after.is_check()
        && (lower.contains(&format!("{played_lower} gives check"))
            || lower.contains(&format!("{played_lower} delivers check"))
            || lower.contains(&format!("{played_lower} is checkmate")))
    {
        violations.push(ClaimViolation {
            kind: ViolationKind::WrongCaptureOrCheckClaim,
            claim: "check/checkmate claim".into(),
            reason: format!(
                "Commentary claims {} gives check/checkmate, but the opponent king is not in check after {}.",
                sheet.played_move_san, sheet.played_move_san
            ),
        });
    }

    if !mv.is_capture()
        && (lower.contains(&format!("{played_lower} captures"))
            || lower.contains(&format!("{played_lower} takes")))
    {
        violations.push(ClaimViolation {
            kind: ViolationKind::WrongCaptureOrCheckClaim,
            claim: "capture claim".into(),
            reason: format!(
                "Commentary claims {} captures a piece, but {} is not a capture.",
                sheet.played_move_san, sheet.played_move_san
            ),
        });
    }
}

fn check_eval_polarity(
    text: &str,
    sheet: &PositionFactSheet,
    violations: &mut Vec<ClaimViolation>,
) {
    let lower = text.to_ascii_lowercase();
    let praise_phrases = [
        "excellent move",
        "brilliant move",
        "strong move",
        "best move",
        "great move",
        "winning move",
    ];
    let blunder_phrases = [
        "terrible blunder",
        "serious blunder",
        "loses on the spot",
        "costly blunder",
    ];

    if matches!(sheet.move_quality, MoveQuality::Blunder | MoveQuality::Mistake) && sheet.cp_loss >= 150 {
        let best_lower = sheet.best_move_san.to_ascii_lowercase();
        for phrase in praise_phrases {
            if let Some(idx) = lower.find(phrase) {
                let win_start = idx.saturating_sub(40);
                let win_end = (idx + phrase.len() + 28).min(lower.len());
                let window = &lower[win_start..win_end];
                let mentions_negation = window.contains("not the ")
                    || window.contains("not a ")
                    || window.contains("instead of")
                    || window.contains("missed ");
                let refers_to_best = window.contains(&best_lower);
                if !mentions_negation && !refers_to_best {
                    violations.push(ClaimViolation {
                        kind: ViolationKind::EvalPolarityMismatch,
                        claim: phrase.to_string(),
                        reason: format!(
                            "Commentary describes {} as '{phrase}', but engine classifies it as {} (loss of {} cp vs {}).",
                            sheet.played_move_san,
                            sheet.move_quality.label(),
                            sheet.cp_loss,
                            sheet.best_move_san
                        ),
                    });
                    break;
                }
            }
        }
    }

    if matches!(sheet.move_quality, MoveQuality::Best | MoveQuality::Brilliant) {
        for phrase in blunder_phrases {
            if lower.contains(phrase) {
                violations.push(ClaimViolation {
                    kind: ViolationKind::EvalPolarityMismatch,
                    claim: phrase.to_string(),
                    reason: format!(
                        "Commentary calls {} a '{phrase}', but it is the engine's {} move.",
                        sheet.played_move_san,
                        sheet.move_quality.label()
                    ),
                });
                break;
            }
        }
    }

    if sheet.eval_after.to_white_cp_clamped().abs() >= 250 {
        let downplay_phrases = ["slightly favorable", "slightly better", "roughly equal"];
        for phrase in downplay_phrases {
            if let Some(idx) = lower.find(phrase) {
                let win_start = idx.saturating_sub(24);
                let prefix = &lower[win_start..idx];
                if !prefix.contains("from ") && !prefix.contains("was ") && !prefix.contains("before ") {
                    violations.push(ClaimViolation {
                        kind: ViolationKind::EvalPolarityMismatch,
                        claim: phrase.to_string(),
                        reason: format!(
                            "You described the resulting position as '{phrase}', which understates the real advantage: {}",
                            sheet.eval_verdict
                        ),
                    });
                    break;
                }
            }
        }
    }
}

fn square_token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b([a-h][1-8])\b").expect("valid square regex"))
}

fn collect_san_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for cap in san_token_regex().captures_iter(text) {
        let m = cap.get(1).expect("capture group 1");
        if let Some(next_ch) = text[m.end()..].chars().next()
            && (next_ch.is_alphanumeric() || next_ch == '+' || next_ch == '#')
        {
            continue;
        }
        out.push(m.as_str().to_string());
    }
    out
}

fn normalize_san_token(tok: &str) -> String {
    tok.trim_end_matches(['+', '#']).to_string()
}

/// Computes the exact allow-listed squares and normalized SAN moves permitted during
/// Fact-Locked Polish: explicitly named squares, destination (and full disambiguated) squares
/// inside SAN moves from `verified_draft`, plus `sheet.played_from` / `sheet.played_to`.
pub fn polish_allow_lists(
    verified_draft: &str,
    sheet: &PositionFactSheet,
) -> (
    std::collections::BTreeSet<String>,
    std::collections::BTreeSet<String>,
) {
    let mut allowed_squares: std::collections::BTreeSet<String> = square_token_regex()
        .captures_iter(verified_draft)
        .map(|c| c[1].to_ascii_lowercase())
        .collect();
    allowed_squares.insert(sheet.played_from.to_string().to_ascii_lowercase());
    allowed_squares.insert(sheet.played_to.to_string().to_ascii_lowercase());

    let mut allowed_moves: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    allowed_moves.insert(normalize_san_token(&sheet.played_move_san));

    for tok in collect_san_tokens(verified_draft) {
        let norm = normalize_san_token(&tok);
        if let Ok(San::Normal { to, file, rank, .. }) = norm.parse::<San>() {
            allowed_squares.insert(to.to_string().to_ascii_lowercase());
            if let (Some(f), Some(r)) = (file, rank) {
                allowed_squares.insert(format!("{f}{r}"));
            }
        }
        allowed_moves.insert(norm);
    }

    (allowed_squares, allowed_moves)
}

/// Validates an LLM-polished commentary against both full ACT-Eval board verification
/// and a strict **Fact-Lock** ensuring the polish does not introduce any square, move,
/// ungrounded tactical label, or winning-side claim not justified by `verified_draft` or `sheet`.
pub fn verify_polish_against_draft(
    polished: &str,
    verified_draft: &str,
    sheet: &PositionFactSheet,
) -> VerificationReport {
    let mut report = verify_commentary(polished, sheet);
    let (draft_squares, draft_moves) = polish_allow_lists(verified_draft, sheet);

    for cap in square_token_regex().captures_iter(polished) {
        let sq = cap[1].to_ascii_lowercase();
        if !draft_squares.contains(&sq) {
            report.violations.push(ClaimViolation {
                kind: ViolationKind::WrongPieceLocation,
                claim: sq.clone(),
                reason: format!(
                    "Do not introduce square '{sq}' — only mention squares present in the verified draft or played move."
                ),
            });
        }
    }

    for tok in collect_san_tokens(polished) {
        let norm = normalize_san_token(&tok);
        if !draft_moves.contains(&norm) {
            report.violations.push(ClaimViolation {
                kind: ViolationKind::IllegalCitedMove,
                claim: tok.clone(),
                reason: format!(
                    "Do not introduce move '{tok}' — only cite moves present in the verified draft."
                ),
            });
        }
    }

    let has_motif_after = |kind: MotifKind| -> bool {
        sheet
            .motifs_after
            .iter()
            .chain(sheet.pv_motifs_after.iter())
            .any(|m| m.kind == kind)
    };
    let has_mate = matches!(sheet.eval_after, chess_core::EvalScore::Mate(_))
        || sheet.move_character == "delivering checkmate";
    let has_decisive = sheet.eval_after.to_white_cp_clamped().abs() >= 250 || has_mate;

    let tactic_locks: [(&str, &str, bool); 9] = [
        (
            "fork",
            r"(?i)\b(?:forks?|forking|forked)\b",
            has_motif_after(MotifKind::Fork),
        ),
        (
            "pin",
            r"(?i)\b(?:pins?|pinning|pinned)\b",
            has_motif_after(MotifKind::Pin),
        ),
        (
            "skewer",
            r"(?i)\b(?:skewers?|skewering|skewered)\b",
            has_motif_after(MotifKind::Skewer),
        ),
        (
            "sacrifice",
            r"(?i)\bsacrific(?:es?|ed|ing)\b",
            sheet.move_character.contains("sacrifice"),
        ),
        ("checkmate", r"(?i)\bcheckmate\b", has_mate),
        (
            "back-rank",
            r"(?i)\bback[- ]rank\b",
            has_motif_after(MotifKind::BackRankWeakness),
        ),
        (
            "blunder",
            r"(?i)\bblunder(?:s|ed|ing)?\b",
            sheet.move_quality == MoveQuality::Blunder,
        ),
        ("decisive", r"(?i)\bdecisive(?:ly)?\b", has_decisive),
        ("winning", r"(?i)\bwinning\b", has_decisive),
    ];
    for (kw, pat, justified_by_sheet) in tactic_locks {
        let re = Regex::new(pat).expect("valid lock regex");
        if re.is_match(polished) && !justified_by_sheet && !re.is_match(verified_draft) {
            report.violations.push(ClaimViolation {
                kind: ViolationKind::WrongCaptureOrCheckClaim,
                claim: kw.to_string(),
                reason: format!(
                    "Do not introduce '{kw}' since it is not in the verified draft or position facts."
                ),
            });
        }
    }

    let polished_lower = polished.replace('’', "'").to_ascii_lowercase();
    let eval_cp = sheet.eval_after.to_white_cp_clamped();
    if eval_cp >= 200 {
        for bad in [
            "black maintains pressure",
            "black keeps pressure",
            "black has the advantage",
            "black gains",
            "advantage for black",
            "favors black",
            "winning for black",
            "limits white's options",
            "leaves white in",
            "white has no escape",
            "white's lack of escape",
        ] {
            if polished_lower.contains(bad) {
                report.violations.push(ClaimViolation {
                    kind: ViolationKind::EvalPolarityMismatch,
                    claim: bad.to_string(),
                    reason: format!(
                        "You wrote '{bad}', which contradicts the real evaluation ({}).",
                        sheet.eval_verdict
                    ),
                });
                break;
            }
        }
    } else if eval_cp <= -200 {
        for bad in [
            "white maintains pressure",
            "white keeps pressure",
            "white has the advantage",
            "white gains",
            "advantage for white",
            "favors white",
            "winning for white",
            "limits black's options",
            "leaves black in",
            "black has no escape",
            "black's lack of escape",
        ] {
            if polished_lower.contains(bad) {
                report.violations.push(ClaimViolation {
                    kind: ViolationKind::EvalPolarityMismatch,
                    claim: bad.to_string(),
                    reason: format!(
                        "You wrote '{bad}', which contradicts the real evaluation ({}).",
                        sheet.eval_verdict
                    ),
                });
                break;
            }
        }
    }

    report.passed = report.violations.is_empty();
    report
}
