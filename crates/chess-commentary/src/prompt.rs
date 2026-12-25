#![forbid(unsafe_code)]

use chess_core::concepts::role_name;
use chess_core::{PositionFactSheet, parse_fen};
use regex::Regex;
use shakmaty::san::San;
use shakmaty::{Chess, Color, Move, Position, Square};
use std::collections::BTreeSet;
use std::sync::OnceLock;

use crate::types::{ChatMessage, CoachingLevel};
use crate::verifier::ClaimViolation;

fn san_candidate_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b(O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?)\b")
            .expect("valid SAN regex")
    })
}

/// Extracts candidate SAN moves mentioned in a user's Q&A question (e.g., "Why not Nxe5?")
/// and returns those that are legal in `fen_before`.
pub fn extract_legal_question_moves(fen_before: &str, question: &str) -> Vec<(String, Move)> {
    let Ok(pos) = parse_fen(fen_before) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for cap in san_candidate_regex().captures_iter(question) {
        let token = &cap[1];
        let clean = token.trim_end_matches(['+', '#']);
        if let Ok(san) = clean.parse::<San>()
            && let Ok(mv) = san.to_move(&pos)
            && !found.iter().any(|(s, _)| s == token)
        {
            found.push((token.to_string(), mv));
        }
    }
    found
}

fn persona_for_level(level: CoachingLevel) -> &'static str {
    match level {
        CoachingLevel::Beginner800 => {
            "You are a warm, clear chess coach speaking to an ~800-rated learner. \
             Use plain, vivid chess language: highlight hanging pieces, immediate threats, king safety, \
             and the core idea behind the move without drowning them in notation or jargon."
        }
        CoachingLevel::Club1500 => {
            "You are an insightful, engaging chess commentator speaking to an ~1500 club player. \
             Explain the real chess point of the move: what changed on the board, what tactical or positional idea it creates, \
             and the concrete continuation that matters."
        }
        CoachingLevel::Master2200 => {
            "You are a crisp Grandmaster annotator writing for a 2200+ player. Focus directly on \
             dynamic imbalances, initiative, prophylaxis, structural trade-offs, and the concrete critical lines."
        }
    }
}

pub fn build_commentary_messages(
    sheet: &PositionFactSheet,
    level: CoachingLevel,
) -> Vec<ChatMessage> {
    let system = format!(
        "{persona}\n\n\
         Strict Grounding & Output Rules:\n\
         1. Write ONLY 2 to 3 crisp, natural sentences (45-80 words total) of direct chess prose.\n\
         2. Output ONLY the commentary — no greeting, no heading, no bullet points, no apology, no meta-commentary.\n\
         3. Ground EVERY piece square, capture target, sacrificed piece, check, and follow-up move strictly in the verified facts below.\n\
         4. NEVER invent pieces on squares, NEVER confuse which piece was captured vs sacrificed, and NEVER swap White and Black when citing the continuation.\n\
         5. Never claim a piece attacks or threatens a square unless that attack or move appears in the facts below. If the player missed a better move, clearly contrast what was played against what was missed.\n\
         6. NEVER output engine numbers, 'cp loss', 'centipawns', or FEN strings.",
        persona = persona_for_level(level),
    );

    let user = format_factsheet_context(sheet);
    vec![
        ChatMessage {
            role: "system".into(),
            content: system,
        },
        ChatMessage {
            role: "user".into(),
            content: format!(
                "{user}\n\nWrite 2-3 natural coaching sentences explaining move {} ({}).",
                sheet.played_move_san, sheet.move_quality.label()
            ),
        },
    ]
}

fn format_sq_piece(pos: &Chess, sq: Square) -> String {
    match pos.board().piece_at(sq) {
        Some(p) => {
            let col = if p.color == Color::White {
                "White"
            } else {
                "Black"
            };
            let mut r = role_name(p.role).chars();
            let role_cap = match r.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), r.as_str()),
                None => "Piece".to_string(),
            };
            format!("{col} {role_cap}")
        }
        None => "empty".to_string(),
    }
}

fn describe_allowed_square_pieces(
    allowed_squares: &BTreeSet<String>,
    sheet: &PositionFactSheet,
) -> String {
    let Ok(pos_before) = parse_fen(&sheet.fen_before) else {
        return String::new();
    };
    let Ok(pos_after) = parse_fen(&sheet.fen_after) else {
        return String::new();
    };
    let mut pv_positions = Vec::new();
    let mut cur = pos_after.clone();
    for san_s in sheet.after_move_pv.iter().take(4) {
        let clean = san_s.trim_end_matches(['+', '#']);
        if let Ok(san) = clean.parse::<San>()
            && let Ok(mv) = san.to_move(&cur)
        {
            cur.play_unchecked(&mv);
            pv_positions.push(cur.clone());
        } else {
            break;
        }
    }

    let mut entries = Vec::new();
    for sq_str in allowed_squares {
        let Ok(sq) = sq_str.parse::<Square>() else {
            continue;
        };
        let b = format_sq_piece(&pos_before, sq);
        let a = format_sq_piece(&pos_after, sq);
        if b == a {
            if a == "empty" {
                let pv_piece = pv_positions
                    .iter()
                    .find_map(|p| p.board().piece_at(sq).map(|_| format_sq_piece(p, sq)));
                if let Some(pp) = pv_piece {
                    entries.push(format!("{sq_str}=empty (after follow-up: {pp})"));
                } else {
                    entries.push(format!("{sq_str}=empty"));
                }
            } else {
                entries.push(format!("{sq_str}={a}"));
            }
        } else {
            entries.push(format!("{sq_str}={b}->{a}"));
        }
    }
    entries.join(", ")
}

/// Builds an allowed-square-safe summary of the board state at the end of the
/// 3-ply continuation so the polish model never references stale pieces on vacated
/// squares (e.g. "rook on f1" after `24. Rxf4`) and never invents unallowed squares.
fn describe_post_pv_state_for_polish(
    allowed_squares: &std::collections::BTreeSet<String>,
    sheet: &PositionFactSheet,
) -> String {
    if sheet.after_move_pv.is_empty() {
        return String::new();
    }
    let Ok(pos_after) = chess_core::parse_fen(&sheet.fen_after) else {
        return String::new();
    };
    let mut cur = pos_after.clone();
    let mut touched: Vec<shakmaty::Square> = Vec::new();
    let mut replayed = 0usize;
    for san_s in sheet.after_move_pv.iter().take(3) {
        let clean = san_s.trim_end_matches(['+', '#']);
        let Ok(san) = clean.parse::<shakmaty::san::San>() else {
            break;
        };
        let Ok(mv) = san.to_move(&cur) else {
            break;
        };
        if let Some(from) = mv.from()
            && !touched.contains(&from)
        {
            touched.push(from);
        }
        let to = mv.to();
        if !touched.contains(&to) {
            touched.push(to);
        }
        cur.play_unchecked(&mv);
        replayed += 1;
    }
    if replayed == 0 {
        return String::new();
    }

    let mut vacated = Vec::new();
    let mut occupied = Vec::new();
    for &sq in &touched {
        let sq_s = sq.to_string();
        if let Some(p) = cur.board().piece_at(sq) {
            if allowed_squares.contains(&sq_s) {
                let col = if p.color == shakmaty::Color::White {
                    "White"
                } else {
                    "Black"
                };
                occupied.push(format!("{col} {} on {sq_s}", chess_core::concepts::role_name(p.role)));
            }
        } else if pos_after.board().piece_at(sq).is_some() {
            vacated.push(sq_s);
        }
    }

    let mut parts = Vec::new();
    if !occupied.is_empty() {
        parts.push(format!("now at {}", occupied.join(", ")));
    }
    if !vacated.is_empty() {
        parts.push(format!("vacated (now empty, NO piece left there): {}", vacated.join(", ")));
    }
    parts.join("; ")
}

/// Builds a compact **Fact-Locked Polish** prompt asking the model to refine an
/// already-verified causal draft into lively, audience-calibrated chess prose
/// without introducing any new squares, moves, or tactical claims.
pub fn build_polish_messages(
    verified_draft: &str,
    sheet: &PositionFactSheet,
    level: CoachingLevel,
) -> Vec<ChatMessage> {
    let system = format!(
        "{persona}\n\n\
         You are rewriting a verified chess coaching note into 2-3 natural, engaging sentences (40-80 words).\n\
         STRICT FACT-LOCK RULES:\n\
         1. Preserve every chess fact, square, move, capture, and evaluation judgment from the verified draft.\n\
         2. Do NOT add ANY square (such as e4, c6, f8) that is not already in the draft.\n\
         3. Do NOT add ANY chess move (SAN) that is not already in the draft.\n\
         4. Do NOT add ANY tactical label (fork, pin, skewer, sacrifice, checkmate, back-rank, blunder, decisive, winning) that is not already in the draft.\n\
         5. NEVER swap White and Black, never combine sequential continuation moves with 'or' (e.g. 'Ke1 or Kd2'), never write 'N...' notation for White moves, never claim a 'trade of queens' unless a queen is actually captured, and never change which side has the advantage.\n\
         6. Only name the exact piece shown for each square in 'Pieces on allowed squares' — never say a piece is 'left on' or 'threatened on' a square it already moved away from during the continuation.\n\
         7. Output ONLY the polished 2-3 sentences — no greeting, no heading, no bullet list, no apology.",
        persona = persona_for_level(level),
    );

    let (allowed_squares, allowed_moves) =
        crate::verifier::polish_allow_lists(verified_draft, sheet);
    let sq_pieces = describe_allowed_square_pieces(&allowed_squares, sheet);
    let post_pv_state = describe_post_pv_state_for_polish(&allowed_squares, sheet);
    let sq_list = allowed_squares.into_iter().collect::<Vec<_>>().join(", ");
    let mv_list = allowed_moves.into_iter().collect::<Vec<_>>().join(", ");
    let continuation_block = if sheet.after_move_pv_explained.is_empty() {
        String::new()
    } else {
        let lines = sheet
            .after_move_pv_explained
            .iter()
            .take(3)
            .enumerate()
            .map(|(idx, step)| format!("  {}. {step}", idx + 1))
            .collect::<Vec<_>>()
            .join("\n");
        let state_line = if post_pv_state.is_empty() {
            String::new()
        } else {
            format!("Board state AFTER continuation: {post_pv_state}\n")
        };
        format!("Exact continuation moves (who plays what):\n{lines}\n{state_line}")
    };

    let move_sep = if sheet.side_to_move == "Black" { "..." } else { "." };
    let user = format!(
        "Move: {}{move_sep} {} ({}, {})\n\
         Verified coaching draft:\n\
         {verified_draft}\n\
         {continuation_block}\
         Allowed SAN moves: {mv_list}\n\
         Allowed squares: {sq_list}\n\
         Pieces on allowed squares: {sq_pieces}\n\n\
         Polish this verified note into smooth, vivid coaching prose while using ONLY those allowed moves and squares:",
        sheet.fullmove_number.max(1),
        sheet.played_move_san,
        sheet.side_to_move,
        sheet.move_quality.label(),
    );

    vec![
        ChatMessage {
            role: "system".into(),
            content: system,
        },
        ChatMessage {
            role: "user".into(),
            content: user,
        },
    ]
}

pub fn build_qa_messages(
    sheet: &PositionFactSheet,
    level: CoachingLevel,
    question: &str,
    hypothetical_sheet: Option<&PositionFactSheet>,
    verified_summary: &str,
    hypothetical_summary: Option<&str>,
) -> Vec<ChatMessage> {
    let system = format!(
        "{persona}\n\n\
         Answer the student's question in 2 to 3 crisp, direct sentences.\n\
         - Ground every move, piece location, capture target, and evaluation claim strictly in the verified facts below.\n\
         - Never swap White and Black, never invent pieces on empty squares, and never print 'cp loss' or engine debug stats.",
        persona = persona_for_level(level),
    );

    let mut context = String::new();
    if !verified_summary.trim().is_empty() {
        context.push_str(&format!(
            "Verified summary of {}:\n{verified_summary}\n\n",
            sheet.played_move_san
        ));
    }
    context.push_str(&format_factsheet_context(sheet));
    if let Some(hyp) = hypothetical_sheet {
        context.push_str("\n\n--- ALTERNATIVE MOVE TESTED (");
        context.push_str(&hyp.played_move_san);
        context.push_str(") ---\n");
        if let Some(hs) = hypothetical_summary
            && !hs.trim().is_empty()
        {
            context.push_str(&format!("Verified summary: {hs}\n"));
        }
        context.push_str(&format_factsheet_context(hyp));
    }

    vec![
        ChatMessage {
            role: "system".into(),
            content: system,
        },
        ChatMessage {
            role: "user".into(),
            content: format!("{context}\n\nStudent question: {question}\n\nAnswer directly in 2-3 sentences:"),
        },
    ]
}

/// Builds a **single-turn** constrained prompt containing the accumulated factual corrections
/// so the model regenerates cleanly without emitting RLHF apology preambles.
pub fn build_repair_messages(
    original_messages: &[ChatMessage],
    _draft: &str,
    violations: &[ClaimViolation],
    sheet: &PositionFactSheet,
) -> Vec<ChatMessage> {
    let mut msgs = original_messages.to_vec();
    let issues_list = violations
        .iter()
        .enumerate()
        .map(|(i, v)| format!("{}. {}", i + 1, v.reason))
        .collect::<Vec<_>>()
        .join("\n");

    let played_fact = if sheet.played_move_detail.is_empty() {
        sheet.played_move_san.clone()
    } else {
        sheet.played_move_detail.clone()
    };

    let reminder = format!(
        "\n\nSTRICT FACT CORRECTIONS (obey EVERY point below; output ONLY 2-3 natural sentences — NEVER apologize, mention errors, or say 'let\\'s refine'):\n\
         {issues_list}\n\
         Confirmed move fact: {played_fact}\n\
         Confirmed board after {played}: {inv}",
        played = sheet.played_move_san,
        inv = sheet.board_inventory_after,
    );

    if let Some(last_user) = msgs.iter_mut().rev().find(|m| m.role == "user") {
        last_user.content.push_str(&reminder);
    } else {
        msgs.push(ChatMessage {
            role: "user".into(),
            content: reminder,
        });
    }
    msgs
}

pub fn format_factsheet_context(sheet: &PositionFactSheet) -> String {
    use chess_core::MoveQuality;

    let mut out = String::new();

    if sheet.fullmove_number > 0 {
        out.push_str(&format!(
            "Move {} ({} phase)\n",
            sheet.fullmove_number, sheet.game_phase
        ));
    } else {
        out.push_str(&format!("Phase: {}\n", sheet.game_phase));
    }

    if !sheet.recent_moves.is_empty() {
        out.push_str(&format!("Recent moves: {}\n", sheet.recent_moves));
    }

    let action = if sheet.played_move_detail.is_empty() {
        format!("{} played {}", sheet.side_to_move, sheet.played_move_san)
    } else {
        sheet.played_move_detail.clone()
    };
    out.push_str(&format!("Move played ({}): {action}\n", sheet.played_move_san));

    let verdict = if sheet.eval_verdict.is_empty() {
        sheet.move_quality.label().to_string()
    } else {
        sheet.eval_verdict.clone()
    };
    out.push_str(&format!(
        "Verdict: {} ({}). {verdict}\n",
        sheet.move_quality.label(),
        sheet.move_character
    ));

    let is_flawed = sheet.played_move_uci != sheet.best_move_uci
        && sheet.best_move_san != sheet.played_move_san
        && matches!(
            sheet.move_quality,
            MoveQuality::Inaccuracy | MoveQuality::Mistake | MoveQuality::Blunder
        );

    if is_flawed {
        let best_desc = if sheet.best_move_detail.is_empty() {
            sheet.best_move_san.clone()
        } else {
            format!("{} — {}", sheet.best_move_san, sheet.best_move_detail)
        };
        out.push_str(&format!(
            "WHY THIS MOVE IS FLAWED / WHAT WAS MISSED: Best move was {best_desc}.\n"
        ));
        for cf in sheet
            .prioritized_concepts
            .iter()
            .filter(|c| c.category == "Counterfactual")
            .take(2)
        {
            out.push_str(&format!("  - {}\n", cf.summary));
        }
        if !sheet.best_move_pv_explained.is_empty() {
            out.push_str(&format!("  Best line if {} had been played:\n", sheet.best_move_san));
            for (idx, step) in sheet.best_move_pv_explained.iter().take(3).enumerate() {
                out.push_str(&format!("    {}. {step}\n", idx + 1));
            }
        }
        if !sheet.after_move_pv_explained.is_empty() {
            out.push_str(&format!(
                "OPPONENT'S PUNISHMENT / EXPECTED REPLY AFTER {}:\n",
                sheet.played_move_san
            ));
            for (idx, step) in sheet.after_move_pv_explained.iter().take(3).enumerate() {
                out.push_str(&format!("  {}. {step}\n", idx + 1));
            }
            if !sheet.after_pv_board_state.is_empty() {
                out.push_str(&format!(
                    "  Board state after punishment: {}\n",
                    sheet.after_pv_board_state
                ));
            }
        }
    } else {
        if sheet.played_move_uci == sheet.best_move_uci || sheet.best_move_san == sheet.played_move_san {
            out.push_str(&format!(
                "Engine check: {} was the top choice.\n",
                sheet.played_move_san
            ));
        } else {
            let best_desc = if sheet.best_move_detail.is_empty() {
                sheet.best_move_san.clone()
            } else {
                format!("{} — {}", sheet.best_move_san, sheet.best_move_detail)
            };
            out.push_str(&format!(
                "Alternative: Engine slightly preferred {best_desc}.\n"
            ));
        }
        if !sheet.after_move_pv_explained.is_empty() {
            out.push_str(&format!(
                "EXPECTED CONTINUATION AFTER {}:\n",
                sheet.played_move_san
            ));
            for (idx, step) in sheet.after_move_pv_explained.iter().take(3).enumerate() {
                out.push_str(&format!("  {}. {step}\n", idx + 1));
            }
            if !sheet.after_pv_board_state.is_empty() {
                out.push_str(&format!(
                    "  Board state after continuation: {}\n",
                    sheet.after_pv_board_state
                ));
            }
        }
    }

    let mut changes: Vec<String> = Vec::new();
    for m in sheet.new_motifs_after.iter().take(3) {
        changes.push(format!("- {m}"));
    }
    for r in sheet.resolved_motifs.iter().take(2) {
        changes.push(format!("- Resolved: {r}"));
    }
    for c in sheet
        .prioritized_concepts
        .iter()
        .filter(|c| c.category != "Counterfactual")
        .take(3)
    {
        if !changes.iter().any(|existing| existing.contains(&c.summary)) {
            changes.push(format!("- {}: {}", c.name, c.summary));
        }
        if changes.len() >= 4 {
            break;
        }
    }
    if !changes.is_empty() {
        out.push_str(&format!("Key board changes AFTER {}:\n", sheet.played_move_san));
        for line in changes {
            out.push_str(&line);
            out.push('\n');
        }
    }

    if !sheet.board_inventory_after.is_empty() {
        out.push_str(&format!(
            "Verified pieces on the board AFTER {}: {}\n",
            sheet.played_move_san, sheet.board_inventory_after
        ));
    }

    out.trim_end().to_string()
}
