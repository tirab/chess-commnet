#![forbid(unsafe_code)]

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use shakmaty::fen::Fen;
use shakmaty::san::{San, SanPlus};
use shakmaty::uci::UciMove;
use shakmaty::{Chess, Color, Move, Position, Role, Square};

use crate::concepts::{
    BoardConcepts, ConceptScores, MotifInstance, MotifKind, SideColor, extract_concepts,
    piece_value_cp, role_name,
};
use crate::game::parse_fen;
use crate::{CoreError, Sq};

/// Engine evaluation expressed strictly from **White's perspective**.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvalScore {
    Centipawns(i32),
    /// Positive = White mates in N; Negative = Black mates in |N|.
    Mate(i32),
}

impl EvalScore {
    pub fn to_white_cp_clamped(&self) -> i32 {
        match *self {
            EvalScore::Centipawns(cp) => cp.clamp(-2000, 2000),
            EvalScore::Mate(m) => {
                if m >= 0 {
                    2000 - m.min(50) * 10
                } else {
                    -2000 + (-m).min(50) * 10
                }
            }
        }
    }

    pub fn format_short(&self) -> String {
        match *self {
            EvalScore::Centipawns(cp) => {
                let pawns = cp as f32 / 100.0;
                if cp > 0 {
                    format!("+{pawns:.2}")
                } else {
                    format!("{pawns:.2}")
                }
            }
            EvalScore::Mate(m) => {
                if m > 0 {
                    format!("+M{m}")
                } else {
                    format!("-M{}", m.abs())
                }
            }
        }
    }

    /// Win probability from White's perspective in `[0.0, 1.0]` using Lichess sigmoid.
    pub fn white_win_prob(&self) -> f32 {
        match *self {
            EvalScore::Mate(m) => {
                if m >= 0 {
                    1.0
                } else {
                    0.0
                }
            }
            EvalScore::Centipawns(cp) => 1.0 / (1.0 + (-0.00368208 * cp as f32).exp()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PvLine {
    pub multipv: usize,
    pub depth: u32,
    pub score: EvalScore,
    pub uci_moves: Vec<String>,
    pub san_moves: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineAnalysis {
    pub backend: String,
    pub depth: u32,
    pub pvs: Vec<PvLine>,
}

impl EngineAnalysis {
    pub fn best_pv(&self) -> Option<&PvLine> {
        self.pvs.first()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoveQuality {
    Brilliant,
    Best,
    Good,
    Inaccuracy,
    Mistake,
    Blunder,
}

impl MoveQuality {
    pub fn label(&self) -> &'static str {
        match self {
            MoveQuality::Brilliant => "Brilliant",
            MoveQuality::Best => "Best",
            MoveQuality::Good => "Good",
            MoveQuality::Inaccuracy => "Inaccuracy",
            MoveQuality::Mistake => "Mistake",
            MoveQuality::Blunder => "Blunder",
        }
    }
}

pub fn classify_move_quality(
    side_to_move: Color,
    best_eval: EvalScore,
    played_eval: EvalScore,
    is_best_move: bool,
) -> (MoveQuality, i32) {
    let sign = if side_to_move == Color::White { 1 } else { -1 };
    let best_cp = best_eval.to_white_cp_clamped() * sign;
    let played_cp = played_eval.to_white_cp_clamped() * sign;
    let cp_loss = (best_cp - played_cp).max(0);

    let best_wp = if side_to_move == Color::White {
        best_eval.white_win_prob()
    } else {
        1.0 - best_eval.white_win_prob()
    };
    let played_wp = if side_to_move == Color::White {
        played_eval.white_win_prob()
    } else {
        1.0 - played_eval.white_win_prob()
    };
    let wp_loss = (best_wp - played_wp).max(0.0);

    let quality = if is_best_move || cp_loss <= 15 {
        MoveQuality::Best
    } else if wp_loss <= 0.05 && cp_loss <= 55 {
        MoveQuality::Good
    } else if wp_loss <= 0.12 && cp_loss <= 130 {
        MoveQuality::Inaccuracy
    } else if wp_loss <= 0.22 && cp_loss <= 280 {
        MoveQuality::Mistake
    } else {
        MoveQuality::Blunder
    };
    (quality, cp_loss)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConceptDelta {
    pub name: String,
    pub category: String,
    /// Change caused by the played move from the moving side's perspective (>0 = improved for mover).
    pub delta_played: f32,
    /// Change that the engine's best move would have achieved from the moving side's perspective.
    pub delta_best: Option<f32>,
    pub summary: String,
    pub highlight_squares: Vec<Sq>,
    pub arrows: Vec<(Sq, Sq)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PositionFactSheet {
    pub fen_before: String,
    pub fen_after: String,
    pub side_to_move: String,
    pub played_move_san: String,
    pub played_move_uci: String,
    pub played_from: Sq,
    pub played_to: Sq,
    pub move_quality: MoveQuality,
    pub cp_loss: i32,
    pub eval_before: EvalScore,
    pub eval_after: EvalScore,
    pub eval_best: EvalScore,
    pub best_move_san: String,
    pub best_move_uci: String,
    pub best_from: Option<Sq>,
    pub best_to: Option<Sq>,
    pub principal_variations: Vec<PvLine>,
    pub after_move_pv: Vec<String>,
    pub game_phase: String,
    pub move_character: String,
    pub recent_moves: String,
    pub prioritized_concepts: Vec<ConceptDelta>,
    pub motifs_after: Vec<MotifInstance>,
    pub legal_attacks_after: Vec<String>,
    pub material_summary: String,
    pub engine_backend: String,
    #[serde(default)]
    pub fullmove_number: u32,
    #[serde(default)]
    pub played_move_detail: String,
    #[serde(default)]
    pub best_move_detail: String,
    #[serde(default)]
    pub played_captured_role: Option<String>,
    #[serde(default)]
    pub eval_verdict: String,
    #[serde(default)]
    pub after_move_pv_explained: Vec<String>,
    #[serde(default)]
    pub best_move_pv_explained: Vec<String>,
    #[serde(default)]
    pub best_pv_formatted: String,
    #[serde(default)]
    pub after_pv_formatted: String,
    #[serde(default)]
    pub board_inventory_after: String,
    #[serde(default)]
    pub new_motifs_after: Vec<String>,
    #[serde(default)]
    pub resolved_motifs: Vec<String>,
    #[serde(default)]
    pub best_move_purpose: Option<String>,
    #[serde(default)]
    pub after_reply_purpose: Option<String>,
    #[serde(default)]
    pub opponent_king_uncastled_sq: Option<String>,
    #[serde(default)]
    pub pv_motifs_after: Vec<MotifInstance>,
    #[serde(default)]
    pub pv_tactical_setup: Option<String>,
    #[serde(default)]
    pub after_pv_board_state: String,
}

/// Builds a grounded `PositionFactSheet` combining board concepts before/after the
/// played move, counterfactual concepts after the engine's best move, and Multi-PV lines.
pub fn build_factsheet(
    fen_before: &str,
    played_uci: &str,
    analysis_before: &EngineAnalysis,
    eval_after: EvalScore,
) -> Result<PositionFactSheet, CoreError> {
    build_factsheet_with_context(
        fen_before,
        played_uci,
        analysis_before,
        eval_after,
        Vec::new(),
        String::new(),
    )
}

pub fn build_factsheet_with_context(
    fen_before: &str,
    played_uci: &str,
    analysis_before: &EngineAnalysis,
    eval_after: EvalScore,
    after_move_pv: Vec<String>,
    recent_moves: String,
) -> Result<PositionFactSheet, CoreError> {
    let pos_before = parse_fen(fen_before)?;
    let side = pos_before.turn();
    let uci: UciMove = played_uci.trim().parse().map_err(|e| CoreError::IllegalMove {
        mv: format!("{played_uci} ({e})"),
        fen: fen_before.to_string(),
    })?;
    let mv = uci.to_move(&pos_before).map_err(|e| CoreError::IllegalMove {
        mv: format!("{played_uci} ({e})"),
        fen: fen_before.to_string(),
    })?;

    let played_from = mv.from().unwrap_or(mv.to());
    let played_to = mv.to();
    let mut pos_after = pos_before.clone();
    let san_plus = SanPlus::from_move_and_play_unchecked(&mut pos_after, &mv);
    let fen_after =
        Fen::from_position(pos_after.clone(), shakmaty::EnPassantMode::Legal).to_string();

    let best_pv = analysis_before.best_pv();
    let best_uci = best_pv
        .and_then(|pv| pv.uci_moves.first().cloned())
        .unwrap_or_else(|| played_uci.to_string());
    let best_san = best_pv
        .and_then(|pv| pv.san_moves.first().cloned())
        .unwrap_or_else(|| san_plus.to_string());
    let eval_best = best_pv.map(|pv| pv.score).unwrap_or(eval_after);
    let eval_before = eval_best;

    let is_best_move = best_uci == played_uci;
    let (move_quality, cp_loss) =
        classify_move_quality(side, eval_best, eval_after, is_best_move);

    let concepts_before = extract_concepts(&pos_before);
    let concepts_after = extract_concepts(&pos_after);

    let (best_from, best_to, best_mv_opt, concepts_best) =
        compute_best_move_concepts(&pos_before, &best_uci);
    let game_phase = classify_game_phase(&pos_before);
    let move_character = classify_move_character(
        &pos_before,
        &mv,
        &pos_after,
        side,
        &concepts_before,
        &concepts_after,
        eval_best,
        eval_after,
        cp_loss,
    );

    let mut played_move_detail =
        describe_move_action(&pos_before, &mv, &san_plus.to_string(), &pos_after);
    if move_character.starts_with("piece sacrifice") {
        played_move_detail.push_str(&format!(
            " — offering {}'s {} on {played_to} as a sacrifice",
            color_label(side),
            role_name(mv.role())
        ));
    }
    let best_move_detail = if let Some(ref bmv) = best_mv_opt {
        let mut pos_best = pos_before.clone();
        pos_best.play_unchecked(bmv);
        describe_move_action(&pos_before, bmv, &best_san, &pos_best)
    } else {
        played_move_detail.clone()
    };
    let played_captured_role = mv
        .is_capture()
        .then(|| {
            let cap = pos_before
                .board()
                .role_at(played_to)
                .unwrap_or(Role::Pawn);
            role_name(cap).to_string()
        });
    let eval_verdict = describe_eval_verdict(side, eval_before, eval_after, cp_loss);

    let best_pv_san: &[String] = best_pv
        .map(|pv| pv.san_moves.as_slice())
        .unwrap_or(&[]);
    let after_move_pv_explained = narrate_san_pv(&pos_after, &after_move_pv, 3);
    let after_pv_board_state = summarize_post_pv_board_state(&pos_after, &after_move_pv, 3);
    let best_move_pv_explained = narrate_san_pv(&pos_before, best_pv_san, 3);
    let best_pv_formatted = format_pgn_pv(&pos_before, best_pv_san, 6);
    let after_pv_formatted = format_pgn_pv(&pos_after, &after_move_pv, 6);
    let board_inventory_after = format_board_inventory(&pos_after);
    let (new_motifs_after, resolved_motifs) = diff_motifs(&concepts_before, &concepts_after, side);
    let (pv_motifs_after, pv_tactical_setup) =
        extract_pv_followup_motifs(&pos_after, side, &after_move_pv, &concepts_after.motifs);

    let best_move_purpose = match (&best_mv_opt, &concepts_best) {
        (Some(bmv), Some(bc)) => summarize_move_purpose(&pos_before, bmv, &concepts_before, bc),
        _ => None,
    };
    let after_reply_purpose = after_move_pv.first().and_then(|san_s| {
        let clean = san_s.trim_end_matches(['+', '#']);
        let san = clean.parse::<San>().ok()?;
        let reply_mv = san.to_move(&pos_after).ok()?;
        let mut next_pos = pos_after.clone();
        next_pos.play_unchecked(&reply_mv);
        let reply_c = extract_concepts(&next_pos);
        summarize_move_purpose(&pos_after, &reply_mv, &concepts_after, &reply_c)
    });
    let fullmove_number = pos_before.fullmoves().get();
    let opp_king_start = match side {
        Color::White => Square::E8,
        Color::Black => Square::E1,
    };
    let opponent_king_uncastled_sq = (fullmove_number >= 6
        && pos_after
            .board()
            .piece_at(opp_king_start)
            .is_some_and(|p| p.role == Role::King && p.color == !side))
    .then(|| opp_king_start.to_string());

    let prioritized_concepts = prioritize_concepts(
        side,
        &concepts_before,
        &concepts_after,
        concepts_best.as_ref(),
        played_from,
        played_to,
        best_from,
        best_to,
        is_best_move,
        &best_san,
        &san_plus.to_string(),
    );

    Ok(PositionFactSheet {
        fen_before: fen_before.to_string(),
        fen_after,
        side_to_move: match side {
            Color::White => "White".to_string(),
            Color::Black => "Black".to_string(),
        },
        played_move_san: san_plus.to_string(),
        played_move_uci: played_uci.to_string(),
        played_from: Sq(played_from),
        played_to: Sq(played_to),
        move_quality,
        cp_loss,
        eval_before,
        eval_after,
        eval_best,
        best_move_san: best_san,
        best_move_uci: best_uci,
        best_from: best_from.map(Sq),
        best_to: best_to.map(Sq),
        principal_variations: analysis_before.pvs.clone(),
        after_move_pv,
        game_phase,
        move_character,
        recent_moves,
        prioritized_concepts,
        motifs_after: concepts_after.motifs,
        legal_attacks_after: concepts_after.legal_attacks,
        material_summary: concepts_after.material_summary,
        engine_backend: analysis_before.backend.clone(),
        fullmove_number,
        played_move_detail,
        best_move_detail,
        played_captured_role,
        eval_verdict,
        after_move_pv_explained,
        best_move_pv_explained,
        best_pv_formatted,
        after_pv_formatted,
        board_inventory_after,
        new_motifs_after,
        resolved_motifs,
        best_move_purpose,
        after_reply_purpose,
        opponent_king_uncastled_sq,
        pv_motifs_after,
        pv_tactical_setup,
        after_pv_board_state,
    })
}

fn classify_game_phase(pos: &Chess) -> String {
    let board = pos.board();
    let mut non_pawn_material = 0i32;
    for color in [Color::White, Color::Black] {
        let m = board.material_side(color);
        non_pawn_material +=
            m.knight as i32 * 3 + m.bishop as i32 * 3 + m.rook as i32 * 5 + m.queen as i32 * 9;
    }
    let fullmoves = pos.fullmoves().get();
    if non_pawn_material <= 26 {
        "Endgame".to_string()
    } else if fullmoves <= 10 && non_pawn_material >= 54 {
        "Opening".to_string()
    } else {
        "Middlegame".to_string()
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_move_character(
    pos_before: &Chess,
    mv: &Move,
    pos_after: &Chess,
    side: Color,
    before: &BoardConcepts,
    after: &BoardConcepts,
    eval_best: EvalScore,
    eval_after: EvalScore,
    cp_loss: i32,
) -> String {
    if pos_after.is_checkmate() {
        return "delivering checkmate".to_string();
    }
    if mv.is_castle() {
        return "castling to safeguard the king".to_string();
    }
    if mv.promotion().is_some() {
        return "pawn promotion".to_string();
    }
    let sign = if side == Color::White { 1.0 } else { -1.0 };
    let mat_delta = (after.scores.material_cp - before.scores.material_cp) * sign;
    let eval_holds = {
        let best_s = eval_best.to_white_cp_clamped() * sign as i32;
        let after_s = eval_after.to_white_cp_clamped() * sign as i32;
        (best_s - after_s <= 60) && cp_loss <= 40
    };

    let moved_role = mv.promotion().unwrap_or_else(|| mv.role());
    let moved_val = piece_value_cp(moved_role);
    let captured_val = if mv.is_capture() {
        pos_before
            .board()
            .role_at(mv.to())
            .map(piece_value_cp)
            .unwrap_or(100)
    } else {
        0
    };
    let sq_after = mv.to();
    let occ_after = pos_after.board().occupied();
    let enemy_attackers = pos_after.board().attacks_to(sq_after, !side, occ_after);
    let friendly_defenders = pos_after.board().attacks_to(sq_after, side, occ_after);
    let attacked_by_lesser = enemy_attackers.into_iter().any(|a_sq| {
        pos_after
            .board()
            .role_at(a_sq)
            .is_some_and(|r| piece_value_cp(r) < moved_val)
    });
    let left_en_prise = moved_role != Role::Pawn
        && moved_role != Role::King
        && !enemy_attackers.is_empty()
        && (attacked_by_lesser || friendly_defenders.is_empty());

    if left_en_prise && eval_holds && captured_val + 150 < moved_val {
        return if pos_after.is_check() {
            "piece sacrifice with check".to_string()
        } else {
            "piece sacrifice for initiative".to_string()
        };
    }
    if left_en_prise && cp_loss >= 150 {
        return "blunder leaving a piece vulnerable".to_string();
    }
    if pos_after.is_check() && mv.is_capture() {
        return "forcing capturing check".to_string();
    }
    if pos_after.is_check() {
        return "forcing check".to_string();
    }
    if mat_delta < -150.0 && eval_holds {
        return "sound sacrifice for initiative".to_string();
    }
    let before_mat_mover = before.scores.material_cp * sign / 100.0;
    let after_mat_mover = after.scores.material_cp * sign / 100.0;
    if mv.is_capture() && before_mat_mover <= -0.8 && after_mat_mover.abs() <= 0.85 {
        return "recapture".to_string();
    }
    if mv.is_capture() {
        return "tactical capture".to_string();
    }
    if mv.role() == Role::Pawn
        && matches!(
            mv.to().file(),
            shakmaty::File::C | shakmaty::File::D | shakmaty::File::E | shakmaty::File::F
        )
    {
        return "central pawn advance".to_string();
    }
    let developed_from_back = mv.from().is_some_and(|from| {
        let back = match side {
            Color::White => shakmaty::Rank::First,
            Color::Black => shakmaty::Rank::Eighth,
        };
        from.rank() == back && matches!(mv.role(), Role::Knight | Role::Bishop)
    });
    if developed_from_back {
        return "piece development".to_string();
    }
    if pos_before.fullmoves().get() <= 12 {
        "opening positioning move".to_string()
    } else {
        "positional maneuvering move".to_string()
    }
}

fn color_label(c: Color) -> &'static str {
    match c {
        Color::White => "White",
        Color::Black => "Black",
    }
}

/// Builds an unambiguous English description of `mv` played from `pos_before`.
fn describe_move_action(pos_before: &Chess, mv: &Move, san: &str, pos_after: &Chess) -> String {
    let side = pos_before.turn();
    let side_str = color_label(side);
    let opp_str = color_label(!side);
    let check_suffix = if pos_after.is_checkmate() {
        ", delivering checkmate"
    } else if pos_after.is_check() {
        ", giving check"
    } else if mv.is_capture() {
        " (not a check)"
    } else {
        " (quiet move, not a capture, not a check)"
    };

    if mv.is_castle() {
        let wing = if san.starts_with("O-O-O") {
            "queenside (O-O-O)"
        } else {
            "kingside (O-O)"
        };
        return format!("{side_str} castled {wing}{check_suffix}");
    }

    let piece = role_name(mv.role());
    let from = mv.from().unwrap_or(mv.to());
    let to = mv.to();
    let cap_part = if mv.is_capture() {
        let cap_role = pos_before.board().role_at(to).unwrap_or(Role::Pawn);
        format!(", capturing {opp_str}'s {} on {to}", role_name(cap_role))
    } else {
        String::new()
    };
    let promo_part = mv
        .promotion()
        .map(|r| format!(", promoting to a {}", role_name(r)))
        .unwrap_or_default();

    format!("{side_str}'s {piece} moved from {from} to {to}{cap_part}{promo_part}{check_suffix}")
}

fn eval_side_phrase(score: EvalScore) -> String {
    match score {
        EvalScore::Mate(m) if m >= 0 => format!("White has forced checkmate in {}", m.max(1)),
        EvalScore::Mate(m) => format!("Black has forced checkmate in {}", m.abs().max(1)),
        EvalScore::Centipawns(cp) if cp >= 500 => "White holds a decisive advantage".to_string(),
        EvalScore::Centipawns(cp) if cp >= 200 => "White holds a winning advantage".to_string(),
        EvalScore::Centipawns(cp) if cp >= 90 => "White has a clear advantage".to_string(),
        EvalScore::Centipawns(cp) if cp >= 35 => "White is slightly better".to_string(),
        EvalScore::Centipawns(cp) if cp <= -500 => "Black holds a decisive advantage".to_string(),
        EvalScore::Centipawns(cp) if cp <= -200 => "Black holds a winning advantage".to_string(),
        EvalScore::Centipawns(cp) if cp <= -90 => "Black has a clear advantage".to_string(),
        EvalScore::Centipawns(cp) if cp <= -35 => "Black is slightly better".to_string(),
        _ => "the position is roughly equal".to_string(),
    }
}

fn describe_eval_verdict(
    side: Color,
    eval_before: EvalScore,
    eval_after: EvalScore,
    cp_loss: i32,
) -> String {
    let side_str = color_label(side);
    let sign = if side == Color::White { 1 } else { -1 };
    let before_mover_cp = eval_before.to_white_cp_clamped() * sign;
    let after_phrase = eval_side_phrase(eval_after);

    if cp_loss >= 250 && before_mover_cp >= 200 {
        format!("{side_str} missed a winning position; now {after_phrase}.")
    } else if cp_loss >= 250 {
        format!("{side_str} made a serious mistake that turned the tide; now {after_phrase}.")
    } else if cp_loss >= 120 {
        format!("{side_str} surrendered the initiative; now {after_phrase}.")
    } else {
        let mut chars = after_phrase.chars();
        match chars.next() {
            Some(first) => format!("{}{}.", first.to_ascii_uppercase(), chars.as_str()),
            None => "The position is roughly equal.".to_string(),
        }
    }
}

fn narrate_san_pv(start_pos: &Chess, san_moves: &[String], limit: usize) -> Vec<String> {
    let mut cur = start_pos.clone();
    let mut out = Vec::new();
    for san_s in san_moves.iter().take(limit) {
        let clean = san_s.trim_end_matches(['+', '#']);
        let Ok(san) = clean.parse::<San>() else {
            break;
        };
        let Ok(mv) = san.to_move(&cur) else {
            break;
        };
        let side = cur.turn();
        let side_str = color_label(side);
        let opp_str = color_label(!side);
        let move_num = cur.fullmoves().get();
        let numbered = if side == Color::White {
            format!("{move_num}. {san_s}")
        } else {
            format!("{move_num}... {san_s}")
        };
        let mut next = cur.clone();
        next.play_unchecked(&mv);

        let check_note = if next.is_checkmate() {
            ", delivering checkmate"
        } else if next.is_check() {
            ", giving check"
        } else {
            ""
        };
        let action = if mv.is_castle() {
            let wing = if san_s.starts_with("O-O-O") {
                "queenside"
            } else {
                "kingside"
            };
            format!("{side_str} castles {wing}{check_note}")
        } else {
            let piece = role_name(mv.role());
            let from = mv.from().unwrap_or(mv.to());
            let to = mv.to();
            if mv.is_capture() {
                let cap_role = cur.board().role_at(to).unwrap_or(Role::Pawn);
                format!(
                    "{side_str}'s {piece} captures {opp_str}'s {} on {to}{check_note}",
                    role_name(cap_role)
                )
            } else {
                format!("{side_str}'s {piece} moves from {from} to {to}{check_note}")
            }
        };
        out.push(format!("{side_str} plays {numbered} ({action})"));
        cur = next;
    }
    out
}

fn format_pgn_pv(start_pos: &Chess, san_moves: &[String], limit: usize) -> String {
    let mut cur = start_pos.clone();
    let mut parts = Vec::new();
    for (idx, san_s) in san_moves.iter().take(limit).enumerate() {
        let clean = san_s.trim_end_matches(['+', '#']);
        let Ok(san) = clean.parse::<San>() else {
            break;
        };
        let Ok(mv) = san.to_move(&cur) else {
            break;
        };
        if cur.turn() == Color::White {
            parts.push(format!("{}. {san_s}", cur.fullmoves().get()));
        } else if idx == 0 {
            parts.push(format!("{}... {san_s}", cur.fullmoves().get()));
        } else {
            parts.push(san_s.clone());
        }
        cur.play_unchecked(&mv);
    }
    parts.join(" ")
}

fn format_board_inventory(pos: &Chess) -> String {
    let board = pos.board();
    let side_inv = |color: Color| -> String {
        let mut groups = Vec::new();
        let roles = [
            (Role::King, "King", "Kings"),
            (Role::Queen, "Queen", "Queens"),
            (Role::Rook, "Rook", "Rooks"),
            (Role::Bishop, "Bishop", "Bishops"),
            (Role::Knight, "Knight", "Knights"),
            (Role::Pawn, "Pawn", "Pawns"),
        ];
        for (role, singular, plural) in roles {
            let mut sqs: Vec<String> = (board.by_role(role) & board.by_color(color))
                .into_iter()
                .map(|sq| sq.to_string())
                .collect();
            if sqs.is_empty() {
                continue;
            }
            sqs.sort();
            let label = if sqs.len() == 1 { singular } else { plural };
            groups.push(format!("{label} {}", sqs.join(" ")));
        }
        format!("{}: {}", color_label(color), groups.join(", "))
    };
    format!("{} | {}", side_inv(Color::White), side_inv(Color::Black))
}

/// Summarizes the primary tactical or positional point of `mv` in `pos`.
fn summarize_move_purpose(
    pos: &Chess,
    mv: &Move,
    before_c: &BoardConcepts,
    after_c: &BoardConcepts,
) -> Option<String> {
    let side = pos.turn();
    let opp = !side;
    let opp_word = color_label(opp);
    let side_sc = SideColor::from(side);
    let mut next = pos.clone();
    next.play_unchecked(mv);

    if next.is_checkmate() {
        return Some("delivering checkmate".to_string());
    }

    for m in &after_c.motifs {
        if m.kind == MotifKind::Fork
            && m.side == side_sc
            && !before_c.motifs.iter().any(|b| b.summary == m.summary)
            && m.squares.len() >= 3
        {
            let sq1 = m.squares[1].inner();
            let sq2 = m.squares[2].inner();
            if let (Some(r1), Some(r2)) = (next.board().role_at(sq1), next.board().role_at(sq2)) {
                return Some(format!(
                    "forking {opp_word}'s {} on {sq1} and {} on {sq2}",
                    role_name(r1),
                    role_name(r2)
                ));
            }
        }
    }

    for m in &after_c.motifs {
        if (m.kind == MotifKind::Pin || m.kind == MotifKind::Skewer)
            && m.side == side_sc
            && !before_c.motifs.iter().any(|b| b.summary == m.summary)
            && m.squares.len() >= 3
        {
            let front_sq = m.squares[1].inner();
            let back_sq = m.squares[2].inner();
            if let (Some(rf), Some(rb)) = (
                next.board().role_at(front_sq),
                next.board().role_at(back_sq),
            ) {
                let verb = if m.kind == MotifKind::Pin {
                    "pinning"
                } else {
                    "skewering"
                };
                let prep = if m.kind == MotifKind::Pin {
                    "against"
                } else {
                    "in front of"
                };
                return Some(format!(
                    "{verb} {opp_word}'s {} on {front_sq} {prep} the {}",
                    role_name(rf),
                    role_name(rb)
                ));
            }
        }
    }

    if mv.is_capture() {
        let cap_role = pos.board().role_at(mv.to()).unwrap_or(Role::Pawn);
        let chk = if next.is_check() { ", with check" } else { "" };
        return Some(format!(
            "capturing {opp_word}'s {} on {}{chk}",
            role_name(cap_role),
            mv.to()
        ));
    }

    if mv.is_castle() {
        return Some("getting the king safely out of the center".to_string());
    }

    let board = next.board();
    let occ = board.occupied();
    let mover_val = piece_value_cp(mv.role());
    let mut best_target: Option<(Square, Role, i32)> = None;
    for t_sq in board.attacks_from(mv.to()) & board.by_color(opp) {
        if let Some(t_piece) = board.piece_at(t_sq)
            && matches!(
                t_piece.role,
                Role::Queen | Role::Rook | Role::Bishop | Role::Knight
            )
        {
            let t_val = piece_value_cp(t_piece.role);
            let undefended = board.attacks_to(t_sq, opp, occ).is_empty();
            if (undefended || t_val >= mover_val)
                && best_target.is_none_or(|(_, _, bv)| t_val > bv)
            {
                best_target = Some((t_sq, t_piece.role, t_val));
            }
        }
    }
    if let Some((t_sq, t_role, _)) = best_target {
        return Some(format!(
            "attacking {opp_word}'s {} on {t_sq}",
            role_name(t_role)
        ));
    }

    if next.is_check() {
        return Some(format!("giving check on {}", mv.to()));
    }

    if mv.role() == Role::Pawn
        && matches!(
            mv.to().file(),
            shakmaty::File::C | shakmaty::File::D | shakmaty::File::E | shakmaty::File::F
        )
    {
        return Some(format!("striking in the center on {}", mv.to()));
    }

    let from_back = mv.from().is_some_and(|f| {
        let back = match side {
            Color::White => shakmaty::Rank::First,
            Color::Black => shakmaty::Rank::Eighth,
        };
        f.rank() == back && matches!(mv.role(), Role::Knight | Role::Bishop)
    });
    if from_back {
        return Some(format!(
            "developing the {} to {}",
            role_name(mv.role()),
            mv.to()
        ));
    }

    None
}

fn diff_motifs(
    before: &BoardConcepts,
    after: &BoardConcepts,
    mover: Color,
) -> (Vec<String>, Vec<String>) {
    let before_set: HashSet<&str> = before.motifs.iter().map(|m| m.summary.as_str()).collect();
    let after_set: HashSet<&str> = after.motifs.iter().map(|m| m.summary.as_str()).collect();
    let mover_sc = SideColor::from(mover);

    let new_motifs = after
        .motifs
        .iter()
        .filter(|m| !before_set.contains(m.summary.as_str()))
        .take(4)
        .map(|m| m.summary.clone())
        .collect();
    let resolved = before
        .motifs
        .iter()
        .filter(|m| {
            if !m.kind.is_tactical() || after_set.contains(m.summary.as_str()) {
                return false;
            }
            match m.kind {
                // For vulnerability motifs, `m.side` is the threatened side.
                MotifKind::HangingPiece | MotifKind::BackRankWeakness => m.side == mover_sc,
                // For attacking motifs, `m.side` is the attacker, so resolving an opponent threat means `m.side != mover_sc`.
                _ => m.side != mover_sc,
            }
        })
        .take(3)
        .map(|m| m.summary.clone())
        .collect();
    (new_motifs, resolved)
}

fn format_pv_tactical_setup(
    pos_pv: &Chess,
    san_s: &str,
    opp_word: &str,
    motif: &MotifInstance,
) -> Option<String> {
    let board = pos_pv.board();
    match motif.kind {
        MotifKind::Fork if motif.squares.len() >= 3 => {
            let sq1 = motif.squares[1].inner();
            let sq2 = motif.squares[2].inner();
            let r1 = board.role_at(sq1)?;
            let r2 = board.role_at(sq2)?;
            Some(format!(
                "setting up {san_s}, forking {opp_word}'s {} on {sq1} and {} on {sq2}",
                role_name(r1),
                role_name(r2)
            ))
        }
        MotifKind::Pin if motif.squares.len() >= 3 => {
            let front_sq = motif.squares[1].inner();
            let back_sq = motif.squares[2].inner();
            let rf = board.role_at(front_sq)?;
            let rb = board.role_at(back_sq)?;
            Some(format!(
                "setting up {san_s}, pinning {opp_word}'s {} on {front_sq} against the {} on {back_sq}",
                role_name(rf),
                role_name(rb)
            ))
        }
        MotifKind::Skewer if motif.squares.len() >= 3 => {
            let front_sq = motif.squares[1].inner();
            let back_sq = motif.squares[2].inner();
            let rf = board.role_at(front_sq)?;
            let rb = board.role_at(back_sq)?;
            Some(format!(
                "setting up {san_s}, skewering {opp_word}'s {} on {front_sq} in front of the {} on {back_sq}",
                role_name(rf),
                role_name(rb)
            ))
        }
        MotifKind::DiscoveredAttack => Some(format!("setting up {san_s} with a discovered attack")),
        _ => None,
    }
}

fn extract_pv_followup_motifs(
    pos_after: &Chess,
    mover: Color,
    after_move_pv: &[String],
    immediate_motifs: &[MotifInstance],
) -> (Vec<MotifInstance>, Option<String>) {
    let mut cur = pos_after.clone();
    let mut pv_motifs: Vec<MotifInstance> = Vec::new();
    let mover_sc = SideColor::from(mover);
    let opp_word = color_label(!mover);
    let mut best_setup: Option<(i32, String)> = None;

    for san_s in after_move_pv.iter().take(4) {
        let clean = san_s.trim_end_matches(['+', '#']);
        let Ok(san) = clean.parse::<San>() else {
            break;
        };
        let Ok(mv) = san.to_move(&cur) else {
            break;
        };
        let is_mover_turn = cur.turn() == mover;
        cur.play_unchecked(&mv);
        if !is_mover_turn {
            continue;
        }
        let concepts = extract_concepts(&cur);
        let mv_to = Sq(mv.to());
        for m in concepts.motifs {
            if m.side != mover_sc
                || !matches!(
                    m.kind,
                    MotifKind::Fork | MotifKind::Pin | MotifKind::Skewer | MotifKind::DiscoveredAttack
                )
                || m.squares.first() != Some(&mv_to)
            {
                continue;
            }
            let already_seen = immediate_motifs
                .iter()
                .chain(pv_motifs.iter())
                .any(|existing| existing.kind == m.kind && existing.squares == m.squares);
            if already_seen {
                continue;
            }
            if let Some(setup_str) = format_pv_tactical_setup(&cur, san_s, opp_word, &m)
                && best_setup
                    .as_ref()
                    .is_none_or(|(best_w, _)| m.weight_cp > *best_w)
            {
                best_setup = Some((m.weight_cp, setup_str));
            }
            let mut labeled = m;
            labeled.summary = format!("Follow-up {san_s}: {}", labeled.summary);
            pv_motifs.push(labeled);
        }
    }

    (pv_motifs, best_setup.map(|(_, s)| s))
}

/// Replays up to `max_plies` of `pv_sans` from `pos_after` and summarizes the resulting
/// board delta (vacated squares that are now empty, final locations of pieces moved in
/// the PV, and the exact enemy pieces attacked by the final moved piece(s)).
fn summarize_post_pv_board_state(pos_after: &Chess, pv_sans: &[String], max_plies: usize) -> String {
    let mut cur = pos_after.clone();
    let mut touched: Vec<Square> = Vec::new();
    let mut final_dests: Vec<Square> = Vec::new();
    let mut replayed = 0usize;

    for san_s in pv_sans.iter().take(max_plies) {
        let clean = san_s.trim_end_matches(['+', '#']);
        let Ok(san) = clean.parse::<San>() else {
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
        final_dests.push(to);
        cur.play_unchecked(&mv);
        replayed += 1;
    }

    if replayed == 0 {
        return String::new();
    }

    let mut vacated = Vec::new();
    let mut occupied = Vec::new();
    for &sq in &touched {
        if let Some(p) = cur.board().piece_at(sq) {
            occupied.push(format!("{} {} on {sq}", color_label(p.color), role_name(p.role)));
        } else if pos_after.board().piece_at(sq).is_some() {
            vacated.push(sq.to_string());
        }
    }

    let mut parts = Vec::new();
    if !occupied.is_empty() {
        parts.push(format!("Moved pieces now at: {}", occupied.join(", ")));
    }
    if !vacated.is_empty() {
        parts.push(format!("Vacated (now empty): {}", vacated.join(", ")));
    }

    // Exact enemy targets attacked by the last 2 moved pieces that still sit on their destination square.
    let mut attack_notes = Vec::new();
    let mut checked_dests = Vec::new();
    for &dest in final_dests.iter().rev().take(2) {
        if checked_dests.contains(&dest) {
            continue;
        }
        checked_dests.push(dest);
        if let Some(p) = cur.board().piece_at(dest) {
            let enemy = cur.board().by_color(!p.color);
            let attacks = cur.board().attacks_from(dest) & enemy;
            let targets: Vec<String> = attacks
                .into_iter()
                .filter_map(|tsq| {
                    let tp = cur.board().piece_at(tsq)?;
                    Some(format!(
                        "{}'s {} on {tsq}",
                        color_label(tp.color),
                        role_name(tp.role)
                    ))
                })
                .take(3)
                .collect();
            if !targets.is_empty() {
                attack_notes.push(format!(
                    "{}'s {} on {dest} attacks {}",
                    color_label(p.color),
                    role_name(p.role),
                    targets.join(", ")
                ));
            }
        }
    }
    if !attack_notes.is_empty() {
        parts.push(format!("Exact threats at end of line: {}", attack_notes.join("; ")));
    }
    if cur.is_check() {
        parts.push(format!("{} king is in check", color_label(cur.turn())));
    }

    parts.join(" | ")
}

fn compute_best_move_concepts(
    pos_before: &Chess,
    best_uci: &str,
) -> (Option<Square>, Option<Square>, Option<Move>, Option<BoardConcepts>) {
    let Ok(uci) = best_uci.parse::<UciMove>() else {
        return (None, None, None, None);
    };
    let Ok(mv) = uci.to_move(pos_before) else {
        return (None, None, None, None);
    };
    let from = mv.from().unwrap_or(mv.to());
    let to = mv.to();
    let mut pos_best = pos_before.clone();
    pos_best.play_unchecked(&mv);
    (Some(from), Some(to), Some(mv), Some(extract_concepts(&pos_best)))
}

#[allow(clippy::too_many_arguments)]
fn prioritize_concepts(
    side: Color,
    before: &BoardConcepts,
    after: &BoardConcepts,
    best: Option<&BoardConcepts>,
    played_from: Square,
    played_to: Square,
    best_from: Option<Square>,
    best_to: Option<Square>,
    is_best_move: bool,
    best_san: &str,
    played_san: &str,
) -> Vec<ConceptDelta> {
    let sign = if side == Color::White { 1.0 } else { -1.0 };
    let score_diff = |a: &ConceptScores, b: &ConceptScores| -> Vec<(&'static str, &'static str, f32)> {
        vec![
            ("Material", "Material", (a.material_cp - b.material_cp) * sign / 100.0),
            ("Tactical Threats", "Tactics", (a.tactical_threats - b.tactical_threats) * sign),
            ("King Safety", "Safety", (a.king_safety - b.king_safety) * sign),
            ("Passed Pawns", "Structure", (a.passed_pawns - b.passed_pawns) * sign),
            ("Pawn Structure", "Structure", (a.pawn_structure - b.pawn_structure) * sign),
            ("Outposts & Open Files", "Positional", (a.outposts_and_files - b.outposts_and_files) * sign),
            ("Piece Mobility", "Activity", (a.mobility - b.mobility) * sign),
            ("Center Control", "Positional", (a.center_control - b.center_control) * sign),
        ]
    };

    let before_mat_mover = before.scores.material_cp * sign / 100.0;
    let after_mat_mover = after.scores.material_cp * sign / 100.0;

    let played_diffs = score_diff(&after.scores, &before.scores);
    let best_diffs = best.map(|b| score_diff(&b.scores, &before.scores));

    let mut deltas = Vec::new();
    for (idx, (name, cat, d_played)) in played_diffs.iter().enumerate() {
        let d_best = best_diffs.as_ref().map(|v| v[idx].2);
        let gap = d_best.map(|db| (db - *d_played).abs()).unwrap_or(0.0);
        let importance = d_played.abs() + gap;
        if importance < 0.08 {
            continue;
        }
        let summary = humanize_concept_delta(
            name,
            *d_played,
            d_best,
            gap,
            is_best_move,
            best_san,
            played_san,
            before_mat_mover,
            after_mat_mover,
        );

        let mut squares = vec![Sq(played_to)];
        let mut arrows = vec![(Sq(played_from), Sq(played_to))];
        if !is_best_move && gap > 0.4
            && let (Some(bf), Some(bt)) = (best_from, best_to)
        {
            squares.push(Sq(bt));
            arrows.push((Sq(bf), Sq(bt)));
        }

        deltas.push((
            importance,
            ConceptDelta {
                name: (*name).to_string(),
                category: (*cat).to_string(),
                delta_played: *d_played,
                delta_best: d_best,
                summary,
                highlight_squares: squares,
                arrows,
            },
        ));
    }

    // Add top concrete tactical/positional motifs present after the played move (or missed via best move).
    for motif in after.motifs.iter().take(4) {
        let weight = motif.weight_cp as f32 / 100.0;
        deltas.push((
            weight + 0.5,
            ConceptDelta {
                name: motif.kind.label().to_string(),
                category: if motif.kind.is_tactical() {
                    "Tactics".to_string()
                } else {
                    "Positional".to_string()
                },
                delta_played: weight,
                delta_best: None,
                summary: motif.summary.clone(),
                highlight_squares: motif.squares.clone(),
                arrows: motif.arrows.clone(),
            },
        ));
    }

    // Surface missed tactical motifs from best move if the player missed a tactic.
    if !is_best_move && let Some(best_c) = best {
        for motif in best_c.motifs.iter().filter(|m| m.kind.is_tactical()).take(2) {
            let already_there = after.motifs.iter().any(|am| am.summary == motif.summary);
            if !already_there {
                let weight = motif.weight_cp as f32 / 100.0;
                deltas.push((
                    weight + 0.8,
                    ConceptDelta {
                        name: format!("Missed {}", motif.kind.label()),
                        category: "Counterfactual".to_string(),
                        delta_played: 0.0,
                        delta_best: Some(weight),
                        summary: format!(
                            "Instead of {played_san}, {best_san} would create a {}: {}",
                            motif.kind.label().to_ascii_lowercase(),
                            motif.summary
                        ),
                        highlight_squares: motif.squares.clone(),
                        arrows: motif.arrows.clone(),
                    },
                ));
            }
        }
    }

    deltas.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut seen_names = std::collections::HashSet::new();
    deltas
        .into_iter()
        .map(|(_, d)| d)
        .filter(|d| seen_names.insert(d.name.clone()))
        .take(6)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn humanize_concept_delta(
    name: &str,
    d_played: f32,
    d_best: Option<f32>,
    gap: f32,
    is_best_move: bool,
    best_san: &str,
    played_san: &str,
    before_mat_mover: f32,
    after_mat_mover: f32,
) -> String {
    let missed_better = !is_best_move && gap > 0.45 && d_best.unwrap_or(0.0) > d_played;
    match name {
        "Material" => {
            if missed_better {
                format!("{played_san} passes up a material gain available via {best_san}.")
            } else if d_played > 0.5 {
                if before_mat_mover <= -0.8 && after_mat_mover.abs() <= 0.85 {
                    format!("{played_san} recaptures to restore material equality.")
                } else if after_mat_mover <= -0.8 {
                    format!("{played_san} wins back some material.")
                } else {
                    format!("{played_san} wins material.")
                }
            } else if d_played < -0.5 {
                format!("{played_san} concedes material for activity or initiative.")
            } else {
                "Maintains material balance.".to_string()
            }
        }
        "Tactical Threats" => {
            if missed_better {
                format!("{best_san} generated stronger tactical threats than {played_san}.")
            } else if d_played >= 0.0 {
                format!("{played_san} sharpens tactical pressure on the opponent's position.")
            } else {
                format!("{played_san} eases the tactical pressure or leaves a piece vulnerable.")
            }
        }
        "King Safety" => {
            if missed_better {
                format!("{best_san} kept the king better sheltered than {played_san}.")
            } else if d_played >= 0.0 {
                format!("{played_san} reinforces king safety.")
            } else {
                format!("{played_san} loosens king shelter and invites counterplay.")
            }
        }
        "Passed Pawns" => {
            if missed_better {
                format!("{best_san} made better use of passed-pawn potential.")
            } else if d_played >= 0.0 {
                format!("{played_san} advances or strengthens a passed pawn.")
            } else {
                format!("{played_san} slows down passed-pawn progress.")
            }
        }
        "Pawn Structure" => {
            if missed_better {
                format!("{best_san} preserved a healthier pawn structure.")
            } else if d_played >= 0.0 {
                format!("{played_san} improves the pawn structure.")
            } else {
                format!("{played_san} introduces structural pawn weaknesses.")
            }
        }
        "Outposts & Open Files" => {
            if missed_better {
                format!("{best_san} seized key outposts or open files more effectively.")
            } else if d_played >= 0.0 {
                format!("{played_san} claims useful outposts or open-file control.")
            } else {
                format!("{played_san} concedes control over open lines or outposts.")
            }
        }
        "Piece Mobility" => {
            if missed_better {
                format!("{best_san} gave the pieces greater freedom and coordination.")
            } else if d_played >= 0.0 {
                format!("{played_san} activates the pieces and expands mobility.")
            } else {
                format!("{played_san} restricts piece activity slightly.")
            }
        }
        _ => {
            if missed_better {
                format!("{best_san} contested central squares more effectively than {played_san}.")
            } else if d_played >= 0.0 {
                format!("{played_san} increases control over the center.")
            } else {
                format!("{played_san} gives up some central presence.")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::concepts::MotifKind;
    use crate::game::{parse_pgn, sample_games};

    #[test]
    fn sample_games_all_parse_cleanly() {
        let games = sample_games();
        assert_eq!(games.len(), 3);
        for sg in games {
            let parsed = parse_pgn(sg.pgn).unwrap_or_else(|e| panic!("{} failed: {e}", sg.id));
            assert!(!parsed.plies.is_empty(), "{} has no plies", sg.id);
        }
    }

    #[test]
    fn detects_knight_fork() {
        // White knight on d5 forks Black king on f6 and queen on c7 (Black to move).
        let fen_valid = "8/2q5/5k2/3N4/8/8/8/4K3 b - - 0 1";
        let pos = parse_fen(fen_valid).unwrap();
        let concepts = extract_concepts(&pos);
        assert!(
            concepts
                .motifs
                .iter()
                .any(|m| m.kind == MotifKind::Fork && m.squares.contains(&Sq(Square::D5))),
            "expected knight fork on d5, got: {:?}",
            concepts.motifs
        );
    }

    #[test]
    fn detects_absolute_pin() {
        // White bishop on b5 pins Black knight on c6 to Black king on e8 (Wait: b5-c6-d7-e8!).
        let fen = "4k3/8/2n5/1B6/8/8/8/4K3 w - - 0 1";
        let pos = parse_fen(fen).unwrap();
        let concepts = extract_concepts(&pos);
        assert!(
            concepts.motifs.iter().any(|m| m.kind == MotifKind::Pin
                && m.squares.contains(&Sq(Square::B5))
                && m.squares.contains(&Sq(Square::C6))
                && m.squares.contains(&Sq(Square::E8))),
            "expected pin b5-c6-e8, got: {:?}",
            concepts.motifs
        );
    }

    #[test]
    fn detects_hanging_piece_and_passed_isolated_pawn_and_outpost() {
        // White knight on d5 supported by c4 pawn, no black pawns on c/e files -> outpost.
        // White passed pawn on a5 (isolated too), Black hanging rook on h5 attacked by White queen on h1.
        let fen = "4k3/8/8/P2N3r/2P5/8/8/4K2Q w - - 0 1";
        let pos = parse_fen(fen).unwrap();
        let concepts = extract_concepts(&pos);
        assert!(concepts.motifs.iter().any(|m| m.kind == MotifKind::KnightOutpost));
        assert!(concepts.motifs.iter().any(|m| m.kind == MotifKind::PassedPawn));
        assert!(concepts.motifs.iter().any(|m| m.kind == MotifKind::IsolatedPawn));
        assert!(
            concepts
                .motifs
                .iter()
                .any(|m| m.kind == MotifKind::HangingPiece && m.squares.contains(&Sq(Square::H5)))
        );
    }

    #[test]
    fn counterfactual_factsheet_surfaces_missed_fork() {
        // White can play Nc7+ (b5c7) forking Ka8 and Qe8, or play a quiet blunder a2a3.
        let fen_before = "k3q3/8/8/1N6/8/8/P7/6K1 w - - 0 1";
        let analysis = EngineAnalysis {
            backend: "TestEngine".into(),
            depth: 12,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 12,
                score: EvalScore::Centipawns(950),
                uci_moves: vec!["b5c7".into()],
                san_moves: vec!["Nc7+".into()],
            }],
        };
        let sheet = build_factsheet(fen_before, "a2a3", &analysis, EvalScore::Centipawns(0)).unwrap();
        assert_eq!(sheet.move_quality, MoveQuality::Blunder);
        assert!(sheet.cp_loss >= 900);
        assert!(
            sheet
                .prioritized_concepts
                .iter()
                .any(|c| c.name.contains("Missed Fork")),
            "expected Missed Fork concept, got: {:?}",
            sheet.prioritized_concepts
        );
    }

    #[test]
    fn opera_nxb5_factsheet_grounds_capture_role_pv_and_sacrifice() {
        // Position right before Morphy's 10. Nxb5!
        let fen_before = "r3kb1r/p2nqppp/2p2n2/1p1pp1B1/2B1P3/1QN2N2/PPPP1PPP/R3K2R w KQkq - 0 10";
        let analysis = EngineAnalysis {
            backend: "TestEngine".into(),
            depth: 18,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 18,
                score: EvalScore::Centipawns(350),
                uci_moves: vec!["c3b5".into(), "c6b5".into(), "c4b5".into()],
                san_moves: vec!["Nxb5".into(), "cxb5".into(), "Bxb5+".into()],
            }],
        };
        let sheet_with_san = build_factsheet_with_context(
            fen_before,
            "c3b5",
            &analysis,
            EvalScore::Centipawns(350),
            vec!["Qb4+".into(), "Qxb4".into(), "Bxb4+".into()],
            "9. Bg5 b5".into(),
        )
        .unwrap();

        assert_eq!(sheet_with_san.fullmove_number, 10);
        assert_eq!(sheet_with_san.played_captured_role.as_deref(), Some("pawn"));
        assert!(
            sheet_with_san
                .played_move_detail
                .contains("capturing Black's pawn on b5 (not a check)"),
            "detail was: {}",
            sheet_with_san.played_move_detail
        );
        assert_eq!(sheet_with_san.move_character, "piece sacrifice for initiative");
        assert!(
            sheet_with_san.board_inventory_after.contains("Knights b5 f3"),
            "inventory was: {}",
            sheet_with_san.board_inventory_after
        );
        assert!(
            sheet_with_san
                .after_move_pv_explained
                .first()
                .is_some_and(|s| s.contains("Black plays 10... Qb4+")),
            "after_move_pv_explained: {:?}",
            sheet_with_san.after_move_pv_explained
        );
        assert!(
            sheet_with_san
                .after_move_pv_explained
                .get(1)
                .is_some_and(|s| s.contains("White plays 11. Qxb4")),
            "after_move_pv_explained: {:?}",
            sheet_with_san.after_move_pv_explained
        );
        assert_eq!(
            sheet_with_san.after_pv_formatted,
            "10... Qb4+ 11. Qxb4 Bxb4+"
        );
    }
}
