#![forbid(unsafe_code)]

use std::time::{Duration, Instant};

use chess_core::{EngineAnalysis, EvalScore, PvLine, parse_fen, piece_value_cp};
use shakmaty::san::SanPlus;
use shakmaty::uci::UciMove;
use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Move, Position, Role, Square};

use crate::EngineError;

const TT_SIZE: usize = 65_536; // ~2 MB fixed table

#[derive(Clone, Copy, PartialEq, Eq)]
enum TtFlag {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone)]
struct TtEntry {
    key: u64,
    depth: u32,
    flag: TtFlag,
    score: i32,
    best_move: Option<Move>,
}

/// Fast pure-Rust alpha-beta + quiescence + transposition-table search with
/// iterative deepening when Stockfish is not installed.
#[derive(Clone, Debug)]
pub struct BuiltinEngine {
    pub max_depth: u32,
    pub time_budget: Duration,
}

impl Default for BuiltinEngine {
    fn default() -> Self {
        Self {
            max_depth: 6,
            time_budget: Duration::from_millis(250),
        }
    }
}

impl BuiltinEngine {
    pub fn analyze_position(
        &self,
        fen: &str,
        multi_pv: usize,
    ) -> Result<EngineAnalysis, EngineError> {
        let pos = parse_fen(fen)?;
        let turn = pos.turn();
        let legal = pos.legal_moves();
        if legal.is_empty() {
            let score = if pos.is_checkmate() {
                if turn == Color::White {
                    EvalScore::Mate(-1)
                } else {
                    EvalScore::Mate(1)
                }
            } else {
                EvalScore::Centipawns(0)
            };
            return Ok(EngineAnalysis {
                backend: "Built-in Rust Search".into(),
                depth: 0,
                pvs: vec![PvLine {
                    multipv: 1,
                    depth: 0,
                    score,
                    uci_moves: Vec::new(),
                    san_moves: Vec::new(),
                }],
            });
        }

        let start = Instant::now();
        let mut tt: Vec<Option<TtEntry>> = vec![None; TT_SIZE];
        let mut root_moves: Vec<Move> = legal.into_iter().collect();
        order_moves(&pos, &mut root_moves, None);

        let max_depth = self.max_depth.max(2);
        let mut best_completed_depth = 1u32;
        let mut completed_scored: Vec<(i32, Move, Vec<Move>)> = Vec::new();

        for depth in 1..=max_depth {
            let mut iter_scored: Vec<(i32, Move, Vec<Move>)> =
                Vec::with_capacity(root_moves.len());
            let mut timed_out = false;

            for mv in &root_moves {
                if depth >= 3 && start.elapsed() > self.time_budget {
                    timed_out = true;
                    break;
                }
                let mut next = pos.clone();
                next.play_unchecked(mv);
                let mut pv_tail = Vec::new();
                let mut aborted = false;
                let val = -negamax(
                    &next,
                    depth - 1,
                    -30_000,
                    30_000,
                    1,
                    &start,
                    self.time_budget,
                    depth >= 3,
                    &mut aborted,
                    &mut tt,
                    &mut pv_tail,
                );
                if aborted && depth >= 3 {
                    timed_out = true;
                    break;
                }
                let mut full_pv = Vec::with_capacity(1 + pv_tail.len());
                full_pv.push(mv.clone());
                full_pv.extend(pv_tail);
                iter_scored.push((val, mv.clone(), full_pv));
            }

            if timed_out {
                break;
            }
            iter_scored.sort_by_key(|a| std::cmp::Reverse(a.0));
            // Re-order root moves from previous iteration's scores for faster cutoffs next depth.
            root_moves = iter_scored.iter().map(|(_, m, _)| m.clone()).collect();
            completed_scored = iter_scored;
            best_completed_depth = depth;

            // Stop early if forced mate already found.
            if completed_scored
                .first()
                .is_some_and(|(s, _, _)| s.abs() > 19_000)
                && depth >= 3
            {
                break;
            }
            if start.elapsed() > self.time_budget {
                break;
            }
        }

        let mut pvs = Vec::new();
        for (idx, (score_stm, _mv, line)) in completed_scored
            .into_iter()
            .take(multi_pv.max(1))
            .enumerate()
        {
            let score = stm_to_white_eval(score_stm, turn);
            let uci_moves: Vec<String> = line
                .iter()
                .map(|m| UciMove::from_move(m, CastlingMode::Standard).to_string())
                .collect();
            let mut cur = pos.clone();
            let san_moves: Vec<String> = line
                .iter()
                .map(|m| SanPlus::from_move_and_play_unchecked(&mut cur, m).to_string())
                .collect();
            pvs.push(PvLine {
                multipv: idx + 1,
                depth: best_completed_depth,
                score,
                uci_moves,
                san_moves,
            });
        }

        Ok(EngineAnalysis {
            backend: "Built-in Rust Search".into(),
            depth: best_completed_depth,
            pvs,
        })
    }
}

fn stm_to_white_eval(score_stm: i32, turn: Color) -> EvalScore {
    let white_score = if turn == Color::White {
        score_stm
    } else {
        -score_stm
    };
    if white_score.abs() > 19_000 {
        let plies = (20_000 - white_score.abs()).max(1);
        let full_moves = (plies + 1) / 2;
        if white_score > 0 {
            EvalScore::Mate(full_moves)
        } else {
            EvalScore::Mate(-full_moves)
        }
    } else {
        EvalScore::Centipawns(white_score)
    }
}

#[allow(clippy::too_many_arguments)]
fn negamax(
    pos: &Chess,
    depth: u32,
    mut alpha: i32,
    beta: i32,
    ply: i32,
    start: &Instant,
    budget: Duration,
    can_abort: bool,
    aborted: &mut bool,
    tt: &mut [Option<TtEntry>],
    pv_out: &mut Vec<Move>,
) -> i32 {
    if can_abort && start.elapsed() > budget {
        *aborted = true;
        return 0;
    }
    if pos.is_checkmate() {
        return -20_000 + ply;
    }
    if pos.is_stalemate() || pos.is_insufficient_material() {
        return 0;
    }
    if depth == 0 {
        return quiesce(pos, alpha, beta, 0);
    }

    let key = pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0;
    let tt_idx = (key as usize) & (TT_SIZE - 1);
    let orig_alpha = alpha;
    let mut tt_move: Option<Move> = None;

    if let Some(entry) = &tt[tt_idx]
        && entry.key == key
    {
        tt_move = entry.best_move.clone();
        if entry.depth >= depth {
            match entry.flag {
                TtFlag::Exact => {
                    if let Some(m) = &entry.best_move {
                        pv_out.push(m.clone());
                    }
                    return entry.score;
                }
                TtFlag::Lower => alpha = alpha.max(entry.score),
                TtFlag::Upper => {
                    if entry.score <= alpha {
                        return entry.score;
                    }
                }
            }
            if alpha >= beta {
                return entry.score;
            }
        }
    }

    let mut moves: Vec<Move> = pos.legal_moves().into_iter().collect();
    order_moves(pos, &mut moves, tt_move.as_ref());

    let mut best_val = -30_000;
    let mut best_child_pv = Vec::new();
    let mut best_mv: Option<Move> = None;

    for mv in moves {
        let mut next = pos.clone();
        next.play_unchecked(&mv);
        let mut child_pv = Vec::new();
        let val = -negamax(
            &next,
            depth - 1,
            -beta,
            -alpha,
            ply + 1,
            start,
            budget,
            can_abort,
            aborted,
            tt,
            &mut child_pv,
        );
        if *aborted {
            return 0;
        }
        if val > best_val {
            best_val = val;
            best_mv = Some(mv);
            best_child_pv = child_pv;
        }
        if val > alpha {
            alpha = val;
        }
        if alpha >= beta {
            break;
        }
    }

    let flag = if best_val <= orig_alpha {
        TtFlag::Upper
    } else if best_val >= beta {
        TtFlag::Lower
    } else {
        TtFlag::Exact
    };

    tt[tt_idx] = Some(TtEntry {
        key,
        depth,
        flag,
        score: best_val,
        best_move: best_mv.clone(),
    });

    if let Some(m) = best_mv {
        pv_out.push(m);
        pv_out.extend(best_child_pv);
    }
    best_val
}

fn quiesce(pos: &Chess, mut alpha: i32, beta: i32, qdepth: u32) -> i32 {
    if pos.is_checkmate() {
        return -19_900;
    }
    let stand_pat = static_eval_stm(pos);
    if stand_pat >= beta {
        return beta;
    }
    if stand_pat > alpha {
        alpha = stand_pat;
    }
    if qdepth >= 4 {
        return alpha;
    }

    let mut captures: Vec<Move> = pos
        .legal_moves()
        .into_iter()
        .filter(|m| m.is_capture() || m.promotion().is_some())
        .collect();
    order_moves(pos, &mut captures, None);

    for mv in captures {
        let mut next = pos.clone();
        next.play_unchecked(&mv);
        let score = -quiesce(&next, -beta, -alpha, qdepth + 1);
        if score >= beta {
            return beta;
        }
        if score > alpha {
            alpha = score;
        }
    }
    alpha
}

fn order_moves(pos: &Chess, moves: &mut [Move], tt_move: Option<&Move>) {
    let board = pos.board();
    moves.sort_by_cached_key(|m| {
        if tt_move.is_some_and(|tm| tm == m) {
            return -100_000;
        }
        let mut score = 0i32;
        if m.is_capture() {
            let victim = board.role_at(m.to()).map(piece_value_cp).unwrap_or(100);
            let attacker = m
                .from()
                .and_then(|sq| board.role_at(sq))
                .map(piece_value_cp)
                .unwrap_or(100);
            score += 10_000 + victim * 10 - attacker;
        }
        if let Some(promo) = m.promotion() {
            score += 9_000 + piece_value_cp(promo);
        }
        let to_f = m.to().file() as i32;
        let to_r = m.to().rank() as i32;
        let center_dist = (to_f * 2 - 7).abs() + (to_r * 2 - 7).abs();
        score -= center_dist * 4;
        -score
    });
}

fn static_eval_stm(pos: &Chess) -> i32 {
    let board = pos.board();
    let mut white_cp = 0i32;
    for (sq, piece) in board.iter() {
        let val = match piece.role {
            Role::King => 0,
            other => piece_value_cp(other),
        };
        let pst = piece_square_bonus(piece.role, piece.color, sq);
        let signed = val + pst;
        if piece.color == Color::White {
            white_cp += signed;
        } else {
            white_cp -= signed;
        }
    }
    if pos.turn() == Color::White {
        white_cp
    } else {
        -white_cp
    }
}

fn piece_square_bonus(role: Role, color: Color, sq: Square) -> i32 {
    let f = sq.file() as i32;
    let r = match color {
        Color::White => sq.rank() as i32,
        Color::Black => 7 - sq.rank() as i32,
    };
    let center_bonus = (3 - (f * 2 - 7).abs() / 2).max(0) + (3 - (r * 2 - 7).abs() / 2).max(0);
    match role {
        Role::Pawn => {
            let advance = if r >= 2 { (r - 1) * 8 } else { 0 };
            let center_pawn = if (2..=5).contains(&f) && (2..=4).contains(&r) {
                12
            } else {
                0
            };
            advance + center_pawn
        }
        Role::Knight => center_bonus * 6,
        Role::Bishop => center_bonus * 4,
        Role::Rook => {
            if r == 6 {
                20
            } else {
                0
            }
        }
        Role::Queen => center_bonus * 2,
        Role::King => {
            if r == 0 && (f <= 2 || f >= 6) {
                18
            } else if r >= 2 {
                -15
            } else {
                0
            }
        }
    }
}
