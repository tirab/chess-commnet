#![forbid(unsafe_code)]

use crate::Sq;
use serde::{Deserialize, Serialize};
use shakmaty::attacks::{between, bishop_attacks, ray, rook_attacks};
use shakmaty::{Bitboard, Chess, Color, File, Position, Rank, Role, Square};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SideColor {
    White,
    Black,
}

impl From<Color> for SideColor {
    fn from(c: Color) -> Self {
        match c {
            Color::White => SideColor::White,
            Color::Black => SideColor::Black,
        }
    }
}

impl From<SideColor> for Color {
    fn from(c: SideColor) -> Self {
        match c {
            SideColor::White => Color::White,
            SideColor::Black => Color::Black,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MotifKind {
    HangingPiece,
    Pin,
    Fork,
    Skewer,
    DiscoveredAttack,
    BackRankWeakness,
    PassedPawn,
    IsolatedPawn,
    DoubledPawn,
    BackwardPawn,
    KnightOutpost,
    OpenFile,
    BishopPair,
    CheckThreat,
}

impl MotifKind {
    pub fn label(&self) -> &'static str {
        match self {
            MotifKind::HangingPiece => "Hanging Piece",
            MotifKind::Pin => "Pin",
            MotifKind::Fork => "Fork",
            MotifKind::Skewer => "Skewer",
            MotifKind::DiscoveredAttack => "Discovered Attack",
            MotifKind::BackRankWeakness => "Back-Rank Weakness",
            MotifKind::PassedPawn => "Passed Pawn",
            MotifKind::IsolatedPawn => "Isolated Pawn",
            MotifKind::DoubledPawn => "Doubled Pawn",
            MotifKind::BackwardPawn => "Backward Pawn",
            MotifKind::KnightOutpost => "Knight Outpost",
            MotifKind::OpenFile => "Open File",
            MotifKind::BishopPair => "Bishop Pair",
            MotifKind::CheckThreat => "Check Threat",
        }
    }

    pub fn is_tactical(&self) -> bool {
        matches!(
            self,
            MotifKind::HangingPiece
                | MotifKind::Pin
                | MotifKind::Fork
                | MotifKind::Skewer
                | MotifKind::DiscoveredAttack
                | MotifKind::BackRankWeakness
                | MotifKind::CheckThreat
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotifInstance {
    pub kind: MotifKind,
    /// Side benefiting from (or holding) the motif. For weaknesses like
    /// `HangingPiece` or `BackRankWeakness`, `side` is the **vulnerable** side.
    pub side: SideColor,
    pub squares: Vec<Sq>,
    pub arrows: Vec<(Sq, Sq)>,
    pub summary: String,
    /// Rough salience weight in centipawn-equivalents for ranking.
    pub weight_cp: i32,
}

/// Scalar concept profile inspired by arXiv:2410.20811v2 (CCC) plus richer
/// structural & tactical signals, measured from White's perspective (>0 favors White).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ConceptScores {
    pub material_cp: f32,
    pub mobility: f32,
    pub center_control: f32,
    pub king_safety: f32,
    pub pawn_structure: f32,
    pub passed_pawns: f32,
    pub outposts_and_files: f32,
    pub tactical_threats: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoardConcepts {
    pub scores: ConceptScores,
    pub motifs: Vec<MotifInstance>,
    pub legal_attacks: Vec<String>,
    pub material_summary: String,
}

pub fn piece_value_cp(role: Role) -> i32 {
    match role {
        Role::Pawn => 100,
        Role::Knight => 320,
        Role::Bishop => 330,
        Role::Rook => 500,
        Role::Queen => 900,
        Role::King => 20_000,
    }
}

pub fn role_name(role: Role) -> &'static str {
    match role {
        Role::Pawn => "pawn",
        Role::Knight => "knight",
        Role::Bishop => "bishop",
        Role::Rook => "rook",
        Role::Queen => "queen",
        Role::King => "king",
    }
}

fn color_name(color: Color) -> &'static str {
    match color {
        Color::White => "White",
        Color::Black => "Black",
    }
}

pub fn extract_concepts(pos: &Chess) -> BoardConcepts {
    let mut motifs = Vec::new();
    let legal_attacks = collect_legal_attacks(pos);

    detect_hanging_pieces(pos, &mut motifs);
    detect_forks(pos, &mut motifs);
    detect_pins_and_skewers(pos, &mut motifs);
    detect_discovered_attacks(pos, &mut motifs);
    detect_back_rank_weakness(pos, &mut motifs);
    detect_pawn_structure(pos, &mut motifs);
    detect_knight_outposts(pos, &mut motifs);
    detect_open_files(pos, &mut motifs);
    detect_bishop_pairs(pos, &mut motifs);

    // Sort highest salience first for clean presentation.
    motifs.sort_by_key(|a| std::cmp::Reverse(a.weight_cp));

    let scores = compute_scores(pos, &motifs);
    let material_summary = build_material_summary(pos);

    BoardConcepts {
        scores,
        motifs,
        legal_attacks,
        material_summary,
    }
}

fn collect_legal_attacks(pos: &Chess) -> Vec<String> {
    let board = pos.board();
    let mut attacks = Vec::new();
    for (sq, piece) in board.iter() {
        let targets = board.attacks_from(sq) & board.by_color(!piece.color);
        for target_sq in targets {
            if let Some(target_piece) = board.piece_at(target_sq) {
                attacks.push(format!(
                    "{} {} on {} attacks {} {} on {}",
                    color_name(piece.color),
                    role_name(piece.role),
                    sq,
                    color_name(target_piece.color),
                    role_name(target_piece.role),
                    target_sq
                ));
            }
        }
    }
    attacks
}

fn lowest_attacker_value(pos: &Chess, sq: Square, attacker: Color) -> Option<(Square, i32)> {
    let board = pos.board();
    let occupied = board.occupied();
    let attackers = board.attacks_to(sq, attacker, occupied);
    attackers
        .into_iter()
        .filter_map(|a_sq| {
            board
                .role_at(a_sq)
                .map(|r| (a_sq, piece_value_cp(r)))
        })
        .min_by_key(|&(_, val)| val)
}

fn detect_hanging_pieces(pos: &Chess, out: &mut Vec<MotifInstance>) {
    let board = pos.board();
    let occupied = board.occupied();
    for (sq, piece) in board.iter() {
        if piece.role == Role::King {
            continue;
        }
        let attackers = board.attacks_to(sq, !piece.color, occupied);
        if attackers.is_empty() {
            continue;
        }
        let defenders = board.attacks_to(sq, piece.color, occupied);
        let val = piece_value_cp(piece.role);
        if defenders.is_empty() {
            let atk_sq = attackers.first().expect("non-empty attackers");
            out.push(MotifInstance {
                kind: MotifKind::HangingPiece,
                side: piece.color.into(),
                squares: vec![Sq(sq), Sq(atk_sq)],
                arrows: vec![(Sq(atk_sq), Sq(sq))],
                summary: format!(
                    "{}'s {} on {} is undefended and attacked from {}",
                    color_name(piece.color),
                    role_name(piece.role),
                    sq,
                    atk_sq
                ),
                weight_cp: val,
            });
        } else if let Some((min_atk_sq, min_atk_val)) =
            lowest_attacker_value(pos, sq, !piece.color)
            && min_atk_val < val
        {
            out.push(MotifInstance {
                kind: MotifKind::HangingPiece,
                side: piece.color.into(),
                squares: vec![Sq(sq), Sq(min_atk_sq)],
                arrows: vec![(Sq(min_atk_sq), Sq(sq))],
                summary: format!(
                    "{}'s {} on {} is attacked by a lesser {} on {}",
                    color_name(piece.color),
                    role_name(piece.role),
                    sq,
                    role_name(board.role_at(min_atk_sq).unwrap_or(Role::Pawn)),
                    min_atk_sq
                ),
                weight_cp: (val - min_atk_val).max(100),
            });
        }
    }
}

fn detect_forks(pos: &Chess, out: &mut Vec<MotifInstance>) {
    let board = pos.board();
    let occupied = board.occupied();
    for (sq, piece) in board.iter() {
        if piece.role == Role::King {
            continue;
        }
        let my_val = piece_value_cp(piece.role);
        let targets = board.attacks_from(sq) & board.by_color(!piece.color);
        let mut valuable_targets = Vec::new();
        for t_sq in targets {
            if let Some(t_piece) = board.piece_at(t_sq) {
                let t_val = piece_value_cp(t_piece.role);
                let is_undefended = board.attacks_to(t_sq, t_piece.color, occupied).is_empty();
                let is_higher_or_king = t_piece.role == Role::King || t_val > my_val;
                if t_piece.role != Role::Pawn && (is_higher_or_king || is_undefended) {
                    valuable_targets.push((t_sq, t_piece.role, t_val));
                }
            }
        }
        if valuable_targets.len() >= 2 {
            valuable_targets.sort_by_key(|a| std::cmp::Reverse(a.2));
            let t1 = valuable_targets[0];
            let t2 = valuable_targets[1];
            let arrows = valuable_targets.iter().map(|&(t, _, _)| (Sq(sq), Sq(t))).collect();
            let mut squares = vec![Sq(sq)];
            squares.extend(valuable_targets.iter().map(|&(t, _, _)| Sq(t)));
            out.push(MotifInstance {
                kind: MotifKind::Fork,
                side: piece.color.into(),
                squares,
                arrows,
                summary: format!(
                    "{}'s {} on {} forks {} ({}) and {} ({})",
                    color_name(piece.color),
                    role_name(piece.role),
                    sq,
                    role_name(t1.1),
                    t1.0,
                    role_name(t2.1),
                    t2.0
                ),
                weight_cp: t2.2.min(900),
            });
        }
    }
}

fn detect_pins_and_skewers(pos: &Chess, out: &mut Vec<MotifInstance>) {
    let board = pos.board();
    let occupied = board.occupied();
    for (pinner_sq, pinner) in board.iter() {
        let is_diag = matches!(pinner.role, Role::Bishop | Role::Queen);
        let is_ortho = matches!(pinner.role, Role::Rook | Role::Queen);
        if !is_diag && !is_ortho {
            continue;
        }
        let rays_from_pinner = board.attacks_from(pinner_sq) & board.by_color(!pinner.color);
        for front_sq in rays_from_pinner {
            let Some(front_piece) = board.piece_at(front_sq) else {
                continue;
            };
            // Verify ray geometry matches slider type.
            let same_file_rank =
                pinner_sq.file() == front_sq.file() || pinner_sq.rank() == front_sq.rank();
            if (same_file_rank && !is_ortho) || (!same_file_rank && !is_diag) {
                continue;
            }
            // Look through `front_sq` along the ray.
            let occ_without_front = occupied ^ Bitboard::from_square(front_sq);
            let xray_attacks = if same_file_rank {
                rook_attacks(pinner_sq, occ_without_front)
            } else {
                bishop_attacks(pinner_sq, occ_without_front)
            };
            let behind_candidates = xray_attacks & ray(pinner_sq, front_sq) & occupied;
            let Some(back_sq) = behind_candidates
                .into_iter()
                .find(|&sq| between(pinner_sq, sq).contains(front_sq))
            else {
                continue;
            };
            let Some(back_piece) = board.piece_at(back_sq) else {
                continue;
            };
            if back_piece.color != !pinner.color {
                continue;
            }

            let front_val = piece_value_cp(front_piece.role);
            let back_val = piece_value_cp(back_piece.role);
            let pinner_val = piece_value_cp(pinner.role);

            if back_piece.role == Role::King || (back_val > front_val && back_val > pinner_val) {
                let kind_label = if back_piece.role == Role::King {
                    "an absolute pin"
                } else {
                    "a pin"
                };
                out.push(MotifInstance {
                    kind: MotifKind::Pin,
                    side: pinner.color.into(),
                    squares: vec![Sq(pinner_sq), Sq(front_sq), Sq(back_sq)],
                    arrows: vec![(Sq(pinner_sq), Sq(back_sq))],
                    summary: format!(
                        "{}'s {} on {} exerts {} on {} ({}) against {} ({})",
                        color_name(pinner.color),
                        role_name(pinner.role),
                        pinner_sq,
                        kind_label,
                        role_name(front_piece.role),
                        front_sq,
                        role_name(back_piece.role),
                        back_sq
                    ),
                    weight_cp: if back_piece.role == Role::King {
                        350
                    } else {
                        220
                    },
                });
            } else if front_val > back_val && front_val > pinner_val && back_piece.role != Role::Pawn
            {
                out.push(MotifInstance {
                    kind: MotifKind::Skewer,
                    side: pinner.color.into(),
                    squares: vec![Sq(pinner_sq), Sq(front_sq), Sq(back_sq)],
                    arrows: vec![(Sq(pinner_sq), Sq(back_sq))],
                    summary: format!(
                        "{}'s {} on {} skewers {} ({}) in front of {} ({})",
                        color_name(pinner.color),
                        role_name(pinner.role),
                        pinner_sq,
                        role_name(front_piece.role),
                        front_sq,
                        role_name(back_piece.role),
                        back_sq
                    ),
                    weight_cp: back_val.min(500),
                });
            }
        }
    }
}

fn detect_discovered_attacks(pos: &Chess, out: &mut Vec<MotifInstance>) {
    let board = pos.board();
    let occupied = board.occupied();
    for (slider_sq, slider) in board.iter() {
        let is_diag = matches!(slider.role, Role::Bishop | Role::Queen);
        let is_ortho = matches!(slider.role, Role::Rook | Role::Queen);
        if !is_diag && !is_ortho {
            continue;
        }
        let friendly_blockers = board.attacks_from(slider_sq) & board.by_color(slider.color);
        for blocker_sq in friendly_blockers {
            let same_file_rank =
                slider_sq.file() == blocker_sq.file() || slider_sq.rank() == blocker_sq.rank();
            if (same_file_rank && !is_ortho) || (!same_file_rank && !is_diag) {
                continue;
            }
            let occ_without_blocker = occupied ^ Bitboard::from_square(blocker_sq);
            let xray = if same_file_rank {
                rook_attacks(slider_sq, occ_without_blocker)
            } else {
                bishop_attacks(slider_sq, occ_without_blocker)
            };
            let targets = xray & ray(slider_sq, blocker_sq) & board.by_color(!slider.color);
            for target_sq in targets {
                if !between(slider_sq, target_sq).contains(blocker_sq) {
                    continue;
                }
                if let Some(target_piece) = board.piece_at(target_sq)
                    && (target_piece.role == Role::King || target_piece.role == Role::Queen)
                {
                    let blocker_role = board.role_at(blocker_sq).unwrap_or(Role::Pawn);
                    out.push(MotifInstance {
                        kind: MotifKind::DiscoveredAttack,
                        side: slider.color.into(),
                        squares: vec![Sq(slider_sq), Sq(blocker_sq), Sq(target_sq)],
                        arrows: vec![(Sq(slider_sq), Sq(target_sq))],
                        summary: format!(
                            "{} has a discovered attack along {}-{} (moving {} on {} uncovers {} on {})",
                            color_name(slider.color),
                            slider_sq,
                            target_sq,
                            role_name(blocker_role),
                            blocker_sq,
                            role_name(target_piece.role),
                            target_sq
                        ),
                        weight_cp: if target_piece.role == Role::King { 320 } else { 240 },
                    });
                }
            }
        }
    }
}

fn detect_back_rank_weakness(pos: &Chess, out: &mut Vec<MotifInstance>) {
    let board = pos.board();
    for color in [Color::White, Color::Black] {
        let Some(king_sq) = board.king_of(color) else {
            continue;
        };
        let back_rank = match color {
            Color::White => Rank::First,
            Color::Black => Rank::Eighth,
        };
        if king_sq.rank() != back_rank {
            continue;
        }
        let enemy_majors =
            (board.rooks() | board.queens()) & board.by_color(!color);
        if enemy_majors.is_empty() {
            continue;
        }
        let escape_rank = match color {
            Color::White => Rank::Second,
            Color::Black => Rank::Seventh,
        };
        let friendly_pawns = board.pawns() & board.by_color(color);
        let k_file = king_sq.file() as i8;
        let mut blocked_count = 0;
        let mut total_front = 0;
        for df in -1..=1 {
            let f = k_file + df;
            if (0..8).contains(&f) {
                total_front += 1;
                let sq = Square::from_coords(File::new(f as u32), escape_rank);
                if friendly_pawns.contains(sq) {
                    blocked_count += 1;
                }
            }
        }
        if total_front >= 2 && blocked_count == total_front {
            out.push(MotifInstance {
                kind: MotifKind::BackRankWeakness,
                side: color.into(),
                squares: vec![Sq(king_sq)],
                arrows: Vec::new(),
                summary: format!(
                    "{}'s king on {} is boxed in on the back rank with no luft",
                    color_name(color),
                    king_sq
                ),
                weight_cp: 180,
            });
        }
    }
}

fn detect_pawn_structure(pos: &Chess, out: &mut Vec<MotifInstance>) {
    let board = pos.board();
    for color in [Color::White, Color::Black] {
        let my_pawns = board.pawns() & board.by_color(color);
        let enemy_pawns = board.pawns() & board.by_color(!color);

        for file_idx in 0..8u32 {
            let file = File::new(file_idx);
            let file_bb = Bitboard::from_file(file);
            let on_file = my_pawns & file_bb;
            let count_on_file = on_file.count();

            if count_on_file >= 2 {
                let squares: Vec<Sq> = on_file.into_iter().map(Sq).collect();
                out.push(MotifInstance {
                    kind: MotifKind::DoubledPawn,
                    side: color.into(),
                    squares,
                    arrows: Vec::new(),
                    summary: format!(
                        "{} has doubled pawns on the {}-file",
                        color_name(color),
                        file
                    ),
                    weight_cp: 70,
                });
            }

            let adj_files_bb = adjacent_files(file);
            for sq in on_file {
                if (my_pawns & adj_files_bb).is_empty() {
                    out.push(MotifInstance {
                        kind: MotifKind::IsolatedPawn,
                        side: color.into(),
                        squares: vec![Sq(sq)],
                        arrows: Vec::new(),
                        summary: format!(
                            "{}'s pawn on {} is isolated",
                            color_name(color),
                            sq
                        ),
                        weight_cp: 85,
                    });
                }

                // Passed pawn: no enemy pawns ahead on same or adjacent files.
                let ahead_mask = ranks_ahead(color, sq.rank()) & (file_bb | adj_files_bb);
                if (enemy_pawns & ahead_mask).is_empty() {
                    let advance = match color {
                        Color::White => sq.rank() as i32,
                        Color::Black => 7 - sq.rank() as i32,
                    };
                    out.push(MotifInstance {
                        kind: MotifKind::PassedPawn,
                        side: color.into(),
                        squares: vec![Sq(sq)],
                        arrows: Vec::new(),
                        summary: format!(
                            "{} has a passed pawn on {}",
                            color_name(color),
                            sq
                        ),
                        weight_cp: 140 + advance * 35,
                    });
                }
            }
        }
    }
}

fn detect_knight_outposts(pos: &Chess, out: &mut Vec<MotifInstance>) {
    let board = pos.board();
    for color in [Color::White, Color::Black] {
        let knights = board.knights() & board.by_color(color);
        let my_pawns = board.pawns() & board.by_color(color);
        let enemy_pawns = board.pawns() & board.by_color(!color);
        for sq in knights {
            let r = sq.rank() as i32;
            let good_rank = match color {
                Color::White => (3..=5).contains(&r), // ranks 4-6
                Color::Black => (2..=4).contains(&r), // ranks 3-5
            };
            if !good_rank {
                continue;
            }
            // Supported by a friendly pawn.
            let supported = !(shakmaty::attacks::pawn_attacks(!color, sq) & my_pawns).is_empty();
            if !supported {
                continue;
            }
            // Cannot be chased by enemy pawns on adjacent files ahead.
            let adj = adjacent_files(sq.file());
            let ahead = ranks_ahead(color, sq.rank());
            if (enemy_pawns & adj & ahead).is_empty() {
                out.push(MotifInstance {
                    kind: MotifKind::KnightOutpost,
                    side: color.into(),
                    squares: vec![Sq(sq)],
                    arrows: Vec::new(),
                    summary: format!(
                        "{}'s knight on {} occupies a strong outpost",
                        color_name(color),
                        sq
                    ),
                    weight_cp: 165,
                });
            }
        }
    }
}

fn detect_open_files(pos: &Chess, out: &mut Vec<MotifInstance>) {
    let board = pos.board();
    let all_pawns = board.pawns();
    for file_idx in 0..8u32 {
        let file = File::new(file_idx);
        let file_bb = Bitboard::from_file(file);
        if !(all_pawns & file_bb).is_empty() {
            continue;
        }
        for color in [Color::White, Color::Black] {
            let majors_on_file =
                (board.rooks() | board.queens()) & board.by_color(color) & file_bb;
            if let Some(sq) = majors_on_file.first() {
                out.push(MotifInstance {
                    kind: MotifKind::OpenFile,
                    side: color.into(),
                    squares: vec![Sq(sq)],
                    arrows: Vec::new(),
                    summary: format!(
                        "{} controls the open {}-file with {} on {}",
                        color_name(color),
                        file,
                        role_name(board.role_at(sq).unwrap_or(Role::Rook)),
                        sq
                    ),
                    weight_cp: 120,
                });
            }
        }
    }
}

fn detect_bishop_pairs(pos: &Chess, out: &mut Vec<MotifInstance>) {
    let board = pos.board();
    for color in [Color::White, Color::Black] {
        let bishops = board.bishops() & board.by_color(color);
        if bishops.count() >= 2 {
            let squares: Vec<Sq> = bishops.into_iter().map(Sq).collect();
            out.push(MotifInstance {
                kind: MotifKind::BishopPair,
                side: color.into(),
                squares,
                arrows: Vec::new(),
                summary: format!("{} holds the bishop pair", color_name(color)),
                weight_cp: 90,
            });
        }
    }
}

fn adjacent_files(file: File) -> Bitboard {
    let f = file as i32;
    let mut bb = Bitboard::EMPTY;
    if f > 0 {
        bb |= Bitboard::from_file(File::new((f - 1) as u32));
    }
    if f < 7 {
        bb |= Bitboard::from_file(File::new((f + 1) as u32));
    }
    bb
}

fn ranks_ahead(color: Color, rank: Rank) -> Bitboard {
    let r = rank as u32;
    let mut bb = Bitboard::EMPTY;
    match color {
        Color::White => {
            for rr in (r + 1)..8 {
                bb |= Bitboard::from_rank(Rank::new(rr));
            }
        }
        Color::Black => {
            for rr in 0..r {
                bb |= Bitboard::from_rank(Rank::new(rr));
            }
        }
    }
    bb
}

fn compute_scores(pos: &Chess, motifs: &[MotifInstance]) -> ConceptScores {
    let board = pos.board();
    let mat_side = |c: Color| -> i32 {
        let m = board.material_side(c);
        m.pawn as i32 * 100
            + m.knight as i32 * 320
            + m.bishop as i32 * 330
            + m.rook as i32 * 500
            + m.queen as i32 * 900
    };
    let material_cp = (mat_side(Color::White) - mat_side(Color::Black)) as f32;

    // Pseudo-mobility (attacked squares by non-king, non-pawn pieces).
    let mut mob_w = 0i32;
    let mut mob_b = 0i32;
    let mut center_w = 0i32;
    let mut center_b = 0i32;
    let center_bb = Bitboard::from_square(Square::D4)
        | Bitboard::from_square(Square::E4)
        | Bitboard::from_square(Square::D5)
        | Bitboard::from_square(Square::E5);

    for (sq, piece) in board.iter() {
        let atk = board.attacks_from(sq);
        let cnt = (atk & !board.by_color(piece.color)).count() as i32;
        let center_hits = (atk & center_bb).count() as i32;
        if piece.color == Color::White {
            if piece.role != Role::King {
                mob_w += cnt;
            }
            center_w += center_hits;
        } else {
            if piece.role != Role::King {
                mob_b += cnt;
            }
            center_b += center_hits;
        }
    }

    let king_safety_side = |c: Color| -> f32 {
        let Some(ksq) = board.king_of(c) else {
            return 0.0;
        };
        let mut score = 0.0f32;
        let shield_rank = match c {
            Color::White => (ksq.rank() as u32 + 1).min(7),
            Color::Black => (ksq.rank() as u32).saturating_sub(1),
        };
        let my_pawns = board.pawns() & board.by_color(c);
        let kf = ksq.file() as i32;
        for df in -1..=1 {
            if (0..8).contains(&(kf + df)) {
                let sq = Square::from_coords(File::new((kf + df) as u32), Rank::new(shield_rank));
                if my_pawns.contains(sq) {
                    score += 0.35;
                }
            }
        }
        // Enemy attacks near king zone.
        let zone = shakmaty::attacks::king_attacks(ksq) | Bitboard::from_square(ksq);
        let occupied = board.occupied();
        let mut danger = 0.0f32;
        for zsq in zone {
            danger += board.attacks_to(zsq, !c, occupied).count() as f32 * 0.25;
        }
        score - danger
    };

    let mut pawn_structure = 0.0f32;
    let mut passed_pawns = 0.0f32;
    let mut outposts_and_files = 0.0f32;
    let mut tactical_threats = 0.0f32;
    let mut back_rank_pen = 0.0f32;

    for m in motifs {
        let sign = match m.side {
            SideColor::White => 1.0f32,
            SideColor::Black => -1.0f32,
        };
        match m.kind {
            MotifKind::PassedPawn => passed_pawns += sign * (m.weight_cp as f32 / 100.0),
            MotifKind::IsolatedPawn | MotifKind::DoubledPawn | MotifKind::BackwardPawn => {
                pawn_structure -= sign * (m.weight_cp as f32 / 100.0);
            }
            MotifKind::KnightOutpost | MotifKind::OpenFile | MotifKind::BishopPair => {
                outposts_and_files += sign * (m.weight_cp as f32 / 100.0);
            }
            // For HangingPiece, `side` is the vulnerable side (bad for `side`).
            MotifKind::HangingPiece => tactical_threats -= sign * (m.weight_cp as f32 / 100.0),
            MotifKind::BackRankWeakness => back_rank_pen -= sign * 0.8,
            MotifKind::Fork | MotifKind::Pin | MotifKind::Skewer | MotifKind::DiscoveredAttack => {
                tactical_threats += sign * (m.weight_cp as f32 / 100.0);
            }
            MotifKind::CheckThreat => tactical_threats += sign * 0.5,
        }
    }

    ConceptScores {
        material_cp,
        mobility: (mob_w - mob_b) as f32 * 0.1,
        center_control: (center_w - center_b) as f32 * 0.25,
        king_safety: king_safety_side(Color::White) - king_safety_side(Color::Black) + back_rank_pen,
        pawn_structure,
        passed_pawns,
        outposts_and_files,
        tactical_threats,
    }
}

fn build_material_summary(pos: &Chess) -> String {
    let board = pos.board();
    let fmt_side = |c: Color| {
        let m = board.material_side(c);
        format!(
            "Q:{} R:{} B:{} N:{} P:{}",
            m.queen, m.rook, m.bishop, m.knight, m.pawn
        )
    };
    let diff = {
        let val = |c: Color| {
            let m = board.material_side(c);
            m.pawn as i32
                + m.knight as i32 * 3
                + m.bishop as i32 * 3
                + m.rook as i32 * 5
                + m.queen as i32 * 9
        };
        val(Color::White) - val(Color::Black)
    };
    format!(
        "White [{}] | Black [{}] (balance {:+})",
        fmt_side(Color::White),
        fmt_side(Color::Black),
        diff
    )
}
