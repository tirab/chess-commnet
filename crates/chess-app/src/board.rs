#![forbid(unsafe_code)]

use std::collections::HashSet;

use chess_core::PositionFactSheet;
use rune::{Color, El, LineCap, Shape, canvas, col, el, row, text};
use rune::tok::TextStyle;
use shakmaty::{Chess, File, Position, Rank, Square};

use crate::pieces::piece_shape;
use crate::theme::Theme;

pub const SQUARE_SIZE: f32 = 64.0;
pub const BOARD_SIZE: f32 = SQUARE_SIZE * 8.0;
pub const BOARD_FRAME_SIZE: f32 = BOARD_SIZE + 12.0;

#[derive(Clone, Copy, Debug)]
pub struct BoardArrow {
    pub from: Square,
    pub to: Square,
    pub color: Color,
    pub width: f32,
}

#[derive(Clone, Debug)]
pub struct BoardViewConfig<'a> {
    pub pos: &'a Chess,
    pub flipped: bool,
    pub selected: Option<Square>,
    pub last_move: Option<(Square, Square)>,
    pub sheet: Option<&'a PositionFactSheet>,
    pub active_concept: Option<usize>,
    pub theme: &'a Theme,
}

pub fn render_board<S: 'static>(
    cfg: &BoardViewConfig<'_>,
    on_square_press: impl Fn(&mut S, Square) + Clone + 'static,
) -> El {
    let legal_targets: HashSet<Square> = cfg
        .selected
        .map(|sel| {
            cfg.pos
                .legal_moves()
                .into_iter()
                .filter(|m| m.from() == Some(sel))
                .map(|m| m.to())
                .collect()
        })
        .unwrap_or_default();

    let mut concept_squares: HashSet<Square> = HashSet::new();
    let mut arrows: Vec<BoardArrow> = Vec::new();

    let t = cfg.theme;

    if let Some(sheet) = cfg.sheet {
        // Best move arrow in success accent if different from played move.
        if let (Some(bf), Some(bt)) = (sheet.best_from, sheet.best_to)
            && sheet.best_move_uci != sheet.played_move_uci
        {
            arrows.push(BoardArrow {
                from: bf.inner(),
                to: bt.inner(),
                color: t.success.alpha(0.88),
                width: 6.0,
            });
        }

        // Selected concept pill arrows & squares.
        let concept_idx = cfg
            .active_concept
            .filter(|&i| i < sheet.prioritized_concepts.len());
        if let Some(idx) = concept_idx {
            let c = &sheet.prioritized_concepts[idx];
            for sq in &c.highlight_squares {
                concept_squares.insert(sq.inner());
            }
            let arrow_color = if c.category == "Counterfactual" {
                t.success.alpha(0.86)
            } else if c.category == "Tactics" {
                t.warning.alpha(0.90)
            } else {
                t.info.alpha(0.88)
            };
            for &(a, b) in &c.arrows {
                if a != b {
                    arrows.push(BoardArrow {
                        from: a.inner(),
                        to: b.inner(),
                        color: arrow_color,
                        width: 5.2,
                    });
                }
            }
        }
    }

    let light_sq = t.sq_light;
    let dark_sq = t.sq_dark;
    let last_light = t.sq_last_light;
    let last_dark = t.sq_last_dark;
    let selected_tint = t.sq_selected;
    let coord_on_light = t.coord_on_light;
    let coord_on_dark = t.coord_on_dark;

    let mut rows = col().key("board-grid").size(BOARD_SIZE, BOARD_SIZE);

    for visual_row in 0..8usize {
        let rank_idx = if cfg.flipped {
            visual_row as u32
        } else {
            7 - visual_row as u32
        };
        let rank = Rank::new(rank_idx);
        let mut rank_row = row().key(format!("r-{rank_idx}")).h(SQUARE_SIZE);

        for visual_col in 0..8usize {
            let file_idx = if cfg.flipped {
                7 - visual_col as u32
            } else {
                visual_col as u32
            };
            let file = File::new(file_idx);
            let sq = Square::from_coords(file, rank);
            let is_light = (file_idx + rank_idx) % 2 == 1;

            let is_last = cfg
                .last_move
                .is_some_and(|(from, to)| from == sq || to == sq);
            let is_selected = cfg.selected == Some(sq);
            let is_concept_hl = concept_squares.contains(&sq);
            let is_legal_target = legal_targets.contains(&sq);

            let bg = if is_selected {
                selected_tint
            } else if is_last {
                if is_light { last_light } else { last_dark }
            } else if is_light {
                light_sq
            } else {
                dark_sq
            };

            let mut cell = el()
                .key(format!("sq-{sq}"))
                .size(SQUARE_SIZE, SQUARE_SIZE)
                .fill(bg);

            if is_concept_hl {
                cell = cell.border(2.5, t.warning.alpha(0.92));
            }

            let cb = on_square_press.clone();
            cell = cell.on_press(move |s: &mut S| cb(s, sq));

            // Coordinate labels on left column & bottom row.
            if visual_col == 0 {
                let rank_lbl = text(format!("{}", rank_idx + 1))
                    .font(TextStyle::new(9.5, 600.0))
                    .color(if is_light { coord_on_light } else { coord_on_dark })
                    .absolute(3.0, 2.0);
                cell = cell.child(rank_lbl);
            }
            if visual_row == 7 {
                let file_char = (b'a' + file_idx as u8) as char;
                let file_lbl = text(file_char.to_string())
                    .font(TextStyle::new(9.5, 600.0))
                    .color(if is_light { coord_on_light } else { coord_on_dark })
                    .absolute(SQUARE_SIZE - 11.0, SQUARE_SIZE - 13.0);
                cell = cell.child(file_lbl);
            }

            // Piece SVG-like vector shape.
            if let Some(piece) = cfg.pos.board().piece_at(sq) {
                let shape = piece_shape(piece.color, piece.role, t);
                let piece_el = canvas(shape)
                    .key(format!("p-{sq}"))
                    .size(SQUARE_SIZE - 10.0, SQUARE_SIZE - 10.0)
                    .absolute(5.0, 5.0);
                cell = cell.child(piece_el);
            }

            // Legal target indicator.
            if is_legal_target {
                let dot = if cfg.pos.board().piece_at(sq).is_some() {
                    el().key(format!("dot-{sq}"))
                        .size(SQUARE_SIZE - 8.0, SQUARE_SIZE - 8.0)
                        .radius((SQUARE_SIZE - 8.0) / 2.0)
                        .border(3.5, t.legal_dot.alpha(0.80))
                        .absolute(4.0, 4.0)
                } else {
                    el().key(format!("dot-{sq}"))
                        .size(16.0, 16.0)
                        .radius(8.0)
                        .fill(t.legal_dot.alpha(0.65))
                        .absolute((SQUARE_SIZE - 16.0) / 2.0, (SQUARE_SIZE - 16.0) / 2.0)
                };
                cell = cell.child(dot);
            }

            rank_row = rank_row.child(cell);
        }
        rows = rows.child(rank_row);
    }

    let arrow_shape = build_arrows_shape(&arrows, cfg.flipped);
    let overlay = canvas(arrow_shape)
        .key("board-arrows")
        .size(BOARD_SIZE, BOARD_SIZE)
        .absolute(0.0, 0.0);

    let board_inner = el()
        .key("board-inner")
        .size(BOARD_SIZE, BOARD_SIZE)
        .radius(6.0)
        .clip_rounded(6.0)
        .border(1.0, t.border_strong.alpha(0.7))
        .child(rows)
        .child(overlay);

    el().key("board-frame")
        .padding(6.0)
        .radius(10.0)
        .fill(t.board_bezel)
        .border(1.0, t.border_strong)
        .child(board_inner)
}

fn square_center(sq: Square, flipped: bool) -> [f32; 2] {
    let f = sq.file() as u32;
    let r = sq.rank() as u32;
    let col = if flipped { 7 - f } else { f } as f32;
    let row = if flipped { r } else { 7 - r } as f32;
    [
        col * SQUARE_SIZE + SQUARE_SIZE * 0.5,
        row * SQUARE_SIZE + SQUARE_SIZE * 0.5,
    ]
}

fn build_arrows_shape(arrows: &[BoardArrow], flipped: bool) -> Shape {
    let mut shape = Shape::new().view_box(BOARD_SIZE, BOARD_SIZE);
    for arrow in arrows {
        let a = square_center(arrow.from, flipped);
        let b = square_center(arrow.to, flipped);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len < 4.0 {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let px = -uy;
        let py = ux;

        let start = [a[0] + ux * 10.0, a[1] + uy * 10.0];
        let head_len = 16.0;
        let shaft_end = [b[0] - ux * (head_len * 0.72), b[1] - uy * (head_len * 0.72)];
        let tip = [b[0] - ux * 4.0, b[1] - uy * 4.0];
        let head_w = arrow.width * 1.85;
        let left_wing = [
            b[0] - ux * head_len + px * head_w,
            b[1] - uy * head_len + py * head_w,
        ];
        let right_wing = [
            b[0] - ux * head_len - px * head_w,
            b[1] - uy * head_len - py * head_w,
        ];

        shape = shape
            .line(start, shaft_end, arrow.width, LineCap::Round, arrow.color)
            .fill(vec![tip, left_wing, right_wing], arrow.color);
    }
    shape
}
