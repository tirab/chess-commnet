#![forbid(unsafe_code)]

use rune::{LineCap, Path, Shape};
use shakmaty::{Color as ChessColor, Role};

use crate::theme::Theme;

/// Builds a crisp Staunton-inspired vector `Shape` on a `100 x 100` viewbox
/// styled with the active `Theme`. All filled polygons are strictly
/// non-self-intersecting so Rune's ear-clipper renders clean fills at any scale.
pub fn piece_shape(color: ChessColor, role: Role, theme: &Theme) -> Shape {
    let (fill, stroke, detail) = match color {
        ChessColor::White => (
            theme.piece_white_fill,
            theme.piece_white_stroke,
            theme.piece_white_detail,
        ),
        ChessColor::Black => (
            theme.piece_black_fill,
            theme.piece_black_stroke,
            theme.piece_black_detail,
        ),
    };

    let mut s = Shape::new().view_box(100.0, 100.0);

    match role {
        Role::Pawn => {
            // Simple clean pawn silhouette: collar + body + base + circular head polygon.
            let body = Path::new()
                .move_to([36.0, 42.0])
                .line_to([64.0, 42.0])
                .line_to([60.0, 50.0])
                .line_to([65.0, 68.0])
                .line_to([76.0, 76.0])
                .line_to([78.0, 86.0])
                .line_to([22.0, 86.0])
                .line_to([24.0, 76.0])
                .line_to([35.0, 68.0])
                .line_to([40.0, 50.0])
                .close();
            let head = circle_poly([50.0, 29.0], 14.0, 20);
            s = s
                .fill_path(&body, fill)
                .stroke_path(&body, 2.2, LineCap::Round, stroke)
                .fill(head.clone(), fill)
                .stroke_with(head, true, 2.2, LineCap::Round, stroke)
                .line([26.0, 77.0], [74.0, 77.0], 1.6, LineCap::Round, detail);
        }
        Role::Rook => {
            // Battlements + tower + stepped base.
            let body = Path::new()
                .move_to([25.0, 18.0])
                .line_to([35.0, 18.0])
                .line_to([35.0, 26.0])
                .line_to([44.0, 26.0])
                .line_to([44.0, 18.0])
                .line_to([56.0, 18.0])
                .line_to([56.0, 26.0])
                .line_to([65.0, 26.0])
                .line_to([65.0, 18.0])
                .line_to([75.0, 18.0])
                .line_to([75.0, 35.0])
                .line_to([66.0, 42.0])
                .line_to([66.0, 68.0])
                .line_to([76.0, 76.0])
                .line_to([79.0, 87.0])
                .line_to([21.0, 87.0])
                .line_to([24.0, 76.0])
                .line_to([34.0, 68.0])
                .line_to([34.0, 42.0])
                .line_to([25.0, 35.0])
                .close();
            s = s
                .fill_path(&body, fill)
                .stroke_path(&body, 2.2, LineCap::Round, stroke)
                .line([34.0, 42.0], [66.0, 42.0], 1.6, LineCap::Round, detail)
                .line([32.0, 69.0], [68.0, 69.0], 1.6, LineCap::Round, detail)
                .line([25.0, 78.0], [75.0, 78.0], 1.6, LineCap::Round, detail);
        }
        Role::Knight => {
            // Classic horse head silhouette + base.
            let body = Path::new()
                .move_to([23.0, 86.0])
                .line_to([26.0, 75.0])
                .line_to([36.0, 67.0])
                .line_to([44.0, 52.0])
                .line_to([34.0, 50.0])
                .line_to([25.0, 55.0])
                .line_to([18.0, 48.0])
                .line_to([22.0, 37.0])
                .line_to([36.0, 24.0])
                .line_to([42.0, 14.0])
                .line_to([50.0, 21.0])
                .line_to([57.0, 15.0])
                .line_to([61.0, 24.0])
                .line_to([74.0, 36.0])
                .line_to([78.0, 55.0])
                .line_to([71.0, 72.0])
                .line_to([77.0, 76.0])
                .line_to([79.0, 86.0])
                .close();
            let eye = circle_poly([37.0, 34.0], 2.7, 10);
            s = s
                .fill_path(&body, fill)
                .stroke_path(&body, 2.2, LineCap::Round, stroke)
                .fill(eye, detail)
                .line([26.0, 76.0], [75.0, 76.0], 1.6, LineCap::Round, detail)
                .line([62.0, 32.0], [68.0, 56.0], 1.6, LineCap::Round, detail);
        }
        Role::Bishop => {
            // Finial + miter body + base.
            let finial = circle_poly([50.0, 15.0], 5.5, 14);
            let body = Path::new()
                .move_to([50.0, 21.0])
                .quad_to([67.0, 33.0], [65.0, 54.0])
                .line_to([60.0, 66.0])
                .line_to([75.0, 75.0])
                .line_to([78.0, 86.0])
                .line_to([22.0, 86.0])
                .line_to([25.0, 75.0])
                .line_to([40.0, 66.0])
                .line_to([35.0, 54.0])
                .quad_to([33.0, 33.0], [50.0, 21.0])
                .close();
            s = s
                .fill_path(&body, fill)
                .stroke_path(&body, 2.2, LineCap::Round, stroke)
                .fill(finial.clone(), fill)
                .stroke_with(finial, true, 2.0, LineCap::Round, stroke)
                .line([43.0, 48.0], [57.0, 36.0], 2.2, LineCap::Round, detail)
                .line([45.0, 36.0], [55.0, 48.0], 2.0, LineCap::Round, detail)
                .line([38.0, 65.0], [62.0, 65.0], 1.6, LineCap::Round, detail)
                .line([26.0, 76.0], [74.0, 76.0], 1.6, LineCap::Round, detail);
        }
        Role::Queen => {
            // 5-pointed crown + tapered robe + base + finial pearls.
            let body = Path::new()
                .move_to([16.0, 31.0])
                .line_to([31.0, 52.0])
                .line_to([33.0, 24.0])
                .line_to([43.0, 48.0])
                .line_to([50.0, 20.0])
                .line_to([57.0, 48.0])
                .line_to([67.0, 24.0])
                .line_to([69.0, 52.0])
                .line_to([84.0, 31.0])
                .line_to([72.0, 68.0])
                .line_to([78.0, 77.0])
                .line_to([80.0, 87.0])
                .line_to([20.0, 87.0])
                .line_to([22.0, 77.0])
                .line_to([28.0, 68.0])
                .close();
            s = s
                .fill_path(&body, fill)
                .stroke_path(&body, 2.1, LineCap::Round, stroke);
            for cx in [[16.0, 27.0], [33.0, 20.0], [50.0, 16.0], [67.0, 20.0], [84.0, 27.0]] {
                let pearl = circle_poly(cx, 4.2, 12);
                s = s
                    .fill(pearl.clone(), fill)
                    .stroke_with(pearl, true, 1.8, LineCap::Round, stroke);
            }
            s = s
                .line([29.0, 68.0], [71.0, 68.0], 1.6, LineCap::Round, detail)
                .line([24.0, 77.0], [76.0, 77.0], 1.6, LineCap::Round, detail);
        }
        Role::King => {
            // Cross + crown arches + base.
            let body = Path::new()
                .move_to([50.0, 32.0])
                .quad_to([76.0, 28.0], [79.0, 46.0])
                .line_to([69.0, 68.0])
                .line_to([77.0, 76.0])
                .line_to([79.0, 87.0])
                .line_to([21.0, 87.0])
                .line_to([23.0, 76.0])
                .line_to([31.0, 68.0])
                .line_to([21.0, 46.0])
                .quad_to([24.0, 28.0], [50.0, 32.0])
                .close();
            s = s
                .line([50.0, 11.0], [50.0, 30.0], 4.2, LineCap::Round, stroke)
                .line([41.0, 19.0], [59.0, 19.0], 4.2, LineCap::Round, stroke)
                .line([50.0, 12.0], [50.0, 29.0], 2.2, LineCap::Round, fill)
                .line([42.0, 19.0], [58.0, 19.0], 2.2, LineCap::Round, fill)
                .fill_path(&body, fill)
                .stroke_path(&body, 2.2, LineCap::Round, stroke)
                .line([50.0, 33.0], [50.0, 67.0], 1.6, LineCap::Round, detail)
                .line([31.0, 68.0], [69.0, 68.0], 1.6, LineCap::Round, detail)
                .line([25.0, 77.0], [75.0, 77.0], 1.6, LineCap::Round, detail);
        }
    }

    s
}

fn circle_poly(center: [f32; 2], r: f32, steps: usize) -> Vec<[f32; 2]> {
    (0..steps)
        .map(|i| {
            let a = i as f32 * std::f32::consts::TAU / steps as f32;
            let (sin, cos) = a.sin_cos();
            [center[0] + cos * r, center[1] + sin * r]
        })
        .collect()
}
