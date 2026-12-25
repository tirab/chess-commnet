#![forbid(unsafe_code)]

use pgn_reader::{BufferedReader, RawHeader, Skip, Visitor};
use serde::{Deserialize, Serialize};
use shakmaty::fen::Fen;
use shakmaty::san::SanPlus;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color, Move, Position};

use crate::{CoreError, Sq};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameHeaders {
    pub event: String,
    pub white: String,
    pub black: String,
    pub result: String,
    pub white_elo: Option<u32>,
    pub black_elo: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlyRecord {
    /// 1-based ply index (1 = White's first move).
    pub ply: usize,
    pub fullmove: u32,
    pub is_white: bool,
    pub san: String,
    pub uci: String,
    pub from: Sq,
    pub to: Sq,
    pub fen_before: String,
    pub fen_after: String,
    pub is_capture: bool,
    pub is_check: bool,
    pub is_checkmate: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameState {
    pub title: String,
    pub headers: GameHeaders,
    pub initial_fen: String,
    pub plies: Vec<PlyRecord>,
}

impl GameState {
    pub fn from_startpos(title: impl Into<String>) -> Self {
        let initial_fen = Fen::from_position(Chess::default(), shakmaty::EnPassantMode::Legal)
            .to_string();
        Self {
            title: title.into(),
            headers: GameHeaders::default(),
            initial_fen,
            plies: Vec::new(),
        }
    }

    /// Returns the `Chess` position at `ply` (0 = initial position, `plies.len()` = final).
    pub fn position_at(&self, ply: usize) -> Result<Chess, CoreError> {
        let fen_str = if ply == 0 {
            &self.initial_fen
        } else {
            let idx = ply.min(self.plies.len()) - 1;
            &self.plies[idx].fen_after
        };
        parse_fen(fen_str)
    }

    pub fn fen_at(&self, ply: usize) -> &str {
        if ply == 0 {
            &self.initial_fen
        } else {
            let idx = ply.min(self.plies.len()) - 1;
            &self.plies[idx].fen_after
        }
    }

    /// Formats up to `max_plies` moves immediately preceding `ply` (1-based) as PGN snippet.
    pub fn recent_moves_before(&self, ply: usize, max_plies: usize) -> String {
        let end = ply.saturating_sub(1).min(self.plies.len());
        let start = end.saturating_sub(max_plies);
        if start >= end {
            return String::new();
        }
        let mut parts = Vec::new();
        for (i, rec) in self.plies[start..end].iter().enumerate() {
            if rec.is_white {
                parts.push(format!("{}. {}", rec.fullmove, rec.san));
            } else if i == 0 {
                parts.push(format!("{}... {}", rec.fullmove, rec.san));
            } else {
                parts.push(rec.san.clone());
            }
        }
        parts.join(" ")
    }

    /// Plays an interactive move from `ply` (truncating any future moves if branching).
    pub fn play_move_from(&self, ply: usize, mv: &Move) -> Result<Self, CoreError> {
        let pos = self.position_at(ply)?;
        let fen_before = Fen::from_position(pos.clone(), shakmaty::EnPassantMode::Legal).to_string();
        let fullmove = pos.fullmoves().get();
        let is_white = pos.turn() == Color::White;
        let uci = UciMove::from_move(mv, CastlingMode::Standard).to_string();
        let mut next_pos = pos;
        let san_plus = SanPlus::from_move_and_play_unchecked(&mut next_pos, mv);
        let fen_after = Fen::from_position(next_pos.clone(), shakmaty::EnPassantMode::Legal).to_string();

        let mut plies = self.plies[..ply.min(self.plies.len())].to_vec();
        let new_ply = plies.len() + 1;
        plies.push(PlyRecord {
            ply: new_ply,
            fullmove,
            is_white,
            san: san_plus.to_string(),
            uci,
            from: Sq(mv.from().unwrap_or(mv.to())),
            to: Sq(mv.to()),
            fen_before,
            fen_after,
            is_capture: mv.is_capture(),
            is_check: next_pos.is_check(),
            is_checkmate: next_pos.is_checkmate(),
        });

        Ok(Self {
            title: self.title.clone(),
            headers: self.headers.clone(),
            initial_fen: self.initial_fen.clone(),
            plies,
        })
    }
}

pub fn parse_fen(fen: &str) -> Result<Chess, CoreError> {
    let parsed: Fen = fen.trim().parse().map_err(|e| CoreError::InvalidFen {
        fen: fen.to_string(),
        reason: format!("{e}"),
    })?;
    parsed
        .into_position(CastlingMode::Standard)
        .map_err(|e| CoreError::InvalidFen {
            fen: fen.to_string(),
            reason: format!("{e}"),
        })
}

#[derive(Default)]
struct PgnCollector {
    headers: GameHeaders,
    initial_fen: Option<String>,
    pos: Chess,
    plies: Vec<PlyRecord>,
    error: Option<CoreError>,
}

impl Visitor for PgnCollector {
    type Result = Result<GameState, CoreError>;

    fn header(&mut self, key: &[u8], value: RawHeader<'_>) {
        let key_str = String::from_utf8_lossy(key);
        let val_str = String::from_utf8_lossy(value.as_bytes()).into_owned();
        match key_str.as_ref() {
            "Event" => self.headers.event = val_str,
            "White" => self.headers.white = val_str,
            "Black" => self.headers.black = val_str,
            "Result" => self.headers.result = val_str,
            "WhiteElo" => self.headers.white_elo = val_str.parse().ok(),
            "BlackElo" => self.headers.black_elo = val_str.parse().ok(),
            "FEN" => {
                if let Ok(pos) = parse_fen(&val_str) {
                    self.pos = pos;
                    self.initial_fen = Some(val_str);
                } else {
                    self.error = Some(CoreError::InvalidFen {
                        fen: val_str,
                        reason: "invalid FEN header".into(),
                    });
                }
            }
            _ => {}
        }
    }

    fn end_headers(&mut self) -> Skip {
        Skip(self.error.is_some())
    }

    fn begin_variation(&mut self) -> Skip {
        Skip(true)
    }

    fn san(&mut self, san_plus: SanPlus) {
        if self.error.is_some() {
            return;
        }
        let fen_before =
            Fen::from_position(self.pos.clone(), shakmaty::EnPassantMode::Legal).to_string();
        let mv = match san_plus.san.to_move(&self.pos) {
            Ok(m) => m,
            Err(e) => {
                self.error = Some(CoreError::IllegalMove {
                    mv: format!("{san_plus} ({e})"),
                    fen: fen_before,
                });
                return;
            }
        };

        let fullmove = self.pos.fullmoves().get();
        let is_white = self.pos.turn() == Color::White;
        let uci = UciMove::from_move(&mv, CastlingMode::Standard).to_string();
        let is_capture = mv.is_capture();
        let from = Sq(mv.from().unwrap_or(mv.to()));
        let to = Sq(mv.to());

        let mut next_pos = self.pos.clone();
        let san_plus_fmt = SanPlus::from_move_and_play_unchecked(&mut next_pos, &mv);
        let _ = san_plus_fmt;
        self.pos = next_pos;
        let fen_after =
            Fen::from_position(self.pos.clone(), shakmaty::EnPassantMode::Legal).to_string();

        self.plies.push(PlyRecord {
            ply: self.plies.len() + 1,
            fullmove,
            is_white,
            san: san_plus.to_string(),
            uci,
            from,
            to,
            fen_before,
            fen_after,
            is_capture,
            is_check: self.pos.is_check(),
            is_checkmate: self.pos.is_checkmate(),
        });
    }

    fn end_game(&mut self) -> Self::Result {
        if let Some(err) = self.error.take() {
            return Err(err);
        }
        let initial_fen = self.initial_fen.clone().unwrap_or_else(|| {
            Fen::from_position(Chess::default(), shakmaty::EnPassantMode::Legal).to_string()
        });
        let title = if !self.headers.white.is_empty() && !self.headers.black.is_empty() {
            format!("{} vs {}", self.headers.white, self.headers.black)
        } else if !self.headers.event.is_empty() {
            self.headers.event.clone()
        } else {
            "Imported Game".to_string()
        };
        Ok(GameState {
            title,
            headers: self.headers.clone(),
            initial_fen,
            plies: std::mem::take(&mut self.plies),
        })
    }
}

pub fn parse_pgn(pgn: &str) -> Result<GameState, CoreError> {
    let trimmed = pgn.trim();
    if trimmed.is_empty() {
        return Err(CoreError::InvalidPgn("empty PGN input".into()));
    }
    let mut reader = BufferedReader::new_cursor(trimmed.as_bytes());
    let mut collector = PgnCollector::default();
    match reader.read_game(&mut collector) {
        Ok(Some(res)) => res,
        Ok(None) => Err(CoreError::InvalidPgn("no game found in PGN".into())),
        Err(e) => Err(CoreError::InvalidPgn(e.to_string())),
    }
}

#[derive(Clone, Debug)]
pub struct SampleGame {
    pub id: &'static str,
    pub label: &'static str,
    pub default_ply: usize,
    pub pgn: &'static str,
}

pub fn sample_games() -> Vec<SampleGame> {
    vec![
        SampleGame {
            id: "opera",
            label: "Morphy's Opera Game (1858)",
            default_ply: 19,
            pgn: r#"[Event "Paris Opera"]
[White "Paul Morphy"]
[Black "Duke Karl / Count Isouard"]
[Result "1-0"]

1. e4 e5 2. Nf3 d6 3. d4 Bg4 4. dxe5 Bxf3 5. Qxf3 dxe5 6. Bc4 Nf6 7. Qb3 Qe7 8. Nc3 c6 9. Bg5 b5 10. Nxb5 cxb5 11. Bxb5+ Nbd7 12. O-O-O Rd8 13. Rxd7 Rxd7 14. Rd1 Qe6 15. Bxd7+ Nxd7 16. Qb8+ Nxb8 17. Rd8# 1-0"#,
        },
        SampleGame {
            id: "tactical_blunder",
            label: "Fried Liver Fork Trap",
            default_ply: 10,
            pgn: r#"[Event "Tactical Motif Study"]
[White "Club White"]
[Black "Club Black"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5 d5 5. exd5 Nxd5 6. Nxf7 Kxf7 7. Qf3+ Ke6 8. Nc3 Nb4 9. O-O c6 10. d4 1-0"#,
        },
        SampleGame {
            id: "outpost_passed",
            label: "Outpost & Passed Pawn Study",
            default_ply: 20,
            pgn: r#"[Event "Positional Strategy Study"]
[White "Nimzo Student"]
[Black "Classical Defender"]
[Result "1-0"]

1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 5. e3 O-O 6. Nf3 Nbd7 7. Rc1 c6 8. Bd3 dxc4 9. Bxc4 Nd5 10. Bxe7 Qxe7 11. O-O Nxc3 12. Rxc3 e5 13. dxe5 Nxe5 14. Nxe5 Qxe5 15. f4 Qe7 16. f5 b5 17. Bb3 Bb7 18. f6 gxf6 19. Qg4+ Kh8 20. Qh4 1-0"#,
        },
    ]
}
