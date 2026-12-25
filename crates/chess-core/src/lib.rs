#![forbid(unsafe_code)]

//! Pure-Rust chess state, PGN parsing, deterministic tactical/positional
//! concept extraction, counterfactual concept delta ranking, and structured
//! position fact sheets (`PositionFactSheet`).

pub mod concepts;
pub mod factsheet;
pub mod game;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use shakmaty::Square;
use std::fmt;
use thiserror::Error;

/// Serde-friendly wrapper around `shakmaty::Square` serializing as algebraic `"e4"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sq(pub Square);

impl Sq {
    pub fn inner(self) -> Square {
        self.0
    }
}

impl From<Square> for Sq {
    fn from(s: Square) -> Self {
        Self(s)
    }
}

impl From<Sq> for Square {
    fn from(s: Sq) -> Self {
        s.0
    }
}

impl fmt::Display for Sq {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Serialize for Sq {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0.to_string())
    }
}

impl<'de> Deserialize<'de> for Sq {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse::<Square>()
            .map(Sq)
            .map_err(|_| de::Error::custom(format!("invalid square '{s}'")))
    }
}

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid FEN '{fen}': {reason}")]
    InvalidFen { fen: String, reason: String },

    #[error("invalid PGN: {0}")]
    InvalidPgn(String),

    #[error("illegal move '{mv}' in position '{fen}'")]
    IllegalMove { mv: String, fen: String },
}

pub use concepts::{
    BoardConcepts, ConceptScores, MotifInstance, MotifKind, SideColor, extract_concepts,
    piece_value_cp,
};
pub use factsheet::{
    ConceptDelta, EngineAnalysis, EvalScore, MoveQuality, PositionFactSheet, PvLine,
    build_factsheet, build_factsheet_with_context, classify_move_quality,
};
pub use game::{
    GameHeaders, GameState, PlyRecord, SampleGame, parse_fen, parse_pgn, sample_games,
};
