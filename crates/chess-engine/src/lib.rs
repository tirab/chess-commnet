#![forbid(unsafe_code)]

//! Async/threaded UCI chess engine wrapper (Stockfish + Lc0 detection) with
//! a fast pure-Rust alpha-beta + quiescence fallback (`BuiltinEngine`).

pub mod builtin;
pub mod uci;

use chess_core::{
    CoreError, EngineAnalysis, EvalScore, PositionFactSheet, build_factsheet_with_context,
    parse_fen,
};
use shakmaty::Position;
use shakmaty::uci::UciMove;
use thiserror::Error;

pub use builtin::BuiltinEngine;
pub use uci::{EngineConfig, UciEngine, find_lc0_binary, find_stockfish_binary};

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("chess engine binary not found")]
    BinaryNotFound,

    #[error("failed to spawn engine '{path}': {reason}")]
    SpawnFailed { path: String, reason: String },

    #[error("engine I/O error: {0}")]
    Io(String),

    #[error("engine UCI protocol error: {0}")]
    Protocol(String),

    #[error(transparent)]
    Core(#[from] CoreError),
}

pub enum ChessAnalyzer {
    Stockfish(UciEngine),
    Builtin(BuiltinEngine),
}

impl ChessAnalyzer {
    /// Prefers Stockfish if installed on PATH / Homebrew; otherwise uses BuiltinEngine.
    pub fn auto() -> Self {
        let cfg = EngineConfig::default();
        if cfg.binary_path.is_some()
            && let Ok(engine) = UciEngine::spawn(cfg)
        {
            return Self::Stockfish(engine);
        }
        Self::Builtin(BuiltinEngine::default())
    }

    pub fn from_uci(config: EngineConfig) -> Result<Self, EngineError> {
        Ok(Self::Stockfish(UciEngine::spawn(config)?))
    }

    pub fn builtin() -> Self {
        Self::Builtin(BuiltinEngine::default())
    }

    pub fn backend_name(&self) -> &str {
        match self {
            ChessAnalyzer::Stockfish(u) => u.name(),
            ChessAnalyzer::Builtin(_) => "Built-in Search (install stockfish for 3500+ Elo)",
        }
    }

    pub fn is_stockfish(&self) -> bool {
        matches!(self, ChessAnalyzer::Stockfish(_))
    }

    pub fn analyze_position(
        &mut self,
        fen: &str,
        multi_pv: usize,
    ) -> Result<EngineAnalysis, EngineError> {
        match self {
            ChessAnalyzer::Stockfish(u) => u.analyze_position(fen, Some(multi_pv)),
            ChessAnalyzer::Builtin(b) => b.analyze_position(fen, multi_pv),
        }
    }

    /// Runs Multi-PV before `played_uci`, evaluates after `played_uci`, and
    /// builds a complete counterfactual `PositionFactSheet`.
    pub fn analyze_move_and_build_factsheet(
        &mut self,
        fen_before: &str,
        played_uci: &str,
    ) -> Result<PositionFactSheet, EngineError> {
        self.analyze_move_with_context(fen_before, played_uci, String::new())
    }

    pub fn analyze_move_with_context(
        &mut self,
        fen_before: &str,
        played_uci: &str,
        recent_moves: String,
    ) -> Result<PositionFactSheet, EngineError> {
        let analysis_before = self.analyze_position(fen_before, 3)?;
        let pos_before = parse_fen(fen_before)?;
        let uci: UciMove = played_uci.parse().map_err(|e| {
            EngineError::Core(CoreError::IllegalMove {
                mv: format!("{played_uci} ({e})"),
                fen: fen_before.to_string(),
            })
        })?;
        let mv = uci.to_move(&pos_before).map_err(|e| {
            EngineError::Core(CoreError::IllegalMove {
                mv: format!("{played_uci} ({e})"),
                fen: fen_before.to_string(),
            })
        })?;
        let mut pos_after = pos_before;
        pos_after.play_unchecked(&mv);
        let fen_after =
            shakmaty::fen::Fen::from_position(pos_after, shakmaty::EnPassantMode::Legal)
                .to_string();
        let after_analysis = self.analyze_position(&fen_after, 1)?;
        let best_after = after_analysis.best_pv();
        let eval_after = best_after
            .map(|pv| pv.score)
            .unwrap_or(EvalScore::Centipawns(0));
        let after_move_pv = best_after
            .map(|pv| pv.san_moves.clone())
            .unwrap_or_default();
        Ok(build_factsheet_with_context(
            fen_before,
            played_uci,
            &analysis_before,
            eval_after,
            after_move_pv,
            recent_moves,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn builtin_engine_finds_mate_in_one_and_three_pvs() {
        // White Qa6 can play Qa8# or Qc8#? Wait: Ka8? Black king on g8, pawns f7 g7 h7, White Ra1 -> Re1 -> Re8#?
        // Simple back-rank mate: White Rd1, Black Kg8, pawns f7 g7 h7, White Kg1 -> Rd8# (d1d8).
        let fen = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1";
        let mut engine = ChessAnalyzer::builtin();
        let analysis = engine.analyze_position(fen, 3).unwrap();
        assert_eq!(analysis.pvs.len(), 3);
        let best = analysis.best_pv().unwrap();
        assert_eq!(best.uci_moves[0], "d1d8");
        assert_eq!(best.san_moves[0], "Rd8#");
        assert!(matches!(best.score, EvalScore::Mate(1)));
    }

    #[test]
    fn builtin_engine_wins_hanging_queen() {
        // White bishop on c4 can capture undefended Black queen on f7? Wait: use White knight on d4 captures undefended queen on f5 (d4f5).
        let fen = "4k3/8/8/5q2/3N4/8/8/4K3 w - - 0 1";
        let mut engine = ChessAnalyzer::builtin();
        let analysis = engine.analyze_position(fen, 3).unwrap();
        let best = analysis.best_pv().unwrap();
        assert_eq!(best.uci_moves[0], "d4f5");
    }

    #[test]
    fn uci_engine_parses_mock_subprocess_multipv_and_drops_cleanly() {
        let script_path = std::env::temp_dir().join("mock_stockfish_uci_test.sh");
        let script = r#"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    uci)
      echo "id name MockStockfish 17"
      echo "uciok"
      ;;
    isready)
      echo "readyok"
      ;;
    go*)
      echo "info depth 16 multipv 1 score cp -145 pv e7e5 g1f3"
      echo "info depth 16 multipv 2 score mate -2 pv c7c5 d2d4"
      echo "bestmove e7e5 ponder g1f3"
      ;;
    quit)
      exit 0
      ;;
  esac
done
"#;
        fs::write(&script_path, script).unwrap();
        let mut perms = fs::metadata(&script_path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script_path, perms).unwrap();

        let cfg = EngineConfig {
            binary_path: Some(script_path.clone()),
            threads: 2,
            hash_mb: 32,
            multi_pv: 2,
            depth: 16,
            movetime_ms: 200,
        };
        {
            let mut uci = UciEngine::spawn(cfg).unwrap();
            assert_eq!(uci.name(), "MockStockfish 17");
            // Black to move after 1. e4
            let fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
            let res = uci.analyze_position(fen, Some(2)).unwrap();
            assert_eq!(res.pvs.len(), 2);
            // Black score -145 cp -> White perspective +145 cp.
            assert_eq!(res.pvs[0].score, EvalScore::Centipawns(145));
            assert_eq!(res.pvs[0].san_moves, vec!["e5", "Nf3"]);
            // Black score mate -2 -> White perspective Mate(2).
            assert_eq!(res.pvs[1].score, EvalScore::Mate(2));
            assert_eq!(res.pvs[1].san_moves, vec!["c5", "d4"]);
        }

        let _ = fs::remove_file(&script_path);
    }
}
