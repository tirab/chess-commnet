#![forbid(unsafe_code)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use chess_core::{EngineAnalysis, EvalScore, PvLine, parse_fen};
use shakmaty::san::SanPlus;
use shakmaty::uci::UciMove;
use shakmaty::{Color, Position};

use crate::EngineError;

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub binary_path: Option<PathBuf>,
    pub threads: u32,
    pub hash_mb: u32,
    pub multi_pv: usize,
    pub depth: u32,
    pub movetime_ms: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            binary_path: find_stockfish_binary(),
            threads: 4,
            hash_mb: 128,
            multi_pv: 3,
            depth: 18,
            movetime_ms: 600,
        }
    }
}

/// Auto-detects `stockfish` on `PATH` or common Homebrew locations.
pub fn find_stockfish_binary() -> Option<PathBuf> {
    let candidates = [
        "stockfish",
        "/opt/homebrew/bin/stockfish",
        "/usr/local/bin/stockfish",
        "/usr/games/stockfish",
    ];
    for c in candidates {
        let p = Path::new(c);
        if p.is_absolute() && p.exists() {
            return Some(p.to_path_buf());
        }
        if !p.is_absolute() && which_in_path(c).is_some() {
            return which_in_path(c);
        }
    }
    None
}

/// Optional detection for `lc0` (Leela Chess Zero).
pub fn find_lc0_binary() -> Option<PathBuf> {
    let candidates = ["lc0", "/opt/homebrew/bin/lc0", "/usr/local/bin/lc0"];
    for c in candidates {
        let p = Path::new(c);
        if p.is_absolute() && p.exists() {
            return Some(p.to_path_buf());
        }
        if !p.is_absolute() && which_in_path(c).is_some() {
            return which_in_path(c);
        }
    }
    None
}

fn which_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let full = dir.join(bin);
        if full.is_file() {
            return Some(full);
        }
    }
    None
}

pub struct UciEngine {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    config: EngineConfig,
    engine_name: String,
}

impl UciEngine {
    pub fn spawn(config: EngineConfig) -> Result<Self, EngineError> {
        let bin = config
            .binary_path
            .clone()
            .ok_or(EngineError::BinaryNotFound)?;
        let mut child = Command::new(&bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| EngineError::SpawnFailed {
                path: bin.display().to_string(),
                reason: e.to_string(),
            })?;

        let stdin = child.stdin.take().ok_or_else(|| EngineError::Protocol(
            "failed to capture engine stdin".into(),
        ))?;
        let stdout = BufReader::new(child.stdout.take().ok_or_else(|| {
            EngineError::Protocol("failed to capture engine stdout".into())
        })?);

        let mut engine = Self {
            child,
            stdin,
            stdout,
            config,
            engine_name: "Stockfish".to_string(),
        };
        engine.handshake()?;
        Ok(engine)
    }

    pub fn name(&self) -> &str {
        &self.engine_name
    }

    fn send(&mut self, cmd: &str) -> Result<(), EngineError> {
        writeln!(self.stdin, "{cmd}").map_err(|e| EngineError::Io(e.to_string()))?;
        self.stdin
            .flush()
            .map_err(|e| EngineError::Io(e.to_string()))
    }

    fn read_line(&mut self) -> Result<String, EngineError> {
        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .map_err(|e| EngineError::Io(e.to_string()))?;
        if n == 0 {
            return Err(EngineError::Protocol("engine closed stdout unexpectedly".into()));
        }
        Ok(line.trim_end_matches(['\r', '\n']).to_string())
    }

    fn handshake(&mut self) -> Result<(), EngineError> {
        self.send("uci")?;
        loop {
            let line = self.read_line()?;
            if let Some(rest) = line.strip_prefix("id name ") {
                let trimmed = rest.trim();
                if !trimmed.is_empty() {
                    self.engine_name = trimmed.to_string();
                }
            } else if line == "uciok" {
                break;
            }
        }
        let threads = self.config.threads.max(1);
        let hash = self.config.hash_mb.max(16);
        let multipv = self.config.multi_pv.max(1);
        self.send(&format!("setoption name Threads value {threads}"))?;
        self.send(&format!("setoption name Hash value {hash}"))?;
        self.send(&format!("setoption name MultiPV value {multipv}"))?;
        self.send("isready")?;
        loop {
            let line = self.read_line()?;
            if line == "readyok" {
                break;
            }
        }
        Ok(())
    }

    pub fn analyze_position(&mut self, fen: &str, multi_pv: Option<usize>) -> Result<EngineAnalysis, EngineError> {
        let pos = parse_fen(fen)?;
        let turn = pos.turn();
        let pv_count = multi_pv.unwrap_or(self.config.multi_pv).max(1);
        if pv_count != self.config.multi_pv {
            self.send(&format!("setoption name MultiPV value {pv_count}"))?;
            self.config.multi_pv = pv_count;
        }

        self.send(&format!("position fen {fen}"))?;
        let depth = self.config.depth.max(1);
        let movetime = self.config.movetime_ms.max(50);
        self.send(&format!("go depth {depth} movetime {movetime}"))?;

        let mut pvs: Vec<Option<PvLine>> = vec![None; pv_count];
        let mut best_depth = 0u32;

        loop {
            let line = self.read_line()?;
            if line.starts_with("info ") {
                if let Some(pv) = parse_info_line(&line, &pos, turn) {
                    best_depth = best_depth.max(pv.depth);
                    let idx = pv.multipv.saturating_sub(1);
                    if idx < pvs.len() {
                        let replace = match &pvs[idx] {
                            Some(existing) => pv.depth >= existing.depth,
                            None => true,
                        };
                        if replace {
                            pvs[idx] = Some(pv);
                        }
                    }
                }
            } else if line.starts_with("bestmove ") {
                break;
            }
        }

        let collected: Vec<PvLine> = pvs.into_iter().flatten().collect();
        Ok(EngineAnalysis {
            backend: self.engine_name.clone(),
            depth: best_depth,
            pvs: collected,
        })
    }
}

impl Drop for UciEngine {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        for _ in 0..10 {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn parse_info_line(line: &str, pos: &shakmaty::Chess, turn: Color) -> Option<PvLine> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut depth: Option<u32> = None;
    let mut multipv: usize = 1;
    let mut score: Option<EvalScore> = None;
    let mut pv_start: Option<usize> = None;

    let mut i = 1;
    while i < tokens.len() {
        match tokens[i] {
            "depth" if i + 1 < tokens.len() => {
                depth = tokens[i + 1].parse().ok();
                i += 2;
            }
            "multipv" if i + 1 < tokens.len() => {
                multipv = tokens[i + 1].parse().unwrap_or(1);
                i += 2;
            }
            "score" if i + 2 < tokens.len() => {
                let kind = tokens[i + 1];
                let raw: Option<i32> = tokens[i + 2].parse().ok();
                if let Some(val) = raw {
                    let white_val = if turn == Color::White { val } else { -val };
                    score = match kind {
                        "cp" => Some(EvalScore::Centipawns(white_val)),
                        "mate" => Some(EvalScore::Mate(white_val)),
                        _ => None,
                    };
                }
                i += 3;
            }
            "pv" => {
                pv_start = Some(i + 1);
                break;
            }
            _ => {
                i += 1;
            }
        }
    }

    let score = score?;
    let depth = depth.unwrap_or(1);
    let pv_idx = pv_start?;
    if pv_idx >= tokens.len() {
        return None;
    }

    let uci_moves: Vec<String> = tokens[pv_idx..]
        .iter()
        .take(10)
        .map(|s| (*s).to_string())
        .collect();
    let san_moves = uci_list_to_san(pos, &uci_moves);
    if san_moves.is_empty() {
        return None;
    }

    Some(PvLine {
        multipv,
        depth,
        score,
        uci_moves,
        san_moves,
    })
}

pub fn uci_list_to_san(pos: &shakmaty::Chess, uci_moves: &[String]) -> Vec<String> {
    let mut cur = pos.clone();
    let mut out = Vec::with_capacity(uci_moves.len());
    for uci_str in uci_moves {
        let Ok(uci) = uci_str.parse::<UciMove>() else {
            break;
        };
        let Ok(mv) = uci.to_move(&cur) else {
            break;
        };
        let san = SanPlus::from_move_and_play_unchecked(&mut cur, &mv);
        out.push(san.to_string());
    }
    out
}
