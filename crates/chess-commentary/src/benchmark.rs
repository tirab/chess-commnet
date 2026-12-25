#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use chess_core::{EvalScore, MotifKind, PositionFactSheet, build_factsheet_with_context, parse_fen};
use chess_engine::ChessAnalyzer;
use pgn_reader::{BufferedReader, RawComment, RawHeader, Skip, Visitor};
use regex::Regex;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use shakmaty::fen::Fen;
use shakmaty::san::{San, SanPlus};
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, FromSetup, Position, Role, Square};

use crate::CommentaryError;
use crate::embedded_llm::EmbeddedLlm;
use crate::prompt::format_factsheet_context;
use crate::provider::{
    OfflineGroundedCoach, build_causal_commentary_draft, generate_verified_commentary,
};
use crate::types::{ChatMessage, CoachingLevel, VerificationStatus};
use crate::verifier::{verify_commentary, verify_polish_against_draft};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChessQaSemanticItem {
    pub task_id: String,
    pub fen: String,
    pub question: String,
    pub played_uci: Option<String>,
    pub correct_answer: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChessQaTacticItem {
    pub task_id: String,
    pub fen: String,
    pub question: String,
    pub correct_uci: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LichessPuzzleItem {
    pub puzzle_id: String,
    pub fen: String,
    pub moves: Vec<String>,
    pub rating: u32,
    pub themes: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LichessAutopsyEntry {
    pub puzzle_id: String,
    pub rating: u32,
    pub themes: Vec<String>,
    pub played_san: String,
    pub eval_verdict: String,
    pub verified_draft: String,
    pub final_text: String,
    pub status_kind: String,
    pub latency_ms: u64,
    pub first_pass_issues: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SemanticAutopsyEntry {
    pub task_id: String,
    pub played_san: String,
    pub fullmove_number: u32,
    pub eval_verdict: String,
    pub correct_answer: String,
    pub raw_pred: Option<String>,
    pub grounded_pred: Option<String>,
    pub option_audit_summary: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkAutopsy {
    pub model_name: String,
    pub engine_name: String,
    pub sample_n: usize,
    pub rejection_histogram: BTreeMap<String, usize>,
    pub lichess_entries: Vec<LichessAutopsyEntry>,
    pub semantic_entries: Vec<SemanticAutopsyEntry>,
}

pub fn categorize_rejection_issue(issue: &str) -> String {
    if issue.contains("Do not introduce square") {
        "IntroducedSquare".to_string()
    } else if issue.contains("Do not introduce move") {
        "IntroducedMove".to_string()
    } else if issue.contains("Do not introduce '") {
        let kw = issue
            .split("Do not introduce '")
            .nth(1)
            .and_then(|rest| rest.split('\'').next())
            .unwrap_or("unknown");
        format!("TacticLock:{kw}")
    } else if issue.contains("which is false: on ") {
        "WrongPieceLocation".to_string()
    } else if issue.contains("is not legal before/after") {
        "IllegalCitedMove".to_string()
    } else if issue.contains("plays ") && issue.contains("which is wrong:") {
        "WrongSideForMove".to_string()
    } else if issue.contains("which is false: before the move") || issue.contains("sacrificed the") {
        "WrongCaptureTarget".to_string()
    } else if issue.contains("contradicts the real evaluation")
        || issue.contains("understates the real advantage")
        || issue.contains("engine classifies it as")
    {
        "EvalPolarity".to_string()
    } else if issue.contains("You claimed a '") {
        let kw = issue
            .split("You claimed a '")
            .nth(1)
            .and_then(|rest| rest.split('\'').next())
            .unwrap_or("unknown");
        format!("PhantomTactic:{kw}")
    } else if issue.contains("mid-sentence")
        || issue.contains("meta-chatter")
        || issue.contains("debug phrasing")
    {
        "MetaOrTruncated".to_string()
    } else {
        "Other".to_string()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub model_name: String,
    pub engine_name: String,
    pub sample_n: usize,
    pub chessqa_semantic_total: usize,
    pub chessqa_semantic_raw_correct: usize,
    pub chessqa_semantic_grounded_correct: usize,
    pub chessqa_tactics_total: usize,
    pub chessqa_tactics_raw_llm_correct: usize,
    pub chessqa_tactics_engine_correct: usize,
    pub lichess_total: usize,
    pub lichess_first_pass_verified: usize,
    pub lichess_zero_hallucination: usize,
    pub lichess_motif_checked: usize,
    pub lichess_motif_hits: usize,
    pub mean_commentary_ms: u64,
    pub has_llm: bool,
}

impl BenchmarkReport {
    pub fn raw_semantic_pct(&self) -> f32 {
        pct(self.chessqa_semantic_raw_correct, self.chessqa_semantic_total)
    }

    pub fn grounded_semantic_pct(&self) -> f32 {
        pct(
            self.chessqa_semantic_grounded_correct,
            self.chessqa_semantic_total,
        )
    }

    pub fn raw_tactics_pct(&self) -> f32 {
        pct(self.chessqa_tactics_raw_llm_correct, self.chessqa_tactics_total)
    }

    pub fn engine_tactics_pct(&self) -> f32 {
        pct(self.chessqa_tactics_engine_correct, self.chessqa_tactics_total)
    }

    pub fn lichess_first_pass_pct(&self) -> f32 {
        pct(self.lichess_first_pass_verified, self.lichess_total)
    }

    pub fn lichess_zero_hallucination_pct(&self) -> f32 {
        pct(self.lichess_zero_hallucination, self.lichess_total)
    }

    pub fn lichess_motif_recall_pct(&self) -> f32 {
        pct(self.lichess_motif_hits, self.lichess_motif_checked)
    }

    pub fn summary_lines(&self) -> Vec<String> {
        vec![
            format!(
                "ChessQA Semantic (n={}): Grounded {:.0}% ({}/{}) vs Raw LLM {:.0}% ({}/{})",
                self.chessqa_semantic_total,
                self.grounded_semantic_pct(),
                self.chessqa_semantic_grounded_correct,
                self.chessqa_semantic_total,
                self.raw_semantic_pct(),
                self.chessqa_semantic_raw_correct,
                self.chessqa_semantic_total,
            ),
            format!(
                "ChessQA Short Tactics (n={}): Engine Top-1 {:.0}% ({}/{}) vs Raw LLM {:.0}% ({}/{})",
                self.chessqa_tactics_total,
                self.engine_tactics_pct(),
                self.chessqa_tactics_engine_correct,
                self.chessqa_tactics_total,
                self.raw_tactics_pct(),
                self.chessqa_tactics_raw_llm_correct,
                self.chessqa_tactics_total,
            ),
            format!(
                "Lichess Puzzles (n={}): Zero-Hallucination {:.0}% ({}/{}), 1st-Pass {:.0}%, Motif Recall {:.0}% ({}/{}), Mean {} ms",
                self.lichess_total,
                self.lichess_zero_hallucination_pct(),
                self.lichess_zero_hallucination,
                self.lichess_total,
                self.lichess_first_pass_pct(),
                self.lichess_motif_recall_pct(),
                self.lichess_motif_hits,
                self.lichess_motif_checked,
                self.mean_commentary_ms,
            ),
        ]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SftExportStats {
    pub out_dir: PathBuf,
    pub train_rows: usize,
    pub valid_rows: usize,
    pub lichess_used: usize,
    pub chessqa_used: usize,
}

fn pct(num: usize, den: usize) -> f32 {
    if den == 0 {
        0.0
    } else {
        (num as f32 * 100.0) / den as f32
    }
}

fn workspace_data_root() -> PathBuf {
    if Path::new("crates").is_dir() && Path::new("Cargo.toml").is_file() {
        return PathBuf::from("data");
    }
    if Path::new("../../crates").is_dir() && Path::new("../../Cargo.toml").is_file() {
        return PathBuf::from("../../data");
    }
    PathBuf::from("data")
}

fn data_cache_dir() -> PathBuf {
    workspace_data_root().join("benchmarks")
}

pub fn default_sft_dir() -> PathBuf {
    workspace_data_root().join("sft")
}

pub fn load_latest_benchmark_report() -> Option<BenchmarkReport> {
    let path = data_cache_dir().join("latest_report.json");
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn load_latest_benchmark_autopsy() -> Option<BenchmarkAutopsy> {
    let path = data_cache_dir().join("latest_autopsy.json");
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn build_http_client() -> Result<Client, CommentaryError> {
    let mut builder = Client::builder()
        .http1_only()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(45));

    if let Some(ca_path) = std::env::var_os("SSL_CERT_FILE")
        && let Ok(pem) = fs::read(ca_path)
        && let Ok(certs) = reqwest::Certificate::from_pem_bundle(&pem)
    {
        for cert in certs {
            builder = builder.add_root_certificate(cert);
        }
    }

    builder
        .build()
        .map_err(|e| CommentaryError::Http(e.to_string()))
}

#[derive(Deserialize)]
struct HfRowsResponse {
    rows: Vec<HfRowEntry>,
}

#[derive(Deserialize)]
struct HfRowEntry {
    row: serde_json::Value,
}

fn fetch_hf_rows(
    dataset: &str,
    config: &str,
    offset: usize,
    length: usize,
) -> Result<Vec<serde_json::Value>, CommentaryError> {
    let url = format!(
        "https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split=train&offset={offset}&length={length}"
    );
    let client = build_http_client()?;
    let resp = client
        .get(&url)
        .send()
        .map_err(|e| CommentaryError::Http(e.to_string()))?;
    if !resp.status().is_success() {
        return Err(CommentaryError::Http(format!(
            "HTTP {} fetching {dataset}/{config}",
            resp.status()
        )));
    }
    let raw = resp
        .text()
        .map_err(|e| CommentaryError::Http(e.to_string()))?;
    let parsed: HfRowsResponse = serde_json::from_str(&raw)
        .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
    Ok(parsed.rows.into_iter().map(|r| r.row).collect())
}

fn fetch_hf_rows_paginated(
    dataset: &str,
    config: &str,
    start_offset: usize,
    total_count: usize,
) -> Result<Vec<serde_json::Value>, CommentaryError> {
    let mut all = Vec::with_capacity(total_count);
    let mut offset = start_offset;
    let mut remaining = total_count;
    while remaining > 0 {
        let chunk_len = remaining.min(100);
        let chunk = fetch_hf_rows(dataset, config, offset, chunk_len)?;
        if chunk.is_empty() {
            break;
        }
        let got = chunk.len();
        all.extend(chunk);
        offset += got;
        remaining = remaining.saturating_sub(got);
        if got < chunk_len {
            break;
        }
    }
    Ok(all)
}

fn parse_chessqa_semantic_rows(rows: Vec<serde_json::Value>) -> Vec<ChessQaSemanticItem> {
    let mut items = Vec::with_capacity(rows.len());
    for row in rows {
        let fen = row["input"].as_str().unwrap_or_default().to_string();
        let question = row["question"].as_str().unwrap_or_default().to_string();
        let correct_answer = row["correct_answer"]
            .as_str()
            .unwrap_or_default()
            .trim()
            .to_string();
        let task_id = row["task_id"].as_str().unwrap_or_default().to_string();
        let played_uci = extract_played_uci_from_question(&question);
        if !fen.is_empty() && !correct_answer.is_empty() {
            items.push(ChessQaSemanticItem {
                task_id,
                fen,
                question,
                played_uci,
                correct_answer,
            });
        }
    }
    items
}

fn parse_lichess_puzzle_rows(rows: Vec<serde_json::Value>) -> Vec<LichessPuzzleItem> {
    let mut items = Vec::with_capacity(rows.len());
    for row in rows {
        let puzzle_id = row["PuzzleId"].as_str().unwrap_or_default().to_string();
        let fen = row["FEN"].as_str().unwrap_or_default().to_string();
        let moves: Vec<String> = row["Moves"]
            .as_str()
            .unwrap_or_default()
            .split_whitespace()
            .map(str::to_string)
            .collect();
        let rating = row["Rating"].as_u64().unwrap_or(1500) as u32;
        let themes: Vec<String> = row["Themes"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        if !fen.is_empty() && moves.len() >= 2 {
            items.push(LichessPuzzleItem {
                puzzle_id,
                fen,
                moves,
                rating,
                themes,
            });
        }
    }
    items
}
fn load_cached<T: for<'de> Deserialize<'de>>(path: &Path, min_len: usize) -> Option<Vec<T>> {
    let raw = fs::read_to_string(path).ok()?;
    let vec: Vec<T> = serde_json::from_str(&raw).ok()?;
    (vec.len() >= min_len).then_some(vec)
}

fn save_cached<T: Serialize>(path: &Path, items: &[T]) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(items) {
        let _ = fs::write(path, json);
    }
}

pub fn extract_played_uci_from_question(question: &str) -> Option<String> {
    let marker = "A player makes the move:";
    let after = question.split(marker).nth(1)?;
    let tok = after.split_whitespace().next()?;
    let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    (!clean.is_empty()).then(|| clean.to_string())
}

pub fn fetch_chessqa_semantic_slice(
    offset: usize,
    limit: usize,
    cache_name: &str,
) -> Result<Vec<ChessQaSemanticItem>, CommentaryError> {
    let cache_path = data_cache_dir().join(cache_name);
    if let Some(cached) = load_cached::<ChessQaSemanticItem>(&cache_path, limit) {
        return Ok(cached.into_iter().take(limit).collect());
    }
    let rows = fetch_hf_rows_paginated("wieeii/ChessQA-Benchmark", "semantic", offset, limit)?;
    let items = parse_chessqa_semantic_rows(rows);
    save_cached(&cache_path, &items);
    Ok(items)
}

pub fn fetch_chessqa_semantic(limit: usize) -> Result<Vec<ChessQaSemanticItem>, CommentaryError> {
    fetch_chessqa_semantic_slice(0, limit.min(100), "chessqa_semantic.json")
}

pub fn fetch_chessqa_tactics(limit: usize) -> Result<Vec<ChessQaTacticItem>, CommentaryError> {
    let cache_path = data_cache_dir().join("chessqa_tactics.json");
    if let Some(cached) = load_cached::<ChessQaTacticItem>(&cache_path, limit) {
        return Ok(cached.into_iter().take(limit).collect());
    }

    let rows = fetch_hf_rows("wieeii/ChessQA-Benchmark", "short_tactics", 0, limit.min(100))?;
    let mut items = Vec::with_capacity(rows.len());
    for row in rows {
        let fen = row["input"].as_str().unwrap_or_default().to_string();
        let question = row["question"].as_str().unwrap_or_default().to_string();
        let correct_uci = row["correct_answer"]
            .as_str()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let task_id = row["task_id"].as_str().unwrap_or_default().to_string();
        if !fen.is_empty() && !correct_uci.is_empty() {
            items.push(ChessQaTacticItem {
                task_id,
                fen,
                question,
                correct_uci,
            });
        }
    }
    save_cached(&cache_path, &items);
    Ok(items)
}

pub fn fetch_lichess_puzzles_slice(
    offset: usize,
    limit: usize,
    cache_name: &str,
) -> Result<Vec<LichessPuzzleItem>, CommentaryError> {
    let cache_path = data_cache_dir().join(cache_name);
    if let Some(cached) = load_cached::<LichessPuzzleItem>(&cache_path, limit) {
        return Ok(cached.into_iter().take(limit).collect());
    }
    let rows = fetch_hf_rows_paginated("Lichess/chess-puzzles", "default", offset, limit)?;
    let items = parse_lichess_puzzle_rows(rows);
    save_cached(&cache_path, &items);
    Ok(items)
}

pub fn fetch_lichess_puzzles(limit: usize) -> Result<Vec<LichessPuzzleItem>, CommentaryError> {
    fetch_lichess_puzzles_slice(0, limit.min(100), "lichess_puzzles.json")
}

fn format_mc_question(question: &str) -> String {
    let head = question
        .split("Analyze step by step")
        .next()
        .unwrap_or(question)
        .split("Finish with")
        .next()
        .unwrap_or(question)
        .replace("CONTEXT_PLACEHOLDER", "")
        .replace("FORMAT_EXAMPLE_PLACEHOLDER", "C");
    format!(
        "{}\n\nPick the single best option (A, B, C, or D). Give a brief 1-sentence reason and end with:\nFINAL ANSWER: X",
        head.trim()
    )
}

fn format_tactics_question(question: &str) -> String {
    let head = question
        .split("Analyze step by step")
        .next()
        .unwrap_or(question)
        .split("Finish with")
        .next()
        .unwrap_or(question)
        .replace("CONTEXT_PLACEHOLDER", "")
        .replace("FORMAT_EXAMPLE_PLACEHOLDER", "e2e4");
    format!(
        "{}\n\nGive the best move in UCI notation (e.g. e2e4) in 1 short sentence and end with:\nFINAL ANSWER: <uci>",
        head.trim()
    )
}

fn parse_uci_answer(output: &str) -> Option<String> {
    let re_final = Regex::new(r"(?i)FINAL ANSWER:\s*([a-h][1-8][a-h][1-8][qrbn]?)").expect("valid uci regex");
    if let Some(c) = re_final.captures(output) {
        return Some(c[1].to_ascii_lowercase());
    }
    let re_any = Regex::new(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b").expect("valid any uci");
    re_any
        .captures_iter(output)
        .last()
        .map(|c| c[1].to_ascii_lowercase())
}

fn parse_semantic_options(question: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let re = Regex::new(r"(?m)^([A-D])\.\s*(.+)$").expect("valid option regex");
    for cap in re.captures_iter(question) {
        out.push((cap[1].to_string(), cap[2].trim().to_string()));
    }
    out
}

#[derive(Clone, Debug, Default)]
pub struct OptionAudit {
    pub contradictions: Vec<String>,
    pub matches: Vec<String>,
}

impl OptionAudit {
    pub fn net_score(&self) -> i32 {
        (self.matches.len() as i32) * 2 - (self.contradictions.len() as i32) * 5
    }
}

fn flip_turn_position(pos: &Chess) -> Option<Chess> {
    let mut setup = pos.clone().into_setup(EnPassantMode::Legal);
    setup.turn = !setup.turn;
    setup.ep_square = None;
    Chess::from_setup(setup, CastlingMode::Standard).ok()
}

fn parse_color_opt(s: &str) -> Option<Color> {
    match s.to_ascii_lowercase().as_str() {
        "white" => Some(Color::White),
        "black" => Some(Color::Black),
        _ => None,
    }
}

fn parse_role_opt(s: &str) -> Option<Role> {
    match s.to_ascii_lowercase().as_str() {
        "king" => Some(Role::King),
        "queen" => Some(Role::Queen),
        "rook" => Some(Role::Rook),
        "bishop" => Some(Role::Bishop),
        "knight" => Some(Role::Knight),
        "pawn" => Some(Role::Pawn),
        _ => None,
    }
}

fn role_word_opt(role: Role) -> &'static str {
    match role {
        Role::King => "king",
        Role::Queen => "queen",
        Role::Rook => "rook",
        Role::Bishop => "bishop",
        Role::Knight => "knight",
        Role::Pawn => "pawn",
    }
}

fn move_num_san_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\b(\d{1,2})(?:\.{1,4}\s*|\)\s*|\s+)(O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8]|[a-h][1-8])\b",
        )
        .expect("valid move-num SAN regex")
    })
}

fn forward_piece_loc_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:(white|black)(?:'s|’s)?\s+)?(king|queen|rook|bishop|knight|pawn)\s+(?:is\s+(?:placed\s+|located\s+|standing\s+)?)?(?:on|at)\s+([a-h][1-8])\b",
        )
        .expect("valid forward piece-loc regex")
    })
}

fn reverse_piece_loc_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b([a-h][1-8])[\s-]+(king|queen|rook|bishop|knight|pawn)\b")
            .expect("valid reverse piece-loc regex")
    })
}

fn explicit_san_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\b(O-O-O[+#]?|O-O[+#]?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?)",
        )
        .expect("valid explicit SAN regex")
    })
}

fn preceding_move_number(text: &str, byte_idx: usize) -> Option<u32> {
    let prefix = &text[..byte_idx];
    let re = Regex::new(r"\b(\d{1,2})(?:\.{1,4}\s*|\s+)$").ok()?;
    re.captures(prefix).and_then(|c| c[1].parse::<u32>().ok())
}

/// Pure neuro-symbolic board & engine fact-check for a candidate ChessQA multiple-choice option.
/// Flags impossible piece locations, wrong move numbers, illegal moves, phase/queenless
/// mismatches, and reversed evaluation polarity, while scoring concrete board alignment.
pub fn audit_semantic_option(
    opt_text: &str,
    pos_before: &Chess,
    pos_after: &Chess,
    sheet: &PositionFactSheet,
) -> OptionAudit {
    let mut audit = OptionAudit::default();
    let lower = opt_text.to_ascii_lowercase();
    let actual_move = sheet.fullmove_number.max(1);

    // 1. Move-number consistency
    for cap in move_num_san_regex().captures_iter(opt_text) {
        if let Ok(cited) = cap[1].parse::<u32>() {
            let diff = cited.abs_diff(actual_move);
            if diff >= 4 {
                audit.contradictions.push(format!(
                    "cites move {cited} ('{}'), but current move is {actual_move}",
                    cap.get(0).map(|m| m.as_str()).unwrap_or("")
                ));
            } else if diff <= 2 {
                audit
                    .matches
                    .push(format!("matches move number (~{actual_move})"));
            }
        }
    }

    // 2. Board piece-location checks (forward excluding 'from', plus reverse '<sq> <role>')
    let check_piece_at = |owner: Option<Color>, role: Role, sq: Square| -> bool {
        [pos_before, pos_after].iter().any(|pos| {
            pos.board().piece_at(sq).is_some_and(|p| {
                p.role == role && owner.is_none_or(|wanted| p.color == wanted)
            })
        })
    };

    for cap in forward_piece_loc_regex().captures_iter(opt_text) {
        let owner = cap.get(1).and_then(|m| parse_color_opt(m.as_str()));
        let Some(role) = parse_role_opt(&cap[2]) else {
            continue;
        };
        let Ok(sq) = cap[3].to_ascii_lowercase().parse::<Square>() else {
            continue;
        };
        let label = cap.get(0).map(|m| m.as_str()).unwrap_or("");
        if check_piece_at(owner, role, sq) {
            audit.matches.push(format!("verified '{label}'"));
        } else {
            audit
                .contradictions
                .push(format!("claims '{label}', absent from board"));
        }
    }

    for cap in reverse_piece_loc_regex().captures_iter(opt_text) {
        let Ok(sq) = cap[1].to_ascii_lowercase().parse::<Square>() else {
            continue;
        };
        let Some(role) = parse_role_opt(&cap[2]) else {
            continue;
        };
        let label = cap.get(0).map(|m| m.as_str()).unwrap_or("");
        if check_piece_at(None, role, sq) {
            audit.matches.push(format!("verified '{label}'"));
        } else {
            audit
                .contradictions
                .push(format!("claims '{label}', absent from board"));
        }
    }

    // 3. Explicit SAN move legality (allowing before, after, sequential chains, or immediate free-tempo threats)
    let mut seq_positions: Vec<Chess> = vec![pos_before.clone(), pos_after.clone()];
    if let Some(flipped_before) = flip_turn_position(pos_before) {
        seq_positions.push(flipped_before);
    }
    if let Some(flipped_after) = flip_turn_position(pos_after) {
        seq_positions.push(flipped_after);
    }
    if let Ok(best_uci) = sheet.best_move_uci.parse::<UciMove>()
        && let Ok(mv) = best_uci.to_move(pos_before)
    {
        let mut p = pos_before.clone();
        p.play_unchecked(&mv);
        seq_positions.push(p);
    }

    let played_norm = sheet.played_move_san.trim_end_matches(['+', '#']);
    let best_norm = sheet.best_move_san.trim_end_matches(['+', '#']);
    for cap in explicit_san_regex().captures_iter(opt_text) {
        let m = cap.get(1).expect("capture 1");
        if let Some(next_ch) = opt_text[m.end()..].chars().next()
            && (next_ch.is_alphanumeric() || next_ch == '+' || next_ch == '#')
        {
            continue;
        }
        // Skip historical move citations strictly before current fullmove.
        if let Some(cited_num) = preceding_move_number(opt_text, m.start())
            && cited_num + 1 < actual_move
        {
            continue;
        }
        let tok = m.as_str();
        let clean = tok.trim_end_matches(['+', '#']);
        let Ok(san) = clean.parse::<San>() else {
            continue;
        };

        let mut next_positions = Vec::new();
        for cur in &seq_positions {
            if let Ok(mv) = san.to_move(cur) {
                let mut nxt = cur.clone();
                nxt.play_unchecked(&mv);
                next_positions.push(nxt);
            }
        }
        if next_positions.is_empty() {
            audit
                .contradictions
                .push(format!("cites illegal/impossible move '{tok}'"));
        } else {
            if clean == played_norm || clean == best_norm {
                audit.matches.push(format!("cites key move '{tok}'"));
            } else {
                audit.matches.push(format!("legal move '{tok}'"));
            }
            for np in next_positions {
                if seq_positions.len() < 24 {
                    seq_positions.push(np);
                }
            }
        }
    }

    // 4. Played-move / piece / square / flank / phase alignment
    let moved_role_word = pos_before
        .board()
        .role_at(sheet.played_from.inner())
        .map(role_word_opt);
    if lower.contains(&sheet.played_move_san.to_ascii_lowercase())
        && !audit.matches.iter().any(|m| m.contains(&sheet.played_move_san))
    {
        audit
            .matches
            .push(format!("mentions played move {}", sheet.played_move_san));
    }
    let to_str = sheet.played_to.to_string();
    let from_str = sheet.played_from.to_string();
    if lower.contains(&to_str) {
        audit.matches.push(format!("references target {to_str}"));
    } else if lower.contains(&from_str) {
        audit.matches.push(format!("references origin {from_str}"));
    }
    if let Some(role_w) = moved_role_word {
        let word_re = Regex::new(&format!(r"\b{role_w}\b")).expect("valid role regex");
        if word_re.is_match(&lower) {
            audit.matches.push(format!("mentions moved piece ({role_w})"));
        }
    }
    if let Some(file_ch) = to_str.chars().next() {
        let on_kingside = matches!(file_ch, 'f' | 'g' | 'h');
        let on_queenside = matches!(file_ch, 'a' | 'b' | 'c');
        let mentions_kingside = lower.contains("kingside")
            || lower.contains("king side")
            || lower.contains("king-side")
            || lower.contains("k-side")
            || lower.contains("king's wing");
        let mentions_queenside = lower.contains("queenside")
            || lower.contains("queen side")
            || lower.contains("queen-side")
            || lower.contains("q-side")
            || lower.contains("queen's wing");
        if (on_kingside && mentions_kingside) || (on_queenside && mentions_queenside) {
            audit.matches.push("matches active flank".to_string());
        }
    }

    // Queenless, missing minor/major piece, quiet move sacrifice, and wrong-side opening verb checks
    let lower_norm = lower.replace('’', "'");
    let mover_side = pos_before.turn();
    let queen_count =
        (pos_before.board().by_role(Role::Queen) | pos_after.board().by_role(Role::Queen)).count();
    let cleaned_for_queen = lower_norm
        .replace("to queen", "")
        .replace("queen a ", "")
        .replace("queen the ", "")
        .replace("queen side", "")
        .replace("queen-side", "")
        .replace("queen's side", "")
        .replace("queen's wing", "")
        .replace("queen's flank", "")
        .replace("queen's rook", "")
        .replace("queen's knight", "")
        .replace("queen's bishop", "")
        .replace("queen's pawn", "");
    let queen_piece_re = Regex::new(r"\bqueens?\b").expect("valid queen regex");
    if queen_count == 0 && queen_piece_re.is_match(&cleaned_for_queen) {
        audit
            .contradictions
            .push("discusses a queen in a queenless position".to_string());
    }

    for (role, word) in [
        (Role::Knight, "knight"),
        (Role::Bishop, "bishop"),
        (Role::Rook, "rook"),
    ] {
        let total_cnt =
            (pos_before.board().by_role(role) | pos_after.board().by_role(role)).count();
        let white_cnt = ((pos_before.board().by_role(role)
            & pos_before.board().by_color(Color::White))
            | (pos_after.board().by_role(role) & pos_after.board().by_color(Color::White)))
        .count();
        let black_cnt = ((pos_before.board().by_role(role)
            & pos_before.board().by_color(Color::Black))
            | (pos_after.board().by_role(role) & pos_after.board().by_color(Color::Black)))
        .count();
        let any_re = Regex::new(&format!(r"\b{word}s?\b")).expect("valid piece word regex");
        if total_cnt == 0 && any_re.is_match(&lower_norm) {
            audit
                .contradictions
                .push(format!("discusses a {word}, but none remain on the board"));
            continue;
        }
        let mentions_white = lower_norm.contains(&format!("white {word}"))
            || lower_norm.contains(&format!("white's {word}"))
            || (mover_side == Color::Black && lower_norm.contains(&format!("enemy {word}")));
        if white_cnt == 0 && mentions_white {
            audit
                .contradictions
                .push(format!("discusses White's {word}, but White has none"));
        }
        let mentions_black = lower_norm.contains(&format!("black {word}"))
            || lower_norm.contains(&format!("black's {word}"))
            || (mover_side == Color::White && lower_norm.contains(&format!("enemy {word}")));
        if black_cnt == 0 && mentions_black {
            audit
                .contradictions
                .push(format!("discusses Black's {word}, but Black has none"));
        }
    }

    let moved_role_before = pos_before.board().role_at(sheet.played_from.inner());
    if !sheet.move_character.contains("sacrifice")
        && sheet.played_captured_role.is_none()
        && matches!(moved_role_before, Some(Role::Pawn | Role::King))
        && let Some(idx) = lower_norm.find("exchange sacrifice")
    {
        let win_start = idx.saturating_sub(30);
        if !lower_norm[win_start..idx].contains("if ") {
            audit
                .contradictions
                .push("claims an exchange sacrifice on a quiet pawn/king move".to_string());
        }
    }

    let head: String = lower_norm.chars().take(80).collect();
    if !(head.contains("if ")
        || head.contains("after ")
        || head.contains("instead")
        || head.contains("before ")
        || head.contains("would ")
        || head.contains("could "))
    {
        let opp_word = if mover_side == Color::White {
            "black"
        } else {
            "white"
        };
        let opp_action_re = Regex::new(&format!(
            r"\b{opp_word}\s+(?:decides to|goes for|chooses to|prefers|relocates|retreats)\b"
        ))
        .expect("valid opp action regex");
        if opp_action_re.is_match(&head) {
            audit.contradictions.push(format!(
                "attributes the move to {}, but {} played {}",
                if mover_side == Color::White { "Black" } else { "White" },
                sheet.side_to_move,
                sheet.played_move_san
            ));
        }
    }

    if lower_norm.contains("bishop pair") || lower_norm.contains("pair of bishops") {
        let count_bishops = |pos: &Chess, color: Color| -> usize {
            (pos.board().by_role(Role::Bishop) & pos.board().by_color(color)).count()
        };
        let w_bishops =
            count_bishops(pos_before, Color::White).max(count_bishops(pos_after, Color::White));
        let b_bishops =
            count_bishops(pos_before, Color::Black).max(count_bishops(pos_after, Color::Black));
        if w_bishops < 2 && b_bishops < 2 {
            audit.contradictions.push(
                "discusses the bishop pair, but neither side has two bishops".to_string(),
            );
        }
    }

    if lower_norm.contains("opposite-colored bishops")
        || lower_norm.contains("opposite colored bishops")
        || lower_norm.contains("opposite-coloured bishops")
        || lower_norm.contains("opposite coloured bishops")
    {
        let has_opp_bishops = [pos_before, pos_after].iter().any(|pos| {
            let wb = pos.board().by_role(Role::Bishop) & pos.board().by_color(Color::White);
            let bb = pos.board().by_role(Role::Bishop) & pos.board().by_color(Color::Black);
            wb.into_iter().any(|wsq| {
                let wc = (wsq.file() as u8 + wsq.rank() as u8) % 2;
                bb.into_iter()
                    .any(|bsq| (bsq.file() as u8 + bsq.rank() as u8) % 2 != wc)
            })
        });
        if !has_opp_bishops {
            audit.contradictions.push(
                "discusses opposite-colored bishops, which do not exist on the board".to_string(),
            );
        }
    }

    if let Some(idx) = lower_norm.find("passed pawn") {
        let win_start = idx.saturating_sub(32);
        let prefix = &lower_norm[win_start..idx];
        let hypothetical = prefix.contains("create")
            || prefix.contains("get ")
            || prefix.contains("obtain")
            || prefix.contains("avoid")
            || prefix.contains("if ")
            || prefix.contains("would ")
            || prefix.contains("will ")
            || prefix.contains("can ");
        let has_passed = sheet
            .motifs_after
            .iter()
            .any(|m| m.kind == MotifKind::PassedPawn)
            || chess_core::extract_concepts(pos_before)
                .motifs
                .iter()
                .any(|m| m.kind == MotifKind::PassedPawn);
        if has_passed {
            audit.matches.push("matches passed pawn".to_string());
        } else if !hypothetical {
            audit.contradictions.push(
                "discusses a passed pawn, but neither side has a passed pawn".to_string(),
            );
        }
    }

    if sheet.game_phase != "Endgame"
        && (queen_count >= 2 || (sheet.game_phase == "Opening" && actual_move <= 10))
        && ["in this ending", "in the endgame", "this endgame", "this ending"]
            .iter()
            .any(|pat| {
                lower_norm.find(pat).is_some_and(|idx| {
                    let prefix = &lower_norm[idx.saturating_sub(18)..idx];
                    !prefix.contains("into ")
                        && !prefix.contains("leads to ")
                        && !prefix.contains("reaches ")
                        && !prefix.contains("towards ")
                })
            })
    {
        audit.contradictions.push(format!(
            "calls move {actual_move} an endgame (phase is {})",
            sheet.game_phase
        ));
    } else if sheet.game_phase == "Endgame"
        && (lower.contains("ending") || lower.contains("endgame"))
    {
        audit.matches.push("matches endgame phase".to_string());
    }

    // 5. Eval polarity & forced-mate magnitude contradiction
    let eval_cp = sheet.eval_after.to_white_cp_clamped();
    if eval_cp <= -250
        && (lower.contains("white is winning")
            || lower.contains("winning for white")
            || lower.contains("black is lost")
            || lower.contains("black already could resign")
            || lower.contains("black could resign"))
    {
        audit.contradictions.push(format!(
            "claims White is winning, contradicting '{}'",
            sheet.eval_verdict
        ));
    } else if eval_cp >= 250
        && (lower.contains("black is winning")
            || lower.contains("winning for black")
            || lower.contains("white is lost")
            || lower.contains("white already could resign")
            || lower.contains("white could resign"))
    {
        audit.contradictions.push(format!(
            "claims Black is winning, contradicting '{}'",
            sheet.eval_verdict
        ));
    }
    if matches!(sheet.eval_after, EvalScore::Mate(_)) {
        if lower.contains("a pawn up")
            || lower.contains("slight advantage")
            || lower.contains("roughly equal")
        {
            audit.contradictions.push(format!(
                "understates forced mate ('{}')",
                sheet.eval_verdict
            ));
        }
        if lower.contains("mated")
            || lower.contains("checkmate")
            || lower.contains("resign")
        {
            audit.matches.push("matches forced-mate verdict".to_string());
        }
    }

    audit
}

fn format_single_option_audit(audit: &OptionAudit) -> String {
    if audit.contradictions.is_empty() {
        if audit.matches.is_empty() {
            "[BOARD-CLEAN] 0 contradictions".to_string()
        } else {
            format!(
                "[BOARD-CLEAN] 0 contradictions; matches: {}",
                audit.matches.join(", ")
            )
        }
    } else {
        format!(
            "[CONTRADICTED: {} contradiction(s): {}]",
            audit.contradictions.len(),
            audit.contradictions.join("; ")
        )
    }
}

fn format_option_audits_for_prompt(
    opts: &[(String, String)],
    pos_before: &Chess,
    pos_after: &Chess,
    sheet: &PositionFactSheet,
) -> (String, String) {
    let mut prompt_lines = Vec::new();
    let mut summary_parts = Vec::new();
    for (letter, txt) in opts {
        let audit = audit_semantic_option(txt, pos_before, pos_after, sheet);
        let status = format_single_option_audit(&audit);
        prompt_lines.push(format!("- Option {letter}: {status}"));
        summary_parts.push(format!(
            "{}:-{} +{}",
            letter,
            audit.contradictions.len(),
            audit.matches.len()
        ));
    }
    (prompt_lines.join("\n"), summary_parts.join(" | "))
}

pub type LabeledMcOptions = Vec<(String, String)>;

pub fn build_rotated_mc_prompt(
    q_mc: &str,
    opts: &[(String, String)],
    shift: usize,
) -> (String, LabeledMcOptions, LabeledMcOptions) {
    let n = opts.len();
    if n < 2 {
        let identity = opts
            .iter()
            .map(|(l, _)| (l.clone(), l.clone()))
            .collect();
        return (q_mc.to_string(), opts.to_vec(), identity);
    }
    let eff_shift = shift % n;
    let mut rotated_opts = Vec::with_capacity(n);
    let mut rot_to_orig = Vec::with_capacity(n);
    for new_idx in 0..n {
        let orig_idx = (new_idx + eff_shift) % n;
        let new_letter = opts[new_idx].0.clone();
        let (orig_letter, orig_text) = &opts[orig_idx];
        rotated_opts.push((new_letter.clone(), orig_text.clone()));
        rot_to_orig.push((new_letter, orig_letter.clone()));
    }

    if let Some(opts_start) = q_mc.find("Options:\n")
        && let Some(footer_rel) = q_mc[opts_start..].find("\n\nPick the single best option")
    {
        let prefix = &q_mc[..opts_start + "Options:\n".len()];
        let footer = &q_mc[opts_start + footer_rel..];
        let mut rebuilt = String::with_capacity(q_mc.len());
        rebuilt.push_str(prefix);
        for (idx, (letter, txt)) in rotated_opts.iter().enumerate() {
            if idx > 0 {
                rebuilt.push('\n');
            }
            rebuilt.push_str(&format!("{letter}. {txt}"));
        }
        rebuilt.push_str(footer);
        return (rebuilt, rotated_opts, rot_to_orig);
    }

    let identity = opts
        .iter()
        .map(|(l, _)| (l.clone(), l.clone()))
        .collect();
    (q_mc.to_string(), opts.to_vec(), identity)
}

fn format_semantic_engine_lines(sheet: &PositionFactSheet) -> String {
    let mut parts = Vec::new();
    if !sheet.best_pv_formatted.is_empty() {
        parts.push(format!("PV1: {}", sheet.best_pv_formatted));
    }
    if let Some(pv2) = sheet.principal_variations.get(1)
        && !pv2.san_moves.is_empty()
    {
        let line: String = pv2
            .san_moves
            .iter()
            .take(4)
            .cloned()
            .collect::<Vec<_>>()
            .join(" ");
        parts.push(format!("PV2: {line} ({})", pv2.score.format_short()));
    }
    if parts.is_empty() {
        "none".to_string()
    } else {
        parts.join(" | ")
    }
}

fn format_semantic_positional_features(sheet: &PositionFactSheet) -> String {
    let feats: Vec<&str> = sheet
        .motifs_after
        .iter()
        .filter(|m| !m.kind.is_tactical() || matches!(m.kind, MotifKind::BackRankWeakness))
        .take(4)
        .map(|m| m.summary.as_str())
        .collect();
    if feats.is_empty() {
        "none noted".to_string()
    } else {
        feats.join("; ")
    }
}

fn build_semantic_grounded_messages(
    q_mc: &str,
    sheet: &PositionFactSheet,
    summary: &str,
    audit_lines: &str,
) -> Vec<ChatMessage> {
    let engine_lines = format_semantic_engine_lines(sheet);
    let pos_features = format_semantic_positional_features(sheet);
    let grounded_prompt = format!(
        "Verified Engine & Concept Ground Truth (trust this completely over guessing from FEN):\n\
         - Move {}: {} ({})\n\
         - Phase: {}\n\
         - Causal summary: {summary}\n\
         - Evaluation verdict: {}\n\
         - Material: {}\n\
         - Top engine lines: {engine_lines}\n\
         - Positional features: {pos_features}\n\
         - Pieces after move: {}\n\n\
         Deterministic Board Fact-Check of Options (verified by shakmaty + Stockfish):\n\
         {audit_lines}\n\n\
         {q_mc}",
        sheet.fullmove_number.max(1),
        sheet.played_move_san,
        sheet.played_move_detail,
        sheet.game_phase,
        sheet.eval_verdict,
        sheet.material_summary,
        sheet.board_inventory_after,
    );
    vec![
        ChatMessage {
            role: "system".into(),
            content: "Use the Verified Engine & Concept Ground Truth and the Deterministic Board Fact-Check to eliminate any [CONTRADICTED] option and select the [BOARD-CLEAN] option that best fits the true move, phase, positional features, and evaluation. End with 'FINAL ANSWER: X'.".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: grounded_prompt,
        },
    ]
}

pub fn build_semantic_pointwise_messages(
    sheet: &PositionFactSheet,
    summary: &str,
    opt_text: &str,
    audit_status: &str,
) -> Vec<ChatMessage> {
    let engine_lines = format_semantic_engine_lines(sheet);
    let pos_features = format_semantic_positional_features(sheet);
    let user_prompt = format!(
        "Verified Engine & Concept Ground Truth (trust this completely):\n\
         - Move {}: {} ({})\n\
         - Phase: {}\n\
         - Causal summary: {summary}\n\
         - Evaluation verdict: {}\n\
         - Material: {}\n\
         - Top engine lines: {engine_lines}\n\
         - Positional features: {pos_features}\n\
         - Pieces after move: {}\n\n\
         Candidate commentary for {}:\n\
         \"{opt_text}\"\n\n\
         Deterministic board check: {audit_status}\n\n\
         Does this candidate commentary accurately describe move {} in this exact position? End with 'Answer: Yes' or 'Answer: No'.",
        sheet.fullmove_number.max(1),
        sheet.played_move_san,
        sheet.played_move_detail,
        sheet.game_phase,
        sheet.eval_verdict,
        sheet.material_summary,
        sheet.board_inventory_after,
        sheet.played_move_san,
        sheet.played_move_san,
    );
    vec![
        ChatMessage {
            role: "system".into(),
            content: "You are a chess grandmaster verifying whether a candidate commentary accurately describes the played move in this exact position. Reply with 'Answer: Yes' or 'Answer: No'.".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: user_prompt,
        },
    ]
}

pub fn build_semantic_pairwise_messages(
    sheet: &PositionFactSheet,
    summary: &str,
    opt1_text: &str,
    audit1_status: &str,
    opt2_text: &str,
    audit2_status: &str,
) -> Vec<ChatMessage> {
    let engine_lines = format_semantic_engine_lines(sheet);
    let pos_features = format_semantic_positional_features(sheet);
    let user_prompt = format!(
        "Verified Engine & Concept Ground Truth (trust this completely):\n\
         - Move {}: {} ({})\n\
         - Phase: {}\n\
         - Causal summary: {summary}\n\
         - Evaluation verdict: {}\n\
         - Material: {}\n\
         - Top engine lines: {engine_lines}\n\
         - Positional features: {pos_features}\n\
         - Pieces after move: {}\n\n\
         Compare these two candidate commentaries for move {}:\n\
         Option 1: \"{opt1_text}\"\n\
         Board check 1: {audit1_status}\n\n\
         Option 2: \"{opt2_text}\"\n\
         Board check 2: {audit2_status}\n\n\
         Which option more accurately describes move {} in this exact position? End with 'BETTER: 1' or 'BETTER: 2'.",
        sheet.fullmove_number.max(1),
        sheet.played_move_san,
        sheet.played_move_detail,
        sheet.game_phase,
        sheet.eval_verdict,
        sheet.material_summary,
        sheet.board_inventory_after,
        sheet.played_move_san,
        sheet.played_move_san,
    );
    vec![
        ChatMessage {
            role: "system".into(),
            content: "You are a chess grandmaster comparing two candidate commentaries for a move. Pick the single option that better fits the exact position, move, and evaluation. Reply with 'BETTER: 1' or 'BETTER: 2'.".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: user_prompt,
        },
    ]
}

fn softmax4(logits: [f32; 4]) -> [f32; 4] {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = [0.0f32; 4];
    let mut sum = 0.0f32;
    for i in 0..4 {
        let e = (logits[i] - max_v).exp();
        exps[i] = e;
        sum += e;
    }
    if sum <= 0.0 {
        return [0.25; 4];
    }
    [exps[0] / sum, exps[1] / sum, exps[2] / sum, exps[3] / sum]
}

fn score_option_grounded(opt_text: &str, sheet: &PositionFactSheet, summary: &str) -> i32 {
    let mut score = 0i32;
    let opt_lower = opt_text.to_ascii_lowercase();
    let sum_lower = summary.to_ascii_lowercase();

    if verify_commentary(opt_text, sheet).passed {
        score += 3;
    } else {
        score -= 4;
    }

    if let (Ok(pb), Ok(pa)) = (parse_fen(&sheet.fen_before), parse_fen(&sheet.fen_after)) {
        score += audit_semantic_option(opt_text, &pb, &pa, sheet).net_score();
    }

    for word in sum_lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if word.len() >= 4 && opt_lower.contains(word) {
            score += 1;
        }
    }
    score
}

fn apply_uci_to_fen(fen: &str, uci_str: &str) -> Option<String> {
    let mut pos = parse_fen(fen).ok()?;
    let uci: UciMove = uci_str.parse().ok()?;
    let mv = uci.to_move(&pos).ok()?;
    pos.play_unchecked(&mv);
    Some(Fen::from_position(pos, EnPassantMode::Legal).to_string())
}

fn puzzle_matches_theme(sheet: &PositionFactSheet, themes: &[String]) -> Option<bool> {
    let tracked: Vec<&str> = themes
        .iter()
        .map(String::as_str)
        .filter(|t| {
            matches!(
                *t,
                "fork"
                    | "pin"
                    | "skewer"
                    | "hangingPiece"
                    | "discoveredAttack"
                    | "backRankMate"
                    | "sacrifice"
                    | "mate"
                    | "mateIn1"
                    | "mateIn2"
                    | "mateIn3"
            )
        })
        .collect();
    if tracked.is_empty() {
        return None;
    }

    let text_blob = format!(
        "{} {} {} {}",
        sheet.move_character,
        sheet.best_move_purpose.as_deref().unwrap_or(""),
        sheet.pv_tactical_setup.as_deref().unwrap_or(""),
        sheet.eval_verdict
    )
    .to_ascii_lowercase();

    let hit = tracked.iter().any(|t| match *t {
        "fork" => {
            sheet
                .motifs_after
                .iter()
                .chain(sheet.pv_motifs_after.iter())
                .any(|m| m.kind == MotifKind::Fork)
                || text_blob.contains("fork")
        }
        "pin" => {
            sheet
                .motifs_after
                .iter()
                .chain(sheet.pv_motifs_after.iter())
                .any(|m| m.kind == MotifKind::Pin)
                || text_blob.contains("pin")
        }
        "skewer" => {
            sheet
                .motifs_after
                .iter()
                .chain(sheet.pv_motifs_after.iter())
                .any(|m| m.kind == MotifKind::Skewer)
                || text_blob.contains("skewer")
        }
        "hangingPiece" => {
            sheet
                .motifs_after
                .iter()
                .chain(sheet.pv_motifs_after.iter())
                .any(|m| m.kind == MotifKind::HangingPiece)
                || sheet.played_captured_role.is_some()
                || text_blob.contains("attacking")
        }
        "discoveredAttack" => {
            sheet
                .motifs_after
                .iter()
                .chain(sheet.pv_motifs_after.iter())
                .any(|m| m.kind == MotifKind::DiscoveredAttack)
                || text_blob.contains("discovered")
        }
        "backRankMate" => {
            sheet
                .motifs_after
                .iter()
                .chain(sheet.pv_motifs_after.iter())
                .any(|m| m.kind == MotifKind::BackRankWeakness)
                || matches!(sheet.eval_best, EvalScore::Mate(_))
        }
        "sacrifice" => text_blob.contains("sacrifice") || sheet.played_captured_role.is_some(),
        "mate" | "mateIn1" | "mateIn2" | "mateIn3" => {
            matches!(sheet.eval_best, EvalScore::Mate(_))
                || matches!(sheet.eval_after, EvalScore::Mate(_))
                || text_blob.contains("checkmate")
        }
        _ => false,
    });
    Some(hit)
}

/// Runs the real open-dataset benchmark suite against `wieeii/ChessQA-Benchmark`
/// (`semantic` & `short_tactics`) and `Lichess/chess-puzzles`.
pub fn run_open_benchmark_suite(
    analyzer: &mut ChessAnalyzer,
    llm: Option<&EmbeddedLlm>,
    sample_n: usize,
    on_progress: &mut dyn FnMut(&str),
) -> Result<BenchmarkReport, CommentaryError> {
    let n = sample_n.clamp(3, 100);

    on_progress("Fetching ChessQA Semantic benchmark…");
    let semantic_items = fetch_chessqa_semantic(n)?;
    on_progress("Fetching ChessQA Short Tactics benchmark…");
    let tactic_items = fetch_chessqa_tactics(n)?;
    on_progress("Fetching Lichess Puzzles benchmark…");
    let lichess_items = fetch_lichess_puzzles(n)?;

    let mut semantic_raw_ok = 0usize;
    let mut semantic_grounded_ok = 0usize;
    let mut semantic_entries = Vec::with_capacity(semantic_items.len());

    for (idx, item) in semantic_items.iter().enumerate() {
        on_progress(&format!("ChessQA Semantic {}/{}…", idx + 1, semantic_items.len()));
        let q_mc = format_mc_question(&item.question);

        // 1. Raw LLM without Stockfish / CCC grounding (0-decode exact logit scoring).
        let mut raw_pred: Option<String> = None;
        let mut raw_probs: Option<Vec<f32>> = None;
        if let Some(model) = llm {
            let msgs = vec![
                ChatMessage {
                    role: "system".into(),
                    content: "Answer the chess multiple-choice question briefly. End with 'FINAL ANSWER: X' where X is A, B, C, or D.".into(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: q_mc.clone(),
                },
            ];
            if let Ok(probs) =
                model.score_choice_probs(&msgs, "FINAL ANSWER: ", &["A", "B", "C", "D"], &|| false)
            {
                raw_pred = argmax_choice_letter(&probs, &["A", "B", "C", "D"]);
                raw_probs = Some(probs);
                if raw_pred.as_deref() == Some(item.correct_answer.as_str()) {
                    semantic_raw_ok += 1;
                }
            }
        }

        // 2. Chess CommNet Grounded (Stockfish + PositionFactSheet + 4-way cyclic logit fusion).
        let mut grounded_pred: Option<String> = None;
        let mut played_san_log = String::new();
        let mut fullmove_log = 0u32;
        let mut eval_verdict_log = String::new();
        let mut option_audit_summary = String::new();

        if let Some(ref uci) = item.played_uci
            && let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&item.fen, uci)
        {
            played_san_log = sheet.played_move_san.clone();
            fullmove_log = sheet.fullmove_number;
            eval_verdict_log = sheet.eval_verdict.clone();
            let summary = build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);
            let (pred, audit_summary) =
                solve_semantic_item_grounded(&q_mc, &sheet, &summary, llm, raw_probs.as_deref());
            grounded_pred = pred;
            option_audit_summary = audit_summary;
            if grounded_pred.as_deref() == Some(item.correct_answer.as_str()) {
                semantic_grounded_ok += 1;
            }
        }
        semantic_entries.push(SemanticAutopsyEntry {
            task_id: item.task_id.clone(),
            played_san: played_san_log,
            fullmove_number: fullmove_log,
            eval_verdict: eval_verdict_log,
            correct_answer: item.correct_answer.clone(),
            raw_pred,
            grounded_pred,
            option_audit_summary,
        });
    }

    let mut tactics_raw_llm_ok = 0usize;
    let mut tactics_engine_ok = 0usize;
    for (idx, item) in tactic_items.iter().enumerate() {
        on_progress(&format!("ChessQA Short Tactics {}/{}…", idx + 1, tactic_items.len()));
        if let Ok(analysis) = analyzer.analyze_position(&item.fen, 1)
            && let Some(best) = analysis.best_pv()
            && let Some(top_uci) = best.uci_moves.first()
            && item
                .correct_uci
                .split(',')
                .any(|ans| ans.trim().eq_ignore_ascii_case(top_uci))
        {
            tactics_engine_ok += 1;
        }
        if let Some(model) = llm {
            let msgs = vec![
                ChatMessage {
                    role: "system".into(),
                    content: "Find the best chess move in UCI notation (e.g. e2e4). Reply concisely ending with 'FINAL ANSWER: <uci>'.".into(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: format_tactics_question(&item.question),
                },
            ];
            if let Ok(ans) = model.complete_cancellable(&msgs, &|| false)
                && let Some(uci_pred) = parse_uci_answer(&ans)
                && item
                    .correct_uci
                    .split(',')
                    .any(|ans| ans.trim().eq_ignore_ascii_case(&uci_pred))
            {
                tactics_raw_llm_ok += 1;
            }
        }
    }

    let mut lichess_eval_count = 0usize;
    let mut lichess_first_pass = 0usize;
    let mut lichess_zero_hallucination = 0usize;
    let mut lichess_motif_checked = 0usize;
    let mut lichess_motif_hits = 0usize;
    let mut total_latency_ms = 0u64;
    let mut rejection_histogram: BTreeMap<String, usize> = BTreeMap::new();
    let mut lichess_entries = Vec::with_capacity(lichess_items.len());

    for (idx, item) in lichess_items.iter().enumerate() {
        on_progress(&format!("Lichess Puzzles ACT-Eval {}/{}…", idx + 1, lichess_items.len()));
        let Some(fen_puzzle) = apply_uci_to_fen(&item.fen, &item.moves[0]) else {
            continue;
        };
        let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&fen_puzzle, &item.moves[1])
        else {
            continue;
        };
        lichess_eval_count += 1;

        if let Some(hit) = puzzle_matches_theme(&sheet, &item.themes) {
            lichess_motif_checked += 1;
            if hit {
                lichess_motif_hits += 1;
            }
        }

        let verified_draft =
            build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);

        let t0 = Instant::now();
        let res = if let Some(model) = llm {
            generate_verified_commentary(model, &sheet, CoachingLevel::Club1500, None, None, &mut |_| {})
        } else {
            let coach = OfflineGroundedCoach {
                sheet: &sheet,
                level: CoachingLevel::Club1500,
                question: None,
                hypothetical_sheet: None,
            };
            generate_verified_commentary(&coach, &sheet, CoachingLevel::Club1500, None, None, &mut |_| {})
        };
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        total_latency_ms += elapsed_ms;

        if let Ok(r) = res {
            if matches!(r.status, VerificationStatus::Verified) {
                lichess_first_pass += 1;
            }
            if verify_commentary(&r.text, &sheet).passed {
                lichess_zero_hallucination += 1;
            }
            let (status_kind, first_pass_issues) = match &r.status {
                VerificationStatus::Verified => ("Verified".to_string(), Vec::new()),
                VerificationStatus::Repaired { fixed_issues } => {
                    ("Repaired".to_string(), fixed_issues.clone())
                }
                VerificationStatus::GroundedFallback { rejected_issues } => {
                    ("GroundedFallback".to_string(), rejected_issues.clone())
                }
                VerificationStatus::Warning { remaining_issues } => {
                    ("Warning".to_string(), remaining_issues.clone())
                }
            };
            for issue in &first_pass_issues {
                let bucket = categorize_rejection_issue(issue);
                *rejection_histogram.entry(bucket).or_insert(0) += 1;
            }
            lichess_entries.push(LichessAutopsyEntry {
                puzzle_id: item.puzzle_id.clone(),
                rating: item.rating,
                themes: item.themes.clone(),
                played_san: sheet.played_move_san.clone(),
                eval_verdict: sheet.eval_verdict.clone(),
                verified_draft,
                final_text: r.text,
                status_kind,
                latency_ms: r.latency_ms,
                first_pass_issues,
            });
        }
    }

    let mean_commentary_ms = total_latency_ms
        .checked_div(lichess_eval_count as u64)
        .unwrap_or(0);

    let report = BenchmarkReport {
        model_name: llm
            .map(|m| m.display_name().to_string())
            .unwrap_or_else(|| "Offline Grounded Coach".to_string()),
        engine_name: analyzer.backend_name().to_string(),
        sample_n: n,
        chessqa_semantic_total: semantic_items.len(),
        chessqa_semantic_raw_correct: semantic_raw_ok,
        chessqa_semantic_grounded_correct: semantic_grounded_ok,
        chessqa_tactics_total: tactic_items.len(),
        chessqa_tactics_raw_llm_correct: tactics_raw_llm_ok,
        chessqa_tactics_engine_correct: tactics_engine_ok,
        lichess_total: lichess_eval_count,
        lichess_first_pass_verified: lichess_first_pass,
        lichess_zero_hallucination,
        lichess_motif_checked,
        lichess_motif_hits,
        mean_commentary_ms,
        has_llm: llm.is_some(),
    };

    let report_path = data_cache_dir().join("latest_report.json");
    if let Some(parent) = report_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&report) {
        let _ = fs::write(&report_path, json);
    }

    let autopsy = BenchmarkAutopsy {
        model_name: report.model_name.clone(),
        engine_name: report.engine_name.clone(),
        sample_n: n,
        rejection_histogram,
        lichess_entries,
        semantic_entries,
    };
    let autopsy_path = data_cache_dir().join("latest_autopsy.json");
    if let Ok(json) = serde_json::to_string_pretty(&autopsy) {
        let _ = fs::write(&autopsy_path, json);
    }

    Ok(report)
}

fn argmax_choice_letter(probs: &[f32], labels: &[&str]) -> Option<String> {
    probs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .and_then(|(idx, _)| labels.get(idx).map(|s| (*s).to_string()))
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SemanticSolveTrace {
    pub pred: Option<String>,
    pub option_audit_summary: String,
    pub mc_grounded_probs: Option<[f32; 4]>,
    pub pointwise_probs: Option<[f32; 4]>,
    pub pointwise_log_odds: Option<[f32; 4]>,
    pub raw_probs: Option<[f32; 4]>,
    pub contradictions: [usize; 4],
    pub matches: [usize; 4],
}

fn solve_semantic_item_grounded(
    q_mc: &str,
    sheet: &PositionFactSheet,
    summary: &str,
    llm: Option<&EmbeddedLlm>,
    precomputed_raw_probs: Option<&[f32]>,
) -> (Option<String>, String) {
    let trace =
        solve_semantic_item_grounded_traced(q_mc, sheet, summary, llm, precomputed_raw_probs);
    (trace.pred, trace.option_audit_summary)
}

fn solve_semantic_item_grounded_traced(
    q_mc: &str,
    sheet: &PositionFactSheet,
    summary: &str,
    llm: Option<&EmbeddedLlm>,
    precomputed_raw_probs: Option<&[f32]>,
) -> SemanticSolveTrace {
    let opts = parse_semantic_options(q_mc);
    let Ok(pb) = parse_fen(&sheet.fen_before) else {
        return SemanticSolveTrace {
            option_audit_summary: "no-fen".to_string(),
            ..Default::default()
        };
    };
    let Ok(pa) = parse_fen(&sheet.fen_after) else {
        return SemanticSolveTrace {
            option_audit_summary: "no-fen".to_string(),
            ..Default::default()
        };
    };
    let audit_report = format_option_audits_for_prompt(&opts, &pb, &pa, sheet);
    let option_audit_summary = audit_report.1;

    let Some(model) = llm else {
        let best = opts
            .into_iter()
            .max_by_key(|(_, txt)| score_option_grounded(txt, sheet, summary))
            .map(|(l, _)| l);
        return SemanticSolveTrace {
            pred: best,
            option_audit_summary,
            ..Default::default()
        };
    };

    let n = opts.len();
    if n != 4 {
        let best = opts
            .into_iter()
            .max_by_key(|(_, txt)| score_option_grounded(txt, sheet, summary))
            .map(|(l, _)| l);
        return SemanticSolveTrace {
            pred: best,
            option_audit_summary,
            ..Default::default()
        };
    }

    let labels = ["A", "B", "C", "D"];
    let audits: Vec<OptionAudit> = opts
        .iter()
        .map(|(_, txt)| audit_semantic_option(txt, &pb, &pa, sheet))
        .collect();
    let any_contradiction = audits.iter().any(|a| !a.contradictions.is_empty());
    let mut contradictions = [0usize; 4];
    let mut matches = [0usize; 4];
    for i in 0..4 {
        contradictions[i] = audits[i].contradictions.len();
        matches[i] = audits[i].matches.len();
    }

    // View 1: Pointwise binary verification P(Yes | PositionFactSheet, option_i)
    // Order-invariant, zero cross-option attention contamination, ~95% KV-prefix reused across all 4 options.
    let mut pw_log_odds = [0.0f32; 4];
    let mut pw_ok = true;
    for i in 0..4 {
        let audit_status = format_single_option_audit(&audits[i]);
        let pw_msgs = build_semantic_pointwise_messages(sheet, summary, &opts[i].1, &audit_status);
        if let Ok(yn) = model.score_choice_probs(&pw_msgs, "Answer: ", &["Yes", "No"], &|| false)
            && yn.len() == 2
        {
            pw_log_odds[i] = (yn[0].max(1e-6) / yn[1].max(1e-6)).ln();
        } else {
            pw_ok = false;
            break;
        }
    }
    let pointwise_probs = if pw_ok {
        Some(softmax4(pw_log_odds))
    } else {
        None
    };

    // View 2: 4-way cyclic MC logit scoring (0 decode steps per shift, reusing the shared PositionFactSheet KV prefix).
    let mut grounded_prob_sum = [0.0f32; 4];
    let mut valid_shifts = 0usize;
    for shift in 0..4usize {
        let (q_rot, opts_rot, rot_to_orig) = build_rotated_mc_prompt(q_mc, &opts, shift);
        let audit_rot = format_option_audits_for_prompt(&opts_rot, &pb, &pa, sheet);
        let msgs = build_semantic_grounded_messages(&q_rot, sheet, summary, &audit_rot.0);
        if let Ok(probs_rot) =
            model.score_choice_probs(&msgs, "FINAL ANSWER: ", &labels, &|| false)
            && probs_rot.len() == 4
        {
            for (rot_idx, &p) in probs_rot.iter().enumerate() {
                if let Some((_, orig_letter)) = rot_to_orig.get(rot_idx)
                    && let Some(orig_idx) = opts.iter().position(|(l, _)| l == orig_letter)
                {
                    grounded_prob_sum[orig_idx] += p;
                }
            }
            valid_shifts += 1;
        }
    }

    if valid_shifts == 0 {
        let best = opts
            .into_iter()
            .max_by_key(|(_, txt)| score_option_grounded(txt, sheet, summary))
            .map(|(l, _)| l);
        return SemanticSolveTrace {
            pred: best,
            option_audit_summary,
            pointwise_probs,
            pointwise_log_odds: pw_ok.then_some(pw_log_odds),
            contradictions,
            matches,
            ..Default::default()
        };
    }

    let denom = valid_shifts as f32;
    let grounded_probs: [f32; 4] = [
        grounded_prob_sum[0] / denom,
        grounded_prob_sum[1] / denom,
        grounded_prob_sum[2] / denom,
        grounded_prob_sum[3] / denom,
    ];

    // View 3: 2-way cyclic Raw MC logit scoring (clean commentary-style prior without prompt bloat).
    let raw_probs: Option<[f32; 4]> = {
        let mut raw_sum = [0.0f32; 4];
        let mut raw_cnt = 0usize;
        if let Some(rp) = precomputed_raw_probs
            && rp.len() == 4
        {
            for i in 0..4 {
                raw_sum[i] += rp[i];
            }
            raw_cnt += 1;
        } else {
            let raw_msgs = vec![
                ChatMessage {
                    role: "system".into(),
                    content: "Answer the chess multiple-choice question briefly. End with 'FINAL ANSWER: X' where X is A, B, C, or D.".into(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: q_mc.to_string(),
                },
            ];
            if let Ok(rp) = model.score_choice_probs(&raw_msgs, "FINAL ANSWER: ", &labels, &|| false)
                && rp.len() == 4
            {
                for i in 0..4 {
                    raw_sum[i] += rp[i];
                }
                raw_cnt += 1;
            }
        }
        let (q_raw_rot, _, raw_rot_to_orig) = build_rotated_mc_prompt(q_mc, &opts, 2);
        let raw_rot_msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "Answer the chess multiple-choice question briefly. End with 'FINAL ANSWER: X' where X is A, B, C, or D.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: q_raw_rot,
            },
        ];
        if let Ok(rp_rot) =
            model.score_choice_probs(&raw_rot_msgs, "FINAL ANSWER: ", &labels, &|| false)
            && rp_rot.len() == 4
        {
            for (rot_idx, &p) in rp_rot.iter().enumerate() {
                if let Some((_, orig_letter)) = raw_rot_to_orig.get(rot_idx)
                    && let Some(orig_idx) = opts.iter().position(|(l, _)| l == orig_letter)
                {
                    raw_sum[orig_idx] += p;
                }
            }
            raw_cnt += 1;
        }
        if raw_cnt > 0 {
            let d = raw_cnt as f32;
            Some([raw_sum[0] / d, raw_sum[1] / d, raw_sum[2] / d, raw_sum[3] / d])
        } else {
            None
        }
    };

    let mut scores = [0.0f32; 4];
    for i in 0..4 {
        let g_lp = grounded_probs[i].max(1e-6).ln();
        let c = contradictions[i];
        let m = matches[i];
        let eff_contra = if c == 1 && m >= 4 { 0.0 } else { c as f32 };
        let match_bonus = 0.20 * (m.min(6) as f32);
        let blended_lp = match (pointwise_probs, raw_probs) {
            (Some(pw), Some(rp)) => {
                let pw_lp = pw[i].max(1e-6).ln();
                let r_lp = rp[i].max(1e-6).ln();
                if any_contradiction {
                    0.45 * g_lp + 0.35 * pw_lp + 0.20 * r_lp
                } else {
                    0.35 * g_lp + 0.40 * pw_lp + 0.25 * r_lp
                }
            }
            (Some(pw), None) => 0.50 * g_lp + 0.50 * pw[i].max(1e-6).ln(),
            (None, Some(rp)) => {
                let r_lp = rp[i].max(1e-6).ln();
                if any_contradiction {
                    0.75 * g_lp + 0.25 * r_lp
                } else {
                    0.55 * g_lp + 0.45 * r_lp
                }
            }
            (None, None) => g_lp,
        };
        scores[i] = blended_lp - 6.0 * eff_contra + match_bonus;
    }

    // View 4: Symmetric Top-2 Head-to-Head Pairwise Logit Tiebreaker (zero clutter from eliminated options).
    let mut ranked: Vec<usize> = (0..4).collect();
    ranked.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let top1 = ranked[0];
    let top2 = ranked[1];
    if (scores[top1] - scores[top2]) < 2.2 {
        let a1 = format_single_option_audit(&audits[top1]);
        let a2 = format_single_option_audit(&audits[top2]);
        let fwd_msgs =
            build_semantic_pairwise_messages(sheet, summary, &opts[top1].1, &a1, &opts[top2].1, &a2);
        let rev_msgs =
            build_semantic_pairwise_messages(sheet, summary, &opts[top2].1, &a2, &opts[top1].1, &a1);
        if let (Ok(pf), Ok(pr)) = (
            model.score_choice_probs(&fwd_msgs, "BETTER: ", &["1", "2"], &|| false),
            model.score_choice_probs(&rev_msgs, "BETTER: ", &["1", "2"], &|| false),
        ) && pf.len() == 2
            && pr.len() == 2
        {
            let p1 = 0.5 * (pf[0] + pr[1]);
            let p2 = 0.5 * (pf[1] + pr[0]);
            scores[top1] += 0.85 * p1.max(1e-6).ln();
            scores[top2] += 0.85 * p2.max(1e-6).ln();
        }
    }

    let best_idx = (0..4)
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .unwrap_or(0);

    SemanticSolveTrace {
        pred: Some(opts[best_idx].0.clone()),
        option_audit_summary,
        mc_grounded_probs: Some(grounded_probs),
        pointwise_probs,
        pointwise_log_odds: pw_ok.then_some(pw_log_odds),
        raw_probs,
        contradictions,
        matches,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StratifiedAutopsyEntry {
    pub task_id: String,
    pub tier: String,
    pub played_san: String,
    pub correct_answer: String,
    pub raw_pred: Option<String>,
    pub grounded_pred: Option<String>,
    pub option_audit_summary: String,
    pub mc_grounded_probs: Option<[f32; 4]>,
    pub pointwise_probs: Option<[f32; 4]>,
    pub pointwise_log_odds: Option<[f32; 4]>,
    pub raw_probs: Option<[f32; 4]>,
    pub contradictions: [usize; 4],
    pub matches: [usize; 4],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StratifiedTierScore {
    pub tier: String,
    pub total: usize,
    pub raw_correct: usize,
    pub grounded_correct: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StratifiedSemanticReport {
    pub model_name: String,
    pub engine_name: String,
    pub total: usize,
    pub raw_correct: usize,
    pub grounded_correct: usize,
    pub tiers: Vec<StratifiedTierScore>,
    pub kv_calls: u64,
    pub kv_prompt_tokens: u64,
    pub kv_reused_prefix_tokens: u64,
    pub elapsed_ms: u64,
}

fn load_tier_slice(
    cache_o50: Option<&[ChessQaSemanticItem]>,
    o50_start: usize,
    hf_offset: usize,
    expected_prefix: &str,
    cache_fallback: &str,
) -> Result<Vec<ChessQaSemanticItem>, CommentaryError> {
    if let Some(items) = cache_o50
        && items.len() >= o50_start + 30
    {
        let slice = &items[o50_start..o50_start + 30];
        if slice
            .iter()
            .all(|it| it.task_id.starts_with(expected_prefix))
        {
            return Ok(slice.to_vec());
        }
    }
    fetch_chessqa_semantic_slice(hf_offset, 30, cache_fallback)
}

/// Loads 120 ChessQA Semantic items stratified equally across the 4 distractor tiers
/// (`easy_random`, `keyword`, `piece_stage`, `embedding`, 30 each) with zero overlap against `data/sft*`.
pub fn load_stratified_chessqa_semantic_120() -> Result<Vec<ChessQaSemanticItem>, CommentaryError> {
    let easy = fetch_chessqa_semantic(30)?;
    let o50_path = data_cache_dir().join("train_chessqa_semantic_o50.json");
    let o50 = load_cached::<ChessQaSemanticItem>(&o50_path, 280);
    let o50_slice = o50.as_deref();

    let keyword = load_tier_slice(
        o50_slice,
        50,
        100,
        "semantic_keyword",
        "chessqa_semantic_keyword_30.json",
    )?;
    let piece_stage = load_tier_slice(
        o50_slice,
        150,
        200,
        "semantic_piece_stage",
        "chessqa_semantic_piece_stage_30.json",
    )?;
    let embedding = load_tier_slice(
        o50_slice,
        250,
        300,
        "semantic_embedding",
        "chessqa_semantic_embedding_30.json",
    )?;

    let mut all = Vec::with_capacity(120);
    all.extend(easy);
    all.extend(keyword);
    all.extend(piece_stage);
    all.extend(embedding);
    Ok(all)
}

/// Runs the stratified `n = 120` ChessQA Semantic benchmark across all 4 distractor tiers,
/// caching Stockfish `PositionFactSheet`s per unique `(fen, played_uci)` and ordering queries
/// by board position to maximize persistent KV-cache prefix reuse across tiers.
pub fn run_stratified_chessqa_semantic_120(
    analyzer: &mut ChessAnalyzer,
    llm: Option<&EmbeddedLlm>,
    on_progress: &mut dyn FnMut(&str),
) -> Result<StratifiedSemanticReport, CommentaryError> {
    let start = Instant::now();
    let all = load_stratified_chessqa_semantic_120()?;
    let tier_names = ["easy_random", "keyword", "piece_stage", "embedding"];
    let mut tier_scores: [StratifiedTierScore; 4] = [
        StratifiedTierScore {
            tier: "easy_random".into(),
            total: 0,
            raw_correct: 0,
            grounded_correct: 0,
        },
        StratifiedTierScore {
            tier: "keyword".into(),
            total: 0,
            raw_correct: 0,
            grounded_correct: 0,
        },
        StratifiedTierScore {
            tier: "piece_stage".into(),
            total: 0,
            raw_correct: 0,
            grounded_correct: 0,
        },
        StratifiedTierScore {
            tier: "embedding".into(),
            total: 0,
            raw_correct: 0,
            grounded_correct: 0,
        },
    ];

    let mut sheet_cache: HashMap<(String, String), (PositionFactSheet, String)> = HashMap::new();
    let mut autopsy_entries: Vec<StratifiedAutopsyEntry> = Vec::with_capacity(all.len());
    let per_tier = 30usize;
    let total_items = all.len();
    let mut done = 0usize;

    // Evaluate all 4 tiers for position i consecutively to reuse the board PositionFactSheet & KV prefix.
    for pos_idx in 0..per_tier {
        for (tier_idx, tier_name) in tier_names.iter().enumerate() {
            let flat_idx = tier_idx * per_tier + pos_idx;
            let Some(item) = all.get(flat_idx) else {
                continue;
            };
            done += 1;
            on_progress(&format!(
                "Stratified ChessQA Semantic {done}/{total_items} ({})…",
                item.task_id
            ));
            let q_mc = format_mc_question(&item.question);
            let ts = &mut tier_scores[tier_idx];
            ts.total += 1;

            let mut raw_probs: Option<Vec<f32>> = None;
            let mut raw_pred: Option<String> = None;
            if let Some(model) = llm {
                let raw_msgs = vec![
                    ChatMessage {
                        role: "system".into(),
                        content: "Answer the chess multiple-choice question briefly. End with 'FINAL ANSWER: X' where X is A, B, C, or D.".into(),
                    },
                    ChatMessage {
                        role: "user".into(),
                        content: q_mc.clone(),
                    },
                ];
                if let Ok(probs) = model.score_choice_probs(
                    &raw_msgs,
                    "FINAL ANSWER: ",
                    &["A", "B", "C", "D"],
                    &|| false,
                ) {
                    raw_pred = argmax_choice_letter(&probs, &["A", "B", "C", "D"]);
                    raw_probs = Some(probs);
                    if raw_pred.as_deref() == Some(item.correct_answer.as_str()) {
                        ts.raw_correct += 1;
                    }
                }
            }

            if let Some(ref uci) = item.played_uci {
                let key = (item.fen.clone(), uci.clone());
                if !sheet_cache.contains_key(&key)
                    && let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&item.fen, uci)
                {
                    let summary =
                        build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);
                    sheet_cache.insert(key.clone(), (sheet, summary));
                }
                if let Some((sheet, summary)) = sheet_cache.get(&key) {
                    let trace = solve_semantic_item_grounded_traced(
                        &q_mc,
                        sheet,
                        summary,
                        llm,
                        raw_probs.as_deref(),
                    );
                    if trace.pred.as_deref() == Some(item.correct_answer.as_str()) {
                        ts.grounded_correct += 1;
                    }
                    autopsy_entries.push(StratifiedAutopsyEntry {
                        task_id: item.task_id.clone(),
                        tier: (*tier_name).to_string(),
                        played_san: sheet.played_move_san.clone(),
                        correct_answer: item.correct_answer.clone(),
                        raw_pred,
                        grounded_pred: trace.pred,
                        option_audit_summary: trace.option_audit_summary,
                        mc_grounded_probs: trace.mc_grounded_probs,
                        pointwise_probs: trace.pointwise_probs,
                        pointwise_log_odds: trace.pointwise_log_odds,
                        raw_probs: trace.raw_probs,
                        contradictions: trace.contradictions,
                        matches: trace.matches,
                    });
                }
            }
        }
    }

    let raw_correct = tier_scores.iter().map(|t| t.raw_correct).sum();
    let grounded_correct = tier_scores.iter().map(|t| t.grounded_correct).sum();
    let kv = llm.map(EmbeddedLlm::kv_cache_stats).unwrap_or_default();

    let report = StratifiedSemanticReport {
        model_name: llm
            .map(|m| m.display_name().to_string())
            .unwrap_or_else(|| "Offline Grounded Coach".to_string()),
        engine_name: analyzer.backend_name().to_string(),
        total: total_items,
        raw_correct,
        grounded_correct,
        tiers: tier_scores.to_vec(),
        kv_calls: kv.total_calls,
        kv_prompt_tokens: kv.total_prompt_tokens,
        kv_reused_prefix_tokens: kv.reused_prefix_tokens,
        elapsed_ms: start.elapsed().as_millis() as u64,
    };

    let report_path = data_cache_dir().join("latest_stratified_n120_report.json");
    if let Some(parent) = report_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&report) {
        let _ = fs::write(&report_path, json);
    }
    let autopsy_path = data_cache_dir().join("latest_stratified_n120_autopsy.json");
    if let Ok(json) = serde_json::to_string_pretty(&autopsy_entries) {
        let _ = fs::write(&autopsy_path, json);
    }

    Ok(report)
}

#[derive(Serialize)]
struct SftExample {
    messages: Vec<ChatMessage>,
    source: String,
    level: String,
    fen_before: String,
    move_san: String,
}

/// Exports verified SFT training JSONL (`train.jsonl` & `valid.jsonl`) from live
/// `Lichess/chess-puzzles` and `wieeii/ChessQA-Benchmark` positions enriched by Stockfish + ACT-Eval.
pub fn export_open_sft_dataset(
    analyzer: &mut ChessAnalyzer,
    lichess_count: usize,
    chessqa_count: usize,
    out_dir: &Path,
    on_progress: &mut dyn FnMut(&str),
) -> Result<SftExportStats, CommentaryError> {
    fs::create_dir_all(out_dir)
        .map_err(|e| CommentaryError::Io(format!("mkdir {}: {e}", out_dir.display())))?;

    on_progress("Downloading Lichess puzzles & ChessQA examples…");
    let puzzles = fetch_lichess_puzzles(lichess_count.max(5))?;
    let sem_items = fetch_chessqa_semantic(chessqa_count.max(3))?;

    let levels = [
        CoachingLevel::Beginner800,
        CoachingLevel::Club1500,
        CoachingLevel::Master2200,
    ];
    let mut records: Vec<SftExample> = Vec::new();
    let mut lichess_used = 0usize;

    for (idx, p) in puzzles.iter().enumerate() {
        on_progress(&format!("Generating verified Lichess SFT {}/{}…", idx + 1, puzzles.len()));
        let Some(fen_puzzle) = apply_uci_to_fen(&p.fen, &p.moves[0]) else {
            continue;
        };
        let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&fen_puzzle, &p.moves[1]) else {
            continue;
        };
        let level = levels[idx % levels.len()];
        let target_text = build_causal_commentary_draft(&sheet, level, None, None);
        if !verify_commentary(&target_text, &sheet).passed {
            continue;
        }
        lichess_used += 1;
        records.push(SftExample {
            messages: vec![
                ChatMessage {
                    role: "system".into(),
                    content: format!(
                        "You are an accurate Concept-guided Chess Coach ({}). Explain moves clearly in 2-3 natural sentences grounded strictly in the position facts.",
                        level.description()
                    ),
                },
                ChatMessage {
                    role: "user".into(),
                    content: format_factsheet_context(&sheet),
                },
                ChatMessage {
                    role: "assistant".into(),
                    content: target_text,
                },
            ],
            source: format!("lichess:{}", p.puzzle_id),
            level: level.label().to_string(),
            fen_before: sheet.fen_before.clone(),
            move_san: sheet.played_move_san.clone(),
        });
    }

    let mut chessqa_used = 0usize;
    for (idx, item) in sem_items.iter().enumerate() {
        on_progress(&format!("Generating verified ChessQA SFT {}/{}…", idx + 1, sem_items.len()));
        let Some(ref uci) = item.played_uci else {
            continue;
        };
        let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&item.fen, uci) else {
            continue;
        };
        let opts = parse_semantic_options(&item.question);
        let gold_opt = opts
            .into_iter()
            .find(|(letter, _)| letter == &item.correct_answer)
            .map(|(_, txt)| txt)
            .filter(|txt| verify_commentary(txt, &sheet).passed);

        let level = CoachingLevel::Master2200;
        let target_text = gold_opt
            .unwrap_or_else(|| build_causal_commentary_draft(&sheet, level, None, None));
        if !verify_commentary(&target_text, &sheet).passed {
            continue;
        }
        chessqa_used += 1;
        records.push(SftExample {
            messages: vec![
                ChatMessage {
                    role: "system".into(),
                    content: format!(
                        "You are an accurate Concept-guided Chess Coach ({}). Explain moves clearly in 2-3 natural sentences grounded strictly in the position facts.",
                        level.description()
                    ),
                },
                ChatMessage {
                    role: "user".into(),
                    content: format_factsheet_context(&sheet),
                },
                ChatMessage {
                    role: "assistant".into(),
                    content: target_text,
                },
            ],
            source: format!("chessqa:{}", item.task_id),
            level: level.label().to_string(),
            fen_before: sheet.fen_before.clone(),
            move_san: sheet.played_move_san.clone(),
        });
    }

    // Also evaluate the second move of longer Lichess solutions when valid to enrich counterfactuals.
    let split_idx = ((records.len() * 9) / 10).max(1).min(records.len());
    let (train_slice, valid_slice) = records.split_at(split_idx);

    let write_jsonl = |path: &Path, slice: &[SftExample]| -> Result<(), CommentaryError> {
        let mut f = File::create(path)
            .map_err(|e| CommentaryError::Io(format!("create {}: {e}", path.display())))?;
        for rec in slice {
            let line = serde_json::to_string(rec)
                .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
            writeln!(f, "{line}")
                .map_err(|e| CommentaryError::Io(format!("write {}: {e}", path.display())))?;
        }
        Ok(())
    };

    write_jsonl(&out_dir.join("train.jsonl"), train_slice)?;
    write_jsonl(&out_dir.join("valid.jsonl"), valid_slice)?;

    Ok(SftExportStats {
        out_dir: out_dir.to_path_buf(),
        train_rows: train_slice.len(),
        valid_rows: valid_slice.len(),
        lichess_used,
        chessqa_used,
    })
}

fn with_no_think(mut msgs: Vec<ChatMessage>) -> Vec<ChatMessage> {
    if let Some(last_user) = msgs.iter_mut().rev().find(|m| m.role == "user")
        && !last_user.content.contains("/no_think")
    {
        last_user.content.push_str("\n/no_think");
    }
    msgs
}

fn deterministic_mix_key(idx: usize, source: &str, move_san: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in idx
        .to_le_bytes()
        .into_iter()
        .chain(source.bytes())
        .chain(move_san.bytes())
    {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn synthesize_semantic_mc_target(
    gold_letter: &str,
    gold_audit: Option<&OptionAudit>,
    distractor_audits: &[(&str, &OptionAudit)],
    sheet: &PositionFactSheet,
) -> String {
    let contradicted: Vec<String> = distractor_audits
        .iter()
        .filter(|(l, a)| *l != gold_letter && !a.contradictions.is_empty())
        .take(2)
        .map(|(l, a)| format!("Option {l} has a board/move contradiction ({})", a.contradictions[0]))
        .collect();
    let support = gold_audit
        .filter(|a| !a.matches.is_empty())
        .map(|a| a.matches.iter().take(2).cloned().collect::<Vec<_>>().join(", "))
        .unwrap_or_else(|| format!("fits {} ({})", sheet.played_move_san, sheet.eval_verdict));

    let reason = if contradicted.is_empty() {
        format!(
            "Option {gold_letter} best matches move {} ({}) in the {} phase ({support}).",
            sheet.fullmove_number.max(1),
            sheet.played_move_san,
            sheet.game_phase
        )
    } else {
        format!(
            "{}; Option {gold_letter} is free of contradictions and {support}.",
            contradicted.join("; ")
        )
    };
    format!("{reason}\nFINAL ANSWER: {gold_letter}")
}

/// Exports a **strictly disjoint** (`offset >= 50`) multi-task verified SFT corpus into `out_dir`:
/// 1. Grounded `ChessQA Semantic` multiple-choice reasoning (`chessqa_n`)
/// 2. ACT-Eval-filtered human GM commentary from `ChessQA Semantic`
/// 3. Optional `Qwen3-8B` teacher-distilled Fact-Locked polish across `Beginner800`/`Club1500`/`Master2200` (`lichess_polish_n`)
/// 4. Multi-level direct grounded commentary (`lichess_direct_n`)
pub fn export_distilled_sft_dataset(
    analyzer: &mut ChessAnalyzer,
    teacher: Option<&EmbeddedLlm>,
    lichess_polish_n: usize,
    lichess_direct_n: usize,
    chessqa_n: usize,
    out_dir: &Path,
    on_progress: &mut dyn FnMut(&str),
) -> Result<SftExportStats, CommentaryError> {
    fs::create_dir_all(out_dir)
        .map_err(|e| CommentaryError::Io(format!("mkdir {}: {e}", out_dir.display())))?;

    const TRAIN_OFFSET: usize = 50;
    on_progress("Loading locked [0..30) eval FENs to guarantee zero data leakage…");
    let mut blocked_eval_fens = std::collections::HashSet::new();
    if let Ok(eval_sem) = fetch_chessqa_semantic(30) {
        for it in eval_sem {
            blocked_eval_fens.insert(it.fen);
        }
    }
    if let Ok(eval_lic) = fetch_lichess_puzzles(30) {
        for p in eval_lic {
            if let Some((setup_fen, _)) = puzzle_setup_fen_and_solution(&p.fen, &p.moves) {
                blocked_eval_fens.insert(setup_fen);
            }
        }
    }

    on_progress("Fetching disjoint training slices (offset >= 50) from HuggingFace…");
    let sem_items = fetch_chessqa_semantic_slice(
        TRAIN_OFFSET,
        chessqa_n,
        "train_chessqa_semantic_o50.json",
    )?;
    let puzzles = fetch_lichess_puzzles_slice(
        TRAIN_OFFSET,
        lichess_polish_n + lichess_direct_n,
        "train_lichess_puzzles_o50.json",
    )?;

    let levels = [
        CoachingLevel::Beginner800,
        CoachingLevel::Club1500,
        CoachingLevel::Master2200,
    ];
    let mut records: Vec<SftExample> = Vec::new();
    let mut seen_gm_fens = std::collections::HashSet::new();
    let mut chessqa_mc_count = 0usize;
    let mut chessqa_prose_count = 0usize;
    let mut lichess_polish_count = 0usize;
    let mut lichess_direct_count = 0usize;

    // Tasks 1 & 2: Disjoint ChessQA Semantic MC + ACT-Eval-verified human GM prose
    for (idx, item) in sem_items.iter().enumerate() {
        if blocked_eval_fens.contains(&item.fen) {
            continue;
        }
        if idx % 20 == 0 {
            on_progress(&format!(
                "Building ChessQA MC & GM prose SFT {}/{}…",
                idx + 1,
                sem_items.len()
            ));
        }
        let Some(ref uci) = item.played_uci else {
            continue;
        };
        let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&item.fen, uci) else {
            continue;
        };
        let (Ok(pb), Ok(pa)) = (parse_fen(&sheet.fen_before), parse_fen(&sheet.fen_after)) else {
            continue;
        };

        let q_mc = format_mc_question(&item.question);
        let opts = parse_semantic_options(&q_mc);
        let (audit_lines, _) = format_option_audits_for_prompt(&opts, &pb, &pa, &sheet);
        let summary = build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);

        let audits_vec: Vec<(String, OptionAudit)> = opts
            .iter()
            .map(|(l, t)| (l.clone(), audit_semantic_option(t, &pb, &pa, &sheet)))
            .collect();
        let audit_refs: Vec<(&str, &OptionAudit)> =
            audits_vec.iter().map(|(l, a)| (l.as_str(), a)).collect();
        let gold_audit = audits_vec
            .iter()
            .find(|(l, _)| l == &item.correct_answer)
            .map(|(_, a)| a);

        if let Some(ga) = gold_audit
            && ga.contradictions.is_empty()
        {
            let target_mc =
                synthesize_semantic_mc_target(&item.correct_answer, Some(ga), &audit_refs, &sheet);
            let mut msgs = with_no_think(build_semantic_grounded_messages(
                &q_mc,
                &sheet,
                &summary,
                &audit_lines,
            ));
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: target_mc,
            });
            chessqa_mc_count += 1;
            records.push(SftExample {
                messages: msgs,
                source: format!("chessqa_mc:{}", item.task_id),
                level: "MC".to_string(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
            });
        }

        if let Some((_, gold_txt)) = opts.iter().find(|(l, _)| l == &item.correct_answer)
            && (40..=450).contains(&gold_txt.len())
            && seen_gm_fens.insert(sheet.fen_before.clone())
            && verify_commentary(gold_txt, &sheet).passed
        {
            let mut msgs = with_no_think(crate::prompt::build_commentary_messages(
                &sheet,
                CoachingLevel::Master2200,
            ));
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: gold_txt.clone(),
            });
            chessqa_prose_count += 1;
            records.push(SftExample {
                messages: msgs,
                source: format!("chessqa_gm:{}", item.task_id),
                level: CoachingLevel::Master2200.label().to_string(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
            });
        }
    }

    // Tasks 3 & 4: Disjoint Lichess Teacher-Distilled Fact-Locked Polish + Direct Commentary
    let (polish_slice, direct_slice) =
        puzzles.split_at(lichess_polish_n.min(puzzles.len()));

    for (idx, p) in polish_slice.iter().enumerate() {
        if idx % 10 == 0 {
            on_progress(&format!(
                "Distilling Lichess teacher polish {}/{}…",
                idx + 1,
                polish_slice.len()
            ));
        }
        let Some(fen_puzzle) = apply_uci_to_fen(&p.fen, &p.moves[0]) else {
            continue;
        };
        if blocked_eval_fens.contains(&fen_puzzle) {
            continue;
        }
        let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&fen_puzzle, &p.moves[1]) else {
            continue;
        };
        let level = levels[idx % levels.len()];
        let verified_draft = build_causal_commentary_draft(&sheet, level, None, None);

        if let Some(teacher_llm) = teacher
            && let Ok(res) =
                generate_verified_commentary(teacher_llm, &sheet, level, None, None, &mut |_| {})
            && matches!(
                res.status,
                VerificationStatus::Verified | VerificationStatus::Repaired { .. }
            )
            && verify_polish_against_draft(&res.text, &verified_draft, &sheet).passed
        {
            let mut msgs = with_no_think(crate::prompt::build_polish_messages(
                &verified_draft,
                &sheet,
                level,
            ));
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: res.text,
            });
            lichess_polish_count += 1;
            records.push(SftExample {
                messages: msgs,
                source: format!("lichess_polish:{}", p.puzzle_id),
                level: level.label().to_string(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
            });
        }
    }

    for (idx, p) in direct_slice.iter().take(lichess_direct_n).enumerate() {
        if idx % 20 == 0 {
            on_progress(&format!(
                "Building Lichess direct SFT {}/{}…",
                idx + 1,
                lichess_direct_n.min(direct_slice.len())
            ));
        }
        let Some(fen_puzzle) = apply_uci_to_fen(&p.fen, &p.moves[0]) else {
            continue;
        };
        if blocked_eval_fens.contains(&fen_puzzle) {
            continue;
        }
        let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&fen_puzzle, &p.moves[1]) else {
            continue;
        };
        let level = levels[idx % levels.len()];
        let target_text = build_causal_commentary_draft(&sheet, level, None, None);
        if !verify_commentary(&target_text, &sheet).passed {
            continue;
        }
        let mut msgs = with_no_think(crate::prompt::build_commentary_messages(&sheet, level));
        msgs.push(ChatMessage {
            role: "assistant".into(),
            content: target_text,
        });
        lichess_direct_count += 1;
        records.push(SftExample {
            messages: msgs,
            source: format!("lichess_direct:{}", p.puzzle_id),
            level: level.label().to_string(),
            fen_before: sheet.fen_before.clone(),
            move_san: sheet.played_move_san.clone(),
        });
    }

    on_progress(&format!(
        "Export mix: chessqa_mc={chessqa_mc_count}, chessqa_gm={chessqa_prose_count}, lichess_polish={lichess_polish_count}, lichess_direct={lichess_direct_count}"
    ));

    // Deterministic balanced shuffle across all 4 tasks before 90/10 train/valid split.
    records.sort_by_key(|rec| deterministic_mix_key(0, &rec.source, &rec.move_san));

    let split_idx = ((records.len() * 9) / 10).max(1).min(records.len());
    let (train_slice, valid_slice) = records.split_at(split_idx);

    let write_jsonl = |path: &Path, slice: &[SftExample]| -> Result<(), CommentaryError> {
        let mut f = File::create(path)
            .map_err(|e| CommentaryError::Io(format!("create {}: {e}", path.display())))?;
        for rec in slice {
            let line = serde_json::to_string(rec)
                .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
            writeln!(f, "{line}")
                .map_err(|e| CommentaryError::Io(format!("write {}: {e}", path.display())))?;
        }
        Ok(())
    };

    write_jsonl(&out_dir.join("train.jsonl"), train_slice)?;
    write_jsonl(&out_dir.join("valid.jsonl"), valid_slice)?;

    Ok(SftExportStats {
        out_dir: out_dir.to_path_buf(),
        train_rows: train_slice.len(),
        valid_rows: valid_slice.len(),
        lichess_used: lichess_polish_count + lichess_direct_count,
        chessqa_used: chessqa_mc_count + chessqa_prose_count,
    })
}

#[derive(Clone, Debug)]
pub struct V2CorpusConfig {
    pub waterhorse_jsonl: PathBuf,
    pub wh_human_target: usize,
    pub lichess_polish_n: usize,
    pub wh_polish_n: usize,
    pub qa_target: usize,
    pub out_dir: PathBuf,
}

/// Exports v2 zero-template multi-task verified SFT corpus (`chess_raw.jsonl`, plus
/// initial 90/10 `train.jsonl` / `valid.jsonl`) combining:
/// 1. Real human-annotated PGN moves (`Waterhorse/chess_data` JSONL) verified by tightened ACT-Eval
/// 2. Disjoint `ChessQA Semantic` GM prose & balanced grounded MC (`offset >= 50`, zero `[0..30)` overlap)
/// 3. Tightened-ACT-Eval `Qwen3-8B` teacher-distilled Fact-Locked polish (Lichess + Waterhorse)
/// 4. Counterfactual interactive Q&A built from PV #2 hypothetical `PositionFactSheet`s
pub fn export_v2_human_and_distilled_corpus(
    analyzer: &mut ChessAnalyzer,
    teacher: Option<&EmbeddedLlm>,
    cfg: &V2CorpusConfig,
    on_progress: &mut dyn FnMut(&str),
) -> Result<SftExportStats, CommentaryError> {
    let waterhorse_jsonl = &cfg.waterhorse_jsonl;
    let wh_human_target = cfg.wh_human_target;
    let lichess_polish_n = cfg.lichess_polish_n;
    let wh_polish_n = cfg.wh_polish_n;
    let qa_target = cfg.qa_target;
    let out_dir = &cfg.out_dir;
    fs::create_dir_all(out_dir)
        .map_err(|e| CommentaryError::Io(format!("mkdir {}: {e}", out_dir.display())))?;

    on_progress("Loading locked [0..30) eval FENs for zero-leakage guard…");
    let mut blocked_eval_fens = std::collections::HashSet::new();
    if let Ok(eval_sem) = fetch_chessqa_semantic(30) {
        for it in eval_sem {
            blocked_eval_fens.insert(it.fen);
        }
    }
    if let Ok(eval_lic) = fetch_lichess_puzzles(30) {
        for p in eval_lic {
            if let Some((setup_fen, _)) = puzzle_setup_fen_and_solution(&p.fen, &p.moves) {
                blocked_eval_fens.insert(setup_fen);
            }
        }
    }

    let levels = [
        CoachingLevel::Beginner800,
        CoachingLevel::Club1500,
        CoachingLevel::Master2200,
    ];
    let mut records: Vec<SftExample> = Vec::new();
    let mut wh_human_count = 0usize;
    let mut chessqa_mc_count = 0usize;
    let mut chessqa_gm_count = 0usize;
    let mut polish_count = 0usize;
    let mut qa_count = 0usize;

    // 1. Extract human-annotated game positions from Waterhorse PGNs.
    on_progress(&format!(
        "Parsing human-annotated PGNs from {}…",
        waterhorse_jsonl.display()
    ));
    let candidates = extract_waterhorse_candidates(
        waterhorse_jsonl,
        (wh_human_target * 2).max(2000),
    )?;
    on_progress(&format!(
        "Extracted {} candidate human PGN comments; verifying with Stockfish + ACT-Eval…",
        candidates.len()
    ));

    let mut wh_polish_sheets: Vec<PositionFactSheet> = Vec::new();
    let mut qa_sheets: Vec<PositionFactSheet> = Vec::new();
    let mut seen_wh_fens = std::collections::HashSet::new();

    for (idx, cand) in candidates.iter().enumerate() {
        if wh_human_count >= wh_human_target
            && wh_polish_sheets.len() >= wh_polish_n
            && qa_sheets.len() >= qa_target
        {
            break;
        }
        if idx % 50 == 0 {
            on_progress(&format!(
                "Verifying human PGN commentary {}/{} (kept {}/{})…",
                idx + 1,
                candidates.len(),
                wh_human_count,
                wh_human_target
            ));
        }
        if blocked_eval_fens.contains(&cand.fen_before) || !seen_wh_fens.insert(cand.fen_before.clone()) {
            continue;
        }
        let Ok(sheet) =
            analyzer.analyze_move_with_context(&cand.fen_before, &cand.uci, cand.recent_moves.clone())
        else {
            continue;
        };

        if qa_sheets.len() < qa_target
            && sheet.principal_variations.len() >= 2
            && sheet.principal_variations[1].uci_moves.first().is_some_and(|u| u != &sheet.played_move_uci)
        {
            qa_sheets.push(sheet.clone());
        }

        if wh_human_count < wh_human_target && verify_commentary(&cand.comment, &sheet).passed {
            let level = if cand.comment.len() < 110 {
                CoachingLevel::Beginner800
            } else if wh_human_count.is_multiple_of(2) {
                CoachingLevel::Club1500
            } else {
                CoachingLevel::Master2200
            };
            let mut msgs = with_no_think(crate::prompt::build_commentary_messages(&sheet, level));
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: cand.comment.clone(),
            });
            wh_human_count += 1;
            records.push(SftExample {
                messages: msgs,
                source: format!("waterhorse_human:{idx}"),
                level: level.label().to_string(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
            });
            if wh_polish_sheets.len() < wh_polish_n && idx % 3 == 0 {
                wh_polish_sheets.push(sheet);
            }
        }
    }

    // 2. Disjoint ChessQA Semantic GM prose + balanced Grounded MC (offset 50..400).
    on_progress("Building balanced disjoint ChessQA MC + GM prose (offset >= 50)…");
    let sem_items =
        fetch_chessqa_semantic_slice(50, 350, "train_chessqa_semantic_o50.json")?;
    let mut seen_gm_fens = std::collections::HashSet::new();
    for (idx, item) in sem_items.iter().enumerate() {
        if blocked_eval_fens.contains(&item.fen) {
            continue;
        }
        let Some(ref uci) = item.played_uci else {
            continue;
        };
        let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&item.fen, uci) else {
            continue;
        };
        let (Ok(pb), Ok(pa)) = (parse_fen(&sheet.fen_before), parse_fen(&sheet.fen_after)) else {
            continue;
        };
        let q_mc = format_mc_question(&item.question);
        let opts = parse_semantic_options(&q_mc);
        let (audit_lines, _) = format_option_audits_for_prompt(&opts, &pb, &pa, &sheet);
        let summary = build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);

        let audits_vec: Vec<(String, OptionAudit)> = opts
            .iter()
            .map(|(l, t)| (l.clone(), audit_semantic_option(t, &pb, &pa, &sheet)))
            .collect();
        let audit_refs: Vec<(&str, &OptionAudit)> =
            audits_vec.iter().map(|(l, a)| (l.as_str(), a)).collect();
        let gold_audit = audits_vec
            .iter()
            .find(|(l, _)| l == &item.correct_answer)
            .map(|(_, a)| a);
        let best_other_net = audits_vec
            .iter()
            .filter(|(l, _)| l != &item.correct_answer)
            .map(|(_, a)| a.net_score())
            .max()
            .unwrap_or(i32::MIN);

        if let Some(ga) = gold_audit
            && (ga.contradictions.is_empty() || ga.net_score() > best_other_net)
        {
            let target_mc = synthesize_semantic_mc_target_v2(
                &item.correct_answer,
                ga,
                &audit_refs,
                &sheet,
            );
            let mut msgs = with_no_think(build_semantic_grounded_messages(
                &q_mc,
                &sheet,
                &summary,
                &audit_lines,
            ));
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: target_mc,
            });
            chessqa_mc_count += 1;
            records.push(SftExample {
                messages: msgs,
                source: format!("chessqa_mc_v2:{}", item.task_id),
                level: "MC".to_string(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
            });
        }

        if let Some((_, gold_txt)) = opts.iter().find(|(l, _)| l == &item.correct_answer)
            && (50..=450).contains(&gold_txt.len())
            && seen_gm_fens.insert(sheet.fen_before.clone())
            && verify_commentary(gold_txt, &sheet).passed
        {
            let mut msgs = with_no_think(crate::prompt::build_commentary_messages(
                &sheet,
                CoachingLevel::Master2200,
            ));
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: gold_txt.clone(),
            });
            chessqa_gm_count += 1;
            records.push(SftExample {
                messages: msgs,
                source: format!("chessqa_gm:{idx}:{}", item.task_id),
                level: CoachingLevel::Master2200.label().to_string(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
            });
        }
    }

    // 3. Tightened-ACT-Eval Teacher-Distilled Fact-Locked Polish (Lichess offset 50.. + Waterhorse)
    let puzzles = fetch_lichess_puzzles_slice(
        50,
        lichess_polish_n,
        "train_lichess_puzzles_v2_o50.json",
    )?;
    let mut polish_jobs: Vec<(String, PositionFactSheet)> = Vec::new();
    for p in puzzles.iter().take(lichess_polish_n) {
        let Some(fen_puzzle) = apply_uci_to_fen(&p.fen, &p.moves[0]) else {
            continue;
        };
        if blocked_eval_fens.contains(&fen_puzzle) {
            continue;
        }
        if let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&fen_puzzle, &p.moves[1]) {
            if qa_sheets.len() < qa_target
                && sheet.principal_variations.len() >= 2
                && sheet.principal_variations[1]
                    .uci_moves
                    .first()
                    .is_some_and(|u| u != &sheet.played_move_uci)
            {
                qa_sheets.push(sheet.clone());
            }
            polish_jobs.push((format!("lichess:{}", p.puzzle_id), sheet));
        }
    }
    for (i, s) in wh_polish_sheets.into_iter().enumerate() {
        polish_jobs.push((format!("wh:{i}"), s));
    }

    if let Some(teacher_llm) = teacher {
        for (idx, (tag, sheet)) in polish_jobs.iter().enumerate() {
            if idx % 10 == 0 {
                on_progress(&format!(
                    "Distilling tightened ACT-Eval polish {}/{}…",
                    idx + 1,
                    polish_jobs.len()
                ));
            }
            let level = levels[idx % levels.len()];
            let verified_draft = build_causal_commentary_draft(sheet, level, None, None);
            if let Ok(res) =
                generate_verified_commentary(teacher_llm, sheet, level, None, None, &mut |_| {})
                && matches!(
                    res.status,
                    VerificationStatus::Verified | VerificationStatus::Repaired { .. }
                )
                && verify_polish_against_draft(&res.text, &verified_draft, sheet).passed
            {
                let mut msgs = with_no_think(crate::prompt::build_polish_messages(
                    &verified_draft,
                    sheet,
                    level,
                ));
                msgs.push(ChatMessage {
                    role: "assistant".into(),
                    content: res.text,
                });
                polish_count += 1;
                records.push(SftExample {
                    messages: msgs,
                    source: format!("polish_v2:{tag}"),
                    level: level.label().to_string(),
                    fen_before: sheet.fen_before.clone(),
                    move_san: sheet.played_move_san.clone(),
                });
            }
        }
    }

    // 4. Counterfactual Interactive Q&A from real game / puzzle PV #2 alternatives.
    for (idx, sheet) in qa_sheets.iter().take(qa_target).enumerate() {
        if idx % 20 == 0 {
            on_progress(&format!(
                "Building counterfactual Q&A {}/{}…",
                idx + 1,
                qa_sheets.len().min(qa_target)
            ));
        }
        let Some(pv2) = sheet.principal_variations.get(1) else {
            continue;
        };
        let (Some(pv2_uci), Some(pv2_san)) = (pv2.uci_moves.first(), pv2.san_moves.first()) else {
            continue;
        };
        let Ok(hyp_sheet) = analyzer.analyze_move_and_build_factsheet(&sheet.fen_before, pv2_uci) else {
            continue;
        };
        let level = levels[idx % levels.len()];
        let q = match idx % 3 {
            0 => format!("Why not play {pv2_san} instead of {}?", sheet.played_move_san),
            1 => format!("What happens if {} tries {pv2_san} here?", sheet.side_to_move),
            _ => format!("How does {pv2_san} compare to {} in this position?", sheet.played_move_san),
        };
        let verified_summary = build_causal_commentary_draft(sheet, level, None, None);
        let hyp_summary = build_causal_commentary_draft(&hyp_sheet, level, None, None);

        let answer_opt = if idx < 50
            && let Some(teacher_llm) = teacher
            && let Ok(res) = generate_verified_commentary(
                teacher_llm,
                sheet,
                level,
                Some(&q),
                Some(&hyp_sheet),
                &mut |_| {},
            )
            && matches!(
                res.status,
                VerificationStatus::Verified | VerificationStatus::Repaired { .. }
            )
            && verify_commentary(&res.text, sheet).passed
        {
            Some(res.text)
        } else {
            let fallback_qa =
                build_causal_commentary_draft(sheet, level, Some(&q), Some(&hyp_sheet));
            verify_commentary(&fallback_qa, sheet)
                .passed
                .then_some(fallback_qa)
        };

        if let Some(answer) = answer_opt {
            let mut msgs = with_no_think(crate::prompt::build_qa_messages(
                sheet,
                level,
                &q,
                Some(&hyp_sheet),
                &verified_summary,
                Some(&hyp_summary),
            ));
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: answer,
            });
            qa_count += 1;
            records.push(SftExample {
                messages: msgs,
                source: format!("counterfactual_qa:{idx}"),
                level: level.label().to_string(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
            });
        }
    }

    on_progress(&format!(
        "v2 Chess Corpus: waterhorse_human={wh_human_count}, chessqa_mc={chessqa_mc_count}, chessqa_gm={chessqa_gm_count}, polish={polish_count}, qa={qa_count} (total={})",
        records.len()
    ));

    records.sort_by_key(|rec| deterministic_mix_key(0, &rec.source, &rec.move_san));

    let write_jsonl = |path: &Path, slice: &[SftExample]| -> Result<(), CommentaryError> {
        let mut f = File::create(path)
            .map_err(|e| CommentaryError::Io(format!("create {}: {e}", path.display())))?;
        for rec in slice {
            let line = serde_json::to_string(rec)
                .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
            writeln!(f, "{line}")
                .map_err(|e| CommentaryError::Io(format!("write {}: {e}", path.display())))?;
        }
        Ok(())
    };

    write_jsonl(&out_dir.join("chess_raw.jsonl"), &records)?;

    let split_idx = ((records.len() * 9) / 10).max(1).min(records.len());
    let (train_slice, valid_slice) = records.split_at(split_idx);
    write_jsonl(&out_dir.join("train.jsonl"), train_slice)?;
    write_jsonl(&out_dir.join("valid.jsonl"), valid_slice)?;

    Ok(SftExportStats {
        out_dir: out_dir.to_path_buf(),
        train_rows: train_slice.len(),
        valid_rows: valid_slice.len(),
        lichess_used: wh_human_count + polish_count + qa_count,
        chessqa_used: chessqa_mc_count + chessqa_gm_count,
    })
}

fn synthesize_semantic_mc_target_v2(
    gold_letter: &str,
    gold_audit: &OptionAudit,
    all_audits: &[(&str, &OptionAudit)],
    sheet: &PositionFactSheet,
) -> String {
    let support = if gold_audit.matches.is_empty() {
        format!("fits {} ({})", sheet.played_move_san, sheet.eval_verdict)
    } else {
        gold_audit
            .matches
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    };

    let worst_distractor = all_audits
        .iter()
        .filter(|(l, a)| *l != gold_letter && !a.contradictions.is_empty())
        .max_by_key(|(_, a)| a.contradictions.len())
        .map(|(l, a)| format!("Option {l} fails board checks ({})", a.contradictions[0]));

    let reason = match worst_distractor {
        Some(dist) => format!(
            "Option {gold_letter} best matches the real position ({support}), whereas {dist}."
        ),
        None => format!(
            "Option {gold_letter} aligns best with move {} ({}) in the {} phase ({support}).",
            sheet.fullmove_number.max(1),
            sheet.played_move_san,
            sheet.game_phase
        ),
    };
    format!("{reason}\nFINAL ANSWER: {gold_letter}")
}

struct AnnotatedMoveCandidate {
    fen_before: String,
    uci: String,
    recent_moves: String,
    comment: String,
}

fn clean_pgn_comment(raw: &str) -> Option<String> {
    static RE_TAG: OnceLock<Regex> = OnceLock::new();
    let tag_re = RE_TAG.get_or_init(|| Regex::new(r"\[%[^\]]*\]").expect("valid tag regex"));
    let no_tags = tag_re.replace_all(raw, " ");
    let collapsed = no_tags
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches(['"', '\'', ' '])
        .to_string();

    if !(55..=420).contains(&collapsed.len()) {
        return None;
    }
    if !collapsed.ends_with(['.', '!', '?']) {
        return None;
    }
    let lower = collapsed.to_ascii_lowercase();
    for bad in ["http", "lichess.org", "stockfish", "chess.com", "%", "[", "]", "{", "}"] {
        if lower.contains(bad) {
            return None;
        }
    }
    // Skip variation-only snippets starting with move numbers like "12. Nf3" or "1..."
    let first_tok = collapsed.split_whitespace().next()?;
    if first_tok.trim_end_matches('.').chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    if collapsed.split_whitespace().count() < 8 {
        return None;
    }
    let total_chars = collapsed.chars().count().max(1);
    let ascii_alpha_or_space = collapsed
        .chars()
        .filter(|c| c.is_ascii_alphabetic() || *c == ' ')
        .count();
    if (ascii_alpha_or_space * 100) / total_chars < 70 {
        return None;
    }
    Some(collapsed)
}

#[derive(Default)]
struct PgnCommentExtractor {
    pos: Chess,
    error: bool,
    recent: Vec<(u32, bool, String)>,
    last_move: Option<AnnotatedMoveCandidate>,
    collected: Vec<AnnotatedMoveCandidate>,
}

impl PgnCommentExtractor {
    fn recent_snippet(&self, max_plies: usize) -> String {
        let start = self.recent.len().saturating_sub(max_plies);
        let mut parts = Vec::new();
        for (i, (fm, is_w, san)) in self.recent[start..].iter().enumerate() {
            if *is_w {
                parts.push(format!("{fm}. {san}"));
            } else if i == 0 {
                parts.push(format!("{fm}... {san}"));
            } else {
                parts.push(san.clone());
            }
        }
        parts.join(" ")
    }
}

impl Visitor for PgnCommentExtractor {
    type Result = Vec<AnnotatedMoveCandidate>;

    fn header(&mut self, key: &[u8], value: RawHeader<'_>) {
        if key == b"FEN" {
            let fen_s = String::from_utf8_lossy(value.as_bytes());
            if let Ok(p) = parse_fen(&fen_s) {
                self.pos = p;
            } else {
                self.error = true;
            }
        }
    }

    fn end_headers(&mut self) -> Skip {
        Skip(self.error)
    }

    fn begin_variation(&mut self) -> Skip {
        Skip(true)
    }

    fn san(&mut self, san_plus: SanPlus) {
        if self.error || self.collected.len() >= 3 {
            return;
        }
        let fen_before =
            Fen::from_position(self.pos.clone(), EnPassantMode::Legal).to_string();
        let Ok(mv) = san_plus.san.to_move(&self.pos) else {
            self.error = true;
            self.last_move = None;
            return;
        };
        let fm = self.pos.fullmoves().get();
        let is_w = self.pos.turn() == Color::White;
        let uci = UciMove::from_move(&mv, CastlingMode::Standard).to_string();
        let recent_moves = self.recent_snippet(6);
        let mut next_pos = self.pos.clone();
        let san_fmt = SanPlus::from_move_and_play_unchecked(&mut next_pos, &mv);
        self.pos = next_pos;
        self.recent.push((fm, is_w, san_fmt.to_string()));
        if fm >= 3 {
            self.last_move = Some(AnnotatedMoveCandidate {
                fen_before,
                uci,
                recent_moves,
                comment: String::new(),
            });
        } else {
            self.last_move = None;
        }
    }

    fn comment(&mut self, comment: RawComment<'_>) {
        if self.error || self.collected.len() >= 3 {
            self.last_move = None;
            return;
        }
        if let Some(mut cand) = self.last_move.take() {
            let raw = String::from_utf8_lossy(comment.as_bytes());
            if let Some(clean) = clean_pgn_comment(&raw) {
                cand.comment = clean;
                self.collected.push(cand);
            }
        }
    }

    fn end_game(&mut self) -> Self::Result {
        std::mem::take(&mut self.collected)
    }
}

fn extract_waterhorse_candidates(
    path: &Path,
    max_candidates: usize,
) -> Result<Vec<AnnotatedMoveCandidate>, CommentaryError> {
    let f = File::open(path)
        .map_err(|e| CommentaryError::Io(format!("open {}: {e}", path.display())))?;
    let reader = BufReader::new(f);
    let mut out = Vec::with_capacity(max_candidates.min(4096));

    for line_res in reader.lines() {
        if out.len() >= max_candidates {
            break;
        }
        let Ok(line) = line_res else {
            continue;
        };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        let Some(pgn_text) = val["text"].as_str() else {
            continue;
        };
        let mut pgn_reader = BufferedReader::new_cursor(pgn_text.as_bytes());
        let mut visitor = PgnCommentExtractor::default();
        if let Ok(Some(cands)) = pgn_reader.read_game(&mut visitor) {
            out.extend(cands);
        }
    }
    Ok(out)
}

/// Exports strictly out-of-sample Grounded + Raw ChessQA Semantic MC and Pointwise Yes/No
/// SFT rows across all 4 distractor tiers (`[30..100)` of `easy_random`, `keyword`,
/// `piece_stage`, `embedding` = 280 unseen items / 70 unseen positions), asserting 0 FEN
/// overlap with all 30 unique eval FENs in `load_stratified_chessqa_semantic_120()` and
/// `fetch_lichess_puzzles(30)`.
pub fn export_sft_v3_grounded_semantic(
    analyzer: &mut ChessAnalyzer,
    out_path: &Path,
    on_progress: &mut dyn FnMut(&str),
) -> Result<(usize, usize, usize), CommentaryError> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| CommentaryError::Io(format!("mkdir {}: {e}", parent.display())))?;
    }

    let fen_key = |fen: &str| -> String {
        fen.split_whitespace().take(2).collect::<Vec<_>>().join(" ")
    };

    // 1. Build locked eval FEN exclusion set (full FEN + piece-placement/turn key).
    let mut locked_eval_fens: HashSet<String> = HashSet::new();
    for item in load_stratified_chessqa_semantic_120()? {
        locked_eval_fens.insert(item.fen.clone());
        locked_eval_fens.insert(fen_key(&item.fen));
    }
    for p in fetch_lichess_puzzles(30)? {
        locked_eval_fens.insert(p.fen.clone());
        locked_eval_fens.insert(fen_key(&p.fen));
        if let Some((setup_fen, _)) = puzzle_setup_fen_and_solution(&p.fen, &p.moves) {
            locked_eval_fens.insert(setup_fen.clone());
            locked_eval_fens.insert(fen_key(&setup_fen));
        }
    }

    // 2. Fetch unseen [30..100) slices across all 4 tiers (280 items total).
    let tier_specs = [
        ("easy_random", 30usize, "train_chessqa_easy_30_100.json"),
        ("keyword", 130usize, "train_chessqa_keyword_30_100.json"),
        ("piece_stage", 230usize, "train_chessqa_piece_stage_30_100.json"),
        ("embedding", 330usize, "train_chessqa_embedding_30_100.json"),
    ];
    let mut unseen_items: Vec<(String, ChessQaSemanticItem)> = Vec::with_capacity(280);
    for (tier_name, hf_offset, cache_name) in tier_specs {
        on_progress(&format!("Fetching unseen ChessQA {tier_name} [30..100)…"));
        let slice = fetch_chessqa_semantic_slice(hf_offset, 70, cache_name)?;
        for item in slice {
            if locked_eval_fens.contains(&item.fen)
                || locked_eval_fens.contains(&fen_key(&item.fen))
            {
                return Err(CommentaryError::Io(format!(
                    "LEAKAGE BLOCKED: {} overlaps locked eval FEN {}",
                    item.task_id, item.fen
                )));
            }
            unseen_items.push((tier_name.to_string(), item));
        }
    }

    let mut sheet_cache: HashMap<(String, String), (PositionFactSheet, String)> = HashMap::new();
    let mut seen_pw_gold: HashSet<(String, String)> = HashSet::new();
    let mut seen_pw_neg: HashSet<(String, String, String)> = HashSet::new();
    let mut records: Vec<SftExample> = Vec::new();
    let mut mc_grounded_count = 0usize;
    let mut mc_raw_count = 0usize;
    let mut pointwise_count = 0usize;

    let append_no_think = |mut msgs: Vec<ChatMessage>| -> Vec<ChatMessage> {
        if let Some(last_u) = msgs.iter_mut().rev().find(|m| m.role == "user")
            && !last_u.content.contains("/no_think")
        {
            last_u.content.push_str("\n/no_think");
        }
        msgs
    };

    for (idx, (tier_name, item)) in unseen_items.iter().enumerate() {
        let Some(ref uci) = item.played_uci else {
            continue;
        };
        let key = (item.fen.clone(), uci.clone());
        if !sheet_cache.contains_key(&key) {
            on_progress(&format!(
                "Stockfish Factsheet {}/{} ({})…",
                idx + 1,
                unseen_items.len(),
                item.task_id
            ));
            if let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&item.fen, uci) {
                let summary =
                    build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);
                sheet_cache.insert(key.clone(), (sheet, summary));
            }
        }
        let Some((sheet, summary)) = sheet_cache.get(&key) else {
            continue;
        };
        let Ok(pb) = parse_fen(&sheet.fen_before) else {
            continue;
        };
        let Ok(pa) = parse_fen(&sheet.fen_after) else {
            continue;
        };

        let q_mc = format_mc_question(&item.question);
        let opts = parse_semantic_options(&q_mc);
        if opts.len() != 4 {
            continue;
        }

        // A) 2 rotated Grounded MC rows (shift 0 & shift 2) matching exact score_choice_probs format.
        for shift in [0usize, 2usize] {
            let (q_rot, opts_rot, rot_to_orig) = build_rotated_mc_prompt(&q_mc, &opts, shift);
            let Some((gold_rot_letter, _)) = rot_to_orig
                .iter()
                .find(|(_, orig)| orig == &item.correct_answer)
            else {
                continue;
            };
            let audit_rot = format_option_audits_for_prompt(&opts_rot, &pb, &pa, sheet);
            let mut msgs =
                append_no_think(build_semantic_grounded_messages(&q_rot, sheet, summary, &audit_rot.0));
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: format!("FINAL ANSWER: {gold_rot_letter}"),
            });
            records.push(SftExample {
                messages: msgs,
                source: format!("chessqa_v3_mc_grounded:{tier_name}:{}:s{shift}", item.task_id),
                level: "grounded_mc".into(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
            });
            mc_grounded_count += 1;
        }

        // B) 1 Raw MC row (shift 1) so the clean commentary-style prior is also calibrated.
        {
            let (q_rot, _, rot_to_orig) = build_rotated_mc_prompt(&q_mc, &opts, 1);
            if let Some((gold_rot_letter, _)) = rot_to_orig
                .iter()
                .find(|(_, orig)| orig == &item.correct_answer)
            {
                let mut msgs = append_no_think(vec![
                    ChatMessage {
                        role: "system".into(),
                        content: "Answer the chess multiple-choice question briefly. End with 'FINAL ANSWER: X' where X is A, B, C, or D.".into(),
                    },
                    ChatMessage {
                        role: "user".into(),
                        content: q_rot,
                    },
                ]);
                msgs.push(ChatMessage {
                    role: "assistant".into(),
                    content: format!("FINAL ANSWER: {gold_rot_letter}"),
                });
                records.push(SftExample {
                    messages: msgs,
                    source: format!("chessqa_v3_mc_raw:{tier_name}:{}", item.task_id),
                    level: "raw_mc".into(),
                    fen_before: sheet.fen_before.clone(),
                    move_san: sheet.played_move_san.clone(),
                });
                mc_raw_count += 1;
            }
        }

        // C) Grounded Pointwise Yes/No rows: deduplicated gold (2x for class balance) + hard negatives.
        for (letter, txt) in &opts {
            let is_gold = letter == &item.correct_answer;
            let audit = audit_semantic_option(txt, &pb, &pa, sheet);
            let audit_status = format_single_option_audit(&audit);
            if is_gold {
                if seen_pw_gold.insert(key.clone()) {
                    for rep in 0..2 {
                        let mut msgs = append_no_think(build_semantic_pointwise_messages(
                            sheet,
                            summary,
                            txt,
                            &audit_status,
                        ));
                        msgs.push(ChatMessage {
                            role: "assistant".into(),
                            content: "Answer: Yes".into(),
                        });
                        records.push(SftExample {
                            messages: msgs,
                            source: format!("chessqa_v3_pw_yes:{tier_name}:{}:r{rep}", item.task_id),
                            level: "pointwise_yes".into(),
                            fen_before: sheet.fen_before.clone(),
                            move_san: sheet.played_move_san.clone(),
                        });
                        pointwise_count += 1;
                    }
                }
            } else {
                // Keep 1 hard-negative per (position, tier) for easy_random and 2 for harder tiers
                // (keyword/piece_stage/embedding), deduplicating identical option texts.
                let neg_key = (item.fen.clone(), uci.clone(), txt.clone());
                if seen_pw_neg.insert(neg_key) {
                    let mut msgs = append_no_think(build_semantic_pointwise_messages(
                        sheet,
                        summary,
                        txt,
                        &audit_status,
                    ));
                    msgs.push(ChatMessage {
                        role: "assistant".into(),
                        content: "Answer: No".into(),
                    });
                    records.push(SftExample {
                        messages: msgs,
                        source: format!("chessqa_v3_pw_no:{tier_name}:{}:{letter}", item.task_id),
                        level: "pointwise_no".into(),
                        fen_before: sheet.fen_before.clone(),
                        move_san: sheet.played_move_san.clone(),
                    });
                    pointwise_count += 1;
                }
            }
        }
    }

    let mut f = File::create(out_path)
        .map_err(|e| CommentaryError::Io(format!("create {}: {e}", out_path.display())))?;
    for rec in &records {
        let line = serde_json::to_string(rec)
            .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
        writeln!(f, "{line}")
            .map_err(|e| CommentaryError::Io(format!("write {}: {e}", out_path.display())))?;
    }

    Ok((mc_grounded_count, mc_raw_count, pointwise_count))
}

/// Exports strictly out-of-sample symmetric Pairwise Comparison (`BETTER: 1` / `BETTER: 2`)
/// SFT rows from `[30..100)` across all 4 ChessQA Semantic tiers (0 FEN overlap with eval),
/// prioritizing board-clean hard negatives so the model learns fine-grained chess semantics.
pub fn export_sft_v4_pairwise_semantic(
    analyzer: &mut ChessAnalyzer,
    out_path: &Path,
    on_progress: &mut dyn FnMut(&str),
) -> Result<usize, CommentaryError> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| CommentaryError::Io(format!("mkdir {}: {e}", parent.display())))?;
    }

    let fen_key = |fen: &str| -> String {
        fen.split_whitespace().take(2).collect::<Vec<_>>().join(" ")
    };

    let mut locked_eval_fens: HashSet<String> = HashSet::new();
    for item in load_stratified_chessqa_semantic_120()? {
        locked_eval_fens.insert(item.fen.clone());
        locked_eval_fens.insert(fen_key(&item.fen));
    }
    for p in fetch_lichess_puzzles(30)? {
        locked_eval_fens.insert(p.fen.clone());
        locked_eval_fens.insert(fen_key(&p.fen));
        if let Some((setup_fen, _)) = puzzle_setup_fen_and_solution(&p.fen, &p.moves) {
            locked_eval_fens.insert(setup_fen.clone());
            locked_eval_fens.insert(fen_key(&setup_fen));
        }
    }

    let tier_specs = [
        ("easy_random", 30usize, "train_chessqa_easy_30_100.json"),
        ("keyword", 130usize, "train_chessqa_keyword_30_100.json"),
        ("piece_stage", 230usize, "train_chessqa_piece_stage_30_100.json"),
        ("embedding", 330usize, "train_chessqa_embedding_30_100.json"),
    ];
    let mut unseen_items: Vec<(String, ChessQaSemanticItem)> = Vec::with_capacity(280);
    for (tier_name, hf_offset, cache_name) in tier_specs {
        let slice = fetch_chessqa_semantic_slice(hf_offset, 70, cache_name)?;
        for item in slice {
            if locked_eval_fens.contains(&item.fen)
                || locked_eval_fens.contains(&fen_key(&item.fen))
            {
                return Err(CommentaryError::Io(format!(
                    "LEAKAGE BLOCKED: {} overlaps locked eval FEN {}",
                    item.task_id, item.fen
                )));
            }
            unseen_items.push((tier_name.to_string(), item));
        }
    }

    let mut sheet_cache: HashMap<(String, String), (PositionFactSheet, String)> = HashMap::new();
    let mut seen_pairs: HashSet<(String, String, String)> = HashSet::new();
    let mut records: Vec<SftExample> = Vec::new();

    let append_no_think = |mut msgs: Vec<ChatMessage>| -> Vec<ChatMessage> {
        if let Some(last_u) = msgs.iter_mut().rev().find(|m| m.role == "user")
            && !last_u.content.contains("/no_think")
        {
            last_u.content.push_str("\n/no_think");
        }
        msgs
    };

    for (idx, (tier_name, item)) in unseen_items.iter().enumerate() {
        let Some(ref uci) = item.played_uci else {
            continue;
        };
        let key = (item.fen.clone(), uci.clone());
        if !sheet_cache.contains_key(&key) {
            on_progress(&format!(
                "Stockfish Factsheet {}/{} ({})…",
                idx + 1,
                unseen_items.len(),
                item.task_id
            ));
            if let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&item.fen, uci) {
                let summary =
                    build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);
                sheet_cache.insert(key.clone(), (sheet, summary));
            }
        }
        let Some((sheet, summary)) = sheet_cache.get(&key) else {
            continue;
        };
        let Ok(pb) = parse_fen(&sheet.fen_before) else {
            continue;
        };
        let Ok(pa) = parse_fen(&sheet.fen_after) else {
            continue;
        };

        let q_mc = format_mc_question(&item.question);
        let opts = parse_semantic_options(&q_mc);
        if opts.len() != 4 {
            continue;
        }
        let Some((_, gold_txt)) = opts.iter().find(|(l, _)| l == &item.correct_answer) else {
            continue;
        };
        let gold_audit = audit_semantic_option(gold_txt, &pb, &pa, sheet);
        let gold_status = format_single_option_audit(&gold_audit);

        // Sort distractors by fewest contradictions first (hardest, board-clean distractors first).
        let mut dists: Vec<(&str, &str, usize, String)> = opts
            .iter()
            .filter(|(l, _)| l != &item.correct_answer)
            .map(|(l, txt)| {
                let a = audit_semantic_option(txt, &pb, &pa, sheet);
                let c = a.contradictions.len();
                let st = format_single_option_audit(&a);
                (l.as_str(), txt.as_str(), c, st)
            })
            .collect();
        dists.sort_by_key(|(_, _, c, _)| *c);

        // Take up to 2 hardest distractors per tier item (4 symmetric rows per item).
        let max_d = if tier_name == "easy_random" { 1 } else { 2 };
        for (d_letter, d_txt, _, d_status) in dists.into_iter().take(max_d) {
            if !seen_pairs.insert((item.fen.clone(), uci.clone(), d_txt.to_string())) {
                continue;
            }
            // Forward: Option 1 = gold, Option 2 = distractor -> BETTER: 1
            let mut fwd = append_no_think(build_semantic_pairwise_messages(
                sheet,
                summary,
                gold_txt,
                &gold_status,
                d_txt,
                &d_status,
            ));
            fwd.push(ChatMessage {
                role: "assistant".into(),
                content: "BETTER: 1".into(),
            });
            records.push(SftExample {
                messages: fwd,
                source: format!("chessqa_v4_pair_1:{tier_name}:{}:{d_letter}", item.task_id),
                level: "pairwise_1".into(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
            });

            // Reverse: Option 1 = distractor, Option 2 = gold -> BETTER: 2
            let mut rev = append_no_think(build_semantic_pairwise_messages(
                sheet,
                summary,
                d_txt,
                &d_status,
                gold_txt,
                &gold_status,
            ));
            rev.push(ChatMessage {
                role: "assistant".into(),
                content: "BETTER: 2".into(),
            });
            records.push(SftExample {
                messages: rev,
                source: format!("chessqa_v4_pair_2:{tier_name}:{}:{d_letter}", item.task_id),
                level: "pairwise_2".into(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
            });
        }
    }

    let mut f = File::create(out_path)
        .map_err(|e| CommentaryError::Io(format!("create {}: {e}", out_path.display())))?;
    for rec in &records {
        let line = serde_json::to_string(rec)
            .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
        writeln!(f, "{line}")
            .map_err(|e| CommentaryError::Io(format!("write {}: {e}", out_path.display())))?;
    }

    Ok(records.len())
}

#[derive(Deserialize)]
struct SyntheticSemanticItem {
    task_id: String,
    tier: String,
    fen: String,
    move_san: String,
    question: String,
    correct_answer: String,
}

/// Enriches `data/sft_v5/waterhorse_synthetic_semantic.json` with live Stockfish 19
/// `PositionFactSheet`s and deterministic board audits, emitting Grounded MC, balanced
/// Pointwise Yes/No, and Symmetric Pairwise (`BETTER: 1`/`BETTER: 2`) SFT rows with
/// strictly 0 FEN overlap against all locked eval FENs.
pub fn export_sft_v5_synthetic_semantic(
    analyzer: &mut ChessAnalyzer,
    in_path: &Path,
    out_path: &Path,
    on_progress: &mut dyn FnMut(&str),
) -> Result<(usize, usize, usize), CommentaryError> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| CommentaryError::Io(format!("mkdir {}: {e}", parent.display())))?;
    }
    let raw = fs::read_to_string(in_path)
        .map_err(|e| CommentaryError::Io(format!("read {}: {e}", in_path.display())))?;
    let items: Vec<SyntheticSemanticItem> = serde_json::from_str(&raw)
        .map_err(|e| CommentaryError::Serialization(e.to_string()))?;

    let fen_key = |fen: &str| -> String {
        fen.split_whitespace().take(2).collect::<Vec<_>>().join(" ")
    };

    let mut locked_eval_fens: HashSet<String> = HashSet::new();
    for item in load_stratified_chessqa_semantic_120()? {
        locked_eval_fens.insert(item.fen.clone());
        locked_eval_fens.insert(fen_key(&item.fen));
    }
    for p in fetch_lichess_puzzles(30)? {
        locked_eval_fens.insert(p.fen.clone());
        locked_eval_fens.insert(fen_key(&p.fen));
        if let Some((setup_fen, _)) = puzzle_setup_fen_and_solution(&p.fen, &p.moves) {
            locked_eval_fens.insert(setup_fen.clone());
            locked_eval_fens.insert(fen_key(&setup_fen));
        }
    }

    let append_no_think = |mut msgs: Vec<ChatMessage>| -> Vec<ChatMessage> {
        if let Some(last_u) = msgs.iter_mut().rev().find(|m| m.role == "user")
            && !last_u.content.contains("/no_think")
        {
            last_u.content.push_str("\n/no_think");
        }
        msgs
    };

    let mut sheet_cache: HashMap<(String, String), (PositionFactSheet, String)> = HashMap::new();
    let mut seen_pw_gold: HashSet<(String, String)> = HashSet::new();
    let mut pw_neg_count: HashMap<(String, String), usize> = HashMap::new();
    let mut seen_pw_neg: HashSet<(String, String, String)> = HashSet::new();
    let mut seen_pairs: HashSet<(String, String, String)> = HashSet::new();

    let mut records: Vec<SftExample> = Vec::new();
    let mut mc_cnt = 0usize;
    let mut pw_cnt = 0usize;
    let mut pair_cnt = 0usize;
    let mut analyzed_unique = 0usize;

    for item in &items {
        if locked_eval_fens.contains(&item.fen) || locked_eval_fens.contains(&fen_key(&item.fen)) {
            return Err(CommentaryError::Io(format!(
                "LEAKAGE BLOCKED: {} overlaps locked eval FEN {}",
                item.task_id, item.fen
            )));
        }
        let Ok(pb) = parse_fen(&item.fen) else {
            continue;
        };
        let clean_san = item.move_san.trim().trim_end_matches(['+', '#', '!', '?']);
        let Ok(san) = clean_san.parse::<San>() else {
            continue;
        };
        let Ok(mv) = san.to_move(&pb) else {
            continue;
        };
        let uci = UciMove::from_move(&mv, CastlingMode::Standard).to_string();
        let key = (item.fen.clone(), uci.clone());

        if !sheet_cache.contains_key(&key) {
            analyzed_unique += 1;
            if analyzed_unique % 20 == 1 {
                on_progress(&format!(
                    "Stockfish Factsheet {analyzed_unique} ({} {})…",
                    item.task_id, item.move_san
                ));
            }
            if let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&item.fen, &uci) {
                let summary =
                    build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);
                sheet_cache.insert(key.clone(), (sheet, summary));
            }
        }
        let Some((sheet, summary)) = sheet_cache.get(&key) else {
            continue;
        };
        let Ok(pa) = parse_fen(&sheet.fen_after) else {
            continue;
        };

        let q_mc = format_mc_question(&item.question);
        let opts = parse_semantic_options(&q_mc);
        if opts.len() != 4 {
            continue;
        }
        let Some((_, gold_txt)) = opts.iter().find(|(l, _)| l == &item.correct_answer) else {
            continue;
        };
        let gold_audit = audit_semantic_option(gold_txt, &pb, &pa, sheet);
        let gold_status = format_single_option_audit(&gold_audit);

        // 1. Grounded MC row (exact inference prompt format)
        let audit_all = format_option_audits_for_prompt(&opts, &pb, &pa, sheet);
        let mut mc_msgs =
            append_no_think(build_semantic_grounded_messages(&q_mc, sheet, summary, &audit_all.0));
        mc_msgs.push(ChatMessage {
            role: "assistant".into(),
            content: format!("FINAL ANSWER: {}", item.correct_answer),
        });
        records.push(SftExample {
            messages: mc_msgs,
            source: format!("wh_v5_mc:{}:{}", item.tier, item.task_id),
            level: "grounded_mc".into(),
            fen_before: sheet.fen_before.clone(),
            move_san: sheet.played_move_san.clone(),
        });
        mc_cnt += 1;

        // 2. Balanced Pointwise Yes/No (2x Yes per unique position + up to 2 hardest No per unique position)
        if seen_pw_gold.insert(key.clone()) {
            for rep in 0..2 {
                let mut yes_msgs = append_no_think(build_semantic_pointwise_messages(
                    sheet,
                    summary,
                    gold_txt,
                    &gold_status,
                ));
                yes_msgs.push(ChatMessage {
                    role: "assistant".into(),
                    content: "Answer: Yes".into(),
                });
                records.push(SftExample {
                    messages: yes_msgs,
                    source: format!("wh_v5_pw_yes:{}:r{rep}", item.task_id),
                    level: "pointwise_yes".into(),
                    fen_before: sheet.fen_before.clone(),
                    move_san: sheet.played_move_san.clone(),
                });
                pw_cnt += 1;
            }
        }

        // Sort distractors by fewest contradictions first (hardest board-clean distractors first).
        let mut dists: Vec<(&str, &str, usize, String)> = opts
            .iter()
            .filter(|(l, _)| l != &item.correct_answer)
            .map(|(l, txt)| {
                let a = audit_semantic_option(txt, &pb, &pa, sheet);
                let c = a.contradictions.len();
                let st = format_single_option_audit(&a);
                (l.as_str(), txt.as_str(), c, st)
            })
            .collect();
        dists.sort_by_key(|(_, _, c, _)| *c);

        if item.tier == "embedding" || item.tier == "piece_stage" {
            for (d_letter, d_txt, _, d_status) in &dists {
                let cur_n = pw_neg_count.get(&key).copied().unwrap_or(0);
                if cur_n < 2 && seen_pw_neg.insert((item.fen.clone(), uci.clone(), (*d_txt).to_string())) {
                    let mut no_msgs = append_no_think(build_semantic_pointwise_messages(
                        sheet,
                        summary,
                        d_txt,
                        d_status,
                    ));
                    no_msgs.push(ChatMessage {
                        role: "assistant".into(),
                        content: "Answer: No".into(),
                    });
                    records.push(SftExample {
                        messages: no_msgs,
                        source: format!("wh_v5_pw_no:{}:{}:{d_letter}", item.tier, item.task_id),
                        level: "pointwise_no".into(),
                        fen_before: sheet.fen_before.clone(),
                        move_san: sheet.played_move_san.clone(),
                    });
                    *pw_neg_count.entry(key.clone()).or_insert(0) += 1;
                    pw_cnt += 1;
                    break;
                }
            }

            // 3. Symmetric Pairwise (1 hardest distractor per embedding/piece_stage item -> BETTER: 1 & BETTER: 2)
            if let Some((d_letter, d_txt, _, d_status)) = dists.first()
                && seen_pairs.insert((item.fen.clone(), uci.clone(), (*d_txt).to_string()))
            {
                let mut fwd = append_no_think(build_semantic_pairwise_messages(
                    sheet,
                    summary,
                    gold_txt,
                    &gold_status,
                    d_txt,
                    d_status,
                ));
                fwd.push(ChatMessage {
                    role: "assistant".into(),
                    content: "BETTER: 1".into(),
                });
                records.push(SftExample {
                    messages: fwd,
                    source: format!("wh_v5_pair_1:{}:{}:{d_letter}", item.tier, item.task_id),
                    level: "pairwise_1".into(),
                    fen_before: sheet.fen_before.clone(),
                    move_san: sheet.played_move_san.clone(),
                });

                let mut rev = append_no_think(build_semantic_pairwise_messages(
                    sheet,
                    summary,
                    d_txt,
                    d_status,
                    gold_txt,
                    &gold_status,
                ));
                rev.push(ChatMessage {
                    role: "assistant".into(),
                    content: "BETTER: 2".into(),
                });
                records.push(SftExample {
                    messages: rev,
                    source: format!("wh_v5_pair_2:{}:{}:{d_letter}", item.tier, item.task_id),
                    level: "pairwise_2".into(),
                    fen_before: sheet.fen_before.clone(),
                    move_san: sheet.played_move_san.clone(),
                });
                pair_cnt += 2;
            }
        }
    }

    let mut f = File::create(out_path)
        .map_err(|e| CommentaryError::Io(format!("create {}: {e}", out_path.display())))?;
    for rec in &records {
        let line = serde_json::to_string(rec)
            .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
        writeln!(f, "{line}")
            .map_err(|e| CommentaryError::Io(format!("write {}: {e}", out_path.display())))?;
    }

    Ok((mc_cnt, pw_cnt, pair_cnt))
}

#[derive(Serialize)]
struct OrpoPairRecord {
    prompt_messages: Vec<ChatMessage>,
    chosen: String,
    rejected: String,
    chosen_source: String,
    violation_reasons: Vec<String>,
    puzzle_id: String,
    fen_before: String,
    move_san: String,
    level: String,
}

/// Mines strictly out-of-sample `(chosen, rejected)` preference pairs for ORPO/DPO by
/// sampling `ChessCommNet-Qwen3-8B-FT-v3` at `temp = 0.75` on unseen Lichess puzzles
/// (`offset >= 50`) and scoring every candidate with full `ACT-Eval` (`verify_commentary`
/// + `verify_polish_against_draft`). Enforces 0 FEN overlap against all locked eval FENs.
pub fn export_act_eval_orpo_pairs(
    analyzer: &mut ChessAnalyzer,
    llm: &EmbeddedLlm,
    max_puzzles: usize,
    target_pairs: usize,
    out_path: &Path,
    on_progress: &mut dyn FnMut(&str),
) -> Result<(usize, usize, usize), CommentaryError> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| CommentaryError::Io(format!("mkdir {}: {e}", parent.display())))?;
    }

    let fen_key = |fen: &str| -> String {
        fen.split_whitespace().take(2).collect::<Vec<_>>().join(" ")
    };

    let mut locked_eval_fens: HashSet<String> = HashSet::new();
    for item in load_stratified_chessqa_semantic_120()? {
        locked_eval_fens.insert(item.fen.clone());
        locked_eval_fens.insert(fen_key(&item.fen));
    }
    for p in fetch_lichess_puzzles(30)? {
        locked_eval_fens.insert(p.fen.clone());
        locked_eval_fens.insert(fen_key(&p.fen));
        if let Some((setup_fen, _)) = puzzle_setup_fen_and_solution(&p.fen, &p.moves) {
            locked_eval_fens.insert(setup_fen.clone());
            locked_eval_fens.insert(fen_key(&setup_fen));
        }
    }

    let puzzles = fetch_lichess_puzzles_slice(50, max_puzzles.min(300), "train_lichess_puzzles_o50.json")?;
    let levels = [
        CoachingLevel::Club1500,
        CoachingLevel::Master2200,
        CoachingLevel::Beginner800,
    ];

    let mut pairs: Vec<OrpoPairRecord> = Vec::new();
    let mut llm_chosen_cnt = 0usize;
    let mut draft_chosen_cnt = 0usize;
    let mut scanned = 0usize;

    for (idx, item) in puzzles.iter().enumerate() {
        if pairs.len() >= target_pairs {
            break;
        }
        let Some((fen_puzzle, sol_uci)) = puzzle_setup_fen_and_solution(&item.fen, &item.moves) else {
            continue;
        };
        if locked_eval_fens.contains(&item.fen)
            || locked_eval_fens.contains(&fen_key(&item.fen))
            || locked_eval_fens.contains(&fen_puzzle)
            || locked_eval_fens.contains(&fen_key(&fen_puzzle))
        {
            continue;
        }
        let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&fen_puzzle, &sol_uci) else {
            continue;
        };
        scanned += 1;
        let level = levels[idx % levels.len()];
        let draft = build_causal_commentary_draft(&sheet, level, None, None);
        if !verify_commentary(&draft, &sheet).passed {
            continue;
        }

        let mut polish_msgs = crate::prompt::build_polish_messages(&draft, &sheet, level);
        if let Some(last_u) = polish_msgs.iter_mut().rev().find(|m| m.role == "user")
            && !last_u.content.contains("/no_think")
        {
            last_u.content.push_str("\n/no_think");
        }

        let mut passed_cands: Vec<String> = Vec::new();
        let mut failed_cands: Vec<(String, Vec<String>)> = Vec::new();

        // Sample up to 4 completions (sharing 100% of the prompt KV prefix -> fast!).
        // First try slightly warmer sampling (0.75) to surface real ACT-Eval failure modes.
        for sample_i in 0..4 {
            let temp = if sample_i == 0 { 0.45 } else { 0.80 };
            let Ok(raw) = llm.complete_with_options(&polish_msgs, 160, temp, false, &|| false) else {
                continue;
            };
            let cand = raw.trim().to_string();
            if cand.is_empty() {
                continue;
            }
            let r1 = verify_commentary(&cand, &sheet);
            let r2 = crate::verifier::verify_polish_against_draft(&cand, &draft, &sheet);
            if r1.passed && r2.passed {
                if !passed_cands.contains(&cand) {
                    passed_cands.push(cand);
                }
            } else {
                let mut reasons: Vec<String> = r1
                    .violations
                    .into_iter()
                    .chain(r2.violations)
                    .map(|v| format!("{:?}: {}", v.kind, v.reason))
                    .collect();
                reasons.truncate(3);
                if !failed_cands.iter().any(|(c, _)| c == &cand) {
                    failed_cands.push((cand, reasons));
                }
            }
            // Early stop once we have at least 1 natural PASS and 1 real FAIL!
            if !passed_cands.is_empty() && !failed_cands.is_empty() {
                break;
            }
        }

        if let Some((rej, reasons)) = failed_cands.into_iter().next() {
            let (chosen, chosen_source) = if let Some(pass_txt) = passed_cands.into_iter().next() {
                llm_chosen_cnt += 1;
                (pass_txt, "llm_pass".to_string())
            } else if draft_chosen_cnt * 3 <= llm_chosen_cnt.max(4) {
                draft_chosen_cnt += 1;
                (draft.clone(), "verified_draft".to_string())
            } else {
                continue;
            };

            pairs.push(OrpoPairRecord {
                prompt_messages: polish_msgs,
                chosen,
                rejected: rej,
                chosen_source,
                violation_reasons: reasons,
                puzzle_id: item.puzzle_id.clone(),
                fen_before: sheet.fen_before.clone(),
                move_san: sheet.played_move_san.clone(),
                level: level.label().to_string(),
            });
        }

        if scanned % 10 == 0 || pairs.len() == target_pairs {
            on_progress(&format!(
                "Scanned {scanned}/{} puzzles -> {} ORPO pairs (llm_pass={llm_chosen_cnt}, draft={draft_chosen_cnt})",
                puzzles.len(),
                pairs.len()
            ));
        }
    }

    let mut f = File::create(out_path)
        .map_err(|e| CommentaryError::Io(format!("create {}: {e}", out_path.display())))?;
    for rec in &pairs {
        let line = serde_json::to_string(rec)
            .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
        writeln!(f, "{line}")
            .map_err(|e| CommentaryError::Io(format!("write {}: {e}", out_path.display())))?;
    }

    Ok((pairs.len(), llm_chosen_cnt, draft_chosen_cnt))
}

/// Extracts the exact critical position FEN after Lichess `Moves[0]` for offline inspection/tests.
pub fn puzzle_setup_fen_and_solution(fen: &str, moves: &[String]) -> Option<(String, String)> {
    if moves.len() < 2 {
        return None;
    }
    let setup_fen = apply_uci_to_fen(fen, &moves[0])?;
    Some((setup_fen, moves[1].clone()))
}

pub fn build_factsheet_for_puzzle(
    analyzer: &mut ChessAnalyzer,
    puzzle: &LichessPuzzleItem,
) -> Option<PositionFactSheet> {
    let (fen_before, sol_uci) = puzzle_setup_fen_and_solution(&puzzle.fen, &puzzle.moves)?;
    let analysis_before = analyzer.analyze_position(&fen_before, 3).ok()?;
    let fen_after = apply_uci_to_fen(&fen_before, &sol_uci)?;
    let after_a = analyzer.analyze_position(&fen_after, 1).ok()?;
    let eval_after = after_a
        .best_pv()
        .map(|pv| pv.score)
        .unwrap_or(EvalScore::Centipawns(0));
    let after_pv = after_a
        .best_pv()
        .map(|pv| pv.san_moves.clone())
        .unwrap_or_default();
    build_factsheet_with_context(
        &fen_before,
        &sol_uci,
        &analysis_before,
        eval_after,
        after_pv,
        String::new(),
    )
    .ok()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GmBookCandidate {
    pub fen_before: String,
    pub uci: String,
    #[serde(default)]
    pub san: String,
    pub comment: String,
    #[serde(default)]
    pub book_title: String,
    #[serde(default)]
    pub game_idx: usize,
    #[serde(default)]
    pub ply: usize,
    #[serde(default)]
    pub source: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifiedGmRecord {
    pub fen_before: String,
    pub uci: String,
    pub san: String,
    pub book_title: String,
    pub source: String,
    pub ply: usize,
    pub comment: String,
    pub factsheet_summary: String,
    pub eval_before_cp: i32,
    pub eval_after_cp: i32,
    pub move_quality: String,
    pub act_eval_passed: bool,
}

#[derive(Clone, Debug)]
pub struct GmCorpusVerifyConfig {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub sft_output_path: PathBuf,
    pub stockfish_path: Option<PathBuf>,
    pub depth: u32,
    pub workers: usize,
    pub limit: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GmCorpusVerifyStats {
    pub total_input: usize,
    pub parse_errors: usize,
    pub rejected_eval_overlap: usize,
    pub rejected_illegal_move: usize,
    pub rejected_engine_error: usize,
    pub rejected_act_eval: usize,
    pub passed: usize,
    pub pass_rate_pct: f32,
    pub eval_overlap_keys_loaded: usize,
    pub depth: u32,
    pub workers: usize,
    pub elapsed_secs: f64,
    pub violation_breakdown: BTreeMap<String, usize>,
    pub source_breakdown: BTreeMap<String, usize>,
}

fn fen_4field_key(fen: &str) -> String {
    fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
}

fn eval_score_to_cp(score: EvalScore) -> i32 {
    match score {
        EvalScore::Centipawns(cp) => cp,
        EvalScore::Mate(m) => {
            if m > 0 {
                10_000 - m.saturating_mul(10)
            } else {
                -10_000 - m.saturating_mul(10)
            }
        }
    }
}

/// Loads 4-field FEN keys from `load_stratified_chessqa_semantic_120()` and
/// `data/sft_books/locked_eval_fens.json` (if present) for strict 0 eval overlap.
pub fn load_locked_eval_fen_keys() -> Result<HashSet<String>, CommentaryError> {
    let mut keys = HashSet::new();
    for item in load_stratified_chessqa_semantic_120()? {
        let k = fen_4field_key(&item.fen);
        if !k.is_empty() {
            keys.insert(k);
        }
    }
    let extra_path = workspace_data_root().join("sft_books").join("locked_eval_fens.json");
    if extra_path.is_file() {
        let raw = fs::read_to_string(&extra_path)
            .map_err(|e| CommentaryError::Io(format!("read {}: {e}", extra_path.display())))?;
        let fens: Vec<String> = serde_json::from_str(&raw)
            .map_err(|e| CommentaryError::Serialization(format!("parse {}: {e}", extra_path.display())))?;
        for fen in fens {
            let k = fen_4field_key(&fen);
            if !k.is_empty() {
                keys.insert(k);
            }
        }
    }
    Ok(keys)
}

#[derive(Default)]
struct WorkerVerifyOutput {
    verified: Vec<VerifiedGmRecord>,
    sft_rows: Vec<SftExample>,
    rejected_engine_error: usize,
    rejected_act_eval: usize,
    violations: BTreeMap<String, usize>,
    sources: BTreeMap<String, usize>,
}

fn spawn_worker_analyzer(
    stockfish_path: Option<&Path>,
    depth: u32,
) -> Result<ChessAnalyzer, CommentaryError> {
    let resolved_bin = stockfish_path
        .map(Path::to_path_buf)
        .or_else(chess_engine::find_stockfish_binary);
    if let Some(bin) = resolved_bin {
        let engine_cfg = chess_engine::EngineConfig {
            binary_path: Some(bin),
            threads: 1,
            hash_mb: 64,
            multi_pv: 3,
            depth: depth.max(1),
            movetime_ms: 2_000,
        };
        ChessAnalyzer::from_uci(engine_cfg).map_err(|e| CommentaryError::Io(e.to_string()))
    } else {
        Ok(ChessAnalyzer::builtin())
    }
}

/// Verifies raw GM book candidates against a supplied 4-field eval FEN exclusion set,
/// `shakmaty` legality, parallel Stockfish 19 factsheet analysis, and `ACT-Eval`.
pub fn verify_gm_book_corpus(
    cfg: &GmCorpusVerifyConfig,
    on_progress: &mut dyn FnMut(&str),
) -> Result<GmCorpusVerifyStats, CommentaryError> {
    let t0 = Instant::now();
    let locked_keys = load_locked_eval_fen_keys()?;
    on_progress(&format!(
        "Loaded {} locked eval 4-field FEN keys for 0-overlap guard.",
        locked_keys.len()
    ));

    let in_file = File::open(&cfg.input_path)
        .map_err(|e| CommentaryError::Io(format!("open {}: {e}", cfg.input_path.display())))?;
    let reader = BufReader::new(in_file);

    let mut stats = GmCorpusVerifyStats {
        eval_overlap_keys_loaded: locked_keys.len(),
        depth: cfg.depth.max(1),
        workers: cfg.workers.max(1),
        ..Default::default()
    };

    let mut eligible: Vec<GmBookCandidate> = Vec::new();
    for line_res in reader.lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                stats.parse_errors += 1;
                on_progress(&format!("I/O error reading line: {e}"));
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if cfg.limit > 0 && stats.total_input >= cfg.limit {
            break;
        }
        stats.total_input += 1;

        let mut cand: GmBookCandidate = match serde_json::from_str(trimmed) {
            Ok(c) => c,
            Err(_) => {
                stats.parse_errors += 1;
                continue;
            }
        };

        // 1. 0 Eval Overlap Guard (4-field FEN key).
        let key4 = fen_4field_key(&cand.fen_before);
        if key4.is_empty() || locked_keys.contains(&key4) {
            stats.rejected_eval_overlap += 1;
            continue;
        }

        // 2. Move Legality check via shakmaty.
        let Ok(pos) = parse_fen(&cand.fen_before) else {
            stats.rejected_illegal_move += 1;
            continue;
        };
        let Ok(uci_mv) = cand.uci.trim().parse::<UciMove>() else {
            stats.rejected_illegal_move += 1;
            continue;
        };
        let Ok(legal_mv) = uci_mv.to_move(&pos) else {
            stats.rejected_illegal_move += 1;
            continue;
        };
        if cand.san.trim().is_empty() {
            cand.san = SanPlus::from_move(pos, &legal_mv).to_string();
        }
        eligible.push(cand);
    }

    on_progress(&format!(
        "Pre-filtered {} input rows -> {} eligible (overlap={}, illegal={}, parse_err={}).",
        stats.total_input,
        eligible.len(),
        stats.rejected_eval_overlap,
        stats.rejected_illegal_move,
        stats.parse_errors
    ));

    let num_workers = cfg.workers.max(1).min(eligible.len().max(1));
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let done_cnt = std::sync::atomic::AtomicUsize::new(0);
    let total_eligible = eligible.len();
    let sf_path_ref = cfg.stockfish_path.as_deref();
    let depth = cfg.depth.max(1);

    let worker_outputs: Vec<Result<WorkerVerifyOutput, CommentaryError>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..num_workers)
            .map(|wid| {
                let next_idx = &next_idx;
                let done_cnt = &done_cnt;
                let eligible = &eligible;
                s.spawn(move || -> Result<WorkerVerifyOutput, CommentaryError> {
                    let mut analyzer = spawn_worker_analyzer(sf_path_ref, depth)?;
                    let mut out = WorkerVerifyOutput::default();
                    loop {
                        let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= eligible.len() {
                            break;
                        }
                        let cand = &eligible[idx];
                        let sheet = match analyzer
                            .analyze_move_and_build_factsheet(&cand.fen_before, cand.uci.trim())
                        {
                            Ok(sh) => sh,
                            Err(_) => {
                                out.rejected_engine_error += 1;
                                continue;
                            }
                        };

                        let comment_trimmed = cand.comment.trim();
                        let report = verify_commentary(comment_trimmed, &sheet);
                        if report.passed {
                            let summary = build_causal_commentary_draft(
                                &sheet,
                                CoachingLevel::Master2200,
                                None,
                                None,
                            );
                            let source_tag = if cand.source.trim().is_empty() {
                                "gm_book".to_string()
                            } else {
                                cand.source.trim().to_string()
                            };
                            *out.sources.entry(source_tag.clone()).or_insert(0) += 1;

                            let book_label = if cand.book_title.trim().is_empty() {
                                "unknown".to_string()
                            } else {
                                cand.book_title.trim().to_string()
                            };
                            let san_out = if cand.san.trim().is_empty() {
                                sheet.played_move_san.clone()
                            } else {
                                cand.san.trim().to_string()
                            };

                            out.verified.push(VerifiedGmRecord {
                                fen_before: sheet.fen_before.clone(),
                                uci: sheet.played_move_uci.clone(),
                                san: san_out.clone(),
                                book_title: book_label.clone(),
                                source: source_tag.clone(),
                                ply: cand.ply,
                                comment: comment_trimmed.to_string(),
                                factsheet_summary: summary,
                                eval_before_cp: eval_score_to_cp(sheet.eval_before),
                                eval_after_cp: eval_score_to_cp(sheet.eval_after),
                                move_quality: sheet.move_quality.label().to_string(),
                                act_eval_passed: true,
                            });

                            let mut msgs = crate::prompt::build_commentary_messages(
                                &sheet,
                                CoachingLevel::Master2200,
                            );
                            if let Some(last_u) = msgs.iter_mut().rev().find(|m| m.role == "user")
                                && !last_u.content.contains("/no_think")
                            {
                                last_u.content.push_str("\n/no_think");
                            }
                            msgs.push(ChatMessage {
                                role: "assistant".into(),
                                content: comment_trimmed.to_string(),
                            });
                            out.sft_rows.push(SftExample {
                                messages: msgs,
                                source: format!("{source_tag}:{book_label}:{}:{}", cand.game_idx, cand.ply),
                                level: "2200+".to_string(),
                                fen_before: sheet.fen_before.clone(),
                                move_san: sheet.played_move_san.clone(),
                            });
                        } else {
                            out.rejected_act_eval += 1;
                            for v in report.violations {
                                let k = format!("{:?}", v.kind);
                                *out.violations.entry(k).or_insert(0) += 1;
                            }
                        }

                        let done = done_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        if done % 50 == 0 || done == total_eligible {
                            eprintln!(
                                "[verify-gm-corpus] progress {done}/{total_eligible} (worker {wid})"
                            );
                        }
                    }
                    Ok(out)
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| CommentaryError::Io("worker thread panicked".into()))?
            })
            .collect()
    });

    // Ensure parent directories exist for outputs.
    for path in [&cfg.output_path, &cfg.sft_output_path] {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| CommentaryError::Io(format!("mkdir {}: {e}", parent.display())))?;
        }
    }

    let mut out_f = File::create(&cfg.output_path)
        .map_err(|e| CommentaryError::Io(format!("create {}: {e}", cfg.output_path.display())))?;
    let mut sft_f = File::create(&cfg.sft_output_path).map_err(|e| {
        CommentaryError::Io(format!("create {}: {e}", cfg.sft_output_path.display()))
    })?;

    for res in worker_outputs {
        let wo = res?;
        stats.rejected_engine_error += wo.rejected_engine_error;
        stats.rejected_act_eval += wo.rejected_act_eval;
        for (k, v) in wo.violations {
            *stats.violation_breakdown.entry(k).or_insert(0) += v;
        }
        for (k, v) in wo.sources {
            *stats.source_breakdown.entry(k).or_insert(0) += v;
        }
        for rec in wo.verified {
            let line = serde_json::to_string(&rec)
                .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
            writeln!(out_f, "{line}")
                .map_err(|e| CommentaryError::Io(format!("write {}: {e}", cfg.output_path.display())))?;
            stats.passed += 1;
        }
        for sft in wo.sft_rows {
            let line = serde_json::to_string(&sft)
                .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
            writeln!(sft_f, "{line}").map_err(|e| {
                CommentaryError::Io(format!("write {}: {e}", cfg.sft_output_path.display()))
            })?;
        }
    }

    stats.pass_rate_pct = pct(stats.passed, total_eligible);
    stats.elapsed_secs = t0.elapsed().as_secs_f64();

    let stats_path = PathBuf::from(format!("{}.stats.json", cfg.output_path.display()));
    let stats_json = serde_json::to_string_pretty(&stats)
        .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
    fs::write(&stats_path, stats_json)
        .map_err(|e| CommentaryError::Io(format!("write {}: {e}", stats_path.display())))?;

    on_progress(&format!(
        "Done in {:.2}s: {}/{} passed ACT-Eval ({:.1}%). Stats saved to {}",
        stats.elapsed_secs,
        stats.passed,
        total_eligible,
        stats.pass_rate_pct,
        stats_path.display()
    ));

    Ok(stats)
}

#[derive(Clone, Debug)]
pub struct GmMcPwConfig {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub stockfish_path: Option<PathBuf>,
    pub count: usize,
    pub depth: u32,
    pub workers: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GmMcPwStats {
    pub input_rows: usize,
    pub rich_pool_rows: usize,
    pub excluded_eval_or_valid: usize,
    pub candidate_targets_attempted: usize,
    pub selected_targets: usize,
    pub skipped_engine_error: usize,
    pub skipped_target_contradiction: usize,
    pub skipped_insufficient_distractors: usize,
    pub total_rows_written: usize,
    pub mc_grounded_rows: usize,
    pub mc_raw_rows: usize,
    pub pw_yes_rows: usize,
    pub pw_no_rows: usize,
    pub distractor_board_clean: usize,
    pub distractor_contradicted: usize,
    pub distractor_clean_pct: f32,
    pub stage_opening: usize,
    pub stage_middlegame: usize,
    pub stage_endgame: usize,
    pub eval_overlap_keys_loaded: usize,
    pub valid_v3_keys_loaded: usize,
    pub output_eval_overlap_count: usize,
    pub max_targets_per_book: usize,
    pub distinct_books_used: usize,
    pub depth: u32,
    pub workers: usize,
    pub elapsed_secs: f64,
}

fn gm_game_stage(ply: usize) -> &'static str {
    if ply <= 16 {
        "opening"
    } else if ply <= 50 {
        "middlegame"
    } else {
        "endgame"
    }
}

fn gm_moved_piece_kind(san: &str, fen_before: &str, uci: &str) -> char {
    let trimmed = san.trim();
    if trimmed.starts_with("O-O") || trimmed.starts_with("0-0") {
        return 'K';
    }
    if let Some(first) = trimmed.chars().next()
        && matches!(first, 'K' | 'Q' | 'R' | 'B' | 'N')
    {
        return first;
    }
    if let Ok(pos) = parse_fen(fen_before)
        && let Ok(uci_mv) = uci.trim().parse::<UciMove>()
        && let Ok(mv) = uci_mv.to_move(&pos)
    {
        return match mv.role() {
            shakmaty::Role::Pawn => 'P',
            shakmaty::Role::Knight => 'N',
            shakmaty::Role::Bishop => 'B',
            shakmaty::Role::Rook => 'R',
            shakmaty::Role::Queen => 'Q',
            shakmaty::Role::King => 'K',
        };
    }
    'P'
}

fn slug_book_name(title: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('_');
            last_dash = true;
        }
        if out.len() >= 28 {
            break;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "gm_book".to_string()
    } else {
        out
    }
}

fn det_mix(seed: usize, idx: usize) -> usize {
    let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    x as usize
}

fn load_valid_v3_fen_keys() -> Result<HashSet<String>, CommentaryError> {
    let mut keys = HashSet::new();
    let path = workspace_data_root().join("sft_v3").join("valid.jsonl");
    if !path.is_file() {
        return Ok(keys);
    }
    let f = File::open(&path)
        .map_err(|e| CommentaryError::Io(format!("open {}: {e}", path.display())))?;
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed)
            && let Some(fen) = v.get("fen_before").and_then(|x| x.as_str())
        {
            let k = fen_4field_key(fen);
            if !k.is_empty() {
                keys.insert(k);
            }
        }
    }
    Ok(keys)
}

#[derive(Clone, Debug)]
struct GmPoolEntry {
    rec: VerifiedGmRecord,
    stage: &'static str,
    piece: char,
    fen_key4: String,
    comment_norm: String,
}

#[derive(Default)]
struct GmMcPwWorkerOut {
    items: Vec<GmMcPwTargetResult>,
    skipped_engine_error: usize,
    skipped_target_contradiction: usize,
    skipped_insufficient_distractors: usize,
}

struct GmMcPwTargetResult {
    book_title: String,
    stage: &'static str,
    fen_key4: String,
    distractor_clean: usize,
    distractor_contradicted: usize,
    rows: Vec<SftExample>,
}

/// Builds a grounded MC/PW training dataset from verified GM book records,
/// reusing the exact `sft_v3` grounded MC, raw MC, and pointwise Yes/No prompt
/// builders plus `audit_semantic_option`. Strictly enforces 0 overlap with
/// locked eval FENs and `data/sft_v3/valid.jsonl`.
pub fn export_gm_book_mc_pw(
    cfg: &GmMcPwConfig,
    on_progress: &mut dyn FnMut(&str),
) -> Result<GmMcPwStats, CommentaryError> {
    let t0 = Instant::now();
    let locked_eval_keys = load_locked_eval_fen_keys()?;
    let valid_v3_keys = load_valid_v3_fen_keys()?;
    let mut excluded_keys: HashSet<String> = locked_eval_keys.clone();
    excluded_keys.extend(valid_v3_keys.iter().cloned());

    let mut stats = GmMcPwStats {
        eval_overlap_keys_loaded: locked_eval_keys.len(),
        valid_v3_keys_loaded: valid_v3_keys.len(),
        depth: cfg.depth.max(1),
        workers: cfg.workers.max(1),
        ..Default::default()
    };

    on_progress(&format!(
        "Loaded {} locked eval keys and {} v3 valid keys for 0-overlap exclusion.",
        locked_eval_keys.len(),
        valid_v3_keys.len()
    ));

    let in_file = File::open(&cfg.input_path)
        .map_err(|e| CommentaryError::Io(format!("open {}: {e}", cfg.input_path.display())))?;
    let mut pool: Vec<GmPoolEntry> = Vec::new();
    for line_res in BufReader::new(in_file).lines() {
        let line = line_res.map_err(|e| CommentaryError::Io(format!("read line: {e}")))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        stats.input_rows += 1;
        let rec: VerifiedGmRecord = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(_) => continue,
        };
        if !rec.act_eval_passed {
            continue;
        }
        let c_len = rec.comment.trim().chars().count();
        if !(80..=360).contains(&c_len) {
            continue;
        }
        let key4 = fen_4field_key(&rec.fen_before);
        if key4.is_empty() || excluded_keys.contains(&key4) {
            stats.excluded_eval_or_valid += 1;
            continue;
        }
        if parse_fen(&rec.fen_before).is_err() {
            continue;
        }
        let Ok(uci_mv) = rec.uci.trim().parse::<UciMove>() else {
            continue;
        };
        let Ok(pos) = parse_fen(&rec.fen_before) else {
            continue;
        };
        if uci_mv.to_move(&pos).is_err() {
            continue;
        }

        let stage = gm_game_stage(rec.ply);
        let piece = gm_moved_piece_kind(&rec.san, &rec.fen_before, &rec.uci);
        let comment_norm = rec.comment.trim().to_ascii_lowercase();
        pool.push(GmPoolEntry {
            rec,
            stage,
            piece,
            fen_key4: key4,
            comment_norm,
        });
    }
    stats.rich_pool_rows = pool.len();

    on_progress(&format!(
        "Loaded {} rich eligible GM records (80..=360 chars, 0 overlap) from {} input rows.",
        pool.len(),
        stats.input_rows
    ));

    // Group distractor indices by stage for fast same-stage, same-piece mining.
    let mut stage_indices: HashMap<&'static str, Vec<usize>> = HashMap::new();
    for (idx, entry) in pool.iter().enumerate() {
        stage_indices.entry(entry.stage).or_default().push(idx);
    }

    // Build stage-balanced, book-capped target order via round-robin across books.
    let target_count = cfg.count.max(1);
    let desired_open = ((target_count as f64) * 0.15).round() as usize;
    let desired_end = ((target_count as f64) * 0.30).round() as usize;
    let desired_mid = target_count.saturating_sub(desired_open + desired_end);
    const MAX_PER_BOOK: usize = 35;

    let build_stage_queue = |stage_name: &'static str| -> Vec<usize> {
        let mut by_book: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        if let Some(idxs) = stage_indices.get(stage_name) {
            for &idx in idxs {
                by_book
                    .entry(pool[idx].rec.book_title.clone())
                    .or_default()
                    .push(idx);
            }
        }
        // Prefer mid-length comments (~160..=240 chars) inside each book deterministically.
        for list in by_book.values_mut() {
            list.sort_by_key(|&idx| {
                let len = pool[idx].rec.comment.trim().chars().count();
                let dist = len.abs_diff(190);
                (dist, idx)
            });
        }
        let mut queues: Vec<std::collections::VecDeque<usize>> = by_book
            .into_values()
            .map(std::collections::VecDeque::from)
            .collect();
        let mut ordered = Vec::new();
        loop {
            let mut progressed = false;
            for q in &mut queues {
                if let Some(idx) = q.pop_front() {
                    ordered.push(idx);
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        ordered
    };

    let q_open = build_stage_queue("opening");
    let q_mid = build_stage_queue("middlegame");
    let q_end = build_stage_queue("endgame");

    let mut book_counts: HashMap<String, usize> = HashMap::new();
    let mut used_fens: HashSet<String> = HashSet::new();
    let mut selected_indices: Vec<usize> = Vec::with_capacity(target_count + 80);

    // Select with a small buffer per stage so skips still land right at target_count.
    let take_from_stage = |queue: &[usize],
                           quota: usize,
                           book_counts: &mut HashMap<String, usize>,
                           used_fens: &mut HashSet<String>,
                           out: &mut Vec<usize>| {
        let mut taken = 0usize;
        for &idx in queue {
            if taken >= quota {
                break;
            }
            let entry = &pool[idx];
            if used_fens.contains(&entry.fen_key4) {
                continue;
            }
            let bc = book_counts.get(&entry.rec.book_title).copied().unwrap_or(0);
            if bc >= MAX_PER_BOOK {
                continue;
            }
            used_fens.insert(entry.fen_key4.clone());
            *book_counts.entry(entry.rec.book_title.clone()).or_insert(0) += 1;
            out.push(idx);
            taken += 1;
        }
    };

    // Pass 1: primary quotas.
    take_from_stage(&q_open, desired_open, &mut book_counts, &mut used_fens, &mut selected_indices);
    take_from_stage(&q_mid, desired_mid, &mut book_counts, &mut used_fens, &mut selected_indices);
    take_from_stage(&q_end, desired_end, &mut book_counts, &mut used_fens, &mut selected_indices);

    // Pass 2: backup buffer (~20% extra) in case some targets fail audit_semantic_option.
    let buffer_open = (desired_open / 5).max(10);
    let buffer_mid = (desired_mid / 5).max(20);
    let buffer_end = (desired_end / 5).max(15);
    take_from_stage(&q_open, buffer_open, &mut book_counts, &mut used_fens, &mut selected_indices);
    take_from_stage(&q_mid, buffer_mid, &mut book_counts, &mut used_fens, &mut selected_indices);
    take_from_stage(&q_end, buffer_end, &mut book_counts, &mut used_fens, &mut selected_indices);

    on_progress(&format!(
        "Queued {} candidate targets (primary={target_count}: open={desired_open}, mid={desired_mid}, end={desired_end}).",
        selected_indices.len()
    ));

    let append_no_think = |mut msgs: Vec<ChatMessage>| -> Vec<ChatMessage> {
        if let Some(last_u) = msgs.iter_mut().rev().find(|m| m.role == "user")
            && !last_u.content.contains("/no_think")
        {
            last_u.content.push_str("\n/no_think");
        }
        msgs
    };

    let num_workers = cfg.workers.max(1).min(selected_indices.len().max(1));
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let done_cnt = std::sync::atomic::AtomicUsize::new(0);
    let total_queued = selected_indices.len();
    let sf_path_ref = cfg.stockfish_path.as_deref();
    let depth = cfg.depth.max(1);
    let pool_ref = &pool;
    let stage_indices_ref = &stage_indices;
    let selected_ref = &selected_indices;

    let worker_results: Vec<Result<GmMcPwWorkerOut, CommentaryError>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..num_workers)
            .map(|wid| {
                let next_idx = &next_idx;
                let done_cnt = &done_cnt;
                s.spawn(move || -> Result<GmMcPwWorkerOut, CommentaryError> {
                    let mut analyzer = spawn_worker_analyzer(sf_path_ref, depth)?;
                    let mut out = GmMcPwWorkerOut::default();

                    loop {
                        let q_pos = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if q_pos >= selected_ref.len() {
                            break;
                        }
                        let pool_idx = selected_ref[q_pos];
                        let target = &pool_ref[pool_idx];

                        let sheet = match analyzer.analyze_move_and_build_factsheet(
                            &target.rec.fen_before,
                            target.rec.uci.trim(),
                        ) {
                            Ok(sh) => sh,
                            Err(_) => {
                                out.skipped_engine_error += 1;
                                continue;
                            }
                        };
                        let Ok(pb) = parse_fen(&sheet.fen_before) else {
                            out.skipped_engine_error += 1;
                            continue;
                        };
                        let Ok(pa) = parse_fen(&sheet.fen_after) else {
                            out.skipped_engine_error += 1;
                            continue;
                        };

                        let target_comment = target.rec.comment.trim();
                        let gold_audit = audit_semantic_option(target_comment, &pb, &pa, &sheet);
                        if !gold_audit.contradictions.is_empty() {
                            out.skipped_target_contradiction += 1;
                            continue;
                        }
                        let gold_audit_status = format_single_option_audit(&gold_audit);

                        // Mine 3 hard-negative distractors from other books in the same stage,
                        // prioritizing same moved piece type first.
                        let Some(same_stage) = stage_indices_ref.get(target.stage) else {
                            out.skipped_insufficient_distractors += 1;
                            continue;
                        };
                        let mut same_piece_cands: Vec<usize> = Vec::new();
                        let mut other_piece_cands: Vec<usize> = Vec::new();
                        for &ci in same_stage {
                            let cand = &pool_ref[ci];
                            if cand.rec.book_title == target.rec.book_title
                                || cand.fen_key4 == target.fen_key4
                                || cand.comment_norm == target.comment_norm
                            {
                                continue;
                            }
                            if cand.piece == target.piece {
                                same_piece_cands.push(ci);
                            } else {
                                other_piece_cands.push(ci);
                            }
                        }

                        // Deterministically shuffle candidate order per target so distractors are diverse.
                        same_piece_cands.sort_by_key(|&ci| det_mix(q_pos.wrapping_mul(31).wrapping_add(7), ci));
                        other_piece_cands.sort_by_key(|&ci| det_mix(q_pos.wrapping_mul(17).wrapping_add(3), ci));

                        let mut clean_picks: Vec<(String, String)> = Vec::new();
                        let mut contra_picks: Vec<(String, String)> = Vec::new();
                        let mut seen_comments: HashSet<String> = HashSet::new();
                        seen_comments.insert(target.comment_norm.clone());

                        let mut checked = 0usize;
                        for ci in same_piece_cands.into_iter().chain(other_piece_cands) {
                            if checked >= 25
                                && (clean_picks.len() + contra_picks.len() >= 3)
                            {
                                break;
                            }
                            if clean_picks.len() >= 2 && contra_picks.len() >= 2 {
                                break;
                            }
                            let cand = &pool_ref[ci];
                            if !seen_comments.insert(cand.comment_norm.clone()) {
                                continue;
                            }
                            let c_txt = cand.rec.comment.trim();
                            let d_audit = audit_semantic_option(c_txt, &pb, &pa, &sheet);
                            let d_status = format_single_option_audit(&d_audit);
                            if d_audit.contradictions.is_empty() {
                                if clean_picks.len() < 2 {
                                    clean_picks.push((c_txt.to_string(), d_status));
                                }
                            } else if contra_picks.len() < 2 {
                                contra_picks.push((c_txt.to_string(), d_status));
                            }
                            checked += 1;
                            if checked >= 40 {
                                break;
                            }
                        }

                        // Target 1–2 [BOARD-CLEAN] + 1–2 [CONTRADICTED] distractors (total 3).
                        let desired_clean = if q_pos % 2 == 0 { 1usize } else { 2usize };
                        let mut chosen: Vec<(String, String, bool)> = Vec::new();
                        let mut clean_iter = clean_picks.into_iter();
                        let mut contra_iter = contra_picks.into_iter();

                        while chosen.len() < desired_clean {
                            if let Some((txt, st)) = clean_iter.next() {
                                chosen.push((txt, st, true));
                            } else {
                                break;
                            }
                        }
                        while chosen.len() < 3 {
                            if let Some((txt, st)) = contra_iter.next() {
                                chosen.push((txt, st, false));
                            } else {
                                break;
                            }
                        }
                        while chosen.len() < 3 {
                            if let Some((txt, st)) = clean_iter.next() {
                                chosen.push((txt, st, true));
                            } else {
                                break;
                            }
                        }
                        if chosen.len() != 3 {
                            out.skipped_insufficient_distractors += 1;
                            continue;
                        }

                        let d_clean = chosen.iter().filter(|x| x.2).count();
                        let d_contra = 3 - d_clean;

                        // Rotate correct option letter A/B/C/D uniformly.
                        let letters = ["A", "B", "C", "D"];
                        let gold_slot = q_pos % 4;
                        let mut opts: Vec<(String, String)> = Vec::with_capacity(4);
                        let mut distractor_slot_pairs: Vec<(String, String, String)> =
                            Vec::with_capacity(3);
                        let mut d_cursor = 0usize;
                        for (slot, letter) in letters.iter().enumerate() {
                            if slot == gold_slot {
                                opts.push(((*letter).to_string(), target_comment.to_string()));
                            } else {
                                let (txt, status, _) = &chosen[d_cursor];
                                opts.push(((*letter).to_string(), txt.clone()));
                                distractor_slot_pairs.push((
                                    (*letter).to_string(),
                                    txt.clone(),
                                    status.clone(),
                                ));
                                d_cursor += 1;
                            }
                        }
                        let gold_letter = letters[gold_slot];

                        let q_mc = format!(
                            "You are given a chess position in FEN: {}\n\
                             A player makes the move: {}\n\
                             Select the commentary that best describes this position and move.\n\n\
                             Options:\n\
                             A. {}\n\
                             B. {}\n\
                             C. {}\n\
                             D. {}\n\n\
                             Pick the single best option (A, B, C, or D). Give a brief 1-sentence reason and end with:\n\
                             FINAL ANSWER: X",
                            sheet.fen_before,
                            sheet.played_move_uci,
                            opts[0].1,
                            opts[1].1,
                            opts[2].1,
                            opts[3].1,
                        );

                        let summary = build_causal_commentary_draft(
                            &sheet,
                            CoachingLevel::Club1500,
                            None,
                            None,
                        );
                        let audit_rot = format_option_audits_for_prompt(&opts, &pb, &pa, &sheet);
                        let book_slug = slug_book_name(&target.rec.book_title);

                        let mut rows = Vec::with_capacity(6);

                        // 1) gm_v7_mc_grounded
                        let mut msgs_mc_g = append_no_think(build_semantic_grounded_messages(
                            &q_mc,
                            &sheet,
                            &summary,
                            &audit_rot.0,
                        ));
                        msgs_mc_g.push(ChatMessage {
                            role: "assistant".into(),
                            content: format!("FINAL ANSWER: {gold_letter}"),
                        });
                        rows.push(SftExample {
                            messages: msgs_mc_g,
                            source: format!(
                                "gm_v7_mc_grounded:{}:{book_slug}:{q_pos}",
                                target.stage
                            ),
                            level: "grounded_mc".into(),
                            fen_before: sheet.fen_before.clone(),
                            move_san: sheet.played_move_san.clone(),
                        });

                        // 2) gm_v7_mc_raw
                        let mut msgs_mc_r = append_no_think(vec![
                            ChatMessage {
                                role: "system".into(),
                                content: "Answer the chess multiple-choice question briefly. End with 'FINAL ANSWER: X' where X is A, B, C, or D.".into(),
                            },
                            ChatMessage {
                                role: "user".into(),
                                content: q_mc.clone(),
                            },
                        ]);
                        msgs_mc_r.push(ChatMessage {
                            role: "assistant".into(),
                            content: format!("FINAL ANSWER: {gold_letter}"),
                        });
                        rows.push(SftExample {
                            messages: msgs_mc_r,
                            source: format!("gm_v7_mc_raw:{}:{book_slug}:{q_pos}", target.stage),
                            level: "raw_mc".into(),
                            fen_before: sheet.fen_before.clone(),
                            move_san: sheet.played_move_san.clone(),
                        });

                        // 3) gm_v7_pw_yes
                        let mut msgs_pw_y = append_no_think(build_semantic_pointwise_messages(
                            &sheet,
                            &summary,
                            target_comment,
                            &gold_audit_status,
                        ));
                        msgs_pw_y.push(ChatMessage {
                            role: "assistant".into(),
                            content: "Answer: Yes".into(),
                        });
                        rows.push(SftExample {
                            messages: msgs_pw_y,
                            source: format!("gm_v7_pw_yes:{}:{book_slug}:{q_pos}", target.stage),
                            level: "pointwise_yes".into(),
                            fen_before: sheet.fen_before.clone(),
                            move_san: sheet.played_move_san.clone(),
                        });

                        // 4..6) 3 x gm_v7_pw_no
                        for (d_letter, d_txt, d_status) in distractor_slot_pairs {
                            let mut msgs_pw_n = append_no_think(build_semantic_pointwise_messages(
                                &sheet,
                                &summary,
                                &d_txt,
                                &d_status,
                            ));
                            msgs_pw_n.push(ChatMessage {
                                role: "assistant".into(),
                                content: "Answer: No".into(),
                            });
                            rows.push(SftExample {
                                messages: msgs_pw_n,
                                source: format!(
                                    "gm_v7_pw_no:{}:{book_slug}:{q_pos}:{d_letter}",
                                    target.stage
                                ),
                                level: "pointwise_no".into(),
                                fen_before: sheet.fen_before.clone(),
                                move_san: sheet.played_move_san.clone(),
                            });
                        }

                        out.items.push(GmMcPwTargetResult {
                            book_title: target.rec.book_title.clone(),
                            stage: target.stage,
                            fen_key4: target.fen_key4.clone(),
                            distractor_clean: d_clean,
                            distractor_contradicted: d_contra,
                            rows,
                        });

                        let done = done_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        if done % 50 == 0 || done == total_queued {
                            eprintln!(
                                "[export-gm-mc-pw] progress {done}/{total_queued} (worker {wid})"
                            );
                        }
                    }

                    Ok(out)
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| CommentaryError::Io("worker thread panicked".into()))?
            })
            .collect()
    });

    // Collect valid items, trimming to cfg.count while keeping stage balance as close as possible.
    let mut all_items: Vec<GmMcPwTargetResult> = Vec::new();
    for res in worker_results {
        let wo = res?;
        stats.skipped_engine_error += wo.skipped_engine_error;
        stats.skipped_target_contradiction += wo.skipped_target_contradiction;
        stats.skipped_insufficient_distractors += wo.skipped_insufficient_distractors;
        all_items.extend(wo.items);
    }
    stats.candidate_targets_attempted = selected_indices.len();

    // Trim deterministically per stage to hit exact desired_open / desired_mid / desired_end (then backfill to count).
    let mut kept_items: Vec<GmMcPwTargetResult> = Vec::with_capacity(target_count);
    let mut overflow_items: Vec<GmMcPwTargetResult> = Vec::new();
    let (mut c_open, mut c_mid, mut c_end) = (0usize, 0usize, 0usize);
    for item in all_items {
        match item.stage {
            "opening" if c_open < desired_open => {
                c_open += 1;
                kept_items.push(item);
            }
            "middlegame" if c_mid < desired_mid => {
                c_mid += 1;
                kept_items.push(item);
            }
            "endgame" if c_end < desired_end => {
                c_end += 1;
                kept_items.push(item);
            }
            _ => overflow_items.push(item),
        }
    }
    for item in overflow_items {
        if kept_items.len() >= target_count {
            break;
        }
        kept_items.push(item);
    }

    if let Some(parent) = cfg.output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| CommentaryError::Io(format!("mkdir {}: {e}", parent.display())))?;
    }
    let mut out_f = File::create(&cfg.output_path)
        .map_err(|e| CommentaryError::Io(format!("create {}: {e}", cfg.output_path.display())))?;

    let mut used_books: HashMap<String, usize> = HashMap::new();
    for item in &kept_items {
        if excluded_keys.contains(&item.fen_key4) {
            stats.output_eval_overlap_count += 1;
            continue;
        }
        stats.selected_targets += 1;
        *used_books.entry(item.book_title.clone()).or_insert(0) += 1;
        match item.stage {
            "opening" => stats.stage_opening += 1,
            "middlegame" => stats.stage_middlegame += 1,
            _ => stats.stage_endgame += 1,
        }
        stats.distractor_board_clean += item.distractor_clean;
        stats.distractor_contradicted += item.distractor_contradicted;
        for rec in &item.rows {
            if rec.source.starts_with("gm_v7_mc_grounded:") {
                stats.mc_grounded_rows += 1;
            } else if rec.source.starts_with("gm_v7_mc_raw:") {
                stats.mc_raw_rows += 1;
            } else if rec.source.starts_with("gm_v7_pw_yes:") {
                stats.pw_yes_rows += 1;
            } else if rec.source.starts_with("gm_v7_pw_no:") {
                stats.pw_no_rows += 1;
            }
            let line = serde_json::to_string(rec)
                .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
            writeln!(out_f, "{line}").map_err(|e| {
                CommentaryError::Io(format!("write {}: {e}", cfg.output_path.display()))
            })?;
            stats.total_rows_written += 1;
        }
    }

    let total_d = stats.distractor_board_clean + stats.distractor_contradicted;
    stats.distractor_clean_pct = pct(stats.distractor_board_clean, total_d);
    stats.distinct_books_used = used_books.len();
    stats.max_targets_per_book = used_books.values().copied().max().unwrap_or(0);
    stats.elapsed_secs = t0.elapsed().as_secs_f64();

    let stats_path = PathBuf::from(format!("{}.stats.json", cfg.output_path.display()));
    let stats_json = serde_json::to_string_pretty(&stats)
        .map_err(|e| CommentaryError::Serialization(e.to_string()))?;
    fs::write(&stats_path, stats_json)
        .map_err(|e| CommentaryError::Io(format!("write {}: {e}", stats_path.display())))?;

    on_progress(&format!(
        "Done in {:.2}s: {} targets -> {} rows (clean distractors: {}/{} = {:.1}%, eval overlap: {}).",
        stats.elapsed_secs,
        stats.selected_targets,
        stats.total_rows_written,
        stats.distractor_board_clean,
        total_d,
        stats.distractor_clean_pct,
        stats.output_eval_overlap_count,
    ));

    Ok(stats)
}
