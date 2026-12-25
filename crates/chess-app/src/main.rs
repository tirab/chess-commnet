#![forbid(unsafe_code)]

mod board;
mod pieces;
mod theme;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use chess_commentary::{
    BenchmarkReport, CancellableLlm, CatalogModel, CoachingLevel, CommentaryError, EmbeddedLlm,
    LocalModel, OfflineGroundedCoach, SftExportStats, VerificationStatus, catalog_models,
    default_sft_dir, discover_local_models, download_model, export_open_sft_dataset,
    extract_legal_question_moves, generate_verified_commentary, load_latest_benchmark_report,
    models_dir, run_open_benchmark_suite,
};
use chess_core::{
    EngineAnalysis, EvalScore, GameState, MoveQuality, PositionFactSheet, PvLine, build_factsheet,
    build_factsheet_with_context, extract_concepts, parse_pgn, sample_games,
};
use chess_engine::{BuiltinEngine, ChessAnalyzer};
use rune::tok::motion;
use rune::tok::{TextStyle, radius};
use rune::{
    AppSpec, Color, Cx, El, Key, KeyEvent, Latest, LineCap, ScrollSpec, Shape, TextEdit, Tx,
    Waker, canvas, col, el, row, spacer, text, text_input,
};
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color as ChessColor, Move, Position, Square};

use board::{BOARD_FRAME_SIZE, BoardViewConfig, render_board};
use theme::{Theme, ThemeId, theme};

#[derive(Clone, Debug)]
struct GameEntry {
    label: String,
    game: GameState,
    default_ply: usize,
}

#[derive(Clone, Debug)]
struct AnalysisOutput {
    game_id: usize,
    ply: usize,
    sheet: Result<PositionFactSheet, String>,
}

#[derive(Clone, Debug)]
struct TurningPoint {
    ply: usize,
    move_label: String,
    tag: &'static str,
    reason: String,
    sheet: PositionFactSheet,
    commentary: Option<chess_commentary::CommentaryResult>,
}

enum BgEvent {
    StartupReady {
        local_models: Vec<LocalModel>,
        loaded_llm: Option<(usize, EmbeddedLlm)>,
        engine_label: String,
        llm_error: Option<String>,
    },
    DownloadProgress {
        display_name: String,
        downloaded: u64,
        total: Option<u64>,
    },
    DownloadComplete {
        result: Result<(Vec<LocalModel>, usize, EmbeddedLlm), String>,
    },
    LlmSwitched {
        result: Result<(usize, EmbeddedLlm), String>,
    },
    CommentaryStart {
        request_id: u64,
        model_name: String,
    },
    CommentaryDone {
        request_id: u64,
        result: Result<chess_commentary::CommentaryResult, String>,
        llm_error: Option<String>,
    },
    ReviewProgress {
        request_id: u64,
        status: String,
        eval_curve: Option<Vec<f32>>,
    },
    ReviewTurningPointsFound {
        request_id: u64,
        points: Vec<TurningPoint>,
        eval_curve: Vec<f32>,
    },
    ReviewPointAnnotated {
        request_id: u64,
        ply: usize,
        result: chess_commentary::CommentaryResult,
    },
    ReviewDone {
        request_id: u64,
        status: String,
    },
    BenchProgress {
        status: String,
    },
    BenchDone {
        result: Result<BenchmarkReport, String>,
    },
    SftDone {
        result: Result<SftExportStats, String>,
    },
}

struct State {
    games: Vec<GameEntry>,
    game_idx: usize,
    ply: usize,
    flipped: bool,
    selected_sq: Option<Square>,

    theme_id: ThemeId,
    show_theme_drawer: bool,
    eval_history: Vec<f32>,

    coaching_level: CoachingLevel,
    local_models: Vec<LocalModel>,
    selected_model_idx: Option<usize>,
    embedded_llm: Option<EmbeddedLlm>,
    downloading: Option<(String, u64, Option<u64>)>,
    loading_model: bool,
    show_setup_banner: bool,
    show_models_drawer: bool,
    engine_label: String,

    current_sheet: Option<PositionFactSheet>,
    analyzing: bool,
    selected_concept_idx: Option<usize>,

    commentary_text: String,
    commentary_status: Option<VerificationStatus>,
    commentary_model: String,
    commentary_request_id: u64,
    active_commentary_id: Arc<AtomicU64>,
    is_streaming: bool,
    llm_last_error: Option<String>,

    qa_input: TextEdit,
    pgn_modal_open: bool,
    pgn_input: TextEdit,
    pgn_error: Option<String>,

    bench_modal_open: bool,
    bench_running: bool,
    bench_status: String,
    bench_report: Option<BenchmarkReport>,
    sft_status: Option<String>,

    review_running: bool,
    review_status: String,
    review_request_id: u64,
    active_review_id: Arc<AtomicU64>,
    review_game_idx: Option<usize>,
    turning_points: Vec<TurningPoint>,

    analysis_latest: Latest<AnalysisOutput>,
    analyzer: Arc<Mutex<ChessAnalyzer>>,
    bg_tx: Sender<BgEvent>,
    bg_rx: Receiver<BgEvent>,
    waker: Option<Waker>,
}

impl Default for State {
    fn default() -> Self {
        let games: Vec<GameEntry> = sample_games()
            .into_iter()
            .filter_map(|sg| {
                parse_pgn(sg.pgn).ok().map(|game| GameEntry {
                    label: match sg.id {
                        "opera" => "Opera 1858".to_string(),
                        "tactical_blunder" => "Fried Liver".to_string(),
                        _ => "Outpost Study".to_string(),
                    },
                    game,
                    default_ply: sg.default_ply,
                })
            })
            .collect();

        let (bg_tx, bg_rx) = mpsc::channel();
        let analyzer = Arc::new(Mutex::new(ChessAnalyzer::builtin()));
        let cached_report = load_latest_benchmark_report();
        let cached_status = if cached_report.is_some() {
            "Loaded latest cached open-dataset benchmark report.".to_string()
        } else {
            "Ready to benchmark against live HuggingFace ChessQA & Lichess Puzzles.".to_string()
        };
        let mut s = Self {
            games,
            game_idx: 0,
            ply: 0,
            flipped: false,
            selected_sq: None,
            theme_id: ThemeId::ObsidianWalnut,
            show_theme_drawer: false,
            eval_history: vec![0.5],
            coaching_level: CoachingLevel::Club1500,
            local_models: Vec::new(),
            selected_model_idx: None,
            embedded_llm: None,
            downloading: None,
            loading_model: false,
            show_setup_banner: true,
            show_models_drawer: false,
            engine_label: "Built-in Search".to_string(),
            current_sheet: None,
            analyzing: false,
            selected_concept_idx: Some(0),
            commentary_text: String::new(),
            commentary_status: None,
            commentary_model: "Offline Coach".to_string(),
            commentary_request_id: 0,
            active_commentary_id: Arc::new(AtomicU64::new(0)),
            is_streaming: false,
            llm_last_error: None,
            qa_input: TextEdit::default(),
            pgn_modal_open: false,
            pgn_input: TextEdit::default(),
            pgn_error: None,
            bench_modal_open: false,
            bench_running: false,
            bench_status: cached_status,
            bench_report: cached_report,
            sft_status: None,
            review_running: false,
            review_status: String::new(),
            review_request_id: 0,
            active_review_id: Arc::new(AtomicU64::new(0)),
            review_game_idx: None,
            turning_points: Vec::new(),
            analysis_latest: Latest::default(),
            analyzer,
            bg_tx,
            bg_rx,
            waker: None,
        };
        if let Some(entry) = s.games.first() {
            s.ply = entry.default_ply.min(entry.game.plies.len());
        }
        s.recompute_eval_curve();
        s.populate_sync_for_scene();
        s
    }
}

/// Fast (~2ms total) conceptual evaluation curve across a whole game for instant graph rendering;
/// individual plies are refined live whenever Stockfish finishes deep search.
fn compute_eval_curve(game: &GameState) -> Vec<f32> {
    let mut curve = Vec::with_capacity(game.plies.len() + 1);
    let start_pos = game.position_at(0).unwrap_or_default();
    curve.push(quick_pos_win_prob(&start_pos));
    for ply in &game.plies {
        if let Ok(pos) = chess_core::parse_fen(&ply.fen_after) {
            curve.push(quick_pos_win_prob(&pos));
        } else {
            curve.push(*curve.last().unwrap_or(&0.5));
        }
    }
    curve
}

fn quick_pos_win_prob(pos: &Chess) -> f32 {
    if pos.is_checkmate() {
        return if pos.turn() == ChessColor::White {
            0.0
        } else {
            1.0
        };
    }
    let sc = extract_concepts(pos).scores;
    let cp = (sc.material_cp
        + sc.tactical_threats * 45.0
        + sc.king_safety * 35.0
        + sc.center_control * 25.0
        + sc.mobility * 15.0
        + sc.passed_pawns * 40.0)
        .round() as i32;
    EvalScore::Centipawns(cp).white_win_prob()
}

fn material_points(pos: &Chess, color: ChessColor) -> i32 {
    let m = pos.board().material_side(color);
    m.pawn as i32 + m.knight as i32 * 3 + m.bishop as i32 * 3 + m.rook as i32 * 5 + m.queen as i32 * 9
}

impl State {
    fn current_game(&self) -> &GameState {
        &self.games[self.game_idx].game
    }

    fn current_pos(&self) -> Chess {
        self.current_game()
            .position_at(self.ply)
            .unwrap_or_default()
    }

    fn last_move_squares(&self) -> Option<(Square, Square)> {
        if self.ply == 0 {
            return None;
        }
        let rec = self.current_game().plies.get(self.ply - 1)?;
        Some((rec.from.inner(), rec.to.inner()))
    }

    fn recompute_eval_curve(&mut self) {
        let curve = compute_eval_curve(self.current_game());
        self.eval_history = curve;
    }

    fn selected_model_label(&self) -> String {
        if let Some((name, _, _)) = &self.downloading {
            return format!("Downloading {name}…");
        }
        if self.loading_model {
            return "Loading Metal…".to_string();
        }
        if let Some(llm) = &self.embedded_llm {
            return format!("{} · Metal", llm.display_name());
        }
        "Offline Coach".to_string()
    }

    /// Synchronous quick analysis + verified offline commentary used for deterministic
    /// headless scenes and instant first-frame display.
    fn populate_sync_for_scene(&mut self) {
        if self.ply == 0 {
            self.current_sheet = None;
            self.commentary_text =
                "Starting position. Step forward or click a move to inspect concept-guided analysis."
                    .into();
            self.commentary_status = None;
            return;
        }
        let Some(rec) = self.current_game().plies.get(self.ply - 1).cloned() else {
            return;
        };
        let recent = self.current_game().recent_moves_before(self.ply, 6);
        let engine = BuiltinEngine::default();
        if let Ok(analysis_before) = engine.analyze_position(&rec.fen_before, 3)
            && let Ok(after_a) = engine.analyze_position(&rec.fen_after, 1)
        {
            let best_after = after_a.best_pv();
            let eval_after = best_after
                .map(|pv| pv.score)
                .unwrap_or(EvalScore::Centipawns(0));
            let after_pv = best_after
                .map(|pv| pv.san_moves.clone())
                .unwrap_or_default();
            if let Ok(sheet) = build_factsheet_with_context(
                &rec.fen_before,
                &rec.uci,
                &analysis_before,
                eval_after,
                after_pv,
                recent,
            ) {
                if self.ply < self.eval_history.len() {
                    self.eval_history[self.ply] = sheet.eval_after.white_win_prob();
                }
                let coach = OfflineGroundedCoach {
                    sheet: &sheet,
                    level: self.coaching_level,
                    question: None,
                    hypothetical_sheet: None,
                };
                if let Ok(res) = generate_verified_commentary(
                    &coach,
                    &sheet,
                    self.coaching_level,
                    None,
                    None,
                    &mut |_| {},
                ) {
                    self.commentary_text = res.text;
                    self.commentary_status = Some(res.status);
                    self.commentary_model = res.model_name;
                }
                self.selected_concept_idx = (!sheet.prioritized_concepts.is_empty()).then_some(0);
                self.current_sheet = Some(sheet);
            }
        }
    }

    fn setup_tactical_blunder_scene(&mut self) {
        let pgn = r#"[Event "Missed Fork Blunder"]
[White "Tactician"]
[Black "Defender"]
[Result "*"]

1. a3 *"#;
        let fen_before = "k3q3/8/8/1N6/8/8/P7/6K1 w - - 0 1";
        let full_pgn = format!("[FEN \"{fen_before}\"]\n[SetUp \"1\"]\n{pgn}");
        if let Ok(game) = parse_pgn(&full_pgn) {
            self.games.push(GameEntry {
                label: "Missed Fork".to_string(),
                game,
                default_ply: 1,
            });
            self.game_idx = self.games.len() - 1;
            self.ply = 1;
            self.selected_sq = None;
            self.recompute_eval_curve();

            let analysis = EngineAnalysis {
                backend: "Stockfish 19".into(),
                depth: 18,
                pvs: vec![
                    PvLine {
                        multipv: 1,
                        depth: 18,
                        score: EvalScore::Centipawns(960),
                        uci_moves: vec!["b5c7".into()],
                        san_moves: vec!["Nc7+".into(), "Kb8".into(), "Nxe8".into()],
                    },
                    PvLine {
                        multipv: 2,
                        depth: 18,
                        score: EvalScore::Centipawns(80),
                        uci_moves: vec!["b5c3".into()],
                        san_moves: vec!["Nc3".into()],
                    },
                ],
            };
            if let Ok(sheet) =
                build_factsheet(fen_before, "a2a3", &analysis, EvalScore::Centipawns(0))
            {
                let coach = OfflineGroundedCoach {
                    sheet: &sheet,
                    level: self.coaching_level,
                    question: None,
                    hypothetical_sheet: None,
                };
                if let Ok(res) = generate_verified_commentary(
                    &coach,
                    &sheet,
                    self.coaching_level,
                    None,
                    None,
                    &mut |_| {},
                ) {
                    self.commentary_text = res.text;
                    self.commentary_status = Some(res.status);
                    self.commentary_model = "Qwen3-4B (Metal)".to_string();
                }
                self.engine_label = "Stockfish 19".to_string();
                let missed_idx = sheet
                    .prioritized_concepts
                    .iter()
                    .position(|c| c.name.contains("Missed Fork"))
                    .or_else(|| {
                        sheet
                            .prioritized_concepts
                            .iter()
                            .position(|c| c.name.contains("Missed"))
                    })
                    .unwrap_or(0);
                self.selected_concept_idx = Some(missed_idx);
                self.current_sheet = Some(sheet);
            }
        }
    }

    fn setup_bench_preview_scene(&mut self) {
        self.bench_modal_open = true;
        self.bench_running = false;
        self.bench_status =
            "Latest evaluation run from wieeii/ChessQA-Benchmark & Lichess/chess-puzzles."
                .to_string();
        if self.bench_report.is_none() {
            self.bench_report = Some(BenchmarkReport {
                model_name: "Qwen3-4B".to_string(),
                engine_name: "Stockfish 19".to_string(),
                sample_n: 8,
                chessqa_semantic_total: 8,
                chessqa_semantic_raw_correct: 3,
                chessqa_semantic_grounded_correct: 3,
                chessqa_tactics_total: 8,
                chessqa_tactics_raw_llm_correct: 0,
                chessqa_tactics_engine_correct: 8,
                lichess_total: 8,
                lichess_first_pass_verified: 2,
                lichess_zero_hallucination: 8,
                lichess_motif_checked: 3,
                lichess_motif_hits: 3,
                mean_commentary_ms: 3408,
                has_llm: true,
            });
        }
        self.sft_status = Some(
            "Exported 28 ACT-Eval verified training rows (25 train / 3 valid) to data/sft/"
                .to_string(),
        );
    }

    fn jump_to_ply(&mut self, new_ply: usize) {
        let clamped = new_ply.min(self.current_game().plies.len());
        self.ply = clamped;
        self.selected_sq = None;

        // Instant 0ms display when jumping to an already-reviewed turning point for this game.
        if self.review_game_idx == Some(self.game_idx)
            && let Some(tp) = self
                .turning_points
                .iter()
                .find(|tp| tp.ply == clamped)
                .cloned()
        {
            self.commentary_request_id += 1;
            self.active_commentary_id
                .store(self.commentary_request_id, Ordering::SeqCst);
            self.analyzing = false;
            self.selected_concept_idx = None;
            self.current_sheet = Some(tp.sheet);
            if let Some(res) = tp.commentary {
                self.is_streaming = false;
                self.commentary_text = res.text;
                self.commentary_status = Some(res.status);
                self.commentary_model = res.model_name;
            } else {
                self.is_streaming = self.review_running;
                self.commentary_text = if self.review_running {
                    "Generating verified turning-point commentary…".to_string()
                } else {
                    self.request_commentary(None);
                    return;
                };
                self.commentary_status = None;
            }
            return;
        }

        self.request_analysis_for_current_ply();
    }

    fn clear_review(&mut self) {
        self.review_request_id += 1;
        self.active_review_id
            .store(self.review_request_id, Ordering::SeqCst);
        self.review_running = false;
        self.review_status.clear();
        self.review_game_idx = None;
        self.turning_points.clear();
    }

    fn cancel_review(&mut self) {
        self.review_request_id += 1;
        self.active_review_id
            .store(self.review_request_id, Ordering::SeqCst);
        self.review_running = false;
        if self.turning_points.is_empty() {
            self.review_status.clear();
        } else {
            self.review_status = format!(
                "Review paused ({} turning points found).",
                self.turning_points.len()
            );
        }
    }

    fn jump_prev_turning_point(&mut self) {
        if self.review_game_idx != Some(self.game_idx) || self.turning_points.is_empty() {
            return;
        }
        let target = self
            .turning_points
            .iter()
            .rev()
            .find(|tp| tp.ply < self.ply)
            .or_else(|| self.turning_points.last())
            .map(|tp| tp.ply);
        if let Some(p) = target {
            self.jump_to_ply(p);
        }
    }

    fn jump_next_turning_point(&mut self) {
        if self.review_game_idx != Some(self.game_idx) || self.turning_points.is_empty() {
            return;
        }
        let target = self
            .turning_points
            .iter()
            .find(|tp| tp.ply > self.ply)
            .or_else(|| self.turning_points.first())
            .map(|tp| tp.ply);
        if let Some(p) = target {
            self.jump_to_ply(p);
        }
    }

    fn start_game_review(&mut self) {
        let game = self.current_game().clone();
        if game.plies.is_empty() {
            return;
        }
        self.review_request_id += 1;
        let req_id = self.review_request_id;
        self.active_review_id.store(req_id, Ordering::SeqCst);
        self.review_running = true;
        self.review_game_idx = Some(self.game_idx);
        self.turning_points.clear();
        self.review_status = format!("Scanning 0/{} plies with Stockfish…", game.plies.len());

        let active_id = Arc::clone(&self.active_review_id);
        let analyzer = Arc::clone(&self.analyzer);
        let llm = self.embedded_llm.clone();
        let level = self.coaching_level;
        let tx = self.bg_tx.clone();
        let waker = self.waker.clone();

        std::thread::spawn(move || {
            let wake = || {
                if let Some(w) = &waker {
                    w();
                }
            };
            let is_cancelled = || active_id.load(Ordering::SeqCst) != req_id;

            let total_plies = game.plies.len();
            let mut eval_curve = vec![0.5f32; total_plies + 1];
            let mut candidates: Vec<(i32, TurningPoint)> = Vec::new();

            // 1. Fast Stockfish pass across the game to build the real eval curve & score turning points.
            let mut prev_analysis: Option<EngineAnalysis> = None;
            for (idx, rec) in game.plies.iter().enumerate() {
                if is_cancelled() {
                    return;
                }
                let ply_num = idx + 1;

                let before_a = if let Some(prev) = prev_analysis.take() {
                    prev
                } else {
                    let mut guard = analyzer.lock().expect("analyzer lock");
                    match guard.analyze_position(&rec.fen_before, 2) {
                        Ok(a) => a,
                        Err(_) => continue,
                    }
                };
                if idx == 0
                    && let Some(pv0) = before_a.best_pv()
                {
                    eval_curve[0] = pv0.score.white_win_prob();
                }

                let after_a = {
                    let mut guard = analyzer.lock().expect("analyzer lock");
                    match guard.analyze_position(&rec.fen_after, 2) {
                        Ok(a) => a,
                        Err(_) => continue,
                    }
                };
                let eval_after = after_a
                    .best_pv()
                    .map(|pv| pv.score)
                    .unwrap_or(chess_core::EvalScore::Centipawns(0));
                let after_pv = after_a
                    .best_pv()
                    .map(|pv| pv.san_moves.clone())
                    .unwrap_or_default();
                eval_curve[ply_num] = eval_after.white_win_prob();

                let recent = game.recent_moves_before(ply_num, 6);
                if let Ok(sheet) = build_factsheet_with_context(
                    &rec.fen_before,
                    &rec.uci,
                    &before_a,
                    eval_after,
                    after_pv,
                    recent,
                ) && let Some((score, tag, reason)) =
                    score_turning_point_candidate(&sheet, &before_a, rec.san.as_str(), ply_num)
                {
                    let move_label = if rec.is_white {
                        format!("{}. {}", rec.fullmove, rec.san)
                    } else {
                        format!("{}... {}", rec.fullmove, rec.san)
                    };
                    candidates.push((
                        score,
                        TurningPoint {
                            ply: ply_num,
                            move_label,
                            tag,
                            reason,
                            sheet,
                            commentary: None,
                        },
                    ));
                }

                // Reuse `after_a` as next ply's `before_a` -> cuts Stockfish calls in HALF!
                prev_analysis = Some(after_a);

                if ply_num % 3 == 0 || ply_num == total_plies {
                    let _ = tx.send(BgEvent::ReviewProgress {
                        request_id: req_id,
                        status: format!("Scanning {ply_num}/{total_plies} plies…"),
                        eval_curve: Some(eval_curve.clone()),
                    });
                    wake();
                }
            }

            if is_cancelled() {
                return;
            }

            // 2. Select up to 8 highest-impact turning points, then sort chronologically.
            candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
            let max_points = (total_plies / 5).clamp(4, 8);
            let mut selected: Vec<TurningPoint> = Vec::with_capacity(max_points);
            for (_, tp) in candidates {
                if selected.len() >= max_points {
                    break;
                }
                // Avoid clustering two non-mate turning points on back-to-back plies unless severe.
                let too_close = selected.iter().any(|existing| {
                    existing.ply.abs_diff(tp.ply) == 1
                        && tp.tag != "#"
                        && tp.tag != "??"
                        && existing.tag != "??"
                });
                if !too_close {
                    selected.push(tp);
                }
            }
            selected.sort_by_key(|tp| tp.ply);

            let found_n = selected.len();
            let _ = tx.send(BgEvent::ReviewTurningPointsFound {
                request_id: req_id,
                points: selected.clone(),
                eval_curve,
            });
            wake();

            if selected.is_empty() {
                let _ = tx.send(BgEvent::ReviewDone {
                    request_id: req_id,
                    status: "Clean game — no major turning points detected.".to_string(),
                });
                wake();
                return;
            }

            // 3. Annotate each turning point with verified local LLM (or Offline Coach fallback).
            for (idx, tp) in selected.iter().enumerate() {
                if is_cancelled() {
                    return;
                }
                let _ = tx.send(BgEvent::ReviewProgress {
                    request_id: req_id,
                    status: format!(
                        "Commenting turning point {}/{found_n} ({})…",
                        idx + 1,
                        tp.move_label
                    ),
                    eval_curve: None,
                });
                wake();

                let res = if let Some(ref model) = llm {
                    let wrapped = CancellableLlm {
                        llm: model,
                        is_cancelled: &is_cancelled,
                    };
                    match generate_verified_commentary(
                        &wrapped,
                        &tp.sheet,
                        level,
                        None,
                        None,
                        &mut |_| {},
                    ) {
                        Ok(ok) => Ok(ok),
                        Err(CommentaryError::Cancelled) => return,
                        Err(_) => {
                            let coach = OfflineGroundedCoach {
                                sheet: &tp.sheet,
                                level,
                                question: None,
                                hypothetical_sheet: None,
                            };
                            generate_verified_commentary(
                                &coach,
                                &tp.sheet,
                                level,
                                None,
                                None,
                                &mut |_| {},
                            )
                        }
                    }
                } else {
                    let coach = OfflineGroundedCoach {
                        sheet: &tp.sheet,
                        level,
                        question: None,
                        hypothetical_sheet: None,
                    };
                    generate_verified_commentary(
                        &coach,
                        &tp.sheet,
                        level,
                        None,
                        None,
                        &mut |_| {},
                    )
                };

                if is_cancelled() {
                    return;
                }
                if let Ok(commentary_res) = res {
                    let _ = tx.send(BgEvent::ReviewPointAnnotated {
                        request_id: req_id,
                        ply: tp.ply,
                        result: commentary_res,
                    });
                    wake();
                }
            }

            let _ = tx.send(BgEvent::ReviewDone {
                request_id: req_id,
                status: format!("Game review ready · {found_n} turning points annotated."),
            });
            wake();
        });
    }

    fn request_analysis_for_current_ply(&mut self) {
        self.commentary_request_id += 1;
        self.active_commentary_id
            .store(self.commentary_request_id, Ordering::SeqCst);
        self.is_streaming = false;

        if self.ply == 0 {
            self.analyzing = false;
            self.current_sheet = None;
            self.selected_concept_idx = None;
            self.commentary_text =
                "Initial position. Play a move on the board or step forward with '>'."
                    .to_string();
            self.commentary_status = None;
            return;
        }
        let Some(rec) = self.current_game().plies.get(self.ply - 1).cloned() else {
            return;
        };
        self.analyzing = true;
        let game_id = self.game_idx;
        let ply = self.ply;
        let recent = self.current_game().recent_moves_before(ply, 6);
        let analyzer = Arc::clone(&self.analyzer);
        self.analysis_latest
            .request((game_id, ply, rec, recent), move |(gid, p, r, rec_str)| {
                let res = {
                    let mut guard = analyzer.lock().expect("analyzer lock");
                    guard
                        .analyze_move_with_context(&r.fen_before, &r.uci, rec_str)
                        .map_err(|e| e.to_string())
                };
                AnalysisOutput {
                    game_id: gid,
                    ply: p,
                    sheet: res,
                }
            });
    }

    fn start_model_download(&mut self, entry: CatalogModel) {
        if self.downloading.is_some() || self.loading_model {
            return;
        }
        self.downloading = Some((entry.display_name.to_string(), 0, None));
        self.llm_last_error = None;
        let tx = self.bg_tx.clone();
        let waker = self.waker.clone();
        std::thread::spawn(move || {
            let wake = || {
                if let Some(w) = &waker {
                    w();
                }
            };
            let dest = models_dir();
            let dl_name = entry.display_name.to_string();
            let res = download_model(&entry, &dest, &mut |dl, tot| {
                let _ = tx.send(BgEvent::DownloadProgress {
                    display_name: dl_name.clone(),
                    downloaded: dl,
                    total: tot,
                });
                wake();
            });
            let complete = match res {
                Ok(path) => match EmbeddedLlm::load(&path, entry.display_name) {
                    Ok(llm) => {
                        let all = discover_local_models();
                        let idx = all
                            .iter()
                            .position(|m| m.path == path || m.filename == entry.filename)
                            .unwrap_or(0);
                        Ok((all, idx, llm))
                    }
                    Err(e) => Err(e.to_string()),
                },
                Err(e) => Err(e.to_string()),
            };
            let _ = tx.send(BgEvent::DownloadComplete { result: complete });
            wake();
        });
    }

    fn switch_to_local_model(&mut self, idx: usize) {
        if self.downloading.is_some() || self.loading_model || idx >= self.local_models.len() {
            return;
        }
        self.selected_model_idx = Some(idx);
        let target = self.local_models[idx].clone();
        self.loading_model = true;
        let tx = self.bg_tx.clone();
        let waker = self.waker.clone();
        std::thread::spawn(move || {
            let res = EmbeddedLlm::load(&target.path, &target.display_name)
                .map(|llm| (idx, llm))
                .map_err(|e| e.to_string());
            let _ = tx.send(BgEvent::LlmSwitched { result: res });
            if let Some(w) = waker {
                w();
            }
        });
    }

    fn switch_to_offline(&mut self) {
        self.selected_model_idx = None;
        self.embedded_llm = None;
        self.loading_model = false;
        if self.current_sheet.is_some() {
            self.request_commentary(None);
        }
    }

    fn cycle_model(&mut self) {
        if self.downloading.is_some() || self.loading_model || self.local_models.is_empty() {
            return;
        }
        let next_idx = match self.selected_model_idx {
            Some(i) if i + 1 < self.local_models.len() => Some(i + 1),
            Some(_) => None,
            None => Some(0),
        };
        match next_idx {
            Some(idx) => self.switch_to_local_model(idx),
            None => self.switch_to_offline(),
        }
    }

    fn start_open_benchmark(&mut self) {
        if self.bench_running {
            return;
        }
        self.bench_running = true;
        self.bench_status = "Starting ChessQA & Lichess Puzzles evaluation…".to_string();
        let tx = self.bg_tx.clone();
        let waker = self.waker.clone();
        let analyzer = Arc::clone(&self.analyzer);
        let llm = self.embedded_llm.clone();

        std::thread::spawn(move || {
            let wake = || {
                if let Some(w) = &waker {
                    w();
                }
            };
            let mut guard = analyzer.lock().expect("analyzer lock");
            let res = run_open_benchmark_suite(&mut guard, llm.as_ref(), 8, &mut |status| {
                let _ = tx.send(BgEvent::BenchProgress {
                    status: status.to_string(),
                });
                wake();
            })
            .map_err(|e| e.to_string());
            let _ = tx.send(BgEvent::BenchDone { result: res });
            wake();
        });
    }

    fn start_sft_export(&mut self) {
        if self.bench_running {
            return;
        }
        self.bench_running = true;
        self.bench_status = "Exporting Stockfish + ACT-Eval verified SFT dataset…".to_string();
        let tx = self.bg_tx.clone();
        let waker = self.waker.clone();
        let analyzer = Arc::clone(&self.analyzer);

        std::thread::spawn(move || {
            let wake = || {
                if let Some(w) = &waker {
                    w();
                }
            };
            let out_dir = default_sft_dir();
            let mut guard = analyzer.lock().expect("analyzer lock");
            let res = export_open_sft_dataset(&mut guard, 20, 10, &out_dir, &mut |status| {
                let _ = tx.send(BgEvent::BenchProgress {
                    status: status.to_string(),
                });
                wake();
            })
            .map_err(|e| e.to_string());
            let _ = tx.send(BgEvent::SftDone { result: res });
            wake();
        });
    }

    fn request_commentary(&mut self, question: Option<String>) {
        let Some(sheet) = self.current_sheet.clone() else {
            return;
        };
        self.commentary_request_id += 1;
        let req_id = self.commentary_request_id;
        self.active_commentary_id.store(req_id, Ordering::SeqCst);
        self.is_streaming = true;
        self.commentary_text.clear();
        self.commentary_status = None;
        self.llm_last_error = None;

        let level = self.coaching_level;
        let embedded = self.embedded_llm.clone();
        let tx = self.bg_tx.clone();
        let waker = self.waker.clone();
        let analyzer = Arc::clone(&self.analyzer);
        let active_id = Arc::clone(&self.active_commentary_id);

        std::thread::spawn(move || {
            let wake = || {
                if let Some(w) = &waker {
                    w();
                }
            };
            let is_cancelled = || active_id.load(Ordering::SeqCst) != req_id;
            if is_cancelled() {
                return;
            }

            let hyp_sheet = if let Some(q) = &question {
                let cand = extract_legal_question_moves(&sheet.fen_before, q);
                if let Some((_, mv)) = cand.first() {
                    let uci = UciMove::from_move(mv, CastlingMode::Standard).to_string();
                    let mut guard = analyzer.lock().expect("analyzer lock");
                    guard
                        .analyze_move_and_build_factsheet(&sheet.fen_before, &uci)
                        .ok()
                } else {
                    None
                }
            } else {
                None
            };

            if is_cancelled() {
                return;
            }

            let model_label = embedded
                .as_ref()
                .map(|m| format!("{} (Metal)", m.display_name()))
                .unwrap_or_else(|| "Offline Grounded Coach".to_string());

            let _ = tx.send(BgEvent::CommentaryStart {
                request_id: req_id,
                model_name: model_label,
            });
            wake();

            let mut llm_err: Option<String> = None;
            let res = if let Some(llm) = embedded {
                let cancellable = CancellableLlm {
                    llm: &llm,
                    is_cancelled: &is_cancelled,
                };
                let mut noop = |_tok: &str| {};
                match generate_verified_commentary(
                    &cancellable,
                    &sheet,
                    level,
                    question.as_deref(),
                    hyp_sheet.as_ref(),
                    &mut noop,
                ) {
                    Ok(r) => Ok(r),
                    Err(CommentaryError::Cancelled) => return,
                    Err(e) => {
                        llm_err = Some(e.to_string());
                        let coach = OfflineGroundedCoach {
                            sheet: &sheet,
                            level,
                            question: question.as_deref(),
                            hypothetical_sheet: hyp_sheet.as_ref(),
                        };
                        generate_verified_commentary(
                            &coach,
                            &sheet,
                            level,
                            question.as_deref(),
                            hyp_sheet.as_ref(),
                            &mut |_| {},
                        )
                        .map_err(|err| err.to_string())
                    }
                }
            } else {
                let coach = OfflineGroundedCoach {
                    sheet: &sheet,
                    level,
                    question: question.as_deref(),
                    hypothetical_sheet: hyp_sheet.as_ref(),
                };
                generate_verified_commentary(
                    &coach,
                    &sheet,
                    level,
                    question.as_deref(),
                    hyp_sheet.as_ref(),
                    &mut |_| {},
                )
                .map_err(|e| e.to_string())
            };

            if is_cancelled() {
                return;
            }

            let _ = tx.send(BgEvent::CommentaryDone {
                request_id: req_id,
                result: res,
                llm_error: llm_err,
            });
            wake();
        });
    }

    fn handle_square_press(&mut self, sq: Square) {
        let pos = self.current_pos();
        if let Some(from) = self.selected_sq {
            if from == sq {
                self.selected_sq = None;
                return;
            }
            if let Some(mv) = find_legal_move(&pos, from, sq)
                && let Ok(new_game) = self.current_game().play_move_from(self.ply, &mv)
            {
                self.clear_review();
                self.games[self.game_idx].game = new_game;
                self.ply = self.current_game().plies.len();
                self.selected_sq = None;
                self.recompute_eval_curve();
                self.request_analysis_for_current_ply();
                return;
            }
        }
        if let Some(piece) = pos.board().piece_at(sq)
            && piece.color == pos.turn()
        {
            self.selected_sq = Some(sq);
        } else {
            self.selected_sq = None;
        }
    }

    fn submit_qa(&mut self) {
        let q = self.qa_input.text.trim().to_string();
        if q.is_empty() {
            return;
        }
        self.qa_input.text.clear();
        self.qa_input.anchor = 0;
        self.qa_input.focus = 0;
        self.request_commentary(Some(q));
    }

    fn load_pgn_from_modal(&mut self) {
        let raw = self.pgn_input.text.trim().to_string();
        match parse_pgn(&raw) {
            Ok(game) if !game.plies.is_empty() => {
                let label = if game.title.len() > 20 {
                    format!("{}…", &game.title[..19])
                } else {
                    game.title.clone()
                };
                self.clear_review();
                self.games.push(GameEntry {
                    label,
                    game,
                    default_ply: 1,
                });
                self.game_idx = self.games.len() - 1;
                self.pgn_modal_open = false;
                self.pgn_error = None;
                self.recompute_eval_curve();
                self.jump_to_ply(1);
            }
            Ok(_) => {
                self.pgn_error = Some("PGN parsed, but contained zero moves.".into());
            }
            Err(e) => {
                self.pgn_error = Some(format!("{e}"));
            }
        }
    }
}

fn score_turning_point_candidate(
    sheet: &PositionFactSheet,
    before_a: &EngineAnalysis,
    san: &str,
    ply_num: usize,
) -> Option<(i32, &'static str, String)> {
    if san.ends_with('#') {
        return Some((1000, "#", "Checkmate".to_string()));
    }
    let cp_loss = sheet.cp_loss;
    let eval_before = sheet.eval_best.to_white_cp_clamped();
    let eval_after = sheet.eval_after.to_white_cp_clamped();
    let eval_swing = (eval_after - eval_before).abs();

    // Gap between 1st and 2nd best engine move (measures "only move" / sharp tactical uniqueness).
    let second_gap = match (before_a.pvs.first(), before_a.pvs.get(1)) {
        (Some(p1), Some(p2)) => (p1.score.to_white_cp_clamped() - p2.score.to_white_cp_clamped()).abs(),
        _ => 0,
    };

    if matches!(sheet.move_quality, MoveQuality::Blunder) || cp_loss >= 200 {
        let loss_str = format!("Blunder (-{:.1})", cp_loss as f32 / 100.0);
        return Some((520 + cp_loss.min(600), "??", loss_str));
    }
    if sheet.move_character.contains("sacrifice") && cp_loss <= 45 {
        return Some((490, "!!", "Brilliant sacrifice".to_string()));
    }
    if matches!(sheet.move_quality, MoveQuality::Mistake) || cp_loss >= 110 {
        let loss_str = format!("Mistake (-{:.1})", cp_loss as f32 / 100.0);
        return Some((360 + cp_loss.min(300), "?", loss_str));
    }

    // Skip routine early opening book moves unless a mistake/sacrifice happened above.
    if ply_num <= 6 && eval_swing < 130 {
        return None;
    }

    let has_new_tactic = !sheet.new_motifs_after.is_empty() || sheet.pv_tactical_setup.is_some();
    if cp_loss <= 35 && (second_gap >= 150 || (has_new_tactic && second_gap >= 80)) {
        let label = if second_gap >= 220 {
            "Only winning move".to_string()
        } else {
            "Key tactical shot".to_string()
        };
        return Some((280 + second_gap.min(300), "!", label));
    }
    if matches!(sheet.move_quality, MoveQuality::Inaccuracy) && cp_loss >= 75 {
        return Some((
            190 + cp_loss,
            "?!",
            format!("Inaccuracy (-{:.1})", cp_loss as f32 / 100.0),
        ));
    }
    if eval_swing >= 150 {
        return Some((220 + eval_swing.min(250), "!", "Decisive swing".to_string()));
    }
    None
}

fn find_legal_move(pos: &Chess, from: Square, to: Square) -> Option<Move> {
    let legal = pos.legal_moves();
    legal
        .iter()
        .find(|m| {
            m.from() == Some(from)
                && m.to() == to
                && m.promotion().is_none_or(|r| r == shakmaty::Role::Queen)
        })
        .cloned()
        .or_else(|| {
            legal
                .into_iter()
                .find(|m| m.from() == Some(from) && m.to() == to)
        })
}

fn setup(s: &mut State, waker: Waker) {
    s.waker = Some(waker.clone());
    s.analysis_latest.set_waker(waker.clone());

    let tx = s.bg_tx.clone();
    let analyzer = Arc::clone(&s.analyzer);
    std::thread::spawn(move || {
        let auto = ChessAnalyzer::auto();
        let engine_label = if auto.is_stockfish() {
            auto.backend_name().to_string()
        } else {
            "Built-in Search".to_string()
        };
        *analyzer.lock().expect("analyzer lock") = auto;

        let local_models = discover_local_models();
        let (loaded_llm, llm_error) = if let Some(first) = local_models.first() {
            match EmbeddedLlm::load(&first.path, &first.display_name) {
                Ok(llm) => (Some((0usize, llm)), None),
                Err(e) => (None, Some(e.to_string())),
            }
        } else {
            (None, None)
        };

        let _ = tx.send(BgEvent::StartupReady {
            local_models,
            loaded_llm,
            engine_label,
            llm_error,
        });
        waker();
    });
}

fn poll(s: &mut State, _now: f64, _tx: &mut Tx) -> bool {
    let mut changed = false;

    if let Some(out) = s.analysis_latest.take()
        && out.game_id == s.game_idx
        && out.ply == s.ply
    {
        s.analyzing = false;
        changed = true;
        match out.sheet {
            Ok(sheet) => {
                if out.ply < s.eval_history.len() {
                    s.eval_history[out.ply] = sheet.eval_after.white_win_prob();
                }
                s.selected_concept_idx = (!sheet.prioritized_concepts.is_empty()).then_some(0);
                s.current_sheet = Some(sheet);
                s.request_commentary(None);
            }
            Err(e) => {
                s.commentary_text = format!("Engine error: {e}");
                s.commentary_status = None;
            }
        }
    }

    while let Ok(ev) = s.bg_rx.try_recv() {
        changed = true;
        match ev {
            BgEvent::StartupReady {
                local_models,
                loaded_llm,
                engine_label,
                llm_error,
            } => {
                let upgraded_engine = engine_label != s.engine_label;
                s.engine_label = engine_label;
                s.local_models = local_models;
                s.llm_last_error = llm_error;
                let has_llm = loaded_llm.is_some();
                if let Some((idx, llm)) = loaded_llm {
                    s.selected_model_idx = Some(idx);
                    s.embedded_llm = Some(llm);
                    s.show_setup_banner = false;
                }
                if (has_llm || upgraded_engine) && s.ply > 0 {
                    s.request_analysis_for_current_ply();
                }
            }
            BgEvent::DownloadProgress {
                display_name,
                downloaded,
                total,
            } => {
                s.downloading = Some((display_name, downloaded, total));
            }
            BgEvent::DownloadComplete { result } => {
                s.downloading = None;
                match result {
                    Ok((all, idx, llm)) => {
                        s.local_models = all;
                        s.selected_model_idx = Some(idx);
                        s.embedded_llm = Some(llm);
                        s.show_setup_banner = false;
                        s.llm_last_error = None;
                        if s.current_sheet.is_some() {
                            s.request_commentary(None);
                        }
                    }
                    Err(e) => {
                        s.llm_last_error = Some(format!("Download failed: {e}"));
                    }
                }
            }
            BgEvent::LlmSwitched { result } => {
                s.loading_model = false;
                match result {
                    Ok((idx, llm)) => {
                        s.selected_model_idx = Some(idx);
                        s.embedded_llm = Some(llm);
                        s.llm_last_error = None;
                        if s.current_sheet.is_some() {
                            s.request_commentary(None);
                        }
                    }
                    Err(e) => {
                        s.llm_last_error = Some(e);
                    }
                }
            }
            BgEvent::CommentaryStart {
                request_id,
                model_name,
            } => {
                if request_id == s.commentary_request_id {
                    s.commentary_model = model_name;
                }
            }
            BgEvent::CommentaryDone {
                request_id,
                result,
                llm_error,
            } => {
                if request_id == s.commentary_request_id {
                    s.is_streaming = false;
                    s.llm_last_error = llm_error;
                    match result {
                        Ok(res) => {
                            s.commentary_text = res.text;
                            s.commentary_status = Some(res.status);
                            s.commentary_model = res.model_name;
                        }
                        Err(e) => {
                            s.commentary_text = format!("Commentary failed: {e}");
                            s.commentary_status = None;
                        }
                    }
                }
            }
            BgEvent::ReviewProgress {
                request_id,
                status,
                eval_curve,
            } => {
                if request_id == s.review_request_id {
                    s.review_status = status;
                    if let Some(curve) = eval_curve {
                        s.eval_history = curve;
                    }
                }
            }
            BgEvent::ReviewTurningPointsFound {
                request_id,
                points,
                eval_curve,
            } => {
                if request_id == s.review_request_id {
                    s.eval_history = eval_curve;
                    s.turning_points = points;
                    if let Some(first) = s.turning_points.first()
                        && s.ply <= 1
                    {
                        let target = first.ply;
                        s.jump_to_ply(target);
                    }
                }
            }
            BgEvent::ReviewPointAnnotated {
                request_id,
                ply,
                result,
            } => {
                if request_id == s.review_request_id {
                    if let Some(tp) = s.turning_points.iter_mut().find(|tp| tp.ply == ply) {
                        tp.commentary = Some(result.clone());
                    }
                    if s.ply == ply {
                        s.is_streaming = false;
                        s.commentary_text = result.text;
                        s.commentary_status = Some(result.status);
                        s.commentary_model = result.model_name;
                    }
                }
            }
            BgEvent::ReviewDone { request_id, status } => {
                if request_id == s.review_request_id {
                    s.review_running = false;
                    s.review_status = status;
                }
            }
            BgEvent::BenchProgress { status } => {
                s.bench_status = status;
            }
            BgEvent::BenchDone { result } => {
                s.bench_running = false;
                match result {
                    Ok(rep) => {
                        s.bench_status = format!(
                            "Benchmark complete ({}, {}).",
                            rep.model_name, rep.engine_name
                        );
                        s.bench_report = Some(rep);
                    }
                    Err(e) => {
                        s.bench_status = format!("Benchmark error: {e}");
                    }
                }
            }
            BgEvent::SftDone { result } => {
                s.bench_running = false;
                match result {
                    Ok(stats) => {
                        let msg = format!(
                            "Exported {} train + {} valid SFT rows (Lichess {}, ChessQA {}) to {}",
                            stats.train_rows,
                            stats.valid_rows,
                            stats.lichess_used,
                            stats.chessqa_used,
                            stats.out_dir.display()
                        );
                        s.sft_status = Some(msg.clone());
                        s.bench_status = msg;
                    }
                    Err(e) => {
                        s.bench_status = format!("SFT export error: {e}");
                    }
                }
            }
        }
    }

    changed
}

fn on_key(s: &mut State, ev: &KeyEvent, _tx: &mut Tx) -> bool {
    if s.qa_input.focused || s.pgn_input.focused {
        if ev.key == Key::Escape {
            s.pgn_modal_open = false;
            return true;
        }
        return false;
    }
    match ev.key {
        Key::Escape => {
            if s.bench_modal_open {
                s.bench_modal_open = false;
                true
            } else if s.pgn_modal_open {
                s.pgn_modal_open = false;
                true
            } else if s.show_theme_drawer {
                s.show_theme_drawer = false;
                true
            } else if s.selected_sq.is_some() {
                s.selected_sq = None;
                true
            } else {
                false
            }
        }
        Key::Left => {
            if s.ply > 0 {
                s.jump_to_ply(s.ply - 1);
            }
            true
        }
        Key::Right => {
            let max = s.current_game().plies.len();
            if s.ply < max {
                s.jump_to_ply(s.ply + 1);
            }
            true
        }
        Key::Home => {
            s.jump_to_ply(0);
            true
        }
        Key::End => {
            let max = s.current_game().plies.len();
            s.jump_to_ply(max);
            true
        }
        _ => false,
    }
}

fn view(s: &State, _cx: &mut Cx<State>) -> El {
    let t = theme(s.theme_id);

    let mut root = col()
        .w_full()
        .h_full()
        .fill(t.bg)
        .child(render_header(s, &t));

    if s.show_theme_drawer {
        root = root.child(render_theme_bar(s, &t));
    }

    root = root.child(
        row()
            .w_full()
            .grow(1.0)
            .shrink()
            .min_h(0.0)
            .padding(16.0)
            .gap(16.0)
            .child(render_left_stage(s, &t))
            .child(render_right_panel(s, &t)),
    );

    if s.pgn_modal_open {
        root = root.child(render_pgn_modal(s, &t));
    }
    if s.bench_modal_open {
        root = root.child(render_bench_modal(s, &t));
    }
    root
}

fn render_header(s: &State, t: &Theme) -> El {
    let mut game_pills = row().gap(5.0).center_y();
    for (idx, g) in s.games.iter().take(4).enumerate() {
        let active = idx == s.game_idx;
        let pill = el()
            .key(format!("game-{idx}"))
            .px(10.0)
            .py(5.0)
            .radius(radius::SM)
            .fill(if active { t.surface_raised } else { t.surface_subtle })
            .border(1.0, if active { t.accent.alpha(0.7) } else { t.border })
            .on_press(move |st: &mut State| {
                st.clear_review();
                st.game_idx = idx;
                st.recompute_eval_curve();
                let default_p = st.games[idx].default_ply.min(st.games[idx].game.plies.len());
                st.jump_to_ply(default_p);
            })
            .child(
                text(g.label.clone())
                    .font(TextStyle::new(11.5, if active { 600.0 } else { 500.0 }))
                    .color(if active { t.text_primary } else { t.text_muted }),
            );
        game_pills = game_pills.child(pill);
    }

    let pgn_btn = el()
        .key("btn-open-pgn")
        .px(10.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(t.surface_raised)
        .border(1.0, t.border)
        .on_press(|st: &mut State| {
            st.pgn_modal_open = true;
            st.pgn_error = None;
        })
        .child(
            text("+ PGN")
                .font(TextStyle::new(11.5, 500.0))
                .color(t.text_primary),
        );

    let review_btn = el()
        .key("btn-review-game")
        .px(10.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(if s.review_running {
            t.warning.alpha(0.18)
        } else {
            t.accent_soft
        })
        .border(
            1.0,
            if s.review_running {
                t.warning.alpha(0.75)
            } else {
                t.accent.alpha(0.75)
            },
        )
        .on_press(|st: &mut State| {
            if st.review_running {
                st.cancel_review();
            } else {
                st.start_game_review();
            }
        })
        .child(
            text(if s.review_running {
                "Stop Review"
            } else {
                "Review Game"
            })
            .font(TextStyle::new(11.5, 600.0))
            .color(if s.review_running {
                t.warning
            } else {
                t.accent
            }),
        );

    let mut level_pills = row()
        .gap(2.0)
        .padding(2.0)
        .radius(radius::SM)
        .fill(t.surface_subtle)
        .border(1.0, t.border)
        .center_y();
    for lvl in [
        CoachingLevel::Beginner800,
        CoachingLevel::Club1500,
        CoachingLevel::Master2200,
    ] {
        let active = s.coaching_level == lvl;
        let pill = el()
            .key(format!("lvl-{}", lvl.label()))
            .px(8.0)
            .py(3.5)
            .radius(4.0)
            .fill(if active { t.accent_soft } else { Color::TRANSPARENT })
            .on_press(move |st: &mut State| {
                st.coaching_level = lvl;
                st.request_commentary(None);
            })
            .child(
                text(lvl.label())
                    .font(TextStyle::new(11.0, 600.0).mono())
                    .color(if active { t.accent } else { t.text_muted }),
            );
        level_pills = level_pills.child(pill);
    }

    let model_btn = el()
        .key("btn-cycle-model")
        .px(9.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(t.surface_raised)
        .border(1.0, t.border)
        .on_press(|st: &mut State| st.cycle_model())
        .child(
            text(s.selected_model_label())
                .font(TextStyle::new(11.0, 500.0))
                .color(if s.embedded_llm.is_some() {
                    t.success
                } else {
                    t.text_muted
                }),
        );

    let theme_btn = el()
        .key("btn-theme-drawer")
        .px(9.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(if s.show_theme_drawer {
            t.accent_soft
        } else {
            t.surface_raised
        })
        .border(1.0, if s.show_theme_drawer { t.accent } else { t.border })
        .on_press(|st: &mut State| st.show_theme_drawer = !st.show_theme_drawer)
        .child(
            row()
                .gap(6.0)
                .center_y()
                .child(el().size(8.0, 8.0).radius(4.0).fill(t.accent))
                .child(
                    text(t.id.short_name())
                        .font(TextStyle::new(11.5, 500.0))
                        .color(if s.show_theme_drawer {
                            t.accent
                        } else {
                            t.text_primary
                        }),
                ),
        );

    let bench_btn = el()
        .key("btn-open-bench")
        .px(9.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(if s.bench_modal_open {
            t.accent_soft
        } else {
            t.surface_raised
        })
        .border(1.0, if s.bench_modal_open { t.accent } else { t.border })
        .on_press(|st: &mut State| st.bench_modal_open = !st.bench_modal_open)
        .child(
            text("Bench & Train")
                .font(TextStyle::new(11.5, 500.0))
                .color(if s.bench_modal_open {
                    t.accent
                } else {
                    t.text_primary
                }),
        );

    let models_btn = el()
        .key("btn-models-drawer")
        .px(9.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(if s.show_models_drawer {
            t.accent_soft
        } else {
            t.surface_raised
        })
        .border(1.0, if s.show_models_drawer { t.accent } else { t.border })
        .on_press(|st: &mut State| st.show_models_drawer = !st.show_models_drawer)
        .child(
            text("Models")
                .font(TextStyle::new(11.5, 500.0))
                .color(if s.show_models_drawer {
                    t.accent
                } else {
                    t.text_primary
                }),
        );

    let flip_btn = el()
        .key("btn-flip")
        .px(9.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(t.surface_raised)
        .border(1.0, t.border)
        .on_press(|st: &mut State| st.flipped = !st.flipped)
        .child(
            text("Flip")
                .font(TextStyle::new(11.5, 500.0))
                .color(t.text_primary),
        );

    row()
        .key("header-bar")
        .w_full()
        .h(54.0)
        .pl(84.0)
        .pr(16.0)
        .gap(10.0)
        .center_y()
        .fill(t.surface)
        .border_sides([0.0, 0.0, 1.0, 0.0], t.border)
        .child(
            el().window_drag().child(
                text("Chess CommNet")
                    .font(TextStyle::new(14.5, 700.0).tracking(-0.3))
                    .color(t.text_primary),
            ),
        )
        .child(game_pills)
        .child(pgn_btn)
        .child(review_btn)
        .child(spacer())
        .child(level_pills)
        .child(theme_btn)
        .child(bench_btn)
        .child(models_btn)
        .child(model_btn)
        .child(flip_btn)
}

fn render_theme_bar(s: &State, t: &Theme) -> El {
    let mut cards = row().gap(8.0).center_y();
    for id in ThemeId::ALL {
        let th = theme(id);
        let active = s.theme_id == id;
        let swatch = col()
            .size(22.0, 22.0)
            .radius(4.0)
            .clip_rounded(4.0)
            .border(1.0, th.border_strong)
            .child(
                row()
                    .w_full()
                    .h(11.0)
                    .child(el().w(11.0).h_full().fill(th.sq_light))
                    .child(el().w(11.0).h_full().fill(th.sq_dark)),
            )
            .child(
                row()
                    .w_full()
                    .h(11.0)
                    .child(el().w(11.0).h_full().fill(th.sq_dark))
                    .child(el().w(11.0).h_full().fill(th.sq_light)),
            );

        let card = el()
            .key(format!("theme-{}", id.id()))
            .px(10.0)
            .py(6.0)
            .radius(radius::SM)
            .fill(if active {
                t.accent_soft
            } else {
                t.surface_raised
            })
            .border(1.0, if active { t.accent } else { t.border })
            .on_press(move |st: &mut State| {
                st.theme_id = id;
            })
            .child(
                row()
                    .gap(8.0)
                    .center_y()
                    .child(swatch)
                    .child(
                        col()
                            .gap(1.0)
                            .child(
                                text(id.name())
                                    .font(TextStyle::new(11.5, 600.0))
                                    .color(if active { t.accent } else { t.text_primary }),
                            )
                            .child(
                                text(if id.is_light() { "Light palette" } else { "Dark palette" })
                                    .font(TextStyle::new(9.5, 400.0))
                                    .color(t.text_muted),
                            ),
                    )
                    .child(el().size(7.0, 7.0).radius(3.5).fill(th.accent)),
            );
        cards = cards.child(card);
    }

    row()
        .key("theme-drawer")
        .w_full()
        .px(16.0)
        .py(8.0)
        .gap(12.0)
        .center_y()
        .fill(t.surface_subtle)
        .border_sides([0.0, 0.0, 1.0, 0.0], t.border)
        .child(
            text("Appearance:")
                .font(TextStyle::new(11.0, 600.0))
                .color(t.text_muted),
        )
        .child(cards)
}

fn render_player_strip(
    s: &State,
    pos: &Chess,
    side: ChessColor,
    t: &Theme,
) -> El {
    let headers = &s.current_game().headers;
    let raw_name = match side {
        ChessColor::White => &headers.white,
        ChessColor::Black => &headers.black,
    };
    let display_name = if raw_name.trim().is_empty() {
        if side == ChessColor::White {
            "White".to_string()
        } else {
            "Black".to_string()
        }
    } else {
        raw_name.clone()
    };

    let my_mat = material_points(pos, side);
    let opp_mat = material_points(pos, !side);
    let adv = my_mat - opp_mat;
    let is_turn = pos.turn() == side;

    let token_fill = if side == ChessColor::White {
        t.eval_white
    } else {
        t.eval_black
    };

    let mut strip = row()
        .key(format!(
            "player-{}",
            if side == ChessColor::White { "w" } else { "b" }
        ))
        .w(BOARD_FRAME_SIZE)
        .px(10.0)
        .py(6.0)
        .gap(8.0)
        .center_y()
        .radius(radius::SM)
        .fill(t.surface)
        .border(1.0, if is_turn { t.accent.alpha(0.55) } else { t.border })
        .child(
            el().size(12.0, 12.0)
                .radius(3.0)
                .fill(token_fill)
                .border(1.0, t.border_strong),
        )
        .child(
            text(display_name)
                .font(TextStyle::new(12.0, 600.0))
                .color(t.text_primary),
        );

    if adv > 0 {
        strip = strip.child(
            el().px(6.0)
                .py(1.5)
                .radius(4.0)
                .fill(t.surface_raised)
                .border(1.0, t.border)
                .child(
                    text(format!("+{adv}"))
                        .font(TextStyle::new(10.5, 600.0).mono())
                        .color(t.text_secondary),
                ),
        );
    }

    strip = strip.child(spacer());

    if is_turn {
        strip = strip.child(
            row()
                .gap(5.0)
                .center_y()
                .child(el().size(6.0, 6.0).radius(3.0).fill(t.accent))
                .child(
                    text("to move")
                        .font(TextStyle::new(10.5, 500.0))
                        .color(t.text_muted),
                ),
        );
    }

    strip
}

fn render_left_stage(s: &State, t: &Theme) -> El {
    let pos = s.current_pos();
    let eval_score = s
        .current_sheet
        .as_ref()
        .map(|sh| sh.eval_after)
        .unwrap_or(EvalScore::Centipawns(0));

    let eval_bar = render_eval_bar(eval_score, s.flipped, t);

    let board_cfg = BoardViewConfig {
        pos: &pos,
        flipped: s.flipped,
        selected: s.selected_sq,
        last_move: s.last_move_squares(),
        sheet: s.current_sheet.as_ref(),
        active_concept: s.selected_concept_idx,
        theme: t,
    };
    let board_el = render_board(&board_cfg, |st: &mut State, sq| st.handle_square_press(sq));
    let controls = render_controls_bar(s, t);

    let (top_side, bot_side) = if s.flipped {
        (ChessColor::White, ChessColor::Black)
    } else {
        (ChessColor::Black, ChessColor::White)
    };

    col()
        .key("left-stage")
        .gap(8.0)
        .child(
            row()
                .gap(10.0)
                .center_y()
                .child(el().w(24.0))
                .child(render_player_strip(s, &pos, top_side, t)),
        )
        .child(
            row()
                .gap(10.0)
                .child(eval_bar)
                .child(board_el),
        )
        .child(
            row()
                .gap(10.0)
                .center_y()
                .child(el().w(24.0))
                .child(render_player_strip(s, &pos, bot_side, t)),
        )
        .child(controls)
}

fn render_eval_bar(score: EvalScore, flipped: bool, t: &Theme) -> El {
    let bar_h = BOARD_FRAME_SIZE;
    let white_prob = score.white_win_prob().clamp(0.05, 0.95);
    let top_is_white = flipped;
    let top_frac = if top_is_white {
        white_prob
    } else {
        1.0 - white_prob
    };
    let top_h = (bar_h * top_frac).round();
    let bot_h = (bar_h - top_h).max(0.0);

    let (top_color, bot_color) = if top_is_white {
        (t.eval_white, t.eval_black)
    } else {
        (t.eval_black, t.eval_white)
    };

    let label = score.format_short();
    let label_on_white = white_prob >= 0.5;

    el().key("eval-bar")
        .size(24.0, bar_h)
        .radius(6.0)
        .clip_rounded(6.0)
        .border(1.0, t.border_strong)
        .child(
            col()
                .w_full()
                .h_full()
                .child(
                    el().key("eval-top")
                        .w_full()
                        .h(top_h)
                        .fill(top_color)
                        .motion(motion::SNAPPY),
                )
                .child(
                    el().key("eval-bot")
                        .w_full()
                        .h(bot_h)
                        .fill(bot_color)
                        .motion(motion::SNAPPY),
                ),
        )
        .child(
            text(label)
                .font(TextStyle::new(8.5, 700.0).mono())
                .color(if label_on_white {
                    t.eval_black
                } else {
                    t.eval_white
                })
                .absolute(
                    1.5,
                    if label_on_white != flipped {
                        bar_h - 15.0
                    } else {
                        4.0
                    },
                ),
        )
}

fn render_controls_bar(s: &State, t: &Theme) -> El {
    let total = s.current_game().plies.len();
    let nav_btn = |key: &'static str, lbl: &'static str, target_ply: usize| {
        el().key(key)
            .px(11.0)
            .py(6.5)
            .radius(radius::SM)
            .fill(t.surface_raised)
            .border(1.0, t.border)
            .on_press(move |st: &mut State| st.jump_to_ply(target_ply))
            .child(
                text(lbl)
                    .font(TextStyle::new(12.0, 600.0).mono())
                    .color(t.text_primary),
            )
    };

    let quality_badge = if let Some(sh) = &s.current_sheet {
        let q_color = match sh.move_quality {
            MoveQuality::Brilliant | MoveQuality::Best => t.success,
            MoveQuality::Good => t.info,
            MoveQuality::Inaccuracy => t.warning,
            MoveQuality::Mistake | MoveQuality::Blunder => t.danger,
        };
        let txt = if sh.cp_loss > 0 {
            format!(
                "{} · {} (-{:.1})",
                sh.played_move_san,
                sh.move_quality.label(),
                sh.cp_loss as f32 / 100.0
            )
        } else {
            format!("{} · {}", sh.played_move_san, sh.move_quality.label())
        };
        el().key("quality-badge")
            .px(10.0)
            .py(5.5)
            .radius(radius::SM)
            .fill(q_color.alpha(0.14))
            .border(1.0, q_color.alpha(0.55))
            .child(
                text(txt)
                    .font(TextStyle::new(11.5, 600.0))
                    .color(q_color),
            )
    } else {
        el().key("quality-badge")
            .px(10.0)
            .py(5.5)
            .child(
                text("Start position")
                    .font(TextStyle::new(11.5, 500.0))
                    .color(t.text_muted),
            )
    };

    let explain_btn = el()
        .key("btn-explain")
        .px(12.0)
        .py(6.5)
        .radius(radius::SM)
        .fill(t.accent)
        .on_press(|st: &mut State| {
            if st.current_sheet.is_some() {
                st.request_commentary(None);
            } else {
                st.request_analysis_for_current_ply();
            }
        })
        .child(
            text(if s.analyzing { "Analyzing…" } else { "Explain Move" })
                .font(TextStyle::new(12.0, 600.0))
                .color(t.on_accent),
        );

    row()
        .key("controls-bar")
        .w(BOARD_FRAME_SIZE + 34.0)
        .px(10.0)
        .py(7.0)
        .gap(5.0)
        .center_y()
        .radius(radius::MD)
        .fill(t.surface)
        .border(1.0, t.border)
        .child(nav_btn("nav-start", "|<", 0))
        .child(nav_btn("nav-prev", "<", s.ply.saturating_sub(1)))
        .child(nav_btn("nav-next", ">", (s.ply + 1).min(total)))
        .child(nav_btn("nav-end", ">|", total))
        .child(
            text(format!("{}/{total}", s.ply))
                .font(TextStyle::new(11.0, 600.0).mono())
                .color(t.text_muted)
                .px(4.0),
        )
        .child(spacer())
        .child(quality_badge)
        .child(explain_btn)
}

fn turning_point_color(tag: &str, t: &Theme) -> Color {
    match tag {
        "??" | "?" => t.danger,
        "?!" => t.warning,
        "!!" | "!" | "#" => t.success,
        _ => t.accent,
    }
}

fn render_turning_points_card(s: &State, t: &Theme) -> El {
    let annotated = s
        .turning_points
        .iter()
        .filter(|tp| tp.commentary.is_some())
        .count();
    let total = s.turning_points.len();
    let subtitle = if !s.review_status.is_empty() {
        s.review_status.clone()
    } else if total > 0 {
        format!("{annotated}/{total} annotated")
    } else {
        "Scanning game…".to_string()
    };

    let nav_small = |key: &'static str, lbl: &'static str, is_next: bool| {
        el().key(key)
            .px(7.0)
            .py(3.0)
            .radius(4.0)
            .fill(t.surface_raised)
            .border(1.0, t.border)
            .on_press(move |st: &mut State| {
                if is_next {
                    st.jump_next_turning_point();
                } else {
                    st.jump_prev_turning_point();
                }
            })
            .child(
                text(lbl)
                    .font(TextStyle::new(10.5, 600.0))
                    .color(t.text_primary),
            )
    };

    let mut header = row()
        .w_full()
        .center_y()
        .gap(6.0)
        .child(
            text("Turning Points")
                .font(TextStyle::new(11.5, 600.0))
                .color(t.text_primary),
        )
        .child(
            text(subtitle)
                .font(TextStyle::new(10.5, 500.0))
                .color(t.text_muted),
        )
        .child(spacer());

    if total > 0 {
        header = header
            .child(nav_small("tp-prev", "< Prev", false))
            .child(nav_small("tp-next", "Next >", true));
    }
    if !s.review_running {
        header = header.child(
            el().key("tp-clear")
                .px(7.0)
                .py(3.0)
                .radius(4.0)
                .fill(t.surface_subtle)
                .border(1.0, t.border)
                .on_press(|st: &mut State| st.clear_review())
                .child(
                    text("Clear")
                        .font(TextStyle::new(10.5, 500.0))
                        .color(t.text_muted),
                ),
        );
    }

    let mut card = col()
        .key("turning-points-card")
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(t.surface)
        .border(1.0, t.accent.alpha(0.45))
        .child(header);

    if !s.turning_points.is_empty() {
        let mut pills = row().w_full().wrap().gap(6.0);
        for tp in &s.turning_points {
            let active = s.ply == tp.ply;
            let c = turning_point_color(tp.tag, t);
            let ply_target = tp.ply;
            let ready = tp.commentary.is_some();
            let pill = el()
                .key(format!("tp-pill-{}", tp.ply))
                .px(8.0)
                .py(4.0)
                .radius(radius::SM)
                .fill(if active {
                    c.alpha(0.24)
                } else {
                    t.surface_subtle
                })
                .border(1.0, if active { c } else { c.alpha(0.45) })
                .on_press(move |st: &mut State| st.jump_to_ply(ply_target))
                .child(
                    row()
                        .gap(5.0)
                        .center_y()
                        .child(
                            el().size(6.0, 6.0)
                                .radius(3.0)
                                .fill(if ready { c } else { t.text_muted.alpha(0.45) }),
                        )
                        .child(
                            text(format!("{} {}", tp.move_label, tp.tag))
                                .font(TextStyle::new(11.0, if active { 700.0 } else { 600.0 }).mono())
                                .color(if active { t.text_primary } else { c }),
                        )
                        .child(
                            text(tp.reason.clone())
                                .font(TextStyle::new(10.0, 400.0))
                                .color(t.text_muted),
                        ),
                );
            pills = pills.child(pill);
        }
        card = card.child(pills);
    }

    card
}

fn render_right_panel(s: &State, t: &Theme) -> El {
    let mut panel = col()
        .key("right-panel")
        .grow(1.0)
        .shrink()
        .min_w(0.0)
        .min_h(0.0)
        .gap(10.0)
        .child(render_eval_graph(s, t));

    if s.review_running || (s.review_game_idx == Some(s.game_idx) && !s.turning_points.is_empty()) {
        panel = panel.child(render_turning_points_card(s, t));
    }

    panel
        .child(render_move_list(s, t))
        .child(render_concepts_card(s, t))
        .child(render_commentary_card(s, t))
}

fn render_eval_graph(s: &State, t: &Theme) -> El {
    let curve = &s.eval_history;
    let count = curve.len().max(2);
    const VW: f32 = 600.0;
    const VH: f32 = 52.0;

    let mut pts: Vec<[f32; 2]> = Vec::with_capacity(count);
    for idx in 0..count {
        let wp = curve.get(idx).copied().unwrap_or(0.5).clamp(0.04, 0.96);
        let x = (idx as f32 / (count - 1).max(1) as f32) * VW;
        let y = (1.0 - wp) * (VH - 6.0) + 3.0;
        pts.push([x, y]);
    }

    let mut area_poly = Vec::with_capacity(pts.len() + 2);
    area_poly.push([0.0, VH]);
    area_poly.extend_from_slice(&pts);
    area_poly.push([VW, VH]);

    let mut shape = Shape::new()
        .view_box(VW, VH)
        .line([0.0, VH * 0.5], [VW, VH * 0.5], 1.0, LineCap::Butt, t.border_strong)
        .fill(area_poly, t.eval_graph_fill);

    for seg in pts.windows(2) {
        shape = shape.line(seg[0], seg[1], 2.0, LineCap::Round, t.eval_graph_line);
    }

    // Plot colored turning-point markers right along the eval curve.
    if s.review_game_idx == Some(s.game_idx) {
        for tp in &s.turning_points {
            if let Some(pt) = pts.get(tp.ply) {
                let c = turning_point_color(tp.tag, t);
                let mut mk = Vec::with_capacity(10);
                for i in 0..10 {
                    let ang = i as f32 * std::f32::consts::TAU / 10.0;
                    let (sin, cos) = ang.sin_cos();
                    mk.push([pt[0] + cos * 3.4, pt[1] + sin * 3.4]);
                }
                shape = shape.fill(mk, c);
            }
        }
    }

    // Highlight active ply vertical cursor & point.
    let active_idx = s.ply.min(pts.len().saturating_sub(1));
    let ap = pts[active_idx];
    shape = shape.line([ap[0], 0.0], [ap[0], VH], 1.2, LineCap::Butt, t.accent.alpha(0.65));
    let mut dot = Vec::with_capacity(12);
    for i in 0..12 {
        let ang = i as f32 * std::f32::consts::TAU / 12.0;
        let (sin, cos) = ang.sin_cos();
        dot.push([ap[0] + cos * 3.8, ap[1] + sin * 3.8]);
    }
    shape = shape.fill(dot, t.accent);

    let mut hit_row = row().w_full().h_full().absolute(0.0, 0.0);
    for p in 0..curve.len() {
        hit_row = hit_row.child(
            el().key(format!("eg-{p}"))
                .grow(1.0)
                .h_full()
                .on_press(move |st: &mut State| st.jump_to_ply(p)),
        );
    }

    let eval_badge = s
        .current_sheet
        .as_ref()
        .map(|sh| sh.eval_after.format_short())
        .unwrap_or_else(|| "0.00".to_string());

    col()
        .key("eval-graph-card")
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(t.surface)
        .border(1.0, t.border)
        .child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(
                    text("Advantage Momentum")
                        .font(TextStyle::new(11.5, 600.0))
                        .color(t.text_primary),
                )
                .child(
                    el().px(6.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(t.surface_raised)
                        .border(1.0, t.border)
                        .child(
                            text(s.engine_label.clone())
                                .font(TextStyle::new(10.0, 500.0))
                                .color(t.text_muted),
                        ),
                )
                .child(spacer())
                .child(
                    text(format!("Eval {eval_badge}"))
                        .font(TextStyle::new(11.0, 600.0).mono())
                        .color(t.accent),
                ),
        )
        .child(
            el().key("eval-graph-plot")
                .w_full()
                .h(52.0)
                .radius(4.0)
                .fill(t.surface_subtle)
                .border(1.0, t.border)
                .child(canvas(shape).w_full().h(52.0))
                .child(hit_row),
        )
}

fn render_move_list(s: &State, t: &Theme) -> El {
    type MoveSlot = Option<(usize, String)>;
    struct MovePair {
        num: u32,
        white: MoveSlot,
        black: MoveSlot,
    }

    let game = s.current_game();
    let mut pairs: Vec<MovePair> = Vec::new();
    let mut i = 0;
    while i < game.plies.len() {
        let w = &game.plies[i];
        if w.is_white {
            let b = game.plies.get(i + 1).map(|m| (m.ply, m.san.clone()));
            let step = if b.is_some() { 2 } else { 1 };
            pairs.push(MovePair {
                num: w.fullmove,
                white: Some((w.ply, w.san.clone())),
                black: b,
            });
            i += step;
        } else {
            pairs.push(MovePair {
                num: w.fullmove,
                white: None,
                black: Some((w.ply, w.san.clone())),
            });
            i += 1;
        }
    }

    let mk_cell = |ply_opt: MoveSlot| {
        if let Some((ply_idx, san)) = ply_opt {
            let active = s.ply == ply_idx;
            let tp_tag = if s.review_game_idx == Some(s.game_idx) {
                s.turning_points
                    .iter()
                    .find(|tp| tp.ply == ply_idx)
                    .map(|tp| tp.tag)
            } else {
                None
            };
            let label = match tp_tag {
                Some(tag) => format!("{san}{tag}"),
                None => san,
            };
            let txt_color = if active {
                t.accent
            } else if let Some(tag) = tp_tag {
                turning_point_color(tag, t)
            } else {
                t.text_primary
            };
            el().key(format!("ply-{ply_idx}"))
                .w(72.0)
                .px(6.0)
                .py(2.5)
                .radius(4.0)
                .fill(if active { t.accent_soft } else { Color::TRANSPARENT })
                .border(1.0, if active { t.accent.alpha(0.6) } else { Color::TRANSPARENT })
                .on_press(move |st: &mut State| st.jump_to_ply(ply_idx))
                .child(
                    text(label)
                        .font(TextStyle::new(11.5, if active || tp_tag.is_some() { 700.0 } else { 500.0 }).mono())
                        .color(txt_color),
                )
        } else {
            el().w(72.0)
                .px(6.0)
                .py(2.5)
                .child(text("…").font(TextStyle::new(11.5, 400.0).mono()).color(t.text_muted))
        }
    };

    let render_pair = |p: &MovePair| {
        row()
            .gap(4.0)
            .center_y()
            .grow(1.0)
            .child(
                text(format!("{}.", p.num))
                    .font(TextStyle::new(11.0, 500.0).mono())
                    .color(t.text_muted)
                    .w(24.0),
            )
            .child(mk_cell(p.white.clone()))
            .child(mk_cell(p.black.clone()))
    };

    let mut list = col().key("move-list-rows").gap(2.0);
    for (row_idx, chunk) in pairs.chunks(2).enumerate() {
        let mut r = row()
            .key(format!("mv-row-{row_idx}"))
            .w_full()
            .px(6.0)
            .py(2.0)
            .radius(4.0)
            .gap(12.0)
            .fill(if row_idx % 2 == 1 {
                t.surface_subtle
            } else {
                Color::TRANSPARENT
            });
        r = r.child(render_pair(&chunk[0]));
        if let Some(second) = chunk.get(1) {
            r = r.child(render_pair(second));
        } else {
            r = r.child(spacer());
        }
        list = list.child(r);
    }

    col()
        .key("move-list-card")
        .w_full()
        .h(128.0)
        .padding(10.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(t.surface)
        .border(1.0, t.border)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text(game.title.clone())
                        .font(TextStyle::new(12.0, 600.0))
                        .color(t.text_primary),
                )
                .child(spacer())
                .child(
                    text(format!("{} plies", game.plies.len()))
                        .font(TextStyle::new(10.5, 500.0).mono())
                        .color(t.text_muted),
                ),
        )
        .child(
            list.scroll(ScrollSpec { stick_bottom: false })
                .w_full()
                .grow(1.0)
                .shrink()
                .min_h(0.0),
        )
}

fn render_concepts_card(s: &State, t: &Theme) -> El {
    let mut pills_row = row().w_full().gap(5.0).flex_wrap();
    let mut detail_text = "Select a move to extract tactical & positional concept deltas.".to_string();

    if let Some(sheet) = &s.current_sheet {
        if sheet.prioritized_concepts.is_empty() {
            detail_text = format!("Balanced position ({}).", sheet.material_summary);
        } else {
            for (idx, c) in sheet.prioritized_concepts.iter().enumerate() {
                let active = s.selected_concept_idx == Some(idx);
                let pill_col = if c.category == "Counterfactual" {
                    t.success
                } else if c.category == "Tactics" {
                    t.warning
                } else {
                    t.info
                };
                let pill = el()
                    .key(format!("concept-{idx}"))
                    .px(8.0)
                    .py(4.0)
                    .radius(radius::SM)
                    .fill(if active {
                        pill_col.alpha(0.16)
                    } else {
                        t.surface_subtle
                    })
                    .border(1.0, if active { pill_col } else { t.border })
                    .on_press(move |st: &mut State| {
                        if st.selected_concept_idx == Some(idx) {
                            st.selected_concept_idx = None;
                        } else {
                            st.selected_concept_idx = Some(idx);
                        }
                    })
                    .child(
                        text(format!("{} · {}", c.category, c.name))
                            .font(TextStyle::new(10.5, 600.0))
                            .color(if active { pill_col } else { t.text_primary }),
                    );
                pills_row = pills_row.child(pill);
            }
            if let Some(idx) = s.selected_concept_idx
                && let Some(c) = sheet.prioritized_concepts.get(idx)
            {
                detail_text = c.summary.clone();
            } else {
                detail_text = sheet.prioritized_concepts[0].summary.clone();
            }
        }
    }

    col()
        .key("concepts-card")
        .w_full()
        .padding(11.0)
        .gap(7.0)
        .radius(radius::MD)
        .fill(t.surface)
        .border(1.0, t.border)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text("Prioritized Concepts")
                        .font(TextStyle::new(12.0, 600.0))
                        .color(t.text_primary),
                )
                .child(spacer())
                .child(
                    text("Click pill to highlight board")
                        .font(TextStyle::new(10.0, 500.0))
                        .color(t.text_muted),
                ),
        )
        .child(pills_row)
        .child(
            text(detail_text)
                .font(TextStyle::new(11.5, 400.0).lh(16.0))
                .color(t.text_secondary)
                .w_full()
                .wrap(),
        )
}

fn render_commentary_card(s: &State, t: &Theme) -> El {
    let status_badge = match &s.commentary_status {
        Some(VerificationStatus::Verified) => el()
            .key("act-badge")
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(t.success.alpha(0.16))
            .border(1.0, t.success.alpha(0.55))
            .child(
                text("ACT-Eval Verified ✓")
                    .font(TextStyle::new(10.0, 600.0))
                    .color(t.success),
            ),
        Some(VerificationStatus::Repaired { fixed_issues }) => el()
            .key("act-badge")
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(t.warning.alpha(0.16))
            .border(1.0, t.warning.alpha(0.55))
            .child(
                text(format!("ACT-Eval Repaired ({}) ✓", fixed_issues.len()))
                    .font(TextStyle::new(10.0, 600.0))
                    .color(t.warning),
            ),
        Some(VerificationStatus::GroundedFallback { .. }) => el()
            .key("act-badge")
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(t.info.alpha(0.16))
            .border(1.0, t.info.alpha(0.55))
            .child(
                text("Engine Grounded ✓")
                    .font(TextStyle::new(10.0, 600.0))
                    .color(t.info),
            ),
        Some(VerificationStatus::Warning { remaining_issues }) => el()
            .key("act-badge")
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(t.danger.alpha(0.16))
            .border(1.0, t.danger.alpha(0.55))
            .child(
                text(format!("ACT-Eval Warning ({})", remaining_issues.len()))
                    .font(TextStyle::new(10.0, 600.0))
                    .color(t.danger),
            ),
        None => el().key("act-badge"),
    };

    let pv_lines = if let Some(sh) = &s.current_sheet {
        let best_score = sh
            .principal_variations
            .first()
            .map(|pv| pv.score.format_short())
            .unwrap_or_else(|| sh.eval_best.format_short());
        let same_as_best =
            sh.played_move_uci == sh.best_move_uci || sh.best_move_san == sh.played_move_san;

        let mut lines = Vec::new();
        if !sh.best_pv_formatted.is_empty() {
            let prefix = if same_as_best { "Main line" } else { "Best line" };
            lines.push(format!("{prefix} [{best_score}]: {}", sh.best_pv_formatted));
        }
        if !same_as_best && !sh.after_pv_formatted.is_empty() {
            lines.push(format!(
                "After {}: {}",
                sh.played_move_san, sh.after_pv_formatted
            ));
        }
        lines.join("\n")
    } else {
        String::new()
    };

    let qa_field = text_input(&s.qa_input, TextStyle::new(12.0, 400.0))
        .key("qa-input")
        .label("Ask coach question")
        .single_line()
        .placeholder(
            "Ask why, or test an alternative like 'Why not Nxe5?'",
            t.text_muted.alpha(0.75),
        )
        .color(t.text_primary)
        .on_edit(|st: &mut State| &mut st.qa_input)
        .on_submit(|st: &mut State, _| st.submit_qa())
        .grow(1.0);

    let send_btn = el()
        .key("qa-send")
        .px(12.0)
        .py(7.0)
        .radius(radius::SM)
        .fill(t.accent)
        .on_press(|st: &mut State| st.submit_qa())
        .child(
            text("Ask")
                .font(TextStyle::new(12.0, 600.0))
                .color(t.on_accent),
        );

    let body_text = if s.commentary_text.is_empty() && s.is_streaming {
        format!("Polishing & verifying with {}…", s.commentary_model)
    } else {
        s.commentary_text.clone()
    };

    let err_banner = s
        .llm_last_error
        .as_ref()
        .map(|err| format!("Embedded AI notice: {err}"));

    let setup_banner = if let Some((dl_name, downloaded, total)) = &s.downloading {
        let mb_done = *downloaded as f32 / (1024.0 * 1024.0);
        let (pct, label) = if let Some(tot) = total
            && *tot > 0
        {
            let p = (*downloaded as f32 / *tot as f32).clamp(0.0, 1.0);
            let mb_tot = *tot as f32 / (1024.0 * 1024.0);
            (
                p,
                format!("Downloading {dl_name}: {mb_done:.0} / {mb_tot:.0} MB ({:.0}%)", p * 100.0),
            )
        } else {
            (0.15, format!("Downloading {dl_name}: {mb_done:.0} MB…"))
        };
        col()
            .key("ai-download-box")
            .w_full()
            .padding(10.0)
            .gap(6.0)
            .radius(radius::SM)
            .fill(t.surface_subtle)
            .border(1.0, t.accent.alpha(0.5))
            .child(
                text(label)
                    .font(TextStyle::new(11.5, 600.0))
                    .color(t.accent)
                    .w_full()
                    .wrap(),
            )
            .child(
                el().w_full()
                    .h(6.0)
                    .radius(3.0)
                    .fill(t.surface_raised)
                    .child(
                        el().w(380.0 * pct)
                            .h(6.0)
                            .radius(3.0)
                            .fill(t.accent)
                            .motion(motion::SNAPPY),
                    ),
            )
    } else if s.show_models_drawer
        || (s.show_setup_banner && s.embedded_llm.is_none() && s.local_models.is_empty())
    {
        let mut model_btns = row().w_full().gap(6.0).flex_wrap();
        for cat in catalog_models() {
            let local_idx = s
                .local_models
                .iter()
                .position(|lm| lm.filename.eq_ignore_ascii_case(cat.filename));
            if let Some(idx) = local_idx {
                let active = s.selected_model_idx == Some(idx) && s.embedded_llm.is_some();
                let btn = el()
                    .key(format!("use-{}", cat.id))
                    .px(9.0)
                    .py(5.0)
                    .radius(radius::SM)
                    .fill(if active {
                        t.accent_soft
                    } else {
                        t.surface_raised
                    })
                    .border(1.0, if active { t.accent } else { t.border })
                    .on_press(move |st: &mut State| {
                        st.show_models_drawer = false;
                        st.switch_to_local_model(idx);
                    })
                    .child(
                        text(if active {
                            format!("{} (Active ✓)", cat.display_name)
                        } else {
                            format!("Use {}", cat.display_name)
                        })
                        .font(TextStyle::new(11.0, 600.0))
                        .color(if active { t.accent } else { t.text_primary }),
                    );
                model_btns = model_btns.child(btn);
            } else {
                let entry = cat.clone();
                let btn = el()
                    .key(format!("dl-{}", cat.id))
                    .px(9.0)
                    .py(5.0)
                    .radius(radius::SM)
                    .fill(t.accent_soft)
                    .border(1.0, t.accent.alpha(0.55))
                    .on_press(move |st: &mut State| {
                        st.show_models_drawer = false;
                        st.start_model_download(entry.clone());
                    })
                    .child(
                        text(format!(
                            "Download {} ({:.1} GB)",
                            cat.display_name,
                            cat.approx_size_mb as f32 / 1000.0
                        ))
                        .font(TextStyle::new(11.0, 600.0))
                        .color(t.accent),
                    );
                model_btns = model_btns.child(btn);
            }
        }
        let offline_active = s.embedded_llm.is_none();
        model_btns = model_btns.child(
            el().key("use-offline")
                .px(9.0)
                .py(5.0)
                .radius(radius::SM)
                .fill(if offline_active {
                    t.info.alpha(0.18)
                } else {
                    t.surface_raised
                })
                .border(1.0, if offline_active { t.info } else { t.border })
                .on_press(|st: &mut State| {
                    st.show_models_drawer = false;
                    st.switch_to_offline();
                })
                .child(
                    text("Offline Coach")
                        .font(TextStyle::new(11.0, 600.0))
                        .color(if offline_active { t.info } else { t.text_muted }),
                ),
        );
        col()
            .key("ai-setup-box")
            .w_full()
            .padding(10.0)
            .gap(6.0)
            .radius(radius::SM)
            .fill(t.surface_subtle)
            .border(1.0, t.border)
            .child(
                text("Local Metal AI Models (in-process GGUF; no external server):")
                    .font(TextStyle::new(11.0, 500.0))
                    .color(t.text_muted)
                    .w_full()
                    .wrap(),
            )
            .child(model_btns)
    } else {
        el()
    };

    col()
        .key("commentary-card")
        .w_full()
        .grow(1.0)
        .shrink()
        .min_h(0.0)
        .padding(14.0)
        .gap(10.0)
        .radius(radius::MD)
        .fill(t.surface)
        .border(1.0, t.border)
        .child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(
                    text("Coach Commentary")
                        .font(TextStyle::new(12.5, 600.0))
                        .color(t.text_primary),
                )
                .child(
                    text(format!("· {}", s.commentary_model))
                        .font(TextStyle::new(11.0, 500.0))
                        .color(t.text_muted),
                )
                .child(spacer())
                .child(status_badge),
        )
        .child(
            col()
                .key("commentary-scroll")
                .w_full()
                .grow(1.0)
                .shrink()
                .min_h(0.0)
                .gap(8.0)
                .scroll(ScrollSpec { stick_bottom: false })
                .child(setup_banner)
                .child(
                    text(body_text)
                        .font(TextStyle::new(13.5, 400.0).lh(21.0))
                        .color(t.text_primary)
                        .w_full()
                        .wrap(),
                )
                .child(if pv_lines.is_empty() {
                    el()
                } else {
                    el().w_full()
                        .px(9.0)
                        .py(6.0)
                        .radius(radius::SM)
                        .fill(t.surface_subtle)
                        .border(1.0, t.border)
                        .child(
                            text(pv_lines)
                                .font(TextStyle::new(11.0, 500.0).mono().lh(16.0))
                                .color(t.accent)
                                .w_full()
                                .wrap(),
                        )
                })
                .child(if let Some(msg) = err_banner {
                    text(msg)
                        .font(TextStyle::new(11.0, 500.0))
                        .color(t.warning)
                        .w_full()
                        .wrap()
                } else {
                    el()
                }),
        )
        .child(
            row()
                .key("qa-bar")
                .w_full()
                .gap(8.0)
                .center_y()
                .child(
                    el().grow(1.0)
                        .px(10.0)
                        .py(7.0)
                        .radius(radius::SM)
                        .fill(t.surface_subtle)
                        .border(1.0, t.border)
                        .child(qa_field),
                )
                .child(send_btn),
        )
}

fn render_pgn_modal(s: &State, t: &Theme) -> El {
    let editor = text_input(&s.pgn_input, TextStyle::new(12.0, 400.0).mono())
        .key("pgn-textarea")
        .label("Paste PGN")
        .placeholder(
            "Paste PGN moves here (e.g. 1. e4 e5 2. Nf3 Nc6 ...)",
            t.text_muted.alpha(0.75),
        )
        .color(t.text_primary)
        .on_edit(|st: &mut State| &mut st.pgn_input)
        .w_full()
        .h(180.0);

    let err_el = if let Some(err) = &s.pgn_error {
        text(err.clone())
            .font(TextStyle::new(11.5, 500.0))
            .color(t.danger)
            .w_full()
            .wrap()
    } else {
        text("Paste any standard PGN game to analyze with Stockfish / Built-in Search.")
            .font(TextStyle::new(11.5, 400.0))
            .color(t.text_muted)
            .w_full()
            .wrap()
    };

    let dialog = col()
        .key("pgn-dialog")
        .w(540.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.surface)
        .border(1.0, t.border_strong)
        .modal(true, |st: &mut State| st.pgn_modal_open = false)
        .child(
            text("Load PGN Game")
                .font(TextStyle::new(15.0, 700.0))
                .color(t.text_primary),
        )
        .child(
            el().w_full()
                .padding(10.0)
                .radius(radius::SM)
                .fill(t.surface_subtle)
                .border(1.0, t.border)
                .child(editor),
        )
        .child(err_el)
        .child(
            row()
                .w_full()
                .gap(8.0)
                .child(spacer())
                .child(
                    el().key("btn-pgn-cancel")
                        .px(12.0)
                        .py(7.0)
                        .radius(radius::SM)
                        .fill(t.surface_raised)
                        .border(1.0, t.border)
                        .on_press(|st: &mut State| st.pgn_modal_open = false)
                        .child(
                            text("Cancel")
                                .font(TextStyle::new(12.0, 500.0))
                                .color(t.text_muted),
                        ),
                )
                .child(
                    el().key("btn-pgn-load")
                        .px(14.0)
                        .py(7.0)
                        .radius(radius::SM)
                        .fill(t.accent)
                        .on_press(|st: &mut State| st.load_pgn_from_modal())
                        .child(
                            text("Load Game")
                                .font(TextStyle::new(12.0, 600.0))
                                .color(t.on_accent),
                        ),
                ),
        );

    el().key("pgn-backdrop")
        .w_full()
        .h_full()
        .absolute(0.0, 0.0)
        .fill(Color::BLACK.alpha(0.60))
        .center()
        .child(dialog)
}

fn render_bench_modal(s: &State, t: &Theme) -> El {
    let metric_tile = |title: &str, big: String, sub: String, color: Color| {
        col()
            .grow(1.0)
            .padding(10.0)
            .gap(4.0)
            .radius(radius::SM)
            .fill(t.surface_subtle)
            .border(1.0, t.border)
            .child(
                text(title)
                    .font(TextStyle::new(10.5, 600.0))
                    .color(t.text_muted),
            )
            .child(
                text(big)
                    .font(TextStyle::new(18.0, 700.0).mono())
                    .color(color),
            )
            .child(
                text(sub)
                    .font(TextStyle::new(10.5, 400.0).lh(14.0))
                    .color(t.text_secondary)
                    .w_full()
                    .wrap(),
            )
    };

    let report_section = if let Some(rep) = &s.bench_report {
        row()
            .w_full()
            .gap(8.0)
            .child(metric_tile(
                "ChessQA Semantic",
                format!("{:.0}% vs {:.0}%", rep.grounded_semantic_pct(), rep.raw_semantic_pct()),
                format!(
                    "Grounded ({}/{}) vs Raw LLM ({}/{})",
                    rep.chessqa_semantic_grounded_correct,
                    rep.chessqa_semantic_total,
                    rep.chessqa_semantic_raw_correct,
                    rep.chessqa_semantic_total
                ),
                t.accent,
            ))
            .child(metric_tile(
                "ChessQA Tactics",
                format!("{:.0}% vs {:.0}%", rep.engine_tactics_pct(), rep.raw_tactics_pct()),
                format!(
                    "Engine ({}/{}) vs Raw LLM ({}/{})",
                    rep.chessqa_tactics_engine_correct,
                    rep.chessqa_tactics_total,
                    rep.chessqa_tactics_raw_llm_correct,
                    rep.chessqa_tactics_total
                ),
                t.success,
            ))
            .child(metric_tile(
                "Lichess ACT-Eval",
                format!("{:.0}% safe", rep.lichess_zero_hallucination_pct()),
                format!(
                    "1st-pass {:.0}% · Motif Recall {:.0}% · {} ms",
                    rep.lichess_first_pass_pct(),
                    rep.lichess_motif_recall_pct(),
                    rep.mean_commentary_ms
                ),
                t.info,
            ))
    } else {
        el().w_full()
            .padding(12.0)
            .radius(radius::SM)
            .fill(t.surface_subtle)
            .border(1.0, t.border)
            .child(
                text("Click 'Run Live Benchmark' to pull real test items from wieeii/ChessQA-Benchmark (arXiv:2510.23948) and Lichess/chess-puzzles on HuggingFace.")
                    .font(TextStyle::new(12.0, 400.0).lh(17.0))
                    .color(t.text_secondary)
                    .w_full()
                    .wrap(),
            )
    };

    let dialog = col()
        .key("bench-dialog")
        .w(660.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.surface)
        .border(1.0, t.border_strong)
        .modal(true, |st: &mut State| st.bench_modal_open = false)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text("Open Benchmarks & MLX Training Studio")
                        .font(TextStyle::new(15.0, 700.0))
                        .color(t.text_primary),
                )
                .child(spacer())
                .child(
                    el().key("btn-bench-close")
                        .px(10.0)
                        .py(5.0)
                        .radius(radius::SM)
                        .fill(t.surface_raised)
                        .border(1.0, t.border)
                        .on_press(|st: &mut State| st.bench_modal_open = false)
                        .child(
                            text("Close")
                                .font(TextStyle::new(11.5, 500.0))
                                .color(t.text_muted),
                        ),
                ),
        )
        .child(report_section)
        .child(
            col()
                .w_full()
                .padding(12.0)
                .gap(6.0)
                .radius(radius::SM)
                .fill(t.surface_subtle)
                .border(1.0, t.border)
                .child(
                    text("Apple Silicon QLoRA Fine-Tuning (Open Datasets -> Custom Model)")
                        .font(TextStyle::new(12.0, 600.0))
                        .color(t.text_primary),
                )
                .child(
                    text(
                        s.sft_status
                            .clone()
                            .unwrap_or_else(|| {
                                "Export Stockfish + ACT-Eval verified training pairs from Lichess/chess-puzzles & ChessQA into data/sft/train.jsonl + valid.jsonl."
                                    .to_string()
                            }),
                    )
                    .font(TextStyle::new(11.5, 400.0).lh(16.0))
                    .color(t.text_secondary)
                    .w_full()
                    .wrap(),
                )
                .child(
                    el().w_full()
                        .px(9.0)
                        .py(6.0)
                        .radius(4.0)
                        .fill(t.bg)
                        .border(1.0, t.border)
                        .child(
                            text("uv run --with mlx-lm training/build_and_train.py --data data/sft --model mlx-community/Qwen3-4B-4bit --iters 300 --fuse")
                                .font(TextStyle::new(10.5, 500.0).mono())
                                .color(t.accent)
                                .w_full()
                                .wrap(),
                        ),
                ),
        )
        .child(
            text(s.bench_status.clone())
                .font(TextStyle::new(11.5, 500.0))
                .color(if s.bench_running { t.accent } else { t.text_muted })
                .w_full()
                .wrap(),
        )
        .child(
            row()
                .w_full()
                .gap(8.0)
                .child(spacer())
                .child(
                    el().key("btn-export-sft")
                        .px(12.0)
                        .py(7.0)
                        .radius(radius::SM)
                        .fill(t.surface_raised)
                        .border(1.0, t.border_strong)
                        .on_press(|st: &mut State| st.start_sft_export())
                        .child(
                            text(if s.bench_running {
                                "Working…"
                            } else {
                                "Export Verified SFT Dataset"
                            })
                            .font(TextStyle::new(12.0, 600.0))
                            .color(t.text_primary),
                        ),
                )
                .child(
                    el().key("btn-run-bench")
                        .px(14.0)
                        .py(7.0)
                        .radius(radius::SM)
                        .fill(t.accent)
                        .on_press(|st: &mut State| st.start_open_benchmark())
                        .child(
                            text(if s.bench_running {
                                "Running…"
                            } else {
                                "Run Live Benchmark (8/suite)"
                            })
                            .font(TextStyle::new(12.0, 600.0))
                            .color(t.on_accent),
                        ),
                ),
        );

    el().key("bench-backdrop")
        .w_full()
        .h_full()
        .absolute(0.0, 0.0)
        .fill(Color::BLACK.alpha(0.60))
        .center()
        .child(dialog)
}

fn main() {
    rune::prewarm_gpu();
    rune::run(AppSpec::<State> {
        min_size: Some((1080.0, 740.0)),
        scenes: &[
            ("default", |s| {
                s.show_setup_banner = false;
                s.theme_id = ThemeId::ObsidianWalnut;
            }),
            ("porcelain_light", |s| {
                s.show_setup_banner = false;
                s.theme_id = ThemeId::PorcelainClub;
                s.show_theme_drawer = true;
            }),
            ("tactical_blunder", |s| {
                s.show_setup_banner = false;
                s.theme_id = ThemeId::NordicSlate;
                s.setup_tactical_blunder_scene();
            }),
            ("bench_modal", |s| {
                s.show_setup_banner = false;
                s.theme_id = ThemeId::ObsidianWalnut;
                s.setup_bench_preview_scene();
            }),
            ("pgn_modal", |s| {
                s.show_setup_banner = false;
                s.pgn_modal_open = true;
                s.pgn_input.text = "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6".to_string();
            }),
        ],
        setup: Some(setup),
        poll: Some(poll),
        on_key: Some(on_key),
        ..AppSpec::new("Chess CommNet", (1280.0, 840.0), State::default, view)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};

    #[test]
    fn runtime_navigation_flip_theme_and_modals() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(State::default(), view, (1280.0, 840.0), env);
        rt.frame(0.0);

        let initial_ply = rt.state.ply;
        assert!(initial_ply > 0);
        assert_eq!(rt.state.theme_id, ThemeId::ObsidianWalnut);

        // Step backward via `<` button.
        let (x, y) = rt.find("nav-prev").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.ply, initial_ply - 1);

        // Toggle theme drawer & switch to Porcelain Club light theme.
        let (tx, ty) = rt.find("btn-theme-drawer").unwrap();
        rt.pointer_down(tx, ty);
        rt.pointer_up(tx, ty);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.show_theme_drawer);

        let (px, py) = rt.find("theme-porcelain-club").unwrap();
        rt.pointer_down(px, py);
        rt.pointer_up(px, py);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.theme_id, ThemeId::PorcelainClub);

        // Open and close Bench & Train modal.
        let (bx, by) = rt.find("btn-open-bench").unwrap();
        rt.pointer_down(bx, by);
        rt.pointer_up(bx, by);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.bench_modal_open);

        let (bcx, bcy) = rt.find("btn-bench-close").unwrap();
        rt.pointer_down(bcx, bcy);
        rt.pointer_up(bcx, bcy);
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.bench_modal_open);

        // Flip board.
        let (fx, fy) = rt.find("btn-flip").unwrap();
        rt.pointer_down(fx, fy);
        rt.pointer_up(fx, fy);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.flipped);

        // Open PGN modal and cancel.
        let (ox, oy) = rt.find("btn-open-pgn").unwrap();
        rt.pointer_down(ox, oy);
        rt.pointer_up(ox, oy);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.pgn_modal_open);

        let (cx, cy) = rt.find("btn-pgn-cancel").unwrap();
        rt.pointer_down(cx, cy);
        rt.pointer_up(cx, cy);
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.pgn_modal_open);
    }

    #[test]
    fn clicking_board_square_under_arrow_overlay_selects_and_moves_piece() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(State::default(), view, (1280.0, 840.0), env);
        rt.frame(0.0);

        // Jump to start position (White to move).
        let (sx, sy) = rt.find("nav-start").unwrap();
        rt.pointer_down(sx, sy);
        rt.pointer_up(sx, sy);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.ply, 0);

        // Click e2 then e4 underneath the board-arrows overlay.
        let (e2x, e2y) = rt.find("sq-e2").unwrap();
        rt.pointer_down(e2x, e2y);
        rt.pointer_up(e2x, e2y);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.selected_sq, Some(Square::E2));

        let (e4x, e4y) = rt.find("sq-e4").unwrap();
        rt.pointer_down(e4x, e4y);
        rt.pointer_up(e4x, e4y);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.ply, 1);
        assert_eq!(rt.state.current_game().plies[0].san, "e4");
    }

    #[test]
    fn review_game_button_and_turning_point_scoring_work() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(State::default(), view, (1280.0, 840.0), env);
        rt.frame(0.0);

        // Verify Review Game button renders and toggles review state cleanly.
        let (rx, ry) = rt.find("btn-review-game").expect("btn-review-game missing");
        rt.pointer_down(rx, ry);
        rt.pointer_up(rx, ry);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.review_running);
        assert!(rt.find("turning-points-card").is_some());

        // Clicking again stops the review cleanly.
        let (sx, sy) = rt.find("btn-review-game").expect("btn-review-game missing");
        rt.pointer_down(sx, sy);
        rt.pointer_up(sx, sy);
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.review_running);

        // Verify turning-point scorer flags blunders and checkmates, and skips quiet early moves.
        let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let quiet_a = EngineAnalysis {
            backend: "Test".into(),
            depth: 10,
            pvs: vec![
                PvLine {
                    multipv: 1,
                    depth: 10,
                    score: chess_core::EvalScore::Centipawns(25),
                    uci_moves: vec!["e2e4".into()],
                    san_moves: vec!["e4".into()],
                },
                PvLine {
                    multipv: 2,
                    depth: 10,
                    score: chess_core::EvalScore::Centipawns(20),
                    uci_moves: vec!["d2d4".into()],
                    san_moves: vec!["d4".into()],
                },
            ],
        };
        let quiet_sheet = build_factsheet(
            fen,
            "e2e4",
            &quiet_a,
            chess_core::EvalScore::Centipawns(25),
        )
        .unwrap();
        assert!(score_turning_point_candidate(&quiet_sheet, &quiet_a, "e4", 1).is_none());

        let blunder_sheet = build_factsheet(
            fen,
            "f2f3",
            &quiet_a,
            chess_core::EvalScore::Centipawns(-240),
        )
        .unwrap();
        let tp = score_turning_point_candidate(&blunder_sheet, &quiet_a, "f3", 1)
            .expect("expected blunder turning point");
        assert_eq!(tp.1, "??");
    }
}
