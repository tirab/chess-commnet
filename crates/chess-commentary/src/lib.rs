#![forbid(unsafe_code)]

//! Concept-guided Chess Commentary (CCC) prompt generation, in-process Apple
//! Metal LLM inference (`llama-cpp-2`), built-in GGUF model discovery/downloader,
//! offline grounded coach fallback, and ACT-Eval deterministic verification.

pub mod benchmark;
pub mod embedded_llm;
pub mod model_manager;
pub mod prompt;
pub mod provider;
pub mod types;
pub mod verifier;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CommentaryError {
    #[error("HTTP download error: {0}")]
    Http(String),

    #[error("I/O error: {0}")]
    Io(String),

    #[error("embedded LLM error: {0}")]
    Inference(String),

    #[error("commentary request cancelled")]
    Cancelled,

    #[error("serialization error: {0}")]
    Serialization(String),
}

pub use benchmark::{
    BenchmarkAutopsy, BenchmarkReport, ChessQaSemanticItem, ChessQaTacticItem, GmBookCandidate,
    GmCorpusVerifyConfig, GmCorpusVerifyStats, GmMcPwConfig, GmMcPwStats, LichessAutopsyEntry,
    LichessPuzzleItem, OptionAudit, SemanticAutopsyEntry, SftExportStats, StratifiedSemanticReport,
    StratifiedTierScore, V2CorpusConfig, VerifiedGmRecord, audit_semantic_option, default_sft_dir,
    export_act_eval_orpo_pairs, export_distilled_sft_dataset, export_gm_book_mc_pw,
    export_open_sft_dataset, export_sft_v3_grounded_semantic, export_sft_v4_pairwise_semantic,
    export_sft_v5_synthetic_semantic, export_v2_human_and_distilled_corpus,
    extract_played_uci_from_question, fetch_chessqa_semantic, fetch_chessqa_semantic_slice,
    fetch_chessqa_tactics, fetch_lichess_puzzles, fetch_lichess_puzzles_slice,
    load_latest_benchmark_autopsy, load_latest_benchmark_report, load_locked_eval_fen_keys,
    load_stratified_chessqa_semantic_120, puzzle_setup_fen_and_solution, run_open_benchmark_suite,
    run_stratified_chessqa_semantic_120, verify_gm_book_corpus,
};
pub use embedded_llm::{CancellableLlm, EmbeddedLlm, KvCacheStats};
pub use model_manager::{
    CatalogModel, LocalModel, catalog_models, discover_local_models, download_model, models_dir,
};
pub use prompt::{
    build_commentary_messages, build_polish_messages, build_qa_messages,
    extract_legal_question_moves, format_factsheet_context,
};
pub use provider::{
    CommentaryProvider, OfflineGroundedCoach, build_causal_commentary_draft,
    format_sft_jsonl_record, generate_verified_commentary, sanitize_commentary_output,
    strip_think_blocks,
};
pub use types::{ChatMessage, CoachingLevel, CommentaryResult, VerificationStatus};
pub use verifier::{
    ClaimViolation, VerificationReport, ViolationKind, polish_allow_lists, verify_commentary,
    verify_polish_against_draft,
};

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;

    use chess_core::{EngineAnalysis, EvalScore, PvLine, build_factsheet};

    use super::*;

    fn sample_blunder_factsheet() -> chess_core::PositionFactSheet {
        let fen_before = "k3q3/8/8/1N6/8/8/P7/6K1 w - - 0 1";
        let analysis = EngineAnalysis {
            backend: "TestEngine".into(),
            depth: 12,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 12,
                score: EvalScore::Centipawns(950),
                uci_moves: vec!["b5c7".into()],
                san_moves: vec!["Nc7+".into()],
            }],
        };
        build_factsheet(fen_before, "a2a3", &analysis, EvalScore::Centipawns(0)).unwrap()
    }

    #[test]
    fn verifier_catches_hallucinated_piece_illegal_move_wrong_capture_and_polarity() {
        let sheet = sample_blunder_factsheet();

        let bad_piece = "The white knight on h7 controls the corner.";
        let rep1 = verify_commentary(bad_piece, &sheet);
        assert!(!rep1.passed);
        assert_eq!(rep1.violations[0].kind, ViolationKind::WrongPieceLocation);

        let bad_move = "Instead, White could play Qxh8# for mate.";
        let rep2 = verify_commentary(bad_move, &sheet);
        assert!(!rep2.passed);
        assert_eq!(rep2.violations[0].kind, ViolationKind::IllegalCitedMove);

        let bad_capture = "a3 captures the black pawn and is a brilliant move!";
        let rep3 = verify_commentary(bad_capture, &sheet);
        assert!(!rep3.passed);
        assert!(
            rep3.violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongCaptureOrCheckClaim)
        );
        assert!(
            rep3.violations
                .iter()
                .any(|v| v.kind == ViolationKind::EvalPolarityMismatch)
        );
    }

    #[test]
    fn verifier_accepts_grounded_commentary() {
        let sheet = sample_blunder_factsheet();
        let good = "Playing a3 is a blunder because White missed Nc7+, where the knight on b5 would fork the king on a8 and queen on e8.";
        let rep = verify_commentary(good, &sheet);
        assert!(rep.passed, "unexpected violations: {:?}", rep.violations);
    }

    struct MockHallucinatingProvider {
        responses: RefCell<VecDeque<String>>,
    }

    impl CommentaryProvider for MockHallucinatingProvider {
        fn name(&self) -> &str {
            "mock-llm"
        }

        fn complete_stream(
            &self,
            _messages: &[ChatMessage],
            on_token: &mut dyn FnMut(&str),
        ) -> Result<String, CommentaryError> {
            let next = self.responses.borrow_mut().pop_front().unwrap();
            on_token(&next);
            Ok(next)
        }
    }

    #[test]
    fn repair_loop_catches_hallucination_and_returns_repaired() {
        let sheet = sample_blunder_factsheet();
        let provider = MockHallucinatingProvider {
            responses: RefCell::new(VecDeque::from([
                "White has a bishop on d4 and played a3, a brilliant move.".to_string(),
                "Playing a3 is a blunder that misses Nc7+, forking the king on a8 and queen on e8."
                    .to_string(),
            ])),
        };

        let mut streamed = String::new();
        let res = generate_verified_commentary(
            &provider,
            &sheet,
            CoachingLevel::Club1500,
            None,
            None,
            &mut |tok| streamed.push_str(tok),
        )
        .unwrap();

        assert!(matches!(res.status, VerificationStatus::Repaired { .. }));
        if let VerificationStatus::Repaired { fixed_issues } = &res.status {
            assert!(!fixed_issues.is_empty());
        }
        assert!(res.text.contains("Nc7+"));
    }

    #[test]
    fn qa_extracts_legal_candidate_moves() {
        let fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
        let moves = extract_legal_question_moves(fen, "Why not Nf6 or e5 instead of c5, or Qh4?");
        let sans: Vec<&str> = moves.iter().map(|(s, _)| s.as_str()).collect();
        assert!(sans.contains(&"Nf6"));
        assert!(sans.contains(&"e5"));
        assert!(sans.contains(&"c5"));
        assert!(!sans.contains(&"Qh4"));
    }

    #[test]
    fn offline_coach_always_passes_verifier() {
        let sheet = sample_blunder_factsheet();
        for level in [
            CoachingLevel::Beginner800,
            CoachingLevel::Club1500,
            CoachingLevel::Master2200,
        ] {
            let coach = OfflineGroundedCoach {
                sheet: &sheet,
                level,
                question: None,
                hypothetical_sheet: None,
            };
            let res =
                generate_verified_commentary(&coach, &sheet, level, None, None, &mut |_| {})
                    .unwrap();
            assert_eq!(res.status, VerificationStatus::Verified);
            assert!(
                !res.text.contains("cp loss") && !res.text.contains("scored"),
                "rote debug phrasing leaked: {}",
                res.text
            );
        }
    }

    #[test]
    fn strip_think_blocks_removes_reasoning_traces() {
        let raw = "<think>let me check f7</think>\nNxb5 sacrifices a knight to open the e-file.";
        assert_eq!(
            strip_think_blocks(raw),
            "Nxb5 sacrifices a knight to open the e-file."
        );
    }

    #[test]
    fn verifier_accepts_moves_in_after_move_pv_and_lively_prose() {
        let mut sheet = sample_blunder_factsheet();
        sheet.after_move_pv = vec!["Qe5".into(), "Kg2".into()];
        let lively = "Playing a3 is far too slow here, letting the sharp fork Nc7+ slip away. After a3, Black can comfortably centralize with Qe5 and follow with Kg2.";
        let rep = verify_commentary(lively, &sheet);
        assert!(rep.passed, "unexpected violations: {:?}", rep.violations);
    }

    #[test]
    fn catalog_contains_curated_apple_silicon_models() {
        let cat = catalog_models();
        assert!(cat.len() >= 4);
        assert!(cat.iter().any(|m| m.id == "qwen2.5-3b"));
        assert!(cat.iter().any(|m| m.id == "qwen3-4b"));
        assert!(cat.iter().any(|m| m.id == "qwen2.5-7b"));
        assert!(cat.iter().any(|m| m.id == "qwen3-8b"));
    }

    fn opera_nxb5_factsheet() -> chess_core::PositionFactSheet {
        let fen_before = "r3kb1r/p2nqppp/2p2n2/1p2p1B1/2B5/1QN5/PPP2PPP/R3K2R w KQkq - 0 10";
        let analysis = EngineAnalysis {
            backend: "TestEngine".into(),
            depth: 18,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 18,
                score: EvalScore::Centipawns(350),
                uci_moves: vec!["c3b5".into(), "c6b5".into(), "c4b5".into()],
                san_moves: vec!["Nxb5".into(), "cxb5".into(), "Bxb5+".into()],
            }],
        };
        chess_core::build_factsheet_with_context(
            fen_before,
            "c3b5",
            &analysis,
            EvalScore::Centipawns(350),
            vec!["Qb4+".into(), "Qxb4".into(), "Bxb4+".into()],
            "9. Bg5 b5".into(),
        )
        .unwrap()
    }

    #[test]
    fn verifier_catches_wrong_capture_target_wrong_side_false_check_and_apology() {
        let sheet = opera_nxb5_factsheet();

        let wrong_cap = verify_commentary("White's Nxb5 captures the knight on b5.", &sheet);
        assert!(
            wrong_cap
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongCaptureTarget),
            "expected WrongCaptureTarget, got {:?}",
            wrong_cap.violations
        );

        let wrong_side = verify_commentary(
            "After Nxb5, Black answers Qb4+ and White follows up with Bxb4+.",
            &sheet,
        );
        assert!(
            wrong_side
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongSideForMove),
            "expected WrongSideForMove, got {:?}",
            wrong_side.violations
        );

        let false_check = verify_commentary("White plays Nxb5+ with immediate pressure.", &sheet);
        assert!(
            false_check
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongCaptureOrCheckClaim),
            "expected WrongCaptureOrCheckClaim for Nxb5+, got {:?}",
            false_check.violations
        );

        let apology =
            verify_commentary("Apologies for the oversight. White plays Nxb5 boldly.", &sheet);
        assert!(
            apology
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::MetaChatterOrTruncated),
            "expected MetaChatterOrTruncated, got {:?}",
            apology.violations
        );

        let truncated = verify_commentary("White plays Nxb5 to open lines against", &sheet);
        assert!(
            truncated
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::MetaChatterOrTruncated),
            "expected MetaChatterOrTruncated for truncation, got {:?}",
            truncated.violations
        );

        let wrong_sac = verify_commentary("Nxb5 sacrifices a pawn to open the position.", &sheet);
        assert!(
            wrong_sac
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongCaptureTarget),
            "expected WrongCaptureTarget for 'sacrifices a pawn', got {:?}",
            wrong_sac.violations
        );

        let downplay = verify_commentary(
            "Nxb5 sacrifices a knight and leaves the position slightly favorable for White.",
            &sheet,
        );
        assert!(
            downplay
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::EvalPolarityMismatch),
            "expected EvalPolarityMismatch for 'slightly favorable' at +350, got {:?}",
            downplay.violations
        );

        let fork_sheet = sample_blunder_factsheet();
        let wrong_from = verify_commentary(
            "Moving a3 allowed Black's queen on e8 to be attacked by the knight from c7.",
            &fork_sheet,
        );
        assert!(
            wrong_from
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongPieceLocation),
            "expected WrongPieceLocation for 'knight from c7', got {:?}",
            wrong_from.violations
        );

        let outpost_pgn = &chess_core::sample_games()[2];
        let outpost_game = chess_core::parse_pgn(outpost_pgn.pgn).unwrap();
        let outpost_ply = &outpost_game.plies[outpost_pgn.default_ply - 1];
        let outpost_analysis = EngineAnalysis {
            backend: "TestEngine".into(),
            depth: 12,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 12,
                score: EvalScore::Centipawns(10),
                uci_moves: vec![outpost_ply.uci.clone()],
                san_moves: vec![outpost_ply.san.clone()],
            }],
        };
        let outpost_sheet = chess_core::build_factsheet(
            &outpost_ply.fen_before,
            &outpost_ply.uci,
            &outpost_analysis,
            EvalScore::Centipawns(10),
        )
        .unwrap();
        let phantom_fork = verify_commentary(
            "10... Qxe7 recaptures the bishop. It also forks the queen and rook on f8.",
            &outpost_sheet,
        );
        assert!(
            phantom_fork
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongCaptureOrCheckClaim),
            "expected phantom fork violation, got {:?}",
            phantom_fork.violations
        );
    }

    #[test]
    fn persistent_hallucinator_falls_back_to_grounded_coach() {
        let sheet = opera_nxb5_factsheet();
        let provider = MockHallucinatingProvider {
            responses: RefCell::new(VecDeque::from([
                "White's Nxb5 captures the knight on b5.".to_string(),
                "Black plays Nxb5 and White has a bishop on a8.".to_string(),
                "Apologies for the oversight, Nxb5 is a rook move.".to_string(),
            ])),
        };
        let res = generate_verified_commentary(
            &provider,
            &sheet,
            CoachingLevel::Club1500,
            None,
            None,
            &mut |_| {},
        )
        .unwrap();
        assert!(
            matches!(res.status, VerificationStatus::GroundedFallback { .. }),
            "expected GroundedFallback, got {:?}",
            res.status
        );
        let check = verify_commentary(&res.text, &sheet);
        assert!(
            check.passed,
            "fallback text failed verification: {:?}\n{}",
            check.violations,
            res.text
        );
    }

    #[test]
    fn causal_drafts_pass_verifier_across_benchmarks_and_levels() {
        let mut analyzer = chess_engine::ChessAnalyzer::builtin();
        let mut sheets = Vec::new();
        for sg in chess_core::sample_games() {
            let game = chess_core::parse_pgn(sg.pgn).unwrap();
            let ply = &game.plies[sg.default_ply - 1];
            let recent = game.recent_moves_before(ply.ply, 6);
            sheets.push(
                analyzer
                    .analyze_move_with_context(&ply.fen_before, &ply.uci, recent)
                    .unwrap(),
            );
        }
        sheets.push(sample_blunder_factsheet());
        sheets.push(opera_nxb5_factsheet());

        for sheet in &sheets {
            for level in [
                CoachingLevel::Beginner800,
                CoachingLevel::Club1500,
                CoachingLevel::Master2200,
            ] {
                let draft = build_causal_commentary_draft(sheet, level, None, None);
                let rep = verify_commentary(&draft, sheet);
                assert!(
                    rep.passed,
                    "causal draft failed ACT-Eval for {} ({level:?}): {:?}\n{}",
                    sheet.played_move_san, rep.violations, draft
                );
            }
        }
    }

    #[test]
    fn verify_polish_against_draft_locks_squares_moves_tactics_and_advantage() {
        let sheet = opera_nxb5_factsheet();
        let draft = build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);

        let clean_polish = "White boldly sacrifices the knight on b5, capturing Black's pawn on b5 to attack Black's uncastled king on e8. Even after 10... Qb4+ 11. Qxb4 Bxb4+, White holds a winning advantage.";
        let ok = verify_polish_against_draft(clean_polish, &draft, &sheet);
        assert!(ok.passed, "valid paraphrase failed: {:?}", ok.violations);

        let bad_sq = format!("{draft} This also hits e4.");
        assert!(!verify_polish_against_draft(&bad_sq, &draft, &sheet).passed);

        let bad_mv = format!("{draft} Later Rd8 is strong.");
        assert!(!verify_polish_against_draft(&bad_mv, &draft, &sheet).passed);

        let bad_tactic = format!("{draft} This creates a sudden fork.");
        assert!(!verify_polish_against_draft(&bad_tactic, &draft, &sheet).passed);

        let bad_side = "White sacrifices the knight on b5, capturing Black's pawn on b5, yet Black maintains pressure.";
        assert!(!verify_polish_against_draft(bad_side, &draft, &sheet).passed);
    }

    fn select_benchmark_model(models: &[LocalModel]) -> Option<&LocalModel> {
        if let Ok(filter) = std::env::var("BENCH_MODEL") {
            let needle = filter.trim().to_ascii_lowercase();
            if !needle.is_empty()
                && let Some(found) = models.iter().find(|m| {
                    m.filename.to_ascii_lowercase().contains(&needle)
                        || m.display_name.to_ascii_lowercase().contains(&needle)
                })
            {
                return Some(found);
            }
        }
        models.first()
    }

    #[test]
    #[ignore = "requires a downloaded .gguf model in ./models"]
    fn embedded_llm_generates_verified_commentary() {
        let models = discover_local_models();
        let m = select_benchmark_model(&models).expect("no .gguf found in ./models");
        let llm = EmbeddedLlm::load(&m.path, &m.display_name).unwrap();
        let mut analyzer = chess_engine::ChessAnalyzer::auto();

        let games = chess_core::sample_games();
        let mut sheets = Vec::new();
        for sg in &games {
            let game = chess_core::parse_pgn(sg.pgn).unwrap();
            let ply = &game.plies[sg.default_ply - 1];
            let recent = game.recent_moves_before(ply.ply, 6);
            let sheet = analyzer
                .analyze_move_with_context(&ply.fen_before, &ply.uci, recent)
                .unwrap();
            sheets.push((sg.label.to_string(), sheet));
        }
        let fork_sheet = analyzer
            .analyze_move_with_context("k3q3/8/8/1N6/8/8/P7/6K1 w - - 0 1", "a2a3", String::new())
            .unwrap();
        sheets.push(("Missed Fork Blunder (a3)".to_string(), fork_sheet));

        let mut llm_verified_count = 0usize;
        for (label, sheet) in &sheets {
            let res = generate_verified_commentary(
                &llm,
                sheet,
                CoachingLevel::Club1500,
                None,
                None,
                &mut |_| {},
            )
            .unwrap();
            let rep = verify_commentary(&res.text, sheet);
            println!(
                "\n=== [{label}] {} -> {:?} ({} ms) ===\n{}",
                res.model_name, res.status, res.latency_ms, res.text
            );
            assert!(
                rep.passed,
                "final commentary for {label} failed ACT-Eval: {:?}\n{}",
                rep.violations, res.text
            );
            if matches!(
                res.status,
                VerificationStatus::Verified | VerificationStatus::Repaired { .. }
            ) {
                llm_verified_count += 1;
            }
        }
        let stats = llm.kv_cache_stats();
        println!(
            "\nSummary: {llm_verified_count}/{} passed directly via LLM/repair | KV stats: calls={}, prompt_tokens={}, reused_prefix_tokens={}",
            sheets.len(),
            stats.total_calls,
            stats.total_prompt_tokens,
            stats.reused_prefix_tokens
        );
        assert!(
            stats.reused_prefix_tokens > 0,
            "expected non-zero KV prefix reuse across sample moves, got {:?}",
            stats
        );
    }

    #[test]
    #[ignore = "fetches live HuggingFace ChessQA + Lichess puzzles and runs Stockfish + Metal LLM"]
    fn run_live_chessqa_and_lichess_benchmark() {
        let mut analyzer = chess_engine::ChessAnalyzer::auto();
        let models = discover_local_models();
        let llm = select_benchmark_model(&models)
            .and_then(|m| EmbeddedLlm::load(&m.path, &m.display_name).ok());

        let bench_n: usize = std::env::var("BENCH_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(30);

        let report = run_open_benchmark_suite(&mut analyzer, llm.as_ref(), bench_n, &mut |msg| {
            println!("[bench] {msg}");
        })
        .unwrap();

        println!("\n=== OPEN DATASET BENCHMARK REPORT (n={bench_n}) ===");
        println!("Model: {} | Engine: {}", report.model_name, report.engine_name);
        for line in report.summary_lines() {
            println!("  {line}");
        }
        if let Some(autopsy) = load_latest_benchmark_autopsy() {
            println!("\n=== LICHESS REJECTION HISTOGRAM ===");
            for (bucket, count) in &autopsy.rejection_histogram {
                println!("  {bucket}: {count}");
            }
        }
        if let Some(model) = &llm {
            let kv = model.kv_cache_stats();
            let reuse_pct = if kv.total_prompt_tokens > 0 {
                (kv.reused_prefix_tokens as f64 * 100.0) / kv.total_prompt_tokens as f64
            } else {
                0.0
            };
            println!(
                "\n=== KV-CACHE STATS ===\n  calls={} prompt_tokens={} reused_prefix_tokens={} ({:.1}%)",
                kv.total_calls, kv.total_prompt_tokens, kv.reused_prefix_tokens, reuse_pct
            );
        }
        assert!(report.chessqa_semantic_total > 0);
        assert!(report.chessqa_tactics_total > 0);
        assert!(report.lichess_total > 0);
        assert_eq!(report.lichess_zero_hallucination, report.lichess_total);

        if std::env::var("SKIP_SFT").as_deref() == Ok("1") {
            return;
        }

        let sft_dir = default_sft_dir();
        let stats = export_open_sft_dataset(&mut analyzer, 20, 10, &sft_dir, &mut |msg| {
            println!("[sft] {msg}");
        })
        .unwrap();
        println!(
            "\n=== SFT EXPORT ===\n  dir={} train={} valid={} (lichess={}, chessqa={})",
            stats.out_dir.display(),
            stats.train_rows,
            stats.valid_rows,
            stats.lichess_used,
            stats.chessqa_used
        );
        assert!(stats.train_rows > 0);
        assert!(stats.valid_rows > 0);
    }

    #[test]
    #[ignore = "exports strictly disjoint offset>=50 multi-task SFT corpus distilled from Qwen3-8B + Stockfish"]
    fn export_disjoint_distilled_sft_corpus() {
        let mut analyzer = chess_engine::ChessAnalyzer::auto();
        let models = discover_local_models();
        let teacher = select_benchmark_model(&models)
            .and_then(|m| EmbeddedLlm::load(&m.path, &m.display_name).ok());
        println!(
            "[sft-distill] Teacher model: {}",
            teacher
                .as_ref()
                .map(|m| m.display_name())
                .unwrap_or("Offline Coach")
        );

        let sft_dir = default_sft_dir();
        let stats = export_distilled_sft_dataset(
            &mut analyzer,
            teacher.as_ref(),
            150,
            150,
            350,
            &sft_dir,
            &mut |msg| println!("[sft-distill] {msg}"),
        )
        .unwrap();
        println!(
            "\n=== DISTILLED SFT EXPORT ===\n  dir={} train={} valid={} (lichess={}, chessqa={})",
            stats.out_dir.display(),
            stats.train_rows,
            stats.valid_rows,
            stats.lichess_used,
            stats.chessqa_used
        );
        assert!(stats.train_rows >= 400, "expected >=400 train rows, got {}", stats.train_rows);
        assert!(stats.valid_rows >= 40, "expected >=40 valid rows, got {}", stats.valid_rows);

        // Enforce ZERO data leakage against locked [0..30) eval splits.
        assert_sft_zero_eval_overlap(&sft_dir);
    }

    #[test]
    #[ignore = "runs leak-free n=120 stratified ChessQA Semantic benchmark across all 4 tiers with Stockfish + Metal LLM"]
    fn run_live_stratified_chessqa_semantic_120() {
        let mut analyzer = chess_engine::ChessAnalyzer::auto();
        let models = discover_local_models();
        let llm = select_benchmark_model(&models)
            .and_then(|m| EmbeddedLlm::load(&m.path, &m.display_name).ok());
        let report =
            run_stratified_chessqa_semantic_120(&mut analyzer, llm.as_ref(), &mut |msg| {
                println!("[strat-120] {msg}");
            })
            .unwrap();

        println!(
            "\n=== STRATIFIED CHESSQA SEMANTIC BENCHMARK (n={}) ===",
            report.total
        );
        println!(
            "Model: {} | Engine: {} | Elapsed: {:.1}s",
            report.model_name,
            report.engine_name,
            report.elapsed_ms as f64 / 1000.0
        );
        for t in &report.tiers {
            let raw_pct = if t.total > 0 {
                (t.raw_correct as f64 * 100.0) / t.total as f64
            } else {
                0.0
            };
            let grnd_pct = if t.total > 0 {
                (t.grounded_correct as f64 * 100.0) / t.total as f64
            } else {
                0.0
            };
            println!(
                "  {:<13} ({:2}): Grounded {:5.1}% ({:2}/{}) vs Raw {:5.1}% ({:2}/{})",
                t.tier, t.total, grnd_pct, t.grounded_correct, t.total, raw_pct, t.raw_correct, t.total
            );
        }
        let ov_raw = (report.raw_correct as f64 * 100.0) / report.total.max(1) as f64;
        let ov_grnd = (report.grounded_correct as f64 * 100.0) / report.total.max(1) as f64;
        println!(
            "  OVERALL       ({}): Grounded {:5.1}% ({}/{}) vs Raw {:5.1}% ({}/{})",
            report.total,
            ov_grnd,
            report.grounded_correct,
            report.total,
            ov_raw,
            report.raw_correct,
            report.total
        );
        let reuse_pct = if report.kv_prompt_tokens > 0 {
            (report.kv_reused_prefix_tokens as f64 * 100.0) / report.kv_prompt_tokens as f64
        } else {
            0.0
        };
        println!(
            "  KV-CACHE: calls={} prompt_tokens={} reused_prefix_tokens={} ({:.1}%)",
            report.kv_calls, report.kv_prompt_tokens, report.kv_reused_prefix_tokens, reuse_pct
        );
        assert_eq!(report.total, 120);
    }

    #[test]
    #[ignore = "verifies existing data/sft/{train,valid}.jsonl has zero FEN overlap with locked [0..30) eval splits"]
    fn verify_sft_corpus_has_zero_eval_overlap() {
        assert_sft_zero_eval_overlap(&default_sft_dir());
    }

    #[test]
    #[ignore = "exports zero-template v2 corpus from Waterhorse PGNs + ChessQA + Qwen3-8B tightened polish + Counterfactual Q&A"]
    fn export_v2_qwen3_8b_sft_corpus() {
        let mut analyzer = chess_engine::ChessAnalyzer::auto();
        let models = discover_local_models();
        let teacher = select_benchmark_model(&models)
            .and_then(|m| EmbeddedLlm::load(&m.path, &m.display_name).ok());
        println!(
            "[sft-v2] Teacher model: {}",
            teacher
                .as_ref()
                .map(|m| m.display_name())
                .unwrap_or("Offline Coach")
        );

        let root_raw = std::path::Path::new("data/raw/annotated_pgn_0.jsonl");
        let wh_path = if root_raw.is_file() {
            root_raw.to_path_buf()
        } else {
            std::path::PathBuf::from("../../data/raw/annotated_pgn_0.jsonl")
        };
        let out_dir = default_sft_dir()
            .parent()
            .expect("data dir")
            .join("sft_v2");

        let cfg = V2CorpusConfig {
            waterhorse_jsonl: wh_path,
            wh_human_target: 1000,
            lichess_polish_n: 120,
            wh_polish_n: 80,
            qa_target: 150,
            out_dir: out_dir.clone(),
        };
        let stats = export_v2_human_and_distilled_corpus(
            &mut analyzer,
            teacher.as_ref(),
            &cfg,
            &mut |msg| println!("[sft-v2] {msg}"),
        )
        .unwrap();
        println!(
            "\n=== V2 SFT EXPORT ===\n  dir={} train={} valid={}",
            stats.out_dir.display(),
            stats.train_rows,
            stats.valid_rows
        );
        assert!(stats.train_rows >= 800, "expected >=800 train rows, got {}", stats.train_rows);
        assert_sft_zero_eval_overlap(&out_dir);
    }

    fn assert_sft_zero_eval_overlap(sft_dir: &std::path::Path) {
        let mut eval_fens = std::collections::HashSet::new();
        for item in fetch_chessqa_semantic(30).unwrap() {
            eval_fens.insert(item.fen);
        }
        for p in fetch_lichess_puzzles(30).unwrap() {
            if let Some((setup_fen, _)) = puzzle_setup_fen_and_solution(&p.fen, &p.moves) {
                eval_fens.insert(setup_fen);
            }
        }
        let check_no_overlap = |path: &std::path::Path| -> usize {
            let raw = std::fs::read_to_string(path).unwrap();
            let mut count = 0usize;
            for line in raw.lines().filter(|l| !l.trim().is_empty()) {
                let v: serde_json::Value = serde_json::from_str(line).unwrap();
                let fen = v["fen_before"].as_str().unwrap_or_default();
                assert!(
                    !eval_fens.contains(fen),
                    "DATA LEAKAGE: training row FEN {} overlaps locked [0..30) eval split!",
                    fen
                );
                count += 1;
            }
            count
        };
        let tr = check_no_overlap(&sft_dir.join("train.jsonl"));
        let va = check_no_overlap(&sft_dir.join("valid.jsonl"));
        println!("[sft-distill] Verified 0 FEN overlap across train={tr}, valid={va} against locked [0..30) eval split.");
    }

    #[test]
    fn calibrated_polish_fact_lock_permits_san_squares_and_eval_terms_while_blocking_inventions() {
        // Position with Black rook on e7 and White rook on e1 -> White plays Rxe7 (+400 cp).
        let fen = "6k1/4rppp/8/8/8/8/5PPP/4R1K1 w - - 0 25";
        let analysis = EngineAnalysis {
            backend: "TestEngine".into(),
            depth: 14,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 14,
                score: EvalScore::Centipawns(400),
                uci_moves: vec!["e1e7".into(), "g8f8".into()],
                san_moves: vec!["Rxe7".into(), "Kf8".into()],
            }],
        };
        let sheet = build_factsheet(fen, "e1e7", &analysis, EvalScore::Centipawns(400)).unwrap();
        let draft = "25. Rxe7 wins cleanly on the e-file.";

        // Natural polish citing e7 (inside Rxe7), e1 (played_from), and "decisive" (eval >= 250 cp):
        let good_polish =
            "Rxe7 captures on e7 from e1, leaving White with a decisive advantage on the e-file.";
        let rep_good = verify_polish_against_draft(good_polish, draft, &sheet);
        assert!(rep_good.passed, "expected calibrated polish pass, got: {:?}", rep_good.violations);

        // Must still reject invented square h7:
        let bad_sq = "Rxe7 grabs control near h7 for White.";
        let rep_sq = verify_polish_against_draft(bad_sq, draft, &sheet);
        assert!(!rep_sq.passed);

        // Must still reject invented SAN move Qh5:
        let bad_mv = "Rxe7 prepares Qh5 next.";
        let rep_mv = verify_polish_against_draft(bad_mv, draft, &sheet);
        assert!(!rep_mv.passed);

        // Must still reject flipped advantage side:
        let bad_side = "Rxe7 captures on e7, yet it is winning for Black.";
        let rep_side = verify_polish_against_draft(bad_side, draft, &sheet);
        assert!(!rep_side.passed);

        // In a roughly equal (+20 cp) position, "winning" / "decisive" must still be blocked if not in draft:
        let equal_sheet = build_factsheet(fen, "e1e7", &analysis, EvalScore::Centipawns(20)).unwrap();
        let overclaim = "Rxe7 captures on e7 and gives White a decisive edge.";
        let rep_eq = verify_polish_against_draft(overclaim, draft, &equal_sheet);
        assert!(!rep_eq.passed);
    }

    #[test]
    fn semantic_option_auditor_flags_hallucinations_and_accepts_grounded_prose() {
        let fen = "r2q1rk1/pbp2p1p/1pn1pbp1/6B1/3PQ3/3B1N2/PPP2PPP/R4RK1 w - - 0 14";
        let analysis = EngineAnalysis {
            backend: "TestEngine".into(),
            depth: 12,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 12,
                score: EvalScore::Centipawns(60),
                uci_moves: vec!["e4h4".into()],
                san_moves: vec!["Qh4".into()],
            }],
        };
        let sheet = build_factsheet(fen, "e4h4", &analysis, EvalScore::Centipawns(60)).unwrap();
        let pb = chess_core::parse_fen(&sheet.fen_before).unwrap();
        let pa = chess_core::parse_fen(&sheet.fen_after).unwrap();

        // Wrong move number (30 Ne7 on move 14) + illegal Ne7 + absent h1 rook:
        let bad_opt = "After 30 Ne7, the h1 rook prepares Qxd8 immediately.";
        let bad_audit = audit_semantic_option(bad_opt, &pb, &pa, &sheet);
        assert!(
            bad_audit.contradictions.len() >= 3,
            "expected >=3 contradictions, got: {:?}",
            bad_audit.contradictions
        );

        // Trajectory "from d1 to h4" must NOT be flagged falsely and should match queen + h4:
        let good_opt = "White brings the queen from d1 to h4 to pressure the kingside.";
        let good_audit = audit_semantic_option(good_opt, &pb, &pa, &sheet);
        assert!(
            good_audit.contradictions.is_empty(),
            "unexpected contradictions: {:?}",
            good_audit.contradictions
        );
        assert!(good_audit.net_score() > bad_audit.net_score());
    }

    #[test]
    fn tightened_act_eval_catches_move_number_dot_with_side_and_opposite_side_or() {
        // After 27... Rd8 on 5rk1/1p3ppp/pq1Q4/8/8/1P3N2/P4PPP/3R2K1 b - - 0 27:
        // White plays 28. Qxd8+ Bxd8 29. Re1
        let fen = "5rk1/1p3ppp/pq1Q1b2/8/8/1P3N2/P4PPP/3R2K1 b - - 3 27";
        let analysis = EngineAnalysis {
            backend: "TestEngine".into(),
            depth: 14,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 14,
                score: EvalScore::Centipawns(-400),
                uci_moves: vec!["f8d8".into(), "d6d8".into(), "f6d8".into()],
                san_moves: vec!["Rd8".into(), "Qxd8+".into(), "Bxd8".into()],
            }],
        };
        let sheet = chess_core::build_factsheet_with_context(
            fen,
            "f8d8",
            &analysis,
            EvalScore::Centipawns(-400),
            vec!["Qxd8+".into(), "Bxd8".into(), "Re1".into()],
            String::new(),
        )
        .unwrap();

        let bad_dots = verify_commentary("Black forces 28... Qxd8+ and Bxd8.", &sheet);
        assert!(
            bad_dots
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongSideForMove),
            "expected dot polarity violation, got {:?}",
            bad_dots.violations
        );

        let bad_or = verify_commentary("White responds with Qxd8+ or Bxd8.", &sheet);
        assert!(
            bad_or
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongSideForMove),
            "expected opposite-side 'or' violation, got {:?}",
            bad_or.violations
        );

        let bad_with = verify_commentary("With 28. Qxd8+, Black takes the queen.", &sheet);
        assert!(
            bad_with
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongSideForMove),
            "expected 'With move, Side' violation, got {:?}",
            bad_with.violations
        );

        let ok = verify_commentary(
            "After 28. Qxd8+ Bxd8 29. Re1, Black remains ahead.",
            &sheet,
        );
        assert!(ok.passed, "expected clean PV line to pass, got {:?}", ok.violations);
    }

    #[test]
    fn multi_ply_pv_motifs_detect_skewer_fork_and_pin_and_pass_verifier() {
        let apply_uci = |fen: &str, uci: &str| -> String {
            let mut pos = chess_core::parse_fen(fen).unwrap();
            let mv: shakmaty::uci::UciMove = uci.parse().unwrap();
            let legal = mv.to_move(&pos).unwrap();
            shakmaty::Position::play_unchecked(&mut pos, &legal);
            shakmaty::fen::Fen::from_position(pos, shakmaty::EnPassantMode::Legal).to_string()
        };

        // 000qP: 51... Kf3 sets up 52. Ke1 Rc1+ skewering White's king on e1 in front of Rg1
        let fen_skewer = apply_uci("8/7R/8/5p2/4bk1P/8/2r2K2/6R1 w - - 7 51", "f2f1");
        let a_skewer = EngineAnalysis {
            backend: "Test".into(),
            depth: 16,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 16,
                score: EvalScore::Centipawns(-600),
                uci_moves: vec!["f4f3".into(), "f1e1".into(), "c2c1".into()],
                san_moves: vec!["Kf3".into(), "Ke1".into(), "Rc1+".into()],
            }],
        };
        let sheet_skewer = chess_core::build_factsheet_with_context(
            &fen_skewer,
            "f4f3",
            &a_skewer,
            EvalScore::Centipawns(-600),
            vec!["Ke1".into(), "Rc1+".into(), "Kd2".into(), "Rxg1".into()],
            String::new(),
        )
        .unwrap();
        assert!(
            sheet_skewer
                .pv_motifs_after
                .iter()
                .any(|m| m.kind == chess_core::MotifKind::Skewer),
            "expected PV skewer motif, got {:?}",
            sheet_skewer.pv_motifs_after
        );
        let draft_skewer =
            build_causal_commentary_draft(&sheet_skewer, CoachingLevel::Club1500, None, None);
        let rep_skewer = verify_commentary(&draft_skewer, &sheet_skewer);
        assert!(
            rep_skewer.passed,
            "skewer draft failed ACT-Eval: {:?}\ndraft={draft_skewer}",
            rep_skewer.violations
        );

        // 0017R: 13. Bxc4 sets up 13... Nxc4 14. Qa4+ forking King e8 and Knight c4
        let fen_fork = apply_uci(
            "r2qk2r/pp2ppbp/1n1p2p1/3Pn3/2P5/2NBBP1P/PP3P2/R2QK2R b KQkq - 0 12",
            "e5c4",
        );
        let a_fork = EngineAnalysis {
            backend: "Test".into(),
            depth: 16,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 16,
                score: EvalScore::Centipawns(220),
                uci_moves: vec!["d3c4".into(), "b6c4".into(), "d1a4".into()],
                san_moves: vec!["Bxc4".into(), "Nxc4".into(), "Qa4+".into()],
            }],
        };
        let sheet_fork = chess_core::build_factsheet_with_context(
            &fen_fork,
            "d3c4",
            &a_fork,
            EvalScore::Centipawns(220),
            vec!["Nxc4".into(), "Qa4+".into(), "Qd7".into(), "Qxc4".into()],
            String::new(),
        )
        .unwrap();
        assert!(
            sheet_fork
                .pv_motifs_after
                .iter()
                .any(|m| m.kind == chess_core::MotifKind::Fork),
            "expected PV fork motif, got {:?}",
            sheet_fork.pv_motifs_after
        );
        let draft_fork =
            build_causal_commentary_draft(&sheet_fork, CoachingLevel::Club1500, None, None);
        let rep_fork = verify_commentary(&draft_fork, &sheet_fork);
        assert!(
            rep_fork.passed,
            "fork draft failed ACT-Eval: {:?}\ndraft={draft_fork}",
            rep_fork.violations
        );

        // 0018S: 21. Qa1 sets up 21... a5 22. Rfc1 pinning Queen c2 against King c8
        let fen_pin = apply_uci(
            "2kr3r/pp3p2/4p2p/1N1p2p1/3Q4/1P1P4/2q2PPP/5RK1 b - - 1 20",
            "b7b6",
        );
        let a_pin = EngineAnalysis {
            backend: "Test".into(),
            depth: 16,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 16,
                score: EvalScore::Centipawns(260),
                uci_moves: vec!["d4a1".into(), "a7a5".into(), "f1c1".into()],
                san_moves: vec!["Qa1".into(), "a5".into(), "Rfc1".into()],
            }],
        };
        let sheet_pin = chess_core::build_factsheet_with_context(
            &fen_pin,
            "d4a1",
            &a_pin,
            EvalScore::Centipawns(260),
            vec!["a5".into(), "Rfc1".into()],
            String::new(),
        )
        .unwrap();
        assert!(
            sheet_pin
                .pv_motifs_after
                .iter()
                .any(|m| m.kind == chess_core::MotifKind::Pin),
            "expected PV pin motif, got {:?}",
            sheet_pin.pv_motifs_after
        );
        let draft_pin =
            build_causal_commentary_draft(&sheet_pin, CoachingLevel::Club1500, None, None);
        let rep_pin = verify_commentary(&draft_pin, &sheet_pin);
        assert!(
            rep_pin.passed,
            "pin draft failed ACT-Eval: {:?}\ndraft={draft_pin}",
            rep_pin.violations
        );
    }

    #[test]
    fn semantic_auditor_v2_handles_queen_verb_missing_pieces_and_placed_on() {
        // Queenless endgame with Black rooks only (no Black knights):
        let fen = "3r3r/ppp1bk1p/5p2/6p1/3p2b1/P2P4/1PPNNPPP/R3R1K1 b - - 0 19";
        let analysis = EngineAnalysis {
            backend: "Test".into(),
            depth: 12,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 12,
                score: EvalScore::Centipawns(-80),
                uci_moves: vec!["c7c5".into()],
                san_moves: vec!["c5".into()],
            }],
        };
        let sheet = build_factsheet(fen, "c7c5", &analysis, EvalScore::Centipawns(-80)).unwrap();
        let pb = chess_core::parse_fen(&sheet.fen_before).unwrap();
        let pa = chess_core::parse_fen(&sheet.fen_after).unwrap();

        let verb_ok = audit_semantic_option(
            "Advancing to d4, c5, b5, and a4 allows Black to queen a pawn.",
            &pb,
            &pa,
            &sheet,
        );
        assert!(
            verb_ok.contradictions.is_empty(),
            "'to queen a pawn' must not flag queenless contradiction: {:?}",
            verb_ok.contradictions
        );

        let absent_knights = audit_semantic_option(
            "White has made the second rank available, leaving Black's knights on passive squares.",
            &pb,
            &pa,
            &sheet,
        );
        assert!(
            absent_knights
                .contradictions
                .iter()
                .any(|c| c.contains("Black's knight")),
            "expected missing Black knight contradiction, got {:?}",
            absent_knights.contradictions
        );

        let placed_on = audit_semantic_option("The black pawn is placed on h6.", &pb, &pa, &sheet);
        assert!(
            placed_on
                .contradictions
                .iter()
                .any(|c| c.contains("h6")),
            "expected placed-on h6 contradiction, got {:?}",
            placed_on.contradictions
        );
    }

    #[test]
    fn polish_prompt_includes_allowed_square_pieces_and_rotated_mc_roundtrips() {
        let sheet = sample_blunder_factsheet();
        let draft = build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);
        let msgs = crate::prompt::build_polish_messages(&draft, &sheet, CoachingLevel::Club1500);
        let user_msg = msgs.iter().find(|m| m.role == "user").unwrap();
        assert!(user_msg.content.contains("Pieces on allowed squares:"));
        assert!(user_msg.content.contains("a8=Black King"));
        assert!(user_msg.content.contains("e8=Black Queen"));

        let q = "Select commentary:\n\nOptions:\nA. optA\nB. optB\nC. optC\nD. optD\n\nPick the single best option (A, B, C, or D).\nFINAL ANSWER: X";
        let opts = vec![
            ("A".into(), "optA".into()),
            ("B".into(), "optB".into()),
            ("C".into(), "optC".into()),
            ("D".into(), "optD".into()),
        ];
        let (rot_q, rot_opts, map) = benchmark::build_rotated_mc_prompt(q, &opts, 2);
        assert!(rot_q.contains("A. optC\nB. optD\nC. optA\nD. optB"));
        assert_eq!(rot_opts[0], ("A".to_string(), "optC".to_string()));
        assert_eq!(
            map.iter().find(|(r, _)| r == "A").map(|(_, o)| o.as_str()),
            Some("C")
        );
        assert_eq!(
            map.iter().find(|(r, _)| r == "C").map(|(_, o)| o.as_str()),
            Some("A")
        );
    }

    #[test]
    fn kv_reuse_prefix_computes_exact_overlap_and_leaves_last_token_for_logits() {
        assert_eq!(
            embedded_llm::compute_kv_reuse_prefix(&[1, 2, 3], &[4, 5, 6]),
            0
        );
        assert_eq!(
            embedded_llm::compute_kv_reuse_prefix(&[10, 20, 30, 99, 100], &[10, 20, 30, 40, 50]),
            3
        );
        assert_eq!(
            embedded_llm::compute_kv_reuse_prefix(&[1, 2, 3, 4], &[1, 2, 3, 4]),
            3
        );
        assert_eq!(embedded_llm::compute_kv_reuse_prefix::<i32>(&[1, 2], &[]), 0);
    }

    #[test]
    fn semantic_auditor_catches_paren_move_num_and_absent_bishop_pair() {
        // Position from semantic_easy_random_0022 (each side has only 1 bishop)
        let fen = "r4rk1/1pqnbppp/p2p4/4p3/4P3/1NN5/PPP1QPPP/3R1RK1 w - - 0 15";
        let analysis = EngineAnalysis {
            backend: "Test".into(),
            depth: 12,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 12,
                score: EvalScore::Centipawns(20),
                uci_moves: vec!["c3d5".into()],
                san_moves: vec!["Nd5".into()],
            }],
        };
        let sheet = build_factsheet(fen, "c3d5", &analysis, EvalScore::Centipawns(20)).unwrap();
        let pb = chess_core::parse_fen(&sheet.fen_before).unwrap();
        let pa = chess_core::parse_fen(&sheet.fen_after).unwrap();

        let bad_bp = audit_semantic_option(
            "White has the pair of bishops, compensating for the weak square.",
            &pb,
            &pa,
            &sheet,
        );
        assert!(
            bad_bp
                .contradictions
                .iter()
                .any(|c| c.contains("bishop pair")),
            "expected bishop pair contradiction, got {:?}",
            bad_bp.contradictions
        );

        let bad_paren = audit_semantic_option(
            "8)a4 is a very common Anti-Marshall move for White.",
            &pb,
            &pa,
            &sheet,
        );
        assert!(
            bad_paren
                .contradictions
                .iter()
                .any(|c| c.contains("move 8")),
            "expected move 8 contradiction, got {:?}",
            bad_paren.contradictions
        );
    }

    #[test]
    fn stratified_120_loads_all_four_tiers_without_sft_overlap() {
        let root_o50 = std::path::Path::new("data/benchmarks/train_chessqa_semantic_o50.json");
        let fallback_o50 = std::path::Path::new("../../data/benchmarks/train_chessqa_semantic_o50.json");
        if !root_o50.is_file() && !fallback_o50.is_file() {
            return;
        }
        let items = load_stratified_chessqa_semantic_120().unwrap();
        assert_eq!(items.len(), 120);
        assert!(items[0..30].iter().all(|i| i.task_id.starts_with("semantic_easy_random")));
        assert!(items[30..60].iter().all(|i| i.task_id.starts_with("semantic_keyword")));
        assert!(items[60..90].iter().all(|i| i.task_id.starts_with("semantic_piece_stage")));
        assert!(items[90..120].iter().all(|i| i.task_id.starts_with("semantic_embedding")));

        let strat_fens: std::collections::HashSet<&str> =
            items.iter().map(|i| i.fen.as_str()).collect();
        for rel in [
            "data/sft_v2/train.jsonl",
            "data/sft_v2/valid.jsonl",
            "../../data/sft_v2/train.jsonl",
            "../../data/sft_v2/valid.jsonl",
        ] {
            let p = std::path::Path::new(rel);
            if p.is_file() {
                let raw = std::fs::read_to_string(p).unwrap();
                for line in raw.lines().filter(|l| !l.trim().is_empty()) {
                    let v: serde_json::Value = serde_json::from_str(line).unwrap();
                    let fen = v["fen_before"].as_str().unwrap_or_default();
                    assert!(
                        !strat_fens.contains(fen),
                        "stratified-120 FEN leakage in {rel}: {fen}"
                    );
                }
            }
        }
    }

    #[test]
    fn accuracy_hardening_catches_sequential_or_post_move_piece_queen_trade_and_self_harm() {
        // 1. 000qP: 51... Kf3 with PV 52. Ke1 Rc1+ 53. Kd2 (Ke1 and Kd2 are sequential, NOT alternatives)
        let mut pos = chess_core::parse_fen("8/7R/8/5p2/4bk1P/8/2r2K2/6R1 w - - 7 51").unwrap();
        let setup_mv: shakmaty::uci::UciMove = "f2f1".parse().unwrap();
        let legal_setup = setup_mv.to_move(&pos).unwrap();
        shakmaty::Position::play_unchecked(&mut pos, &legal_setup);
        let fen_qp = shakmaty::fen::Fen::from_position(pos, shakmaty::EnPassantMode::Legal).to_string();
        let a_qp = EngineAnalysis {
            backend: "Test".into(),
            depth: 16,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 16,
                score: EvalScore::Centipawns(-600),
                uci_moves: vec!["f4f3".into(), "f1e1".into(), "c2c1".into()],
                san_moves: vec!["Kf3".into(), "Ke1".into(), "Rc1+".into()],
            }],
        };
        let sheet_qp = chess_core::build_factsheet_with_context(
            &fen_qp,
            "f4f3",
            &a_qp,
            EvalScore::Centipawns(-600),
            vec!["Ke1".into(), "Rc1+".into(), "Kd2".into(), "Rxg1".into()],
            String::new(),
        )
        .unwrap();

        let bad_seq_or = verify_commentary("Kf3 forces White to respond with Ke1 or Kd2.", &sheet_qp);
        assert!(
            bad_seq_or
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongSideForMove),
            "expected sequential 'Ke1 or Kd2' rejection, got {:?}",
            bad_seq_or.violations
        );

        let bad_post_move =
            verify_commentary("Kf3 advances, leaving Black's king on f4 to dominate.", &sheet_qp);
        assert!(
            bad_post_move
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongPieceLocation),
            "expected post-move 'leaving Black's king on f4' rejection, got {:?}",
            bad_post_move.violations
        );

        let bad_qt = verify_commentary("Kf3 forces a trade of queens immediately.", &sheet_qp);
        assert!(
            bad_qt
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongCaptureTarget),
            "expected phantom 'trade of queens' rejection, got {:?}",
            bad_qt.violations
        );

        let draft_qp = build_causal_commentary_draft(&sheet_qp, CoachingLevel::Club1500, None, None);
        let bad_self_harm = verify_polish_against_draft(
            "51... Kf3 limits Black's options while setting up Rc1+.",
            &draft_qp,
            &sheet_qp,
        );
        assert!(
            bad_self_harm
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::EvalPolarityMismatch),
            "expected self-harm 'limits Black's options' rejection, got {:?}",
            bad_self_harm.violations
        );

        let polish_msgs =
            crate::prompt::build_polish_messages(&draft_qp, &sheet_qp, CoachingLevel::Club1500);
        let user_txt = &polish_msgs.iter().find(|m| m.role == "user").unwrap().content;
        assert!(user_txt.contains("Exact continuation moves (who plays what):"));

        // 2. Queen-takes-Queen (Qxc3) must NOT be classified as a "piece sacrifice":
        let fen_qq = "r3k2r/pp1nbppp/2p1p3/3pP3/3P4/2Q2N2/PP3PPP/R1B2RK1 b kq - 0 15";
        let a_qq = EngineAnalysis {
            backend: "Test".into(),
            depth: 12,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 12,
                score: EvalScore::Centipawns(-200),
                uci_moves: vec!["d8c3".into(), "b2c3".into()],
                san_moves: vec!["Qxc3".into(), "bxc3".into()],
            }],
        };
        // Put Black queen on a5 attacking White queen on c3 (protected by b2 pawn):
        let fen_qq2 = "r3k2r/pp1nbppp/2p1p3/q2pP3/3P4/2Q2N2/PP3PPP/R1B2RK1 b kq - 0 15";
        let _ = (fen_qq, a_qq);
        let a_qq2 = EngineAnalysis {
            backend: "Test".into(),
            depth: 12,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 12,
                score: EvalScore::Centipawns(-200),
                uci_moves: vec!["a5c3".into(), "b2c3".into()],
                san_moves: vec!["Qxc3".into(), "bxc3".into()],
            }],
        };
        let sheet_qq =
            build_factsheet(fen_qq2, "a5c3", &a_qq2, EvalScore::Centipawns(-200)).unwrap();
        assert!(
            !sheet_qq.move_character.contains("sacrifice"),
            "Queen-takes-Queen should not be classified as a sacrifice, got: {}",
            sheet_qq.move_character
        );

        // 3. Geometry & self-attack & same-subject opposite-side "and" guards:
        let bad_diag = verify_commentary("The rook's move exploits the open diagonal.", &sheet_qp);
        assert!(
            bad_diag
                .violations
                .iter()
                .any(|v| v.reason.contains("diagonals")),
            "expected rook-on-diagonal rejection, got {:?}",
            bad_diag.violations
        );
        let bad_self =
            verify_commentary("Kf3 forks the pieces, attacking Black's own rook.", &sheet_qp);
        assert!(
            bad_self
                .violations
                .iter()
                .any(|v| v.reason.contains("own piece")),
            "expected self-attack rejection, got {:?}",
            bad_self.violations
        );
        let bad_and =
            verify_commentary("White can respond with Ke1 and later Rc1+.", &sheet_qp);
        assert!(
            bad_and
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongSideForMove),
            "expected opposite-side 'and' rejection, got {:?}",
            bad_and.violations
        );
    }

    #[test]
    #[ignore = "runs fast Lichess-30 commentary accuracy audit on selected local .gguf"]
    fn run_live_lichess_accuracy_audit() {
        let mut analyzer = chess_engine::ChessAnalyzer::auto();
        let models = discover_local_models();
        let m = select_benchmark_model(&models).expect("no .gguf found");
        let llm = EmbeddedLlm::load(&m.path, &m.display_name).unwrap();
        let puzzles = fetch_lichess_puzzles(30).unwrap();

        let mut first_pass = 0usize;
        let mut repaired = 0usize;
        let mut fallback = 0usize;
        let mut total_ms = 0u64;
        let mut entries: Vec<LichessAutopsyEntry> = Vec::new();
        let mut hist: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();

        for (idx, item) in puzzles.iter().enumerate() {
            let Some((fen_puzzle, sol_uci)) = puzzle_setup_fen_and_solution(&item.fen, &item.moves)
            else {
                continue;
            };
            let Ok(sheet) = analyzer.analyze_move_and_build_factsheet(&fen_puzzle, &sol_uci) else {
                continue;
            };
            let draft = build_causal_commentary_draft(&sheet, CoachingLevel::Club1500, None, None);
            let res = generate_verified_commentary(
                &llm,
                &sheet,
                CoachingLevel::Club1500,
                None,
                None,
                &mut |_| {},
            )
            .unwrap();
            total_ms += res.latency_ms;
            let (status_kind, issues) = match &res.status {
                VerificationStatus::Verified => {
                    first_pass += 1;
                    ("Verified".to_string(), Vec::new())
                }
                VerificationStatus::Repaired { fixed_issues } => {
                    repaired += 1;
                    ("Repaired".to_string(), fixed_issues.clone())
                }
                VerificationStatus::GroundedFallback { rejected_issues } => {
                    fallback += 1;
                    ("GroundedFallback".to_string(), rejected_issues.clone())
                }
                VerificationStatus::Warning { remaining_issues } => {
                    ("Warning".to_string(), remaining_issues.clone())
                }
            };
            for iss in &issues {
                *hist
                    .entry(benchmark::categorize_rejection_issue(iss))
                    .or_insert(0) += 1;
            }
            println!(
                "[{idx:02}] {} ({}, {}, {}ms)\n  D: {draft}\n  F: {}",
                item.puzzle_id, sheet.played_move_san, status_kind, res.latency_ms, res.text
            );
            entries.push(LichessAutopsyEntry {
                puzzle_id: item.puzzle_id.clone(),
                rating: item.rating,
                themes: item.themes.clone(),
                played_san: sheet.played_move_san,
                eval_verdict: sheet.eval_verdict,
                verified_draft: draft,
                final_text: res.text,
                status_kind,
                latency_ms: res.latency_ms,
                first_pass_issues: issues,
            });
        }
        let n = entries.len().max(1);
        println!(
            "\n=== LICHESS ACCURACY AUDIT ({}) ===\n  1st-Pass: {first_pass}/{n} ({:.1}%) | Repaired: {repaired} | Fallback: {fallback} | Mean: {} ms",
            llm.display_name(),
            (first_pass as f64 * 100.0) / n as f64,
            total_ms / n as u64
        );
        println!("  Histogram: {:?}", hist);
        let out_path = default_sft_dir()
            .parent()
            .unwrap()
            .join("benchmarks/lichess_accuracy_audit_latest.json");
        let _ = std::fs::write(&out_path, serde_json::to_string_pretty(&entries).unwrap());
    }

    #[test]
    #[ignore = "exports strictly out-of-sample v3 grounded ChessQA Semantic MC + Pointwise corpus"]
    fn run_export_sft_v3_grounded_semantic() {
        let mut analyzer = chess_engine::ChessAnalyzer::auto();
        let out_path = default_sft_dir()
            .parent()
            .unwrap()
            .join("sft_v3/chessqa_v3_grounded.jsonl");
        let (mc_g, mc_r, pw) =
            export_sft_v3_grounded_semantic(&mut analyzer, &out_path, &mut |msg| {
                println!("[sft-v3] {msg}");
            })
            .expect("export_sft_v3_grounded_semantic failed");
        println!(
            "Exported sft_v3 grounded semantic rows -> mc_grounded={mc_g}, mc_raw={mc_r}, pointwise={pw}, total={} at {}",
            mc_g + mc_r + pw,
            out_path.display()
        );
    }

    #[test]
    #[ignore = "exports strictly out-of-sample v4 symmetric pairwise ChessQA Semantic corpus"]
    fn run_export_sft_v4_pairwise_semantic() {
        let mut analyzer = chess_engine::ChessAnalyzer::auto();
        let out_path = default_sft_dir()
            .parent()
            .unwrap()
            .join("sft_v4/chessqa_v4_pairwise.jsonl");
        let n = export_sft_v4_pairwise_semantic(&mut analyzer, &out_path, &mut |msg| {
            println!("[sft-v4] {msg}");
        })
        .expect("export_sft_v4_pairwise_semantic failed");
        println!("Exported sft_v4 pairwise rows -> {n} at {}", out_path.display());
    }

    #[test]
    #[ignore = "enriches Waterhorse 4-tier synthetic hard negatives with Stockfish 19 factsheets"]
    fn run_export_sft_v5_synthetic_semantic() {
        let mut analyzer = chess_engine::ChessAnalyzer::auto();
        let data_root = default_sft_dir().parent().unwrap().to_path_buf();
        let in_path = data_root.join("sft_v5/waterhorse_synthetic_semantic.json");
        let out_path = data_root.join("sft_v5/waterhorse_v5_enriched.jsonl");
        let (mc, pw, pair) =
            export_sft_v5_synthetic_semantic(&mut analyzer, &in_path, &out_path, &mut |msg| {
                println!("[sft-v5] {msg}");
            })
            .expect("export_sft_v5_synthetic_semantic failed");
        println!(
            "Exported sft_v5 synthetic semantic rows -> mc={mc}, pointwise={pw}, pairwise={pair}, total={} at {}",
            mc + pw + pair,
            out_path.display()
        );
    }

    #[test]
    #[ignore = "mines ACT-Eval (chosen, rejected) ORPO preference pairs from 8B-FT-v3"]
    fn run_export_act_eval_orpo_pairs() {
        let mut analyzer = chess_engine::ChessAnalyzer::auto();
        let models = discover_local_models();
        let m = select_benchmark_model(&models).expect("no .gguf found");
        println!("[orpo] Mining ACT-Eval pairs with model: {}", m.display_name);
        let llm = EmbeddedLlm::load(&m.path, &m.display_name).unwrap();
        let out_path = default_sft_dir()
            .parent()
            .unwrap()
            .join("orpo_v3/act_eval_pairs.jsonl");
        let (total, llm_ok, draft_ok) =
            export_act_eval_orpo_pairs(&mut analyzer, &llm, 180, 100, &out_path, &mut |msg| {
                println!("[orpo] {msg}");
            })
            .expect("export_act_eval_orpo_pairs failed");
        println!(
            "Exported ACT-Eval ORPO pairs -> total={total} (llm_pass={llm_ok}, draft={draft_ok}) at {}",
            out_path.display()
        );
    }

    #[test]
    fn post_pv_piece_guard_and_winning_capture_draft_on_nxf4() {
        let pgn = "1. d4 Nf6 2. c4 g6 3. Nc3 Bg7 4. e4 d6 5. Nf3 O-O 6. Bd3 Bg4 7. O-O Nc6 8. Be3 Nd7 9. Be2 Bxf3 10. Bxf3 e5 11. d5 Ne7 12. Be2 f5 13. f4 h6 14. Bd3 Kh7 15. Qe2 fxe4 16. Nxe4 Nf5 17. Bd2 exf4 18. Bxf4 Ne5 19. Bc2 Nd4 20. Qd2 Nxc4 21. Qf2 Rxf4 22. Qxf4 Ne2+ 23. Kh1 Nxf4";
        let game = chess_core::parse_pgn(pgn).expect("parse pgn");
        let rec = game.plies.last().expect("last ply");
        let analysis = EngineAnalysis {
            backend: "Test".into(),
            depth: 16,
            pvs: vec![PvLine {
                multipv: 1,
                depth: 16,
                score: EvalScore::Centipawns(-705),
                uci_moves: vec!["e2f4".into()],
                san_moves: vec!["Nxf4".into()],
            }],
        };
        let sheet = chess_core::build_factsheet_with_context(
            &rec.fen_before,
            &rec.uci,
            &analysis,
            EvalScore::Centipawns(-700),
            vec!["Rxf4".into(), "Ne3".into(), "Bd3".into()],
            "21... Rxf4 22. Qxf4 Ne2+ 23. Kh1".into(),
        )
        .expect("factsheet");

        // 1. Draft should not describe a queen-winning knight capture as "knight on f4 is undefended".
        let draft = build_causal_commentary_draft(&sheet, CoachingLevel::Master2200, None, None);
        assert!(
            !draft.to_ascii_lowercase().contains("on f4 is undefended"),
            "draft should suppress self-recapture noise on winning capture: {draft}"
        );

        // 1b. Factsheet & polish prompt must explicitly inject post-PV board state (f1 vacated, rook on f4, knight on e3).
        assert!(
            sheet.after_pv_board_state.contains("Vacated (now empty):")
                && sheet.after_pv_board_state.contains("f1")
                && sheet.after_pv_board_state.contains("White rook on f4")
                && sheet.after_pv_board_state.contains("Black knight on e3"),
            "unexpected after_pv_board_state: {}",
            sheet.after_pv_board_state
        );
        let polish_msgs = prompt::build_polish_messages(&draft, &sheet, CoachingLevel::Master2200);
        let user_prompt = &polish_msgs[1].content;
        assert!(
            user_prompt.contains("Board state AFTER continuation:")
                && user_prompt.contains("vacated (now empty, NO piece left there):")
                && user_prompt.contains("f1"),
            "polish prompt missing post-PV board state: {user_prompt}"
        );

        // 2. Verifier must reject post-PV claim of "rook on f1" after 24. Rxf4 moved that rook to f4
        // (both with "but ..." and across commas in "After 24. Rxf4 Ne3, ...").
        let hallucinated = "23... Nxf4 is the best move, capturing White's queen on f4. White's main response is 24. Rxf4 Ne3 25. Bd3, but Black's knight on e3 now threatens to win the rook on f1.";
        let rep = verify_commentary(hallucinated, &sheet);
        assert!(
            rep.violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongPieceLocation && v.claim.contains("f1")),
            "expected WrongPieceLocation for stale rook on f1 after 24. Rxf4, got {:?}",
            rep.violations
        );
        let across_comma = "After 24. Rxf4 Ne3 25. Bd3, Black's knight remains on c4 while White's rook sits on f1.";
        let rep2 = verify_commentary(across_comma, &sheet);
        assert!(
            rep2.violations
                .iter()
                .any(|v| v.kind == ViolationKind::WrongPieceLocation && v.claim.contains("c4"))
                && rep2
                    .violations
                    .iter()
                    .any(|v| v.kind == ViolationKind::WrongPieceLocation && v.claim.contains("f1")),
            "expected WrongPieceLocation across comma after PV for c4 and f1, got {:?}",
            rep2.violations
        );
    }
}
