#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use chess_commentary::{
    GmCorpusVerifyConfig, GmMcPwConfig, export_gm_book_mc_pw, verify_gm_book_corpus,
};

fn print_usage() {
    eprintln!(
        "Usage:\n  chess-cli verify-gm-corpus --input <path.jsonl> --output <verified.jsonl> --sft-output <sft_train.jsonl> [--stockfish <path>] [--depth 12] [--workers 4] [--limit 0]\n  chess-cli export-gm-mc-pw --input <verified.jsonl> --output <gm_books_mc_pw.jsonl> [--stockfish <path>] [--count 500] [--depth 10] [--workers 8]"
    );
}

fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_verify_args(args: &[String]) -> Result<GmCorpusVerifyConfig, String> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut sft_output_path: Option<PathBuf> = None;
    let mut stockfish_path: Option<PathBuf> = None;
    let mut depth: u32 = 12;
    let mut workers: usize = 4;
    let mut limit: usize = 0;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--input" => input_path = Some(PathBuf::from(next_arg(args, &mut i, flag)?)),
            "--output" => output_path = Some(PathBuf::from(next_arg(args, &mut i, flag)?)),
            "--sft-output" => sft_output_path = Some(PathBuf::from(next_arg(args, &mut i, flag)?)),
            "--stockfish" => stockfish_path = Some(PathBuf::from(next_arg(args, &mut i, flag)?)),
            "--depth" => {
                let raw = next_arg(args, &mut i, flag)?;
                depth = raw
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --depth '{raw}': {e}"))?;
            }
            "--workers" => {
                let raw = next_arg(args, &mut i, flag)?;
                workers = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --workers '{raw}': {e}"))?;
            }
            "--limit" => {
                let raw = next_arg(args, &mut i, flag)?;
                limit = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --limit '{raw}': {e}"))?;
            }
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    Ok(GmCorpusVerifyConfig {
        input_path: input_path.ok_or_else(|| "missing required --input".to_string())?,
        output_path: output_path.ok_or_else(|| "missing required --output".to_string())?,
        sft_output_path: sft_output_path
            .ok_or_else(|| "missing required --sft-output".to_string())?,
        stockfish_path,
        depth,
        workers,
        limit,
    })
}

fn parse_export_gm_mc_pw_args(args: &[String]) -> Result<GmMcPwConfig, String> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut stockfish_path: Option<PathBuf> = None;
    let mut count: usize = 500;
    let mut depth: u32 = 10;
    let mut workers: usize = 8;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--input" => input_path = Some(PathBuf::from(next_arg(args, &mut i, flag)?)),
            "--output" => output_path = Some(PathBuf::from(next_arg(args, &mut i, flag)?)),
            "--stockfish" => stockfish_path = Some(PathBuf::from(next_arg(args, &mut i, flag)?)),
            "--count" => {
                let raw = next_arg(args, &mut i, flag)?;
                count = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --count '{raw}': {e}"))?;
            }
            "--depth" => {
                let raw = next_arg(args, &mut i, flag)?;
                depth = raw
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --depth '{raw}': {e}"))?;
            }
            "--workers" => {
                let raw = next_arg(args, &mut i, flag)?;
                workers = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --workers '{raw}': {e}"))?;
            }
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    Ok(GmMcPwConfig {
        input_path: input_path.ok_or_else(|| "missing required --input".to_string())?,
        output_path: output_path.ok_or_else(|| "missing required --output".to_string())?,
        stockfish_path,
        count,
        depth,
        workers,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "verify-gm-corpus" => {
            let cfg = match parse_verify_args(&args[1..]) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Error: {e}");
                    print_usage();
                    return ExitCode::FAILURE;
                }
            };

            match verify_gm_book_corpus(&cfg, &mut |msg| eprintln!("[verify-gm-corpus] {msg}")) {
                Ok(stats) => {
                    println!("=== GM Corpus Verification Summary ===");
                    println!("Input rows             : {}", stats.total_input);
                    println!("Parse errors           : {}", stats.parse_errors);
                    println!("Locked eval FEN keys   : {}", stats.eval_overlap_keys_loaded);
                    println!("Rejected (eval overlap): {}", stats.rejected_eval_overlap);
                    println!("Rejected (illegal move): {}", stats.rejected_illegal_move);
                    println!("Rejected (engine error): {}", stats.rejected_engine_error);
                    println!("Rejected (ACT-Eval)    : {}", stats.rejected_act_eval);
                    println!(
                        "Passed (ACT-Eval)      : {} ({:.1}% of eligible)",
                        stats.passed, stats.pass_rate_pct
                    );
                    println!("Depth / Workers        : {} / {}", stats.depth, stats.workers);
                    println!("Elapsed                : {:.2}s", stats.elapsed_secs);
                    if !stats.violation_breakdown.is_empty() {
                        println!("--- Violation Breakdown ---");
                        for (k, v) in &stats.violation_breakdown {
                            println!("  {k:<26}: {v}");
                        }
                    }
                    if !stats.source_breakdown.is_empty() {
                        println!("--- Passed Source Breakdown ---");
                        for (k, v) in &stats.source_breakdown {
                            println!("  {k:<26}: {v}");
                        }
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error verifying GM corpus: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "export-gm-mc-pw" => {
            let cfg = match parse_export_gm_mc_pw_args(&args[1..]) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Error: {e}");
                    print_usage();
                    return ExitCode::FAILURE;
                }
            };

            match export_gm_book_mc_pw(&cfg, &mut |msg| eprintln!("[export-gm-mc-pw] {msg}")) {
                Ok(stats) => {
                    println!("=== GM Book MC/PW Export Summary ===");
                    println!("Input rows             : {}", stats.input_rows);
                    println!("Rich eligible pool     : {}", stats.rich_pool_rows);
                    println!("Excluded eval/v3-valid : {}", stats.excluded_eval_or_valid);
                    println!("Locked eval keys       : {}", stats.eval_overlap_keys_loaded);
                    println!("v3 valid keys          : {}", stats.valid_v3_keys_loaded);
                    println!("Targets attempted      : {}", stats.candidate_targets_attempted);
                    println!("Targets selected       : {}", stats.selected_targets);
                    println!("Skipped (engine error) : {}", stats.skipped_engine_error);
                    println!("Skipped (gold contra)  : {}", stats.skipped_target_contradiction);
                    println!("Skipped (distractors)  : {}", stats.skipped_insufficient_distractors);
                    println!("Total rows written     : {}", stats.total_rows_written);
                    println!("  gm_v7_mc_grounded    : {}", stats.mc_grounded_rows);
                    println!("  gm_v7_mc_raw         : {}", stats.mc_raw_rows);
                    println!("  gm_v7_pw_yes         : {}", stats.pw_yes_rows);
                    println!("  gm_v7_pw_no          : {}", stats.pw_no_rows);
                    println!(
                        "Distractors clean/cnt  : {} / {} ({:.1}% BOARD-CLEAN)",
                        stats.distractor_board_clean,
                        stats.distractor_contradicted,
                        stats.distractor_clean_pct
                    );
                    println!(
                        "Stages (open/mid/end)  : {} / {} / {}",
                        stats.stage_opening, stats.stage_middlegame, stats.stage_endgame
                    );
                    println!(
                        "Books used / max/book  : {} / {}",
                        stats.distinct_books_used, stats.max_targets_per_book
                    );
                    println!("Output eval overlap    : {}", stats.output_eval_overlap_count);
                    println!("Depth / Workers        : {} / {}", stats.depth, stats.workers);
                    println!("Elapsed                : {:.2}s", stats.elapsed_secs);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error exporting GM MC/PW dataset: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        other => {
            eprintln!("Unknown subcommand '{other}'");
            print_usage();
            ExitCode::FAILURE
        }
    }
}
