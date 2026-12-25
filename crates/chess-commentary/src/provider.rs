#![forbid(unsafe_code)]

use std::time::Instant;

use chess_core::{MoveQuality, PositionFactSheet, parse_fen};
use serde::Serialize;

use crate::CommentaryError;
use crate::prompt::{
    build_polish_messages, build_qa_messages, build_repair_messages, format_factsheet_context,
};
use crate::types::{ChatMessage, CoachingLevel, CommentaryResult, VerificationStatus};
use crate::verifier::{verify_commentary, verify_polish_against_draft};

pub trait CommentaryProvider {
    fn name(&self) -> &str;
    fn complete_stream(
        &self,
        messages: &[ChatMessage],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, CommentaryError>;

    /// Interactive / strategic Q&A completion hook (defaults to `complete_stream`).
    fn complete_qa_stream(
        &self,
        messages: &[ChatMessage],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, CommentaryError> {
        self.complete_stream(messages, on_token)
    }
}

/// Removes `<think>...</think>` reasoning blocks emitted by thinking models.
pub fn strip_think_blocks(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        if let Some(end) = after_open.find("</think>") {
            rest = &after_open[end + "</think>".len()..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Cleans model output by stripping reasoning blocks, conversational preambles,
/// excessive whitespace, and any mid-sentence truncation at the end.
pub fn sanitize_commentary_output(raw: &str) -> String {
    let stripped = strip_think_blocks(raw).replace("\r\n", "\n");
    let mut lines: Vec<&str> = stripped
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();

    if lines.len() > 1 {
        let first_norm = lines[0].replace('’', "'").to_ascii_lowercase();
        let is_preamble = lines[0].ends_with(':')
            || first_norm.starts_with("apologies")
            || first_norm.starts_with("i apologize")
            || first_norm.starts_with("sorry")
            || first_norm.starts_with("sure")
            || first_norm.starts_with("certainly")
            || first_norm.starts_with("here is")
            || first_norm.starts_with("here's")
            || first_norm.starts_with("let's refine");
        if is_preamble {
            lines.remove(0);
        }
    }

    let joined = lines.join(" ").split_whitespace().collect::<Vec<_>>().join(" ");
    trim_to_complete_sentence(&joined)
}

fn trim_to_complete_sentence(s: &str) -> String {
    let t = s.trim();
    if t.is_empty() || t.ends_with(['.', '!', '?', '"', '\'', '”']) {
        return t.to_string();
    }

    // Find the last sentence-ending punctuation that is NOT a move number like "10." or ellipsis "...".
    let bytes = t.as_bytes();
    let mut cut_at: Option<usize> = None;
    for (idx, ch) in t.char_indices() {
        let next_idx = idx + ch.len_utf8();
        let at_end_or_space = next_idx == t.len()
            || t[next_idx..].starts_with(' ')
            || t[next_idx..].starts_with('"')
            || t[next_idx..].starts_with('”');

        if !at_end_or_space {
            continue;
        }
        match ch {
            '!' | '?' => cut_at = Some(next_idx),
            '.' => {
                // Reject ellipsis "..." and move numbers "\b\d+\." (whereas "b5." has a non-digit letter 'b' before '5').
                if idx > 0 && bytes[idx - 1] == b'.' {
                    continue;
                }
                let mut walk = idx;
                while walk > 0 && bytes[walk - 1].is_ascii_digit() {
                    walk -= 1;
                }
                let is_move_number = walk < idx
                    && (walk == 0 || bytes[walk - 1].is_ascii_whitespace() || bytes[walk - 1] == b'(');
                if !is_move_number {
                    cut_at = Some(next_idx);
                }
            }
            _ => {}
        }
    }

    if let Some(end) = cut_at {
        // Include closing quote if one immediately follows the punctuation.
        let rest = &t[end..];
        let extra = rest
            .chars()
            .next()
            .filter(|c| matches!(c, '"' | '\'' | '”'))
            .map(char::len_utf8)
            .unwrap_or(0);
        t[..end + extra].trim().to_string()
    } else {
        t.to_string()
    }
}

/// Deterministic fact-grounded fallback coach used when no local `.gguf` model
/// is downloaded yet, when the user selects Offline Coach, or when strict ACT-Eval
/// rejects a model hallucination after repair retries.
pub struct OfflineGroundedCoach<'a> {
    pub sheet: &'a PositionFactSheet,
    pub level: CoachingLevel,
    pub question: Option<&'a str>,
    pub hypothetical_sheet: Option<&'a PositionFactSheet>,
}

impl<'a> CommentaryProvider for OfflineGroundedCoach<'a> {
    fn name(&self) -> &str {
        "Offline Grounded Coach"
    }

    fn complete_stream(
        &self,
        _messages: &[ChatMessage],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, CommentaryError> {
        let text = build_causal_commentary_draft(
            self.sheet,
            self.level,
            self.question,
            self.hypothetical_sheet,
        );
        on_token(&text);
        Ok(text)
    }
}

fn short_pv_up_to_3(sans: &[String], move_num_start: u32, start_is_white: bool) -> String {
    let mut parts = Vec::new();
    let mut fullmove = move_num_start.max(1);
    let mut white_turn = start_is_white;
    for (idx, san) in sans.iter().take(3).enumerate() {
        if white_turn {
            parts.push(format!("{fullmove}. {san}"));
            white_turn = false;
        } else {
            if idx == 0 {
                parts.push(format!("{fullmove}... {san}"));
            } else {
                parts.push(san.clone());
            }
            white_turn = true;
            fullmove += 1;
        }
    }
    parts.join(" ")
}

fn piece_role_word_at(fen: &str, sq: chess_core::Sq) -> &'static str {
    let Ok(pos) = parse_fen(fen) else {
        return "piece";
    };
    use shakmaty::{Position, Role};
    match pos.board().role_at(sq.inner()) {
        Some(Role::Pawn) => "pawn",
        Some(Role::Knight) => "knight",
        Some(Role::Bishop) => "bishop",
        Some(Role::Rook) => "rook",
        Some(Role::Queen) => "queen",
        Some(Role::King) => "king",
        None => "piece",
    }
}

fn lower_verdict_clause(verdict: &str) -> String {
    let trimmed = verdict.trim();
    if trimmed.starts_with("White") || trimmed.starts_with("Black") {
        trimmed.to_string()
    } else {
        let mut chars = trimmed.chars();
        match chars.next() {
            Some(c) => format!("{}{}", c.to_ascii_lowercase(), chars.as_str()),
            None => String::new(),
        }
    }
}

/// Deterministically synthesizes a rich, causal, 100% `shakmaty`-grounded chess
/// coaching draft from Stockfish Multi-PVs, move purposes, and counterfactual concepts.
pub fn build_causal_commentary_draft(
    sheet: &PositionFactSheet,
    level: CoachingLevel,
    question: Option<&str>,
    hypothetical: Option<&PositionFactSheet>,
) -> String {
    let side_is_white = sheet.side_to_move == "White";
    let side = sheet.side_to_move.as_str();
    let opponent = if side_is_white { "Black" } else { "White" };
    let move_num = sheet.fullmove_number.max(1);
    let played = sheet.played_move_san.as_str();
    let best = sheet.best_move_san.as_str();
    let style = (move_num as usize + played.len()) % 3;

    if let Some(hyp) = hypothetical {
        let q = question.unwrap_or("that alternative").trim();
        let purpose = hyp
            .best_move_purpose
            .as_deref()
            .filter(|_| hyp.played_move_uci == hyp.best_move_uci)
            .map(|p| format!(" ({p})"))
            .unwrap_or_default();
        let verdict = ensure_period(&hyp.eval_verdict);
        return match hyp.move_quality {
            MoveQuality::Best | MoveQuality::Brilliant | MoveQuality::Good => format!(
                "Regarding \"{q}\", {} looks very playable here — a {}{purpose}. {verdict}",
                hyp.played_move_san, hyp.move_character
            ),
            MoveQuality::Inaccuracy => format!(
                "Regarding \"{q}\", {} is slightly inaccurate compared to {}. {verdict}",
                hyp.played_move_san, sheet.best_move_san
            ),
            MoveQuality::Mistake | MoveQuality::Blunder => {
                let better_why = sheet
                    .best_move_purpose
                    .as_deref()
                    .map(|p| format!(", {p}"))
                    .unwrap_or_default();
                format!(
                    "Trying {} runs into trouble; {} was stronger{better_why}. {verdict}",
                    hyp.played_move_san, sheet.best_move_san
                )
            }
        };
    }

    if sheet.move_character == "delivering checkmate" {
        return format!("{side} finishes the game on the spot with {played}, delivering checkmate.");
    }

    let cap_clause = sheet
        .played_captured_role
        .as_ref()
        .map(|r| format!(", capturing {opponent}'s {r} on {}", sheet.played_to))
        .unwrap_or_default();

    let next_fullmove = if side_is_white { move_num } else { move_num + 1 };
    let pv_reply_str = (!sheet.after_move_pv.is_empty())
        .then(|| short_pv_up_to_3(&sheet.after_move_pv, next_fullmove, !side_is_white));
    let verdict_line = ensure_period(&sheet.eval_verdict);

    // 1. Dynamic piece sacrifice
    if sheet.move_character.contains("sacrifice") {
        let sac_role = piece_role_word_at(&sheet.fen_before, sheet.played_from);
        let king_aim = sheet
            .opponent_king_uncastled_sq
            .as_deref()
            .map(|ksq| format!(" to rip open lines against {opponent}'s uncastled king on {ksq}"))
            .unwrap_or_else(|| " for lasting attacking initiative".to_string());

        let s1 = match style {
            0 => format!(
                "{side} boldly sacrifices the {sac_role} on {}{cap_clause}{king_aim}.",
                sheet.played_to
            ),
            1 => format!(
                "With {played}, {side} offers the {sac_role} on {}{cap_clause}{king_aim}.",
                sheet.played_to
            ),
            _ => format!(
                "{played} is a sharp {sac_role} sacrifice on {}{cap_clause}{king_aim}.",
                sheet.played_to
            ),
        };

        let setup_sentence = sheet
            .pv_tactical_setup
            .as_deref()
            .map(|s| format!("This continues by {s}."))
            .unwrap_or_default();

        let s2 = if let Some(ref pv) = pv_reply_str
            && !matches!(level, CoachingLevel::Beginner800)
        {
            if verdict_line.is_empty() {
                format!("{opponent}'s strongest defense is {pv}.")
            } else {
                format!(
                    "Even after {opponent}'s best continuation {pv}, {}",
                    lower_verdict_clause(&verdict_line)
                )
            }
        } else {
            verdict_line
        };

        return [s1, setup_sentence, s2]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
    }

    // 2. Blunder / Mistake / Inaccuracy where a significantly stronger alternative existed
    let is_flawed = sheet.played_move_uci != sheet.best_move_uci
        && best != played
        && matches!(
            sheet.move_quality,
            MoveQuality::Inaccuracy | MoveQuality::Mistake | MoveQuality::Blunder
        );
    if is_flawed {
        let cap_inline = sheet
            .played_captured_role
            .as_ref()
            .map(|r| format!(" capturing {opponent}'s {r} on {}", sheet.played_to))
            .unwrap_or_default();
        let s1 = match (sheet.move_quality, style) {
            (MoveQuality::Blunder, 0) => {
                format!("{side}'s {played}{cap_inline} is a serious blunder.")
            }
            (MoveQuality::Blunder, 1) => {
                format!("Playing {played}{cap_inline} is a costly blunder for {side}.")
            }
            (MoveQuality::Blunder, _) => {
                format!("{played}{cap_inline} turns out to be a major blunder by {side}.")
            }
            (MoveQuality::Mistake, 0) => {
                format!("{side}'s {played}{cap_inline} is a mistake that loses the thread.")
            }
            (MoveQuality::Mistake, _) => {
                format!("{played}{cap_inline} is a slip that lets the advantage slide.")
            }
            (MoveQuality::Inaccuracy, 0) => {
                format!("{played}{cap_inline} is slightly inaccurate for {side}.")
            }
            _ => format!("{played}{cap_inline} is a bit imprecise here."),
        };

        let s2 = if let Some(ref purpose) = sheet.best_move_purpose {
            format!("Instead, {side} needed {best}, {purpose}.")
        } else {
            format!("Instead, {best} was much stronger here.")
        };

        let opp_sign = if side_is_white { -1 } else { 1 };
        let opp_favored = sheet.eval_after.to_white_cp_clamped() * opp_sign >= 90;
        let s3 = if let Some(ref pv) = pv_reply_str
            && (!matches!(level, CoachingLevel::Beginner800) || sheet.after_reply_purpose.is_some())
        {
            let lead_reply = if opp_favored {
                format!("After {played}, {opponent} takes over with {pv}.")
            } else {
                format!("After {played}, {opponent} can meet it with {pv}.")
            };
            if verdict_line.is_empty() {
                lead_reply
            } else {
                format!("{lead_reply} {verdict_line}")
            }
        } else {
            verdict_line
        };

        return [s1, s2, s3]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
    }

    // 3. Recapture restoring material equality
    if sheet.move_character == "recapture" {
        let cap_role = sheet.played_captured_role.as_deref().unwrap_or("piece");
        let s1 = match style {
            0 => format!(
                "{played} cleanly recaptures {opponent}'s {cap_role} on {}, restoring material equality.",
                sheet.played_to
            ),
            1 => format!(
                "With {played}, {side} recaptures {opponent}'s {cap_role} on {} to keep the material balanced.",
                sheet.played_to
            ),
            _ => format!(
                "{played} takes back {opponent}'s {cap_role} on {}, keeping material even.",
                sheet.played_to
            ),
        };

        let extra = sheet
            .new_motifs_after
            .first()
            .map(|m| ensure_period(m))
            .unwrap_or_default();
        let cont = if let Some(ref pv) = pv_reply_str
            && !matches!(level, CoachingLevel::Beginner800)
        {
            format!("{opponent} can continue with {pv}.")
        } else {
            String::new()
        };

        return [s1, extra, cont, verdict_line]
            .into_iter()
            .filter(|s| !s.is_empty())
            .take(3)
            .collect::<Vec<_>>()
            .join(" ");
    }

    // 4. Best / Good / Development / Castling / Positional move
    let pv_setup = sheet.pv_tactical_setup.as_deref();
    let immediate_has_tactic = sheet.best_move_purpose.as_deref().is_some_and(|p| {
        p.contains("fork") || p.contains("pin") || p.contains("skewer") || p.contains("checkmate")
    });
    let action_purpose = if sheet.played_move_uci == sheet.best_move_uci {
        if immediate_has_tactic {
            sheet.best_move_purpose.as_deref()
        } else {
            pv_setup.or(sheet.best_move_purpose.as_deref())
        }
    } else {
        pv_setup
    };

    let s1 = match (sheet.move_quality, action_purpose) {
        (MoveQuality::Best | MoveQuality::Brilliant, Some(purpose)) => match style {
            0 => format!("{played} is the strongest move here, {purpose}."),
            1 => format!("{side} finds the sharp {played}, {purpose}."),
            _ => format!("{played} hits the mark cleanly by {purpose}."),
        },
        (MoveQuality::Best | MoveQuality::Brilliant, None) => format!(
            "{played}{cap_clause} is the top continuation — a {}.",
            sheet.move_character
        ),
        _ => {
            let better_alt = if best != played {
                if let Some(ref p) = sheet.best_move_purpose {
                    format!(", though {best} ({p}) offered slightly more")
                } else {
                    format!(", though {best} was a touch sharper")
                }
            } else {
                String::new()
            };
            format!(
                "{played}{cap_clause} is a solid {}{better_alt}.",
                sheet.move_character
            )
        }
    };

    let s1_lower = s1.to_ascii_lowercase();
    let to_sq = sheet.played_to.to_string();
    let side_lower = side.to_ascii_lowercase();
    let is_redundant_motif = |m: &str| {
        let ml = m.to_ascii_lowercase();
        let self_recapture_noise = sheet.played_captured_role.is_some()
            && ml.starts_with(&side_lower)
            && ml.contains(&format!("on {to_sq} is undefended"));
        self_recapture_noise
            || (ml.contains("skewer") && s1_lower.contains("skewer"))
            || (ml.contains("fork") && s1_lower.contains("fork"))
            || (ml.contains("pin") && s1_lower.contains("pin"))
            || (ml.contains("attack") && s1_lower.contains("attack") && ml.contains(&to_sq))
    };

    let board_point = sheet
        .new_motifs_after
        .iter()
        .find(|m| !is_redundant_motif(m))
        .map(|m| ensure_period(m))
        .or_else(|| {
            sheet
                .resolved_motifs
                .first()
                .map(|r| ensure_period(&format!("This neutralizes an immediate threat ({r})")))
        })
        .unwrap_or_default();

    let s2 = if let Some(ref pv) = pv_reply_str
        && !matches!(level, CoachingLevel::Beginner800)
    {
        format!("{opponent}'s main response is {pv}.")
    } else {
        String::new()
    };

    [s1, board_point, s2, verdict_line]
        .into_iter()
        .filter(|s| !s.is_empty())
        .take(3)
        .collect::<Vec<_>>()
        .join(" ")
}

fn ensure_period(s: &str) -> String {
    let t = s.trim();
    if t.is_empty() {
        String::new()
    } else if t.ends_with(['.', '!', '?']) {
        t.to_string()
    } else {
        format!("{t}.")
    }
}

/// Two-Stage Verified Commentary:
/// 1. Synthesizes a 100%-grounded causal draft from `PositionFactSheet`.
/// 2. For move commentary (`question == None`), runs Fact-Locked Polish via the LLM
///    and checks `verify_polish_against_draft` (rejecting any invented square, move, tactic,
///    or flipped side advantage), falling back cleanly to the verified causal draft if repair fails.
/// 3. For interactive Q&A (`question == Some(...)`), grounds prompts with the verified summary
///    and enforces full ACT-Eval verification + up to 2 single-turn repairs.
pub fn generate_verified_commentary(
    provider: &dyn CommentaryProvider,
    sheet: &PositionFactSheet,
    level: CoachingLevel,
    question: Option<&str>,
    hypothetical_sheet: Option<&PositionFactSheet>,
    on_token: &mut dyn FnMut(&str),
) -> Result<CommentaryResult, CommentaryError> {
    let start = Instant::now();
    let is_qa = question.is_some_and(|q| !q.trim().is_empty());
    let verified_draft =
        build_causal_commentary_draft(sheet, level, question, hypothetical_sheet);

    if provider.name() == "Offline Grounded Coach" {
        on_token(&verified_draft);
        return Ok(CommentaryResult {
            text: verified_draft,
            status: VerificationStatus::Verified,
            model_name: provider.name().to_string(),
            latency_ms: start.elapsed().as_millis() as u64,
        });
    }

    let messages = if let Some(q) = question.filter(|q| !q.trim().is_empty()) {
        let hyp_summary = hypothetical_sheet
            .map(|h| build_causal_commentary_draft(h, level, None, None));
        build_qa_messages(
            sheet,
            level,
            q,
            hypothetical_sheet,
            &verified_draft,
            hyp_summary.as_deref(),
        )
    } else {
        build_polish_messages(&verified_draft, sheet, level)
    };

    let check_candidate = |candidate: &str| {
        if is_qa {
            verify_commentary(candidate, sheet)
        } else {
            verify_polish_against_draft(candidate, &verified_draft, sheet)
        }
    };

    let mut noop = |_tok: &str| {};
    let draft_raw = if is_qa {
        provider.complete_qa_stream(&messages, &mut noop)?
    } else {
        provider.complete_stream(&messages, &mut noop)?
    };
    let draft = sanitize_commentary_output(&draft_raw);
    let report = check_candidate(&draft);

    if report.passed {
        on_token(&draft);
        return Ok(CommentaryResult {
            text: draft,
            status: VerificationStatus::Verified,
            model_name: provider.name().to_string(),
            latency_ms: start.elapsed().as_millis() as u64,
        });
    }

    let max_repairs: usize = if is_qa { 2 } else { 1 };
    let mut accumulated_violations = report.violations;
    let mut fixed_issues: Vec<String> = accumulated_violations
        .iter()
        .map(|v| v.reason.clone())
        .collect();
    let mut last_attempt = draft;

    for _ in 0..max_repairs {
        let repair_msgs =
            build_repair_messages(&messages, &last_attempt, &accumulated_violations, sheet);
        let mut repair_noop = |_tok: &str| {};
        let repaired_raw = if is_qa {
            provider.complete_qa_stream(&repair_msgs, &mut repair_noop)?
        } else {
            provider.complete_stream(&repair_msgs, &mut repair_noop)?
        };
        let repaired = sanitize_commentary_output(&repaired_raw);
        let recheck = check_candidate(&repaired);

        if recheck.passed {
            on_token(&repaired);
            return Ok(CommentaryResult {
                text: repaired,
                status: VerificationStatus::Repaired { fixed_issues },
                model_name: provider.name().to_string(),
                latency_ms: start.elapsed().as_millis() as u64,
            });
        }

        for v in recheck.violations {
            if !accumulated_violations.iter().any(|old| old.reason == v.reason) {
                fixed_issues.push(v.reason.clone());
                accumulated_violations.push(v);
            }
        }
        last_attempt = repaired;
    }

    // Model failed Fact-Lock / ACT-Eval after single-turn repair: return the 100%-verified causal draft.
    on_token(&verified_draft);
    let fallback_report = verify_commentary(&verified_draft, sheet);
    let rejected_issues: Vec<String> = accumulated_violations
        .into_iter()
        .map(|v| v.reason)
        .collect();
    let status = if fallback_report.passed {
        VerificationStatus::GroundedFallback { rejected_issues }
    } else {
        VerificationStatus::Warning {
            remaining_issues: fallback_report
                .violations
                .into_iter()
                .map(|v| v.reason)
                .collect(),
        }
    };

    Ok(CommentaryResult {
        text: verified_draft,
        status,
        model_name: format!("{} -> Grounded Coach", provider.name()),
        latency_ms: start.elapsed().as_millis() as u64,
    })
}

/// Formats a verified `(PositionFactSheet -> Commentary)` pair as an SFT JSONL line
/// ready for future 4B QLoRA fine-tuning (e.g., via `mlx-lm`).
pub fn format_sft_jsonl_record(
    sheet: &PositionFactSheet,
    level: CoachingLevel,
    commentary: &str,
) -> Result<String, CommentaryError> {
    #[derive(Serialize)]
    struct Record<'a> {
        messages: Vec<ChatMessage>,
        metadata: Meta<'a>,
    }
    #[derive(Serialize)]
    struct Meta<'a> {
        fen_before: &'a str,
        played_uci: &'a str,
        level: &'a str,
        quality: &'a str,
    }

    let rec = Record {
        messages: vec![
            ChatMessage {
                role: "system".into(),
                content: format!("CCC Chess Coach ({})", level.description()),
            },
            ChatMessage {
                role: "user".into(),
                content: format_factsheet_context(sheet),
            },
            ChatMessage {
                role: "assistant".into(),
                content: commentary.to_string(),
            },
        ],
        metadata: Meta {
            fen_before: &sheet.fen_before,
            played_uci: &sheet.played_move_uci,
            level: level.label(),
            quality: sheet.move_quality.label(),
        },
    };
    serde_json::to_string(&rec).map_err(|e| CommentaryError::Serialization(e.to_string()))
}
