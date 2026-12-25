#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum CoachingLevel {
    Beginner800,
    #[default]
    Club1500,
    Master2200,
}

impl CoachingLevel {
    pub fn label(&self) -> &'static str {
        match self {
            CoachingLevel::Beginner800 => "800",
            CoachingLevel::Club1500 => "1500",
            CoachingLevel::Master2200 => "2200+",
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            CoachingLevel::Beginner800 => {
                "Beginner (~800 Elo): plain everyday language, emphasize piece safety, hanging pieces, and concrete 1-2 move threats."
            }
            CoachingLevel::Club1500 => {
                "Intermediate (~1500 Elo): balance concrete tactics with positional concepts like outposts, king safety, and pawn structure."
            }
            CoachingLevel::Master2200 => {
                "Advanced (2200+ Elo): concise grandmaster-level strategic & dynamic evaluation, referencing exact lines and imbalances."
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerificationStatus {
    Verified,
    Repaired { fixed_issues: Vec<String> },
    GroundedFallback { rejected_issues: Vec<String> },
    Warning { remaining_issues: Vec<String> },
}

impl VerificationStatus {
    pub fn badge_text(&self) -> &'static str {
        match self {
            VerificationStatus::Verified => "Verified",
            VerificationStatus::Repaired { .. } => "Repaired",
            VerificationStatus::GroundedFallback { .. } => "Engine Grounded",
            VerificationStatus::Warning { .. } => "Warning",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommentaryResult {
    pub text: String,
    pub status: VerificationStatus,
    pub model_name: String,
    pub latency_ms: u64,
}
