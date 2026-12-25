#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use reqwest::blocking::Client;

use crate::CommentaryError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogModel {
    pub id: &'static str,
    pub display_name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub approx_size_mb: u64,
    pub description: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalModel {
    pub display_name: String,
    pub filename: String,
    pub path: PathBuf,
    pub size_bytes: u64,
}

pub fn catalog_models() -> Vec<CatalogModel> {
    vec![
        CatalogModel {
            id: "chess-commnet-qwen35-9b-ft-v3",
            display_name: "ChessCommNet-Qwen3.5-9B-FT-v3",
            filename: "chess-commnet-qwen35-9b-ft-v3-q4_k_m.gguf",
            url: "https://huggingface.co/tirab/chess-commnet-qwen35-9b-ft/resolve/main/chess-commnet-qwen35-9b-ft-v3-q4_k_m.gguf",
            approx_size_mb: 5370,
            description: "Max accuracy fine-tuned GM coach (77.5% Stratified ChessQA, 90% Lichess 1st-pass, ~5.2 GB)",
        },
        CatalogModel {
            id: "chess-commnet-qwen3-8b-ft-v3",
            display_name: "ChessCommNet-Qwen3-8B-FT-v3",
            filename: "chess-commnet-qwen3-8b-ft-v3-q4_k_m.gguf",
            url: "https://huggingface.co/tirab/chess-commnet-qwen3-8b-ft/resolve/main/chess-commnet-qwen3-8b-ft-v3-q4_k_m.gguf",
            approx_size_mb: 4810,
            description: "Fast fine-tuned GM coach (75.0% Stratified ChessQA, 90% Lichess 1st-pass, 3.9s/move, ~4.7 GB)",
        },
        CatalogModel {
            id: "qwen2.5-3b",
            display_name: "Qwen2.5-3B",
            filename: "qwen2.5-3b-instruct-q4_k_m.gguf",
            url: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
            approx_size_mb: 2010,
            description: "Fast commentary (~2.0 GB, ideal for quick analysis)",
        },
        CatalogModel {
            id: "qwen3-4b",
            display_name: "Qwen3-4B",
            filename: "Qwen3-4B-Q4_K_M.gguf",
            url: "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
            approx_size_mb: 2500,
            description: "Stronger reasoning & chess prose (~2.5 GB)",
        },
        CatalogModel {
            id: "qwen2.5-7b",
            display_name: "Qwen2.5-7B",
            filename: "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            url: "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            approx_size_mb: 4683,
            description: "Best accuracy & chess prose (~4.7 GB, great on 16 GB Mac)",
        },
        CatalogModel {
            id: "qwen3-8b",
            display_name: "Qwen3-8B",
            filename: "Qwen3-8B-Q4_K_M.gguf",
            url: "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
            approx_size_mb: 5028,
            description: "Strongest Qwen3 reasoning & GM prose (~5.0 GB, great on 16 GB Mac)",
        },
    ]
}

/// Primary directory where downloaded GGUF models are stored.
pub fn models_dir() -> PathBuf {
    let cwd_models = PathBuf::from("models");
    if cwd_models.is_dir() || Path::new("Cargo.toml").is_file() {
        return cwd_models;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let beside_exe = parent.join("models");
        if beside_exe.is_dir() {
            return beside_exe;
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("ChessCommNet")
            .join("models");
    }
    cwd_models
}

fn candidate_model_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    dirs.push(PathBuf::from("models"));
    dirs.push(PathBuf::from("../../models"));
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        dirs.push(parent.join("models"));
        if let Some(grandparent) = parent.parent() {
            dirs.push(grandparent.join("models"));
            if let Some(great_grandparent) = grandparent.parent() {
                dirs.push(great_grandparent.join("models"));
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("ChessCommNet")
                .join("models"),
        );
    }
    dirs
}

pub fn pretty_model_name(filename: &str) -> String {
    for c in catalog_models() {
        if c.filename.eq_ignore_ascii_case(filename) {
            return c.display_name.to_string();
        }
    }
    let lower = filename.to_ascii_lowercase();
    if lower.contains("chess-commnet") && lower.contains("ft") {
        if lower.contains("qwen35") || lower.contains("qwen3.5") {
            if lower.contains("v7") {
                return "ChessCommNet-Qwen3.5-9B-FT-v7".to_string();
            }
            if lower.contains("v3") {
                return "ChessCommNet-Qwen3.5-9B-FT-v3".to_string();
            }
            return "ChessCommNet-Qwen3.5-9B-FT".to_string();
        }
        if lower.contains("14b") {
            return "ChessCommNet-Qwen3-14B-FT-v3".to_string();
        }
        if lower.contains("8b") {
            if lower.contains("orpo") {
                return "ChessCommNet-Qwen3-8B-FT-v3-ORPO".to_string();
            }
            if lower.contains("v5") {
                return "ChessCommNet-Qwen3-8B-FT-v5".to_string();
            }
            if lower.contains("v4") {
                return "ChessCommNet-Qwen3-8B-FT-v4".to_string();
            }
            if lower.contains("v3") {
                if lower.contains("q6_k") {
                    return "ChessCommNet-Qwen3-8B-FT-v3-Q6_K".to_string();
                }
                return "ChessCommNet-Qwen3-8B-FT-v3".to_string();
            }
            return "ChessCommNet-Qwen3-8B-FT".to_string();
        }
        return "ChessCommNet-Qwen3-4B-FT".to_string();
    }
    filename
        .trim_end_matches(".gguf")
        .trim_end_matches(".GGUF")
        .to_string()
}

/// Discovers locally available `.gguf` models across workspace, app, and user data directories.
pub fn discover_local_models() -> Vec<LocalModel> {
    let mut found = Vec::new();
    let mut seen_names = HashSet::new();

    for dir in candidate_model_dirs() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let is_gguf = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            if !is_gguf {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            // Ignore partial/stub files smaller than 1 MB.
            if !meta.is_file() || meta.len() < 1_000_000 {
                continue;
            }
            let filename = entry.file_name().to_string_lossy().to_string();
            if seen_names.insert(filename.clone()) {
                found.push(LocalModel {
                    display_name: pretty_model_name(&filename),
                    filename,
                    path,
                    size_bytes: meta.len(),
                });
            }
        }
    }

    found.sort_by_key(|m| {
        let lower = m.filename.to_ascii_lowercase();
        if lower.contains("ft") && (lower.contains("qwen35") || lower.contains("qwen3.5")) {
            (0, m.filename.clone())
        } else if lower.contains("ft") && lower.contains("14b") {
            (1, m.filename.clone())
        } else if lower.contains("ft") && lower.contains("8b") && lower.contains("v3") {
            (2, m.filename.clone())
        } else if lower.contains("ft") && lower.contains("8b") {
            (3, m.filename.clone())
        } else if lower.contains("ft") {
            (4, m.filename.clone())
        } else if lower.contains("14b") {
            (5, m.filename.clone())
        } else if lower.contains("8b") {
            (6, m.filename.clone())
        } else if lower.contains("7b") {
            (7, m.filename.clone())
        } else if lower.contains("4b") {
            (8, m.filename.clone())
        } else if lower.contains("3b") {
            (9, m.filename.clone())
        } else {
            (10, m.filename.clone())
        }
    });
    found
}

/// Downloads a catalog GGUF model to `dest_dir` via streaming HTTP with atomic rename.
pub fn download_model(
    entry: &CatalogModel,
    dest_dir: &Path,
    on_progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<PathBuf, CommentaryError> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| CommentaryError::Io(format!("create {}: {e}", dest_dir.display())))?;

    let final_path = dest_dir.join(entry.filename);
    if final_path.is_file()
        && let Ok(meta) = fs::metadata(&final_path)
        && meta.len() > 1_000_000
    {
        on_progress(meta.len(), Some(meta.len()));
        return Ok(final_path);
    }

    let part_path = dest_dir.join(format!("{}.part", entry.filename));
    let mut builder = Client::builder()
        .http1_only()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(3600));
    if let Some(ca_path) = std::env::var_os("SSL_CERT_FILE")
        && let Ok(pem) = fs::read(ca_path)
        && let Ok(certs) = reqwest::Certificate::from_pem_bundle(&pem)
    {
        for cert in certs {
            builder = builder.add_root_certificate(cert);
        }
    }
    let client = builder
        .build()
        .map_err(|e| CommentaryError::Http(e.to_string()))?;

    let mut resp = client
        .get(entry.url)
        .send()
        .map_err(|e| CommentaryError::Http(e.to_string()))?;
    if !resp.status().is_success() {
        return Err(CommentaryError::Http(format!(
            "HTTP {} downloading {}",
            resp.status(),
            entry.filename
        )));
    }

    let total = resp.content_length();
    let mut file = File::create(&part_path)
        .map_err(|e| CommentaryError::Io(format!("create {}: {e}", part_path.display())))?;

    let mut buf = vec![0u8; 64 * 1024];
    let mut downloaded = 0u64;
    let mut last_reported = 0u64;
    on_progress(0, total);

    loop {
        let n = resp
            .read(&mut buf)
            .map_err(|e| CommentaryError::Http(e.to_string()))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| CommentaryError::Io(format!("write {}: {e}", part_path.display())))?;
        downloaded += n as u64;
        if downloaded - last_reported >= 512 * 1024 {
            on_progress(downloaded, total);
            last_reported = downloaded;
        }
    }
    file.flush()
        .map_err(|e| CommentaryError::Io(format!("flush {}: {e}", part_path.display())))?;
    drop(file);

    on_progress(downloaded, total.or(Some(downloaded)));
    fs::rename(&part_path, &final_path)
        .map_err(|e| CommentaryError::Io(format!("rename to {}: {e}", final_path.display())))?;
    Ok(final_path)
}
