# ChessCommNet

A local, zero-hallucination **chess commentary desktop app and CLI** built in Rust, combining **Stockfish 19**, deterministic tactical/positional grounding (`PositionFactSheet`), the **`ACT-Eval` verifier & repair loop**, a **3-view/4-view grounded semantic scorer**, and fine-tuned **Qwen3.5-9B / Qwen3-8B** GGUF models running locally on **macOS (Apple Silicon Metal)** or **Ubuntu (NVIDIA CUDA)**.

![ChessCommNet Infographic](docs/chess_commnet_infographic.png)

## Architecture

```
Move / PGN Game
      │
      ▼
Stockfish 19 (UCI, Multi-PV)  ──►  crates/chess-engine
      │
      ▼
PositionFactSheet             ──►  crates/chess-core
  (hanging pieces, pins, forks, skewers, outposts,
   passed/isolated pawns, eval delta, post-PV board state)
      │
      ▼
Local LLM (llama-cpp-2)       ──►  crates/chess-commentary
  Qwen3.5-9B-FT-v3 (5.2 GB) or Qwen3-8B-FT-v3 (4.7 GB)
      │
      ▼
ACT-Eval Deterministic Verifier + Repair Loop
  (blocks illegal moves, phantom tactics, wrong squares,
   wrong capture targets, polarity flips, post-PV errors)
      │
      ▼
Desktop App (Rune GUI) / Headless CLI (chess-cli)
  (One-Click Game Review, eval graph, turning-point pills, themes)
```

### Workspace Crates
| Crate | Responsibility |
|---|---|
| `crates/chess-core` | Board state (`shakmaty`), PGN parsing, `PositionFactSheet`, tactical motif detection, post-PV board state |
| `crates/chess-engine` | Stockfish UCI integration (auto-detects `stockfish` on `PATH`, `/opt/homebrew/bin`, `/usr/local/bin`, `/usr/games`) + built-in fallback engine |
| `crates/chess-commentary` | Embedded `llama-cpp-2` inference (Metal / CUDA / Vulkan / CPU), `ACT-Eval` verifier & repair loop, 4-View grounded semantic scorer, Hugging Face model manager |
| `crates/chess-app` | Single-binary desktop app (`chess-commnet`) built with Rune, featuring One-Click Game Review, live move commentary, themes, and in-app model downloader |
| `crates/chess-cli` | Headless CLI (`chess-cli`) for Stockfish 19 + `ACT-Eval` corpus verification and grounded MC/PW dataset export |

## Pre-Trained Fine-Tuned Models (Hugging Face)

Both models are built into the desktop app's **1-click model catalog** and also downloadable directly:

| Model | Size (`Q4_K_M`) | Stratified ChessQA (`n=120`, Balanced Blend) | Top-2 Recall | Lichess-30 1st-Pass | Zero-Hallucination | Mean Latency (M4 16 GB) | Hugging Face |
|---|---:|---:|---:|---:|---:|---:|---|
| **`ChessCommNet-Qwen3.5-9B-FT-v3`** *(Max Accuracy)* | `5.2 GB` | **`77.5%` (`93/120`)** | **`95.0%` (`114/120`)** | **`90.0%` (`27/30`)** | **`100%`** | `6,237 ms` | [tirab/chess-commnet-qwen35-9b-ft](https://huggingface.co/tirab/chess-commnet-qwen35-9b-ft) |
| **`ChessCommNet-Qwen3-8B-FT-v3`** *(Fast Mode)* | `4.7 GB` | `73.3%` (`88/120`) | `91.7%` (`110/120`) | **`90.0%` (`27/30`)** | **`100%`** | **`3,880 ms`** | [tirab/chess-commnet-qwen3-8b-ft](https://huggingface.co/tirab/chess-commnet-qwen3-8b-ft) |

*Evaluated with Stockfish 19 and strict 0 FEN overlap against all training splits.*

## Quick Start

### 1. Ubuntu + NVIDIA GPU (Native Desktop App & CLI)

Install system dependencies (CUDA Toolkit must be installed for `--features cuda`):

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential clang cmake libclang-dev pkg-config libssl-dev stockfish \
  libxkbcommon-dev libwayland-dev libgtk-3-dev libasound2-dev
```

Install Rust (1.85+ for edition 2024), clone, and build with CUDA:

```bash
git clone https://github.com/tirab/chess-commnet.git
cd chess-commnet
CMAKE_POLICY_VERSION_MINIMUM=3.5 cargo run --release --bin chess-commnet --features cuda
```

From inside the app, download **`ChessCommNet-Qwen3.5-9B-FT-v3`** or **`ChessCommNet-Qwen3-8B-FT-v3`** with one click (or place the `.gguf` file into `./models/`).

To build the headless CLI with CUDA:

```bash
CMAKE_POLICY_VERSION_MINIMUM=3.5 cargo build --release --bin chess-cli --features cuda
```

*(For Vulkan or CPU-only Linux builds, use `--features vulkan` or omit `--features`.)*

### 2. Docker (Ubuntu + NVIDIA CUDA Headless CLI)

```bash
git clone https://github.com/tirab/chess-commnet.git
cd chess-commnet
docker build -t chess-commnet-cuda .
mkdir -p models
# Place your downloaded .gguf in ./models/
docker run --rm --gpus all -v "$(pwd)/models:/app/models" chess-commnet-cuda --help
```

### 3. macOS (Apple Silicon — Metal Auto-Enabled)

Metal acceleration is enabled automatically on macOS:

```bash
brew install stockfish cmake
git clone https://github.com/tirab/chess-commnet.git
cd chess-commnet
CMAKE_POLICY_VERSION_MINIMUM=3.5 cargo run --release --bin chess-commnet
```

## Running Tests & Benchmarks

```bash
# Fast unit tests (35 tests across workspace)
CMAKE_POLICY_VERSION_MINIMUM=3.5 cargo test --release

# Live benchmarks (requires a .gguf in ./models/ and Stockfish on PATH)
BENCH_MODEL=qwen35 CMAKE_POLICY_VERSION_MINIMUM=3.5 \
  cargo test --release -p chess-commentary run_live_stratified_chessqa_semantic_120 -- --ignored --nocapture

BENCH_MODEL=qwen35 SKIP_SFT=1 BENCH_N=30 CMAKE_POLICY_VERSION_MINIMUM=3.5 \
  cargo test --release -p chess-commentary run_live_chessqa_and_lichess_benchmark -- --ignored --nocapture
```

## License

MIT License — see [LICENSE](LICENSE).
