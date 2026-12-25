# Training & Benchmarking Chess CommNet on Open Datasets

Chess CommNet integrates two open-source HuggingFace chess benchmarks directly inside the desktop app (**Bench & Train**) and exports ACT-Eval verified training pairs for Apple Silicon QLoRA fine-tuning.

## 1. Open Datasets & Benchmarks Integrated
- **`wieeii/ChessQA-Benchmark`** (*arXiv:2510.23948*):
  - **`semantic`**: Evaluates chess commentary understanding by matching board states + played moves (`A player makes the move: <uci>`) to the genuinely accurate human annotation among 4 options (`A/B/C/D`). We compare **Raw LLM** (raw FEN only) vs **Chess CommNet** (Stockfish + `PositionFactSheet` + verified causal summary).
  - **`short_tactics`**: Tests concrete tactical move finding on puzzle FENs against Stockfish ground truth.
- **`Lichess/chess-puzzles`**:
  - Evaluates ACT-Eval first-pass pass rate, **zero-hallucination rate**, **tactical motif recall** (`fork`, `pin`, `skewer`, `hangingPiece`, `discoveredAttack`, `backRankMate`, `sacrifice`, `mate*`), and generation latency across real tournament tactical puzzles.
- Related academic corpora referenced in our architecture:
  - **`ml-postech/concept-guided-chess-commentary`** (*NAACL 2025, arXiv:2410.20811v2*) — GameKnot + Stockfish concept probing.
  - **`Waterhorse/chess_data`** (*ChessGPT*) — historical game logs paired with instructional chess dialogues.

## 2. Exporting Verified SFT Training Data
Open Chess CommNet, click **`Bench & Train`**, and click **`Export Verified SFT Dataset`** (or run the headless integration test):
```bash
CARGO_HTTP_CAINFO="$SSL_CERT_FILE" CMAKE_POLICY_VERSION_MINIMUM=3.5 \
  cargo test --release -p chess-commentary run_live_chessqa_and_lichess_benchmark -- --ignored --nocapture
```
This analyzes open `Lichess/chess-puzzles` and `wieeii/ChessQA-Benchmark` positions with Stockfish and writes ACT-Eval-verified `messages` records across `800` / `1500` / `2200+` personas into `data/sft/train.jsonl` and `data/sft/valid.jsonl`.

## 3. Fine-Tuning with Apple Silicon MLX QLoRA (`16 GB` Mac)
```bash
uv run --with mlx-lm training/build_and_train.py \
  --data data/sft \
  --model mlx-community/Qwen3-4B-4bit \
  --iters 300 \
  --batch-size 2 \
  --fuse
```
After fusing, convert & quantize to GGUF (`models/chess-commnet-4b-ft-q4_k_m.gguf`) with `llama.cpp`, and Chess CommNet will automatically discover and run your fine-tuned model in-process on Metal GPU.
