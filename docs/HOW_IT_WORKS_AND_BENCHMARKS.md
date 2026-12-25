# Chess CommNet: How It Works, What We Benchmark, & What We Are Trying to Achieve

If you ask ChatGPT or any local AI model *"What is the best move in this chess position?"* while only giving it a board string (`FEN`), **it scores 0% (`0/30`) on tactical puzzles** and regularly hallucinates illegal moves or pieces on empty squares. On the flip side, if you ask **Stockfish** (the world's strongest chess engine), it calculates the exact winning move in milliseconds — but it cannot write a single sentence explaining *why* in plain English.

**Chess CommNet** solves both halves locally on your M4 Mac by splitting **truth** from **storytelling**.

---

## 1. The Big Idea: Separating Chess Truth from Human Prose

Instead of hoping a language model magically learns to calculate tactics from raw text, Chess CommNet runs a **two-stage neuro-symbolic pipeline** inside a single native Rust/Metal app:

1. **Symbolic Side (100% Exact Math — Zero Guessing):** Stockfish 19 + `shakmaty` (a deterministic Rust chess rules engine) compute the best moves, exact captures, checks, castling status, multi-ply tactical follow-ups, and an exact piece map for every relevant square.
2. **Neural Side (Fine-Tuned Language Models):** Our fine-tuned local Qwen3 models (`4B-FT` and `8B-FT`) take that verified cheat sheet and rewrite it into natural coaching prose tailored to your skill level (800 / 1500 / 2200+).
3. **The Gatekeeper (`ACT-Eval`):** Before a single word reaches your screen, a strict deterministic verifier checks every move, capture, square, and winning-side claim in the model's output. If the LLM makes something up, it either gets fixed automatically in one retry or falls back to the 100%-verified draft.

```mermaid
flowchart LR
    A["Board Position (FEN)"] --> B["Stockfish 19 + shakmaty (Rust Rules & Engine)"]
    B --> C["PositionFactSheet (PV Lines, Multi-Ply Motifs, Piece Map)"]
    C --> D["Verified Causal Draft (100% Grounded Facts)"]
    D --> E["Local Qwen3 FT Model (Fact-Locked Polish on M4 GPU)"]
    E --> F["ACT-Eval Gatekeeper (Checks Moves, Squares, Tactics, Advantage)"]
    F -->|"Passes Check (8B-FT: 96.7% 1st Pass)"| G["Coaching UI (Zero-Hallucination Commentary)"]
    F -->|"Caught Error"| H["1-Turn Repair / Grounded Fallback"]
    H --> G
```

---

## 2. What Happens When You Click a Move (Step-by-Step)

When you step through a game or analyze a position in Chess CommNet, here is the exact sequence running under the hood:

```mermaid
sequenceDiagram
    actor User as Player (You)
    participant App as Chess CommNet App
    participant SF as Stockfish 19 Engine
    participant Core as shakmaty + Concept Extractor
    participant LLM as Local Qwen3 FT (Metal GPU)
    participant Eval as ACT-Eval Verifier

    User->>App: Clicks or plays a move
    App->>SF: Compute best PV lines & eval before/after move
    SF-->>App: Multi-PV lines & centipawn/mate scores
    App->>Core: Build PositionFactSheet + 4-ply PV motifs + Allowed Square Piece Map
    Core-->>App: 100%-verified Causal Draft (factual blueprint)
    App->>LLM: Polish draft into natural coaching prose (Fact-Lock rules)
    LLM-->>Eval: Candidate commentary
    alt 1st-Pass Verified (clean on first try)
        Eval-->>App: Verified -> Display prose
    else Hallucinated square, move, or side
        Eval-->>LLM: Exact board corrections (1-turn repair)
        LLM-->>Eval: Revised prose
        Eval-->>App: Pass -> Repaired (or safe Grounded Fallback)
    end
```

### Real Example from Our Latest Run (`Lichess Puzzle 0017R` — `13. Bxc4`)

Notice how **Chess CommNet** combines tactical depth (spotting the Queen fork two plies *after* `13. Bxc4`) with natural phrasing — without inventing a single wrong square:

> **1. Deterministic Blueprint (`Verified Causal Draft`):**  
> *"Bxc4 is a sharp bishop sacrifice on c4, capturing Black's knight on c4 to rip open lines against Black's uncastled king on e8. This continues by setting up Qa4+, forking Black's king on e8 and knight on c4. Even after Black's best continuation 13... Nxc4 14. Qa4+ Qd7, White holds a decisive advantage."*

> **2. `ChessCommNet-Qwen3-8B-FT` Final Output (`Verified` on 1st pass in `7,054 ms`):**  
> *"13. Bxc4 is a bold bishop sacrifice, capturing Black's knight on c4 and opening up vital lines against the uncastled king on e8. The move sets up Qa4+, attacking both the king and the knight, creating a fork that leaves Black with few good options. Even after 13... Nxc4, White's queen delivers a decisive advantage with Qa4+."*

---

## 3. Plain-English Glossary

| Term | What It Actually Means |
| :--- | :--- |
| **`FEN`** | A compact text code describing where every piece sits on the board, whose turn it is, castling rights, and move number. LLMs are notoriously bad at reading it visually. |
| **`PositionFactSheet`** | Our structured Rust breakdown of a move: Stockfish's best lines (`PV1`/`PV2`), captures, checks, king safety, and tactical motifs over the next 4 plies. |
| **`Fact-Locked Polish`** | Giving the LLM a verified draft plus strict allow-lists of moves, squares, and exact square contents (`Pieces on allowed squares`), asking it *only* to improve the writing style. |
| **`ACT-Eval`** | Our deterministic chess fact-checker (`verifier.rs`). It checks that every piece, square, SAN move, capture target, and evaluation polarity in the text is true on the real board. |
| **`QLoRA` / `GGUF`** | `QLoRA` lets us fine-tune 4B/8B models efficiently inside 16 GB unified memory on Apple Silicon; `GGUF` (`Q4_K_M`) is the compact 4-bit format loaded natively on Metal GPU. |
| **Zero-Leakage Split** | Before training, we verified **0 FEN overlap** between all training examples and our locked `n = 30` test set so the models never memorize test answers. |

---

## 4. The 3 Benchmarks We Use & What Each One Tests

Every score we report runs on a **locked `n = 30` unseen evaluation split** pulled from public open datasets:

```mermaid
flowchart TD
    B1["Benchmark 1: ChessQA Short Tactics (n=30)"] --> Q1["Can raw LLMs find tactical moves without Stockfish?"]
    B2["Benchmark 2: ChessQA Semantic MC (n=30)"] --> Q2["Does our system understand why a GM commentary fits a move?"]
    B3["Benchmark 3: Lichess Puzzles + ACT-Eval (n=30)"] --> Q3["Zero lies? Works on 1st try? Spots tactical motifs? Fast on Mac?"]

    Q1 --> M1["Engine Grounded: 100% vs Raw LLM: 0%"]
    Q2 --> M2["Raw Accuracy vs Grounded Accuracy (+Audit + Debiasing)"]
    Q3 --> M3["Zero-Hallucination % | 1st-Pass % | Motif Recall % | Latency ms"]
```

### Benchmark 1 — `ChessQA Short Tactics` (`wieeii/ChessQA-Benchmark`)
- **What it asks:** Given a board position (`FEN`), output the single best tactical move in UCI notation (e.g., `d1a4`).
- **Why we run it:** To prove whether our neuro-symbolic split is actually necessary.
- **Result:** Every raw LLM we tested (`Qwen3-4B`, `Qwen3-8B`, `4B-FT`, `8B-FT`) scored **`0.0% (0/30)`**, whereas Stockfish grounding scores **`100.0% (30/30)`**. You simply cannot skip the chess engine.

### Benchmark 2 — `ChessQA Semantic` (`wieeii/ChessQA-Benchmark`)
- **What it asks:** A **4-option multiple-choice test** (random guessing = `25%`). Given a position and move, pick the authentic human/grandmaster commentary out of 3 tricky distractors (wrong move number, fake piece locations, flipped winning side, wrong tactical phase).
- **We measure two numbers:**
  - **Raw LLM Accuracy:** How well the language model alone recognizes real chess concepts (`Qwen3-4B` Base: `26.7%`, `Qwen3-8B` Base: `40.0%`, our `8B-FT` fine-tune: **`50.0%`** pre-Sprint / `46.7%` greedy).
  - **Grounded Accuracy:** Full Chess CommNet pipeline — Stockfish `PositionFactSheet` + deterministic board contradictions on options + positional features + 2-pass cyclic A/B/C/D order debiasing (`4B-FT`: **`70.0%`**, `8B-FT`: **`73.3%`**).

### Benchmark 3 — `Lichess Puzzles + ACT-Eval` (`Lichess/chess-puzzles`)
- **What it tests:** End-to-end real-world coaching on 30 real tactical puzzles across **four practical metrics**:
  1. **Zero-Hallucination Rate:** % of final commentaries shown to the user that pass all ACT-Eval factual checks (**target: always `100.0%`**).
  2. **1st-Pass Verified Rate:** % of moves where the LLM's natural prose passes ACT-Eval *on the very first attempt* without needing a slow repair pass or falling back to deterministic templates (**higher = better prose AND much lower latency**).
  3. **Motif Recall (`n = 14` tagged tactical puzzles):** When Lichess labels a puzzle as a `fork`, `pin`, `skewer`, `mate`, `backRankMate`, `discoveredAttack`, `hangingPiece`, or `sacrifice`, did our explanation actually identify that motif? (Before Sprint #2+#3, scanning only ply 1 missed multi-ply setups -> `78.6%` `11/14`; scanning 4 PV plies lifted this to **`92.9%–100.0%`**!).
  4. **Mean Commentary Latency (ms):** Average wall-clock time per puzzle on your M4 Mac (`4B-FT`: **`2,781 ms`**, `8B-FT`: **`5,032 ms`**).

---

## 5. How Far We've Come (Charts & Observed Scoreboard)

Here is how **Grounded vs. Raw Semantic accuracy** climbed across model sizes and our neuro-symbolic Sprint #2+#3 upgrades:

```mermaid
xychart-beta
    title "ChessQA Semantic Accuracy (n=30, Random Guess = 25%)"
    x-axis ["4B Raw", "4B Base Grnd", "4B-FT +S23 Grnd", "8B Raw", "8B Base Grnd", "8B-FT +S23 Grnd"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [26.7, 50.0, 70.0, 40.0, 70.0, 73.3]
```

And here is the exact jump on **`ChessCommNet-Qwen3-8B-FT`** from before Sprint #2+#3 vs. after adding multi-ply PV motifs, the allowed-square piece map, stronger Semantic board audits, and 2-pass cyclic debiasing — **all with zero extra model training**:

```mermaid
xychart-beta
    title "Qwen3-8B-FT: Before vs After Sprint #2+#3 (%)"
    x-axis ["Semantic Grnd", "1st-Pass Verified", "Motif Recall", "Zero-Halluc"]
    y-axis "Score (%)" 0 --> 100
    bar [63.3, 66.7, 78.6, 100.0]
    bar [73.3, 96.7, 92.9, 100.0]
```

### Complete Observed Benchmark Table (`n = 30` Unseen Split, Stockfish 19)

| Model / Stage | Semantic (Grounded) | Semantic (Raw) | Tactics (Engine / Raw) | Zero-Halluc | 1st-Pass Verified | Motif Recall | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` (Base) | 50.0% (`15/30`) | 26.7% (`8/30`) | 100% / 0% | 100.0% (`30/30`) | 93.3% (`28/30`) | 78.6% (`11/14`) | **2,436 ms** |
| `ChessCommNet-Qwen3-4B-FT` (v1 SFT) | 50.0% (`15/30`) | 20.0% (`6/30`) | 100% / 0% | 100.0% (`30/30`) | **100.0%** (`30/30`) | 78.6% (`11/14`) | 2,926 ms |
| **`ChessCommNet-Qwen3-4B-FT` (+ Sprint #2+#3)** | **70.0%** (`21/30`) | 23.3% (`7/30`) | 100% / 0% | 100.0% (`30/30`) | 90.0% (`27/30`) | **100.0%** (`14/14`) | **2,781 ms** |
| `Qwen3-8B` (Base) | 70.0% (`21/30`) | 40.0% (`12/30`) | 100% / 0% | 100.0% (`30/30`) | 86.7% (`26/30`) | 78.6% (`11/14`) | 4,110 ms |
| `ChessCommNet-Qwen3-8B-FT` (v2 SFT)* | 63.3% (`19/30`) | **50.0%** (`15/30`) | 100% / 0% | 100.0% (`30/30`) | 66.7% (`20/30`) | 78.6% (`11/14`) | 6,814 ms |
| **`ChessCommNet-Qwen3-8B-FT` (+ Sprint #2+#3)** | **73.3%** (`22/30`) | 46.7% (`14/30`) | 100% / 0% | 100.0% (`30/30`) | **96.7%** (`29/30`) | 92.9% (`13/14`) | 5,032 ms |

*\*Note: `8B-FT` v2 baseline was evaluated under the tightened v2 ACT-Eval verifier right before the Black `N...` notation fix and before adding the `Pieces on allowed squares` prompt cheat sheet.*

### Why We Keep Both Models on Hugging Face
- **[`tirab/chess-commnet-qwen3-4b-ft`](https://huggingface.co/tirab/chess-commnet-qwen3-4b-ft) (`2.3 GiB`) — Fast Daily Coach:** Runs in **~2.8s** per move, hits **100% Motif Recall** and **70.0% Grounded Semantic** — great for clicking quickly through full games.
- **[`tirab/chess-commnet-qwen3-8b-ft`](https://huggingface.co/tirab/chess-commnet-qwen3-8b-ft) (`4.7 GiB`) — Deep Semantic & Prose Model:** Achieves the highest **Grounded (`73.3%`)** and **Raw (`46.7–50.0%`)** Semantic understanding plus **`96.7%`** first-pass prose verification (~5.0s per move) — ideal for deep move analysis and "Ask Coach" Q&A.

---

## 6. What We Are Trying to Achieve (Goals & Next Roadmap)

We have already eliminated board hallucinations (`100%`), cracked multi-ply tactical motif spotting (`92.9–100%`), and lifted 1st-pass polish verification to `96.7%` on `8B-FT`. Our remaining gap is **deeper strategic comprehension on hard Q&A** (pushing Grounded Semantic from `73.3%` past `80–85%`), **faster M4 inference**, and **a larger evaluation sample (`n = 120+`)** so small percentage swings are rock-solid.

| Metric | Current Best Observed | Target Goal | Current Status |
| :--- | :--- | :--- | :--- |
| **Zero-Hallucination Safety** | **100.0%** (`30/30` on all models) | **100.0%** | **Achieved & Locked** |
| **Short Tactics (Grounded)** | **100.0%** (`30/30` via Stockfish 19) | **100.0%** | **Achieved** |
| **Lichess Motif Recall** | **100.0%** (`14/14` on 4B-FT) / **92.9%** (`8B-FT`) | **95–100%** | **Achieved** |
| **1st-Pass Verified Prose** | **96.7%** (`29/30` on `8B-FT`), **90.0%** (`4B-FT`) | **>= 95%** on both | **Nearly Done** (`4B-FT` check next) |
| **ChessQA Grounded Semantic** | **73.3%** (`22/30` on `8B-FT`) | **80–85%+** | **Active Focus** |
| **Mean Latency (M4 Mac)** | **2.78s** (`4B-FT`) / **5.03s** (`8B-FT`) | **< 2.0s / < 3.5s** | **Optimization Next** |
| **Eval Split Size** | `n = 30` unseen per suite | **`n = 120+`** stratified | **Planned Next** |

```mermaid
flowchart LR
    P1["Stage 1 (Done): Rust/Metal App + Stockfish 19 + ACT-Eval + 4B/8B QLoRA"] --> P2["Stage 2 (Done): Multi-Ply PV Motifs + Piece Map + Semantic Audits + Debiasing"]
    P2 --> P3["Stage 3 (Next): Selective Thinking Q&A + KV-Cache Speedup + ACT-Eval DPO + n=120 Eval"]
```

### Highest-Value Next Steps
1. **Selective `<think>` Mode on Q&A Only:** Keep fast `/no_think` for click-by-click move commentary, but allow Qwen3 `192–256` tokens of scratchpad reasoning on hard **ChessQA Semantic** and **Ask Coach** questions.
2. **System-Prompt KV Cache Reuse + Flash Attention (`local_llm.rs`):** Stop re-evaluating the static system rules on every move to drop `4B-FT` under `~2s` and `8B-FT` under `~3.5s`.
3. **ACT-Eval Self-Play (`DPO / ORPO`) for `8B-FT-v3`:** Automatically generate `(ACT-Eval PASS, ACT-Eval FAIL)` pairs on ~1,000 positions and train preference alignment starting from `8B-FT`'s `iter 250` checkpoint so `8B-FT` learns zero-hallucination habits natively in its weights.
4. **Expand Test Suite to `n = 120`:** Evaluate across all 4 ChessQA difficulty tiers (`easy_random`, `keyword`, `embedding`, `piece_stage`) plus blind prose A/B scoring so every `1%` improvement is statistically meaningful.
