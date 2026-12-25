# NVIDIA CUDA image for building & running the headless ChessCommNet CLI
# (Stockfish + PositionFactSheet + ACT-Eval + GM corpus verifier) on Ubuntu.
#
# Build:
#   docker build -t chess-commnet-cuda .
# Run:
#   docker run --rm --gpus all -v "$(pwd)/models:/app/models" chess-commnet-cuda --help
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/root/.cargo \
    RUSTUP_HOME=/root/.rustup \
    PATH=/root/.cargo/bin:${PATH} \
    CMAKE_POLICY_VERSION_MINIMUM=3.5

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    clang \
    cmake \
    curl \
    git \
    libclang-dev \
    libssl-dev \
    pkg-config \
    stockfish \
    && rm -rf /var/lib/apt/lists/*

# Install Rust toolchain (edition 2024 requires Rust 1.85+)
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain stable --profile minimal

WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# Build headless CLI with CUDA acceleration for llama-cpp-2
RUN cargo build --release --bin chess-cli --features cuda

ENTRYPOINT ["/app/target/release/chess-cli"]
CMD ["--help"]
