#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) -print | grep -q .; then
    echo 'Hosted CI is disabled' >&2
    exit 1
fi
cargo fmt --all -- --check
cargo test --release
cargo build --release --bins
clang -O3 -std=c11 -D_POSIX_C_SOURCE=200809L benchmarks/reference.c -o target/release/reference
python3 benchmarks/check.py
