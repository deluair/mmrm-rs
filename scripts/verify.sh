#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RUSTFLAGS="-C target-cpu=native"
case "$(uname -m)" in
    arm64|aarch64) arch="-mcpu=native" ;;
    *) arch="-march=native" ;;
esac
export CLANG_FLAGS="-O3 $arch -std=c11"
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) -print)" ]]; then
    echo 'Hosted CI is disabled' >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.events\.jsonl|\.last\.md|.*\.(DONE|log|dta)|target/.*|__pycache__/.*)$'; then
    echo 'Tracked runner or temporary files' >&2
    exit 1
fi
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON=/tmp/sota-venv/bin/python
    [[ -x "$PYTHON" ]] || PYTHON=python3
fi
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --release
cargo build --locked --release --bins
clang -O3 "$arch" -std=c11 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L benchmarks/reference.c -o target/release/reference -lm
"$PYTHON" -W error benchmarks/check.py
git diff --check
git diff --cached --check
