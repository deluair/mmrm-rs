# Codebase ledger

| Path | Responsibility and invariants |
|---|---|
| `crates/mmrm-core/src/matrix.rs` | Row-major products and SPD solves from triangular factors. Rejects deficient pivots. |
| `cov.rs` | Six covariance maps, first and mixed second derivatives. Only increasing finite schedules are accepted. |
| `fit.rs` | Center outcomes at OLS, accumulate per-pattern augmented design cross-products, profile GLS, restore the offset. Expected REML information uses tr(PDᵢPDⱼ)/2. Convergence requires squared Fisher step below 10⁻¹² within 200 iterations. |
| `fit.rs` inference | For Z = BX, Dᵢ = ∂V/∂θᵢ, store ZᵀDᵢZ. Contract Q = ZᵀDᵢBDⱼZ and R = ZᵀDᵢⱼZ against W before expanding to coefficient space. KR requires REML. |
| `mi.rs` | Arm-wise Bartlett and matrix-normal draws, conditional Schur complements by missingness and event pattern, endpoint ANCOVA and Rubin pooling. Only missing cells are updated. |
| `crates/mmrm-cli/src/main.rs` | Headerless stdin adapters for longitudinal designs and wide MI. |
| `benchmarks/` | Observations from [nlme via Rdatasets](https://vincentarelbundock.github.io/Rdatasets/csv/nlme/Orthodont.csv), example converter, independent SciPy optimizer, Rust and C timers and raw results. |

## Local receipts

`scripts/verify.sh` passed on the host recorded in [results.json](../benchmarks/results.json). No hosted workflows are required or permitted.

- Eight release tests passed. They cover covariance domains, defective input, balanced CS slope df of 80, joint contrasts, transform shapes, reference moments, 50,000 conditional draws, 500 retained draws per strategy with replay, and Rubin components.
- For six structures under ML and REML, Python omits records with zero-based index 3 modulo 17. Dense SciPy BFGS and Rust agree within 2 × 10⁻⁶ absolute objective and 3 × 10⁻⁴ absolute parameter tolerances. The independent score quadratic must be below 10⁻⁹.
- Dense GLS and finite differences check scalar df, variance and full REML KR variance within 2 × 10⁻⁶ relative error. Joint tests have internal checks only.
- All 33 timed kernel invocations must give one identical squared norm. Timers exclude copying and reduction. Raw nanoseconds, compiler versions, medians and speed ratios are stored with the measurement.
- The statistical checks use observed longitudinal data and deliberate masking. No clinical efficacy conclusion follows from these checks.
