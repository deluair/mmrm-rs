# Codebase ledger

## Architecture verified 2026-12-31

| Path | Responsibility and invariants |
|---|---|
| `crates/mmrm-core/src/matrix.rs` | Row-major products and SPD solves from triangular factors. Rejects deficient pivots. |
| `cov.rs` | Six positive-definite covariance maps with hyperdual first and mixed second derivatives. Spatial power uses physical time. Other lags use scheduled indices. |
| `fit.rs` | Scale columns by maximum absolute value and use a thin SVD. Fit in the retained left singular vectors, center at OLS and cache augmented cross-products by visit pattern. The profile likelihood restores the full-rank determinant constant. Rank-deficient REML uses retained scaled coordinates. |
| `fit.rs` inference | Expected information drives Fisher scoring. Convergence requires a squared Fisher step below 1e-12 in at most 200 evaluations. Observed inference substitutes the analytic negative profile Hessian after convergence. Full KR requires REML. Contrast estimability uses projection onto the retained right singular space. |
| `robust.rs` | Scalar sandwich variances on block-Cholesky-whitened GLS. HC uses observation leverage, CRV uses subject blocks and Bartlett HAC resets by subject. The pairs bootstrap refits each subject resample. |
| `mi.rs` | Arm-wise Bartlett and matrix-normal draws, conditional Schur complements by event and missingness, endpoint ANCOVA, Rubin within and between components. Only missing cells change. |
| `batch.rs` | Allocation-free replicate tiles for balanced common-trend CS REML and two-group HC3 ANCOVA. Replicates are contiguous. CS outputs covariance eigenvalues, not diagonal and off-diagonal entries. |
| `crates/mmrm-cli/src/main.rs` | CSV from stdin or file, JSON arrays from file. Named longitudinal fields use scheduled times. Positional input uses indices. Missing responses are omitted before fitting. |
| `data/` | [Manifest](../data/MANIFEST.md) records both input hashes, dimensions and limitations. The earlier Orthodont path moved here without changing the CSV. |
| `benchmarks/` | Python assembles in-memory resamples and validates every result. Rust and C read identical float64 buffers, time only kernels and return every output. [Results](../benchmarks/results.json) are refreshed with `MMRM_RECORD=1 ./scripts/verify.sh`. |

## Findings and local receipts, 2026-12-31

- **Resolved**. The old timing covered generated binary fractions and different C and Rust loop structures. Both implementations now tile 512 CS or 128 ANCOVA replicates and fuse four visits on the common path. Both target the native CPU. Nine measured batches follow two warmups. Real cohort sizes and resampling counts are separate in the README.
- **Resolved**. The previous normal-equation solve failed for aliased predictors. A duplicated Orthodont age column retains rank two with an intercept. The sum of the duplicate slopes agrees with the original slope within 1e-10. A contrast selecting only one duplicate is rejected. A duplicate visit is also rejected.
- **Resolved**. Joint Satterthwaite now rejects undefined component expectations at df ≤ 2. MI rejects an unidentified arm-by-visit baseline slope or a never co-observed covariance pair. Centering uses the same baseline origin in both arms.
- **VERIFIED**. The release suite passed all eight existing tests, including CS slope df, joint hypotheses, conditional draw moments, observed-cell preservation, seeded replay and Rubin pooling. Reversed JSON objects with null, JSON arrays and CSV with NaN gave identical fits after omitting one real measurement. Two 50-draw CS subject bootstraps with seed 17 agreed.
- **VERIFIED**. SciPy independently optimizes 12 masked Orthodont fits. Absolute tolerances are 2e-6 for the objective and 3e-4 for covariance parameters. At Rust parameters, dense log likelihood and fixed effects agree within 1e-10. Scalar df and KR variance use 2e-6 relative tolerance for finite-difference derivatives and a Richardson-extrapolated observed Hessian. These are separate from timed kernel parity.
- **VERIFIED**. Statsmodels and independent matrix calculations validate HC0–HC3, CRV1–CRV3 and lag-two HAC on the masked UN REML design within 1e-10 absolute error. Each timed output cell and checksum passes the same absolute bound. The recorded host lacked Rscript. No hosted CI is used.

## Open limitations, 2026-12-31

- **High for clinical use**. No external qualification against SAS, R mmrm or rbmi. Joint-test checks are internal. MI identification checks do not prove posterior propriety. Validate against the intended analysis plan.
- **Medium for interpretation**. The CMS extraction filters and archive revision could not be confirmed. Interpret adjusted comparisons within the supplied reports only.
- **Medium for performance claims**. Timings cover two specialized batch kernels. Iterative fitting, many-pattern workloads and end-to-end MI remain untimed. NumPy speedups in the recorded run fell below 10×. Small native time differences are load-sensitive.
