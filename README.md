# mmrm-rs

Fit Gaussian longitudinal models by ML or REML, estimate linear contrasts, and run controlled multiple imputation with Rubin pooling. The Rust library accepts explicit fixed-effect designs. The CLI reads CSV and JSON.

## Reproduce the analyses

```sh
cargo build --release --locked --bin mmrm
target/release/mmrm fit cs reml 8,10,12,14 0,1 \
  --file data/Orthodont.csv --columns Subject,age,distance,1,age
target/release/mmrm fit un reml 8,10,12,14 0,1,0 observed \
  --file data/Orthodont.csv --columns Subject,age,distance,1,age,Sex=Male
target/release/mmrm ancova --file data/cms_hcris_fy2024_sth.csv \
  --columns rural,ln:discharges,ln:alos
python3 benchmarks/orthodont.py mi | target/release/mmrm mi cir 500 42 100 5
```

## Empirical results

[Orthodont](https://stat.ethz.ch/R-manual/R-devel/library/nlme/html/Orthodont.html) follows 27 children over four visits. CS estimates a common linear trend. The UN fit adds a sex indicator and uses observed information. These are observational growth estimates.

The [FY 2024 hospital extract](data/MANIFEST.md) contains 2,977 distinct provider codes. The outcome is the natural log of inpatient days per discharge. ANCOVA compares the supplied rural groups at equal log discharge volume. The coefficient is an association within this extract. The original selection filters could not be confirmed.

<!-- measurements -->

| Sample and model | Contrast | Estimate | SE | df |
|---|---|---:|---:|---:|
| Orthodont, CS REML | Age slope (mm/year) | 0.660185 | 0.061504 (KR) | 80.0000 |
| Orthodont, UN REML with sex | Age slope (mm/year) | 0.674651 | 0.071185 (KR) | 26.0000 |
| HCRIS, log stay on rural and log discharges | Rural 1 minus 0 (log days) | 0.030522 | 0.010194 (HC3) | n/a |

### Masked endpoint sensitivity analysis

The converter masks age 14 for every fifth child starting with the first. Age 8 is baseline. Each strategy uses seed 42, 100 burn-in iterations, thinning by 5 and 500 retained draws. Differences are male minus female in mm at common baseline. Variances are in mm².

| Strategy | Difference | Within | Between | Total | Rubin df |
|---|---:|---:|---:|---:|---:|
| MAR | 2.517558 | 0.645592 | 0.059092 | 0.704802 | 70703.41 |
| J2R | 2.155063 | 0.821795 | 0.070816 | 0.892753 | 78989.35 |
| CR | 2.303755 | 0.692429 | 0.037797 | 0.730301 | 185548.09 |
| CIR | 2.320954 | 0.695725 | 0.044101 | 0.739914 | 139904.79 |

### Same-host kernel timings

Apple M5 Max, 2026-12-31 UTC. The ratio is engine median divided by Rust median. Errors are absolute differences from Rust.

| Kernel | Engine | Median ms | Ratio | Checksum | Checksum error | Max cell error |
|---|---|---:|---:|---:|---:|---:|
| CS REML | Rust | 0.082041 | 1.00× | 9.6254844738343497 | 0.000e+00 | 0.000e+00 |
| CS REML | Clang | 0.096000 | 1.17× | 9.6254844738343497 | 0.000e+00 | 1.776e-14 |
| CS REML | NumPy | 0.595375 | 7.26× | 9.6254844738343497 | 0.000e+00 | 3.553e-14 |
| CS REML | SciPy | 1.696416 | 20.68× | 9.6254844738343479 | 1.776e-15 | 3.553e-14 |
| ANCOVA HC3 | Rust | 0.345917 | 1.00× | 0.014464798917651431 | 0.000e+00 | 0.000e+00 |
| ANCOVA HC3 | Clang | 0.465000 | 1.34× | 0.014464798917651431 | 0.000e+00 | 6.939e-18 |
| ANCOVA HC3 | NumPy | 1.184875 | 3.43× | 0.014464798917651431 | 0.000e+00 | 9.021e-17 |
| ANCOVA HC3 | statsmodels | 30.578000 | 88.40× | 0.014464798917646767 | 4.665e-15 | 1.505e-14 |

<!-- /measurements -->

The [measurement record](benchmarks/results.json) includes input hashes, host and compiler versions, raw nanoseconds and independent dense-fit errors. Rscript was absent from PATH on the recorded host. No SAS or R timings are claimed.

* **CS REML** fits 4,096 whole-child bootstrap samples (442,368 visit rows). Each fit returns intercept, slope and the two covariance eigenvalues. For balanced observations and a common linear time trend, the between-child and within-child projections give a closed-form REML fit. NumPy computes centered residuals. SciPy solves all response columns together by pivoted least squares.
* **ANCOVA HC3** fits 128 stratified hospital bootstrap samples (381,056 rows). Each fit returns the adjusted log difference and its HC3 variance. NumPy batches the centered regressions. Statsmodels fits each sample with OLS and HC3. These are resampled workloads drawn from the original cohorts.

Each engine runs single-threaded with two warmups and nine measured batches. Timers exclude process startup, parsing, resampling, transfer and checksums. Native code uses preallocated output, tiled replicate lanes and fused multiply-adds. Python timings include NumPy or library temporaries. Both native builds target the host CPU. The checksum is the arithmetic mean of all output cells. Verification compares every cell in every run with absolute tolerance 1e-10. Short timings vary by host load. The results do not measure iterative unstructured fitting, MI chain speed or end-to-end CLI latency.

## Input and inference

* `fit COV METHOD TIMES CONTRAST [OPTION]` accepts headerless `id,visit,y,x1,...,xp` on stdin. Use zero-based visit indices, increasing comma-separated scheduled times, and one contrast weight per design column. Include an intercept explicitly. Choose `ml` or `reml`.
* `--file PATH` reads CSV with quoting or a `.json` array of row arrays. With `--columns SPEC`, CSV needs a header and JSON needs an array of objects. List fields in the same positional order. For named longitudinal input, supply actual scheduled times in the visit field. Use `1` for an intercept, `name=level` for an indicator and `ln:name` for a natural log.
* Empty fields, JSON null, `NA`, `N/A`, `NaN`, `null` and `.` denote missing outcomes. The fitter sorts visits by subject, omits missing responses and reports their count. Duplicate visits, unknown times and missing predictors for observed outcomes are errors. Use JSON null or a quoted missing token in valid JSON.
* `ancova` takes complete `arm,baseline,endpoint` rows and returns the common-slope adjusted difference and HC3 variance. Arm codes are 0 and 1.
* `mi STRATEGY DRAWS SEED BURN THIN` takes wide `arm,baseline,event,y1,...,ym` rows. Event is the first zero-based visit under the reference assumption, or m for none. Arm 0 is reference. The CLI pools arm 1 minus arm 0 at the final visit with baseline adjustment.

### Covariance and estimation

| COV | Unconstrained parameters |
|---|---|
| un | Lower Cholesky triangle by row, log diagonal |
| toep | Log SD and tanh partial correlations via Durbin–Levinson |
| ar1 | Log SD and tanh lag-one correlation |
| arh1 | Visit-specific log SDs and one tanh lag-one correlation |
| cs | Log SD and logistic correlation in (−1/(m−1), 1) |
| sp | Log SD and log decay d, correlation exp(−exp(d) × time gap) |

Only spatial power uses elapsed time. The other structures use scheduled visit indices. Subjects share one covariance. The fitter uses a column-scaled SVD, profiles GLS in an orthonormal basis and aggregates cross-products by observed visit pattern. Fisher scoring uses analytic derivatives and step halving. Output includes numerical rank, retained singular-value ratio, pattern count, iterations and the score quadratic.

The rank threshold is the largest scaled singular value times machine epsilon times the larger design dimension. Aliased coefficients use the minimum-norm solution in scaled coordinates. Interpret only estimable contrasts. For a deficient design the REML determinant uses retained scaled principal coordinates. Compare REML likelihoods only under the same fixed design and basis.

### Contrasts and uncertainty

Use `mmrm-core` from `crates/mmrm-core`. A design row estimates an LS-mean. Subtract or average rows to specify a population contrast. For columns intercept, arm, centered baseline, visit indicator and arm × visit, the second-visit arm contrast is

```rust
use mmrm_core::{fit, Covariance, Estimate, Method, Result, Subject};

fn endpoint(subjects: &[Subject]) -> Result<Estimate> {
    let model = fit(subjects, &[4., 12.], Covariance::Un, Method::Reml)?;
    model.contrast(&[0., 1., 0., 0., 1.], true)
}
```

For Φ = (XᵀV⁻¹X)⁻¹ and v = cᵀΦc, scalar Satterthwaite df are 2v²/(gᵀWg), with gradient g and inverse information W. The default uses expected information. The `observed` option uses the negative profile Hessian at convergence. REML also returns the full [Kenward–Roger covariance adjustment](https://cran.r-project.org/web/packages/mmrm/vignettes/kenward.html), including mixed second derivatives in the stated parameterization. Scalar KR uses the same moment df. Library methods `joint_kr` and `joint_satterthwaite` return F and both df. These are small-sample approximations.

Alternative fit options return an additional variance. The printed model df apply only to model-based inference.

| Option | Calculation |
|---|---|
| `hc0`, `hc1`, `hc2`, `hc3` | Whitened GLS scores, respectively uncorrected, residual-df corrected, or divided in the meat by (1−h) or (1−h)² |
| `crv1`, `crv2`, `crv3` | Subject clusters with G/(G−1) × (N−1)/(N−rank), or residual adjustment by (I−Hgg) to powers −1/2 or −1 |
| `hac LAGS` | Within-subject Bartlett weights by scheduled index gap, reset at each subject |
| `bootstrap DRAWS SEED` | Resample whole subjects, refit and report the sample variance. A failed replicate aborts the run. |

Sandwich estimators condition on the fitted working covariance. HC and HAC depend on visit order after triangular whitening. CRV3 here uses unscaled cluster leverage adjustment.

### Controlled imputation

Each arm fits a multivariate normal regression on intercept and baseline with unstructured covariance. The MAR chain alternates inverse-Wishart and matrix-normal parameter draws with conditional outcome draws under the prior proportional to |Σ|⁻⁽ᵐ⁺¹⁾⁄². Only missing cells change. Sensitivity draws condition on all retained observations and stay separate from the chain.

Following [Carpenter, Roger and Kenward (2013)](https://doi.org/10.1080/10543406.2013.834911), `j2r` switches post-event means to reference. `cir` adds reference increments to the last pre-event arm mean. Both preserve the active pre-event covariance and use reference conditional slopes and residual covariance. `cr` uses the reference joint distribution for affected patients. `mar` keeps the patient's arm model. Rubin total variance is mean within-imputation variance plus (1 + 1/M) times the sample variance of M estimates. `pool_components` exposes both components. Zero between-imputation variance gives infinite large-sample df.

## Local verification and limits

Run `./scripts/verify.sh` with recent stable Rust, rustfmt, Clippy, Clang and Python 3.11+ with NumPy, SciPy and statsmodels. Set `PYTHON` to select the interpreter. It reruns the comparisons and checks the saved tables. Use `MMRM_RECORD=1 ./scripts/verify.sh` to refresh the JSON and tables on a measurement host. See the [ledger](docs/CODEBASE_LEDGER.md) for validation tolerances.

Singular covariance information, numerical boundaries or a failed line search can stop a fit. Large unstructured schedules and many distinct patterns are expensive. The imputer requires two arms, observed baselines, identifiable visit regressions and co-observed visit pairs. These checks cannot establish posterior propriety or chain mixing. Assess convergence and Monte Carlo error separately.

The implementation has no regulatory qualification or independent SAS, mmrm or rbmi validation. For ICH E9(R1) analyses, prespecify the population, intervention, endpoint, intercurrent-event strategy and summary measure. Validate the model and sensitivity assumptions against the analysis plan.

MIT for the software. See the [data manifest](data/MANIFEST.md) for source attribution.
