# mmrm-rs

Dependency-free Rust for Gaussian repeated-measures models and reference-based multiple imputation. The library accepts explicit fixed-effect designs, incomplete visit schedules and linear hypotheses. The CLI reads headerless CSV on standard input.

## Run

```sh
cargo build --release
python3 benchmarks/orthodont.py fit | target/release/mmrm fit un reml 8,10,12,14 0,1,0
python3 benchmarks/orthodont.py mi | target/release/mmrm mi cir 500 42 100 5
```

The first command estimates the age slope in the [Potthoff–Roy Orthodont measurements](https://vincentarelbundock.github.io/Rdatasets/doc/nlme/Orthodont.html) from nlme via Rdatasets. It gives 0.674651 mm/year, KR variance 0.005113 and 26 denominator df. The second uses age 8 as baseline and masks every fifth subject's final outcome. The groups represent sex in this observational example. The difference has no treatment interpretation.

* `fit COV METHOD TIMES CONTRAST` reads `id,visit,y,x1,...,xp`. Include the intercept explicitly. Omit missing visits. Use increasing zero-based indices per ID, comma-separated scheduled times and a contrast of width p. Choose `ml` or `reml`. Output includes the unadjusted variance and, with REML, the KR variance.
* `mi STRATEGY DRAWS SEED BURN THIN` reads one `arm,baseline,event,y1,...,ym` row per person. Arm 0 is reference and 1 is active. Use `NA` for missing outcomes. Event is the first zero-based visit subject to the reference assumption, or m for none. Choose `mar`, `j2r`, `cr` or `cir`. The CLI pools active minus reference at the last visit using common-slope baseline ANCOVA. Both formats use plain fields without quoting.

## Library

Add `mmrm-core` as a path dependency from `crates/mmrm-core`. Matrices are row-major. With fixed columns for intercept, treatment, centered baseline, visit indicator and treatment × visit, the adjusted difference at the second visit is:

```rust
use mmrm_core::{fit, Covariance, Estimate, Method, Result, Subject};

fn endpoint(subjects: &[Subject]) -> Result<Estimate> {
    let model = fit(subjects, &[4., 12.], Covariance::Un, Method::Reml)?;
    model.contrast(&[0., 1., 0., 0., 1.], true)
}
```

Pass a design row at the desired covariate values for an LS-mean, or average rows over a prespecified population. Use `false` for Satterthwaite inference. `joint_kr` and `joint_satterthwaite` take stacked rows and return F, numerator df and denominator df. `impute` streams subject-major completed data into an analysis callback. `pool` combines its scalar estimates.

## Statistical conventions

For stacked observed records, let B = V⁻¹, Φ = (XᵀBX)⁻¹ and P = B − BXΦXᵀB. The profiled ML deviance is log|V| + yᵀPy + N log(2π). REML adds log|XᵀBX| − p log(2π). Fisher scoring uses step halving, analytic scores and expected information. Subjects sharing observed visits reuse cross-products and Cholesky factors.

| CLI | Unconstrained parameters in order |
|---|---|
| un | Lower triangle of L by row, log diagonal, V = LLᵀ |
| toep | Log SD and tanh-transformed partial correlations via Durbin–Levinson |
| ar1 | Log SD and tanh-transformed lag-one correlation |
| arh1 | One log SD per visit and a common AR(1) correlation |
| cs | Log SD and logistic correlation mapped into (−1/(m−1), 1) |
| sp | Log SD and log decay d, correlation exp(−exp(d) × absolute time difference) |

Only spatial power uses physical time gaps. Structured models enforce their covariance constraints before Cholesky factorization. Unstructured models optimize the factor directly.

For variance v = cᵀΦc and gradient g, scalar df = 2v²/(gᵀWg), where W is inverse expected information. Full [Kenward–Roger](https://cran.r-project.org/web/packages/mmrm/vignettes/kenward.html) uses the same scalar df with adjusted covariance Φ + 2Φ Σᵢⱼ Wᵢⱼ(Qᵢⱼ − PᵢΦPⱼ − Rᵢⱼ/4) Φ. Hyperdual arithmetic retains the second derivatives in R. Joint KR uses both trace moments and F scaling. Joint Satterthwaite uses the Fai–Cornelius eigenvector decomposition. These are small-sample approximations. Parameterization and choice of information affect comparisons with other software.

### Controlled imputation

Each arm has a multivariate normal regression on intercept and baseline with visit-specific coefficients and unstructured covariance. MAR data augmentation alternates inverse-Wishart and matrix-normal parameter draws with conditional outcome draws under the prior proportional to |Σ|⁻⁽ᵐ⁺¹⁾⁄². Sensitivity draws stay separate from the MAR chain.

Following [Carpenter, Roger and Kenward (2013)](https://doi.org/10.1080/10543406.2013.834911), J2R switches the post-event mean to reference. CIR preserves the last pre-event mean difference and adds reference increments. Both retain the active pre-event covariance and use reference conditional slopes and residual covariance. CR uses the reference joint distribution throughout for affected patients. Sampling conditions on all observed values, including retained post-event observations. Rubin total variance is Ū + (1 + 1/M)B between and within imputations, where B is the sample variance of estimates. Pooling uses large-sample Rubin df.

## Measurement

[Recorded samples and versions](benchmarks/results.json) on Apple M4, two warmups then 11 in-process measurements per implementation. Each run applies μ + Lz to 512 blocks of 512 eight-coordinate draws. Fixed binary fractions make the sum of squares exactly comparable across operation orders. All three returned **3140483.1070608646**.

| Implementation | Median ms | Time / Rust |
|---|---:|---:|
| Rust release | 0.575 | 1.00× |
| Clang -O3 | 1.009 | 1.76× |
| NumPy matmul + broadcast | 2.118 | 3.69× |

This measures only the allocation-free triangular transform. It excludes process startup, input preparation, random generation, factorization and analysis. Rust uses a four-draw unrolled path for eight coordinates. C uses scalar source loops with compiler vectorization. NumPy uses batched dense multiplication. End-to-end fit and MI speedups remain unmeasured.

## Verification and limits

Run `scripts/verify.sh` locally with recent stable Rust, rustfmt, Clang, Python 3, NumPy and SciPy. It regenerates the JSON. See the [codebase ledger](docs/CODEBASE_LEDGER.md) for checks and tolerances.

The fitter assumes independent subjects, one common covariance and a full-rank design. Large panels or many distinct missingness patterns can be expensive. Singular information, numerical boundaries or failed convergence can return errors. The Bayesian imputer assumes two arms and an observed baseline. Check posterior propriety, mixing and Monte Carlo error independently. The seed controls a SplitMix64 stream with Box–Muller normals.

This release has no independent SAS or regulatory qualification. For ICH E9(R1) use, prespecify the population, intervention, outcome, intercurrent-event handling and summary measure. Justify the missing-data assumptions and validate the implementation against the study analysis plan before clinical use.

MIT for the software. The included measurements are attributed above.
