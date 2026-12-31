use crate::*;
use nalgebra::{DMatrix, DVector};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Sandwich {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1,
    Crv2,
    Crv3,
    Hac(usize),
}

/// Scalar sandwich variance at the fitted working covariance. Each subject
/// forms one cluster. HAC uses scheduled visit indices and resets by subject.
pub fn robust_contrast(
    data: &[Subject],
    times: &[f64],
    cov: Covariance,
    method: Method,
    c: &[f64],
    kind: Sandwich,
) -> Result<(Fit, f64)> {
    let f = fit(data, times, cov, method)?;
    f.estimable(c)?;
    let m = times.len();
    let p = c.len();
    let v = M(m, m, f.covariance.clone());
    let phi = DMatrix::from_row_slice(p, p, f.coefficient_covariance());
    let direction = &phi * DVector::from_column_slice(c);
    let beta = DVector::from_column_slice(&f.beta);
    let mut variance = 0.;
    let mut factors = std::collections::BTreeMap::new();
    for s in data {
        let n = s.y.len();
        let l = match factors.entry(&s.visits) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(v.sub(&s.visits, &s.visits).chol()?.lower_inv())
            }
        };
        let white = DMatrix::from_row_slice(n, n, &l.2);
        let design = DMatrix::from_row_slice(n, p, &s.x);
        let residual = &white * (DVector::from_column_slice(&s.y) - &design * &beta);
        let x = white * design;
        let weights = &x * &direction;
        match kind {
            Sandwich::Crv1 => variance += weights.dot(&residual).powi(2),
            Sandwich::Crv2 | Sandwich::Crv3 => {
                let a = DMatrix::identity(n, n) - &x * &phi * x.transpose();
                let eig = a.symmetric_eigen();
                let mut adjusted = eig.eigenvectors.tr_mul(&residual);
                for (r, &d) in adjusted.iter_mut().zip(eig.eigenvalues.iter()) {
                    if d <= 1e-12 {
                        return Err("singular cluster leverage");
                    }
                    *r /= if kind == Sandwich::Crv2 { d.sqrt() } else { d };
                }
                variance += weights.dot(&(eig.eigenvectors * adjusted)).powi(2);
            }
            Sandwich::Hac(lags) => {
                let scores = residual.component_mul(&weights);
                for i in 0..n {
                    variance += scores[i].powi(2);
                    for j in (0..i).rev() {
                        let gap = s.visits[i] - s.visits[j];
                        if gap > lags {
                            break;
                        }
                        variance +=
                            2. * scores[i] * scores[j] * (1. - gap as f64 / (lags as f64 + 1.));
                    }
                }
            }
            _ => {
                for i in 0..n {
                    let mut t = (weights[i] * residual[i]).powi(2);
                    if matches!(kind, Sandwich::Hc2 | Sandwich::Hc3) {
                        let row = x.row(i);
                        let d = 1. - (row * &phi * row.transpose())[(0, 0)];
                        if d <= 1e-12 {
                            return Err("unit leverage");
                        }
                        t /= if kind == Sandwich::Hc2 { d } else { d * d };
                    }
                    variance += t;
                }
            }
        }
    }
    let n = f.observations as f64;
    let g = data.len() as f64;
    let df = n - f.rank as f64;
    variance *= match kind {
        Sandwich::Crv1 => g / (g - 1.) * (n - 1.) / df,
        Sandwich::Hc1 => n / df,
        _ => 1.,
    };
    if !variance.is_finite() || variance < 0. {
        return Err("invalid sandwich variance");
    }
    Ok((f, variance))
}

/// Pairs bootstrap of independent subjects. A failed replicate aborts the run.
pub fn bootstrap(
    data: &[Subject],
    times: &[f64],
    cov: Covariance,
    method: Method,
    c: &[f64],
    draws: usize,
    seed: u64,
) -> Result<Vec<f64>> {
    if draws < 2 || data.len() < 2 {
        return Err("insufficient bootstrap draws or subjects");
    }
    let mut rng = crate::mi::Rng(seed);
    let mut sample = data.to_vec();
    (0..draws)
        .map(|_| {
            for s in &mut sample {
                s.clone_from(&data[(rng.uniform() * data.len() as f64) as usize]);
            }
            let f = fit(&sample, times, cov, method)?;
            f.estimable(c)?;
            Ok(dot(c, &f.beta))
        })
        .collect()
}
