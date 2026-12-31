use super::*;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Strategy {
    Mar,
    JumpToReference,
    CopyReference,
    CopyIncrements,
}
/// First index subject to the reference assumption. Use the visit count for MAR.
#[derive(Clone)]
pub struct Patient {
    pub treated: bool,
    pub baseline: f64,
    pub event: usize,
    pub y: Vec<Option<f64>>,
}
pub struct Chain {
    pub seed: u64,
    pub burn: usize,
    pub thin: usize,
    pub draws: usize,
}
pub(crate) struct Rng(pub(crate) u64);
impl Rng {
    pub(crate) fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}
/// Transform independent standard normals in place. Each row holds one
/// coordinate across all replicates. Lower factor is dense row-major.
pub fn transform(mean: &[f64], lower: &[f64], z: &mut [f64]) -> Result<()> {
    let n = mean.len();
    if n == 0 || lower.len() != n * n || z.is_empty() || !z.len().is_multiple_of(n) {
        return Err("invalid draw dimensions");
    }
    let m = z.len() / n;
    // Fuse the updates across coordinates for common small panels.
    if n == 8 && m.is_multiple_of(4) {
        let rows = z.as_chunks_mut::<4>().0;
        let width = m / 4;
        for j in 0..width {
            let input: [_; 8] = std::array::from_fn(|i| rows[i * width + j]);
            macro_rules! row {
            ($i:literal) => {{
                let i=$i;
                let mut a = input[i].map(|v| mean[i] + lower[i * 8 + i] * v);
                for k in 0..i {
                    for (v, u) in a.iter_mut().zip(input[k]) {
                        *v = lower[i * 8 + k].mul_add(u,*v)
                    }
                }
                rows[i * width + j] = a;
            }}}
            row!(0);
            row!(1);
            row!(2);
            row!(3);
            row!(4);
            row!(5);
            row!(6);
            row!(7);
        }
        return Ok(());
    }
    for i in (0..n).rev() {
        let (head, tail) = z.split_at_mut(i * m);
        let row = &mut tail[..m];
        let diag = lower[i * n + i];
        for v in row.iter_mut() {
            *v = mean[i] + diag * *v
        }
        for (a, x) in lower[i * n..i * n + i].iter().zip(head.chunks_exact(m)) {
            for (v, u) in row.iter_mut().zip(x) {
                *v += a * u
            }
        }
    }
    Ok(())
}
struct Arm {
    b: M,
    v: M,
}
struct Regression {
    x: M,
    map: M,
    l: M,
    ids: Vec<usize>,
}
impl Regression {
    fn new(p: &[Patient], treated: bool) -> Result<Self> {
        let ids: Vec<_> = (0..p.len()).filter(|&i| p[i].treated == treated).collect();
        if ids.len() < p[0].y.len() + 2 {
            return Err("too few subjects for inverse Wishart");
        }
        let x = M::make(
            ids.len(),
            2,
            |i, j| if j == 0 { 1. } else { p[ids[i]].baseline },
        );
        let cov = x.t().mul(&x).inv()?;
        Ok(Self {
            map: cov.mul(&x.t()),
            l: cov.chol()?,
            x,
            ids,
        })
    }
    fn draw(&self, y: &M, r: &mut Rng) -> Result<Arm> {
        let n = y.1;
        let mut data = M::make(self.ids.len(), n, |i, j| y[(self.ids[i], j)]);
        let mut b = self.map.mul(&data);
        data.add(-1., &self.x.mul(&b));
        // Bartlett factor of Wishart(I, N-2). L A^{-T} factors IW(S,N-2).
        let l = data.t().mul(&data).chol()?;
        let a = M::make(n, n, |i, j| {
            if j < i {
                r.normal()
            } else if i == j {
                (0..self.ids.len() - 2 - i)
                    .map(|_| r.normal().powi(2))
                    .sum::<f64>()
                    .sqrt()
            } else {
                0.
            }
        });
        let f = l.mul(&a.lower_inv().t());
        b.add(
            1.,
            &self.l.mul(&M::make(2, n, |_, _| r.normal())).mul(&f.t()),
        );
        Ok(Arm {
            b,
            v: f.mul(&f.t()),
        })
    }
}
fn hybrid(p: &Patient, own: &Arm, reference: &Arm, strategy: Strategy) -> Result<(M, M)> {
    let n = p.y.len();
    let k = p.event;
    let mut mu = own.b.clone();
    if !p.treated || strategy == Strategy::Mar || k == n {
        return Ok((mu, own.v.clone()));
    }
    let target = reference.b.clone();
    if k == 0 || strategy == Strategy::CopyReference {
        return Ok((target, reference.v.clone()));
    }
    for row in 0..2 {
        let delta = if strategy == Strategy::CopyIncrements {
            mu[(row, k - 1)] - target[(row, k - 1)]
        } else {
            0.
        };
        for j in k..n {
            mu[(row, j)] = target[(row, j)] + delta
        }
    }
    let pre: Vec<_> = (0..k).collect();
    let post: Vec<_> = (k..n).collect();
    let reg = reference
        .v
        .sub(&post, &pre)
        .mul(&reference.v.sub(&pre, &pre).inv()?);
    let mut diff = own.v.sub(&pre, &pre);
    diff.add(-1., &reference.v.sub(&pre, &pre));
    let mut map = M::new(n, k);
    for i in 0..k {
        map[(i, i)] = 1.
    }
    map.2[k * k..].copy_from_slice(&reg.2);
    let mut v = reference.v.clone();
    v.add(1., &map.mul(&diff).mul(&map.t()));
    Ok((mu, v))
}

struct Pattern {
    ids: Vec<usize>,
    obs: Vec<usize>,
    miss: Vec<usize>,
    noise: Vec<f64>,
    zero: Vec<f64>,
}
fn patterns(p: &[Patient]) -> Vec<Pattern> {
    let mut groups = std::collections::BTreeMap::new();
    for (i, a) in p.iter().enumerate() {
        let mask: Vec<_> = a.y.iter().map(Option::is_some).collect();
        if mask.contains(&false) {
            groups
                .entry((a.treated, a.event, mask))
                .or_insert_with(Vec::new)
                .push(i)
        }
    }
    groups
        .into_iter()
        .map(|((_, _, mask), ids)| {
            let (obs, miss): (Vec<_>, Vec<_>) = (0..mask.len()).partition(|&j| mask[j]);
            Pattern {
                noise: vec![0.; ids.len() * miss.len()],
                zero: vec![0.; miss.len()],
                ids,
                obs,
                miss,
            }
        })
        .collect()
}
impl Pattern {
    fn complete(
        &mut self,
        patients: &[Patient],
        arms: &[Arm; 2],
        strategy: Strategy,
        r: &mut Rng,
        out: &mut [f64],
    ) -> Result<()> {
        let p = &patients[self.ids[0]];
        let n = p.y.len();
        let (mu, v) = hybrid(p, &arms[p.treated as usize], &arms[0], strategy)?;
        let obs = &self.obs;
        let miss = &self.miss;
        let mut vc = v.sub(miss, miss);
        let vo = v.sub(miss, obs);
        let b = vo.mul(&v.sub(obs, obs).inv()?);
        vc.add(-1., &b.mul(&vo.t()));
        for a in &mut self.noise {
            *a = r.normal()
        }
        transform(&self.zero, &vc.chol()?.2, &mut self.noise)?;
        for (k, &id) in self.ids.iter().enumerate() {
            let x = patients[id].baseline;
            let row = &mut out[id * n..(id + 1) * n];
            let mean = |j| mu[(0, j)] + x * mu[(1, j)];
            for (i, &j) in miss.iter().enumerate() {
                let mut y = mean(j) + self.noise[i * self.ids.len() + k];
                for (u, &l) in obs.iter().enumerate() {
                    y += b[(i, u)] * (row[l] - mean(l))
                }
                if !y.is_finite() {
                    return Err("nonfinite posterior draw");
                }
                row[j] = y;
            }
        }
        Ok(())
    }
}
/// Stream completed subject-major datasets to a caller-selected analysis.
/// Posterior data augmentation always uses MAR, separately from sensitivity draws.
pub fn impute(
    p: &[Patient],
    strategy: Strategy,
    chain: Chain,
    mut analyze: impl FnMut(&[f64]) -> Result<Estimate>,
) -> Result<Vec<Estimate>> {
    if p.is_empty() || p[0].y.is_empty() || chain.draws < 2 || chain.thin == 0 {
        return Err("invalid chain or data");
    }
    let n = p[0].y.len();
    if p.iter().any(|a| {
        a.event > n
            || a.y.len() != n
            || !a.baseline.is_finite()
            || a.y.iter().flatten().any(|v| !v.is_finite())
    }) {
        return Err("invalid patient");
    }
    let mut centered = p.to_vec();
    let center = p[0].baseline;
    for patient in &mut centered {
        patient.baseline -= center;
    }
    let p = centered.as_slice();
    let arms = [Regression::new(p, false)?, Regression::new(p, true)?];
    let mut y = M::new(p.len(), n);
    for arm in &arms {
        for j in 0..n {
            let values: Vec<_> = arm.ids.iter().filter_map(|&i| p[i].y[j]).collect();
            if values.len() < 3 {
                return Err("insufficient observed outcomes");
            }
            let mut observed = arm
                .ids
                .iter()
                .filter(|&&i| p[i].y[j].is_some())
                .map(|&i| p[i].baseline);
            let first = observed.next().unwrap();
            if observed.all(|x| x == first) {
                return Err("unidentified baseline slope at visit");
            }
            for k in 0..j {
                if !arm
                    .ids
                    .iter()
                    .any(|&i| p[i].y[k].is_some() && p[i].y[j].is_some())
                {
                    return Err("unobserved covariance pair");
                }
            }
            let avg = values.iter().sum::<f64>() / values.len() as f64;
            for &i in &arm.ids {
                y[(i, j)] = p[i].y[j].unwrap_or(avg)
            }
        }
    }
    let mut rng = Rng(chain.seed);
    let mut result = vec![];
    let mut out = y.2.clone();
    let mut patterns = patterns(p);
    let steps = chain
        .draws
        .checked_mul(chain.thin)
        .and_then(|v| v.checked_add(chain.burn))
        .ok_or("chain too long")?;
    for step in 1..=steps {
        let pars = [arms[0].draw(&y, &mut rng)?, arms[1].draw(&y, &mut rng)?];
        let keep = step > chain.burn && (step - chain.burn).is_multiple_of(chain.thin);
        for pattern in &mut patterns {
            pattern.complete(p, &pars, Strategy::Mar, &mut rng, &mut y.2)?;
            if keep {
                pattern.complete(p, &pars, strategy, &mut rng, &mut out)?
            }
        }
        if keep {
            result.push(analyze(&out)?)
        }
    }
    Ok(result)
}
/// Common-slope endpoint ANCOVA, treated minus control.
pub fn ancova(p: &[Patient], y: &[f64]) -> Result<Estimate> {
    if y.len() != p.len() || y.len() <= 3 || y.iter().any(|a| !a.is_finite()) {
        return Err("invalid endpoint");
    }
    let x = M::make(p.len(), 3, |i, j| {
        [1., p[i].treated as u8 as f64, p[i].baseline - p[0].baseline][j]
    });
    let v = x.t().mul(&x).inv()?;
    let b = v.mul(&x.t()).mv(y);
    let df = (y.len() - 3) as f64;
    let rss: f64 = x.mv(&b).iter().zip(y).map(|(a, b)| (a - b).powi(2)).sum();
    Ok(Estimate {
        value: b[1],
        variance: v[(1, 1)] * rss / df,
        df,
    })
}
/// Rubin's large-sample reference degrees of freedom.
pub fn pool(e: &[Estimate]) -> Result<Estimate> {
    Ok(pool_components(e)?.estimate)
}

#[derive(Clone, Copy, Debug)]
pub struct Rubin {
    pub estimate: Estimate,
    pub within: f64,
    pub between: f64,
}

pub fn pool_components(e: &[Estimate]) -> Result<Rubin> {
    if e.len() < 2
        || e.iter()
            .any(|a| !a.value.is_finite() || !a.variance.is_finite() || a.variance < 0.)
    {
        return Err("invalid estimates");
    }
    let m = e.len() as f64;
    let value = e.iter().map(|a| a.value).sum::<f64>() / m;
    let within = e.iter().map(|a| a.variance).sum::<f64>() / m;
    let between = e.iter().map(|a| (a.value - value).powi(2)).sum::<f64>() / (m - 1.);
    let inflation = (1. + 1. / m) * between;
    let variance = within + inflation;
    if !variance.is_finite() || !value.is_finite() {
        return Err("nonfinite pooled moments");
    }
    let df = if inflation == 0. {
        f64::INFINITY
    } else {
        (m - 1.) * (1. + within / inflation).powi(2)
    };
    Ok(Rubin {
        estimate: Estimate {
            value,
            variance,
            df,
        },
        within,
        between,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn arm(m: [f64; 2], v: [f64; 4]) -> Arm {
        Arm {
            b: M(2, 2, vec![m[0], m[1], 0., 0.]),
            v: M(2, 2, v.to_vec()),
        }
    }
    #[test]
    fn reference_distributions() {
        let own = arm([4., 7.], [4., 1., 1., 5.]);
        let ctrl = arm([1., 3.], [2., 1., 1., 3.]);
        let p = Patient {
            baseline: 0.,
            event: 1,
            treated: true,
            y: vec![Some(6.), None],
        };
        for (strategy, mean, cov) in [
            (Strategy::Mar, [4., 7.], [4., 1., 1., 5.]),
            (Strategy::JumpToReference, [4., 3.], [4., 2., 2., 3.5]),
            (Strategy::CopyIncrements, [4., 6.], [4., 2., 2., 3.5]),
            (Strategy::CopyReference, [1., 3.], [2., 1., 1., 3.]),
        ] {
            let (b, v) = hybrid(&p, &own, &ctrl, strategy).unwrap();
            assert_eq!(&b.2[..2], &mean);
            for (x, y) in v.2.iter().zip(cov) {
                assert!((x - y).abs() < 1e-12)
            }
        }
    }
    #[test]
    fn conditional_draw_moments() {
        let arms = [
            arm([1., 3.], [2., 1., 1., 3.]),
            arm([4., 7.], [4., 1., 1., 5.]),
        ];
        let p = vec![
            Patient {
                baseline: 0.,
                event: 1,
                treated: true,
                y: vec![Some(6.), None]
            };
            50000
        ];
        let mut out = [6., 0.].repeat(p.len());
        patterns(&p)[0]
            .complete(&p, &arms, Strategy::JumpToReference, &mut Rng(42), &mut out)
            .unwrap();
        let m = out.chunks(2).map(|v| v[1]).sum::<f64>() / p.len() as f64;
        let v = out.chunks(2).map(|v| (v[1] - m).powi(2)).sum::<f64>() / p.len() as f64;
        assert!((m - 4.).abs() < 0.03 && (v - 2.5).abs() < 0.06);
    }
}
