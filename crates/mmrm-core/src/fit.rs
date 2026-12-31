use super::*;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Ml,
    Reml,
}
/// Row-major fixed design with one row per observed visit.
pub struct Subject {
    pub visits: Vec<usize>,
    pub y: Vec<f64>,
    pub x: Vec<f64>,
}
struct Group {
    v: Vec<usize>,
    n: f64,
    cross: M,
}
impl Group {
    fn contract(&self, h: &M, p: usize) -> M {
        let mut out = M::new(p, p);
        for (w, row) in h.2.iter().zip(self.cross.2.chunks(p * p)) {
            for (a, b) in out.2.iter_mut().zip(row) {
                *a += w * b
            }
        }
        out
    }
    fn project(&self, h: &M) -> M {
        M(self.v.len(), self.v.len(), self.cross.mv(&h.2))
    }
}
struct Model<'a> {
    groups: Vec<Group>,
    t: &'a [f64],
    p: usize,
    n: usize,
    cov: Covariance,
    method: Method,
}
#[derive(Debug)]
pub struct Fit {
    pub beta: Vec<f64>,
    pub theta: Vec<f64>,
    pub covariance: Vec<f64>,
    pub log_likelihood: f64,
    pub iterations: usize,
    phi: M,
    w: M,
    deriv: Vec<M>,
    kr: Option<M>,
}
impl Fit {
    pub fn coefficient_covariance(&self) -> &[f64] {
        &self.phi.2
    }
    pub fn adjusted_covariance(&self) -> Option<&[f64]> {
        self.kr.as_ref().map(|a| a.2.as_slice())
    }
    /// A design row gives an LS-mean. Subtract two rows for a difference.
    pub fn contrast(&self, c: &[f64], kenward_roger: bool) -> Result<Estimate> {
        if c.len() != self.beta.len() {
            return Err("contrast dimension");
        }
        let v = self.phi.mv(c);
        let g: Vec<_> = self.deriv.iter().map(|d| dot(&v, &d.mv(&v))).collect();
        let df = 2. * dot(c, &v).powi(2) / dot(&g, &self.w.mv(&g));
        let variance = if kenward_roger {
            dot(c, &self.kr.as_ref().ok_or("KR requires REML")?.mv(c))
        } else {
            dot(c, &v)
        };
        if !(variance > 0. && df > 0. && df.is_finite() && variance.is_finite()) {
            return Err("invalid contrast moments");
        }
        Ok(Estimate {
            value: dot(c, &self.beta),
            variance,
            df,
        })
    }
    /// Fai-Cornelius multi-row Satterthwaite test of C beta = 0.
    /// Cyclic Jacobi rotations diagonalize C Phi C' while rotating C.
    pub fn joint_satterthwaite(&self, rows: &[f64]) -> Result<(f64, usize, f64)> {
        let p = self.beta.len();
        let q = rows.len() / p;
        if q == 0 || q * p != rows.len() {
            return Err("invalid hypothesis");
        }
        let mut c = M(q, p, rows.to_vec());
        let mut h = c.mul(&self.phi).mul(&c.t());
        h.chol()?;
        for _ in 0..64 {
            let mut changed = false;
            for i in 0..q {
                for j in i + 1..q {
                    let a = h[(i, i)];
                    let b = h[(j, j)];
                    let d = h[(i, j)];
                    if d.abs() <= 1e-13 * a.sqrt() * b.sqrt() {
                        continue;
                    }
                    changed = true;
                    let tau = (b - a) / (2. * d);
                    let t = tau.signum() / (tau.abs() + tau.hypot(1.));
                    let cs = 1. / t.hypot(1.);
                    let sn = t * cs;
                    for k in 0..q {
                        if k == i || k == j {
                            continue;
                        }
                        let u = h[(i, k)];
                        let v = h[(j, k)];
                        h[(i, k)] = cs * u - sn * v;
                        h[(j, k)] = sn * u + cs * v;
                        h[(k, i)] = h[(i, k)];
                        h[(k, j)] = h[(j, k)];
                    }
                    h[(i, j)] = 0.;
                    h[(j, i)] = 0.;
                    h[(i, i)] = a - t * d;
                    h[(j, j)] = b + t * d;
                    for k in 0..p {
                        let u = c[(i, k)];
                        let v = c[(j, k)];
                        c[(i, k)] = cs * u - sn * v;
                        c[(j, k)] = sn * u + cs * v
                    }
                }
            }
            if !changed {
                let mut f = 0.;
                let mut excess = 0.;
                for row in c.2.chunks(p) {
                    let e = self.contrast(row, false)?;
                    f += e.value.powi(2) / e.variance;
                    if q == 1 {
                        return Ok((f, 1, e.df));
                    }
                    if e.df <= 2. {
                        excess = f64::INFINITY
                    } else {
                        excess += 2. / (e.df - 2.)
                    }
                }
                return Ok((f / q as f64, q, 2. + 2. * q as f64 / excess));
            }
        }
        Err("contrast eigensolver did not converge")
    }
    /// Joint zero-null KR test, returning scaled F, numerator and denominator df.
    pub fn joint_kr(&self, rows: &[f64]) -> Result<(f64, usize, f64)> {
        let p = self.beta.len();
        let q = rows.len() / p;
        if q == 0 || rows.len() != q * p {
            return Err("invalid hypothesis");
        }
        if q == 1 {
            let e = self.contrast(rows, true)?;
            return Ok((e.value.powi(2) / e.variance, 1, e.df));
        }
        let c = M(q, p, rows.to_vec());
        let y = c.mv(&self.beta);
        let u = c.mul(&self.phi);
        let z = u.mul(&c.t()).chol()?.lower_inv().mul(&u);
        let h: Vec<_> = self.deriv.iter().map(|d| z.mul(d).mul(&z.t())).collect();
        let tr: Vec<_> = h.iter().map(|a| (0..q).map(|i| a[(i, i)]).sum()).collect();
        let a1 = dot(&tr, &self.w.mv(&tr));
        let a2 = self
            .w
            .inner(&M::make(h.len(), h.len(), |i, j| h[i].inner(&h[j])));
        let r = q as f64;
        let b = (a1 + 6. * a2) / (2. * r);
        let g = ((r + 1.) * a1 - (r + 4.) * a2) / ((r + 2.) * a2);
        let d = b / (3. * r + 2. * (1. - g));
        let e = 1. / (1. - a2 / r);
        let ratio = (1. + g * d) / ((1. - (r - g) * d).powi(2) * (1. - (r + 2. - g) * d) * e * e);
        let df = 4. + (r + 2.) / (ratio - 1.);
        let scale = df / (e * (df - 2.));
        let v = c
            .mul(self.kr.as_ref().ok_or("KR requires REML")?)
            .mul(&c.t())
            .inv()?;
        if !(df > 4. && df.is_finite() && scale > 0.) {
            return Err("invalid KR moments");
        }
        Ok((scale * dot(&y, &v.mv(&y)) / r, q, df))
    }
}
type Information = (Vec<f64>, M, Vec<M>, Vec<M>);
struct State {
    ll: f64,
    beta: Vec<f64>,
    phi: M,
    blocks: Vec<M>,
    v: M,
}
impl Model<'_> {
    fn state(&self, x: &[f64]) -> Result<State> {
        let v = self.cov.eval(self.t, x, None, None);
        v.chol()?;
        let p = self.p;
        let mut a = M::new(p + 1, p + 1);
        let mut blocks = vec![];
        let mut ld = 0.;
        for g in &self.groups {
            let (b, l) = v.sub(&g.v, &g.v).inv_log()?;
            ld += l * g.n;
            a.add(1., &g.contract(&b, p + 1));
            blocks.push(b)
        }
        let (phi, l) = M::make(p, p, |i, j| a[(i, j)]).inv_log()?;
        let rhs = &a.2[p * (p + 1)..p * (p + 1) + p];
        let beta = phi.mv(rhs);
        let re = self.method == Method::Reml;
        let ll = -0.5
            * (ld + a[(p, p)] - dot(rhs, &beta)
                + if re { l } else { 0. }
                + (self.n - if re { p } else { 0 }) as f64 * std::f64::consts::TAU.ln());
        if !ll.is_finite() {
            return Err("nonfinite likelihood");
        }
        Ok(State {
            ll,
            beta,
            phi,
            blocks,
            v,
        })
    }
    fn information(&self, x: &[f64], s: &State) -> Result<Information> {
        let k = x.len();
        let p = self.p;
        let re = self.method == Method::Reml;
        let ds: Vec<_> = (0..k)
            .map(|i| self.cov.eval(self.t, x, Some(i), None))
            .collect();
        let mut h = vec![M::new(p, p); k];
        let mut info = M::new(k, k);
        let mut score = vec![0.; k];
        let mut ext = M::new(p + 1, p + 1);
        for i in 0..p {
            for j in 0..p {
                ext[(i, j)] = s.phi[(i, j)]
            }
        }
        let mut r = s.beta.clone();
        r.push(-1.);
        let rr = M::make(p + 1, p + 1, |i, j| r[i] * r[j]);
        for (g, b) in self.groups.iter().zip(&s.blocks) {
            let z = b.mul(&g.project(&ext)).mul(b);
            let mut residual = b.mul(&g.project(&rr)).mul(b);
            residual.add(-g.n, b);
            if re {
                residual.add(1., &z)
            }
            let d: Vec<_> = ds.iter().map(|m| m.sub(&g.v, &g.v)).collect();
            let mut left = b.clone();
            for a in &mut left.2 {
                *a *= g.n
            }
            if re {
                left.add(-2., &z)
            }
            for i in 0..k {
                score[i] += 0.5 * residual.inner(&d[i]);
                let db = d[i].mul(b);
                let a = g.contract(&b.mul(&db), p + 1);
                for u in 0..p {
                    for v in 0..p {
                        h[i][(u, v)] += a[(u, v)]
                    }
                }
                let term = left.mul(&db);
                for j in 0..=i {
                    info[(i, j)] += term.inner(&d[j])
                }
            }
        }
        let ph: Vec<_> = h.iter().map(|m| s.phi.mul(m)).collect();
        for i in 0..k {
            let tr = ph[i].t();
            for j in 0..=i {
                if re {
                    info[(i, j)] += tr.inner(&ph[j])
                }
                info[(i, j)] *= 0.5;
                info[(j, i)] = info[(i, j)]
            }
        }
        Ok((score, info.inv()?, h, ds))
    }
    fn adjust(&self, x: &[f64], s: &State, w: &M, h: &[M], ds: &[M]) -> M {
        let n = self.t.len();
        let p = self.p;
        let mut second = M::new(n, n);
        let mut corr = M::new(p, p);
        let mut wd = vec![M::new(n, n); x.len()];
        for i in 0..x.len() {
            let mut wh = M::new(p, p);
            for j in 0..x.len() {
                wd[i].add(w[(i, j)], &ds[j]);
                wh.add(w[(i, j)], &h[j]);
                if j <= i {
                    second.add(
                        if i == j { -0.25 } else { -0.5 } * w[(i, j)],
                        &self.cov.eval(self.t, x, Some(i), Some(j)),
                    )
                }
            }
            corr.add(-1., &h[i].mul(&s.phi).mul(&wh))
        }
        for (g, b) in self.groups.iter().zip(&s.blocks) {
            let mut a = second.sub(&g.v, &g.v);
            for (d, f) in ds.iter().zip(&wd) {
                a.add(1., &d.sub(&g.v, &g.v).mul(b).mul(&f.sub(&g.v, &g.v)))
            }
            let m = g.contract(&b.mul(&a).mul(b), p + 1);
            for i in 0..p {
                for j in 0..p {
                    corr[(i, j)] += m[(i, j)]
                }
            }
        }
        let mut out = s.phi.clone();
        out.add(2., &s.phi.mul(&corr).mul(&s.phi));
        out
    }
}
pub fn fit(data: &[Subject], times: &[f64], cov: Covariance, method: Method) -> Result<Fit> {
    if !crate::cov::valid(times) || data.is_empty() {
        return Err("require increasing visit times and subjects");
    }
    let p = data[0].x.len() / data[0].y.len().max(1);
    let mut groups = std::collections::BTreeMap::new();
    let mut n = 0;
    let mut xx = M::new(p, p);
    let mut xy = vec![0.; p];
    for s in data {
        let m = s.y.len();
        if p == 0
            || m == 0
            || m != s.visits.len()
            || s.x.len() != p * m
            || s.visits[m - 1] >= times.len()
            || s.visits.windows(2).any(|w| w[0] >= w[1])
            || s.x.iter().chain(&s.y).any(|a| !a.is_finite())
        {
            return Err("invalid subject");
        }
        n += m;
        for (row, y) in s.x.chunks(p).zip(&s.y) {
            for i in 0..p {
                xy[i] += row[i] * y;
                for j in 0..p {
                    xx[(i, j)] += row[i] * row[j]
                }
            }
        }
    }
    if n <= p {
        return Err("insufficient observations");
    }
    let offset = xx.inv()?.mv(&xy);
    let mut rss = 0.;
    for s in data {
        let m = s.y.len();
        let a = M::make(m, p + 1, |i, j| {
            if j == p {
                s.y[i] - dot(&s.x[i * p..(i + 1) * p], &offset)
            } else {
                s.x[i * p + j]
            }
        });
        let g = groups.entry(&s.visits).or_insert_with(|| Group {
            v: s.visits.clone(),
            n: 0.,
            cross: M::new(m * m, (p + 1) * (p + 1)),
        });
        g.n += 1.;
        for i in 0..m {
            rss += a[(i, p)].powi(2);
            for j in 0..m {
                for u in 0..=p {
                    for v in 0..=p {
                        g.cross[(i * m + j, u * (p + 1) + v)] += a[(i, u)] * a[(j, v)]
                    }
                }
            }
        }
    }
    let model = Model {
        groups: groups.into_values().collect(),
        t: times,
        p,
        n,
        cov,
        method,
    };
    let mut x = cov.start(times.len(), (rss / (n - p) as f64).sqrt());
    if cov == Covariance::SpatialPower {
        let spacing = (times[times.len() - 1] - times[0]) / (times.len() - 1) as f64;
        x[1] = -spacing.ln();
    }
    let mut s = model.state(&x)?;
    for iterations in 0..200 {
        let (score, w, h, ds) = model.information(&x, &s)?;
        let step = w.mv(&score);
        let gain = dot(&score, &step);
        if (0. ..1e-12).contains(&gain) {
            let kr = (method == Method::Reml).then(|| model.adjust(&x, &s, &w, &h, &ds));
            for (b, a) in s.beta.iter_mut().zip(offset) {
                *b += a
            }
            return Ok(Fit {
                beta: s.beta,
                theta: x,
                covariance: s.v.2,
                log_likelihood: s.ll,
                iterations,
                phi: s.phi,
                w,
                deriv: h,
                kr,
            });
        }
        let mut alpha = 1.;
        loop {
            let trial: Vec<_> = x.iter().zip(&step).map(|(a, b)| a + alpha * b).collect();
            if let Ok(next) = model.state(&trial) {
                if next.ll >= s.ll + 1e-4 * alpha * gain - 1e-12 * (1. + s.ll.abs()) {
                    x = trial;
                    s = next;
                    break;
                }
            }
            alpha *= 0.5;
            if alpha < 1e-12 {
                return Err("line search failed");
            }
        }
    }
    Err("Fisher scoring failed to converge")
}
