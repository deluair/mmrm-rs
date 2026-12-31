use super::*;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Covariance {
    Un,
    Toep,
    Ar1,
    Arh1,
    Cs,
    SpatialPower,
}
// Hyperdual value, two directional derivatives and their mixed derivative.
#[derive(Default, Copy, Clone)]
struct D(f64, f64, f64, f64);
impl std::ops::Add for D {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        D(self.0 + b.0, self.1 + b.1, self.2 + b.2, self.3 + b.3)
    }
}
impl std::ops::Mul for D {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        D(
            self.0 * b.0,
            self.1 * b.0 + self.0 * b.1,
            self.2 * b.0 + self.0 * b.2,
            self.3 * b.0 + self.1 * b.2 + self.2 * b.1 + self.0 * b.3,
        )
    }
}
fn c(x: f64) -> D {
    D(x, 0., 0., 0.)
}
impl D {
    fn chain(self, y: f64, d: f64, h: f64) -> D {
        D(y, d * self.1, d * self.2, h * self.1 * self.2 + d * self.3)
    }
    fn exp(self) -> D {
        let y = self.0.exp();
        self.chain(y, y, y)
    }
    fn tanh(self) -> D {
        let y = self.0.tanh();
        let d = 1. - y * y;
        self.chain(y, d, -2. * y * d)
    }
}
impl Covariance {
    pub fn count(self, n: usize) -> usize {
        match self {
            Self::Un => n * (n + 1) / 2,
            Self::Toep => n,
            Self::Arh1 => n + 1,
            _ => 2,
        }
    }
    pub(crate) fn start(self, n: usize, s: f64) -> Vec<f64> {
        let mut x = vec![0.; self.count(n)];
        x[0] = s.ln();
        match self {
            Self::Un => {
                for i in 0..n {
                    x[i * (i + 3) / 2] = s.ln()
                }
            }
            Self::Arh1 => x[..n].fill(s.ln()),
            Self::Cs => x[1] = (1. / (n - 1) as f64).ln(),
            _ => (),
        }
        x
    }
    pub fn matrix(self, t: &[f64], x: &[f64]) -> Result<Vec<f64>> {
        if !valid(t) || x.len() != self.count(t.len()) || x.iter().any(|a| !a.is_finite()) {
            return Err("invalid covariance input");
        }
        let v = self.eval(t, x, None, None);
        v.chol()?;
        Ok(v.2)
    }
    pub(crate) fn eval(self, t: &[f64], x: &[f64], a: Option<usize>, b: Option<usize>) -> M {
        let n = t.len();
        let z: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                D(
                    v,
                    (Some(i) == a) as u8 as f64,
                    (Some(i) == b) as u8 as f64,
                    0.,
                )
            })
            .collect();
        let mut r = vec![c(1.); n];
        match self {
            Self::Toep => {
                // Durbin-Levinson recursion from partial autocorrelations.
                let mut phi = vec![c(0.); n];
                let mut e = c(1.);
                for k in 1..n {
                    let h = z[k].tanh();
                    r[k] = (1..k).fold(h * e, |s, j| s + phi[j] * r[k - j]);
                    let old = phi.clone();
                    for j in 1..k {
                        phi[j] = old[j] + c(-1.) * h * old[k - j]
                    }
                    phi[k] = h;
                    e = e * (c(1.) + c(-1.) * h * h)
                }
            }
            Self::Ar1 | Self::Arh1 => {
                for k in 1..n {
                    r[k] = r[k - 1] * z[z.len() - 1].tanh()
                }
            }
            Self::Cs => r[1..].fill(
                c(1.)
                    + c(-0.5 * n as f64 / (n - 1) as f64)
                        * (c(1.) + c(-1.) * (c(0.5) * z[1]).tanh()),
            ),
            _ => (),
        }
        let l = |i: usize, j: usize| {
            let u = z[i * (i + 1) / 2 + j];
            if i == j {
                u.exp()
            } else {
                u
            }
        };
        M::make(n, n, |i, j| {
            let y = match self {
                Self::Un => (0..=i.min(j)).fold(c(0.), |s, k| s + l(i, k) * l(j, k)),
                Self::SpatialPower => (c(2.) * z[0] + c(-(t[i] - t[j]).abs()) * z[1].exp()).exp(),
                Self::Arh1 => (z[i] + z[j]).exp() * r[i.abs_diff(j)],
                _ => (c(2.) * z[0]).exp() * r[i.abs_diff(j)],
            };
            if b.is_some() {
                y.3
            } else if a.is_some() {
                y.1
            } else {
                y.0
            }
        })
    }
}
pub(crate) fn valid(t: &[f64]) -> bool {
    t.len() >= 2 && t.iter().all(|v| v.is_finite()) && t.windows(2).all(|w| w[0] < w[1])
}
