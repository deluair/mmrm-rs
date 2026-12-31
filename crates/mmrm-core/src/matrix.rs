use crate::Result;
#[derive(Clone, Debug)]
pub(crate) struct M(pub usize, pub usize, pub Vec<f64>);
impl std::ops::Index<(usize, usize)> for M {
    type Output = f64;
    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        &self.2[i * self.1 + j]
    }
}
impl std::ops::IndexMut<(usize, usize)> for M {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        &mut self.2[i * self.1 + j]
    }
}
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
impl M {
    pub fn new(n: usize, p: usize) -> Self {
        Self(n, p, vec![0.; n * p])
    }
    pub fn make(n: usize, p: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut a = Self::new(n, p);
        for i in 0..n {
            for j in 0..p {
                a[(i, j)] = f(i, j)
            }
        }
        a
    }
    pub fn eye(n: usize) -> Self {
        Self::make(n, n, |i, j| (i == j) as u8 as f64)
    }
    pub fn t(&self) -> Self {
        Self::make(self.1, self.0, |i, j| self[(j, i)])
    }
    pub fn sub(&self, r: &[usize], c: &[usize]) -> Self {
        Self::make(r.len(), c.len(), |i, j| self[(r[i], c[j])])
    }
    pub fn mul(&self, b: &Self) -> Self {
        assert_eq!(self.1, b.0);
        let mut c = Self::new(self.0, b.1);
        for i in 0..self.0 {
            for k in 0..self.1 {
                let a = self[(i, k)];
                for (v, x) in c.2[i * b.1..(i + 1) * b.1]
                    .iter_mut()
                    .zip(&b.2[k * b.1..(k + 1) * b.1])
                {
                    *v += a * x
                }
            }
        }
        c
    }
    pub fn mv(&self, x: &[f64]) -> Vec<f64> {
        self.2.chunks(self.1).map(|r| dot(r, x)).collect()
    }
    pub fn add(&mut self, a: f64, b: &Self) {
        for (x, y) in self.2.iter_mut().zip(&b.2) {
            *x += a * y
        }
    }
    pub fn inner(&self, b: &Self) -> f64 {
        dot(&self.2, &b.2)
    }
    pub fn chol(&self) -> Result<Self> {
        let n = self.0;
        let mut l = Self::new(n, n);
        for i in 0..n {
            for j in 0..=i {
                let d = self[(i, j)] - dot(&l.2[i * n..i * n + j], &l.2[j * n..j * n + j]);
                l[(i, j)] = if i == j {
                    if !d.is_finite() || d <= 1e-13 * self[(i, i)].abs() {
                        return Err("singular or indefinite matrix");
                    }
                    d.sqrt()
                } else {
                    d / l[(j, j)]
                }
            }
        }
        Ok(l)
    }
    pub fn lower_inv(&self) -> Self {
        let n = self.0;
        let mut b = Self::eye(n);
        for i in 0..n {
            for j in 0..=i {
                b[(i, j)] = (b[(i, j)] - (j..i).map(|k| self[(i, k)] * b[(k, j)]).sum::<f64>())
                    / self[(i, i)]
            }
        }
        b
    }
    pub fn inv_log(&self) -> Result<(Self, f64)> {
        let l = self.chol()?;
        let b = l.lower_inv();
        Ok((
            b.t().mul(&b),
            2. * (0..self.0).map(|i| l[(i, i)].ln()).sum::<f64>(),
        ))
    }
    pub fn inv(&self) -> Result<Self> {
        Ok(self.inv_log()?.0)
    }
}
