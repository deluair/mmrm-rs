use crate::Result;

/// Balanced CS REML with an intercept and a common linear time slope.
/// Input order is subject, visit, replicate (fastest). Output columns are
/// intercept, slope, within eigenvalue and between eigenvalue of the CS block.
pub fn balanced_cs(times: &[f64], subjects: usize, y: &[f64], out: &mut [[f64; 4]]) -> Result<()> {
    let m = times.len();
    let b = out.len();
    if !crate::cov::valid(times)
        || subjects < 2
        || b == 0
        || subjects.checked_mul(m).and_then(|n| n.checked_mul(b)) != Some(y.len())
    {
        return Err("invalid balanced panel");
    }
    let center = times.iter().sum::<f64>() / m as f64;
    let ss = subjects as f64 * times.iter().map(|t| (t - center).powi(2)).sum::<f64>();
    // Tile adjacent replicates. Translate each series before accumulating
    // moments to keep large response offsets out of the sums of squares.
    const TILE: usize = 512;
    for (block, rows) in out.chunks_mut(TILE).enumerate() {
        let base = block * TILE;
        let w = rows.len();
        let mut sum = [0.; TILE];
        let mut between = [0.; TILE];
        let mut total = [0.; TILE];
        let mut trend = [0.; TILE];
        for subject in y.chunks_exact(m * b) {
            let reference = &y[base..base + w];
            if let [t0, t1, t2, t3] = times {
                // Fuse four visits into a single pass over the tile.
                let visit = |i: usize| &subject[i * b + base..i * b + base + w];
                let (a, b, c, d) = (visit(0), visit(1), visit(2), visit(3));
                for j in 0..w {
                    let z = reference[j];
                    let (v0, v1, v2, v3) = (a[j] - z, b[j] - z, c[j] - z, d[j] - z);
                    let sub = v0 + v1 + v2 + v3;
                    sum[j] += sub;
                    between[j] = sub.mul_add(sub, between[j]);
                    total[j] =
                        v3.mul_add(v3, v2.mul_add(v2, v1.mul_add(v1, v0.mul_add(v0, total[j]))));
                    trend[j] = (t3 - center).mul_add(
                        v3,
                        (t2 - center).mul_add(
                            v2,
                            (t1 - center).mul_add(v1, (t0 - center).mul_add(v0, trend[j])),
                        ),
                    );
                }
                continue;
            }
            let mut sub = [0.; TILE];
            for (row, t) in subject.chunks_exact(b).zip(times) {
                let x = t - center;
                let row = &row[base..base + w];
                for j in 0..w {
                    let z = row[j] - reference[j];
                    sub[j] += z;
                    total[j] = z.mul_add(z, total[j]);
                    trend[j] = x.mul_add(z, trend[j]);
                }
            }
            for j in 0..w {
                sum[j] += sub[j];
                between[j] = sub[j].mul_add(sub[j], between[j]);
            }
        }
        for (j, row) in rows.iter_mut().enumerate() {
            let mean = sum[j] / (subjects * m) as f64;
            let slope = trend[j] / ss;
            let a = between[j] / m as f64;
            let within = (total[j] - a - slope * trend[j]) / (subjects * (m - 1) - 1) as f64;
            let group = (a - sum[j] * mean) / (subjects - 1) as f64;
            *row = [y[base + j] + mean - slope * center, slope, within, group];
            if within <= 0. || group <= 0. || row.iter().any(|v| !v.is_finite()) {
                return Err("singular balanced CS fit");
            }
        }
    }
    Ok(())
}

/// Common-slope ANCOVA with HC3 variance. Each arm holds alternating
/// baseline and endpoint rows, with replicates contiguous within each row.
/// Returns the adjusted difference (arm 1 minus arm 0) and its variance.
pub fn ancova_hc3(arms: [&[f64]; 2], out: &mut [[f64; 2]]) -> Result<()> {
    let b = out.len();
    if b == 0
        || arms
            .iter()
            .any(|a| a.len() < 4 * b || !a.len().is_multiple_of(2 * b))
    {
        return Err("invalid ANCOVA batch");
    }
    const TILE: usize = 128;
    for (block, rows) in out.chunks_mut(TILE).enumerate() {
        let w = rows.len();
        let start = block * TILE;
        let mut mx = [[0.; TILE]; 2];
        let mut my = [[0.; TILE]; 2];
        let mut xx = [0.; TILE];
        let mut xy = [0.; TILE];
        for (a, arm) in arms.iter().enumerate() {
            let n = (arm.len() / (2 * b)) as f64;
            for pair in arm.chunks_exact(2 * b) {
                let (x, y) = pair.split_at(b);
                for j in 0..w {
                    mx[a][j] += x[start + j];
                    my[a][j] += y[start + j];
                }
            }
            for j in 0..w {
                mx[a][j] /= n;
                my[a][j] /= n;
            }
            for pair in arm.chunks_exact(2 * b) {
                let (x, y) = pair.split_at(b);
                for j in 0..w {
                    let u = x[start + j] - mx[a][j];
                    xx[j] = u.mul_add(u, xx[j]);
                    xy[j] = u.mul_add(y[start + j] - my[a][j], xy[j]);
                }
            }
        }
        let mut slope = [0.; TILE];
        let mut adjust = [0.; TILE];
        for j in 0..w {
            let dx = mx[1][j] - mx[0][j];
            xx[j] = 1. / xx[j];
            slope[j] = xy[j] * xx[j];
            adjust[j] = dx * xx[j];
            rows[j] = [my[1][j] - my[0][j] - dx * slope[j], 0.];
        }
        let mut var = [0.; TILE];
        for (a, arm) in arms.iter().enumerate() {
            let inv = 1. / (arm.len() / (2 * b)) as f64;
            let sign = if a == 0 { -inv } else { inv };
            for pair in arm.chunks_exact(2 * b) {
                let (x, y) = pair.split_at(b);
                for j in 0..w {
                    let u = x[start + j] - mx[a][j];
                    let e = y[start + j] - my[a][j] - slope[j] * u;
                    let weight = sign - adjust[j] * u;
                    let remaining = 1. - inv - u * u * xx[j];
                    let influence = e * weight / remaining;
                    var[j] = influence.mul_add(influence, var[j]);
                    if remaining <= 1e-12 {
                        var[j] = f64::NAN;
                    }
                }
            }
        }
        for (row, v) in rows.iter_mut().zip(var) {
            if !row[0].is_finite() || !v.is_finite() {
                return Err("singular HC3 fit or unit leverage");
            }
            row[1] = v;
        }
    }
    Ok(())
}
