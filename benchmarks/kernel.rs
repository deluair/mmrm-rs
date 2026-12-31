use std::{hint::black_box, time::Instant};
const N: usize = 8;
const M: usize = 512;
const B: usize = 512;
fn main() {
    let mean: Vec<_> = (0..N).map(|i| i as f64 / 8.).collect();
    let l: Vec<_> = (0..N * N)
        .map(|i| {
            if i / N == i % N {
                1.
            } else {
                (1 + i % N) as f64 / 32.
            }
        })
        .collect();
    let input: Vec<_> = (0..N * M * B)
        .map(|i| ((i * 73 % 1021) as f64 - 510.) / 256.)
        .collect();
    let mut buf = input.clone();
    for run in 0..13 {
        buf.copy_from_slice(&input);
        let start = Instant::now();
        for z in buf.as_chunks_mut::<{ N * M }>().0 {
            mmrm_core::transform(&mean, &l, z).unwrap()
        }
        black_box(&buf);
        let ns = start.elapsed().as_nanos();
        if run >= 2 {
            println!("{} {}", ns, buf.iter().map(|a| a * a).sum::<f64>())
        }
    }
}
