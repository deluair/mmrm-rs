use std::{
    hint::black_box,
    io::{Read, Write},
    time::Instant,
};
fn measure<const P: usize>(b: usize, mut run: impl FnMut(&mut [[f64; P]])) {
    let mut output = vec![[0.; P]; b];
    let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
    for i in 0..11 {
        let start = Instant::now();
        run(black_box(&mut output));
        black_box(&output);
        let elapsed = start.elapsed().as_nanos() as u64;
        if i >= 2 {
            stdout.write_all(&elapsed.to_ne_bytes()).unwrap();
            for value in output.as_flattened() {
                stdout.write_all(&value.to_ne_bytes()).unwrap();
            }
        }
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let b: usize = args[2].parse().unwrap();
    let n: usize = args[3].parse().unwrap();
    let mut buf = vec![];
    std::io::stdin().read_to_end(&mut buf).unwrap();
    let input: Vec<_> = buf
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&v| f64::from_ne_bytes(v))
        .collect();
    match args[1].as_str() {
        "cs" => {
            let (times, y) = input.split_at(input.len() / (1 + n * b));
            measure::<4>(b, |out| mmrm_core::balanced_cs(times, n, y, out).unwrap());
        }
        "ancova" => {
            let (a, c) = input.split_at(n * 2 * b);
            measure::<2>(b, |out| mmrm_core::ancova_hc3([a, c], out).unwrap());
        }
        _ => panic!("unknown benchmark"),
    }
}
