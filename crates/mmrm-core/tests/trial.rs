use mmrm_core::*;
fn data() -> Vec<Patient> {
    let mut rows = vec![];
    for l in include_str!("../../../benchmarks/Orthodont.csv")
        .lines()
        .skip(1)
    {
        let f: Vec<_> = l.split(',').collect();
        let y = f[1].parse().unwrap();
        if f[2] == "8" {
            rows.push(Patient {
                baseline: y,
                treated: f[4] == "Male",
                event: 3,
                y: vec![],
            })
        } else {
            rows.last_mut().unwrap().y.push(Some(y))
        }
    }
    rows
}
#[test]
fn balanced_cs_within_subject_df() {
    let s: Vec<_> = data()
        .iter()
        .map(|p| Subject {
            visits: vec![0, 1, 2, 3],
            y: std::iter::once(p.baseline)
                .chain(p.y.iter().flatten().copied())
                .collect(),
            x: [-3., -1., 1., 3.]
                .into_iter()
                .flat_map(|age| [1., age, p.treated as u8 as f64])
                .collect(),
        })
        .collect();
    let f = fit(&s, &[8., 10., 12., 14.], Covariance::Cs, Method::Reml).unwrap();
    let c = [0., 1., 0.];
    let slope = f.contrast(&c, false).unwrap();
    assert!((slope.df - 80.).abs() < 1e-8);
    let (f1, _, d1) = f.joint_satterthwaite(&[0., 1., 1., 0., 1., -1.]).unwrap();
    let (f2, _, d2) = f.joint_satterthwaite(&[0., 1., 0., 0., 0., 1.]).unwrap();
    assert!((f1 - f2).abs() < 1e-9 && (d1 - d2).abs() < 1e-8);
    let (stat, q, df) = f.joint_kr(&[0., 1., 0., 0., 0., 1.]).unwrap();
    assert!(stat > 0. && q == 2 && df > 4.);
    assert!(f.joint_kr(&[0., 1., 0., 0., 1., 0.]).is_err());
    assert!(f.contrast(&[0.; 3], false).is_err());
}
#[test]
fn mi_preserves_observations_and_replays() {
    let mut p = data();
    for i in [0, 2, 4, 18, 20] {
        p[i].event = 2;
        p[i].y[2] = None
    }
    p[2].y[0] = None;
    p[6].y.fill(None);
    let run = |strategy| {
        impute(
            &p,
            strategy,
            Chain {
                seed: 17,
                burn: 20,
                thin: 2,
                draws: 500,
            },
            |out| {
                for (a, b) in p.iter().flat_map(|a| &a.y).zip(out) {
                    if let Some(y) = a {
                        assert_eq!(y, b)
                    }
                }
                ancova(&p, &out.chunks(3).map(|s| s[2]).collect::<Vec<_>>())
            },
        )
        .unwrap()
    };
    let mut values = vec![];
    for strategy in [
        Strategy::Mar,
        Strategy::CopyReference,
        Strategy::JumpToReference,
        Strategy::CopyIncrements,
    ] {
        let e = run(strategy);
        assert_eq!(e.len(), 500);
        let a = pool(&e).unwrap();
        assert!(a.variance > 0. && a.df.is_finite());
        assert!(!values.contains(&a.value));
        values.push(a.value)
    }
    assert_eq!(pool(&run(Strategy::Mar)).unwrap().value, values[0])
}
#[test]
fn rubin_components() {
    let a = Estimate {
        value: 1.,
        variance: 2.,
        df: 20.,
    };
    let b = Estimate { value: 3., ..a };
    let e = pool(&[a, b]).unwrap();
    assert_eq!((e.value, e.variance), (2., 5.));
    assert!((e.df - 25. / 9.).abs() < 1e-12);
    assert!(pool(&[a, a]).unwrap().df.is_infinite());
    assert!(pool(&[a]).is_err());
}
#[test]
fn arbitrary_width_transforms() {
    for n in 1..12 {
        for m in [1, 4, 7, 16] {
            let a: Vec<_> = (0..n * n).map(|i| i as f64 / 32.).collect();
            let mut z: Vec<_> = (0..n * m).map(|i| i as f64).collect();
            let old = z.clone();
            transform(&vec![1.; n], &a, &mut z).unwrap();
            for i in 0..n {
                for j in 0..m {
                    assert_eq!(
                        z[i * m + j],
                        1. + (0..=i).map(|k| a[i * n + k] * old[k * m + j]).sum::<f64>()
                    )
                }
            }
        }
    }
}
#[test]
fn structured_domains() {
    let t = [0., 1., 3.];
    let v = Covariance::SpatialPower.matrix(&t, &[0., 0.]).unwrap();
    assert_eq!(v[2], (-3f64).exp());
    let v = Covariance::Ar1.matrix(&t, &[0., -0.5]).unwrap();
    assert!(v[1] < 0. && v[2] > 0.);
    let v = Covariance::Cs.matrix(&t, &[0., -5.]).unwrap();
    assert!((-0.5..0.).contains(&v[1]));
    assert!(Covariance::Toep.matrix(&t, &[0., -1., 2.]).is_ok());
    assert!(Covariance::Arh1.matrix(&[1., 1.], &[0.; 3]).is_err())
}
#[test]
fn rank_and_visit_validation() {
    for visits in [vec![0, 0, 1], vec![0, 1, 2]] {
        let s = Subject {
            visits,
            y: vec![1., 2., 3.],
            x: vec![1.; 6],
        };
        assert!(fit(&[s], &[1., 2., 3.], Covariance::Ar1, Method::Ml).is_err())
    }
}
