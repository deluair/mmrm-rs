use mmrm_core::*;
use serde_json::Value;
use std::{collections::BTreeMap, error::Error, io::Read};

type Cli<T> = std::result::Result<T, Box<dyn Error>>;
fn numbers(s: &str) -> Cli<Vec<f64>> {
    Ok(s.split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?)
}
fn missing(s: &str) -> bool {
    ["", "NA", "NaN", "null", "N/A", "."]
        .iter()
        .any(|m| s.eq_ignore_ascii_case(m))
}
fn finite(s: &str) -> Cli<f64> {
    let x = s.parse::<f64>()?;
    if !x.is_finite() {
        return Err("nonfinite numeric field".into());
    }
    Ok(x)
}
fn rows(file: Option<&str>, columns: Option<&str>) -> Cli<Vec<Vec<String>>> {
    let reader: Box<dyn Read> = match file {
        Some(path) => Box::new(std::fs::File::open(path)?),
        None => Box::new(std::io::stdin().lock()),
    };
    let mut names = Vec::new();
    let mut records = Vec::new();
    if file.is_some_and(|s| s.ends_with(".json")) {
        let docs: Vec<Value> = serde_json::from_reader(reader)?;
        for doc in docs {
            let fields = match doc {
                Value::Array(v) if columns.is_none() => v,
                Value::Object(mut obj) if columns.is_some() => {
                    if names.is_empty() {
                        names = obj.keys().cloned().collect();
                    }
                    names
                        .iter()
                        .map(|k| obj.remove(k).ok_or("missing JSON field"))
                        .collect::<Result<_>>()?
                }
                _ => return Err("expected JSON arrays or objects with --columns".into()),
            };
            records.push(
                fields
                    .into_iter()
                    .map(|v| match v {
                        Value::Null => Ok(String::new()),
                        Value::Number(x) => Ok(x.to_string()),
                        Value::String(s) => Ok(s.trim().to_owned()),
                        _ => Err("expected scalar field"),
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
    } else {
        let mut csv = csv::ReaderBuilder::new()
            .has_headers(columns.is_some())
            .trim(csv::Trim::All)
            .from_reader(reader);
        if columns.is_some() {
            names = csv.headers()?.iter().map(str::to_owned).collect();
        }
        for record in csv.records() {
            records.push(record?.iter().map(str::to_owned).collect());
        }
    }
    let Some(spec) = columns else {
        return Ok(records);
    };
    let mut projected = vec![];
    for record in records {
        let mut row = vec![];
        for field in spec.split(',') {
            if field == "1" {
                row.push("1".to_owned());
                continue;
            }
            let (name, level) = field
                .split_once('=')
                .map_or((field, None), |(a, b)| (a, Some(b)));
            let log = name.strip_prefix("ln:");
            let mut indices = names
                .iter()
                .enumerate()
                .filter(|(_, s)| *s == log.unwrap_or(name));
            let index = indices
                .next()
                .ok_or_else(|| format!("unknown column {name}"))?
                .0;
            if indices.next().is_some() {
                return Err("ambiguous column".into());
            }
            let s = &record[index];
            row.push(if missing(s) {
                String::new()
            } else if let Some(v) = level {
                u8::from(s == v).to_string()
            } else if log.is_some() {
                let x = finite(s)?;
                if x <= 0. {
                    return Err("log requires positive input".into());
                }
                x.ln().to_string()
            } else {
                s.clone()
            });
        }
        projected.push(row);
    }
    Ok(projected)
}
fn longitudinal(
    records: Vec<Vec<String>>,
    times: &[f64],
    p: usize,
    scheduled: bool,
) -> Cli<Vec<Subject>> {
    let mut groups = BTreeMap::new();
    let mut omitted = 0;
    for r in records {
        if r.len() != p + 3 || missing(&r[0]) {
            return Err("invalid id or design width".into());
        }
        let visit = if scheduled {
            let t = finite(&r[1])?;
            times
                .iter()
                .position(|&v| v == t)
                .ok_or("unknown visit time")?
        } else {
            r[1].parse()?
        };
        if visit >= times.len() {
            return Err("visit index out of range".into());
        }
        let group = groups.entry(r[0].clone()).or_insert_with(BTreeMap::new);
        let obs = if missing(&r[2]) {
            omitted += 1;
            None
        } else {
            Some((
                finite(&r[2])?,
                r[3..].iter().map(|s| finite(s)).collect::<Cli<Vec<_>>>()?,
            ))
        };
        if group.insert(visit, obs).is_some() {
            return Err("duplicate subject visit".into());
        }
    }
    println!("omitted={omitted}");
    let mut data = vec![];
    for group in groups.into_values() {
        let mut s = Subject {
            visits: vec![],
            y: vec![],
            x: vec![],
        };
        for (j, observation) in group {
            if let Some((y, x)) = observation {
                s.visits.push(j);
                s.y.push(y);
                s.x.extend(x);
            }
        }
        if !s.y.is_empty() {
            data.push(s);
        }
    }
    Ok(data)
}
fn arm(s: &str) -> Cli<bool> {
    match s {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err("expected arm 0 or 1".into()),
    }
}
fn main() -> Cli<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut args = args.iter().map(String::as_str).collect::<Vec<_>>();
    let mut take = |flag: &str| -> Cli<Option<&str>> {
        if let Some(i) = args.iter().position(|&a| a == flag) {
            if i + 1 >= args.len() {
                return Err("missing flag value".into());
            }
            args.remove(i);
            return Ok(Some(args.remove(i)));
        }
        Ok(None)
    };
    let file = take("--file")?;
    let cols = take("--columns")?;
    let read = || rows(file, cols);
    const USAGE: &str = concat!(
        "usage: mmrm fit COV METHOD TIMES CONTRAST [INFERENCE] | ancova | ",
        "mi STRATEGY DRAWS SEED BURN THIN [--file PATH] [--columns SPEC]"
    );
    match args.as_slice() {
        ["fit", cov, method, times, c, options @ ..] => {
            let cov = match *cov {
                "un" => Covariance::Un,
                "ar1" => Covariance::Ar1,
                "arh1" => Covariance::Arh1,
                "cs" => Covariance::Cs,
                "toep" => Covariance::Toep,
                "sp" => Covariance::SpatialPower,
                _ => return Err("invalid covariance".into()),
            };
            let method = match *method {
                "ml" => Method::Ml,
                "reml" => Method::Reml,
                _ => return Err("invalid method".into()),
            };
            let c = numbers(c)?;
            let times = numbers(times)?;
            let data = longitudinal(read()?, &times, c.len(), cols.is_some())?;
            let f = match options {
                [] => fit(&data, &times, cov, method)?,
                ["observed"] => {
                    fit_with_information(&data, &times, cov, method, InformationKind::Observed)?
                }
                ["bootstrap", n, seed] => {
                    let f = fit(&data, &times, cov, method)?;
                    let draws =
                        bootstrap(&data, &times, cov, method, &c, n.parse()?, seed.parse()?)?;
                    let mean = draws.iter().sum::<f64>() / draws.len() as f64;
                    let v = draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
                        / (draws.len() - 1) as f64;
                    println!("bootstrap_variance={v}");
                    f
                }
                _ => {
                    let kind = match options {
                        ["hc0"] => Sandwich::Hc0,
                        ["hc1"] => Sandwich::Hc1,
                        ["hc2"] => Sandwich::Hc2,
                        ["hc3"] => Sandwich::Hc3,
                        ["crv1"] => Sandwich::Crv1,
                        ["crv2"] => Sandwich::Crv2,
                        ["crv3"] => Sandwich::Crv3,
                        ["hac", lags] => Sandwich::Hac(lags.parse()?),
                        _ => return Err("invalid inference option".into()),
                    };
                    let (f, v) = robust_contrast(&data, &times, cov, method, &c, kind)?;
                    println!("robust_variance={v}");
                    f
                }
            };
            let e = f.contrast(&c, false)?;
            println!(
                "subjects={}\nobservations={}\nrank={}",
                data.len(),
                f.observations,
                f.rank
            );
            println!("condition={}\npatterns={}", f.condition, f.patterns);
            println!(
                "iterations={}\nscore_quadratic={}",
                f.iterations, f.score_quadratic
            );
            println!(
                "ll={}\nbeta={:?}\ntheta={:?}\ncov={:?}\nestimate={}\nvariance={}\ndf={}",
                f.log_likelihood, f.beta, f.theta, f.covariance, e.value, e.variance, e.df
            );
            if method == Method::Reml {
                println!("kr_variance={}", f.contrast(&c, true)?.variance)
            }
        }
        ["ancova"] => {
            let mut arms = [vec![], vec![]];
            for r in read()? {
                if r.len() != 3 {
                    return Err("expected arm,baseline,endpoint".into());
                }
                arms[arm(&r[0])? as usize].extend([finite(&r[1])?, finite(&r[2])?]);
            }
            let mut out = [[0.; 2]];
            ancova_hc3([&arms[0], &arms[1]], &mut out)?;
            println!("estimate={}\nhc3_variance={}", out[0][0], out[0][1]);
        }
        ["mi", strategy, draws, seed, burn, thin] => {
            let strategy = match *strategy {
                "j2r" => Strategy::JumpToReference,
                "cr" => Strategy::CopyReference,
                "cir" => Strategy::CopyIncrements,
                "mar" => Strategy::Mar,
                _ => return Err("invalid strategy".into()),
            };
            let mut p = vec![];
            for r in read()? {
                if r.len() < 4 {
                    return Err("missing MI fields".into());
                }
                p.push(Patient {
                    treated: arm(&r[0])?,
                    baseline: finite(&r[1])?,
                    event: r[2].parse()?,
                    y: r[3..]
                        .iter()
                        .map(|s| {
                            if missing(s) {
                                Ok(None)
                            } else {
                                finite(s).map(Some)
                            }
                        })
                        .collect::<Cli<_>>()?,
                });
            }
            let chain = Chain {
                seed: seed.parse()?,
                burn: burn.parse()?,
                thin: thin.parse()?,
                draws: draws.parse()?,
            };
            let e = impute(&p, strategy, chain, |y| {
                ancova(
                    &p,
                    &y.chunks(p[0].y.len())
                        .map(|r| r[r.len() - 1])
                        .collect::<Vec<_>>(),
                )
            })?;
            let summary = pool_components(&e)?;
            let a = summary.estimate;
            println!("within={}\nbetween={}", summary.within, summary.between);
            println!("estimate={}\nvariance={}\ndf={}", a.value, a.variance, a.df)
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}
