"""Independent dense Gaussian likelihood, finite-difference KR and kernel timing."""

import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import numpy as np
import scipy
import statsmodels
from scipy.linalg import block_diag, inv
from scipy.optimize import minimize
from statsmodels.regression.linear_model import OLS

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target/release"


def covariance(kind, x, t):
    n = len(t)
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    if kind == "un":
        l = np.zeros((n, n))
        l[np.tril_indices(n)] = x
        np.fill_diagonal(l, np.exp(l.diagonal()))
        return l @ l.T
    if kind == "sp":
        return np.exp(2 * x[0] - np.exp(x[1]) * abs(t[:, None] - t))
    if kind == "cs":
        rho = (n / (1 + np.exp(-x[1])) - 1) / (n - 1)
        return np.exp(2 * x[0]) * np.where(lag == 0, 1, rho)
    if kind == "toep":
        # Partial correlations via conditioning on intervening visits.
        r = [1.0, np.tanh(x[1])]
        for a in x[2:]:
            v = np.array(r[1:])
            b = np.linalg.solve(scipy.linalg.toeplitz(r[:-1]), v)
            r.append(b @ v[::-1] + np.tanh(a) * (1 - b @ v))
        return np.exp(2 * x[0]) * scipy.linalg.toeplitz(r)
    s = np.exp(x[:-1])
    return np.outer(s, s) * np.tanh(x[-1]) ** lag


def logdet(a):
    return 2 * np.log(scipy.linalg.cholesky(a).diagonal()).sum()


def parity():
    errors = {}
    with (ROOT / "data/Orthodont.csv").open() as f:
        records = list(csv.DictReader(f))
    times = np.array([8.0, 10.0, 12.0, 14.0])
    for method in ("ml", "reml"):
        groups = {}
        rows = []
        for i, a in enumerate(records):
            if i % 17 == 3:
                continue
            j = (int(a["age"]) - 8) // 2
            groups.setdefault(a["Subject"], []).append(j)
            rows.append(
                [
                    a["Subject"],
                    j,
                    float(a["distance"]),
                    1,
                    int(a["age"]) - 11,
                    int(a["Sex"] == "Male"),
                ]
            )
        data = "".join(",".join(map(str, row)) + "\n" for row in rows)
        y = np.array([row[2] for row in rows])
        X = np.array([row[3:] for row in rows])
        for kind in ("un", "toep", "ar1", "arh1", "cs", "sp"):
            output = subprocess.check_output(
                [BIN / "mmrm", "fit", kind, method, "8,10,12,14", "0,1,0"],
                input=data,
                text=True,
            )
            result = {
                k: json.loads(v)
                for k, v in (line.split("=") for line in output.splitlines())
            }
            x = np.array(result["theta"])

            def V(z, kind=kind, groups=groups):
                a = covariance(kind, z, times)
                return block_diag(*(a[np.ix_(g, g)] for g in groups.values()))

            # Independently optimize the dense likelihood from a unit-scale start.
            def objective(z, X=X, y=y, method=method, V=V):
                try:
                    mat = V(z)
                    factor = scipy.linalg.cho_factor(mat)
                    bx = scipy.linalg.cho_solve(factor, X)
                    info = X.T @ bx
                    coef = np.linalg.solve(info, bx.T @ y)
                    res = y - X @ coef
                    value = 2 * np.log(factor[0].diagonal()).sum()
                    value += res @ scipy.linalg.cho_solve(factor, res)
                    if method == "reml":
                        value += logdet(info)
                    return value / 2
                except (ValueError, np.linalg.LinAlgError):
                    return 1.0e30

            opt = minimize(
                objective, np.zeros_like(x), method="BFGS", options={"gtol": 1e-5}
            )
            np.testing.assert_allclose(opt.fun, objective(x), atol=2e-6, rtol=0)
            np.testing.assert_allclose(opt.x, x, atol=3e-4, rtol=0)
            v = V(x)
            np.testing.assert_allclose(
                covariance(kind, x, times).ravel(), result["cov"], atol=1e-10
            )
            b = inv(v)
            z = b @ X
            phi = inv(X.T @ z)
            beta = phi @ z.T @ y
            p = b - z @ phi @ z.T
            re = method == "reml"
            ll = logdet(v) + y @ p @ y
            if re:
                ll -= logdet(phi)
            ll = -0.5 * (ll + (len(y) - 3 * re) * np.log(2 * np.pi))
            np.testing.assert_allclose(ll, result["ll"], atol=1e-10, rtol=0)
            np.testing.assert_allclose(beta, result["beta"], atol=1e-10, rtol=0)
            steps = np.eye(len(x)) * 0.00015
            d = np.array([(V(x + h) - V(x - h)) / 0.0003 for h in steps])
            proj = p if re else b
            score = np.einsum("ij,kij->k", np.outer(p @ y, p @ y) - proj, d) / 2
            pd = proj @ d
            w = inv(np.einsum("kij,lji->kl", pd, pd) / 2)
            if not score @ w @ score < 1e-9:
                raise ValueError((kind, score))
            u = z @ phi[:, 1]
            grad = u @ d @ u
            df = 2 * phi[1, 1] ** 2 / (grad @ w @ grad)
            np.testing.assert_allclose(
                [df, phi[1, 1]], [result["df"], result["variance"]], rtol=2e-6
            )
            if re:
                du = d @ u
                q = du @ p @ du.T
                for i, h in enumerate(steps):
                    for j, k in enumerate(steps):
                        dd = (
                            V(x + h + k) - V(x + h - k) - V(x - h + k) + V(x - h - k)
                        ) / 0.0003**2
                        q[i, j] -= (u @ dd @ u) / 4
                kr = phi[1, 1] + 2 * (w * q).sum()
                np.testing.assert_allclose(kr, result["kr_variance"], rtol=2e-6)

            # Differentiate the dense profile likelihood directly. Richardson
            # extrapolation removes the leading central-difference error.
            def hessian(delta, x=x, objective=objective):
                basis = np.eye(len(x)) * delta
                mat = np.empty((len(x), len(x)))
                for i, h in enumerate(basis):
                    for j, k in enumerate(basis[: i + 1]):
                        value = (
                            objective(x + h + k)
                            - objective(x + h - k)
                            - objective(x - h + k)
                            + objective(x - h - k)
                        )
                        mat[i, j] = mat[j, i] = value / (4 * delta**2)
                return mat

            observed = cli(
                "fit", kind, method, "8,10,12,14", "0,1,0", "observed", stdin=data
            )
            ow = inv((4 * hessian(0.001) - hessian(0.002)) / 3)
            odf = 2 * phi[1, 1] ** 2 / (grad @ ow @ grad)
            np.testing.assert_allclose(odf, observed["df"], rtol=2e-6)
            error = {
                "optimization_objective_abs": abs(opt.fun - objective(x)),
                "optimization_theta_max_abs": float(np.max(np.abs(opt.x - x))),
                "beta_max_abs": float(np.max(np.abs(beta - result["beta"]))),
                "ll_abs": abs(ll - result["ll"]),
                "df_abs": abs(df - result["df"]),
                "observed_df_abs": abs(odf - observed["df"]),
            }
            if re:
                okr = phi[1, 1] + 2 * (ow * q).sum()
                np.testing.assert_allclose(okr, observed["kr_variance"], rtol=2e-6)
                error.update(
                    kr_abs=abs(kr - result["kr_variance"]),
                    observed_kr_abs=abs(okr - observed["kr_variance"]),
                )
            if re and kind == "un":
                robust_parity(X, y, v, groups, data)
            errors[method + "_" + kind] = error
    print(
        "SciPy dense parity passed for 12 fits with expected and observed information"
    )
    return errors


def robust_parity(x, y, v, groups, data):
    lower = scipy.linalg.cholesky(v, lower=True)
    x = scipy.linalg.solve_triangular(lower, x, lower=True)
    y = scipy.linalg.solve_triangular(lower, y, lower=True)
    ls = OLS(y, x).fit()
    cluster = np.repeat(np.arange(len(groups)), list(map(len, groups.values())))
    expected = {f"hc{i}": getattr(ls, f"cov_HC{i}")[1, 1] for i in range(4)}
    expected["crv1"] = ls.get_robustcov_results(
        cov_type="cluster", groups=cluster
    ).cov_params()[1, 1]
    weights = ls.model.pinv_wexog[1]
    hat = x @ ls.model.pinv_wexog
    expected.update(crv2=0.0, crv3=0.0, hac=0.0)
    for i, visits in enumerate(groups.values()):
        select = cluster == i
        w = weights[select]
        r = ls.resid[select]
        a = np.eye(len(visits)) - hat[select][:, select]
        expected["crv2"] += (w @ scipy.linalg.solve(scipy.linalg.sqrtm(a), r)) ** 2
        expected["crv3"] += (w @ scipy.linalg.solve(a, r)) ** 2
        kernel = np.maximum(1 - abs(np.subtract.outer(visits, visits)) / 3, 0)
        expected["hac"] += (w * r) @ kernel @ (w * r)
    for name, value in expected.items():
        args = [name, "2"] if name == "hac" else [name]
        out = cli("fit", "un", "reml", "8,10,12,14", "0,1,0", *args, stdin=data)
        np.testing.assert_allclose(value, out["robust_variance"], atol=1e-10, rtol=0)
    print("Eight whitened sandwich variance checks passed")


def cli(*args, stdin=None):
    lines = subprocess.check_output([BIN / "mmrm", *args], text=True, input=stdin)
    return {k: json.loads(v) for k, v in (s.split("=") for s in lines.splitlines())}


def cs_numpy(t, y):
    # Project onto constant and within-child subspaces independently.
    n, m, _ = y.shape
    age = t - t.mean()
    means = y.mean(axis=1)
    centered = y - means[:, None, :]
    slope = np.einsum("ijk,j->k", centered, age) / (n * (age @ age))
    residual = centered - age[None, :, None] * slope
    within = np.einsum("ijk,ijk->k", residual, residual) / (n * (m - 1) - 1)
    return np.column_stack(
        (
            means.mean(axis=0) - slope * t.mean(),
            slope,
            within,
            m * means.var(axis=0, ddof=1),
        )
    )


def cs_scipy(t, y):
    # For this balanced design, common-slope GLS equals OLS. Solve all
    # right-hand sides together and project residuals onto the two CS spaces.
    n, m, b = y.shape
    design = np.column_stack((np.ones(n * m), np.tile(t, n)))
    beta = scipy.linalg.lstsq(design, y.reshape(n * m, b), lapack_driver="gelsy")[0]
    residual = y - (design @ beta).reshape(n, m, b)
    means = residual.mean(axis=1)
    residual -= means[:, None, :]
    within = np.einsum("ijk,ijk->k", residual, residual) / (n * (m - 1) - 1)
    between = m * np.einsum("ij,ij->j", means, means) / (n - 1)
    return np.column_stack((beta.T, within, between))


def ancova_numpy(arms):
    means = [a.mean(axis=0) for a in arms]
    centered = [a - m for a, m in zip(arms, means)]
    xx = sum(
        np.einsum("ij,ij->j", x, x) for x, y in (a.transpose(1, 0, 2) for a in centered)
    )
    xy = sum(
        np.einsum("ij,ij->j", x, y) for x, y in (a.transpose(1, 0, 2) for a in centered)
    )
    dx, dy = means[1] - means[0]
    slope = xy / xx
    var = 0.0
    for sign, a in zip((-1.0, 1.0), centered):
        x, y = a.transpose(1, 0, 2)
        h = 1 / len(x) + x * x / xx
        influence = (sign / len(x) - x * (dx / xx)) * (y - x * slope) / (1 - h)
        var += np.einsum("ij,ij->j", influence, influence)
    return np.column_stack((dy - dx * slope, var))


def ancova_statsmodels(arms):
    group = np.repeat([0.0, 1.0], [len(a) for a in arms])
    data = np.concatenate(arms)
    x = np.ones((len(group), 3))
    x[:, 1] = group
    estimates = []
    for baseline, y in data.transpose(2, 1, 0):
        x[:, 2] = baseline
        fit = OLS(y, x, hasconst=True).fit(cov_type="HC3")
        estimates.append((fit.params[1], fit.cov_params()[1, 1]))
    return np.array(estimates)


def benchmark(kind, dims, arrays, funcs):
    b, n, m = dims
    width = 4 if kind == "cs" else 2
    payload = b"".join(a.tobytes() for a in arrays)
    dtype = np.dtype([("time", "=u8"), ("out", "=f8", (b, width))])
    runs = {}
    for engine, exe in (("rust", "kernel"), ("clang", "reference")):
        stream = subprocess.check_output(
            [BIN / exe, kind, *map(str, dims)], input=payload
        )
        native = np.frombuffer(stream, dtype=dtype)
        assert len(native) == 9
        runs[engine] = [(int(ns), values) for ns, values in native]
    for engine, func in funcs.items():
        runs[engine] = []
        for i in range(11):
            start = time.perf_counter_ns()
            out = func()
            elapsed = time.perf_counter_ns() - start
            if i >= 2:
                runs[engine].append((elapsed, out))
    expected = runs["rust"][0][1]
    engines = {}
    for engine, values in runs.items():
        ns = [ns for ns, _ in values]
        errors = []
        checks = []
        for _, out in values:
            assert out.shape == expected.shape and np.isfinite(out).all()
            errors.append(float(np.abs(out - expected).max()))
            checks.append(math.fsum(out.flat) / out.size)
        assert len(set(checks)) == 1 and max(errors) <= 1.0e-10, (
            kind,
            engine,
            max(errors),
        )
        engines[engine] = {
            "samples_ns": ns,
            "median_ms": median(ns) / 1.0e6,
            "checksum": checks[0],
            "max_abs_error": max(errors),
        }
    for row in engines.values():
        row["speedup"] = row["median_ms"] / engines["rust"]["median_ms"]
        row["checksum_abs_error"] = abs(row["checksum"] - engines["rust"]["checksum"])
        assert row["checksum_abs_error"] <= 1.0e-10
    print(
        kind,
        [
            (k, round(v["median_ms"], 5), round(v["speedup"], 3), v["max_abs_error"])
            for k, v in engines.items()
        ],
    )
    return {
        "batch_sha256": hashlib.sha256(payload).hexdigest(),
        "replicates": b,
        "rows": b * (n * m if kind == "cs" else n + m),
        "engines": engines,
    }


def datasets():
    meta = {}
    for file, sha in [
        (
            "Orthodont.csv",
            "57793f38654aefd74338be403738f75d469c979c5ed224a9025c9c7ae541b8ee",
        ),
        (
            "cms_hcris_fy2024_sth.csv",
            "610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3",
        ),
    ]:
        path = ROOT / "data" / file
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        with path.open() as f:
            data = list(csv.reader(f))
        assert all(len(row) == len(data[0]) for row in data)
        meta[file] = {"sha256": sha, "rows": len(data) - 1, "columns": len(data[0])}
    return meta


def empirical():
    orth = ROOT / "data/Orthodont.csv"
    cms = ROOT / "data/cms_hcris_fy2024_sth.csv"
    with orth.open() as f:
        subjects = {}
        for r in csv.DictReader(f):
            subjects.setdefault(r["Subject"], {})[int(r["age"])] = float(r["distance"])
    t = np.array(sorted(next(iter(subjects.values()))), dtype=float)
    panels = np.array([[s[a] for a in t] for s in subjects.values()])
    cs = cli(
        "fit",
        "cs",
        "reml",
        "8,10,12,14",
        "0,1",
        "--file",
        orth,
        "--columns",
        "Subject,age,distance,1,age",
    )
    predicted = cs_numpy(t, panels[:, :, None])[0]
    v = cs["cov"]
    np.testing.assert_allclose(
        [*cs["beta"], v[0] - v[1], v[0] + 3 * v[1]], predicted, atol=1e-6, rtol=0
    )
    un = cli(
        "fit",
        "un",
        "reml",
        "8,10,12,14",
        "0,1,0",
        "observed",
        "--file",
        orth,
        "--columns",
        "Subject,age,distance,1,age,Sex=Male",
    )
    with cms.open() as f:
        reports = list(csv.DictReader(f))
    assert len({r["provider_ccn"] for r in reports}) == len(reports)
    assert all(
        float(r["alos"]) == float(r["ip_days"]) / float(r["discharges"])
        for r in reports
    )
    groups = [
        np.log(
            np.array(
                [
                    [float(r["discharges"]), float(r["alos"])]
                    for r in reports
                    if r["rural"] == a
                ]
            )
        )
        for a in ("0", "1")
    ]
    assert sum(map(len, groups)) == len(reports)
    cms_fit = cli("ancova", "--file", cms, "--columns", "rural,ln:discharges,ln:alos")
    sm = ancova_statsmodels([g[:, :, None] for g in groups])[0]
    np.testing.assert_allclose(
        [cms_fit["estimate"], cms_fit["hc3_variance"]], sm, atol=1.0e-10, rtol=0
    )
    cms_fit.update(
        group_sizes=list(map(len, groups)), hc3_se=math.sqrt(cms_fit["hc3_variance"])
    )
    mi_input = subprocess.check_output(
        [sys.executable, ROOT / "benchmarks/orthodont.py", "mi"], text=True
    )
    mi = {
        name: cli("mi", name, "500", "42", "100", "5", stdin=mi_input)
        for name in ("mar", "j2r", "cr", "cir")
    }
    for result in mi.values():
        total = result["within"] + (1 + 1 / 500) * result["between"]
        np.testing.assert_allclose(total, result["variance"], atol=1e-12, rtol=0)
    rng = np.random.Generator(np.random.PCG64(2024))
    n, m = panels.shape
    b = 4096
    y = panels[rng.integers(n, size=(n, b))].transpose(0, 2, 1).copy()
    cs_runs = benchmark(
        "cs",
        (b, n, m),
        [t, y],
        {"numpy": lambda: cs_numpy(t, y), "scipy": lambda: cs_scipy(t, y)},
    )
    b = 128
    arms = [
        a[rng.integers(len(a), size=(len(a), b))].transpose(0, 2, 1).copy()
        for a in groups
    ]
    cms_runs = benchmark(
        "ancova",
        (b, *map(len, groups)),
        arms,
        {
            "numpy": lambda: ancova_numpy(arms),
            "statsmodels": lambda: ancova_statsmodels(arms),
        },
    )
    return {"cs": cs, "un_observed": un, "cms": cms_fit, "masked_mi": mi}, {
        "cs": cs_runs,
        "ancova": cms_runs,
    }


def tables(report):
    data = report["empirical"]
    cs, un, cms = data["cs"], data["un_observed"], data["cms"]
    lines = [
        "| Sample and model | Contrast | Estimate | SE | df |",
        "|---|---|---:|---:|---:|",
        f"| Orthodont, CS REML | Age slope (mm/year) | {cs['estimate']:.6f} | {math.sqrt(cs['kr_variance']):.6f} (KR) | {cs['df']:.4f} |",
        f"| Orthodont, UN REML with sex | Age slope (mm/year) | {un['estimate']:.6f} | {math.sqrt(un['kr_variance']):.6f} (KR) | {un['df']:.4f} |",
        f"| HCRIS, log stay on rural and log discharges | Rural 1 minus 0 (log days) | {cms['estimate']:.6f} | {cms['hc3_se']:.6f} (HC3) | n/a |",
        "",
        "### Masked endpoint sensitivity analysis",
        "",
        "The converter masks age 14 for every fifth child starting with the first. Age 8 is baseline. Each strategy uses seed 42, 100 burn-in iterations, thinning by 5 and 500 retained draws. Differences are male minus female in mm at common baseline. Variances are in mm².",
        "",
        "| Strategy | Difference | Within | Between | Total | Rubin df |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for kind, d in data["masked_mi"].items():
        lines.append(
            f"| {kind.upper()} | {d['estimate']:.6f} | {d['within']:.6f} | {d['between']:.6f} | {d['variance']:.6f} | {d['df']:.2f} |"
        )
    lines += [
        "",
        "### Same-host kernel timings",
        "",
        f"{report['cpu']}, {report['date_utc'][:10]} UTC. The ratio is engine median divided by Rust median. Errors are absolute differences from Rust.",
        "",
        "| Kernel | Engine | Median ms | Ratio | Checksum | Checksum error | Max cell error |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for kind, bench in report["benchmarks"].items():
        for engine, r in bench["engines"].items():
            label = {"cs": "CS REML", "ancova": "ANCOVA HC3"}[kind]
            name = {
                "rust": "Rust",
                "clang": "Clang",
                "numpy": "NumPy",
                "scipy": "SciPy",
                "statsmodels": "statsmodels",
            }[engine]
            lines.append(
                f"| {label} | {name} | {r['median_ms']:.6f} | {r['speedup']:.2f}× | {r['checksum']:.17g} | {r['checksum_abs_error']:.3e} | {r['max_abs_error']:.3e} |"
            )
    return "\n".join(lines)


def main():
    data = datasets()
    errors = parity()
    facts, bench = empirical()
    versions = {
        k: subprocess.check_output([k, "--version"], text=True).splitlines()[0]
        for k in ("rustc", "clang")
    }
    versions.update(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        statsmodels=statsmodels.__version__,
        Rscript=shutil.which("Rscript"),
    )
    cpu = (
        subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if platform.system() == "Darwin"
        else platform.processor() or platform.machine()
    )
    report = {
        "date_utc": datetime.now(UTC).isoformat(),
        "host": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "versions": versions,
        "rust_flags": "-C target-cpu=native, release opt-level=3 fat LTO codegen-units=1",
        "clang_flags": os.environ["CLANG_FLAGS"],
        "datasets": data,
        "empirical": facts,
        "warmups": 2,
        "runs": 9,
        "threads": 1,
        "seed": 2024,
        "prng": "NumPy PCG64",
        "checksum": "arithmetic mean of all output cells via math.fsum",
        "benchmarks": bench,
        "dense_validation": errors,
    }
    readme = ROOT / "README.md"
    results = ROOT / "benchmarks/results.json"
    start = "<!-- measurements -->"
    end = "<!-- /measurements -->"
    before, body = readme.read_text().split(start)
    current, after = body.split(end)
    if os.environ.get("MMRM_RECORD") == "1":
        results.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        readme.write_text(
            before
            + start
            + "\n\n"
            + tables(json.loads(results.read_text()))
            + "\n\n"
            + end
            + after
        )
    else:
        saved = json.loads(results.read_text())
        assert tables(saved) == current.strip(), "README measurement mismatch"
        assert saved["datasets"] == data
        assert tables(dict(saved, empirical=facts)) == current.strip(), (
            "empirical results changed"
        )
        for kind, measurement in bench.items():
            previous = saved["benchmarks"][kind]
            assert measurement["batch_sha256"] == previous["batch_sha256"]
            assert measurement["rows"] == previous["rows"]
            assert measurement["replicates"] == previous["replicates"]
            for name, row in measurement["engines"].items():
                old = previous["engines"][name]
                assert len(old["samples_ns"]) == 9 and min(old["samples_ns"]) > 0
                assert old["checksum_abs_error"] == abs(
                    old["checksum"] - previous["engines"]["rust"]["checksum"]
                )
                assert old["median_ms"] == median(old["samples_ns"]) / 1e6
                assert (
                    old["speedup"]
                    == old["median_ms"] / previous["engines"]["rust"]["median_ms"]
                )
                assert abs(row["checksum"] - old["checksum"]) <= 1e-10
                assert (
                    old["max_abs_error"] <= 1e-10 and old["checksum_abs_error"] <= 1e-10
                )


if __name__ == "__main__":
    main()
