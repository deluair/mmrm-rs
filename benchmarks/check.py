"""Independent dense Gaussian likelihood, finite-difference KR and kernel timing."""
import csv
import json
import platform
import subprocess
import time
from pathlib import Path
from statistics import median

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.linalg import block_diag, inv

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
        return np.exp(2*x[0] - np.exp(x[1])*abs(t[:, None]-t))
    if kind == "cs":
        rho = (n/(1+np.exp(-x[1]))-1)/(n-1)
        return np.exp(2*x[0])*np.where(lag == 0, 1, rho)
    if kind == "toep":
        # Partial correlations via conditioning on intervening visits.
        r = [1., np.tanh(x[1])]
        for a in x[2:]:
            v = np.array(r[1:])
            b = np.linalg.solve(scipy.linalg.toeplitz(r[:-1]), v)
            r.append(b @ v[::-1] + np.tanh(a)*(1-b @ v))
        return np.exp(2*x[0])*scipy.linalg.toeplitz(r)
    s = np.exp(x[:-1])
    return np.outer(s, s)*np.tanh(x[-1])**lag


def parity():
    with (ROOT/"benchmarks/Orthodont.csv").open() as f:
        records = list(csv.DictReader(f))
    times = np.array([8., 10., 12., 14.])
    for method in ("ml", "reml"):
        groups = {}
        rows = []
        for i, a in enumerate(records):
            if i % 17 == 3:
                continue
            j = (int(a["age"])-8)//2
            groups.setdefault(a["Subject"], []).append(j)
            rows.append([a["Subject"], j, float(a["distance"]), 1, int(a["age"])-11,
                         int(a["Sex"] == "Male")])
        data = "".join(",".join(map(str, row))+"\n" for row in rows)
        y = np.array([row[2] for row in rows])
        X = np.array([row[3:] for row in rows])
        for kind in ("un", "toep", "ar1", "arh1", "cs", "sp"):
            output = subprocess.check_output(
                [BIN/"mmrm", "fit", kind, method, "8,10,12,14", "0,1,0"],
                input=data, text=True)
            result = {k: json.loads(v) for k, v in
                      (line.split("=") for line in output.splitlines())}
            x = np.array(result["theta"])

            def V(z):
                a = covariance(kind, z, times)
                return block_diag(*(a[np.ix_(g, g)] for g in groups.values()))

            # Independently optimize the dense likelihood from a unit-scale start.
            def objective(z):
                try:
                    mat = V(z)
                    factor = scipy.linalg.cho_factor(mat)
                    bx = scipy.linalg.cho_solve(factor, X)
                    info = X.T @ bx
                    coef = np.linalg.solve(info, bx.T @ y)
                    res = y-X @ coef
                    value = 2*np.log(factor[0].diagonal()).sum()
                    value += res @ scipy.linalg.cho_solve(factor, res)
                    if method == "reml":
                        value += np.linalg.slogdet(info)[1]
                    return value/2
                except (ValueError, np.linalg.LinAlgError):
                    return 1.e30

            opt = minimize(objective, np.zeros_like(x), method="BFGS",
                           options={"gtol": 1e-5})
            np.testing.assert_allclose(opt.fun, objective(x), atol=2e-6, rtol=0)
            np.testing.assert_allclose(opt.x, x, atol=3e-4, rtol=0)
            v = V(x)
            np.testing.assert_allclose(covariance(kind, x, times).ravel(), result["cov"], atol=1e-10)
            b = inv(v)
            z = b @ X
            phi = inv(X.T @ z)
            beta = phi @ z.T @ y
            p = b - z @ phi @ z.T
            re = method == "reml"
            ll = np.linalg.slogdet(v)[1] + y @ p @ y
            if re:
                ll -= np.linalg.slogdet(phi)[1]
            ll = -.5*(ll+(len(y)-3*re)*np.log(2*np.pi))
            np.testing.assert_allclose(ll, result["ll"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(beta, result["beta"], atol=1e-9)
            steps = np.eye(len(x))*0.00015
            d = np.array([(V(x+h)-V(x-h))/0.0003 for h in steps])
            proj = p if re else b
            score = np.einsum("ij,kij->k", np.outer(p@y, p@y)-proj, d)/2
            pd = proj @ d
            w = inv(np.einsum("kij,lji->kl", pd, pd)/2)
            if not score @ w @ score < 1e-9:
                raise ValueError((kind, score))
            u = z @ phi[:, 1]
            grad = u @ d @ u
            df = 2*phi[1, 1]**2/(grad @ w @ grad)
            np.testing.assert_allclose([df, phi[1, 1]], [result["df"], result["variance"]], rtol=2e-6)
            if re:
                du = d @ u
                q = du @ p @ du.T
                for i, h in enumerate(steps):
                    for j, k in enumerate(steps):
                        dd = (V(x+h+k)-V(x+h-k)-V(x-h+k)+V(x-h-k))/0.0003**2
                        q[i, j] -= (u @ dd @ u)/4
                kr = phi[1, 1]+2*(w*q).sum()
                np.testing.assert_allclose(kr, result["kr_variance"], rtol=2e-6)
    print("SciPy dense parity passed for 12 fits")


def native(exe):
    lines = subprocess.check_output([BIN/exe], text=True).splitlines()
    return [(int(t), float(s)) for t, s in map(str.split, lines)]


def numpy_runs():
    n = 8
    mean = np.arange(n)/8
    lower = np.tril(np.broadcast_to((np.arange(n)+1)/32, (n,n))).copy()
    np.fill_diagonal(lower, 1)
    data = ((np.arange(512*n*512)*73 % 1021-510.)/256).reshape(512,n,512)
    out = np.empty_like(data)
    runs = []
    for i in range(13):
        start = time.perf_counter_ns()
        np.matmul(lower, data, out=out)
        out += mean[:, None]
        elapsed = time.perf_counter_ns()-start
        if i >= 2:
            runs.append((elapsed, float(np.square(out).sum())))
    return runs


def main():
    parity()
    runs = dict(rust=native("kernel"), clang=native("reference"), numpy=numpy_runs())
    checks = {s for seq in runs.values() for _, s in seq}
    if len(checks) != 1 or any(len(seq) != 11 for seq in runs.values()):
        raise ValueError(runs)
    med = {k: median(t for t, _ in v) for k, v in runs.items()}
    versions = {k: subprocess.check_output([k, "--version"], text=True).splitlines()[0]
                for k in ("rustc", "clang")}
    versions.update(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    cpu = (subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
           if platform.system() == "Darwin" else platform.processor() or platform.machine())
    report = dict(host=platform.platform(), cpu=cpu, versions=versions,
                  workload="512 blocks of 8 coordinates by 512 draws, affine triangular transform",
                  warmups=2, samples_ns={k:[t for t,_ in v] for k,v in runs.items()},
                  median_ns=med, speedup={k:t/med["rust"] for k,t in med.items()},
                  checksum={k:v[0][1] for k,v in runs.items()})
    print(med, report["speedup"])
    (ROOT/"benchmarks/results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
