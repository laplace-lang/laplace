"""Measure laplace's CPU and JAX backends on the same models (JAX step 7).

    python benchmarks/jax/bench.py [--models gp,logistic,schools] [--out results.json]

Needs a release build (`cargo build --release -p laplace-sample`), and two
Pythons with laplace-jax's dependencies: `laplace-jax/.venv` (jax for the
CPU) and `laplace-jax/.venv-cuda` (jax[cuda12]), or LAPLACE_JAX_CPU_PYTHON /
LAPLACE_JAX_GPU_PYTHON.

Every configuration runs the same model: the CPU backend the `.stan` file
through BridgeStan, the JAX backend the `.lapsampler`'s `target { }` (the
same log density, written as a Lapis function; JAX step 6 checks the
two agree). Wall time is the whole command, as a user sees it: start-up,
JIT compilation, warmup, sampling and writing the CSVs (the Stan model's
C++ build is done once beforehand and cached, so it is not counted).
`overhead` is the wall time of the same command with 10 warmup and 10
sampling iterations: start-up and compilation. ESS is the smallest bulk
effective sample size over the parameters, rank-normalized and split
(Vehtari et al. 2021), pooled over the chains; R-hat the largest.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BIN = REPO / "target" / "release" / "laplace-sample"
CPU_PY = os.environ.get("LAPLACE_JAX_CPU_PYTHON", str(REPO / "laplace-jax/.venv/bin/python"))
GPU_PY = os.environ.get("LAPLACE_JAX_GPU_PYTHON", str(REPO / "laplace-jax/.venv-cuda/bin/python"))

# (label, backend, kernel, chains, python, draws, precision)
CONFIGS = [
    ("CPU backend, nuts", "cpu", "nuts", 4, None, 1000, "float64"),
    ("CPU backend, mala", "cpu", "mala", 4, None, 1000, "float64"),
    ("JAX on the CPU, mala", "jax", "mala", 4, CPU_PY, 1000, "float64"),
    ("JAX on the CPU, mala", "jax", "mala", 64, CPU_PY, 1000, "float64"),
    ("JAX on the GPU, mala", "jax", "mala", 4, GPU_PY, 1000, "float64"),
    ("JAX on the GPU, mala", "jax", "mala", 64, GPU_PY, 1000, "float64"),
    ("JAX on the GPU, mala", "jax", "mala", 1024, GPU_PY, 200, "float64"),
    ("JAX on the GPU, mala, float32", "jax", "mala", 64, GPU_PY, 1000, "float32"),
    ("JAX on the GPU, mala, float32", "jax", "mala", 1024, GPU_PY, 200, "float32"),
]

# Data sets that reuse another model's files.
FILES = {"logistic_big": "logistic"}


# ---- diagnostics ---------------------------------------------------------------


def _autocov(x):
    """Autocovariance of each row of x, by FFT."""
    n = x.shape[1]
    f = np.fft.rfft(x - x.mean(axis=1, keepdims=True), n=2 * n, axis=1)
    ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :n]
    return ac / n


def _ess(x):
    """Stan's ESS of chains x (chains x draws), Geyer's monotone sequence."""
    m, n = x.shape
    acov = _autocov(x)
    chain_mean = x.mean(axis=1)
    mean_var = np.mean(acov[:, 0]) * n / (n - 1)
    var_plus = mean_var * (n - 1) / n
    if m > 1:
        var_plus += np.var(chain_mean, ddof=1)
    rho = np.zeros(n)
    rho[0] = 1.0
    t = 1
    rho_even, rho_odd = 1.0, 1 - (mean_var - np.mean(acov[:, 1])) / var_plus
    rho[1] = rho_odd
    while t < n - 4 and rho_even + rho_odd > 0:
        rho_even = 1 - (mean_var - np.mean(acov[:, t + 1])) / var_plus
        rho_odd = 1 - (mean_var - np.mean(acov[:, t + 2])) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t + 1], rho[t + 2] = rho_even, rho_odd
        t += 2
    last = t - 1
    for k in range(1, (last - 1) // 2 + 1):  # monotone
        i = 2 * k - 1
        if rho[i] + rho[i + 1] > rho[i - 2] + rho[i - 1]:
            rho[i], rho[i + 1] = (rho[i - 2] + rho[i - 1]) / 2, (rho[i - 2] + rho[i - 1]) / 2
    tau = -1 + 2 * np.sum(rho[: max(last, 1) + 1])
    return m * n / max(tau, 1 / np.log10(m * n))


def _split_z(x):
    half = x.shape[1] // 2
    s = np.concatenate([x[:, :half], x[:, half : 2 * half]], axis=0)
    r = rankdata(s, method="average").reshape(s.shape)
    return ndtri((r - 3 / 8) / (s.size + 1 / 4))


def _rhat(z):
    m, n = z.shape
    w = np.mean(np.var(z, axis=1, ddof=1))
    b = n * np.var(z.mean(axis=1), ddof=1)
    return np.sqrt(((n - 1) / n * w + b / n) / w)


def diagnostics(draws):
    """draws: chains x draws x params -> (min bulk ESS, max R-hat)."""
    ess, rhat = [], []
    for j in range(draws.shape[2]):
        z = _split_z(draws[:, :, j])
        ess.append(_ess(z))
        rhat.append(_rhat(z))
    return float(min(ess)), float(max(rhat))


def read_draws(out_dir: Path):
    chains = []
    for f in sorted(out_dir.glob("*.csv")):
        lines = [l for l in f.read_text().splitlines() if l and not l.startswith("#")]
        names = lines[0].split(",")
        keep = [i for i, n in enumerate(names) if not n.endswith("__")]
        rows = np.array([[float(v) for v in l.split(",")] for l in lines[1:]])
        chains.append(rows[:, keep])
    return np.stack(chains)


# ---- runs ----------------------------------------------------------------------


def command(model, backend, kernel, chains, warmup, draws, out_dir, precision):
    m = HERE / "models"
    files = FILES.get(model, model)
    cmd = [str(BIN), "sample", "--data", str(HERE / "data" / f"{model}.json")]
    if backend == "cpu":
        cmd += [str(m / f"{files}.stan"), "--sampler", kernel]
    else:
        cmd += ["--backend", "jax", "--sampler", str(m / f"{files}.lapsampler")]
        cmd += ["--precision", precision]
    cmd += ["--chains", str(chains), "--warmup", str(warmup), "--draws", str(draws)]
    cmd += ["--seed", "20261209", "--output-dir", str(out_dir)]
    return cmd


def run(model, cfg, warmup, draws, work: Path):
    label, backend, kernel, chains, py, _, precision = cfg
    device = "gpu" if py == GPU_PY else "cpu"
    out = work / f"{model}-{backend}-{kernel}-{chains}-{device}-{precision}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "laplace-jax" / "src")
    env["LAPLACE_JAX_CACHE"] = str(work / "jax-cache")
    if py:
        env["LAPLACE_PYTHON"] = py
    t0 = time.perf_counter()
    p = subprocess.run(
        command(model, backend, kernel, chains, warmup, draws, out, precision),
        env=env,
        capture_output=True,
        text=True,
    )
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{model} {label} x{chains}: {p.stderr[-2000:]}")
    return wall, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gp,logistic,logistic_big,schools")
    ap.add_argument("--out", default=str(HERE / "results.json"))
    ap.add_argument("--work", default=str(HERE / "work"))
    args = ap.parse_args()
    work = Path(args.work)
    # Programs compiled by an earlier benchmark would make "first" too fast.
    shutil.rmtree(work / "jax-cache", ignore_errors=True)
    if not (HERE / "data").is_dir():
        subprocess.run([sys.executable, str(HERE / "make_data.py")], check=True)
    results = []
    for model in args.models.split(","):
        # Build (and cache) the Stan model first: its compile is not counted.
        run(model, CONFIGS[1], 10, 10, work)
        for cfg in CONFIGS:
            label, backend, kernel, chains, py, draws, precision = cfg
            # Twice: the first compiles the JAX program, the second finds it
            # in the cache, as the full run does.
            first, _ = run(model, cfg, 10, 10, work)
            again, _ = run(model, cfg, 10, 10, work)
            wall, out = run(model, cfg, 1000, draws, work)
            ess, rhat = diagnostics(read_draws(out))
            shutil.rmtree(out, ignore_errors=True)
            r = {
                "model": model,
                "config": label,
                "precision": precision,
                "chains": chains,
                "draws": draws,
                "wall_s": round(wall, 2),
                "first_s": round(first, 2),
                "again_s": round(again, 2),
                "min_ess": round(ess, 1),
                "max_rhat": round(rhat, 4),
                "ess_per_s": round(ess / wall, 1),
                "ess_per_s_first": round(ess / (wall + first - again), 1),
            }
            print(json.dumps(r), flush=True)
            results.append(r)
    Path(args.out).write_text(json.dumps(results, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
