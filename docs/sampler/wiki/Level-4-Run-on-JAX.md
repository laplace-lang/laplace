# Level 4: run on JAX (GPU)

> **Experimental in laplace 0.5.0.** Draft wiki page. The CPU backend (and
> Stan's NUTS through CmdStan) stays the default way to run a model.

`laplace sample --backend jax` runs every chain at once in one compiled JAX
program: the kernel, the log density and its gradient. On a GPU, tens of
chains cost little more than a few; past that, the model's size decides. Kernels are the
same `.lapkernel` files as on the CPU backend; the model is written in
laplace's own language (a `target { }`), as a JAX function, or, for testing
only, taken from a Stan model.

This page covers installing it, writing a model for it, sharing models as
packages, and what to expect from it. [Performance](#performance) has
measured numbers: read it before moving a model to a GPU.

## Install

The JAX backend runs in Python: it needs JAX and the `laplace-jax` runtime
at the compiler's version.

```sh
pip install "laplace-jax==0.5.0" jax                 # CPU
pip install "laplace-jax==0.5.0" "jax[cuda12]"       # NVIDIA GPU
```

Until the runtime is on PyPI, install it from the release tag:
`pip install "laplace-jax @ git+https://github.com/laplace-lang/laplace@v0.5.0#subdirectory=laplace-jax"`.

laplace runs `$LAPLACE_PYTHON` (else `python3`). With a virtual environment:

```sh
export LAPLACE_PYTHON=~/.venvs/jax/bin/python
```

JAX also runs on the CPU, so everything on this page works without a GPU,
only more slowly.

## A model in laplace's language: `target { }`

The model is an ordinary lapkernel function returning the log density, in a
`.lapkernel` file that holds only functions:

```lapkernel
// regression.lapkernel
functions {
  real regression(matrix X, vector y, real alpha, vector beta, real sigma) {
    return normal_lpdf(y | X * beta + rep_vector(alpha, rows(X)), sigma)
           + normal_lpdf(alpha | 0, 5) + normal_lpdf(beta | 0, 1)
           + exponential_lpdf(sigma | 1);
  }
}
```

A `.lapsampler` binds it to data and parameters, and picks the kernel:

```lapsampler
sampler fit {
  target {
    data       { int<lower=1> N; int<lower=1> K; matrix[N, K] X; vector[N] y; }
    parameters { real alpha; vector[K] beta; real<lower=0> sigma; }
    log_density = ./regression.lapkernel::regression(X, y, alpha, beta, sigma);
  }
  kernel { rest : mala(); }
}
```

```sh
laplace sample --sampler fit.lapsampler --backend jax --data data.json --chains 256
```

- **Data** is CmdStan-style JSON (`cmdstanr::write_stan_json`), checked
  against the declarations before anything compiles. Types: `int`, `real`,
  `vector[n]`, `matrix[r, c]` and `array[] T` of those. Sizes are int
  expressions of earlier data.
- **Parameters** are `real`, `vector[n]` and `matrix[r, c]`, each with
  `<lower=...>`, `<upper=...>` or both. The transforms are Stan's, so the
  unconstrained scale, the log density and the CSV columns (`beta.1`,
  `m.1.2`) are those of the same model written in Stan.
- **`log_density = f(...)`** passes data and parameter names, nothing else.
  `f` is in a local file (`./file.lapkernel::f`, which also sees the shared
  functions of the files beside it) or a model package (`pkg::f`, below).
- **The kernel** is one line: `rest : <kernel>` or `rest : adapt(<kernel>,
  ...)`, where the kernel is `rwm`, `mala`, or a `.lapkernel` marked `: jax`.
  The built-ins adapt their step size and metric in warmup.

### What a target function may do

The function, and every function it calls, is checked as JAX runs it:

- **No random numbers** (`*_rng`) and nothing from the sampler (`q`, `lp`,
  `log_density()`, ...): a log density is a plain function of its arguments.
- **No `while`, `break` or `continue`**: JAX cannot differentiate through
  them. A `for` loop over a data range is fine, but a warning: write the
  vectorized form (`normal_lpdf(y | mu, sigma)` over a vector, not a loop
  of scalar calls). On a GPU a loop over observations is typically 10-100x
  slower.
- **`if` evaluates both branches** when its condition depends on a
  parameter. A branch that is NaN or infinite where it is not taken still
  poisons the gradient: compute a safe value first (for example
  `sqrt(fmax(x, 1e-12))`).
- **NaN is `-inf`.** On the JAX backend an invalid argument to a built-in
  (a negative scale) is NaN rather than an error, and a target's NaN log
  density counts as `-inf`: the proposal is rejected.

The built-ins a model can use, with the Gaussian-process covariances and
the linear algebra, are listed in
[kernel functions](../kernel-functions.md). Each is checked against Stan's
own function.

## Other targets

- **A JAX function:** `--target file.py:logdensity`, a function of the
  unconstrained parameter vector. The module names its parameters with
  `PARAM_NAMES = [...]` (the CSV columns) or gives `DIM = n`.
- **A Stan model:** `laplace sample model.stan --backend jax` runs it
  through BridgeStan on the CPU, with a warning. Every evaluation leaves
  JAX, so there is no speedup: this exists to test kernels.

## Model packages

Models are shared as packages of their own kind, apart from kernel
packages and Stan function libraries. They are added, locked and
published like any other package.

```sh
laplace new model gp_regression --package gp   # scaffolds gp/
cd gp && laplace test                          # runs its tests on JAX
```

```text
gp/
  laplace.toml              kind = "models", laplace = ">=0.5"
  models/gp_regression.lapkernel
  tests/gp_regression.test.toml
  README.md
```

- `models/*.lapkernel` hold functions only (a kernel there is an error:
  kernels go in a kernel package). Every function of every file is
  available as `gp::<function>`; a file's name is not part of it.
- A project uses it with `laplace add gp ...` and

  ```lapsampler
  sampler fit {
    library { import gp; }
    target {
      ...
      log_density = gp::gp_regression(x, y, rho, alpha, sigma);
    }
    kernel { rest : mala(); }
  }
  ```

- `laplace doc gp` lists its functions with the first line of their doc
  comments; `laplace doc gp::gp_regression` shows one function's
  signature and comment.
- A kernel package's shared functions can also be named by a target
  (`langevin::helper`), but a model belongs in a model package, where
  `laplace search` and `laplace doc` show it as one.
- A Stan model cannot import a model package, and a Stan function library
  cannot depend on one: their functions are lapkernel, not Stan.

### Tests

A test is a value: a function of the package, the arguments to call it
with, and the value it must return, computed by something independent
(Stan, SciPy, a derivation by hand).

```toml
# tests/gp_regression.test.toml
[[case]]
name = "matches scipy at a typical point"
function = "gp_regression"
expected = -6.699231683277828
args = { x = [0.0, 0.7, 1.5, 2.2], y = [0.3, -0.1, 0.8, 0.5], rho = 1.2, alpha = 0.9, sigma = 0.4 }

[[case]]
name = "a negative length scale is outside the support"
function = "gp_regression"
expected = -inf
args = { x = [0.0, 0.7], y = [0.3, -0.1], rho = -1.0, alpha = 0.9, sigma = 0.4 }
```

- `args` names every parameter: an `int` is an integer, a `real` a number
  (`inf`, `-inf` and `nan` are TOML numbers), a `vector` an array of
  numbers, a `matrix` an array of rows, an `array[] T` an array of T.
- `expected` is compared relative to `max(1, |expected|)`, to `tolerance`
  (default 1e-8). `-inf` also accepts NaN (a target's `-inf`).
- Where the value is finite, the **gradient** with respect to every
  `real`, `vector` and `matrix` argument must be finite and agree with
  central finite differences (to 1e-6). That catches a function JAX cannot
  differentiate (a `sqrt` at 0, a NaN in an untaken branch). Set
  `gradient = false` on a case whose point sits on a kink.

```text
$ laplace test
testing gp 0.1.0: 3 cases from 1 file on the JAX backend (jax 0.12.1, cpu)
  ok    tests/regression.test.toml: matches scipy at a typical point -- value off by 5.3e-16, gradient agrees with finite differences
  ok    tests/regression.test.toml: matches scipy with a short length scale -- value off by 1.9e-16, gradient agrees with finite differences
  ok    tests/regression.test.toml: a negative length scale is outside the support -- -inf, as expected
coverage: every function of `gp` is reached by a case (2)
3 passed, 0 failed
```

A function is **covered** when a case calls it, or a function a case calls
reaches it. `--require-coverage` fails on an uncovered function;
`laplace release` and `laplace publish` require full coverage and passing
tests, as for function libraries. `--filter <text>` runs the cases whose
name contains it.

In a kernel package, `laplace test` runs each kernel's must-pass sampler
tests (`laplace sampler test <kernel> --tier must-pass`).

## Precision

The JAX backend computes in float64 by default, like the CPU backend.
Consumer GPUs run float64 at 1/32 to 1/64 of their float32 rate, so a
kernel can declare that it tolerates single precision,
`kernel k : jax(float32) { ... }`, and a run can ask for it with
`--precision float32`. Neither alone switches anything; the precision is
recorded in the CSV header. The shipped `rwm` tolerates float32; `mala`
and HMC-style kernels (which call `leapfrog`) do not.

## Performance

Measured on a laptop: an AMD Ryzen 7 7435HS (8 cores) and an NVIDIA
GeForce RTX 4050 Laptop GPU (6 GB), laplace 0.5.0, JAX 0.12.1, float64.
Each model is written once in Stan (run by the CPU backend through
BridgeStan) and once as a `target { }` (the JAX backend); step 6 checks
the two give the same log density. 1,000 warmup iterations and 1,000
draws per chain (200 draws for 1,024 chains). **Wall** is the whole
command: start-up, compilation, warmup, sampling and the CSVs. **ESS** is
the smallest bulk effective sample size over the parameters, pooled over
the chains; **ESS/s** is ESS over wall time, the number that matters.
**ESS/s after start-up** leaves out a fixed cost (the same command with 10
iterations), so it shows the rate of a long run. One run each; expect tens
of percent between runs. The scripts are in `benchmarks/jax/`.

**Gaussian-process regression, 100 points, 3 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up + compile (s) | Min ESS | Max R-hat | ESS/s | ESS/s after start-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 4.30 | 2.78 | 1,522 | 1.000 | 354 | -- |
| CPU backend, mala | 4 | 0.87 | 0.02 | 392 | 1.014 | 449 | -- |
| JAX on the CPU, mala | 4 | 6.84 | 2.86 | 424 | 1.013 | 62 | 106 |
| JAX on the CPU, mala | 64 | 65.44 | 3.67 | 7,519 | 1.009 | 115 | 122 |
| JAX on the GPU, mala | 4 | 7.69 | 5.79 | 375 | 1.006 | 49 | 197 |
| JAX on the GPU, mala | 64 | 15.67 | 6.20 | 7,842 | 1.009 | 500 | 828 |
| JAX on the GPU, mala | 1024 x 200 | 93.08 | 7.92 | 17,612 | 1.045 | 189 | 207 |

**Logistic regression, 5,000 observations, 26 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up + compile (s) | Min ESS | Max R-hat | ESS/s | ESS/s after start-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 3.17 | 0.68 | 4,779 | 1.000 | 1,508 | -- |
| CPU backend, mala | 4 | 0.48 | 0.04 | 226 | 1.015 | 472 | -- |
| JAX on the CPU, mala | 4 | 3.35 | 2.62 | 227 | 1.024 | 68 | 311 |
| JAX on the CPU, mala | 64 | 5.61 | 2.47 | 4,158 | 1.014 | 742 | 1,324 |
| JAX on the GPU, mala | 4 | 4.87 | 4.70 | 222 | 1.030 | 46 | 1,308 |
| JAX on the GPU, mala | 64 | 8.42 | 5.86 | 4,116 | 1.015 | 489 | 1,608 |
| JAX on the GPU, mala | 1024 x 200 | 26.95 | 6.38 | 9,976 | 1.071 | 370 | 485 |

**Eight schools, non-centred, 10 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up + compile (s) | Min ESS | Max R-hat | ESS/s | ESS/s after start-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 0.02 | 0.01 | 1,798 | 1.002 | 73,630 | -- |
| CPU backend, mala | 4 | 0.02 | 0.01 | 532 | 1.014 | 34,682 | -- |
| JAX on the CPU, mala | 4 | 4.45 | 4.11 | 288 | 1.014 | 65 | 846 |
| JAX on the CPU, mala | 64 | 5.75 | 5.35 | 4,898 | 1.011 | 852 | 12,245 |
| JAX on the GPU, mala | 4 | 2.96 | 2.88 | 303 | 1.008 | 102 | 3,786 |
| JAX on the GPU, mala | 64 | 3.38 | 3.16 | 4,975 | 1.011 | 1,473 | 22,614 |
| JAX on the GPU, mala | 1024 x 200 | 4.26 | 3.07 | 11,033 | 1.064 | 2,588 | 9,271 |

What this says, on this machine:

- **The CPU backend is faster here, in ESS per second, for every model.**
  Its NUTS is the best choice for all three: 354, 1,508 and 73,630 ESS/s.
  The best JAX configuration reaches 500 (the GP, 64 chains on the GPU),
  742 (logistic, 64 chains of JAX on the *CPU*) and 2,588.
- **Start-up and compilation cost 3-8 s** on every JAX run (Python, JAX,
  XLA compiling the program). A small model, like eight schools, finishes
  on the CPU backend before JAX has started.
- **Many chains are nearly free, up to a point.** On the GPU, 64 chains
  take about twice as long as 4 and give about 20 times the ESS. At 1,024
  chains the GP's 100 x 100 Cholesky per chain and step saturates the GPU:
  more ESS, but at a lower rate. Short chains also need their warmup:
  with 200 draws each, R-hat is 1.05-1.07.
- **A consumer GPU is slow in float64**: the RTX 4050 runs it at 1/64 of
  its float32 rate. Data-centre GPUs (A100, H100) run float64 at half
  rate, so they should do far better on the same programs; we have not
  measured one. A kernel that tolerates float32 (`--precision float32`)
  is the other way out on a consumer GPU.
- **Kernel for kernel, JAX catches up as the model grows.** For the same
  `mala`, the GPU's long-run rate is 828 ESS/s against the CPU backend's
  462 on the GP, and 1,608 against 513 on the logistic regression. The gap
  to the CPU backend is the CPU's NUTS, which does not run on JAX yet.

So, today: use the JAX backend for many chains of a large model, on a
data-centre GPU or with a float32 kernel, or to run a model written in
laplace's language; keep small and medium models, and few chains, on the
CPU backend. Quote ESS per second, never draws per second: draws are cheap
on a GPU, effective draws are not.

## Limits in this release

- A target runs only on the JAX backend (the CPU backend has no automatic
  differentiation). JAX runs on a CPU too.
- One kernel line; no blocks of parameters with different kernels, no
  `population { }`, no `init { optimize }` with a target.
- Parameter constraints: `lower`, `upper`, both. `simplex`,
  `cholesky_factor_corr` (and with it `lkj_corr_cholesky`), `ordered` and
  the covariance types come later.
- NUTS does not run on the JAX backend yet; `rwm`, `mala` and `: jax`
  `.lapkernel` kernels (HMC, MCLMC, ...) do.
- Shapes are fixed when the program compiles. New data with new shapes
  compiles again, automatically.
