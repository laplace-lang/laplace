# Level 4: run on JAX (GPU)

> **Experimental.** Written for laplace 1.0. The CPU backend (and
> Stan's NUTS through CmdStan) stays the default way to run a model.

`laplace sample --backend jax` runs every chain at once in one compiled JAX
program: the kernel, the log density and its gradient. On a GPU, tens of
chains cost little more than a few; past that, the model's size decides. Kernels are the
same `.lapis` files as on the CPU backend; the model is written in
laplace's own language (a `target { }`), as a JAX function, or, for testing
only, taken from a Stan model.

This page covers installing it, writing a model for it, sharing models as
packages, and what to expect from it. [Performance](#performance) has
measured numbers: read it before moving a model to a GPU.

## Install

The JAX backend runs in Python: it needs JAX and the `laplace-jax` runtime
at the compiler's version.

```sh
pip install "laplace-jax==1.0.0" jax                 # CPU
pip install "laplace-jax==1.0.0" "jax[cuda12]"       # NVIDIA GPU
```

Until the runtime is on PyPI, install it from the release tag:
`pip install "laplace-jax @ git+https://github.com/laplace-lang/laplace@v1.0.0#subdirectory=laplace-jax"`.

laplace runs `$LAPLACE_PYTHON` (else `python3`). With a virtual environment:

```sh
export LAPLACE_PYTHON=~/.venvs/jax/bin/python
```

JAX also runs on the CPU, so everything on this page works without a GPU,
only more slowly.

## A model in laplace's language: `target { }`

The model is an ordinary function returning the log density, written in
Lapis (the language of kernels, [Level 3](Level-3-Write-kernels.md)), in a
`.lapis` file that holds only functions:

```lapis
// regression.lapis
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
    log_density = ./regression.lapis::regression(X, y, alpha, beta, sigma);
  }
  kernel { rest : mala(); }
}
```

```sh
laplace sample --sampler fit.lapsampler --backend jax --data data.json --chains 256
```

- **Data** is CmdStan-style JSON (`cmdstanr::write_stan_json`), checked
  against the declarations before anything compiles. Types: `int`, `real`,
  `vector[n]`, `matrix[r, c]`, and arrays of those: `array[N] T`, or
  `array[] T` to take the length from the data. Sizes are int
  expressions of earlier data. For large data give `--data` an `.npz` or a
  directory of `.npy` files ([Level 1](Level-1-Pick-a-sampler.md)): NumPy
  loads them, so the numbers never pass through text, and a directory is
  memory-mapped.
- **Parameters** are `real`, `vector[n]` and `matrix[r, c]`, each with
  `<lower=...>`, `<upper=...>` or both. The transforms are Stan's, so the
  unconstrained scale, the log density and the CSV columns (`beta.1`,
  `m.1.2`) are those of the same model written in Stan.
- **Non-centred parameters**: `vector<offset=mu, multiplier=tau>[J] theta;`
  samples `(theta - mu) / tau`, while your function sees `theta`. An offset
  or multiplier may use data and the real parameters declared before it.
- **Constrained vectors and matrices**: `simplex[K]`, `ordered[K]` and
  `positive_ordered[K]` reach the function as a `vector`, and
  `cholesky_factor_corr[K]` as a `matrix`. The log Jacobians are added for
  you. Their usual densities are built in: `dirichlet_lpdf(s | a)`,
  `ordered_logistic_lpmf(y | eta, c)` and `lkj_corr_cholesky_lpdf(L | 2)`.
- **`log_density = f(...)`** passes data and parameter names, nothing else.
  `f` is in a local file (`./file.lapis::f`, which also sees the shared
  functions of the files beside it) or a model package (`pkg::f`, below).
- **The kernel** is one line: `rest : <kernel>` or `rest : adapt(<kernel>,
  ...)`, where the kernel is `rwm`, `mala`, or a `.lapis` marked `: jax`.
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
  laplace.toml              kind = "models", laplace = ">=0.7"
  models/gp_regression.lapis
  tests/gp_regression.test.toml
  README.md
```

- `models/*.lapis` hold functions only (a kernel there is an error:
  kernels go in a kernel package). A function written `pub real f(...)`
  is available as `gp::f`, whichever file it is in; the others are the
  package's own helpers.
- A model package can depend on other model and kernel packages (`laplace
  add` inside it) and call their `pub` functions after `library { import
  feats }` at the top of the file.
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

- `laplace doc gp` lists its `pub` functions with the first line of their doc
  comments; `laplace doc gp::gp_regression` shows one function's
  signature and comment.
- A kernel package's `pub` functions can also be named by a target
  (`langevin::helper`), but a model belongs in a model package, where
  `laplace search` and `laplace doc` show it as one.
- A Stan model cannot import a model package, and a Stan function library
  cannot depend on one: their functions are Lapis, not Stan.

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

## Stacks of matrices

A layer of a Bayesian neural network, or a model with one small matrix per
group, multiplies many matrices at once. Over an `array[B] matrix[M, K]`,
`batch_multiply(A, B)` gives every `A[i] * B[i]` as one batched product on
the device; either side may be one matrix shared by all. `batch_crossprod`
and `batch_transpose` do the same for `A[i]' * B[i]` and `A[i]'`.

## Big data: batched targets and stochastic gradients

A model with very many observations can let a kernel read a random batch
of them each step instead of all of them. The target says which data is
split into observations, and names its density in two parts:

```
sampler lr {
  target {
    data {
      int<lower=1> N;
      int<lower=1> D;
      batch(100) { matrix[N, D] X; vector[N] y; }
    }
    parameters { vector[D] beta; }
    log_prior = ./model.lapis::prior(beta);
    log_likelihood = ./model.lapis::lik(X, y, beta);
  }
  kernel { rest : sgld(); }
}
```

- **`batch(n) { ... }`** inside `data { }` declares the batched data, split
  along its first axis: the rows of a matrix, the elements of a vector or
  an array. Every variable in it must have the same length (the number of
  observations, N). `n` is the batch size; `--set batch_size=...`
  overrides it.
- **`log_prior`** takes no batched data. **`log_likelihood`** takes some,
  and must be a *sum over the observations*: on a batch of n it is scaled
  by N / n, and anything in it that is not per observation (a constant, a
  term in the parameters alone) is scaled too. Put such terms in the prior.
- The density on the whole data is `log_prior + log_likelihood`, so every
  other kernel (`mala`, `rwm`, your own) runs on a batched target exactly,
  reading all the data each step.
- Batches are drawn uniformly **with replacement**, a new one each step
  (one per step, shared by every evaluation in it). With n = N the batch
  is the whole data in order, and the estimate is exact.

### `sgld` and `sghmc`

Two stochastic-gradient kernels ship with the JAX backend: `sgld`
(Welling and Teh 2011) and `sghmc` (Chen, Fox and Guestrin 2014), both
with a diagonal preconditioner and both `: jax(float32)`. They have no
accept test while sampling: each step costs one batch gradient, and the
chain is *approximate*.

- **`noise`** (default 0.1) sets the error: the batch gradient's noise
  widens the posterior variance by about `1 + noise`. The step size follows
  from it and from N / n, so a smaller `noise`, or a smaller batch, means
  smaller steps and slower mixing: `sgld` needs about `N / (2 n noise)`
  steps per independent draw along each well-preconditioned direction, and
  more along correlated ones (the preconditioner is diagonal).
- **`friction`** (`sghmc` only, default 1).
- **Warmup** learns the preconditioner (the log density's curvature, from
  probes on each step's batch) and moves the chains to the posterior with
  steps that shrink to the sampling step. It costs three batch gradients
  per step. Give it at least 1,000 iterations.
- **`lp__`** in the CSV is the log density estimated on that step's batch,
  not the exact one; the header says so (`# lp__ = batch estimate (50 of
  2000)`). `stepsize__` is empty: nothing is adapted by name.

```sh
laplace sample --sampler lr.lapsampler --backend jax --data lr.json \
  --chains 8 --warmup 2000 --draws 200000 --thin 50
```

When does it pay? Each step reads n observations instead of N, but needs
about N / n times more steps for the same effective draws, so the cost
per effective draw is roughly that of a full-data method. What changes is
the time to a first usable answer, when one full gradient takes seconds.
Memory does not change in this release: the whole data is loaded onto the
device, and each step gathers its batch from it. Otherwise `mala` or an
HMC kernel on the full data is exact and usually as fast. laplace's own test runs both kernels on a
linear regression with a known posterior (2,000 observations, batches of
50, correlations down to -0.7): 200,000 steps per chain, 8 chains, about
6 s on a laptop CPU for both; means within 0.02 posterior sd and sds
within 3% of the exact ones.

A kernel of your own reads batches by declaring
`kernel k : jax uses batches { ... }` ([Level 3](Level-3-Write-kernels.md)).

## Precision

The JAX backend computes in float64 by default, like the CPU backend.
Consumer GPUs run float64 at 1/32 to 1/64 of their float32 rate, so a
kernel can declare that it tolerates single precision,
`kernel k : jax(float32) { ... }`, and a run can ask for it with
`--precision float32`. Neither alone switches anything; the precision is
recorded in the CSV header.

```sh
laplace sample --sampler fit.lapsampler --backend jax --data d.json --chains 1024 --precision float32
```

- **Which kernels.** The shipped `rwm` and `mala` tolerate float32: both
  end in a Metropolis-Hastings step, which keeps the chain exact for the
  log density it is given, and float32 rounding changes that log density
  by about 1e-7 of its size. HMC-style kernels (which call `leapfrog`)
  are refused: their acceptance depends on the energy error along a whole
  trajectory, which float32 rounding swamps.
- **What was checked.** `mala` in float32 passes the reference suite's
  must-pass tier and simulation-based calibration, as in float64
  (`laplace sampler test mala --backend jax --precision float32`). On the
  four benchmark models its posterior means agree with float64's within
  0.035 posterior sd and its sds within 3%, which is Monte Carlo noise.
- **What the model keeps.** Every target built-in keeps float32's
  precision (about 1e-7 relative, value and gradient, checked against
  Stan), with one exception: the gradient of `neg_binomial_2_lpmf` /
  `neg_binomial_2_log_lpmf` with respect to a large `phi` (about 1e-4
  absolute), where the likelihood is nearly flat in `phi`.
- **What it cannot fix.** A model whose log density needs more than 7
  digits: a Cholesky of a nearly singular matrix (a GP with tiny noise),
  sums of millions of terms where small differences matter, or a sharp
  posterior far from the origin. Compare a short float32 run with a
  float64 one before relying on it.

## Performance

Measured on a laptop: an AMD Ryzen 7 7435HS (8 cores) and an NVIDIA
GeForce RTX 4050 Laptop GPU (6 GB), laplace 0.7.2, JAX 0.12.1. Float64
unless a row says float32. Each model is written once in Stan (run by the
CPU backend through BridgeStan) and once as a `target { }` (the JAX
backend); step 6 checks the two give the same log density. 1,000 warmup
iterations and 1,000 draws per chain (200 draws for 1,024 chains).
**Wall** is the whole command: start-up, warmup, sampling and the CSVs,
with the Stan model and the JAX program already compiled. **Start-up** is
the same command with 10 iterations: the first run compiles the JAX
program, later ones find it in the cache. **ESS** is the smallest bulk
effective sample size over the parameters, pooled over the chains;
**ESS/s** is ESS over wall time, the number that matters. **ESS/s, first
run** adds the compilation to the wall time. One run each; expect tens of
percent between runs. The scripts are in `benchmarks/jax/`.

**Gaussian-process regression, 100 points, 3 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up, first run (s) | Start-up, later (s) | Min ESS | Max R-hat | ESS/s | ESS/s, first run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 4.34 | 2.78 | 2.78 | 1,522 | 1.000 | 351 | -- |
| CPU backend, mala | 4 | 0.88 | 0.02 | 0.02 | 392 | 1.014 | 447 | -- |
| JAX on the CPU, mala | 4 | 5.50 | 2.94 | 1.73 | 386 | 1.009 | 70 | 58 |
| JAX on the CPU, mala | 64 | 43.68 | 7.05 | 5.67 | 7,784 | 1.009 | 178 | 173 |
| JAX on the GPU, mala | 4 | 3.26 | 5.08 | 1.62 | 400 | 1.012 | 123 | 60 |
| JAX on the GPU, mala | 64 | 10.56 | 5.95 | 2.35 | 7,257 | 1.009 | 687 | 512 |
| JAX on the GPU, mala | 1024 x 200 | 86.67 | 19.69 | 15.73 | 18,717 | 1.044 | 216 | 206 |
| JAX on the GPU, mala, float32 | 64 | 2.79 | 7.54 | 1.61 | 6,762 | 1.010 | 2,427 | 775 |
| JAX on the GPU, mala, float32 | 1024 x 200 | 16.52 | 9.64 | 3.96 | 16,794 | 1.047 | 1,017 | 757 |

**Logistic regression, 5,000 observations, 26 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up, first run (s) | Start-up, later (s) | Min ESS | Max R-hat | ESS/s | ESS/s, first run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 3.10 | 0.67 | 0.68 | 4,779 | 1.000 | 1,540 | -- |
| CPU backend, mala | 4 | 0.46 | 0.04 | 0.04 | 226 | 1.015 | 491 | -- |
| JAX on the CPU, mala | 4 | 1.66 | 2.13 | 1.05 | 260 | 1.025 | 157 | 95 |
| JAX on the CPU, mala | 64 | 3.94 | 2.19 | 1.27 | 4,106 | 1.014 | 1,042 | 846 |
| JAX on the GPU, mala | 4 | 1.58 | 4.03 | 1.32 | 252 | 1.033 | 160 | 59 |
| JAX on the GPU, mala | 64 | 3.81 | 5.30 | 1.52 | 4,173 | 1.015 | 1,094 | 550 |
| JAX on the GPU, mala | 1024 x 200 | 20.63 | 8.50 | 4.37 | 9,710 | 1.073 | 471 | 392 |
| JAX on the GPU, mala, float32 | 64 | 1.68 | 3.82 | 1.29 | 3,816 | 1.014 | 2,276 | 906 |
| JAX on the GPU, mala, float32 | 1024 x 200 | 3.04 | 3.71 | 1.46 | 9,329 | 1.074 | 3,066 | 1,764 |

**Logistic regression, 50,000 observations, 51 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up, first run (s) | Start-up, later (s) | Min ESS | Max R-hat | ESS/s | ESS/s, first run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 104.69 | 11.26 | 11.12 | 9,772 | 1.000 | 93 | -- |
| CPU backend, mala | 4 | 14.77 | 0.44 | 0.44 | 288 | 1.024 | 20 | -- |
| JAX on the CPU, mala | 4 | 9.73 | 3.30 | 2.01 | 345 | 1.029 | 35 | 31 |
| JAX on the CPU, mala | 64 | 36.80 | 6.90 | 4.72 | 6,158 | 1.012 | 167 | 158 |
| JAX on the GPU, mala | 4 | 3.90 | 5.04 | 1.75 | 293 | 1.027 | 75 | 41 |
| JAX on the GPU, mala | 64 | 23.61 | 7.36 | 3.68 | 5,711 | 1.014 | 242 | 209 |
| JAX on the GPU, mala | 1024 x 200 | 208.66 | 40.94 | 35.28 | 14,277 | 1.053 | 68 | 67 |
| JAX on the GPU, mala, float32 | 64 | 2.30 | 4.31 | 1.51 | 5,938 | 1.013 | 2,576 | 1,162 |
| JAX on the GPU, mala, float32 | 1024 x 200 | 10.77 | 5.37 | 2.84 | 15,401 | 1.049 | 1,430 | 1,158 |

**Eight schools, non-centred, 10 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up, first run (s) | Start-up, later (s) | Min ESS | Max R-hat | ESS/s | ESS/s, first run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 0.02 | 0.01 | 0.01 | 1,798 | 1.002 | 73,950 | -- |
| CPU backend, mala | 4 | 0.01 | 0.01 | 0.01 | 532 | 1.014 | 41,760 | -- |
| JAX on the CPU, mala | 4 | 0.97 | 3.90 | 0.96 | 288 | 1.014 | 297 | 74 |
| JAX on the CPU, mala | 64 | 1.10 | 4.90 | 0.98 | 4,898 | 1.011 | 4,450 | 974 |
| JAX on the GPU, mala | 4 | 1.35 | 2.76 | 1.29 | 303 | 1.008 | 225 | 108 |
| JAX on the GPU, mala | 64 | 1.48 | 2.76 | 1.29 | 4,975 | 1.011 | 3,368 | 1,683 |
| JAX on the GPU, mala | 1024 x 200 | 1.73 | 2.70 | 1.31 | 11,033 | 1.064 | 6,370 | 3,534 |
| JAX on the GPU, mala, float32 | 64 | 1.46 | 2.66 | 1.27 | 4,626 | 1.016 | 3,158 | 1,619 |
| JAX on the GPU, mala, float32 | 1024 x 200 | 1.75 | 2.38 | 1.29 | 11,688 | 1.062 | 6,690 | 4,128 |

What this says, on this machine:

- **In float32, the GPU wins as soon as the model is not small.** With 64
  chains against the CPU backend's NUTS, in ESS/s: the GP 2,427 against
  351 (6.9x), the small logistic regression 2,276 against 1,540 (1.5x),
  the large one 2,576 against 93 (28x). In the first run, which compiles:
  775 (2.2x), 906 (0.6x) and 1,162 (12x).
- **In float64 it wins the two expensive models.** A consumer GPU runs
  float64 at 1/64 of its float32 rate; with 64 chains the RTX 4050 still
  reaches 687 ESS/s on the GP (2.0x NUTS) and 242 on the large logistic
  regression (2.6x), but 1,094 on the small one, where NUTS has 1,540.
  Data-centre GPUs (A100, H100) run float64 at half rate, so they should
  do far better; we have not measured one.
- **Float32 gives the same answers here** (compared with laplace 0.5.0). The posterior means agree with
  float64's within 0.035 posterior sd and the sds within 3% on all four
  models (64 chains each, Monte Carlo noise); see "Precision" above for which models need more digits.
- **Start-up costs 1-2 s in float32 on the GPU, and the first run 1-6 s
  more** to compile. In float64 it is up to 4 s with 64 chains; 1,024
  chains cost more, because even 10 iterations take a while. A small
  model, like eight schools, finishes on the CPU backend before JAX has
  started.
- **Many chains are cheap, up to a point.** On the GPU in float64, 64
  chains give 16 to 20 times the ESS of 4, for 1.1 times (eight schools)
  to 6 times (the large logistic regression) the wall time. 1,024 chains
  have a higher rate only on eight schools and, in float32, the small
  regression; on the other two they saturate the GPU. Short chains still
  need their warmup: with 200 draws each, R-hat is 1.04-1.07.
- **The gap left is NUTS.** Kernel for kernel (`mala` against `mala`), the
  GPU in float32 beats the CPU backend on everything but eight schools;
  NUTS's longer trajectories are what keep the CPU ahead on small models.
  NUTS-class kernels do not run on JAX yet.

So, today: use the JAX backend with a float32 kernel and many chains for a
model with a lot of data or heavy linear algebra; keep small models, and
few chains, on the CPU backend. Check a float32 run against a short
float64 one once. Quote ESS per second, never draws per second: draws are
cheap on a GPU, effective draws are not.

### Start-up

Most of a short run's time is JAX compiling the kernel and the model. The
compiled programs are kept between runs (in `~/.laplace/cache/jax/compiled`,
at most 512 MB), so the same kernel on the same model, data shapes and
number of chains starts in a second or two the next time, also with other
numbers of warmup iterations and draws.
`JAX_COMPILATION_CACHE_DIR` moves the cache, and
`JAX_ENABLE_COMPILATION_CACHE=false` turns it off.

## Limits in this release

- In a target's functions, an index out of range and an integer division
  by zero are looked for at each chain's starting point and every 100
  iterations, not in every one. (An index almost always comes from the
  data, so the start finds it.) In a kernel every one stops the run.
- A target runs only on the JAX backend (the CPU backend has no automatic
  differentiation). JAX runs on a CPU too.
- One kernel line; no blocks of parameters with different kernels, no
  `population { }`, no `init { optimize }` with a target.
- Parameter constraints: those listed above. A bound reads data only.
  `unit_vector`, `sum_to_zero_vector`, `corr_matrix`, `cov_matrix`,
  `cholesky_factor_cov` and arrays of parameters come later.
- NUTS does not run on the JAX backend yet; `rwm`, `mala` and `: jax`
  `.lapis` kernels (HMC, MCLMC, ...) do.
- Stochastic-gradient kernels run only on a batched `target { }`, and
  the reference suite cannot test them (its models are Stan models, with
  no batched data); they are checked on a known posterior instead.
- Shapes are fixed when the program compiles. New data with new shapes
  compiles again, automatically.
