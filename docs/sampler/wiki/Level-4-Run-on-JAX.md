# Level 4: run on JAX (GPU)

> **Experimental.** Written for laplace 0.7. The CPU backend (and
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
pip install "laplace-jax==0.7.2" jax                 # CPU
pip install "laplace-jax==0.7.2" "jax[cuda12]"       # NVIDIA GPU
```

Until the runtime is on PyPI, install it from the release tag:
`pip install "laplace-jax @ git+https://github.com/laplace-lang/laplace@v0.7.2#subdirectory=laplace-jax"`.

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
GeForce RTX 4050 Laptop GPU (6 GB), laplace 0.5.0, JAX 0.12.1. Float64
unless a row says float32. Each model is written once in Stan (run by the
CPU backend through BridgeStan) and once as a `target { }` (the JAX
backend); step 6 checks the two give the same log density. 1,000 warmup
iterations and 1,000 draws per chain (200 draws for 1,024 chains).
**Wall** is the whole command: start-up, compilation, warmup, sampling and
the CSVs. **ESS** is the smallest bulk effective sample size over the
parameters, pooled over the chains; **ESS/s** is ESS over wall time, the
number that matters. **ESS/s after start-up** leaves out a fixed cost (the
same command with 10 iterations), so it shows the rate of a long run. One
run each; expect tens of percent between runs. The scripts are in
`benchmarks/jax/`.

**Gaussian-process regression, 100 points, 3 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up + compile (s) | Min ESS | Max R-hat | ESS/s | ESS/s after start-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 4.31 | 2.81 | 1,522 | 1.000 | 353 | -- |
| CPU backend, mala | 4 | 0.87 | 0.02 | 392 | 1.014 | 450 | -- |
| JAX on the CPU, mala | 4 | 7.88 | 3.04 | 424 | 1.013 | 54 | 88 |
| JAX on the CPU, mala | 64 | 50.70 | 3.41 | 7,519 | 1.009 | 148 | 159 |
| JAX on the GPU, mala | 4 | 7.15 | 5.39 | 387 | 1.009 | 54 | 220 |
| JAX on the GPU, mala | 64 | 14.61 | 5.56 | 7,842 | 1.009 | 537 | 867 |
| JAX on the GPU, mala | 1024 x 200 | 91.25 | 7.40 | 17,612 | 1.045 | 193 | 210 |
| JAX on the GPU, mala, float32 | 64 | 9.38 | 8.00 | 6,950 | 1.009 | 741 | 5,036 |
| JAX on the GPU, mala, float32 | 1024 x 200 | 23.09 | 8.38 | 16,794 | 1.047 | 727 | 1,142 |

**Logistic regression, 5,000 observations, 26 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up + compile (s) | Min ESS | Max R-hat | ESS/s | ESS/s after start-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 3.11 | 0.68 | 4,779 | 1.000 | 1,538 | -- |
| CPU backend, mala | 4 | 0.46 | 0.04 | 226 | 1.015 | 492 | -- |
| JAX on the CPU, mala | 4 | 3.21 | 2.51 | 227 | 1.024 | 71 | 324 |
| JAX on the CPU, mala | 64 | 5.34 | 2.39 | 4,158 | 1.014 | 779 | 1,409 |
| JAX on the GPU, mala | 4 | 4.72 | 4.37 | 240 | 1.026 | 51 | 686 |
| JAX on the GPU, mala | 64 | 8.19 | 5.54 | 4,116 | 1.015 | 502 | 1,553 |
| JAX on the GPU, mala | 1024 x 200 | 26.45 | 6.13 | 9,976 | 1.071 | 377 | 491 |
| JAX on the GPU, mala, float32 | 64 | 5.20 | 4.26 | 3,886 | 1.015 | 747 | 4,134 |
| JAX on the GPU, mala, float32 | 1024 x 200 | 6.47 | 4.09 | 9,329 | 1.074 | 1,443 | 3,920 |

**Logistic regression, 50,000 observations, 51 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up + compile (s) | Min ESS | Max R-hat | ESS/s | ESS/s after start-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 109.36 | 10.91 | 9,772 | 1.000 | 89 | -- |
| CPU backend, mala | 4 | 14.78 | 0.44 | 288 | 1.024 | 20 | -- |
| JAX on the CPU, mala | 4 | 14.69 | 6.14 | 345 | 1.029 | 24 | 40 |
| JAX on the CPU, mala | 64 | 42.55 | 7.38 | 6,158 | 1.012 | 145 | 175 |
| JAX on the GPU, mala | 4 | 11.01 | 8.36 | 337 | 1.031 | 31 | 127 |
| JAX on the GPU, mala | 64 | 31.10 | 11.16 | 6,417 | 1.013 | 206 | 322 |
| JAX on the GPU, mala | 1024 x 200 | 219.75 | 14.37 | 14,277 | 1.053 | 65 | 70 |
| JAX on the GPU, mala, float32 | 64 | 8.86 | 7.93 | 5,938 | 1.013 | 670 | 6,385 |
| JAX on the GPU, mala, float32 | 1024 x 200 | 18.05 | 7.91 | 15,319 | 1.048 | 849 | 1,511 |

**Eight schools, non-centred, 10 parameters**

| Backend, kernel | Chains | Wall (s) | Start-up + compile (s) | Min ESS | Max R-hat | ESS/s | ESS/s after start-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU backend, nuts | 4 | 0.02 | 0.01 | 1,798 | 1.002 | 80,813 | -- |
| CPU backend, mala | 4 | 0.01 | 0.01 | 532 | 1.014 | 44,931 | -- |
| JAX on the CPU, mala | 4 | 4.12 | 3.83 | 288 | 1.014 | 70 | 992 |
| JAX on the CPU, mala | 64 | 5.36 | 4.99 | 4,898 | 1.011 | 914 | 13,238 |
| JAX on the GPU, mala | 4 | 2.80 | 2.74 | 303 | 1.008 | 108 | 5,048 |
| JAX on the GPU, mala | 64 | 3.14 | 3.00 | 4,975 | 1.011 | 1,583 | 35,536 |
| JAX on the GPU, mala | 1024 x 200 | 3.91 | 2.87 | 11,033 | 1.064 | 2,824 | 10,608 |
| JAX on the GPU, mala, float32 | 64 | 3.12 | 2.96 | 4,626 | 1.016 | 1,481 | 28,913 |
| JAX on the GPU, mala, float32 | 1024 x 200 | 3.81 | 2.68 | 11,688 | 1.062 | 3,068 | 10,344 |

What this says, on this machine:

- **In float32, the GPU wins as soon as the model is not small.** Best
  ESS/s against the CPU backend's NUTS: the GP 741 against 353 (2.1x), the
  large logistic regression 849 against 89 (9.5x), the small logistic
  regression 1,443 against 1,538 (a tie). The larger the data, the wider
  the gap: the CPU's cost per gradient grows with it, the GPU's barely.
- **In float64 the CPU backend wins every model but the largest.** A
  consumer GPU runs float64 at 1/64 of its float32 rate: the RTX 4050's
  best float64 configuration reaches 537, 502 and 2,824 ESS/s on the GP,
  the small logistic regression and eight schools, against NUTS's 353,
  1,538 and 80,813. Data-centre GPUs (A100, H100) run float64 at half
  rate, so they should do far better; we have not measured one.
- **Float32 gives the same answers here.** The posterior means agree with
  float64's within 0.035 posterior sd and the sds within 3% on all four
  models (64 chains each, Monte Carlo noise); see "Precision" above for which models need more digits.
- **Start-up and compilation cost 3-14 s** on every JAX run (Python, JAX,
  XLA compiling the program; more with more data to load). A small model,
  like eight schools, finishes on the CPU backend before JAX has started.
- **Many chains are nearly free, up to a point.** On the GPU, 64 chains
  take about twice as long as 4 and give about 20 times the ESS. In
  float64, 1,024 chains saturate the GPU: more ESS, at a lower rate. In
  float32 they do not, yet. Short chains still need their warmup: with 200
  draws each, R-hat is 1.05-1.07.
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
