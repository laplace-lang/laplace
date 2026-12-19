# laplace-jax

The runtime for laplace's experimental JAX backend. A `.lapkernel` kernel
marked `: jax` is compiled to a Python module; this package runs it, many
chains at once, on a log density written in JAX, on CPU or GPU.

Not on PyPI yet: install it from the compiler's release tag, at the same
version as your `laplace`:

```sh
pip install "laplace-jax @ git+https://github.com/laplace-lang/laplace@v0.5.0#subdirectory=laplace-jax"
pip install "jax[cuda12]"   # in addition, for an NVIDIA GPU
```

The package version follows the laplace compiler's: a compiled module asks
for the `MAJOR.MINOR` it was built with and says what to install if it does
not get it.

## From the command line

```python
# gauss.py
import jax.numpy as jnp

PARAM_NAMES = ["mu", "log_sigma"]   # the CSV columns (or DIM = n)

def logdensity(x):                  # x: the unconstrained parameter vector
    return -0.5 * jnp.sum(x ** 2)
```

```sh
laplace sample --backend jax --target gauss.py:logdensity --sampler mala --chains 1024
```

writes `gauss-1.csv` ... `gauss-1024.csv`, CmdStan-style, like the CPU
backend (`cmdstanr::as_cmdstan_fit()` reads them). `--sampler` is `rwm`,
`mala`, or a `.lapkernel` marked `: jax`. laplace runs this package with
`$LAPLACE_PYTHON`, else `python3`.

The main path is a `.lapsampler` whose `target { }` writes the model in
laplace's own language, compiled to JAX together with the kernel:

```
// model.lapkernel
functions {
  real normal_model(vector y, real mu, real sigma) {
    return normal_lpdf(y | mu, sigma) + normal_lpdf(mu | 0, 10)
           + exponential_lpdf(sigma | 1);
  }
}
```

```
// fit.lapsampler
sampler fit {
  target {
    data       { int<lower=0> N; vector[N] y; }
    parameters { real mu; real<lower=0> sigma; }
    log_density = ./model.lapkernel::normal_model(y, mu, sigma);
  }
  kernel { rest : mala(); }
}
```

```sh
laplace sample --sampler fit.lapsampler --backend jax --data d.json --chains 512
```

laplace checks the data against the declarations, compiles the function,
and `laplace_jax.target` builds the log density on the unconstrained scale
around it with Stan's transforms, so it is the same model as in Stan and
the CSVs have Stan's columns.

A Stan model also runs on the JAX backend, `laplace sample model.stan
--backend jax --sampler mala`, through BridgeStan on the CPU: every
evaluation leaves JAX, so there is no speedup (the CPU backend is faster).
It is there to test kernels, as is `laplace sampler test <kernel>
--backend jax` (the reference suite, and `--sbc N`).

## Running a compiled kernel

```sh
laplace-sample sampler emit-jax mala.lapkernel -o mala.py
```

```python
import jax, jax.numpy as jnp
import laplace_jax
from laplace_jax.run import sample, random_inits
import mala

def logdensity(x):
    return -0.5 * jnp.sum(x * x)

r = sample(mala, logdensity, random_inits(jax.random.key(0), 1024, 10),
           seed=1, num_warmup=500, num_draws=1000)
r.draws.shape     # (1024, 1000, 10)
r.tuning["eps"]   # each chain's adapted step size
```

During warmup, every chain adapts the kernel's `@adapt(step_size)` and
`@adapt(metric)` values the way the Rust backend does (Stan's dual averaging
and windowed metric estimation); `adapt=False` keeps them as given
(`tuning={...}` sets starting values), and `target_accept=` replaces the
kernel's acceptance target.

Importing `laplace_jax` turns on 64-bit floats (`jax_enable_x64`), as the
kernel language's `real` is a double.

## What is here

- `laplace_jax.builtins`: the kernel language's built-in functions with
  their laplace meaning (1-based indices, column-major `to_matrix`, round
  half away from zero, ...). All of them, distributions included. Densities
  match the CPU backend's values; random numbers match it in distribution
  only (JAX's own generators; each docstring says what a call draws). An
  invalid parameter, an error on the CPU backend, gives NaN here.
- `laplace_jax.runtime`: what every compiled step shares: the state, the
  end of a step (`propose` / `move`, the Metropolis-Hastings test), errors.
- `laplace_jax.adapt`: warmup adaptation.
- `laplace_jax.run`: `sample`, the chain runner (`vmap` over chains,
  `lax.scan` over iterations, one compiled program).
- `laplace_jax.stan`: a compiled Stan model (a BridgeStan library) as a JAX
  log density, for conformance testing.
- `laplace_jax.replay`: runs a compiled kernel on random numbers recorded
  by the CPU backend, the JAX backend's step-by-step conformance test.
- `laplace_jax.per_chain(fn)`: marks `fn(x, chain)` as a target that
  differs by chain (SBC runs one replicate per chain).
- `laplace_jax.target`: a `.lapsampler`'s `target { }` as a log density:
  the compiled functions, the data, Stan's constraint transforms and their
  Jacobians.

## Precision

float64 by default. A kernel that tolerates single precision says so,
`kernel rwm : jax(float32) { ... }`, and a run asks for it:
`laplace sample ... --precision float32`, or in Python
`laplace_jax.use_precision("float32")` before the target is built (its
arrays then become float32 as well). Consumer GPUs run float64 at 1/32 to
1/64 of their float32 rate, so this is where they pay off. HMC-style
kernels stay float64.

Not yet: a `target { }` with more than one kernel line (blocks,
combinators), constraint types beyond `lower`/`upper`, and population
kernels. See the laplace CHANGELOG.

## Tests

```sh
python -m pytest
```
