# Level 3: write kernels

> **Experimental.** Written for laplace 0.7.

A `.lapis` file is one MCMC transition, written in **Lapis**, laplace's
small Stan-like language. (Before laplace 0.7 the extension was
`.lapkernel`. Those files still run, with a warning, until laplace 1.0.)
laplace-sample interprets it, and BridgeStan supplies the model's log
density and gradient. Every kernel you run is readable source, and its hash
is recorded in the CSV of every run that used it.

```sh
laplace new kernel pmala                 # a new kernel package pmala/ with kernel pmala
laplace new kernel mala --package langevin   # a package langevin/ whose first kernel is mala
laplace new kernel gibbs --kind direct   # inside a package: add a kernel ending in move()
laplace sampler check kernels/pmala.lapis
laplace sample model.laplace --sampler kernels/pmala.lapis
laplace sampler test kernels/pmala.lapis
```

## A complete kernel

```stan
//@laplace
//@brief Metropolis-adjusted Langevin algorithm with a diagonal metric
//@param eps Step size (adapted toward 0.574 acceptance)
//@param m Diagonal inverse metric (adapted in warmup)
kernel mala {
  tuning {
    real<lower=0> eps = 1 @adapt(step_size, target_accept = 0.574);
    vector<lower=0>[dim] m = rep_vector(1, dim) @adapt(metric);
  }
  step {
    vector[dim] mu_fwd = q + 0.5 * eps^2 * m .* grad;
    vector[dim] q_new = mu_fwd + eps * sqrt(m) .* std_normal_rng(dim);
    (real lp_new, vector[dim] g_new) = log_density_grad(q_new);
    vector[dim] mu_bwd = q_new + 0.5 * eps^2 * m .* g_new;
    vector[dim] two_var = 2 * eps^2 * m;
    propose(q_new, sum(square(q_new - mu_fwd) ./ two_var) - sum(square(q - mu_bwd) ./ two_var));
  }
}
```

## The file

| Section | Holds |
| --- | --- |
| `tuning { }` | Values the user may set (`--set eps=0.1`, `k(eps = 0.1)` in a `.lapsampler`), with defaults. A tag `@adapt(step_size, target_accept = x)` on a positive real, or `@adapt(metric)` on a positive `vector[dim]` (or, *experimental*, a `matrix[dim, dim]` for a dense metric: see below), lets warmup adapt it. A step-size tag needs its objective: `target_accept = x`, or (*experimental*) a statistic the step reports, `stat = "name", target = x, increases = true\|false` (see "Adaptation targets" below). *Experimental:* `@adapt(trajectory_length, from = "ess")` on a real sets a trajectory length at the end of warmup (see "Trajectory length from ESS" below). |
| `state { }` | Optional variables kept across iterations. *Experimental:* a field tagged `@warmup` may only be written during warmup (see "Warmup-only state" below). |
| `init { }` | Optional statements run once, before the first step. |
| `functions { }` | Optional helper functions, in Stan syntax. *Experimental:* a `functions { }` block outside the kernel is shared with every kernel in the package (see "Shared functions" below). |
| `step { }` | One transition. It must end in exactly one of `propose(q_new, c)` or `move(q_new)`. It may report statistics with `stat("name", v)`. |

- **Types:** `int`, `real`, `vector[n]`, `matrix[r, c]`, `tuple(...)`, with
  optional `<lower=..., upper=...>` bounds, and the fixed-size array
  `array[N] T`: exactly N elements, filled by index. *Experimental:* the
  growable array `array[] T` (see "Warmup-only state" below).
- **Statements:** declarations, assignments (`=`, `+=`, ...), `if`/`else`,
  `for (i in 1:n)`, `while`, `break`, `continue`, `return`, and tuple
  destructuring `(real a, vector[dim] b) = f(...);`. As in Stan, `break`
  and `continue` act on the innermost enclosing loop only, and are an error
  outside a loop (a function body does not count as inside its caller's
  loop). `while (1) { ... if (done) break; }` is the idiom for "repeat
  until".
- **Operators:** Stan's, with Stan's precedence: `+ - * / % ^`, integer
  division `%/%`, the elementwise `.*`, `./` and `.^`, the transpose `A'`
  of a matrix, `A \ b` and `B / A` to solve with a matrix, comparisons,
  `&&`, `||`, `!` and `c ? a : b`.
- **Indexing** is 1-based, as in Stan: `v[i]`, `m[i, j]`. **Slices** read
  and write: `v[a:b]`, `v[a:]`, `m[:, j]`, `m[a:b, c:d]` and `xs[a:b]` on
  an array. For a row write `row(m, i)`: `m[i, :]` is an error, since
  there is no `row_vector` type. A collection that grows is an `array[] vector[dim]`
  (*experimental*).
- **Names** start with a letter and may not contain `__`, which laplace
  keeps for the names it generates.

### Ending a step

- **`propose(q_new, c)`** is a Metropolis-Hastings proposal.
  laplace-sample draws one uniform and accepts with probability
  `min(1, exp(lp(q_new) - lp(q) + c))`, where `c` is the log proposal
  correction `log g(q | q_new) - log g(q_new | q)` (0 for a symmetric
  proposal). Getting `c` wrong is the classic bug: `laplace sampler test
  --sbc` exists to catch it, and fails a MALA with `c` dropped on every
  quantity.
- **`move(q_new)`** is a direct move, always taken. The step itself must
  leave the target invariant: an exact conditional draw, or a kernel that
  does its own accept/reject.

### What a kernel can use

| Name | What |
| --- | --- |
| `q`, `lp`, `grad`, `dim` | current position (unconstrained), its log density, its gradient, the number of coordinates the kernel updates |
| `metric` | the kernel's `@adapt(metric)` value, else all ones; a `matrix[dim, dim]` (identity by default) when the tag is dense |
| `is_warmup`, `iteration` | *experimental*: 1 during warmup, else 0; this kernel's own step count (1 on the first step, 0 in `init { }`) |
| `append(a, x)`, `size(a)` | *experimental*: grow a growable array by one element; its length |
| `log_density(x)` | log density at `x` |
| `log_density_grad(x)` | `(log density, gradient)` at `x` |
| `log_density_hessian(x)` | *experimental*: `(log density, gradient, Hessian)` at `x`; see "Hessian" below |
| `hessian_vector(x, v)` | *experimental*: `(log density, H v)` at `x`, without forming `H` |
| `leapfrog(q, p, eps, steps, m)` | `steps` leapfrog steps with inverse metric `m`, a `vector` (diagonal) or a `matrix` (dense, *experimental*): `(q, p, lp, grad)` |
| `std_normal_rng()`, `std_normal_rng(n)`, `normal_rng(mu, sigma)`, `uniform_rng(a, b)` | random numbers from the chain's stream |
| `normal_lpdf(y \| mu, sigma)`, `std_normal_lpdf(y)` | log densities, with constants |
| `exp`, `log`, `sqrt`, `log1p_exp`, `inv_logit`, `log_sum_exp`, `fmax`, `norm2`, `softmax`, ... | math, linear algebra, about 25 random-number generators and 25 densities: about 180 functions in all, Stan's names and meanings, elementwise on vectors where that makes sense, numerically safe forms only. Full list: [`docs/sampler/kernel-functions.md`](../kernel-functions.md) |

`laplace sampler doc <kernel>` and the registry in
`laplace-sample/src/lapis/builtins.rs` are the full reference. Each
built-in documents how many random numbers it draws, and in what order.

Evaluations are cached by position, so evaluating the point you then
propose costs nothing extra. A kernel that never reads `grad` never pays
for a gradient: its evaluations are density-only and are counted in the
CSV's `n_logp__`, not `n_grad__`.

## A loop that runs until it is done: slice sampling

A slice sampler (Neal 2003) needs loops whose length is not known in
advance: step a bracket out until both ends leave the slice, then draw
inside it, shrinking it on every miss, until a draw lands in the slice.
This kernel updates one coordinate at a time and shows both forms of
early exit: `while (1)` with `break` to stop stepping out, and
`continue` to try again after a rejected draw.

```stan
//@laplace
//@brief Coordinate-wise slice sampler: stepping out, then shrinkage
//@param w Initial bracket width, in the units of the unconstrained parameters
kernel slice {
  tuning {
    real<lower=0> w = 1;
  }
  step {
    vector[dim] x = q;
    real lp_x = lp;
    for (i in 1:dim) {
      real x0 = x[i];
      // The slice is every point whose log density is above log_y.
      real log_y = lp_x - exponential_rng(1);
      real lo = x0 - w * uniform_rng(0, 1);
      real hi = lo + w;

      // Step out: widen each end until it leaves the slice.
      while (1) {
        x[i] = lo;
        if (log_density(x) <= log_y) break;
        lo -= w;
      }
      while (1) {
        x[i] = hi;
        if (log_density(x) <= log_y) break;
        hi += w;
      }

      // Shrink: draw in (lo, hi). A miss pulls the end on its side of x0 in
      // and tries again; a hit is the new value of coordinate i.
      while (1) {
        x[i] = uniform_rng(lo, hi);
        lp_x = log_density(x);
        if (lp_x <= log_y) {
          if (x[i] < x0) lo = x[i]; else hi = x[i];
          continue;
        }
        break;
      }
    }
    move(x);
  }
}
```

Every shrinkage loop ends, because `x0` itself is in the slice and the
bracket closes in on it. The step ends in `move(x)`: the slice update
leaves the target invariant by itself, so there is nothing to accept or
reject. This is the kind of kernel the [Rust advice](#when-to-write-rust-instead)
below is about: it evaluates the density several times per coordinate.

**The terminal stays outside the loop.** `propose()` and `move()` may not
appear inside a `for` or `while`, and `break` does not change that, even
`while (1) { move(x); break; }`, which would run exactly once. The checker
judges where a terminal is written, not how many times a loop happens to
run. Leave the loop with `break`, then end the step after it, as `slice`
does.

## Doc comments

The comment before `kernel` is the kernel's documentation, shown by
`laplace doc pkg::kernel` and `laplace sampler list`:

- `@laplace` marks the block as laplace documentation;
- `@brief <one line>` gives the summary;
- `@param <tuning value> <text>` describes one tuning value.

`//@brief`, `// @brief` and a `/** ... */` block all work, as in a
`.laplacelib`. A function's comment may also use `@return`, `@example` and
`@math`; one without any tag is its description.

`laplace doc` also shows each tuning value as declared, with its `@adapt`
tag, and whether the step ends in `propose()` or `move()`.

## Testing and sharing

- **`laplace sampler check k.lapis`:** parses and type-checks the
  kernel. Editors get the same diagnostics through the
  `laplace_sample::editor` API.
- **`laplace sampler test k.lapis`:** runs the reference suite. It
  reads draw counts from `tests/k.test.toml`; give a kernel that "did not
  converge" more draws there.
- **`laplace sampler test k.lapis --sbc 200`:** simulation-based
  calibration.
- **Kernel packages:** `kind = "kernels"`, with kernels under `kernels/`,
  added to projects with `laplace add`. `laplace release` runs every
  kernel through the must-pass tier first (`--skip-sampler-tests` to opt
  out).

### Shared functions (experimental)

*New in the sampler extensions, Phase A5; the rules may change.*

A helper that several kernels of one package need is written once.
Examples are a U-turn test, the SoftAbs map and an energy function. A
`functions { }` block **outside** the kernel is shared with every kernel in
the package, and a file may hold nothing else:

```stan
// kernels/common.lapis: no kernel, only shared functions
functions {
  // l * coth(alpha * l), with its limit 1/alpha at l = 0.
  vector softabs(vector l, real alpha) {
    return select(l, l ./ tanh(alpha * l), 1 / alpha);
  }
}
```

```stan
// kernels/smmala.lapis and kernels/rmhmc.lapis both call it
kernel smmala {
  ...
  step {
    vector[dim] s = softabs(l, alpha);
    ...
  }
}
```

- **The package** is the `.lapis` files in one directory: an
  installed package's `kernels/`, or the directory a local kernel file is
  in.
- **Private to the package** unless written `pub vector softabs(...)`. A
  file outside the package calls a `pub` function after importing the
  package (see "Imports" below).
- **One function per name.** Two package files defining the same name is
  an error. So is a kernel defining its own function with a shared
  function's name: rename one; there is no shadowing.
- **Shared functions call built-ins and each other only**, never one
  kernel's own functions. They are checked once for the whole package, and
  their errors, at check time and at run time, name their own file.
- **A file of shared functions is not a kernel.** `laplace sampler list`
  does not show it, `pkg::common` is an error, and `laplace sampler check`
  says what it shares. `laplace sampler test` (and so the release gate)
  passes it with nothing to test: the kernels that use it test it.
- **Provenance.** The CSV's kernel hash covers every package file a kernel
  takes shared functions from. A kernel with none hashes exactly as before.
- A package file that does not parse shares nothing. If a kernel then
  fails to check, the message names that file.

### Imports

A `.lapis` file can use the `pub` functions of another kernel or model
package:

```lapis
library { import feats }

kernel k {
  step {
    vector[dim] z = feats::whiten(q);
    ...
  }
}
```

- **What can be imported:** in a project, the packages added with `laplace
  add`; in a package, those in its own `[dependencies]`. A dependency of a
  dependency is not in scope, and a Stan function library cannot be
  imported: its functions are Stan, not Lapis.
- **Per file.** Each file that writes `feats::` imports it.
- `import feats@1.2.0` is an error unless the lock pins exactly that
  version.

## Preparing a kernel for the JAX backend (experimental)

The JAX backend compiles kernels to JAX, for GPUs and for running many
chains at once ([Level 4](Level-4-Run-on-JAX.md)). A kernel runs there
once it is marked for it:

```lapis
kernel mala : jax {
  ...
}
```

The marker asks the checker to hold the kernel to the rules that let it
compile under JAX. It changes nothing else: a marked kernel runs on the
CPU backend exactly as before, draw for draw. The rules apply to the
kernel and to every function it calls, directly or through other functions
(a shared function that only other kernels call is not affected):

- **Every shape is fixed for the run.** Each size in a declaration
  (`vector[n]`, `matrix[r, c]`), each array capacity, and each argument that
  sets the shape of a built-in's result (`rep_vector(x, n)`, `head(v, n)`,
  `std_normal_rng(n)`, ...) must be built from numbers, `dim`, `int` tuning
  values without `@adapt`, `rows()`/`cols()`/`size()` of a vector or matrix,
  and `int` locals that are never assigned after their declaration. A loop
  variable, `size()` of a growable array, or a function's `int` parameter
  can change, so none of them can size anything.
- **A slice's bounds are fixed too.** `segment(v, i, n)` takes a piece of
  fixed length from a start that changes.
- **`c ? a : b` computes both sides**, so neither may draw a random number.
- **Every growable array has a capacity**, at every nesting level
  (`array[<= N] T`, see "Warmup-only state"). Unmarked kernels only get a
  warning.
- **No recursion.** Functions the kernel reaches may not call each other in
  a cycle; write the loop as a `while`.
- **No population kernels yet.** `kernel k : jax uses population` is an
  error for now; population mode on JAX comes later.

### Kernels that read batches

`kernel k : jax uses batches { ... }` reads a random batch of the data
each step instead of all of it, for a `.lapsampler` whose `target { }`
has batched data (Level 4, "Big data"). It needs the `: jax` marker:
only the JAX backend has batched targets.

| Name | Type | What |
| --- | --- | --- |
| `log_density_grad_batch(x)` | `(real, vector)` | the log density and its gradient at `x`, estimated on this step's batch and scaled to the whole data (`prior + N / n * likelihood(batch)`); counted in `n_grad__` |
| `data_size` | `int` | N, the number of observations |
| `batch_size` | `int` | n, the batch size |

- **One batch per step.** Every call in a step sees the same batch, so
  two points can be compared on the same data. The next step draws a new
  one (uniformly, with replacement).
- **`lp` and `grad` are the batch estimate** at `q`, from the step that
  moved there (on its batch, not this step's). A chain also starts on a
  batch: on the first step they are the estimate at the initial point, on
  a batch of its own, which is the one every call in `init { }` reads.
- **Nothing reads the full data.** `log_density`, `log_density_grad`,
  `leapfrog`, the Hessian built-ins and `propose` are refused: an accept
  test on noisy estimates is biased. End a step with `move`.
- The shipped `sgld` and `sghmc` are written this way
  (`laplace-sampler-syntax/kernels/`).

`while`, `break`, `continue` and early `return` are all fine: a kernel is
never differentiated, so they compile to JAX loops. `laplace sampler check`
reports a marked kernel as such.

## When to write Rust instead

The interpreter's cost is a few µs per step, more with loops over
coordinates. On a model whose gradient takes ~100 µs that is invisible
(3.5% on the GP library model). On a density that takes ~1 µs it dominates:
the interpreted MALA makes bit-identical draws to the built-in Rust MALA at
about 1/6 of its ESS per second.

If your kernel will run on cheap models, or loops over coordinates, write
it in Rust instead:

- implement the `Kernel` trait in `laplace-sample/src/kernel.rs`, as the
  built-ins in `laplace-sample/src/kernels/` do;
- keep the `.lapis` as its readable specification;
- check that the two produce the same draws (`tests/equivalence.rs`).

## Dense metric (experimental)

*New in the sampler extensions, Phase A1; the syntax may change.*

Tag a `matrix[dim, dim]` instead of a `vector[dim]` and warmup adapts a
**dense** inverse metric: the chain's covariance, in Stan's windows, with
Stan's regularisation (`n/(n+5) * cov + 1e-3 * 5/(n+5) * I`), as CmdStan's
`metric=dense_e`. The CSV records it as CmdStan does
(`# Elements of inverse mass matrix:`, one line per row).

```stan
kernel am_dense {
  tuning {
    real<lower=0> eps = 0.75 @adapt(step_size, target_accept = 0.234);
    matrix[dim, dim] S = identity_matrix(dim) @adapt(metric);
  }
  step {
    propose(q + (eps * cholesky_decompose(metric)) * std_normal_rng(dim), 0);
  }
}
```

- Random walk: scale by the Cholesky factor, as above.
- HMC: draw `p = cholesky_decompose(inverse(metric)) * std_normal_rng(dim)`,
  use `0.5 * dot_product(p, metric * p)` as kinetic energy, and pass the
  matrix to `leapfrog`. **Jitter the number of steps**
  (`int n = discrete_range_rng(1, 2 * steps - 1);`): a good dense metric
  makes the target nearly round, and a fixed path length can then bring
  every direction nearly back to its start. On a 10-d correlated Gaussian
  the static version was 0.01–1.8× diagonal; the jittered one 1.1–1.7×,
  better on every seed.
- A dense metric holding a diagonal matrix gives exactly the diagonal
  kernel's draws.
- **Correctness does not depend on the estimate.** After warmup the metric
  is fixed, and any positive-definite metric gives a valid sampler. A poor
  estimate costs *efficiency*: it can mix more slowly than a diagonal
  metric, so you need more draws (or more thinning), not a different
  sampler.
- A good estimate needs a chain that mixes during warmup. A random walk in
  10 dimensions needed about 10000 warmup iterations before the dense
  version beat the diagonal one; then it was 6–35× faster in ESS per
  second. HMC needs no more than the usual warmup.
- The built-in Rust kernels (`rwm`, `mala`, `hmc`, `nuts`) keep a diagonal
  metric.

## Adaptation targets (experimental)

*New in the sampler extensions, Phase A3; the syntax may change.*

`@adapt(step_size)` runs Stan's dual averaging toward the kernel's
objective. That is the acceptance rate by default, or any statistic the
step reports:

```stan
real<lower=0> eps = 0.5 @adapt(step_size, target_accept = 0.65);
real<lower=0> eps = 0.2 @adapt(step_size, stat = "max_energy_sq", target = 5e-4, increases = true);
...
stat("max_energy_sq", e);   // in step { }, before propose()/move()
```

- **`target_accept = x`** is shorthand for `stat = "accept", target = x`,
  and the two give identical output. `propose()` reports `"accept"`
  itself. A kernel ending in **`move()`**, which does its own
  accept/reject, must report it: `stat("accept", a)`. That value is also
  its `accept_stat__`. Without it, `@adapt(step_size)` on a `move()` kernel
  is a check error (it used to drive the step size to 0).
- **Any other statistic** must be `>= 0`. `increases = true` means it grows
  with the step size, like an energy error; `false` means it falls. Dual
  averaging gets the scale-free error `clamp(ln(stat / target), -1, 1)`
  (negated for `increases = false`), so a target of 5e-4 adapts as readily
  as 0.8. A value that is not finite counts as "step much too large".
- **`gain = x`** (optional, positive) scales that error before dual
  averaging uses it.
  - The default is **1 for `"accept"`**: Stan's dual averaging, unchanged.
  - The default is **0.25 for any other statistic**: its clamped log error
    is about 4× noisier than an acceptance error, and Stan's gains are sized
    for the latter.
  - Lower it for a noisier statistic, raise it toward 1 for a smooth one.
    `gain` is allowed with `target_accept` too.
- **Every warmup step must report the tagged statistic**; one that does
  not stops the run, naming the iteration. `stat()` is only allowed in
  `step { }`. If a step reports a name twice, the last value counts.
- `--set target_accept=...` and `adapt(k, target_accept = ...)` apply only
  to acceptance targets. A statistic's target is set in the tag.

What makes a statistic work:
- **Monotone in the step size.** Dual averaging assumes that a larger step
  means a larger (or smaller) statistic. On a Gaussian, HMC's
  *endpoint* energy error is not monotone: near a half period it nearly
  cancels. The worst error along the trajectory is monotone
  (`tests/fixtures/hmc_energy.lapis` takes one leapfrog step at a
  time to track it).
- **The value of this step, unsmoothed.** Dual averaging needs the error
  to respond to the step size it just used. A running average kept in
  `state` lags behind it and breaks adaptation.
- **Expect a slightly looser fit than for acceptance.** At the default
  gain, the energy fixture above ends with its statistic 1.4× its target in
  the median: its step is 0.34–0.38 over 5 seeds, where 0.32 meets the
  target. The mean error is +0.17, against the ±0.15 acceptance targets
  meet. At `gain = 1` it was 3.5× (step 0.25–0.60): with Stan's
  50-iteration terminal buffer, the noisier error is not averaged out.

Example: generalized HMC with persistent momentum, ending in `move()`
(`laplace-sample/tests/fixtures/ghmc.lapis`):

```stan
stat("accept", a);
if (uniform_rng(0, 1) < a) { p = p1; move(q1); } else { p = -pt; move(q); }
```

## Trajectory length from ESS (experimental)

*New in the sampler extensions, Phase B1 (E6); the syntax may change.*

A `real` tuning value tagged `@adapt(trajectory_length, from = "ess")` is
set at the end of warmup by BlackJAX's rule for MCLMC's momentum
decoherence length L (`mclmc_find_L_and_step_size`, stage 3):

```stan
real<lower=0> eps = 0.25 * sqrt(dim) @adapt(step_size, stat = "energy", target = 5e-4, increases = true);
vector<lower=0>[dim] v = rep_vector(1, dim) @adapt(metric);
real<lower=0> L = sqrt(dim) @adapt(trajectory_length, from = "ess");
```

- **Warmup gains a length stage.** Stan's windows (step size, metric) run
  over the first 90% of warmup. The last 10% (BlackJAX's `frac_tune3`)
  runs the kernel with everything frozen and keeps its draws.
- **At the end of warmup**, `L = factor * eps * mean_j(n / ESS_j)`, where:
  - `eps` is the adapted step size;
  - `n` is the stage's number of draws;
  - `ESS_j` is coordinate j's single-chain, unsplit ESS. On the reference
    sequences it equals BlackJAX's `effective_sample_size` to 1e-9.
  - The mean is over the coordinates where `n / ESS_j` is finite.
  - Fewer than 2 draws, or no finite coordinate, leave L at its value.
- **`factor`** is optional and must be positive. Its default 0.4 is
  BlackJAX's `l_factor`.
- **Needs an `@adapt(step_size)` value**, because L is measured in steps.
  Only one value may carry the tag. It is set once and never after warmup.
- **The CSV records it** after the adaptation lines:
  `# laplace_trajectory_length = 2.71 (adapt/mclmc)`, one line per kernel
  in the tree that has one. A CSV without one has no such line.

Reference: `laplace-sample/tests/fixtures/mclmc.lapis`, MCLMC written
to match BlackJAX's kernel step for step.

**MCLMC is approximate.** It is unadjusted: there is no accept/reject
step, so its draws come from a distribution near the posterior, not the
posterior itself.
- The bias shrinks with the energy target (the step size), but it does not
  vanish.
- At 10,000 draws the suite finds it on `eight_schools_nc` (E[tau], z
  −4.8) and on `banana_2`, with |z| above 4. With a 10× smaller target
  those fall to 4.35 and 4.05.
- Use it where approximate draws are acceptable, and check against an
  exact sampler (NUTS) on the quantities you report.
- **Measured on axon example 1** (35 parameters, B1 report §6):
  - MCLMC did not beat NUTS on ESS per second.
  - `init { optimize }` + MCLMC used about 50× less wall time, for a lower
    held-out log predictive density.
  - Whether that changes with size is open (Q35).

**How its tuning compares with BlackJAX's.** `tests/mclmc_tuning.rs`, 5
seeds, the median ratio ours / BlackJAX:

| Target (d = 10) | L, BlackJAX's stage 3 on the true variances | L, BlackJAX's full pipeline | Step size |
| --- | --- | --- | --- |
| standard normal | **0.91** | 0.90 | 1.19 |
| scales 0.1 to 10 | **0.91** | 0.31 | 1.29 |

- The test checks the true-variance column, within 0.67–1.5.
- The difference on the scaled target comes from BlackJAX's metric
  estimate, not from the L rule. Its stage 2 is short and estimates 1–12%
  of the widest coordinates' variances, and a worse metric gives a longer
  L. Run on the true variances, BlackJAX's own stage 3 agrees with ours.

## Warmup-only state (experimental)

*New in the sampler extensions, Phase A4; the names may change.*

Some kernels learn from the chain's own history: an archive of past
points, an estimated scale. If that keeps changing after warmup, every
saved draw comes from a different kernel and nothing guarantees the draws
target the posterior. `@warmup` makes "learn only during warmup" a check
the runtime enforces.

```stan
state {
  array[] vector[dim] archive @warmup;   // growable, empty to start
}
step {
  if (is_warmup) {
    append(archive, q);
  }
  int n = size(archive);
  vector[dim] d = archive[discrete_range_rng(1, n)] - archive[discrete_range_rng(1, n)];
  ...
}
```

- **`@warmup`** goes on a `state` field. Writing it after warmup (with `=`,
  `+=`, `append` or destructuring) stops the run:

  ```
  kernel `demcz`: `archive` is a @warmup field, written at iteration 1001 after
  warmup ended. A @warmup field is frozen once warmup ends, ...
  ```

  Reading it is always fine. `init { }` runs before warmup, so it may write
  it. The check happens at run time, because whether a write runs depends
  on the kernel's own conditions: guard it with `if (is_warmup)`.
  `laplace sampler check` and the editor also **warn** about a write in
  `step { }` that is not inside an `if` or `while` whose condition mentions
  `is_warmup`. It is a warning, not an error: a guard inside a helper
  function, or a condition that stops being true during warmup for another
  reason, is not recognised.
- **`array[] T`** is a growable array of any type `T` (`real`,
  `vector[dim]`, another array...).
  - It starts empty. `append(a, x)` adds at the end, `size(a)` is the
    length, `a[i]` an element (1-based, checked), `a[i, j]` an element of
    one, and `a[i] = x` replaces one.
  - `x` must fit the element type exactly, sizes included. An `int`
    appended to an `array[] real` becomes a real.
  - Arrays work in `state`, as locals, and as function parameters and
    results. They cannot be tuning values or have bounds.
  - **Capacity:** `array[<= N] T` declares the most elements the array
    may ever hold, for example
    `array[<= max_archive] vector[dim] archive @warmup;` with
    `int<lower=1> max_archive = 5000;` in `tuning`. `N` is evaluated when
    the array is declared, so `--set max_archive=20000` raises it. Going
    past it stops the run with an error naming the kernel, the array and
    the capacity. Nested arrays take one at each level:
    `array[<= 10] array[<= 3] real`. Function signatures stay `array[] T`.
  - The JAX backend needs fixed-size buffers, so a `: jax` kernel must give
    every array a capacity. For other kernels `laplace sampler check` and
    the editor **warn** about an array without one; on the CPU backend it
    still works.
  - A state array moves through each step without being copied, and
    `a[i]` and `size(a)` read it in place, so an archive of thousands of
    points costs nothing extra per step.
- **`is_warmup`** is 1 until warmup ends, the same moment for every kernel
  in a `.lapsampler`. **`iteration`** counts this kernel's own steps (1 on
  the first one, warmup included). Under `seq(...)` that is the chain's
  iteration; under `repeat(k, n)` it grows by n per chain iteration; under
  `mix(...)` it counts only the steps this kernel was chosen for.
- **The reference kernel** is single-chain DE-MC-Z (ter Braak & Vrugt
  2008, without the snooker update),
  `laplace-sample/tests/fixtures/demcz.lapis`. It differences two
  archive points, archives every warmup point, and freezes after warmup,
  when its proposal becomes one fixed symmetric mixture, so `propose(...,
  0)` is exact. It passes the must-pass suite and SBC.
  - It mixes about as slowly as a random walk: each chain samples with its
    own archive. Give it RWM-sized budgets
    (`tests/fixtures/demcz.test.toml`).

## Hessian (experimental)

*New in the sampler extensions, Phase A2; the names and the flag may change.*

```stan
(real lp_x, vector[dim] g, matrix[dim, dim] H) = log_density_hessian(x);
(real lp_x, vector[dim] hv) = hessian_vector(x, v);
```

**When to use it.** Hessian kernels are for *small, strongly curved*
models, where local curvature changes so much that no fixed metric fits.
They are not a general improvement over MALA or NUTS. Per step they pay:
- **O(d) gradients for the Hessian.** By default it is finite differences
  of the gradient, about `2d` gradient evaluations (20 at d = 10, 2000 at
  d = 1000).
- **O(d³) for the factorization.** Anything that turns `H` into a metric
  (`eigendecompose_sym`, `cholesky_decompose`, `inverse`) costs this, and
  the O(d²) Hessian itself must be stored.

On the eight-schools reference model (d = 10) the SoftAbs example below
reaches a bulk ESS of 1663 at 117 ESS/s. It needs 40000 draws thinned
1:40 and 160000 Hessians. Plain MALA on the same suite reaches 1542 at
about 50000 ESS/s from 5000 draws thinned 1:5. That is roughly 400×
slower per second. Use a Hessian kernel when the cheaper samplers fail,
not to speed up ones that work.

- `H` is the Hessian of the log density: negative definite near a mode. A
  metric built from it is `-H`, made positive definite where the target is
  not log-concave (SoftAbs, below).
- **Accuracy.** The default finite-difference Hessian (BridgeStan's,
  differences of the autodiff gradient) matches the exact Hessian to
  about 1e-11. On the standard normal (`-I`) and the correlated Gaussian
  (`-Sigma^-1`), the worst relative error over 20 random points was
  1.8e-11 and 4.0e-11. It needs no rebuild and works for every model.
- **`--hessian autodiff`** (on `laplace sample` and `laplace sampler test`)
  rebuilds the model with nested autodiff, once, under its own cache key.
  It is exact to rounding: 0 and 7e-16 on the same two targets. A model
  using functions without forward-mode support (ODE integrators, algebra
  solvers) fails to build that way, and the error says so and suggests
  dropping the flag. The CSV header records the mode
  (`# laplace_hessian = finite_difference` or `autodiff`).
- **In a `.lapsampler`** (*experimental*, B1), a top-level
  `hessian = autodiff;` (or `finite-diff`) sets the mode for that sampler.
  - Precedence: `--hessian`, then the file, then finite differences.
  - `laplace sampler test` and `--sbc` take the file's value too.
  - `autodiff` for a sampler that never uses a Hessian is an error, and
    the message names where it was asked for.
- **`n_hess__`.** The CSV gets an `n_hess__` column after `n_logp__`,
  counting real Hessian and Hessian-vector evaluations. It exists only
  for samplers that can make them, so other CSVs are unchanged. These
  calls are not counted in `n_grad__`.
- **Caching.** The last two Hessians are cached by exact position: the
  current point and the last proposal. A step that needs `H(q)` and
  `H(q')` therefore computes one new Hessian, whether the proposal was
  accepted or rejected. `hessian_vector` is not cached.
- Under a block in a `.lapsampler`: the block's Hessian, with the other
  coordinates held fixed.
- When `lp_x` is `-inf`, `g` and `H` are unspecified: test `is_inf(lp_x)`
  before using them.

Example: simplified manifold MALA with the SoftAbs metric
(`laplace-sample/tests/fixtures/smmala_softabs.lapis`):
- the proposal is `q' ~ N(q + eps²/2 G⁻¹ g, eps² G⁻¹)`, with
  `G = SoftAbs(-H)` computed from `eigendecompose_sym`;
- Metropolis–Hastings uses the reverse density at `G(q')`.

It passes the reference suite and SBC, slowly (above). Its SoftAbs map is
one vector expression, `select(l, l ./ tanh(alpha * l), 1 / alpha)`:
`select` replaces only the 0 / 0 at an eigenvalue of exactly 0. That is 32%
faster on eight schools than a loop over the eigenvalues. Helpers like it
are kernel code, not built-ins
([`kernel-functions.md`](../kernel-functions.md#algorithm-specific-helpers-kernel-code-not-built-ins)).

## Population kernels (experimental)

*New in the sampler extensions, Phase C2 (E7); the names may change.*

```lapis
kernel demc uses population {
  tuning {
    real<lower=0> scale = 1 @adapt(step_size, target_accept = 0.25);
  }
  step {
    int r1 = discrete_range_rng(1, n_others);
    int r2 = discrete_range_rng(1, n_others - 1);
    if (r2 >= r1) {
      r2 += 1;
    }
    real gamma = scale * 2.38 / sqrt(2 * dim);
    propose(q + gamma * (col(others, r1) - col(others, r2)) + 1e-4 * std_normal_rng(dim), 0);
  }
}
```

`uses population` makes a kernel read the other members of its population.
It runs only from a `.lapsampler` with `population { }` (Level 2,
"Populations"). `--sampler demc.lapis` alone is refused, and the
message says how to run it.

| Name | Type | What |
| --- | --- | --- |
| `others` | `matrix[dim, n_others]` | the other half's positions in this block, one member per column, in member order |
| `others_lp` | `vector[n_others]` | their log densities |
| `n_others` | `int` | how many (⌊N/2⌋ or ⌈N/2⌉) |
| `shared_archive` | `matrix[dim, n_shared_archive]` | the population's archive, oldest first (0 columns without `shared_archive { }`) |
| `n_shared_archive` | `int` | its size |

- **Read-only, and fixed for the step.** `others` does not change while
  a member steps, so for a proposal built from it,
  `propose(q_new, log q(q | q_new) - log q(q_new | q))` is the usual
  Metropolis–Hastings correction. A differential-evolution jump is
  symmetric, so its correction is 0.
- **Only in a `uses population` kernel** are these names special. In any
  other kernel they are ordinary identifiers, and existing kernels that use
  them keep working. Inside a population kernel they cannot be redeclared.
- **No member index.** A kernel cannot tell which member it is, which keeps
  every member's update the same kernel. A later tempering feature would
  give each member a runtime-assigned value, such as a temperature,
  instead.
- **Its own random stream.** `discrete_range_rng` and the others draw
  from the member's stream, so the run is deterministic for any thread
  count.
