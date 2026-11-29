# Level 2: compose kernels

> **Experimental in laplace 0.3.0.** Draft wiki page.

A `.lapsampler` file says which kernel updates which parameters:

```text
sampler hybrid {
  library { import langevin }                       // optional: kernel packages
  kernel {
    block(beta)              : nuts()
    block(sigma, tau) as sc  : adapt(langevin::mala, target_accept = 0.6)
    rest                     : adapt(rwm())
  }
  warmup { iterations = 1000; }                     // optional; --warmup overrides
  draws  { iterations = 1000; thin = 1; }           // optional; --draws/--thin override
}
```

```sh
laplace sampler check hybrid.lapsampler --model model.laplace --data data.json
laplace sample model.laplace --data data.json --sampler hybrid.lapsampler
```

Each iteration updates the blocks in order. Each block's kernel moves only
its own parameters, with the others held at their current values (a Gibbs
sweep).

## Blocks

- **Whole parameters only:** `block(beta)`, not `block(beta[1:3])`.
- **One block per parameter:** a parameter may appear in one block only.
- **Coverage is checked:** every parameter must be in some block. A
  missing one is an error, so end with `rest : <kernel>` to take whatever
  is left.
- **Labels:** a block's label is `as <label>`, or its parameter names
  joined with `_`. Labels name the CSV's per-block columns
  (`accept_stat_sc__`, `stepsize_sc__`, ...).
- **Constrained parameters are fine.** A simplex block is updated on its
  unconstrained coordinates, so `simplex[4]` has 3.

## Kernels and combinators

| Expression | Meaning |
| --- | --- |
| `nuts(...)`, `mala(...)`, `hmc(...)`, `rwm(...)` | a built-in, with settings: nuts `step_size, target_accept, max_depth`; mala/rwm `step_size`; hmc `step_size, steps, jitter` |
| `./kernels/k.lapkernel(eps = 0.1)` | a local kernel (Level 3), with tuning values; the path is relative to the `.lapsampler` |
| `langevin::mala(eps = 0.1)` | a kernel from an imported kernel package |
| `adapt(k, target_accept = 0.6)` | adapt `k`'s tagged step size and metric during warmup, then freeze them |
| `seq(k1, k2, ...)` | run each in turn |
| `repeat(n, k)` | run `k` n times |
| `mix(1: k1, 3: k2)` | pick one at random by weight each iteration |

**Adaptation is explicit at Level 2.** `rwm()` runs with its given step
size, and `adapt(rwm())` adapts it. `nuts()` adapts itself and cannot sit
under `adapt()` or `mix()`.

**Imports:**

- `import langevin` brings an installed kernel package into scope (`laplace
  add langevin --path ...`, or `--git ... --tag ...`).
- Versions come only from `laplace.toml` and `laplace.lock`, never from
  the `.lapsampler`.
- The lock is the one in the current directory, as for every `laplace`
  command.

## When composition helps, and when it doesn't

Composition is a tool for geometry NUTS handles poorly. A block may need a
different kind of move, have a much cheaper gradient, or (with `mix`) need
occasional large jumps. It is not a way to make a well-behaved model
faster. In every hybrid we measured on such models, plain NUTS was more
efficient:

| Model | ESS/grad vs NUTS | ESS/s vs NUTS |
| --- | --- | --- |
| Eight schools, NUTS + MALA | 0.31 | 0.29 |
| Correlated Gaussian split in two blocks, NUTS + MALA | 0.60 | 0.54 |
| Simplex model, MALA + NUTS | 0.24 | 0.14 |
| Survival model, MALA + Barker | 0.24 | 0.22 |

Block updates hold the other blocks fixed. When parameters in different
blocks are strongly correlated, each sweep moves only a little, and the
chain needs many more iterations. **Put correlated parameters in the same
block.** Measure with `laplace sampler test hybrid.lapsampler` (the ratio
to plain NUTS is in the table) before switching a model to a hybrid.

## Start at a mode: `init { optimize }` (experimental)

*New in the sampler extensions, Phase B1 (E5); the rules may change.*

```text
sampler from_modes {
  kernel { rest : adapt(rwm()) }
  init {
    optimize(starts = 4, iterations = 2000, on_failure = restart);   // all defaults but starts
  }
}
```

Each chain draws its usual random start (`--init`'s radius), runs L-BFGS
from there to a mode, and then warms up and samples from that mode.

- **The objective** is `lp__` on the unconstrained scale, *with* the
  Jacobian: the density the chain samples. This differs from
  `$optimize()`'s default, which drops the Jacobian, so for a bounded
  parameter the two find different points.
- **`starts = N`** is the number of chains, one optimum each. `--chains`
  with a different number is an error; without `starts`, `--chains`
  decides (default 4).
- **`iterations`** (default 2000, Stan's): a start that has not converged
  by then fails.
- **`on_failure`**:
  - `restart` (default) draws a new random start from the chain's own
    stream, up to 3 times per chain;
  - `error` stops the run at the first failure, naming the reason.
- **Settings are Stan's defaults** and not configurable yet: history 5,
  gradient tolerance 1e-8, objective tolerance 1e-12. A line search that
  can make no more progress counts as converged only where the gradient is
  small (every entry below 1e-3).
- **Same seed, same optima, same CSVs.** The optimizer draws no random
  numbers.
- **The CSV header** records it:
  - `# laplace_init = optimize(...)`, the settings in full;
  - `# laplace_ensemble = optimize (...)`;
  - `# laplace_optimum_lp`, `# laplace_optimum_iterations` (with how it
    stopped and the gradient evaluations, failed starts included),
    `# laplace_optimum_restarts` (`0`, or how many starts were redrawn and
    why each failed) and `# laplace_optimum_unconstrained`.
- **Cross-chain R-hat is not meaningful here.** Chains that start at
  different modes may stay there, which R-hat would report as poor mixing.
  The chains are an ensemble of local explorations, not independent draws
  of one chain's distribution.
- **The summaries say so too** (B1). `laplace-sample sample` ends with a
  note to that effect, `laplace sampler test` prints it under its table
  (whose R-hat and "did not converge" verdicts it qualifies), and
  cmdlaplacer's `laplace_sample()` reads `# laplace_ensemble` and adds a
  message to the fit.
- `laplace sampler test` and `--sbc` run the same optimization before each
  chain.

### Metric from the Hessian (experimental, B1)

```stan
init {
  optimize(starts = 4);
  metric = hessian;
}
```

- **What it sets:** each chain's dense metric is `-H^-1`, where H is the
  Hessian of `lp__` at that chain's optimum. On a Gaussian that is exactly
  the covariance.
- **How H is computed:** by the model's `--hessian` mode, finite
  differences unless you pass `--hessian autodiff`.
- **What it needs:** a kernel on the whole model with a `matrix[dim, dim]`
  `@adapt(metric)`, such as `rest : adapt(./am_dense.lapkernel)`. Every
  such kernel in the tree gets the metric. With none, it is an error.
- **Warmup afterwards:**
  - `metric = hessian` **keeps the metric for the whole run**. An adapted
    kernel adapts only its step size, by dual averaging over the whole
    warmup.
  - `metric = hessian_adapt` starts from it, and Stan's windows replace it
    at each window end, as without `init { }`.
  - A bare kernel, which is not adapted, keeps the metric and its step
    size.
  - Why keep it: on the correlated Gaussian the windows' early estimates
    are worse than the exact metric, and replacing it lost most of its
    benefit (B1 report §3).
- **When it suits:** **near-Gaussian posteriors**, where the curvature at
  the mode describes the whole posterior.
  - Hierarchical models can have **degenerate modes**, for example a group
    scale at 0, where the curvature is unbounded in one direction and flat
    in another. There it does not describe the posterior.
  - Funnels, multimodal and heavy-tailed posteriors are poorly described
    by one Gaussian. Use `hessian_adapt` or an adapted metric there.
- **Warnings** (on stderr, and as `# laplace_init_metric_warning` lines):
  - `-H` is not positive definite at the optimum (a flat or saddle
    direction). That chain keeps the kernel's default metric.
  - The condition number of `-H` exceeds 1e8. The metric is used, but it
    is nearly singular.
- **In the CSV:** `# laplace_init` ends `; metric = hessian` (or
  `hessian_adapt`), and `# laplace_init_metric` records what each chain
  got and the condition number.

## Populations: `population { }` (experimental)

*New in the sampler extensions, Phase C2 (E7–E10); the rules may change.
Design: [`population-design.md`](../population-design.md).*

```text
sampler demc {
  kernel {
    block(f) : adapt(./demc.lapkernel)     // a kernel that `uses population`
    rest     : nuts()                      // ordinary blocks are fine too
  }
  population {
    size = 32;                             // members per population, >= 6
    adapt = shared;                        // or per_member
    init_jitter = 0.1;                     // only used with a JSON --init
    shared_archive { initial = 100; thin = 10; max = 1000; }   // optional
  }
}
```

`--chains K` now runs **K independent populations of `size` members**.
The members of a population interact: a population kernel (Level 3,
"Population kernels") reads the other members' positions, which is how
ensemble methods such as differential-evolution MCMC (DE-MC) build their
proposals.

- **Two halves.** A population block updates half A (members
  1..⌈N/2⌉) while it reads half B's current positions, then half B while
  it reads A's new ones. Within a half, a member's `others` is fixed for
  the step, so every update is a valid Metropolis–Hastings step and the
  population as a whole keeps the right distribution. Ordinary blocks
  update every member on its own.
- **Adaptation.** `adapt = shared` (default) pools every member's warmup
  steps, in member order, into one adaptation per population: all members
  end warmup with the same step size and metric. `per_member` adapts each
  member on its own, like an ordinary chain.
- **Shared archive** (`shared_archive { }`, for kernels that read
  `shared_archive`, such as DE-MC-Z):
  - it starts as the members' initial positions plus jittered copies, up
    to `initial` entries (default 10·d, for a block of dimension d);
  - every `thin` warmup iterations (default 10) the members' positions are
    appended, keeping at most `max` entries (default 1000·⌈d/10⌉), oldest
    first;
  - it is **frozen after warmup**, with any seed entries removed once
    enough visited states exist, so every saved draw comes from one fixed
    kernel.
- **`--init`:** a radius works as usual, each member drawing its own
  start. A JSON file gives every member the same point, which would leave
  an ensemble move nothing to move along, so each member starts at the
  point plus uniform(−`init_jitter`, `init_jitter`) on each unconstrained
  coordinate. One file only.
- **Threads.** A pool of `--parallel-chains` workers (default: the cores),
  members assigned round-robin. **The CSVs are byte-identical for every
  `--parallel-chains`.** stderr reports how long the workers waited at
  the half-step barriers. For a cheap density that wait dominates, so
  population mode is for expensive densities.
- **Checks:**
  - `size` must be at least 6 (halves of at least 3);
  - a warning when it is less than twice a population block's dimension,
    because the moves then span only part of the space (E11; shown at run
    time and by `laplace sampler check --model`);
  - a population kernel needs the section, and the section needs one;
  - not with `init { optimize }` (yet).
- **Output:** one CSV per member, `<model>-<k>-<j>.csv`, with
  `# id = (k − 1)·N + j` and these header lines:
  ```
  # laplace_population = 2 (of K = 4)
  # laplace_member = 13 (of N = 32; half A = 1..16)
  # laplace_population_adapt = shared
  # laplace_population_shared_archive = initial 100, thin 10, max 1000 (block f)
  # laplace_ensemble = population (members of a population interact: ...)
  ```
- **R-hat and ESS across members are not meaningful**, because members
  are not independent chains. Compare populations instead:
  - **nested R-hat** (Margossian et al. 2024), with the populations as
    superchains. It needs `--chains 2` or more, and a run with one
    population warns.
  - **The population ESS**, from each population's mean series. The ESS
    computed as if members were independent is reported beside it, and the
    gap shows how much they move together.
  - In R, cmdlaplacer's `laplace_sample()` returns all K·N members as
    chains, with a message saying this. `laplace_population_summary(fit)`
    gives both numbers per variable.

## The CSV

With several blocks:

- every block gets its own columns (`accept_stat_<label>__`, and so on);
- the standard columns are `NaN` where one value cannot describe several
  kernels;
- `divergent__` is any block's divergence, and `n_grad__`/`n_logp__` are
  totals;
- one `# laplace_kernel_<label> = <expression> <version> sha256:<hash>`
  line per block records exactly what ran.

One block covering the whole model writes the standard, unsuffixed
columns.
