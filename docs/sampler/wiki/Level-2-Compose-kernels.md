# Level 2: compose kernels

> **Experimental.** Written for laplace 0.7.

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
  (`accept_stat_sc__`, `stepsize_sc__`, ...), and say which kernel
  `--set` changes: `--set sc.step_size=0.1`, or `--set rest.step_size=0.1`
  for the `rest` line. Without a label, `--set` changes the file's first
  kernel.
- **Constrained parameters are fine.** A simplex block is updated on its
  unconstrained coordinates, so `simplex[4]` has 3.

## Kernels and combinators

| Expression | Meaning |
| --- | --- |
| `nuts(...)`, `mala(...)`, `hmc(...)`, `rwm(...)` | a built-in, with settings: nuts `step_size, target_accept, max_depth`; mala/rwm `step_size`; hmc `step_size, steps, jitter` |
| `demc()`, `demcz()` | built-in population kernels, for a file with `population { }` (below) |
| `sgld(...)`, `sghmc(...)` | built-in stochastic-gradient kernels, only on the JAX backend ([Level 4](Level-4-Run-on-JAX.md)) |
| `./kernels/k.lapis(eps = 0.1)` | a local kernel (Level 3), with tuning values; the path is relative to the `.lapsampler` |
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
- Versions come only from `laplace.toml` and `laplace.lock`.
  `import langevin@1.2.0` does not pick a version: it is an error unless
  the lock pins exactly that one.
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
  `@adapt(metric)`, such as `rest : adapt(./am_dense.lapis)`. Every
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
sampler demcz {
  kernel {
    block(f) : adapt(demcz())          // a kernel that `uses population`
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
  - the default `max` does not grow with warmup, on purpose. Keeping more
    means keeping earlier warmup states, which made DE-MC-Z mix worse on
    the ODE benchmark: at 1000, 2000, 3200 and 6480 entries the worst
    population ESS was 4366, 5466, 817 and 547 (seed 3). A long run prints
    a `note:` saying how many entries were dropped (C4, Q40);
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

### When to use population mode (experimental, C3)

**Use it when NUTS is not an option or not the right tool, not to speed up
a model NUTS samples well.** Each member moves using the others' positions
instead of a gradient, so it pays off where gradients are the problem:

- **Expensive or unreliable gradients.** ODE models, simulators, models
  with numerical solvers. DE-MC, DE-MC-Z and the stretch move use only
  densities, so a gradient that is noisy, wrong or unavailable does not
  matter to them. Through BridgeStan a density is *not* much cheaper than
  a gradient: on a Lotka–Volterra ODE model (8 parameters, `ode_rk45`)
  both cost about 237 µs. What a population wins there is mixing per
  evaluation. DE-MC-Z at K = 4, N = 32, 2000 draws per member reached a
  worst population ESS of 4366, 2.2× NUTS's ESS per evaluation and 2.1×
  its ESS per core-second. Its nested R-hat, 1.0006, is still above the
  strict limit below; it is about what Monte Carlo noise alone gives at
  this length (C3 report §5).
- **Strong linear correlations.** DE-MC, DE-MC-Z and the stretch move are
  affine invariant: a correlated Gaussian costs them what a standard normal
  does.
- **Several separated modes.** An ensemble spread over the modes can carry
  members between them through difference moves, which no local sampler
  can. The suite does not test this yet. Confirm with nested R-hat across
  populations that started apart.
- **Not for high dimensions.** A population needs at least about 2·d
  members (a warning below that, E11), and difference moves slow down as d
  grows. On a 33-parameter neural network (axon example 7), DE-MC and
  DE-MC-Z at N = 72 had not converged after 5000 draws per member (nested
  R-hat 1.011 and 1.014), where NUTS reached bulk ESS 369 with R-hat
  1.019.

**Which kernel:**

| Kernel | Moves along | Tuning | Notes |
| --- | --- | --- | --- |
| DE-MC (ter Braak 2006) | the difference of two other members | `scale`, adapted to 25% acceptance | the simplest; needs N > d |
| DE-MC-Z (ter Braak and Vrugt 2008) | the difference of two archive entries | as DE-MC; `shared_archive { }` | the archive holds many past states, so N can be small; the best of the three on the ODE model |
| stretch move (Goodman and Weare 2010) | the line through one other member | `a = 2`, not adapted | no tuning at all; mixed more slowly per iteration than DE-MC on the suite |

DE-MC and DE-MC-Z are built in: `adapt(demc())`, and `adapt(demcz())` with
a `shared_archive { }`. All three are also Lapis files in
`laplace-sample/tests/fixtures/population/`, which pass the must-pass suite
and SBC. Copy one as a starting point.

### Reading nested R-hat

Members of a population are not independent, so **compare populations**,
not members. Nested R-hat (Margossian et al. 2024) is
`sqrt(1 + B/W)`, where:
- B is the variance between the K population means;
- W is the variance within populations: between their members' means, plus
  within each member.

Populations that started apart and now agree give B ≈ 0 and nested R-hat
close to 1.

- **It is computed on rank-normalized draws**, as ordinary R-hat is
  (`posterior::rhat_nested(posterior::z_scale(x))`). This differs from
  `posterior::rhat_nested()` called directly, which uses the raw draws.
- **Its threshold is tighter than 1.01, and depends on the run** (C4).
  - At stationarity B still carries the Monte Carlo error of each
    population's mean, about 1/ESS_k for population k, so a converged run
    sits near `sqrt(1 + 1/ESS_k)`, not at 1.
  - The paper corrects for that noise (§3.4): exactly with one draw per
    chain (eq. 29, `1/M`), and with an ESS estimate for long chains (its
    "Alternatively" option). laplace uses the second:
    `nR-hat ≤ sqrt(1 + mean_k(1/ESS_k) + τ)`, never above 1.01.
  - ESS_k comes from population k's own mean series, so disagreement
    *between* populations cannot loosen it.
  - `τ = 1/(5·ESS)` for the ESS you need (§4.2): it bounds what is left,
    the nonstationary part, at a fifth of the Monte Carlo variance you
    accept. For the suite's ESS of 400, τ = 1/2000.
  - A typical limit is 1.0003–1.0010; each quantity gets its own.
    `laplace sampler test`, the release gate, stderr and cmdlaplacer's
    `laplace_population_summary()` (`rhat_nested_limit`) all use it.
  - C3 used the paper's other long-chain option, `sqrt(1 + τ)` ≈ 1.00025,
    which the paper calls "likely conservative". A converged run failed it
    43% of the time at an ESS of 2000 per population.
- **Use at least 8 populations** (`--chains 8`). The paper recommends K
  between 8 and 256. With few populations B is estimated from few means,
  so nested R-hat is noisy and can look fine by chance.
- **The population ESS is the one to quote.** `ess_members`, which treats
  members as independent, is printed beside it, and the gap shows how much
  members move together. On axon example 7 the members' ESS was 3–6 times
  the population ESS.

### What the barriers cost

Each half-step ends at a barrier, so every worker waits for the slowest
member of the half. stderr reports the share of wall time spent waiting.

- **On a cheap density** (microseconds), the work between barriers is
  tiny. Adding workers stops helping at about 8: on a 10-d normal, 4
  workers gave 3.2× and 8 or 16 gave 4×.
- **On an expensive density with uneven cost** the waiting is load
  imbalance, not the barrier itself. On the ODE model a density costs about
  240 µs, but the adaptive solver takes more steps in some regions, and the
  slowest member holds everyone up. DE-MC-Z scaled 2.9× on 4 workers, 4.3×
  on 8 and 5.0× on 16, waiting 21%, 38% and 49% of the time. DE-MC, whose
  members wandered into stiff regions, waited 77%.
- **What helps:** more members per worker, which evens out the sum, and
  `--parallel-chains` at or below the number of members in a half divided
  by 4. None of this changes the output: the CSVs are byte-identical for
  every `--parallel-chains`.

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
