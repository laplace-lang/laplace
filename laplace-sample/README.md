# laplace-sample

> **Experimental in laplace 0.3.0.** Custom samplers are new: the file formats,
> commands and CSV columns may still change. Stan's NUTS through CmdStan stays
> the default way to run a laplace model, and nothing here changes it.

`laplace-sample` is the optional custom-sampler runtime for laplace. It runs
a compiled model through [BridgeStan](https://github.com/roualdes/bridgestan)
and writes one CmdStan-style CSV per chain, which `cmdstanr::as_cmdstan_fit()`
reads (or `cmdlaplacer::laplace_sample()` from R). It is a separate binary:
`laplace sample ...`, `laplace sampler ...` and `laplace new kernel` find it
on `PATH` and forward their arguments.

```sh
cargo install --path laplace-sample --root ~/.local --force
laplace sample model.laplace --data data.json --sampler mala --seed 1
```

`laplace-sample` has the compiler's version and is released with it. When
`laplace` hands a command to a `laplace-sample` of another version, it warns,
naming both versions and the install command for the matching one.

## Three levels

| Level | You write | Example | Guide |
| --- | --- | --- | --- |
| 1. Pick a sampler | nothing | `--sampler mala`, `--sampler ./kernels/k.lapkernel` | [Level 1](../docs/sampler/wiki/Level-1-Pick-a-sampler.md) |
| 2. Compose kernels | a `.lapsampler` | `block(beta) : nuts()`, `rest : adapt(mala())` | [Level 2](../docs/sampler/wiki/Level-2-Compose-kernels.md) |
| 3. Write kernels | a `.lapkernel` | one `step { ... }` ending in `propose()` or `move()` | [Level 3](../docs/sampler/wiki/Level-3-Write-kernels.md) |

Kernels can be packaged and shared like function libraries (`kind =
"kernels"`, see the main README's "Kernel packages"), tested on a reference
suite (`laplace sampler test`), and checked by simulation-based calibration
(`laplace sampler test --sbc N`).

**Dense metric (experimental, sampler extensions A1).** A `.lapkernel` may tag
a `matrix[dim, dim]` with `@adapt(metric)`; warmup then adapts the full
covariance (CmdStan's `metric=dense_e`) instead of per-coordinate variances,
and `leapfrog` accepts the matrix. See
[Level 3, "Dense metric"](../docs/sampler/wiki/Level-3-Write-kernels.md#dense-metric-experimental).
The built-in kernels keep a diagonal metric.

**Adaptation targets (experimental, sampler extensions A3).**
`@adapt(step_size, stat = "name", target = x, increases = true|false)`
adapts the step size toward any statistic the step reports with
`stat("name", v)`. `target_accept = x` stays, as shorthand for
`stat = "accept", target = x`. An optional `gain` scales the error
(default 1 for acceptance, 0.25 for any other statistic). A kernel ending
in `move()` now adapts by
reporting `stat("accept", a)`; without it, a step-size tag on such a kernel
is a check error. See
[Level 3, "Adaptation targets"](../docs/sampler/wiki/Level-3-Write-kernels.md#adaptation-targets-experimental).

**Trajectory length from ESS (experimental, sampler extensions B1).** A
kernel's `real L @adapt(trajectory_length, from = "ess")` is set at the end
of warmup by BlackJAX's MCLMC rule, `L = 0.4 * eps * mean(n / ESS)`, using
the draws of the last 10% of warmup. The CSV records the value. See
[Level 3, "Trajectory length from ESS"](../docs/sampler/wiki/Level-3-Write-kernels.md#trajectory-length-from-ess-experimental).

**Start at a mode (experimental, sampler extensions B1).** A
`.lapsampler` may have `init { optimize(starts = 4); }`. Each chain then
runs L-BFGS on `lp__` (Jacobian included) from its random start, and
warms up from the mode it finds. `starts` is the number of chains, and the
CSV header records each optimum. Cross-chain R-hat is not meaningful for
such an ensemble. See
[Level 2, "Start at a mode"](../docs/sampler/wiki/Level-2-Compose-kernels.md#start-at-a-mode-init--optimize--experimental).

**Shared functions (experimental, sampler extensions A5).** A
`functions { }` block outside the kernel is shared with every kernel in
the same package, which is the `.lapkernel` files of one directory, so a
helper is written once. A file may hold only shared functions
(`kernels/common.lapkernel`). Shared functions are private to the package,
and a name collision is an error. See
[Level 3, "Shared functions"](../docs/sampler/wiki/Level-3-Write-kernels.md#shared-functions-experimental).

**Warmup-only state (experimental, sampler extensions A4).** A `state`
field tagged `@warmup` may only be written during warmup: a write after it
stops the run with an error naming the kernel, the field and the iteration.
The growable array `array[] T`, with `append(a, x)` and `size(a)`, holds
what such a kernel learns (an archive of past points), and `is_warmup` and
`iteration` say where the chain is. The reference kernel is single-chain
DE-MC-Z (`tests/fixtures/demcz.lapkernel`). `is_warmup` and `iteration` are
now reserved names. See
[Level 3, "Warmup-only state"](../docs/sampler/wiki/Level-3-Write-kernels.md#warmup-only-state-experimental).

**Hessian (experimental, sampler extensions A2).** A `.lapkernel` can call
`log_density_hessian(x)` and `hessian_vector(x, v)`. They are for *small,
strongly curved* models, not a general improvement over MALA:
- a finite-difference Hessian costs about `2 * dim` gradients;
- turning it into a metric costs O(dim³);
- on eight schools the reference Hessian kernel was roughly 400× slower
  per second than plain MALA.

By default BridgeStan computes both by finite differences of the
autodiff gradient: about 1e-11 from the exact Hessian, no rebuild, and
it works for every model. `--hessian autodiff` (on `sample` and
`sampler test`) builds the model a second time with nested autodiff,
cached separately. That build fails for models whose functions lack
forward-mode support (ODE integrators, algebra solvers). The CSV header
records the mode (`# laplace_hessian = ...`). A `.lapsampler` may set it
with a top-level `hessian = autodiff;`, which `--hessian` overrides
(experimental, B1). See
[Level 3, "Hessian"](../docs/sampler/wiki/Level-3-Write-kernels.md#hessian-experimental).

## When to use it, and when not

**Use plain NUTS unless you have a reason not to.** Composing kernels is a
tool for geometry NUTS handles poorly: a block that needs a different kind
of move, multimodality, a block whose gradient is much cheaper than the
rest. It is **not** faster in general. On every well-behaved model we
measured, the hybrids lost to plain NUTS, both per gradient and per second:

| Model | Hybrid | ESS/grad vs NUTS | ESS/s vs NUTS |
| --- | --- | --- | --- |
| Eight schools (non-centred) | `block(theta_tilde): nuts()`, `block(mu, tau): adapt(mala())` | 0.31 | 0.29 |
| Correlated Gaussian, split in two blocks | `block(a): nuts()`, `block(b): adapt(mala())` | 0.60 | 0.54 |
| Simplex model | `block(theta): adapt(mala.lapkernel)`, `rest: nuts()` | 0.24 | 0.14 |
| Survival (Weibull-type, real data) | `block(eta0, beta): adapt(langevin::mala)`, `rest: adapt(langevin::barker)` | 0.24 | 0.22 |

The reason is geometry. A block update moves one block with the others held
fixed, so strongly correlated parameters in different blocks mix slowly.
The survival posterior has correlations up to 0.91 between blocks.
(`docs/sampler/phase-3-report.md`, `phase-4-report.md`.)

Where something else did win, it was on geometry NUTS finds hard. These are
the reference suite's report-only toy targets (`docs/sampler/phase-5/`), not
evidence about real models:

| Target | Kernel | Result | ESS/s vs NUTS |
| --- | --- | --- | --- |
| Bimodal Gaussian mixture | `rwm` | passes (mass in each mode) | 9.9 |
| Banana (Rosenbrock-type) | `hmc` | passes | 13.7 |

**Population mode** (*experimental*, extensions C2–C3) runs `--chains K`
populations of N interacting members, for density-only ensemble kernels
(DE-MC, DE-MC-Z, the stretch move). It is for models whose gradients are
expensive or unreliable (ODE models, simulators), for strong correlations
(the kernels are affine invariant) and for separated modes. It is not for
models NUTS already samples well, nor for high dimensions:

| Model | Sampler | Result |
| --- | --- | --- |
| Lotka–Volterra ODE (8 parameters) | DE-MC-Z, K = 4, N = 32, 2000 draws | population ESS 4366, about 2× NUTS's ESS per core-second; nested R-hat below its limit for every quantity (closest: `lp__`, 1.00060 against 1.00066) |
| axon example 7 (33-parameter network) | DE-MC / DE-MC-Z, K = 4, N = 72, 5000 draws | not converged (nested R-hat 1.011 / 1.014); NUTS: bulk ESS 369 |

Its diagnostics compare populations: nested R-hat and the population ESS
(R-hat across interacting members means nothing). See
[Level 2, "Populations"](../docs/sampler/wiki/Level-2-Compose-kernels.md#populations-population---experimental)
for when to use it, how to read nested R-hat and what the barriers cost.

**Check before you trust a sampler.** Run `laplace sampler test` on it
(below). The CSV header records exactly which kernels produced a run, and
`n_grad__` / `n_logp__` record what it cost.

## Output

A run writes `<model>-<chain>.csv` in the format CmdStan writes:

- **Header comments:** the seed, the run settings, the sampler and its
  hash, and one provenance line per kernel line:

  ```text
  # laplace_kernel_reg = adapt(langevin::mala) langevin@0.1.0 sha256:664d1a...
  ```

  That is the kernel expression, where it came from (a package version
  from `laplace.lock`, `local`, or laplace-sample's version for
  built-ins), and the hash of its source.
- **Standard columns:** `lp__`, `accept_stat__`, `stepsize__`,
  `treedepth__`, `n_leapfrog__`, `divergent__` and `energy__`. A column
  that does not apply to a kernel is `NaN`, never 0. For a kernel ending in
  `move()`, `accept_stat__` is the `stat("accept", a)` it reports, else
  `NaN` (*experimental*, A3).
- **Cost columns:**
  - `n_grad__`: gradient evaluations;
  - `n_logp__`: density-only evaluations (`rwm`, and `propose()`/`move()`
    in a kernel that never reads `grad`);
  - `n_hess__` (*experimental*): real Hessian and Hessian-vector evaluations
    (cache hits are free).
    The column exists only for a sampler whose kernels call
    `log_density_hessian` or `hessian_vector`.

  With `--thin`, a saved row counts every iteration since the previous
  saved row, so the column sums to the run's cost.
- **Several blocks:** per-block columns `accept_stat_<label>__`,
  `stepsize_<label>__`, `divergent_<label>__`, `energy_<label>__`,
  `treedepth_<label>__` and `n_leapfrog_<label>__`.

A density-only evaluation is cheaper than a gradient but not free. It costs
0.75–0.98 of a gradient's time, because BridgeStan has to run Stan's
autodiff forward pass to drop constant terms.

## Testing a kernel

```sh
laplace sampler test mala                       # a built-in
laplace sampler test kernels/k.lapkernel        # a local kernel
laplace sampler test langevin::mala             # an installed kernel package's
laplace sampler test hybrid.lapsampler          # a composed sampler
laplace sampler test kernels/k.lapkernel --sbc 200
```

**The reference suite.** Three targets must pass:

- a standard normal (10-d);
- a correlated Gaussian with condition number 100;
- non-centred eight schools, against a long CmdStan reference.

Three more are reported but don't gate anything: Neal's funnel, a banana
and a bimodal mixture.

- **The rule:** every checked moment within 4 Monte Carlo standard errors,
  and only when the chains are healthy (R-hat < 1.01, bulk ESS > 400).
  Unhealthy chains are "did not converge", which asks for more draws,
  never a looser threshold.
- **The table:** ESS per gradient, ESS per second, gradient and
  density-only evaluations, and the ratio of both efficiencies to plain
  NUTS on the same target. The ratios are information, never a threshold.
- **Draw counts:** each kernel's `tests/<kernel>.test.toml` (`laplace new
  kernel` writes one).
- **Exit code:** non-zero when a must-pass target does not pass.
- **Population samplers** (*experimental*, C3): `chains` counts
  populations (default 8), `population = N` in the test file sets the
  members.
  - A row is judged by **nested R-hat across populations**, on
    rank-normalized draws, and by the **population ESS > 400**.
  - Each quantity has its own limit (C4),
    `sqrt(1 + mean_k(1/ESS_k) + 1/(5·400))`, never above 1.01. ESS_k is
    population k's own ESS. This is Margossian et al. 2024, §3.4: eq. 29
    and its "Alternatively" option for long chains. The table prints the
    range of limits under it.
  - Population test files still need more draws than ordinary ones: the
    fixtures use 3000–24000 per member, down from C3's 20000–60000.
  - The release gate runs a population kernel through its
    `tests/<kernel>.lapsampler` (below).

**Simulation-based calibration.** `--sbc N` draws N datasets from a
built-in hierarchical normal model and checks that the ranks of the true
values among the sampler's draws are uniform, with simultaneous ECDF
bands. NUTS passes. A MALA with its Metropolis-Hastings correction dropped
fails on every quantity (`tests/fixtures/broken_mala.lapkernel`). For a population sampler, each replicate is one population, and the
ranked draws rotate over its members.

**The release gate.** `laplace release` on a kernel package runs every
kernel through the must-pass tier first. `--skip-sampler-tests` opts out,
and says so.

**Population kernels** (*experimental*, C4) cannot run alone, so a kernel
package gives each one a test sampler:
- `tests/<kernel>.lapsampler` sits beside `tests/<kernel>.test.toml` and
  runs the kernel in a population, e.g.
  `kernel { rest : adapt(../kernels/<kernel>.lapkernel) }` and
  `population { size = 20; }`.
- `laplace sampler test kernels/<kernel>.lapkernel` runs it, and so does
  the release gate. Rows are judged by nested R-hat and population ESS.
- A missing test sampler, or one that does not run that kernel, is an
  error that says what to write.

## Speed: interpreted kernels and the Rust `Kernel` trait

A `.lapkernel` runs in a tree-walking interpreter. Measured overhead:

- **GP library model:** 5.1 µs per MALA step, 3.5% of one gradient
  (147.8 µs). The interpreter is invisible.
- **Densities costing about 1 µs** (the suite's Gaussians, eight
  schools): the overhead dominates. The interpreted `mala.lapkernel`
  makes bit-identical draws to the built-in Rust `mala` at about 1/6 of
  its ESS per second.
- **Per-coordinate loops:** the Barker kernel runs at about 47 µs per
  step on a 10-d standard normal.

When to write a kernel in Rust instead, by implementing the `Kernel` trait
in `laplace-sample/src/kernel.rs` as the built-ins in
`src/kernels/` do:

- the model's gradient costs a few µs or less **and** the kernel is
  hot; or
- the step loops over coordinates in the kernel language.

Otherwise the `.lapkernel` is the better choice: readable, recorded in the
CSV header by its hash, and shareable as a package. The interpreter will
not be optimised before v1 (Q19).

## Editor support

`laplace_sample::editor` checks `.lapkernel` and `.lapsampler` text and
returns positioned diagnostics, with no BridgeStan or compiled model; see
`docs/sampler/lsp-integration.md`.

## How a model gets built

- A `.laplace` file is compiled with `laplace build` first (in its own
  directory, so `build/<name>.stan` stays on disk); a `.stan` file is used
  as is.
- The BridgeStan source (pinned 2.9.0) is downloaded once to
  `~/.laplace/bridgestan/` and verified against a pinned SHA-256. Its
  Makefile then downloads the matching `stanc`. Point `LAPLACE_BRIDGESTAN` at
  an existing BridgeStan 2.9.0 tree to skip the download.
- The compiled model library is cached in `~/.laplace/cache/bridgestan/`
  (`LAPLACE_SAMPLE_CACHE` to move it), keyed by the `.stan` text, every file
  it `#include`s, the BridgeStan version and the toolchain below. A rerun of
  an unchanged model does not recompile.

### Which C++ compiler

The first match wins, and the choice is printed on every run
(`Compiler: ...`):

1. `LAPLACE_CXX`, then `CXX`, from the environment.
2. The `CXX` set in the `make/local` of the CmdStan that cmdstanr uses:
   `CMDSTAN` if set, else the newest `~/.cmdstan/cmdstan-<version>`. Only
   `CXX` is taken from that file.
3. Otherwise `make`'s default: BridgeStan's own `make/local` if it sets
   `CXX`, else the system compiler.

Step 2 is there so laplace-sample and CmdStan build models with the same
compiler, so their timings compare like with like. It is not a promise of
speed. The compiler changes gradient time a lot, and which one is faster
depends on the model. Measured with the same BridgeStan build
(`docs/sampler/phase-1-report.md`, "Follow-up"):

| Model | g++ | clang++ |
| --- | --- | --- |
| gp (`gps::rbf_cov`) | 203 µs | 148 µs |
| survival (Makeham) | 70 µs | 121 µs |
| ts (AR) | 21 µs | 26 µs |

For the fastest build of a particular model, try both with `LAPLACE_CXX`.

## Environment variables

| Variable | Effect |
| --- | --- |
| `LAPLACE_CXX` | C++ compiler for model builds (takes precedence over `CXX`) |
| `CXX` | C++ compiler, if `LAPLACE_CXX` is not set |
| `CMDSTAN` | CmdStan installation whose `make/local` `CXX` is used |
| `LAPLACE_BRIDGESTAN` | Use this BridgeStan source tree instead of downloading |
| `LAPLACE_SAMPLE_CACHE` | Model build cache directory |
| `LAPLACE_BIN` | The `laplace` binary used for `.laplace` inputs |
| `STANC` | Passed through to BridgeStan's Makefile: use this `stanc` |
