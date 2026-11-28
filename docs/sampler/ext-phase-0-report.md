# Extensions Phase 0 report (survey)

Phase 0 of `laplace_sampler_extensions.md`: a survey. **No feature code.**
Branch `sampler-ext/phase-0`, from `main` at `c767226`. The only code is a
Hessian spike in `spikes/sampler-ext-phase0/`, which is outside the
workspace. Raw outputs are in `docs/sampler/ext-phase-0/`. Nothing is
pushed.

**Short version.**
- **The plan holds, with six challenges** (section "Challenges to E1–E11").
  The two that matter most:
  - **E2:** do not rebuild with the autodiff Hessian by default. BridgeStan's
    default finite-difference Hessian was already accurate to 1e-11, and on
    a 10-d model it was *faster* than autodiff. The autodiff build also
    cannot compile models with ODE or algebra solvers.
  - **E3:** Stan's dual averaging is tuned for a statistic in [0, 1]. An
    energy-error target of 5e-4 needs a scale-free error signal, or
    adaptation crawls.
- **A1 is half done already.** Every A1 built-in except
  `eigendecompose_sym` exists under its Stan name. A1 is really "the dense
  metric".
- **"Package-level shared functions" do not exist** on any branch, although
  section 1 of the plan says they do. There are no arrays yet either.
- **A bug in today's runtime, confirmed.** A kernel ending in `move()` may
  tag `@adapt(step_size)`. Warmup then drives the step size to 1.3e-103,
  because a missing acceptance counts as 0. A3 is where this gets fixed.
- **E6's reference is BlackJAX, not nuts-rs.** The vendored nuts-rs has
  MCLMC but tunes neither ε nor L ("no adaptation of those is performed
  yet", and it is marked experimental).
- **L-BFGS:** `argmin` 0.11 on plain `Vec<f64>`.
- **0.4 baseline on `laplace-nexus`:** two of the five `move()` kernels pass
  SBC (slice, MCLMC). Three never produce a correct chain (both
  delayed-rejection kernels and GHMC), and the cause is visible in the
  source. Not fixed, as instructed.

## Done
| Step | Commit |
| --- | --- |
| 0.1–0.4 survey, Hessian spike, raw outputs | (this report's commit) |

## Checks
Phase 0 has no feature checks. What was measured:

| Item | Result | Numbers |
| --- | --- | --- |
| 0.2 Hessian (finite differences) vs central differences of the gradient | accurate | max rel. err 1.2e-11; HVP vs H·v 5.8e-9 |
| 0.2 Hessian (autodiff) vs the same | accurate | max rel. err 9.1e-12; HVP vs H·v 3.2e-16 |
| 0.2 cost per call, eight_schools_nc, dim 10 | FD cheaper | gradient 0.8 µs; Hessian FD 17.4 µs (22.6×) vs AD 25.9 µs (31.9×); HVP FD 1.9 µs vs AD 2.7 µs |
| 0.2 build cost of `BRIDGESTAN_AD_HESSIAN=true` | small | model 16.3 s → 18.4 s; once per BridgeStan tree, +6.5 s for `bridgestan_threads_adhessian.o` |
| 0.1 move() + `@adapt(step_size)` | **bug** | passes `sampler check`; step size 1.33e-103 after 300 warmup (`ext-phase-0/move-adapt-bug.txt`) |
| 0.4 nexus suite and SBC | see 0.4 | `ext-phase-0/nexus/` |

## 0.1 Current state

### Adaptation (`laplace-sample/src/adapt.rs`)
- **Parts:**
  - `DualAveraging`: Stan's constants (γ 0.05, κ 0.75, t0 10, μ = ln 10ε). It is
    fed one acceptance per step; NaN becomes 0 and values are clamped to
    [0, 1].
  - `Welford`: diagonal only, with Stan's regularisation
    `n/(n+5)·var + 1e-3·5/(n+5)`.
  - `Schedule`: Stan's windows (75/25/50, doubling, last one stretched),
    restarting dual averaging at each window end.
  - `Adapter`: drives any kernel through `Kernel::tuning()` /
    `set_tuning(Tuning { step_size, inv_metric: Vec<f64> })`, and freezes at
    `end_warmup`.
  - `Adapt`: the `adapt()` combinator wrapping it.
- **The contract:**
  - A kernel says what is adaptable through `Kernel::adaptable()` and
    `default_target_accept()`.
  - For a `.lapkernel` those come from the checker (`check.rs`):
    `@adapt(step_size, target_accept = a)` on a `real`, where the target is
    required (Q14), and `@adapt(metric)` on a `vector[dim]`; at most one of
    each.
- **Where the statistic comes from:** only `StepInfo.accept_prob`.
  - For `propose()` the runtime fills it (`mh_accept`).
  - For `move()` it is `None`, and `Adapter::after_step` uses
    `accept_prob.unwrap_or(0.0)`. Hence the bug above. Nothing in the checker
    stops a `move()` kernel from carrying a step-size tag.
- **Where a second objective plugs in (A3):**
  1. `StepInfo` needs kernel-reported statistics with owned names.
     `extra: Vec<(&'static str, f64)>` exists but takes static names only.
  2. `AdaptConfig.target_accept: f64` becomes an objective
     `{ stat, target, increases }`.
  3. `DualAveraging::update` takes the signed error instead of
     `target − accept`. The shorthand stays bit-identical as long as the
     `accept` path keeps its own NaN → 0 and clamp.
  4. The checker's `adapt_tag` accepts the new arguments.
  5. `stat()` is a new terminal-adjacent built-in.
- **Dense metric (A1) touch points:**
  - `Tuning.inv_metric` (a `Vec<f64>`) becomes a diagonal-or-dense enum.
  - Add a covariance accumulator next to `Welford`.
  - The `metric` context type follows the tag's type.
  - `leapfrog` gains a matrix overload (its signature takes `vector metric`
    today).

### Chain runner (`sample.rs`, `runner.rs`)
- **Threads:** `std::thread::scope`. `--parallel-chains` workers take chain
  indices from an `AtomicUsize`, and a chain runs start to finish on one
  thread.
- **Per chain:**
  - its own BridgeStan `Model` from one shared library;
  - its own `Evaluator` with the position-keyed gradient cache;
  - `chain_rng(seed, chain_id)`: ChaCha8 seeded with `seed`, on stream
    `chain_id`;
  - a separate generated-quantities seed, `gq_seed`.
- **Kernels are `!Send`** (nuts-rs chains are `!Send`). A kernel tree is
  built inside its thread.
- **Blocks** are swept inside one chain by `seq`/`on` (`combinators.rs`).
  `run_chain` is chain-major: warmup, then `end_warmup()` exactly once,
  then draws.
- **Build cache:** `~/.laplace/cache/bridgestan/<key>/`. The key is a
  SHA-256 over the `.stan` text and includes, the BridgeStan version,
  `BUILD_FLAGS = "STAN_THREADS=true"` and the toolchain (`model.rs`). E2's
  flag joins `BUILD_FLAGS`.
- **What a lockstep population runner must change (input for C1):**
  1. **The loop inverts.** Today a thread owns a whole chain. A population
     needs iteration-major stepping with a barrier after each half
     (and after ordinary blocks).
  2. **Pinning.** Because kernels are `!Send`, members cannot migrate
     between threads. Recommendation: a static member → thread partition
     for the whole run. Each thread owns its members' kernels, evaluators
     and one `Model`. Positions are exchanged through a shared snapshot
     buffer that is written only between barriers. The output then cannot
     depend on scheduling, since every member has its own stream.
  3. **Streams:** `chain_rng` uses the stream id `chain_id`. Members need
     an id built from (population, member), chosen so that ordinary runs
     keep today's streams bit for bit.
  4. **`adapt = shared`.** Today `Adapt` is a per-instance wrapper. Shared
     adaptation needs one adapter per block outside the members, fed pooled
     statistics at the barrier.
  5. **Output.** One CSV writer per member, and R-hat across populations.

### Kernel-language features that exist now
- `break`/`continue` (`b279617`), with Stan semantics.
- A standard library (`5dd4e77`); `log_density` is density-only
  (`4679f68`); matrix row/column built-ins (`cb0aad9`); and the parsers
  split into `laplace-sampler-syntax` for the editor (`675eeb8`).
- **The registry:** 145 entries.
  - 18 context entries: `q lp grad dim metric log_density log_density_grad
    leapfrog propose move`, plus the core RNGs and lpdfs.
  - 43 math functions (`builtins.rs`).
  - 84 standard-library functions (`builtins/stdlib.rs`): vectors, linear
    algebra, 18 RNGs, and lpdf/lpmf/lcdf.
- **Not present:**
  - **package-level shared functions**: a `functions {}` block is local to
    its file, and nothing shares one between kernel files;
  - arrays of any kind;
  - `stat()`, `is_warmup`, `iteration` (still the Q11 list);
  - Hessian calls.
- **A1 overlap:**

  | A1 asks for | Exists as |
  | --- | --- |
  | `cholesky_decompose` | same name |
  | `mdivide_left_tri_low` | same name (vector and matrix right-hand side) |
  | `identity_matrix` | same name |
  | matrix-vector product | the `*` operator (`interp.rs`, Matrix × Vector) |
  | `eigendecompose_sym` | split into `eigenvalues_sym` + `eigenvectors_sym` (Stan's names); the tuple form is new |
  | `uniform_int_rng` | `discrete_range_rng(lower, upper)` (Stan's name) |

  **Recommendation:** in A1, add only `eigendecompose_sym` (Stan 2.33+ has
  it too) and drop `uniform_int_rng` in favour of `discrete_range_rng`.
  Two names for one function would be a second way to say the same thing.
  The non-positive-definite error tests are still worth adding where
  missing.

## 0.2 BridgeStan Hessian
- **The pinned crate (`bridgestan = 2.9.0`) exposes both calls.**
  - `Model::log_density_hessian(θ, propto, jacobian, grad, hessian)` returns
    the value and fills the gradient and the row-major N×N Hessian.
  - `Model::log_density_hessian_vector_product(θ, v, propto, jacobian, hvp)`.
- **The build flag:** `BRIDGESTAN_AD_HESSIAN=true` on the `make` line
  (`Makefile`: adds `-DSTAN_MODEL_FVAR_VAR -DBRIDGESTAN_AD_HESSIAN`).
  - It builds a separate `bridgestan_threads_adhessian.o`, so the two
    variants never share an object.
  - `model_info()` reports which variant is loaded.
- **Without it,** BridgeStan uses `stan::math::internal::finite_diff_hessian_auto`
  and `finite_diff_hessian_times_vector_auto`: finite differences of the
  **autodiff gradient**, not of the density. That is why they are accurate.
- **Cost (spike, eight schools nc, dim 10):**
  - finite differences: 17.4 µs per Hessian and 1.9 µs per HVP;
  - autodiff: 25.9 µs and 2.7 µs;
  - a gradient: 0.8 µs.

  Both are O(dim) gradients, and FD won here. One 10-d model is not a
  general verdict; the A2 check should measure a larger model too.
- **Compile cost:** about +2 s per model (16.3 → 18.4 s), +78 KB of `.so`,
  and +6.5 s once per BridgeStan tree for the extra object.
- **Limitation:** BridgeStan's docs say the autodiff Hessian fails to
  compile for models using implicit functions (`algebra_solver`, ODE
  integrators). Those are exactly the models people build custom samplers
  for.

## 0.3 External pieces

### L-BFGS crate
| Crate | License | State | Notes |
| --- | --- | --- | --- |
| `argmin` 0.11.0 (+ `argmin-math` 0.5.1) | MIT OR Apache-2.0 | active, the standard Rust optimization crate | `LBFGS::new(linesearch, m)`, with More–Thuente or backtracking line search; deterministic. The nalgebra backend stops at nalgebra 0.33 and the workspace is on 0.35, so use the default `vec` backend (`Vec<f64>`). |
| `liblbfgs` 0.1.0 | MIT | a single release | a port of libLBFGS; little maintenance |
| `liblbfgs-sys` | — | C binding | a C dependency: no |

**Recommendation: `argmin` on `Vec<f64>`.**
- `Target` already gives lp with `propto = true, jacobian = true`, which is
  exactly E5's objective. No new BridgeStan mode is needed: minimise −lp.
- To check in B1: what `argmin-math`'s `rand` feature adds to the
  dependency tree. A second `rand` version cannot touch the chain streams,
  but it adds build time.

### MCLMC reference (E6)
**nuts-rs** (vendored 0.19.1, `src/mclmc.rs`, `sampler.rs`):
- It has an MCLMC (ESH) integrator with partial momentum refresh,
  `α = exp(−ε/(2L))`.
- Its docs say ε and L "are constants — no adaptation of those is performed
  yet", and the module is marked experimental ("may not return correct
  posteriors"). So it cannot be E6's reference.

**BlackJAX** (`blackjax/adaptation/mclmc_adaptation.py`, Apache-2.0),
`mclmc_find_L_and_step_size`:
- **Defaults:**
  - `frac_tune1 = frac_tune2 = frac_tune3 = 0.1`;
  - `desired_energy_var = 5e-4`, `trust_in_estimate = 1.5`,
    `num_effective_samples = 150`;
  - `diagonal_preconditioning = True`, `l_factor = 0.4`.
- **Initial values:** L = √d and ε = 0.25·√d.
- **Stages 1 and 2, step size.** Per step:
  - `ξ = ΔE²/(d · desired_energy_var) + 1e-8`
  - `w = exp(−½ (ln ξ / (6 · trust_in_estimate))²)`
  - `decay = (n_eff − 1)/(n_eff + 1)`
  - `x̄ ← decay·x̄ + w · ξ/ε⁶`, `t ← decay·t + w`
  - `ε = (x̄/t)^(−1/6)`, capped at `ε_max`.
  - A non-finite step reverts the state and sets `ε_max = 0.8 ε`.
- **End of stage 2:**
  - L = √(Σ var), from the stage-2 draws.
  - With diagonal preconditioning, the variances become the inverse mass
    matrix and L is reset to √d.
  - Then `num_steps2/3` more steps re-tune ε.
- **Stage 3, L from ESS (E6):**
  - run `n3 = round(0.1·num_steps)` steps;
  - compute the single-chain ESS of each coordinate;
  - `τ = n3 / ESS` per coordinate;
  - `L = l_factor · ε · mean(τ over finite entries)`; unchanged if none is
    finite.
- **For E6:** implement stage 3 exactly as above, with `l_factor = 0.4` as
  the default. It reuses `diagnostics::ess`, which is a line-for-line port
  of `posterior`'s Geyer estimator. Two differences from BlackJAX to settle
  in B1:
  - ours is **split**-chain and BlackJAX's call is single-chain (shape
    `(1, n3, d)`). Use the unsplit variant for E6.
  - Ours computes autocovariance by direct sum, O(n²·d). That is fine for
    n3 ≈ 100–1000 at d ≈ 10–100.
- **BlackJAX's step size is not dual averaging.** It is a weighted
  estimator of the ε⁶ scaling law. B1's check ("settings within tolerance
  of the reference") therefore compares two different estimators of the
  same target, and should compare the achieved `Var[ΔE]/d` rather than ε
  bit for bit. See challenge C-E3.

## 0.4 Baseline on `laplace-nexus`

`~/Data_Science_Projects/R/laplace-nexus/laplace/`, at `f8193cd`.
- **What it is:** eight loose `.lapkernel` files. There is no `laplace.toml`
  (so it is not a kernel package) and no `tests/*.test.toml`, so the suite
  ran with its defaults: 4 chains × 1000 warmup + 1000 draws, seed
  20261123.
- **GIST is missing.** `mala.lapkernel` is the Barker proposal (kernel
  `mala_barker_proposal`).
- All eight pass `laplace sampler check`.
- Run from a scratch copy; nothing was written to the repo.

### The five kernels ending in `move()` (suite + `--sbc 200`)
| Kernel | Suite must-pass (std / corr / 8 schools) | SBC 200 | Diagnosis (from the source) |
| --- | --- | --- | --- |
| `slice` | pass / did-not-converge / pass | **pass** (min p 4.1e-4 vs band 3e-5) | Correct as far as SBC can tell. `eta_L`/`eta_R` are reals and never decremented, so `m` does not cap stepping out the way Neal's J/K split does. The brief says "hit-and-run", but the code updates one coordinate at a time. |
| `MCLMC` | pass / dnc / dnc; **banana FAIL** (z −153, healthy chains) | **pass** | Unadjusted, so biased by design at a fixed ε = 1 with no adaptation. The hierarchical normal hides the bias and the banana exposes it. The ESH update and refresh match BlackJAX. A natural first user of A3 + E6. |
| `dr_metropolis` | never moves (R-hat 2e14, ESS 4) | **FAIL** (all 10, p = 0) | (1) `uniform_rng(0, 1) < fmin(0, …)` compares a uniform to a **log** probability ≤ 0, so it never accepts, at either stage. (2) Stage 2 uses `log1m_exp(lp_y1)` where `log1m_exp(fmin(0, lp_y1 − lp))` is meant. |
| `ghmc` | never moves (R-hat 2e14, ESS 4) | **FAIL** (all 10, p = 0) | (1) The same uniform-vs-log comparison. (2) `H0` uses `p` instead of the refreshed `pt`. (3) On accept the momentum is not kept (`p = p1`), and on reject it should become `−pt`, not `−p`. (4) `gamma` has no lower bound. |
| `dr_hmc` | **aborts** on the funnel: "move() to a point where the log density is -inf" | **aborts** (same error) | (1) The same comparison, so stage 1 never accepts. (2) The final `else` does `move(q1)`, the twice-rejected proposal, instead of `move(q)`. Every step therefore moves to an unchecked leapfrog endpoint, which is what crashes on −∞. (3) `log1m(la_gh)` on a log probability needs `log1m_exp`. |

### The other three (must-pass suite only; the plan asked only for `move()` kernels)
| Kernel | Result | Diagnosis |
| --- | --- | --- |
| `adapt_metropolis` | did-not-converge, R-hat 1.6–2.8, ESS 5–7 | `std_normal_rng()` without an argument returns **one real**, so every coordinate gets the same normal. Proposals move only along one line, which is not irreducible for dim > 1. It needs `std_normal_rng(dim)`. |
| `mala` (Barker) | did-not-converge, no bias seen (max \|z\| 2.85) | The same one-real `std_normal_rng()`. Also `w = eps + sqrt(var_est) .* z` adds ε instead of multiplying, so the increment is not symmetric about 0, which Barker's correction assumes. The bias may only show with longer runs. |
| `multiple_try_metropolis` | did-not-converge, no bias seen | Looks correct. It needs a test config with more draws. |

**What this says about laplace rather than the kernels** (input for later
phases, nothing done):
- **The suite has no cheap stuck-chain detector.** R-hat of 2e14 is
  reported as "did-not-converge: give it more draws", which is wrong advice
  for a chain that never moved. Suggest a "chain never moved / acceptance
  0" verdict.
- **The uniform-vs-log mistake appears in three of eight kernels.** A
  `log_uniform_rng()` built-in, or a checker lint for
  `uniform_rng(...) < <expression of a log density>`, would catch it.
  Recommendation: a hint in the docs and the built-in, not a lint, since
  the checker does not interpret expressions.
- **`std_normal_rng()` vs `std_normal_rng(dim)`** is an easy slip that
  type-checks. A warning when a real RNG is broadcast into `vector[dim]`
  arithmetic would catch it, and the editor API already has
  `Severity::Warning`.
- **Kernels with a persistent momentum** (GHMC) need warmup and draws to
  behave the same way. They are fine under E4 because the momentum is not a
  `@warmup` field.

## Challenges to E1–E11

- **C-E1 (dense = diagonal equivalence).** "Exactly the diagonal result" is
  not achievable bit for bit through a general dense path. Momentum through
  a Cholesky factor of `diag(1/m)` gives `sqrt(1/m)·z`, while the diagonal
  path computes `z / sqrt(m)`. These round differently.
  - **Proposal:** check equivalence at the plan's own 1e-10 rule
    (`laplace_kernels.md` §4), on a fixed metric with adaptation off.
  - Alternative: special-case a diagonal matrix, which hides the dense path
    from the test.
- **C-E2 (Hessian build).** Do not switch every Hessian-using sampler to an
  autodiff build automatically. Instead:
  - finite differences (no rebuild, works for ODE models, accurate to
    1e-11) by default;
  - autodiff as an opt-in (`hessian = autodiff` in the `.lapsampler`, or
    `--set`), which then rebuilds under its own cache key.
  - If the autodiff build fails, the error says the model needs finite
    differences.
  - `n_hess__` stays.
  - Alternative (E2 as written): autodiff by default, falling back to FD
    when compilation fails. That costs a failed 20 s build on every ODE
    model.
- **C-E3 (dual averaging on a non-acceptance statistic).** Stan's gains
  assume an error of order 1. For an energy-variance target of 5e-4,
  `target − stat` is about 1e-4 until the step is badly wrong, and then
  arbitrarily large, so adaptation either crawls or blows up.
  - **Proposal:** the generalized path uses a scale-free error,
    `clamp(ln(stat/target), −1, 1)` for positive statistics, or
    `(stat − target)/target`. The sign comes from `increases`. NaN or ∞
    counts as "step much too large".
  - The `accept` shorthand keeps today's `target − accept` path exactly,
    so existing output stays byte-identical.
  - The reported statistic for MCLMC would then be `ΔE²/dim`, with target
    5e-4, `increases = true`. That makes the target BlackJAX's.
- **C-E3b (`move()` kernels with a step-size tag).** Today they pass the
  checker and adapt to zero. After A3, `@adapt(step_size)` on a kernel
  that ends in `move()` and reports no `stat()` should be a **check
  error**. This turns a working-but-broken file into an error, which bends
  "existing files keep working", deliberately. (None of the nexus kernels
  do this.)
- **C-E5 (optimization init).**
  - L-BFGS can fail (non-finite lp, line-search failure, the iteration
    cap). With `starts` = chains, a failed start cannot simply be dropped.
    **Proposal:** a failure is an error naming the start and its reason,
    unless the user sets `on_failure = restart`, which redraws the start
    from the same stream, up to a limit.
  - Combining `init { optimize }` with `population {}` (E10) is undefined
    in the plan. **Proposal:** a check error in this round.
- **C-E6.** Covered in 0.3: the reference is BlackJAX, the ESS is
  single-chain, and `l_factor` defaults to 0.4.
- **E7–E11:** no challenge. The `!Send` constraint (0.1) shapes E8's
  implementation, not its semantics.

## Changes to existing code
- None. Added: `spikes/sampler-ext-phase0/` (the Hessian spike, its own
  `[workspace]` and outside the root workspace via `exclude = ["spikes"]`),
  `docs/sampler/ext-phase-0/`, this report, and questions Q22–Q27 in
  `open-questions.md`.

## Decisions made during the phase
- **The baseline ran on a scratch copy** of `laplace-nexus`, with suite
  defaults, because the library has no test configs. Its
  `did-not-converge` rows are therefore not verdicts on Barker, MTM or the
  slice sampler.
- **The three `propose()` kernels were also run** (must-pass tier only),
  because reading them showed the `std_normal_rng()` slip.
- **The build-timing experiment ran on a copy of the BridgeStan tree,** so
  `~/.laplace/bridgestan` gained no `_adhessian` object.

## Open questions for Metodi
Recorded in `open-questions.md` as Q22–Q27:
- **Q22:** E2's default, FD or autodiff. Recommendation: FD by default,
  autodiff opt-in.
- **Q23:** E3's error scaling for non-acceptance statistics.
  Recommendation: the clamped log ratio.
- **Q24:** make `@adapt(step_size)` on a `move()` kernel without `stat()`
  a check error in A3. Recommendation: yes.
- **Q25:** A1's names. Recommendation: add `eigendecompose_sym`, and use
  `discrete_range_rng` rather than a new `uniform_int_rng`.
- **Q26:** "package-level shared functions" do not exist. Was something
  else meant, or is it a missing feature to schedule? Recommendation: not
  in this plan.
- **Q27:** E5 failure handling, and optimization init with populations.
  Recommendation: an error naming the start (opt-in restart); check error
  for `optimize` + `population`.

## Risks or plan changes for the next phase
- **A1** is smaller than planned: the dense metric, `eigendecompose_sym`,
  and the `leapfrog` overload.
- **A3** carries the most design risk (C-E3) and changes the checker's
  behaviour for `move()` kernels (C-E3b).
- **The SBC requirement for new `move()` kernels is effective:** it caught
  every kernel in the nexus library that is broken. Keep it as specified.
- **0.4 left the nexus kernels as they are.** The delayed-rejection and GHMC
  kernels will need fixing before A3's "generalized HMC fixture" can reuse
  `ghmc.lapkernel`. A3 should write its own fixture.

## Highlighting tokens for laplace_tools
None: Phase 0 adds no syntax. For planning, the plan as written will add:
- keywords `uses`, `population`, `optimize`;
- annotations `@warmup`, `stat =`, `target =`, `increases =`, `from =`;
- context names `is_warmup`, `iteration`, `others`, `others_lp`,
  `n_others`, `log_density_hessian`, `hessian_vector`;
- functions `stat`, `append`, `eigendecompose_sym`;
- the type form `array[]`.
