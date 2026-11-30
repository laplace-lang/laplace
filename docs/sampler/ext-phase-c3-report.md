# Sampler extensions — Phase C3 report: population validation (final report)

Branch `sampler-ext/phase-c3`, from the tip of `sampler-ext/phase-c2`
(`9f9107c`). One commit per step, each verified on its own (§7). Nothing
pushed, tagged or released. This is the last phase of
`laplace_sampler_extensions.md`. §9 summarizes the whole plan.

**Short version.**
- **`laplace sampler test` judges population samplers by populations.**
  - Each row uses nested R-hat across K = 8 populations (rank-normalized)
    and the population-mean ESS > 400.
  - The nested R-hat threshold is the one Margossian et al. recommend,
    `sqrt(1 + 1/(5·400))` ≈ 1.00025, not 1.01. It is cited in
    `diagnostics::nested_rhat_threshold`.
  - Draw counts were raised to meet it (20000–60000 per member). No rule
    was loosened.
- **DE-MC, DE-MC-Z with the shared archive, and the stretch move pass the
  must-pass suite and SBC.**
  - They are test fixtures in `laplace-sample/tests/fixtures/population/`.
  - The stretch move needed 60000 draws (thin 3). At 20000 it was "did not
    converge" on all three targets.
- **The mixed sampler passes eight schools:** DE-MC on `(mu, tau)` next to
  NUTS on the school effects.
- **Example 7: NUTS's chains are not in different modes.**
  - A5's R-hat of 1.05 comes from one slowly mixing direction. With
    8 × 5000 draws it falls to 1.019, with bulk ESS 369.
  - Population mode does worse there. Neither DE-MC nor DE-MC-Z converged
    at N = 72 with 5000 draws.
- **The ODE model (Lotka–Volterra) is where population mode wins.**
  - DE-MC-Z gave 2.1× NUTS's ESS per core-second.
  - It is not cheaper per evaluation: through BridgeStan a density costs
    what a gradient does, about 237 µs. The gain is mixing per evaluation.
  - Its nested R-hat, 1.0006, is still above the strict limit.
  - DE-MC and the stretch move did not converge there.
- **A performance fix found by the benchmarks.** Kernels read population
  matrices in place, so DE-MC-Z on example 7 went from 177 s to 35 s.
  The CSVs are byte-identical.

## 1. What was built, per plan item and request

| Item | Done | Where |
| --- | --- | --- |
| Plan 1 / request 2: DE-MC, stretch move (and DE-MC-Z) as fixtures; suite + SBC | yes | `tests/fixtures/population/{demc,demcz,stretch}.lapkernel`, `*_suite.lapsampler`, `*_suite.test.toml`; `tests/population_suite.rs` |
| Plan 2 / request 3: population block + NUTS block on eight schools | yes | `mixed_eight_schools.lapsampler` |
| Plan 3: `laplace sampler test` runs population kernels, size from the test config | yes | `suite.rs` (`Counts::population`, `run_population`), `sbc.rs` (`replicate_population`) |
| Request 1: nested R-hat + population ESS in the suite, paper threshold, ESS > 400 kept | yes | `diagnostics.rs` (`population_moment`, `nested_rhat_threshold`, `Moment::rhat_max`) |
| Request 4: benchmarks, report only | yes | §4, `docs/sampler/ext-phase-c3/results.txt` |
| Plan 4 / request 5: docs | yes | wiki Level 2 "Populations"; `laplace-sample/README.md` |
| C2 approval: document rank-normalized nested R-hat | yes | wiki, README, `diagnostics.rs`; cmdlaplacer `e3fe00b` |

**cmdlaplacer.** The C2 diff is committed on its `main` as `e3fe00b`. Its
`laplace_population_summary()` doc says nested R-hat is computed as
`posterior::rhat_nested(posterior::z_scale(x))`, unlike
`posterior::rhat_nested()`'s raw-draw default.

### How the suite runs a population sampler

- **What a run is.**
  - `chains` in a test file counts **populations**, with a default of 8
    for population samplers. That is the lower end of the K = 8…256 the
    paper recommends (§5).
  - `population = N` overrides the sampler's `size`.
  - The runner is the C2 runner, writing to memory instead of CSVs
    (`population::Sink::Memory`). It uses the same streams, so it gives
    the same draws.
- **How a row is judged.**
  - The estimate is the mean over all draws.
  - The ESS is the population ESS, and the MCSE is `sqrt(var/ESS)`.
  - A row is healthy when nested R-hat is below the threshold and the
    population ESS is above 400. The 4-MCSE rule is unchanged.
  - The table shows R-hat to 5 decimals for population rows, and a
    footnote names the statistic, the threshold and the citation.
- **ESS/s** divides by thread-seconds: wall time × workers, barrier waits
  included. A population is charged for every core it holds.
- **SBC.**
  - A replicate is one population on one thread.
  - The ranked draws rotate over the members: kept draw l comes from
    member `l mod N`. This keeps thinning meaningful and avoids ranking
    N correlated copies of one draw.

### The threshold, and why it is so tight

`nested_rhat_threshold(members, draws, target_ess)` follows Margossian,
Hoffman, Sountsov, Riou-Durand, Vehtari and Gelman, *Nested R-hat:
assessing the convergence of Markov chain Monte Carlo when running many
short chains*, Bayesian Analysis (2024), arXiv:2110.13017v6:

- **§3.4, eq. 29:** `nR-hat ≤ sqrt(1 + 1/M + τ)` for one draw per chain.
  For chains longer than one draw, `sqrt(1 + τ)`, which the paper calls
  conservative.
- **§4.2:** `τ = 1/(5·ESS)` for the ESS one needs. The paper's footnote
  says the factor of a fifth is arbitrary.

We use ESS 400, the suite's own rule, which gives `sqrt(1.0005)` ≈ 1.00025.
A unit test reproduces the paper's own example: about 1.004 for M = 128,
one draw, ESS 2000.

**What it costs.** At stationarity B/W is about 1/ESS per population, so
the threshold asks for roughly 10⁴ ESS per population. That is why the
fixtures' test files carry 20000–60000 draws per member. `population_suite`
takes about 10 minutes in release on 16 cores.

## 2. Validation results

Release build, 16 cores, must-pass tier, K = 8. Limit 1.00025.

| Sampler (N, draws/member) | std_normal_10 | corr_gauss_10 | eight_schools_nc |
| --- | --- | --- | --- |
| DE-MC (20, 20000) | pass, nR̂ 1.00010, ESS 64436 | pass, 1.00010, 62534 | pass, 1.00011, 45080 |
| DE-MC-Z + archive (10, 20000) | pass, 1.00016, 43043 | pass, 1.00014, 42571 | pass, 1.00015, 38247 |
| stretch (20, 60000, thin 3) | pass, 1.00011, 51362 | pass, 1.00011, 55063 | pass, 1.00013, 38437 |
| mixed DE-MC(mu, tau) + NUTS (8, 20000) | n/a (no `mu`) | n/a | pass, 1.00011, 80899 |

- Largest |z| over all checked moments is 2.89, under the limit of 4.
- At 20000 draws the stretch move is "did not converge" on all three
  targets: nested R-hat 1.00026–1.00052, with |z| under 2.2. The fixture
  carries 60000; the threshold was not moved.
- The mixed sampler's two `not applicable` rows are expected. Its first
  block names `mu`, which only eight schools has.

**SBC**, 200 replicates of the hierarchical normal (J = 8), warmup 2000,
thin 10: DE-MC, DE-MC-Z and the stretch move pass on every quantity.
`eta.2` and `eta.6` show the same negative ECDF deviation under all three
and under NUTS on the same replicates. That is a property of the replicate
set, not of the samplers.

## 3. Comparison with NUTS on the reference targets (report only)

ESS per thread-second:

| Target | NUTS | DE-MC | DE-MC-Z | stretch |
| --- | --- | --- | --- | --- |
| std_normal_10 | 165250 | 1071 | 1013 | 317 |
| corr_gauss_10 | 13271 | 640 | 857 | 236 |
| eight_schools_nc | 47389 | 498 | 529 | 223 |

On these cheap targets NUTS wins by 15–520×. A density costs microseconds,
so a population pays mostly for threads waiting at barriers. The
population numbers also come from runs sized for the nested threshold, not
for speed. The one place affine invariance shows is the correlated
Gaussian: DE-MC-Z loses less there (15×) than on the standard normal
(163×).

## 4. Benchmarks (report only)

Full numbers are in `docs/sampler/ext-phase-c3/results.txt`, with the
samplers and R scripts beside it.

### 4.1 axon example 7: are NUTS's chains in different modes? No.

- A5's NUTS run (4 × 1000, seed 1) reproduces exactly: worst
  identifiable R-hat 1.050, bulk ESS 66, both on `f.98`.
- `f.98`'s chain means differ (0.73–0.85), but:
  - the pooled histogram is unimodal;
  - `lp__` has the same distribution in every chain;
  - chains move between levels within themselves (chain 2's fifths:
    0.72, 0.90, 0.91, 0.85, 0.69).
- 8 × 5000 (seed 2): R-hat 1.019, bulk ESS 369, and every chain visits the
  whole range.

So it is one slowly mixing direction, about 110 draws per effective draw,
not separate modes. A5's guess is refuted. Longer chains are the fix, not
a multimodal sampler.

Population mode on example 7 (K = 4, N = 72, 5000 + 5000, thin 10):

| Sampler | Wall (16 workers) | Barrier wait | max nR̂ | min population ESS |
| --- | --- | --- | --- | --- |
| DE-MC | 37.3 s | 34% | 1.0111 | 94 (lp__) |
| DE-MC-Z | 34.6 s (177 s before the fix, §5) | 29% | 1.0138 | 51 (sigma) |

Neither converged. At 33 dimensions, difference moves from 72 members mix
more slowly than NUTS. The docs give this as the "not for high
dimensions" example.

### 4.2 The expensive model: Lotka–Volterra ODE

`laplace-sample/tests/targets/lotka_volterra.stan`: 8 parameters,
`ode_rk45_tol`, lognormal observations. The data comes from
`make_lotka_volterra.R`. It is report-only and not in the suite. NUTS
uses 4 × 1000 and one core. The populations use K = 4, N = 32,
2000 + 2000.

| Sampler | Time | Result |
| --- | --- | --- |
| NUTS | 32.0 s (one core) | R-hat 1.0065, min bulk ESS 556, 0 divergences |
| DE-MC | 51.7 s on 16 workers, 77% wait | nR̂ 1.248, not converged |
| DE-MC-Z | 24.1 s on 16, 49% wait; 121.4 s on 1 | nR̂ 1.0006, min population ESS 4366 |
| stretch | 19.9 s on 16, 36% wait | nR̂ 1.034, not converged |

DE-MC-Z against NUTS:
- **Per core-second:** 36.0 vs 17.4, so 2.1×.
- **Per evaluation:** 8.5e-3 vs 3.9e-3, so 2.2×. A density and a gradient
  both cost about 237 µs here.
- **Nested R-hat:** 1.0006 is above the strict limit of 1.00025, and K = 4
  is below the recommended 8. B/W = 0.0012 is about 1/ESS per population,
  so this is Monte Carlo noise at this run length, not disagreement.

**The barrier cost** (DE-MC-Z):
- Speed-up: 2.9× on 4 workers, 4.3× on 8, 5.0× on 16.
- Barrier wait: 21%, 38% and 49% of wall time.
- On a 240 µs density this is **load imbalance**: the adaptive solver
  takes more steps in some regions, and each half waits for its slowest
  member. DE-MC, whose members wandered into stiff regions, waited 77%.

So "an expensive model where barrier overhead is small" is half true. The
latency of the barrier itself is negligible there, but the imbalance it
exposes is not.

## 5. Additions and deviations

- **In-place population matrices (performance, not in the plan).**
  - Before, every read of `others` or `shared_archive` cloned the whole
    matrix. For DE-MC-Z on example 7 that is 33 × 4000 per proposal.
  - Now `others[i, j]`, `shared_archive[...]` and
    `col(others | shared_archive, j)` read in place. The archive is
    published once per update as a shared `Value`.
  - DE-MC-Z went from 177 s to 35 s, with all 288 CSVs byte-identical.
- **The runner refactor.** `population::run_population(Inputs) -> Outcome`
  serves `sample`, the suite and SBC. It writes to a `Sink`, either CSVs or
  memory, and counts Hessian evaluations too. `sample`'s CSVs are
  unchanged (`tests/population.rs` passes).
- **DE-MC-Z was added to "DE-MC and the stretch move"**, as the request
  asked.
- **Population suite tests are `#[ignore]`.** They take about 10 minutes
  in release, too long for the default test run. `cargo test --release -p
  laplace-sample --test population_suite -- --ignored` runs them.
- **Not done:**
  - Q37's measurement of reshuffled halves;
  - a multimodal benchmark;
  - population support in the release gate (Q39).

## 6. Open questions (recorded in `open-questions.md`)

- **Q39:** `laplace release` cannot gate a package that ships a population
  kernel, because a bare population kernel is refused by `sampler test`.
  The recommendation is that the package ships a `<kernel>_suite.lapsampler`
  that the gate runs instead.
- **Q40:** DE-MC-Z's default shared-archive cap kept 1000 of 6480 entries
  on the ODE run. Report only, until a measurement exists.
- **Q37** (reshuffled halves) is still unmeasured.

## 7. Verification

For each commit, on the staged tree:
- `cargo fmt --check`;
- `cargo clippy --all-targets -D warnings`, in both the default and the
  `profile` configuration;
- the workspace tests: **1122 passed, 0 failed, 56 ignored**.

On top of that:
- `tests/population.rs` (ignored, C2's end-to-end tests): 5 passed after
  the refactor and after the in-place fix.
- `tests/population_suite.rs` (ignored): 7 passed in 576 s.
- **The 16 reference CSVs are byte-identical** to the baseline.
- `laplace build` is untouched. No compiler file changed.
- Population CSVs are byte-identical for `--parallel-chains` 1 and 16 on
  the ODE run.
- Repositories left alone:
  - `laplace-axon`: read only, as a path dependency in a scratch project;
  - `laplace-nexus`: not touched;
  - cmdlaplacer's `laplace.toml` and `laplace.lock`: not touched.
- `docs/laplace-guide-prerelease_0.3.{pdf,xopp}` are not committed.

## 8. Highlighting tokens for laplace_tools

**No new tokens in `.lapkernel` or `.lapsampler` files.**
- The stretch move uses existing built-ins only: `discrete_range_rng`,
  `uniform_rng`, `square`, `col`, `propose`, and the C2 context values
  `others` and `n_others`.
- The population vocabulary is unchanged from C2 §8.

**One new key in `tests/<kernel>.test.toml`:** `population = N`, an
integer, at the top level and in per-target tables, like `chains`. It is
only meaningful for population samplers, and it must be at least 6 (two halves of at least 3, as for `size`). If
laplace_tools validates or completes test files, add it there. It is not
a sampler-file token.

**Behaviour an editor may surface:**
- `laplace sampler test` on a bare `uses population` kernel is refused,
  and the message says to wrap it in a `.lapsampler` with
  `population { size = N; }`. A "Run sampler test" code lens on a
  population kernel should offer the wrapping, or be hidden.
- Suite tables for population samplers print R-hat to 5 decimals, with a
  footnote naming nested R-hat. Anything parsing the table should not
  assume 4 decimals.

## 9. The plan as a whole

| Phase | What it delivered | Report |
| --- | --- | --- |
| 0 | survey; Hessian spike; nexus baseline | `ext-phase-0-report.md` |
| A1 | dense metrics; linear-algebra built-ins | `ext-phase-a1-report.md` |
| A2 | Hessians in kernels (finite differences default, autodiff opt-in) | `ext-phase-a2-report.md` |
| A3 | adaptation on statistics other than acceptance | `ext-phase-a3-report.md` |
| A4 | warmup-only state (`@warmup`) | `ext-phase-a4-report.md` |
| A5 | package-level shared functions | `ext-phase-a5-report.md` |
| B1 | optimization init, Hessian metric, MCLMC tuning | `ext-phase-b1-report.md` |
| C1 | population-mode design | `ext-phase-c1-report.md` |
| C2 | population mode: runner, shared adaptation and archive, diagnostics, cmdlaplacer | `ext-phase-c2-report.md` |
| C3 | population suite and SBC, reference kernels, mixed sampler, benchmarks, docs | this report |

Across every phase:
- `laplace build` output never changed, and the 16 reference CSVs stayed
  byte-identical.
- Existing `.lapkernel` and `.lapsampler` files still check and run.
- Every new feature is labelled experimental in the docs.

What the plan does not settle:
- Q37, Q39 and Q40, plus the earlier open questions in
  `open-questions.md`;
- the nexus A1 kernel fixes, which are still uncommitted in that
  repository and waiting for your review;
- the release of 0.3.0, which is your decision.

## 10. Commits

On `sampler-ext/phase-c3`:
- `d1f9f15`: step 1, suite and SBC for population samplers; in-place
  population matrices.
- `7d234ce`: step 2, reference kernels and the mixed sampler pass the
  suite and SBC.
- `1c0a1c7`: step 3, docs and benchmarks; open questions Q39 and Q40.
- this report.

In cmdlaplacer, on `main`: `e3fe00b`, the C2 population support (approved).

**STOP C3.**
