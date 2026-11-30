# Sampler extensions — Phase A3 report: generalized adaptation targets

Branch `sampler-ext/phase-a3`, from the tip of `sampler-ext/phase-a2`
(`867d180`). One commit per step (§6), each verified on its own. Nothing
pushed.

Decisions applied, as answered in Phase 0:
- Q23 (b): a statistic other than acceptance feeds dual averaging
  `clamp(ln(stat / target), −1, 1)`, signed by `increases`.
- Q24: `@adapt(step_size)` on a `move()` kernel that reports no acceptance
  is now a check error.

**Short version.**
- **E3 works.** Existing output is byte-identical, and every plan check passes.
- **One finding needs a decision (Q31).** With an energy-error statistic,
  Q23's error adapts, but less precisely than acceptance does. The adapted step ends about 1.3–1.4×
  too large, and spreads ±30% across seeds.
  - The cause is measured and reproduced in a simulation of Stan's dual averaging.
  - A one-line fix is measured but **not implemented**: scale the error by 0.25.

## 1. E3: the syntax and the checker (A3.1)

### What a kernel author writes

```stan
real<lower=0> eps = 0.5 @adapt(step_size, target_accept = 0.65);          // as before
real<lower=0> eps = 0.2 @adapt(step_size, stat = "max_energy_sq",
                               target = 5e-4, increases = true);          // new
...
stat("max_energy_sq", e);   // in step { }
```

- **String literals.** `"name"` is new in the grammar.
  - It is typed `string`. No variable, parameter or return value can have that type, so a string can only be a statistic's name.
  - A name is letters, digits and `_`. There are no escapes and no newlines.
- **`stat("name", v)`.** A new built-in, allowed only in `step { }`.
  - It takes a literal name and a `real`.
  - The last value reported under a name counts.
  - The interpreter records it itself, like the terminals; there is no native.
- **The tag.** `target_accept = x`, or `stat`, `target` and `increases`. The checker enforces:
  - `target_accept` cannot be combined with the long form;
  - `stat` must be a quoted name;
  - `target` must be in (0, 1) for `"accept"`, and positive otherwise;
  - `increases` is required unless the statistic is `"accept"`, and `increases = true` on `"accept"` is an error;
  - unknown or repeated arguments are errors.
- **Whole-step rules**, checked after `step { }`:
  - the tagged statistic must be reported somewhere in the step;
  - a kernel that calls `propose()` may not report `"accept"`, because `propose()` already does;
  - **Q24:** an acceptance target on a kernel ending in `move()` needs `stat("accept", a)`.
  - A kernel mixing `move()` and `propose()` paths cannot adapt toward acceptance, because the `move()` paths would report none. It may adapt toward a statistic every path reports.
- **What this broke:** nothing outside tests. No kernel in this repository or in `laplace-nexus` has `@adapt(step_size)` together with `move()`.
  - The checker's test template had exactly that pattern (a tagged step size with `move(q)` steps). Its tag was removed.

### The runtime

- `StepInfo.stats` carries the reported values. `fold` (`repeat` and friends) averages them per name, as it does acceptance.
- **A `move()` kernel's `stat("accept", a)` is its `accept_prob`**, and therefore its `accept_stat__`. Without it, the column is `NaN` as before.
- **`adapt::Objective`** is `Accept { target }` or `Stat { name, target, increases }`. `Kernel::adapt_objective` defaults to the old `default_target_accept`, so built-ins are unchanged.
- **Dual averaging** gains `update_error(e)`.
  - `update(accept)` is now exactly `update_error(target − clamp(accept))`, and a test checks it is bit for bit.
  - `adapt::stat_error` is Q23 (b): a non-finite value gives +1 ("much too large"); a negative value is an error ("report |x| or x²"); 0 gives −1, or +1 when `increases = false`.
- **Run-time errors**, named by kernel and warmup iteration:
  - a step that does not report the tagged statistic;
  - a negative statistic;
  - an acceptance target with no acceptance reported.

  Before, a missing acceptance silently counted as 0.
- **Overrides.** `--set target_accept=...` and `adapt(k, target_accept = ...)` are refused on a kernel adapting toward another statistic, and the message says the target lives in the tag.

### Checks

| Plan check | Result | Evidence |
| --- | --- | --- |
| Existing kernels give byte-identical output | **PASS** | 16 CSVs from the A2 tip and the A3 tip compared byte for byte: `mala`, `rwm`, `mala` with `--set target_accept`, built-in `nuts` on eight schools, dense AM, jittered HMC, SoftAbs SMMALA, and a `.lapsampler` (NUTS + adapted MALA blocks). `ext-phase-a3/byte-identical.txt` |
| Shorthand equivalence | **PASS** | `mala.lapkernel` with `target_accept = 0.574` and with `stat = "accept", target = 0.574, increases = false` give identical draws and step sizes over 3 seeds (`target_accept_is_shorthand_for_the_accept_statistic`) |
| A missing `stat()` during warmup fails with a clear message | **PASS** | "k: warmup iteration N: the step did not report stat("err", ...), which @adapt(step_size, stat = "err") needs on every warmup step" (`a_missing_stat_during_warmup_is_a_clear_error`) |

Checker tests cover the long form, the shorthand, Q24, an unreported
statistic, `"accept"` reported from a `propose()` kernel, every argument
error, and `stat()` outside `step` or with a bad name.

## 2. `move()` kernels can adapt (A3.2)

`tests/fixtures/ghmc.lapkernel` is Horowitz's generalized HMC:
- the momentum lives in `state` and is partially refreshed each step (`alpha = 0.8`), over five leapfrog steps;
- the kernel does its own Metropolis–Hastings on (q, p), flipping the momentum on rejection;
- it ends in `move()` and reports `stat("accept", a)`. The tag is `target_accept = 0.65`, with a diagonal metric.

| Plan check | Result | Evidence |
| --- | --- | --- |
| After warmup its acceptance is within the agreed band (mean over 5 seeds) | **PASS** | Standard normal (d = 10), 5 seeds × 4 chains, 1000 + 1000: per-seed 0.768, 0.743, 0.779, 0.739, 0.723; mean **0.750** against 0.65 ± 0.15 (the Phase 1 band). High, as Stan's dual averaging always leaves `accept_stat__` above its target (Phase 1: MALA 0.689 for 0.574) |
| It passes SBC | **PASS** | Defaults (200 replicates, warmup 500, thin 1:4): all 10 quantities uniform, smallest p 3.7e-3 (eta.2), band 3.0e-5. `ext-phase-a3/sbc.txt` |

Also tested: every draw's `accept_stat__` equals the acceptance it reported.

## 3. An increasing statistic (A3.3)

`tests/fixtures/hmc_energy.lapkernel` is static HMC (8 steps, diagonal
metric) that ends in `propose()`, so it is exact. It adapts toward
`stat("max_energy_sq", ...)`, the worst squared energy error per dimension
along the trajectory, with `target = 5e-4` (BlackJAX's MCLMC target) and
`increases = true`.

| Plan check | Result | Evidence |
| --- | --- | --- |
| It converges to the target on the standard normal | **PASS, loosely** | From the default step (statistic 0.13× its target, error −0.87) to a median of **3.5×** after warmup; mean error **+0.45** over 5 seeds × 4 chains. Test bound: median within 4×, mean error under 0.6 |
| SBC (the plan's rule, every adaptation mode) | **PASS** | Defaults: all 10 uniform, smallest p 2.0e-3 (eta.6). `ext-phase-a3/sbc.txt` |

### Findings, in the order I hit them

1. **The endpoint energy error is not monotone in the step size.** My first
   fixture adapted on `(h1 − h0)²`. On the standard normal, 8 steps at
   ε ≈ 0.4 make `ε·L ≈ π`, half a period of the harmonic oscillator, and
   leapfrog's energy error nearly cancels there:

   | ε | 0.35 | 0.40 | 0.45 | 0.50 | 0.60 |
   | --- | --- | --- | --- | --- | --- |
   | median statistic / target | 0.08 | **0.01** | 0.48 | 2.1 | 7.2 |

   Dual averaging then reads "too small" at a step that is too large. The
   *worst* error along the trajectory grows monotonically with ε, so the
   fixture takes one leapfrog step at a time and tracks it. The docs now
   say a statistic must be monotone.
2. **Smoothing the statistic breaks adaptation.** Two ways to reduce the
   step-to-step noise, both measured and dropped:
   - a running mean kept in `state` drove the step to **0**: one huge early error takes hundreds of iterations to decay at 5% per step;
   - a running geometric mean (an average of `ln`) left it **10× too small**.

   Dual averaging needs the error to respond to the step it just used, and
   a lagged statistic does not. The fixture comment and the wiki say so.
3. **The fit is looser than for acceptance (Q31).** With the monotone,
   unsmoothed statistic (`ext-phase-a3/energy-adaptation.txt`):

   | | adapted ε, seeds 11–55 (chain 1) |
   | --- | --- |
   | `hmc_diag_jitter` (target_accept 0.8) | 0.658 0.709 0.649 0.672 0.703 |
   | `ghmc` (target_accept 0.65) | 0.899 0.912 0.828 1.057 1.013 |
   | `hmc_energy` (stat, 5e-4) | 0.480 0.493 0.430 **0.252** 0.600 |

   The step that meets the target (fixed-step scan) is about **0.32**.
   - **Cause.** A squared energy error is roughly chi-square across momentum draws, so `clamp(ln(stat / target), −1, 1)` is nearly a ±1 sign. That noise is about 4× an acceptance error's. Stan's gains (γ = 0.05, t0 = 10) are sized for acceptance, and the 50-iteration terminal buffer after the last metric update cannot average 4× the noise.
   - **Simulation.** `ext-phase-a3/da_sim.py` runs Stan's dual averaging on synthetic statistics and reproduces this. After a 50-iteration restart, the averaged step is 1.29× (spread ×1.28) for the energy error, against 0.95× (×1.09) for acceptance. Uninterrupted for 1000 iterations it is 1.09×, so the problem is the short buffer, not the error's form.
   - **Fix, measured, not implemented.** Scaling the error by 0.25 (to the acceptance error's range) gives 1.10× (×1.11) in the simulation. On the real kernel it gives an adapted ε of 0.34–0.38 and a mean error of +0.17. That was a temporary change, reverted and not committed.

   This changes Q23's formula, which you answered, and Phase 1's review reverted my last
   change to Stan's dual averaging. So it is **Q31**, recommended, for you to decide.
   A3 ships Q23 (b) exactly. The test asserts what (b) achieves, and its
   comment states the ±0.15 band it does not meet.

## 4. Editor coverage

- The `stat` registry entry carries its signature (`void stat(string name, real value)`) and an experimental doc. The `@adapt(step_size)` hover doc covers both forms, the shorthand, Q23's error and Q24. The `move()` doc no longer says a step-size tag "reads 0".
- Editor test `adapt_objectives_and_stat_in_the_editor`:
  - both fixtures check clean;
  - Q24 and an unreported statistic are diagnosed on the tag (line 3, column 27);
  - an unterminated string is a syntax error at its line;
  - `stat` is listed with its doc.

## 5. Docs, all labelled experimental

- Wiki Level 3, a new section "Adaptation targets (experimental)":
  - both forms and the shorthand;
  - `move()` kernels and `stat("accept", a)`;
  - the error, and the run-time rule;
  - "what makes a statistic work": monotone, unsmoothed, a looser fit than acceptance (Q31);
  - the GHMC example.

  The tuning-block row and the step row were updated.
- README: the feature in short; `accept_stat__` for `move()` kernels.
- `kernel-functions.md`: `stat()`.
- `open-questions.md`: Q31 added; Q23 and Q24 marked implemented.

## 6. Commits

| Commit | Step |
| --- | --- |
| `6405bd5` | A3.1 E3: syntax, checker, runtime, byte-identical and equivalence tests |
| `a22e676` | A3.2 generalized HMC fixture, acceptance band, SBC test |
| `6ba0905` | A3.3 energy-error fixture, convergence test, measurement, simulation |
| `70ac2c6` | editor coverage |
| `40d57a7` | docs, Q31 |
| (this one) | report |

## 7. Verification

- Each commit: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --locked`, on a clean checkout of the index.
- Final count: **1076 passed, 0 failed**, 36 ignored.
- Ignored BridgeStan tests run for this phase: `tests/adapt_stat.rs` SBC 2/2, and `measure_energy_adaptation`.
- `laplace build` output: the compiler crate is untouched.

## 8. Open questions

- **Q31 (new):** scale Q23's error by 0.25 for statistic targets. Recommendation: yes (§3, finding 3).
- Still open from earlier phases: Q11, Q28.
- Nexus: the six A1 kernel fixes are still uncommitted, awaiting your review. MCLMC is untouched; as Phase 0 noted, it is the natural first user of `stat = "...", increases = true` once A3 and E6 land.

## 9. Highlighting tokens for laplace_tools

| Token | Class | Where |
| --- | --- | --- |
| `"..."` (no escapes, single line) | string literal | `.lapkernel`: the first argument of `stat()`, and the value of `stat =` in `@adapt` |
| `stat` | built-in function | `.lapkernel` `step { }` |
| `stat`, `target`, `increases` | `@adapt` argument names (like `target_accept`) | inside `@adapt(step_size, ...)` |
| `true`, `false` | `@adapt` argument values | the value of `increases =` |

No new keywords and no new block. `true` and `false` are not keywords, so
they remain valid identifiers elsewhere.

## 10. Review follow-up

Follow-up commits on `sampler-ext/phase-a3`, each verified alone.

**(1) Q31: `gain`** (`9baf199`).
- `@adapt(step_size, ..., gain = x)`: optional, positive, on either form. It scales the dual-averaging error.
- Defaults: **1 for `"accept"`** (and `target_accept`), **0.25 for any other statistic**. An `adapt(k, target_accept = ...)` override keeps the tag's gain.
- **Byte-identical:** the 16 CSVs were re-checked against the A2 tip. With gain 1, the acceptance error is `1.0 * (target − accept)`, which IEEE arithmetic leaves exact.
- **`hmc_energy` at the default**, 5 seeds × 4 chains (`ext-phase-a3/review-gain.txt`):

  | | gain 1 (A3 as shipped) | gain 0.25 (default now) |
  | --- | --- | --- |
  | adapted ε, 5 seeds (0.32 meets the target) | 0.25–0.60 | **0.337–0.380** |
  | per-seed mean error | +0.13 … +0.77 | **−0.03 … +0.29** |
  | overall mean error | +0.45 | **+0.17** |
  | median statistic / target | 3.5× | **1.4×** |

- The test now asserts an overall error under 0.25, every seed under 0.35, and a median ratio in [0.67, 2]. SBC still passes (smallest p 2.3e-3).
- Documented in the wiki, the hover doc, the README and the fixture. Q31 is answered.

**(2) Profile of SoftAbs SMMALA on eight schools** (`9e82e8c`, report only).
- **Method.** No `perf` or `valgrind` on this machine, so I added an off-by-default `profile` feature: wall-time counters per native, per vector/matrix operator, per kernel function (inclusive) and per step. Without the feature nothing is compiled in.
- **Run.** 1 chain, 1000 + 10000, finite-difference Hessian (`ext-phase-a3/profile-smmala.txt`).
  - Uninstrumented wall: **1.01 s**; instrumented: 1.20 s.
  - The 0.2 s of timer overhead lands mostly on the ~900k tiny calls. So the large counters are taken as measured, and the interpreter's share is what remains of the uninstrumented time.

| where | s | share of 1.01 s |
| --- | --- | --- |
| BridgeStan Hessian (`log_density_hessian`, 11000 real + 11000 cache hits) | 0.24 | **24%** |
| linear algebra: `eigendecompose_sym` 0.116, `tcrossprod` 0.020, matrix/vector operators 0.030, `diag_matrix`, `quad_form`, `sqrt`/`log`/`sum` on vectors 0.010 | 0.18 | **17%** |
| scalar built-ins (`tanh`, `abs`, `rows`, `is_inf`, RNG) | 0.03 | 3% |
| outside the step (MH accept, adaptation) | 0.02 | 2% |
| **interpreted code** | ≈0.55 | **≈54%** |

- **The interpreter share is large**, and most of it is one loop. `softabs()` runs per eigenvalue: 22000 calls at 19.5 µs each, nearly all of it interpretation. The rest of `proposal()` (sized declarations, variable reads that copy 10×10 matrices, destructuring) costs about 0.2 s.
- **Measured, not committed.** Vectorizing the loop as `l ./ tanh(alpha * l)` drops the wall time from 1.01 s to **0.67 s** (−34%).
- **Proposed built-ins**, in order of payoff:
  1. **`softabs_metric(matrix H, real alpha)`**, returning `tuple(matrix G, matrix L, real log_det_G)` with `L L' = G^-1`. This is the whole metric-building step: the eigendecomposition, the SoftAbs map (with its `1/alpha` limit at 0), both outer products and the log determinant, in one native call. It replaces every interpreted line of `proposal()` except the mean, and its natural sibling is the planned `metric = hessian` (§10, item 4).
  2. **`eigen_map`-style built-ins are not needed.** A vectorized `l ./ tanh(alpha * l)` already works today, except for an eigenvalue of exactly 0, and the shipped fixture keeps its loop only for that guard. A `select(cond, a, b)` (elementwise `if`) would let kernels vectorize such guards in general. It is a small built-in.
  3. **`multi_normal_prec_lpdf(x | mu, G)`-style helpers** for the forward/reverse proposal densities. This is minor (`quad_form` is already native); worth it only if more Riemannian kernels appear.
- With (1), I would expect the Hessian (24%) and `eigendecompose_sym` (11%) to become most of the step. Not measured.

**(3) SMMALA vs MALA where curvature varies** (`ba05b9e`, report only).
- Setup: 4 chains × (1000 + 20000, thinned 1:10), 3 seeds, `laplace sampler test --tier report-only` (`ext-phase-a3/curvature/`). ESS is the minimum bulk ESS; ESS/s is per second of sampling, summed over chains.

| target | sampler | verdict (seeds 1, 2, 3) | min ESS | ESS/s |
| --- | --- | --- | --- | --- |
| banana_2 | SoftAbs SMMALA | pass, dnc, dnc | 442, 505, 231 | 153, 180, 84 |
| banana_2 | `mala.lapkernel` (interpreted) | **FAIL** (\|z\| 4.8), dnc, dnc | 568, 240, 304 | 1379, 582, 739 |
| banana_2 | built-in `mala` | FAIL, dnc, dnc (same chains) | 568, 240, 304 | 12146, 5084, 6601 |
| banana_2 | built-in `nuts` | pass, pass, **FAIL** (\|z\| 7.1) | 733, 682, 2070 | 3565, 3264, 9968 |
| funnel_10 (centred) | SoftAbs SMMALA | dnc ×3 (R-hat 1.07–1.20) | 47, 15, 32 | 7, 2, 5 |
| funnel_10 | `mala.lapkernel` | dnc ×3 (R-hat 1.09–1.25) | 13, 34, 12 | 29, 77, 27 |
| funnel_10 | built-in `mala` | dnc ×3 | 13, 34, 12 | 170, 447, 159 |
| funnel_10 | built-in `nuts` | dnc ×3 (R-hat 1.02–1.50, \|z\| up to 12) | 254, 8, 39 | 268, 9, 44 |

("dnc": did not converge. On those rows the ESS is not trustworthy.)
- **Banana.** SMMALA's ESS per draw is no better than MALA's (231–505 against 240–568). Per second it is **5–8× slower than the interpreted MALA**, and about 50× slower than built-in MALA. Its one clear plus: on seed 1, where MALA's healthy chains give a wrong answer (|z| 4.8, a tail it under-explores), SMMALA passes. One seed is not evidence.
- **Centred funnel.** Nothing converges at this budget, NUTS included. SMMALA has the smallest worst-case R-hat (1.20 against MALA's 1.25 and NUTS's 1.50) and the lowest ESS/s.
  - Simplified MMALA freezes `G(q)` over the step, so the reverse density at `G(q')` rejects the long moves the neck needs. A full RMHMC with metric-derivative terms is the method that addresses this. It is not in scope.
- **Conclusion.** These numbers confirm the A2 docs: SoftAbs SMMALA, as interpreted today, is not competitive on these targets either. The profile above says most of the per-step gap is interpretation, not the Hessian.

**(4) B1 plan.** Added to `laplace_sampler_extensions.md`, B1 item 5: `init { optimize(...); metric = hessian; }`.
- It sets each chain's dense inverse metric to `−H⁻¹` at its optimum, one Hessian per chain.
- Checks: `Sigma` recovered on the correlated Gaussian; exactly one `n_hess` per chain; a non-positive-definite `−H` is an error naming the chain; byte-identical output without it.
- Two points are left for B1: whether warmup metric adaptation starts from `−H⁻¹` or skips the metric, and whether a diagonal version is allowed.
- Item 6 records Q29's sampler-level `hessian = autodiff`, as planned in the A2 review.
- That file is yours and untracked, so the edit is in the working tree only.

**Then A4**, on the user's go (given in the review).
