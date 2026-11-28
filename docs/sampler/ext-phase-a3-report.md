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

**STOP. Waiting for "go" before Phase A4.**
