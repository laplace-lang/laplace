# Sampler extensions — Phase B1 report: optimization init and MCLMC tuning

Branch `sampler-ext/phase-b1`, from the tip of `sampler-ext/phase-a5`
(`ea57d98`). One commit per step, each verified on its own (§9). Nothing
pushed.

**Short version.**
- **All five features are in, and every check in the plan passes:**
  - `init { optimize(...) }`;
  - MCLMC trajectory length from ESS;
  - `metric = hessian`;
  - a sampler-level `hessian = ...;`;
  - ensemble labelling.
- **Existing behaviour is unchanged.** The 16 CSVs are byte-identical at
  every commit, and existing `.lapkernel` and `.lapsampler` files keep
  working.
- **Showcase (axon example 1): optimize + MCLMC does not beat NUTS.** At
  the counts fixed beforehand, it is fast but far from mixed. At NUTS's
  gradient budget its held-out density matches NUTS, but its ESS per
  second is 5× lower (§6). I tuned nothing to change that.
- **On your baseline labels.** Example 1 as written is, in the usual
  terms, already the *non-centred* form of the output scale. I ran the
  centred form as (b) (§6.1).
- **Two findings to review:**
  - With adaptation on, `metric = hessian` barely helps, because Stan's
    windows replace the exact metric. The same metric held fixed beats
    every adapted variant from warmup 200 onwards (§3).
  - On a badly scaled target, BlackJAX's own L differs from its ESS rule
    run with the true metric. I compare against the latter (§2).
- **Five decisions are listed for review (§7).**

## 0. Before B1

- **`883961a`: initialization errors show the model's exception, as
  CmdStan does.**
  - "No finite log density" now gives the reason:
    - the Stan exception, for example `add: m1 (200, 8) and m2 (8, 8) must match in size`;
    - or "the log density is -inf";
    - or "the gradient is not finite (coordinate j)".
  - For a random init, the message explains the last point tried.
  - Paths into the build cache are rewritten to the user's `.stan` file.
  - Tests:
    - `init_errors_carry_the_models_exception` (unit);
    - `exceptions_name_the_users_model_file`;
    - `tests/init_errors.rs`, an ignored test that compiles a model which
      throws.
- **The stale root `laplace_sampler_extensions.md`** was never tracked by
  git, and it is no longer on disk. There was nothing to commit. The plan
  lives only at `docs/sampler/laplace_sampler_extensions.md`.

## 1. E5: `init { optimize(...) }` (`c04eeff`)

```stan
init {
  optimize(method = lbfgs, starts = 4, iterations = 2000, on_failure = error);
}
```

- **The objective** is `-lp__` on the unconstrained scale **with the
  Jacobian**, the density the chain samples. It is not the maximum
  likelihood: CmdStan's `optimize` drops the Jacobian by default.
- **The optimizer** is argmin's L-BFGS with a More–Thuente line search,
  using Stan's defaults: history 5, gradient tolerance 1e-8, cost
  tolerance 1e-12.
  - It is deterministic. The start's random numbers are the first draws
    of the chain's own stream, exactly as a random init uses them, so a
    run without `init { }` is unchanged.
- **`starts = N`** is the number of chains. `--chains` with a different
  value is an error. Without `starts`, `--chains` decides, as before (it
  is now an `Option`, default 4).
- **`on_failure = restart`** redraws a failed start, up to 10 times.
  - With `error` (the default), a failure stops the run with the reason,
    and the message suggests `restart`.
  - A fixed `--init` point is never redrawn.
- **The CSV header records the optimum**, every value at full precision:
  - `laplace_init`;
  - `laplace_ensemble`;
  - `laplace_optimum_lp`;
  - `laplace_optimum_iterations`, with how it stopped, the gradient
    evaluations and the failed starts;
  - `laplace_optimum_unconstrained`.
- **The suite and SBC** run the same optimization before each chain.

| Plan check | Test |
| --- | --- |
| On a multimodal target, different starts find different modes | `tests/optimize_init.rs` (ignored): `mixture_2`, 6 starts, both modes found; also unit test `different_starts_find_different_modes` (closed form) |
| On the standard normal, every optimum is within tolerance of 0 | `the_standard_normal_optimum_is_zero` |
| Same seed gives the same optima | `same_seed_same_optimum_and_header`; `the_stream_after_optimizing_is_the_stream_after_a_random_init` |

## 2. E6: MCLMC trajectory length from ESS (`beedc8c`)

```stan
real<lower=0> eps = 0.25 * sqrt(dim) @adapt(step_size, stat = "energy", target = 5e-4, increases = true);
vector<lower=0>[dim] v = rep_vector(1, dim) @adapt(metric);
real<lower=0> L = sqrt(dim) @adapt(trajectory_length, from = "ess");   // factor = 0.4 by default
```

**The rule is BlackJAX's stage 3, `make_adaptation_L`.**
- Stan's windows (step size and metric) run over the first 90% of warmup.
- The last 10% (`frac_tune3`) runs with everything frozen and keeps q.
- At the end of warmup, `L = factor * eps * mean_j(n / ESS_j)`, over the
  coordinates where `n / ESS_j` is finite.
- `diagnostics::ess_single` (single chain, unsplit) matches BlackJAX's
  `effective_sample_size` to 1e-9. The reference is
  `tests/fixtures/blackjax_ess.json`, from `ext-phase-b1/blackjax_ess.py`.

**The CSV** gets `# laplace_trajectory_length = 2.07 (path)` after
warmup, only for a kernel that has one.

**The reference kernel** is `tests/fixtures/mclmc.lapkernel`: unadjusted
MCLMC, written to match BlackJAX 1.7.1's isokinetic velocity Verlet step
for step (ESH momentum update, partial refresh). The fixture integrates
with one gradient per step, so the comparison uses that integrator and
not BlackJAX's default McLachlan one.

**The check** is `tests/mclmc_tuning.rs`, against
`ext-phase-b1/blackjax_mclmc.py`.
- Setup: `mclmc_find_L_and_step_size` with its defaults, diagonal
  preconditioning, 2000 steps.
- On our side: warmup 2000, 5 seeds.
- Tolerances, set before either side ran: the medians' ratio within
  0.67–1.5 for L and for the step size, and the energy error within a
  factor of 3 of 5e-4.

| Target | L, ours / BlackJAX | Step size, ours / BlackJAX | Energy error per dimension, ours |
| --- | --- | --- | --- |
| standard normal, d = 10 | 2.72 / 2.98 = **0.91** (full pipeline: 0.90) | 2.11 / 1.78 = **1.19** | 8.5e-4 |
| scales 0.1 to 10, d = 10 | 2.73 / 2.99 = **0.91** (full pipeline: **0.31**) | 2.08 / 1.61 = **1.29** | 4.3e-4 |

**Why L is compared with BlackJAX's stage 3 run on the true metric
(`L_true_metric` in the reference file).**
- Against BlackJAX's full pipeline, L agrees on the standard normal but
  not on the scaled target (0.31).
- The cause is on BlackJAX's side. Its stage 2 is short, about 13% of the
  steps, and on the widest coordinates it estimates 1–12% of the true
  variance. A worse metric gives a longer L.
- Run on the true variances, BlackJAX's stage 3 agrees with ours.
- So the rule is reproduced. The difference comes from the metric
  estimate, and Stan's windows estimate it better.

**It is unadjusted, so it is biased** (`ext-phase-b1/mclmc-suite.txt`).
- At 10,000 draws, thinned 1:10 (`tests/fixtures/mclmc.test.toml`):
  - std_normal_10 and corr_gauss_10 pass;
  - eight_schools_nc fails, with E[tau] z = −4.8;
  - banana_2 fails (it is report only).
- With the energy target 10× smaller, those |z| fall to 4.35 and 4.05.
  The bias shrinks with the step size, as it should.
- **SBC passes**: 200 replicates, smallest p 8.6e-4, band 2.97e-5
  (`ext-phase-b1/mclmc-sbc.txt`). At that resolution the bias is not
  visible.
- This fixture is a reference for E6, not a kernel I would ship as a
  default.

**Checker errors**, each at the offending argument:
- `from = "ess"` is required;
- `factor` must be positive;
- unknown arguments, and arguments given twice;
- the tagged value must be a `real`;
- the kernel needs an `@adapt(step_size)` value;
- only one value may carry the tag.

## 3. `metric = hessian` (`e8fb785`)

```stan
init { optimize(starts = 4); metric = hessian; }
```

- **What it sets:** each chain's dense metric starts as `-H^-1` at its
  optimum. H comes from the model's Hessian mode.
  - `-H` not positive definite is an error.
  - A sampler with no whole-model dense `@adapt(metric)` is an error.
    `Kernel::set_dense_metrics` reaches the kernel through the
    combinators.
- **The check, on corr_gauss_10:** the initial metric equals Σ with
  relative error **8e-16** (`tests/hessian_metric.rs`, ignored). The
  Gaussian unit test gives P⁻¹ to 1e-12.

**Does it shorten dense AM's warmup?** The setup is corr_gauss_10, 4 × 5000
draws, 3 seeds, and the table shows the median ESS/s. Full data:
`ext-phase-b1/hessian-metric-warmup.txt`.

| Warmup | am_diag | am_dense | hessian, adapted | **hessian, fixed** |
| --- | --- | --- | --- | --- |
| 200 | 281 | 89 | 110 | **7188** |
| 1000 | 525 | 112 | 145 | **6735** |
| 2000 | 310 | 140 | 248 | **6532** |
| 10000 | 295 | 3794 | 2393 | **7102** |

- **With adaptation on, it barely helps.** Stan's first slow window ends
  after about 100 iterations and replaces the metric with an estimate
  from 25 draws, so the exact metric only lasts that long. At warmup
  10000 the adapted runs are as good as plain dense AM, and no better.
- **Held fixed, the same metric** (a bare kernel in a `.lapsampler` is not
  adapted) is the best variant at every warmup: 20–80× dense AM at short
  warmup, and about 2× at warmup 10000. am_dense's default eps of 0.75 is
  the random-walk optimum 2.38/√10 for an exact metric, so this involves
  no tuning.
- **The large |z| for am_dense at short warmup** (up to 25) come with an
  ESS of about 6. That is autocorrelation under a bad metric, not bias, as
  in A1.
- **For review:** should a metric set by `metric = hessian` be kept,
  rather than adapted? For example, the windows could adapt only the step
  size, or regularize toward `-H^-1` instead of toward the identity. I
  have not changed the adapter (decision 3).

## 4. Sampler-level `hessian = ...;` (`c842c25`, Q29)

```stan
sampler s {
  kernel { rest : ./smmala.lapkernel }
  hessian = autodiff;
}
```

- **Precedence:** `--hessian`, then the file, then finite differences
  (`Sampler::resolve_hessian`).
- **The CLI `--hessian` is now an `Option`** with no clap default, on
  `sample` and on `sampler test`. `SampleArgs`, `suite::Request` and
  `SbcSettings` carry the `Option`, so the suite and SBC take the file's
  value.
- **Autodiff for a sampler that never uses a Hessian** is still an error.
  It now names where autodiff was asked for (the flag or the file).
- `metric = hessian` counts as using the Hessian.
- Tests: `hessian_setting_and_precedence` covers every combination, plus
  the checker errors (an unknown word, at the word; a second statement).

## 5. Ensemble labelling (`a139a12`)

- The CSV's `# laplace_ensemble = optimize (...)` line was written from B1.1.
- `laplace-sample sample` now ends with the note
  `optimize::ENSEMBLE_NOTE`: "cross-chain R-hat is not meaningful for
  them (a high R-hat can mean the chains sit in different modes, …)".
- `laplace sampler test` prints the same note under its table, because the
  R-hat column and the "did not converge" verdicts come from R-hat.
- **cmdlaplacer, uncommitted, for your review**
  (`~/Data_Science_Projects/cmdlaplacer`):
  - `laplace_sample()` reads `# laplace_ensemble` and adds a message to
    the fit;
  - the roxygen docs and `man/` are updated;
  - there is a test, and all 55 tests pass.
  - `git diff` there shows the change: `R/laplace_sample.R`,
    `man/laplace_sample.Rd` and the tests.

## 6. Showcase: axon example 1 (report only)

Files: `ext-phase-b1/showcase/` (models, sampler files, `run.sh`,
`summary.R`, `results.txt`).
- **Data:** the A5 survey's: N = 200, and a held-out set of M = 1000
  standardised the same way. Both are from `axon_data.py`.
- **Runs:** seed 1, 4 chains, one run each, on an otherwise idle machine.
- **ESS** is measured on identifiable quantities only: lp__, sigma, alpha,
  f_tau and the 200 fitted values f.

### 6.1 The two NUTS baselines

- **(a) Example 1 as written.** The template writes
  `f_v = f_tau / sqrt(H) * f_v_raw`, with `f_v_raw ~ std_normal()`. The
  scale is multiplied into standard-normal weights, which is what is
  usually called the **non-centred** parameterization.
- **(b) `ex1b.laplace`.** `f_v` is the parameter, with
  `f_v ~ normal(0, f_tau / sqrt(H))`: the **centred** one. Everything
  else is identical.
- Your message called (a) centred and asked for a non-centred (b). Since
  (a) is already the non-centred form, the only other form is the centred
  one, so that is what I ran. Tell me if you meant a different variant,
  for example `log tau`.

### 6.2 Results

| | NUTS (a) | NUTS (b) | optimize + MCLMC | optimize + MCLMC, NUTS's budget |
| --- | --- | --- | --- | --- |
| Draws per chain | 1000 + 1000 | 1000 + 1000 | 2000 + 10000, thin 10 | 2000 + 431000, thin 431 |
| Gradients per kept draw | 431 | 410 | 10 | 431 |
| Wall time (s), 4 chains in parallel | 125.6 | 120.6 | **2.3** | 61.8 |
| Sampling s, summed over chains | 202.2 | 189.3 | 6.2 | 244.0 |
| Bulk ESS: lp__ | 1192 | 1516 | 8 | 117 |
| Bulk ESS: sigma / alpha / f_tau | 3410 / 2256 / 2854 | 3055 / 1927 / 3094 | 27 / 12 / 6 | 908 / 454 / 200 |
| Bulk ESS: f, min (median) | 2025 (2263) | 1881 (1960) | 10 (12) | 353 (454) |
| Max R-hat | 1.002 | 1.005 | 1.95 (see §5) | 1.031 |
| **ESS/s, worst quantity (sampling s)** | **5.90** | **8.01** | 0.90 | 0.48 |
| **ESS/s, worst quantity (wall)** | **9.50** | **12.57** | 2.43 | 1.90 |
| **Held-out mean log predictive density** | **−0.2489** | **−0.2492** | −0.2693 | **−0.2506** |
| Posterior mean sigma / f_tau | 0.274 / 3.62 | 0.274 / 3.65 | 0.282 / 3.97 | 0.274 / 3.71 |

**How each MCLMC setting was chosen** (comments in
`ex1_mclmc.lapsampler`):
- The fixture kernel is unchanged.
- Warmup 2000 and draws 10000 thinned 1:10 are its suite config's counts.
- The four starts match the NUTS chains.
- The fourth column is a second, separate measurement. Its only change is
  NUTS (a)'s own cost of 431 gradients per kept draw. I set it after
  seeing the third column's low ESS, to tell "too few gradients" apart
  from "biased".

**What happened.**
1. **With the defaults, L-BFGS failed.** On chain 3 it did not converge
   in 2000 iterations, which stopped the run as `on_failure = error`
   should. With `on_failure = restart`, the setting that error message
   suggests, all four converged after 1175–1845 iterations; one start
   failed and was redrawn. That restart run is the one in the table.
   - The optima sit at two levels: lp 141.3 (chains 1 and 4) and 142.2
     (chains 2 and 3). These are different modes, which is what the
     ensemble note warns about.
2. **At the fixed counts, MCLMC is 50× faster in wall time but not mixed:**
   - ESS 6–27;
   - R-hat 1.95, partly the different modes;
   - held-out density 0.020 nats per point worse than NUTS.
   - The ESS/s figure at that ESS is not reliable.
3. **At NUTS's gradient budget, the held-out density nearly matches NUTS**
   (−0.2506 against −0.2489), and so do the posterior means. So the
   third column's gap was mostly too few gradients, and the bias, as far
   as held-out prediction shows it, is small.
   - But ESS per gradient is still about 10× lower on lp__, and 2–9× on
     the rest. The ESS/s by wall time is 1.9 against 9.5.
   - Its tuned L is 1.3–2.1 and its step 0.056–0.095, so each draw moves
     only a little across this funnel-shaped posterior.
4. **The centred baseline (b) is slightly better than (a):** 1.27–1.36×
   the ESS/s, with the same held-out density. That fits strong data
   (N = 200 fitted values), where the centred form usually wins.

**Bottom line, as measured.**
- **MCLMC does not beat NUTS on ESS/s at 35 parameters.**
- **optimize + MCLMC trades about 50× less wall time for a lower held-out
  LPD:** 2.3 s against 125.6 s, and −0.269 against −0.249 per point.
- Given NUTS's gradient budget, its held-out LPD nearly matches NUTS
  (−0.2506), but its ESS/s is still 5× lower.
- This does not show that MCLMC is a bad method. Only that on this
  posterior, at this size, it is not a win.
- Whether the trade-off shifts with size is the report-only follow-up Q35:
  repeat on axon example 4, with 105 parameters.

## 7. Decisions for review

1. **E6 is compared with BlackJAX's L on the true metric** (§2), not its
   full pipeline, which differs only because of its metric estimate.
2. **The length stage is the last 10% of warmup**, after Stan's windows,
   which run over the first 90%. With a trajectory-length tag, the
   windows are therefore shorter than without one.
3. **`metric = hessian` leaves the adapter alone**, so with adaptation on
   the windows replace the metric (§3). Options: keep a Hessian metric
   fixed, adapt only the step size, or regularize toward `-H^-1`.
4. **`metric = hessian` reaches every whole-model dense metric in the
   kernel tree.** A sampler with none is an error.
5. **Baseline (b) is the centred form** (§6.1).

## 8. Commits

| Commit | Step |
| --- | --- |
| `883961a` | Before B1: init errors show the model's exception |
| `c04eeff` | B1.1 E5 `init { optimize(...) }` |
| `beedc8c` | B1.2 E6 trajectory length from ESS |
| `e8fb785` | B1.3 `metric = hessian` |
| `c842c25` | B1.4 sampler-level `hessian = ...;` |
| `a139a12` | B1.5 ensemble labelling |
| (this) | B1.6 showcase and report |

## 9. Verification

- **At every commit:**
  - `cargo fmt --check`;
  - `cargo clippy --all-targets -D warnings`, also with `--features
    profile`;
  - the workspace tests on a clean checkout of the index. At the tip:
    **1110 passed, 0 failed, 44 ignored**.
- **Byte-identical:** the 16 CSVs, at every commit.
- **Ignored BridgeStan tests run for this phase, all passing:**
  - `init_errors`, `optimize_init`, `mclmc_tuning`;
  - `hessian_metric` (the check);
  - `hessian` `csv_has_n_hess_exactly_for_hessian_samplers`.
- **Outside the branch:**
  - axon: your working copy has an uncommitted fix to `affine`
    (`rows(X)`). I did not make or touch it. Example 1 does not call
    `affine`.
  - The nexus A1 fixes are still uncommitted, awaiting your review.
  - cmdlaplacer: §5.

## 10. Highlighting tokens for laplace_tools

| Token | Class | Where |
| --- | --- | --- |
| `init` | section keyword | top level of a `sampler { }` in `.lapsampler` |
| `optimize` | statement keyword (call-like) | inside `init { }` |
| `method`, `starts`, `iterations`, `on_failure` | argument name | inside `optimize(...)` |
| `lbfgs`, `error`, `restart` | value word (constant) | `optimize(...)` arguments |
| `metric` | setting name | `init { metric = hessian; }` |
| `hessian` | setting keyword | **top level** of a `sampler { }`: `hessian = autodiff;` (also the value word in `metric = hessian`) |
| `autodiff`, `finite-diff` | value word (constant; `finite-diff` contains a hyphen) | after top-level `hessian =` |
| `trajectory_length` | `@adapt` tag kind, like `step_size` / `metric` | `.lapkernel` tuning declarations |
| `from`, `factor` | `@adapt` argument name | `@adapt(trajectory_length, from = "ess", factor = 0.4)` |

Grammar notes:
- `init { }` holds `optimize(...);` and `name = word;` statements.
- A `.lapsampler` may have one top-level `hessian = word;` statement among
  its sections.

## 11. Review follow-ups

One commit per item, each verified as in §9 (1113 passed at the last),
with the 16 CSVs byte-identical.

| Item | Commit | What changed |
| --- | --- | --- |
| 3. optimize restarts | `7afd35c` | `on_failure = restart` is the default, and `error` opts out. At most 3 restarts per chain (`MAX_OPTIMIZE_RESTARTS`). `# laplace_optimum_restarts = 0`, or the count and why each start failed |
| 2. `metric = hessian` kept | `121d328` | `metric = hessian` keeps `-H^-1` and adapts only the step size. `metric = hessian_adapt` is the B1.3 behaviour. Warnings (stderr and `# laplace_init_metric_warning`) when `-H` is not positive definite, in which case that chain keeps the default metric, or when its condition number exceeds 1e8. Docs: suits near-Gaussian posteriors, and hierarchical models can have degenerate modes. Q28: blend the Hessian metric with the warmup estimate |
| 1. MCLMC | `1f84216` | Re-ran `mclmc_tuning`. L is 0.91 of BlackJAX's stage 3 on the true variances, on both targets, and 0.90 and 0.31 of its full pipeline. Both are in wiki Level 3. MCLMC is labelled approximate (unadjusted) in the wiki, the hover text and the fixture |
| 4. Showcase finding | (this) | §6 bottom line as measured. Q35, report only: repeat on axon example 4 (105 parameters) |
| 5. cmdlaplacer | `0f11b31` (cmdlaplacer) | The ensemble note, committed after you approved its diff |

**`metric = hessian` kept, measured** (the table in §3 plus the new
default; median ESS/s over 3 seeds; `hessian-metric-warmup.txt`):

| Warmup | am_dense | `hessian_adapt` | **`hessian` (kept, step size adapted)** | bare kernel (nothing adapted) |
| --- | --- | --- | --- | --- |
| 200 | 88 | 108 | **6000** | 7209 |
| 1000 | 112 | 143 | **6954** | 6677 |
| 2000 | 143 | 205 | **7644** | 6641 |
| 10000 | 3798 | 2615 | **6641** | 7100 |

The new default needs no warmup length to be chosen. It is as good as the
unadapted kernel, whose eps happened to be right already, and it adapts
the step size for kernels whose default eps is not.

Decision 3 in §7 is settled by item 2.

**STOP B1 follow-ups done. Next: Phase C1.**
