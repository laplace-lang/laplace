# Sampler extensions — Phase A1 report: dense metric + linear-algebra built-ins

Branch `sampler-ext/phase-a1`. After the A1 review, the laplace changes are
committed, one commit per A1 step (§8). The `laplace-nexus` kernel fixes
stay uncommitted until the user has reviewed them.

Decisions applied: Q22–Q27, each with the recommended option (recorded in
`docs/sampler/open-questions.md`, "Answered").

## 0. Nexus kernel fixes (before A1)

`laplace-nexus/laplace/*.lapkernel`, uncommitted. Logs are in
`docs/sampler/ext-phase-a1/nexus-fixed/`.

| Kernel | Bug | Fix | After |
| --- | --- | --- | --- |
| `adapt_metropolis` | `std_normal_rng()` drew one scalar for every coordinate | `std_normal_rng(dim)` | SBC passes (warmup 2000, thin 1:40); slow mixing at defaults is a random walk's, not a bug |
| `mala` (Barker) | `eps + ...`, and a scalar draw | `eps * sqrt(var_est) .* std_normal_rng(dim)` | suite and SBC pass |
| `dr_metropolis` | stage-2 ratio wrong (Tierney–Mira), mixed linear and log scales | `la2 = (lp_y2 - lp) + lq + log1m_exp(la1_rev) - log1m_exp(la1_fwd)`, all on the log scale | SBC passes (warmup 2000, thin 1:40) |
| `ghmc` | `H0` from the wrong momentum; on reject the momentum was not flipped | `H0` from `pt`; reject sets `p = -pt`; log-scale accept | suite passes at `eps = 0.2`. SBC fails exactly as built-in fixed-step `hmc` does (no jitter, no adaptation: it cannot enter the funnel neck), so the cause is tuning, not the kernel. The default `eps = 2` is at the leapfrog stability limit |
| `dr_hmc` | stage 2 not reversible: no ghost trajectory | Modi et al. 2023: stage 2 `eps/gamma`, `N*gamma` steps; ghost from `(q2, -p2)`; `la2 = H0 - H2 + log1m_exp(la_gh) - log1m_exp(a1)` | suite passes. SBC passes on seed 7; default seed has one marginal quantity (eta.8, p = 2e-6) |
| `slice` | step-out budget `m` not split at random | `eta_L ~ floor(m U)`, `eta_R = m - 1 - eta_L`, each decremented | SBC passes |
| `MCLMC` | — | unadjusted by design; not changed | |

## 1. Built-ins (A1.1)

The plan's list, compared with what existed:

| Plan | Status |
| --- | --- |
| `cholesky_decompose`, `mdivide_left_tri_low`, `mdivide_left_spd`, `identity_matrix`, `multi_normal_rng`, `multi_normal_lpdf`, `inverse` | already present (Phase 0 survey) |
| `uniform_int_rng` | `discrete_range_rng` (Stan's name) already present (Q25) |
| `eigendecompose_sym` | **new**: `tuple(matrix, vector) eigendecompose_sym(matrix m)`, Stan's order (vectors, values), the same numbers as `eigenvectors_sym` / `eigenvalues_sym` |

The new tests are in `laplace-sample/src/lapkernel/tests.rs`:
- `eigendecompose_sym_known_matrix`: a known 2×2 decomposition; `V diag(l) V' = m`.
- `linear_algebra_errors_name_the_precondition`: each function with a precondition fails, and the message names it.
  - Not positive definite: `cholesky_decompose`, `mdivide_left_spd`, `multi_normal_rng`, `multi_normal_lpdf`.
  - Not symmetric: `cholesky_decompose` and the three eigen functions.
  - Zero diagonal: `mdivide_left_tri_low`.
  - Singular: `mdivide_left`, `inverse`.

## 2. Dense metric (A1.2)

### What a kernel author writes

```stan
matrix[dim, dim] S = identity_matrix(dim) @adapt(metric);
...
propose(q + (eps * cholesky_decompose(metric)) * std_normal_rng(dim), 0);
```

- **Checker.** `@adapt(metric)` accepts `vector[dim]` (diagonal, unchanged) or `matrix[dim, dim]` (dense). Any other shape is an error at the tag, e.g. "@adapt(metric) needs a vector[dim] (diagonal) or a matrix[dim, dim] (dense), `m` is matrix[4, 2]". The context value `metric` takes the tag's type.
- **`leapfrog(q, p, eps, steps, m)`.** Has a second signature with `matrix m`: `q += (eps * m) * p`. For a diagonal matrix this is the same arithmetic as the vector path, term by term.
- **Adaptation.** Adds `WelfordCov` alongside `Welford`. The windows and buffers are Stan's, unchanged. A window end sets the regularised value `n/(n+5) * cov + 1e-3 * 5/(n+5) * I` (symmetrised), as Stan's `dense_e`.
- **Runtime API.** `Tuning.inv_metric` is now an `InvMetric` enum, `Diag(Vec<f64>)` or `Dense(DMatrix<f64>)`.
  - The built-in Rust kernels keep `Diag` and refuse `Dense` with an error naming themselves.
  - A `.lapkernel` refuses the shape its tag does not declare.
- **CSV.** CmdStan's layout:
  - diagonal: `# Diagonal elements of inverse mass matrix:` followed by one line;
  - dense: `# Elements of inverse mass matrix:` followed by one line per row.

### Check 1 — dense diagonal == diagonal (C-E1)

`laplace-sample/tests/dense_metric.rs`. Two twin pairs:
- `am_diag` / `am_dense`: a random walk with a Cholesky-scaled proposal;
- `hmc_diag` / `hmc_dense`: static HMC through `leapfrog` with a matrix.

Each pair is run with a fixed metric whose entries are powers of 4, adaptation off, 3 seeds × 500 draws. On a diagonal target and a correlated 4-d Gaussian, **every state and acceptance probability is bitwise equal**, which is stricter than the 1e-10 the plan asked for.

### Check 2 — dense AM vs diagonal AM on `corr_gauss_10`

The setup is 4 chains × 5000 draws, 3 seeds. The full grid is in `docs/sampler/ext-phase-a1/dense-vs-diag.txt`. Ratio = dense ESS/s ÷ diagonal ESS/s:

| warmup | ratio (seeds 101 / 202 / 303) |
| --- | --- |
| 2000 | 0.23 / 0.81 / 0.46 |
| 5000 | 1.04 / 0.36 / 0.60 |
| **10000** | **12.8 / 5.8 / 16.7** |
| 20000 | 13.9 / 11.5 / 10.1 |

The dense metric wins **only with a long warmup**. In 10 dimensions, a random walk with 0.234 acceptance explores too slowly for Stan's windows to estimate 55 covariance entries in 2000 iterations. At seed 1:
- relative error of the adapted matrix against Σ: 0.78 at warmup 2000, 0.47 at 10000, 0.03 at 40000;
- an HMC chain gets 0.10 at warmup 2000.

A poor dense estimate is worse than a diagonal one. The test `dense_am_beats_diagonal_am_on_the_correlated_gaussian` (ignored, BridgeStan) therefore runs at warmup 10000 and passes on every seed: ratios 35.3 / 5.9 / 16.7 on the latest run, max |z| ≤ 3.84. A comment in the test explains the choice of warmup.

**Observation, not part of the check: static dense HMC is erratic** (`hmc_dense`, ratios 0.01–1.78, often below 1 even at warmup 20000).
- Hypothesis (not verified): a good dense metric makes the target nearly isotropic. A fixed path of `8 × eps` then hits the same fraction of the period in every direction, so for some adapted `eps` it nearly returns to where it started.
- With a diagonal metric, the remaining correlation spreads the frequencies.
- This is the usual reason to jitter the path length. The built-in `hmc` does that; the fixture does not.
- It points to "dense metric + static HMC needs jitter", not to a metric bug: check 1 shows the leapfrog matches exactly, and the z-scores are fine.

### SBC (the plan: every adaptation mode on at least one kernel)

`sbc_passes_dense_adaptive_metropolis` (ignored) uses `am_dense` with warmup 5000, thin 1:40 and 200 replicates. **All 10 quantities are uniform**; the smallest p is 1.06e-3, against a band of 2.97e-5. It also passes at warmup 10000. At warmup 1000 it fails at 1:20 (tau p = 7e-22). The review re-ran that case (§8): the failure is **autocorrelation, not bias**. After warmup the kernel is a fixed MH kernel, exact for any positive-definite metric, and it passes at 1:200.

### Other tests

- `welford_cov_matches_two_pass`: the regularised estimate matches the two-pass formula to 1e-12, and its diagonal equals the diagonal estimator's.
- `dense_adaptation_recovers_the_covariance`: correlation-0.9 2-d target, 4 chains averaged. The adapted matrix has relative error < 0.15 against Σ, is symmetric, and stays frozen through sampling.
- `built_in_kernels_refuse_a_dense_metric`: covers both refusal directions.
- `adaptation_block_for_both_metrics` (csv): both CmdStan layouts.

## 3. Editor coverage (A1.3)

- `editor::check_lapkernel` diagnoses the dense tag, its non-square form (position 3:46) and a dense `metric` misused as a vector. The fixtures check clean.
- `builtins()` lists `eigendecompose_sym` with its tuple signature, and `leapfrog` with both signatures.
- The swapped destructuring of `eigendecompose_sym` is reported.
- The `@adapt(metric)` hover doc (`symbols::adapt_tags`) describes both forms, marks dense as experimental, and covers proposal scaling with the Cholesky factor and the long-warmup caveat. `adapt_tags_are_the_checkers` also checks the dense signature.

## 4. Docs (A1.4), all labelled experimental

- `laplace-sample/README.md`: a short "Dense metric" note linking to the wiki.
- `docs/sampler/wiki/Level-3-Write-kernels.md`:
  - the tuning-tag row, the `metric` row and the `leapfrog` row now cover the dense form;
  - new section "Dense metric (experimental)" with the example, the HMC recipe, the exact-equivalence note and the warmup caveat.
- `docs/sampler/kernel-functions.md`: an `eigendecompose_sym` row.

## 5. Verification

- `cargo test --workspace`: **1053 passed, 0 failed**, 24 ignored. Before A1 it was 1046.
- The ignored dense tests (BridgeStan, release build) also pass.
- `cargo fmt --all --check` and `cargo clippy --workspace --all-targets --locked -- -D warnings` are clean.
- **`laplace build` output is byte-identical**: nothing under the compiler's `src/`, `tests/` or the `Cargo.*` files changed (`git diff --stat` is empty there).
- **Existing kernels keep working.** The shipped `mala`/`rwm` and all nexus kernels pass `sampler check`. The diagonal path is unchanged code, so the existing equivalence and statistical tests pass unmodified, apart from the mechanical `InvMetric` type change.

## 6. Highlighting tokens for laplace_tools

| Token | Class | Where |
| --- | --- | --- |
| `eigendecompose_sym` | built-in function | `.lapkernel` expressions |
| `matrix[dim, dim] … @adapt(metric)` | no new keyword: `matrix` is an existing type, `metric` an existing tag; the grammar already allows this form | `tuning { }` |

`leapfrog` and `metric` keep their existing classes; only their hover docs changed.

## 7. Open points for the go

1. ~~Dense static HMC needs jitter~~: measured in §8; supported.
2. **The default warmup (1000) is too short for dense random-walk adaptation in 10+ dimensions to pay off.** It is an efficiency limit, not a correctness one (§8). The docs say so. Q28 records a way to make a poor estimate degrade to diagonal.
3. Nexus `ghmc`'s default `eps = 2` is at the stability limit; I left the default unchanged because it is the author's tuning choice.

## 8. Review follow-up

The user's A1 review asked for four things.

**(1) Commits.**
- laplace: five commits on `sampler-ext/phase-a1`, one per step. Each was checked alone (build, tests, fmt and clippy at that commit).
- `laplace-nexus`: already a git repo, so no `git init` was needed. The six kernel diffs are uncommitted, waiting for review. `MCLMC.lapkernel` is untouched and untracked.

**(2) SBC at warmup 1000 on dense AM.** SBC keeps a fixed L = 99 draws (`sbc::L`; the band depends on it), so "10× the draws" is 10× the sampling iterations per replicate: thinning 1:200 instead of 1:20. The log is `docs/sampler/ext-phase-a1/sbc-am-dense-warmup1000.txt`.

| thinning | iterations / replicate | tau min tail p | result |
| --- | --- | --- | --- |
| 1:20 | 1980 | 7.35e-22 | FAIL (6 quantities) |
| 1:100 | 9900 | 4.15e-8 | FAIL (tau only) |
| 1:200 | 19800 | 1.20e-4 | **pass** (all 10) |

- Heavier thinning moves p steadily toward uniform, which is the mark of autocorrelation. Bias would not shrink with more iterations.
- tau still has the lowest p (deciles drifting negative: draws slightly too narrow, the usual sign of a funnel explored slowly).
- **Docs reworded** as an efficiency limit (hover doc, wiki, test comment): any positive-definite metric is exact; a poor estimate needs more draws.

**(3) Jittered dense HMC** (`hmc_{diag,dense}_jitter.lapkernel`, `n ~ discrete_range_rng(1, 2*steps - 1)` as the built-in `hmc`; `measure_jittered_hmc`; `corr_gauss_10`, 4 × 5000 draws):

| warmup | dense ÷ diagonal ESS/s (seeds 101 / 202 / 303) | static, for comparison |
| --- | --- | --- |
| 2000 | 1.70 / 1.63 / 1.51 | 0.23 / 0.02 / 0.23 |
| 10000 | 1.35 / 1.27 / 1.32 | 1.11 / 1.08 / 0.13 |
| 20000 | 1.19 / 1.35 / 1.13 | 0.10 / 1.78 / 0.07 |

- Jitter removes every loss, max |z| ≤ 2.3. This is **consistent with** the near-isotropic-loop explanation: the only change is the path-length distribution, and the erratic, seed-dependent losses vanish.
- It is not a proof. The direct test would compare `steps × eps` against the period of the whitened target, which I did not do.
- The wiki's HMC recipe now says to jitter.
- (The ratio falls with warmup because the *diagonal* kernel also improves with a longer warmup.)

**(4)** Q28 in `open-questions.md` (open): ESS-based shrinkage of the dense estimate toward its diagonal. Not implemented.

**Phase A2 starts after these commits.**
