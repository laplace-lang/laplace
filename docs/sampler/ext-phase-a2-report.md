# Sampler extensions — Phase A2 report: Hessian

Branch `sampler-ext/phase-a2`, from the tip of `sampler-ext/phase-a1`. One
commit per step (§6), each verified on its own. Nothing pushed.

Decision applied: Q22 (b), as answered. Finite differences are the default,
and autodiff is an opt-in with its own cache key. This replaces E2's
"autodiff whenever a Hessian is used".

## 1. E2: the Hessian in the kernel context (A2.1)

### What a kernel author writes

```stan
(real lp_x, vector[dim] g, matrix[dim, dim] H) = log_density_hessian(x);
(real lp_x, vector[dim] hv) = hessian_vector(x, v);
```

- **Registry and checker.** Two context functions, both needing a running chain and drawing no random numbers.
  - Their type rules give the destructured types above.
  - The checker records `Checked::uses_hessian`, which also covers calls inside `functions { }`.
  - It propagates to `LapKernelFile::uses_hessian`, `SamplerFile::uses_hessian` (any kernel in a `.lapsampler`) and `Sampler::uses_hessian` (always false for the built-in Rust kernels).
- **Runtime.**
  - `Target` gains `log_density_hessian` and `hessian_vector`. The defaults are central finite differences of the gradient, symmetrised, so every existing target keeps compiling.
  - Overrides: BridgeStan's own calls, exact closed forms for the analytic Gaussians, and the full Hessian's sub-matrix for `BlockTarget`.
  - `Evaluator::eval_hessian` and `eval_hessian_vector` handle block views: the block's sub-matrix, and `v` embedded with zeros on the other coordinates. They count `n_hess`.
  - Hessians were not cached in the first version; the review added a two-entry cache (§9).
- **`n_hess__`.**
  - A CSV column right after `n_logp__`, **only when the sampler can evaluate a Hessian**, so every other CSV keeps its exact columns.
  - Thinned rows carry the cost of the iterations they skip, like `n_grad__`.
  - Also in `StepInfo`, `ChainSummary`, the per-chain stderr line ("… 40 + 60 Hessian"), the suite's `Cost`, and a line under the suite table. The table's layout is unchanged.
- **Build.**
  - `--hessian finite-diff|autodiff` on `laplace sample` and `laplace sampler test` (the suite and `--sbc`). The default is `finite-diff`.
  - `HessianMode::Autodiff` passes `BRIDGESTAN_AD_HESSIAN=true` to `make` and adds that string to the cache key.
  - `FiniteDiff` adds nothing, so **every existing cache entry keeps its key** (tested).
  - `--hessian autodiff` with a sampler that never calls a Hessian is an error naming the sampler.
  - A failed autodiff build says that ODE and algebra-solver models need finite differences.

### Checks

| Check | Result |
| --- | --- |
| Hessian vs central differences of the gradient, on **every** reference target, both builds, 5 random points each | max relative error 2.0e-11 to 2.1e-10 (`ext-phase-a2/hessian-accuracy.txt`) |
| Hessian-vector product vs `H v` | 2.6e-9 to 3.1e-8: finite differences along `v`, as BridgeStan's FD product is |
| autodiff build vs finite-diff build | 1.7e-11 to 8.2e-11 |
| the Hessian call's lp and gradient vs the gradient call's | equal to 1e-12 |
| symmetric | to 1e-8 |
| a model built without the flag is rebuilt when an autodiff run first asks | yes: a fresh cache gets an FD build (`model_info`: `BRIDGESTAN_AD_HESSIAN=false`). The autodiff request misses and builds (`=true`), the next request hits, and the FD entry survives. Also unit-tested with a fake compiler |
| `n_hess__` | present after `n_logp__` exactly for Hessian samplers; 2 per step for the probe kernel, 6 per thinned row at `thin = 3`; absent for `mala` |

Unit tests (no BridgeStan):
- the default finite-difference Hessian against a non-quadratic closed form (1e-8), plus the default product;
- a block view and a `BlockTarget` give the sub-matrix;
- calls are counted, and are not gradients;
- `n_hess` reaches `StepInfo` and `ChainSummary`;
- kernel-level values on the analytic target;
- type errors;
- the "needs a running chain" error in a tuning default;
- cache-key behaviour and the `--hessian` check;
- the suite's Hessian line.

## 2. Reference kernel: simplified manifold MALA with SoftAbs (A2.2)

`laplace-sample/tests/fixtures/smmala_softabs.lapkernel` is a test fixture, not shipped. Its suite config is `smmala_softabs.test.toml` beside it.

- **Algorithm:**
  - Girolami & Calderhead (2011), simplified MMALA: `G(q)` is held fixed over the step;
  - the proposal is `N(q + eps²/2 G⁻¹ g, eps² G⁻¹)`;
  - MH uses the reverse density at `G(q')`.
- **Metric:**
  - SoftAbs (Betancourt 2013), `G = V diag(l coth(alpha l)) V'` from `eigendecompose_sym(-H)`, the A1 built-in;
  - `alpha = 100` by default;
  - step size adapted toward 0.574;
  - two Hessian calls per step;
  - an infinite `lp(q')` proposes with correction 0 (it is rejected anyway) instead of decomposing an unspecified Hessian.

### Checks

**Must-pass suite: passes** (`ext-phase-a2/suite-smmala.txt`):

| target | verdict | max \|z\| | R-hat | min ESS | Hessian calls |
| --- | --- | --- | --- | --- | --- |
| std_normal_10 | pass | 2.05 | 1.006 | 981 | 8000 |
| corr_gauss_10 | pass | 1.81 | 1.010 | 733 | 8000 |
| eight_schools_nc | pass | 2.68 | 1.004 | 1663 | 320000 (40000 draws, thin 40) |

The report-only targets (funnel, banana, mixture) do not converge at the default 1000 draws. They are not part of the check.

**SBC: passes at warmup 1000, thin 1:40**: all 10 quantities uniform, smallest p 4.5e-4 (tau). At the defaults (warmup 500, 1:4) every quantity fails with too many extreme ranks, the same autocorrelation signature as dense AM in A1. Both logs are in `ext-phase-a2/`. The ignored tests are `tests/smmala_softabs.rs`.

### Findings (efficiency, not correctness)

1. **`alpha` matters, and no value suits every target.**
   - `alpha = 1` lifts every curvature below 1 to about 1. On `corr_gauss_10`, where the precision eigenvalues go down to 0.01, that caps steps along the wide directions about 10× short: R-hat 1.35 at 1000 draws.
   - From `alpha = 100` up, the correlated Gaussian passes.
   - Eight schools, at 10000 draws thinned 1:10: ESS 852 at `alpha = 10`, 464 at 100, 110 at 1e4.
   - Default 100, documented in the fixture.
2. **On eight schools it is about 10× less efficient than plain MALA.** It needs 40000 draws thinned 1:40 against MALA's 5000 thinned 1:5. The likely cause, not verified: the simplified scheme ignores how fast `G` changes, so long moves fail the reverse-density test and the step size adapts small (0.2–0.4, acceptance 0.51–0.78 across chains). The full Riemannian scheme, or HMC on the same metric, would address it.
3. ~~Two Hessians per step where one would do~~: fixed in the review, one per step (§9).

## 3. Editor coverage

- `editor::check_lapkernel` checks the reference fixture clean.
- `builtins()` lists both functions with their tuple signatures, as context functions that need a chain, use no RNG, and are documented as experimental with `n_hess__`.
- Wrong arity, wrong destructuring and use in a tuning default are each diagnosed on their own line.

## 4. Docs, all labelled experimental

- `laplace-sample/README.md`: an `n_hess__` cost column, and a "Hessian" paragraph with `--hessian`.
- Level 1 wiki: `n_hess__` among the cost columns.
- Level 3 wiki:
  - context-function rows for both functions;
  - new section "Hessian (experimental)" covering cost, both builds, `n_hess__`, blocks and the `-inf` caveat, plus the SoftAbs example and its efficiency caveat.
- `docs/sampler/kernel-functions.md`: a row for both.
- Registry hover docs: `LOG_DENSITY_HESSIAN_DOC`, `HESSIAN_VECTOR_DOC`.

## 5. Verification

- `cargo test --workspace`: 1062 passed, 0 failed (before the review follow-up); ignored BridgeStan tests: `tests/hessian.rs` 5/5 and `tests/smmala_softabs.rs` 2/2.
- `cargo fmt --all --check` and `cargo clippy --workspace --all-targets --locked -- -D warnings` are clean.
- **`laplace build` output is byte-identical**: the compiler crate is untouched.
- **Existing samplers are unchanged.** Their CSVs keep their columns (no `n_hess__`), their cached models keep their keys, and the full existing test suite passes.

## 6. Commits

One per step, each verified alone (build, tests, fmt, clippy on the exported tree):

1. A2.1 E2: `log_density_hessian` / `hessian_vector`, `n_hess__`, `--hessian` and its cache key (code, unit tests, `tests/hessian.rs`, probe fixture).
2. A2.2 reference kernel: the SoftAbs SMMALA fixture, its test config, `tests/smmala_softabs.rs`.
3. Editor coverage.
4. Docs.
5. This report, its logs, and Q29/Q30.

## 7. Open questions

- **Q29: where the autodiff opt-in is written.**
  - A2: a command-line flag, because the choice depends on the model, not the kernel.
  - Recommendation: add a `.lapsampler` setting together with B1's sampler-level syntax, if wanted.
- **Q30: reusing the Hessian at the accepted point.** Recommendation: a one-entry Hessian cache in the evaluator. Not done in A2.

## 8. Highlighting tokens for laplace_tools

| Token | Class | Where |
| --- | --- | --- |
| `log_density_hessian` | built-in context function | `.lapkernel` expressions |
| `hessian_vector` | built-in context function | `.lapkernel` expressions |

No new keywords or annotations. `n_hess__` and `--hessian` are a CSV column and a CLI flag, not source syntax.

## 9. Review follow-up

Follow-up commits on `sampler-ext/phase-a2`, each verified alone.

**(1) Accuracy without circularity.** Both builds against the *exact* Hessians, over 20 random points in uniform(−3, 3) (`ext-phase-a2/hessian-exact.txt`, test `both_builds_match_the_exact_gaussian_hessians`):

| target | exact Hessian | finite differences | autodiff |
| --- | --- | --- | --- |
| std_normal_10 | `-I` | 1.8e-11 | 0 |
| corr_gauss_10 | `-Sigma^-1` | 4.0e-11 | 6.9e-16 |
| eight_schools_nc | (none) | finite-diff vs autodiff: 3.2e-8 absolute, 3.7e-10 relative | |

The docs (wiki, hover doc, README) now state the finite-difference accuracy as about 1e-11 against the exact Hessian.

**(2) Q30, Hessian cache.**
- `Evaluator` keeps two Hessians (current position and last proposal), keyed by the full position's bit pattern like the gradient cache, LRU, cleared by `invalidate`. A real evaluation counts in `n_hess__`; a hit is free. `hessian_vector` is not cached.
- Tests:
  - the reject path (`q` again) and the accept path (`q'`) each cost one new Hessian;
  - eviction after two entries;
  - `invalidate`;
  - a block view keyed by the full position;
  - through the SoftAbs kernel: 200 steps, both paths taken (accepted steps strictly between 20 and 179), and exactly 1 Hessian on every step after the first.
- `hessian_probe.lapkernel` now uses `hessian_vector` only, so the `n_hess__` accounting test still sees a fixed 2 per step.

SoftAbs SMMALA re-run, same suite config and seed (`ext-phase-a2/suite-smmala.txt`):

| target | Hessians before → after | ESS/s before → after | draws |
| --- | --- | --- | --- |
| std_normal_10 | 8000 → 4000 | 3321 → 3728 (+12%) | identical |
| corr_gauss_10 | 8000 → 4000 | 1439 → 1887 (+31%) | identical |
| eight_schools_nc | 320000 → 160000 | 93 → 117 (+26%) | identical |

- **Identical draws.** Same ESS, same z, same verdicts: the cache returns exactly the value it would have computed.
- **The speed-up is well below 2×.** So the Hessian is not most of the step's cost at d = 10. The rest is presumably the interpreted eigendecomposition and matrix arithmetic. Not profiled. Single timing runs.

**(3) Q29.**
- `# laplace_hessian = finite_difference|autodiff` is written in the CSV header for Hessian samplers only. Other CSVs are unchanged.
- The sampler-level `hessian = autodiff` is planned for B1 with precedence CLI > file > default, recorded in Q29's answer. It needs the clap flag to become optional.
- A failed autodiff build now says the model uses functions without forward-mode autodiff support and suggests dropping the flag. A real `ode_rk45` model fails to build with autodiff and builds with finite differences (test `autodiff_build_of_an_ode_model_fails_with_advice`).
- **Also fixed: an A1 bug found here.** The header always said `# metric = diag_e`. cmdstanr reads that line to decide how to parse the inverse metric, so a dense run's matrix block would have been misread. A `.lapkernel` (or `.lapsampler` kernel) with a dense tag now writes `dense_e` (tests: `header_records_a_dense_metric_and_the_hessian_mode`, and `a_dense_run_says_dense_e` end to end).

**(4) Docs.** The wiki section opens with "When to use it":
- small, strongly curved models;
- O(d) gradients per finite-difference Hessian (about 2d);
- O(d³) to factor it into a metric, plus O(d²) storage;
- not a general improvement over MALA.

The eight-schools numbers back it: SMMALA ESS 1663 at 117 ESS/s, from 40000 draws thinned 1:40 and 160000 Hessians, against MALA's ESS 1542 at about 50000 ESS/s, roughly 400× slower per second. The README and the hover doc say the same in short.

**STOP. A3 follows on the user's go (given in the review).**
