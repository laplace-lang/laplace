# Laplace sampler extensions: implementation plan for Claude Code

This file is the handoff for the next round of custom-sampler work in `laplace-sample`:

- **Part A, kernel-language bundle:** dense metric, Hessian, generalized adaptation targets, warmup-only state.
- **Part B, the MILE stage:** start chains from optimization, plus MCLMC tuning.
- **Part C, population mode:** kernels that read the other chains' current positions.

Work **one phase at a time**. Every phase ends at a **STOP** point. At each STOP, write the phase report, then wait for Metodi to review it and say "go" before starting the next phase. Population mode starts with a design phase that ships no feature code.

Out of scope for this round: model split, tempering, SMC, minibatching, cross-chain (ChEES-style) adaptation objectives.

---

## 1. Context

- **Repo:** `/home/metodi/Data_Science_Projects/laplace`, a Cargo workspace with the compiler and `laplace-sample`. The previous plan is `docs/sampler/laplace_kernels.md`, and its phase reports are in `docs/sampler/`. Read them first: this plan builds on their decisions (D1–D9) and conventions.
- **Since then,** quality-of-life features were added to the kernel language, including `break`/`continue`. They are not re-specified here; build on what exists. **Package-level shared functions do not exist yet** (Q26); Phase A5 adds them if Metodi approves it.
- **Editor support** uses `laplace_sample::editor` (see `docs/sampler/lsp-integration.md`). Every new piece of syntax must be covered by that API's checks in the same phase that adds it. Highlighting grammars in `laplace_tools` are a separate follow-up; list what they need in each report.
- **Metodi has a kernel library** with the algorithms from the kernel guide (`guides/laplace-kernels-guide.tex`): Adaptive Metropolis, Barker, MTM, slice, delayed rejection, generalized HMC, GIST and MCLMC. Ask for its path in Phase 0.

### Non-negotiables (unchanged)

- `laplace build` output stays byte-identical, and all existing tests pass at every commit.
- Existing `.lapkernel` and `.lapsampler` files keep working unchanged. Every syntax change here is an addition, and `target_accept` stays valid.
- The draws come from one fixed Markov kernel after warmup. Phase A4 turns that from a convention into a check the runtime enforces.
- No pushing, tagging, releasing or contacting anyone outside without Metodi's go.

---

## 2. Design decisions (from the design discussion)

These are the intended designs. If the Phase 0 survey finds that one is wrong or much harder than expected, say so in the report with an alternative. Do not change one silently.

| ID | Decision |
| --- | --- |
| E1 | **Metric type decides the metric.** `vector[dim] … @adapt(metric)` is diagonal, as today. `matrix[dim, dim] … @adapt(metric)` is dense. The context `metric` takes the same type, and `leapfrog` accepts both. Dense estimation follows Stan's windowed scheme with regularization. |
| E2 | **Hessian in the context:** `log_density_hessian(x)` returns `(real, vector, matrix)`, and `hessian_vector(x, v)` returns `(real, vector)`. When a sampler uses either, the model is compiled with BridgeStan's autodiff Hessian, and the build-cache key includes that setting. Calls are counted in a new `n_hess__` column. |
| E3 | **Generalized adaptation targets:** `@adapt(step_size, stat = "name", target = x, increases = true\|false)`. `increases` says whether the statistic grows with the step size. `target_accept = a` is shorthand for `stat = "accept", target = a, increases = false`. The kernel must report the statistic with `stat("name", v)` on every warmup iteration, or the run fails with a clear message. This works for kernels ending in `propose()` (where `accept` is supplied by the runtime) and in `move()` (where the kernel reports it). |
| E4 | **Warmup-only state:** a `state` field marked `@warmup` may only be written while `is_warmup` is true. A write after warmup is a runtime error naming the kernel, field and iteration. Growable arrays `array[] T` with `append(a, x)` and `size(a)`. New context values `is_warmup` (int, 0/1) and `iteration`. |
| E5 | **The MILE stage:** a sampler-level `init { optimize(method = lbfgs, starts = N, iterations = M) }`. L-BFGS runs on the unconstrained scale with the Jacobian included (document that this differs from `$optimize()`'s default), using BridgeStan gradients and a Rust L-BFGS crate. Each chain starts at one optimum. `starts` sets the number of chains: giving `--chains` with a different value is an error. The CSV header records each chain's optimum and an `ensemble` label, and summaries say that cross-chain R-hat is not meaningful here. |
| E6 | **MCLMC length tuning:** a tag (working name `@adapt(trajectory_length, from = "ess")`) that sets the momentum-decoherence length from an ESS estimate of the warmup draws, following a reference implementation (BlackJAX or nuts-rs), which is cited in the code. It reuses the existing ESS code. |
| E7 | **Population kernels** are declared `kernel name uses population { … }`. Their extra read-only context: `others` (`matrix[dim, n_others]`, the other half's current positions for this block), `others_lp` (`vector[n_others]`) and `n_others`. Using a population kernel in a sampler without a `population` block is a check error. |
| E8 | **Split-half updates:** the population is split into halves A and B. Members of A update in parallel, reading only B (frozen during the update); then B updates, reading the new A. Ordinary (non-population) blocks update all members in parallel, each on its own position. Each member has its own random stream, so the output is identical for any thread count. |
| E9 | **Sampler syntax:** `population { size = N; adapt = shared; }`, where `adapt` is `shared` (default: statistics and metric estimates pooled across members, one tuning per block) or `per_member`. Population and ordinary blocks can be mixed in one sampler. |
| E10 | **Independent populations for diagnostics:** `--chains K` means **K independent populations** of N members each. R-hat is computed across populations. CSV headers carry `laplace_population` and `laplace_member`. How cmdlaplacer presents K × N members is an open question for Phase C1. |
| E11 | **Size limits:** an error if a half has fewer than 3 members. A `laplace sampler check` warning if `size < 2 × dim` for a population block. |

---

## 3. Ground rules

The rules from `laplace_kernels.md` section 3 apply unchanged: one phase per session; one commit per step; every step has checks; open questions go in `docs/sampler/open-questions.md`; read before changing; keep spike code separate; no feature creep; write `docs/sampler/ext-phase-N-report.md` at each STOP.

Additionally:

1. **Branches:** `sampler-ext/phase-N`, each from the previous phase's tip. Verify each commit on its own (build, tests, fmt, clippy) before the STOP, as before.
2. **Editor coverage:** each new piece of syntax gets `editor` diagnostics and tests in the same phase. List the highlighting tokens `laplace_tools` will need in the report.
3. **Documentation:** each phase updates the sampler README and wiki drafts for what it adds, labelled experimental.

### Testing conventions

These are the same as `laplace_kernels.md` section 4: the health-gated pass / fail / did-not-converge harness, fixed seeds, `#[ignore]` for slow tests, and ESS per gradient and per second. Additionally:

- **SBC is required** for every new kernel ending in `move()`, and for every adaptation mode on at least one kernel.
- **Equivalence tests** wherever a new feature has a degenerate case equal to an old one (for example, a dense metric set to a diagonal matrix must give exactly the diagonal result).
- **Determinism:** population runs with 1 and 8 threads must give byte-identical CSVs.

---

## Phase 0: Survey (no feature code)

### 0.1 Current state
- How adaptation is structured today (dual averaging, windowed metric, the `@adapt` contract, the `target_accept` requirement). Where a second adaptation objective would plug in.
- How the chain runner is structured: threads, random streams, how blocks are swept, the cache. What a lockstep population runner would have to change (input for Phase C1).
- Which quality-of-life features now exist in the kernel language (`break`/`continue`, shared functions, others), and the current built-in function registry.

### 0.2 BridgeStan
- Does the pinned `bridgestan` Rust crate expose the Hessian and Hessian-vector product? Which build flag enables the autodiff Hessian, and what does it cost in compile time? What happens without it (finite differences)?

### 0.3 External pieces
- Candidate Rust L-BFGS crates (license, maintenance, API), with a recommendation.
- The MCLMC reference: how nuts-rs and BlackJAX tune the step size (energy-error target) and the trajectory length (ESS rule), with the exact formulas to implement for E6.

### 0.4 Baseline on Metodi's kernel library
- Ask Metodi for the path. Run `laplace sampler test` and `--sbc 200` on every kernel in it that ends in `move()` (slice, delayed rejection, generalized HMC, MCLMC). Report any failure. **Do not fix his kernels**; list findings.

### STOP 0
Write the report with findings for 0.1–0.4 and any challenge to E1–E11. **Wait for approval.**

---

## Part A: Kernel-language bundle

## Phase A1: Dense metric and linear algebra

1. **Built-ins:** `cholesky_decompose`, `mdivide_left_tri_low`, `eigendecompose_sym` (returning eigenvalues and eigenvectors), `identity_matrix`, matrix-vector product, `uniform_int_rng`.
   - **Check:** unit tests against known matrices, plus a test for each function's error message on a non-positive-definite input.
2. **Dense `@adapt(metric)` (E1):** windowed covariance estimation with Stan-style regularization; `metric` in the context is a matrix; `leapfrog` with a dense metric.
   - **Check:** a dense metric equal to a diagonal matrix gives exactly the diagonal result on a fixed seed. Full Adaptive Metropolis with a dense metric reaches higher ESS per second than the diagonal version on the correlated Gaussian.
3. **Editor coverage** for the new types and built-ins.

### STOP A1

## Phase A2: Hessian

1. **E2:** `log_density_hessian` and `hessian_vector` in the context; automatic autodiff-Hessian compilation when used; cache key; `n_hess__`.
   - **Check:** the Hessian matches finite differences of the gradient on the reference targets. The Hessian-vector product matches `H * v`. A model compiled without the flag is rebuilt automatically when a Hessian sampler first runs.
2. **Reference kernel:** simplified manifold MALA with the SoftAbs metric, written as a `.lapkernel` test fixture (not shipped as a built-in).
   - **Check:** passes the must-pass suite and SBC.

### STOP A2

## Phase A3: Generalized adaptation targets

1. **E3:** the parser and checker for `stat = …, target = …, increases = …`; `target_accept` kept as shorthand; dual averaging driven by any reported statistic in either direction.
   - **Check:** existing kernels give byte-identical output (shorthand equivalence). A missing `stat()` during warmup fails with a clear message.
2. **`move()` kernels can adapt:** the generalized HMC fixture reports `stat("accept", a)` and adapts to its target.
   - **Check:** after warmup its acceptance is within the agreed band (mean over 5 seeds), and it passes SBC.
3. **An increasing statistic:** a test kernel reporting an energy-error statistic adapts its step size toward the target.
   - **Check:** it converges to the target on the standard normal.

### STOP A3

## Phase A4: Warmup-only state

1. **E4:** `@warmup` fields, growable `array[] T` with `append` and `size`, `is_warmup` and `iteration`.
   - **Check:** a write to a `@warmup` field after warmup raises the specified runtime error. Growable arrays work in `state` and as locals.
2. **Reference kernel:** single-chain DE-MC-Z with an archive built in warmup and frozen afterwards, as a test fixture.
   - **Check:** passes the must-pass suite and SBC.

### STOP A4

## Phase A5 (optional; Metodi decides): Package-level shared functions

Algorithm-specific helpers (a U-turn counter, the SoftAbs map, energy functions) should live once per kernel package, not be copied into every kernel file.

1. **Syntax:** a `.lapkernel` file may contain a top-level `functions { }` block outside any kernel; a package may also have files containing only such a block (e.g. `kernels/common.lapkernel`). This mirrors `.laplacelib`.
2. **Visibility:** shared functions are private to their package and visible to every kernel in it. No cross-package export in this round. A kernel-local function with the same name as a shared one is a check error, not shadowing.
3. **Editor and docs:** diagnostics, hover, go-to-definition data in the editor API; update the docs note on helpers.
   - **Check:** two kernels in one package call the same shared helper; a kernel in another package cannot; a duplicate name is a clear error; existing kernels and packages are unchanged.

### STOP A5

---

## Part B: The MILE stage

## Phase B1: Optimization init and MCLMC tuning

1. **E5:** `init { optimize(…) }` in `.lapsampler`; L-BFGS using the crate chosen in 0.3; a per-chain optimum; CSV header lines; the `starts` and `--chains` rule.
   - **Check:** on a multimodal reference target, different starts find different modes. On the standard normal, every optimum is within tolerance of 0. Same seed gives same optima.
2. **E6:** MCLMC trajectory-length tuning from ESS, per the 0.3 reference.
   - **Check:** an MCLMC fixture with energy-error step adaptation (A3) and ESS length tuning reaches settings within tolerance of the reference implementation's on the same target.
3. **Metric from the Hessian at the optimum:** `init { optimize(...); metric = hessian; }` sets each chain's dense metric to $-H^{-1}$ at its optimum (one Hessian per chain; finite-difference or autodiff per the Hessian mode).
   - **Check:** on the correlated Gaussian, the initial metric equals $\Sigma$ to Hessian accuracy. Report whether it shortens the warmup that dense Adaptive Metropolis needs (A1 found 10000).
4. **Sampler-level Hessian mode:** `hessian = autodiff` in the `.lapsampler`, with precedence CLI > file > finite-difference default (Q29).
5. **Ensemble labelling:** summaries and cmdlaplacer state that cross-chain R-hat is not meaningful for optimization-started ensembles.
6. **Showcase run (report only):** an `axon` model (ask Metodi which one), comparing NUTS with optimize-plus-MCLMC on held-out log predictive density and wall time. Report the numbers. Don't tune to win.

### STOP B1

---

## Part C: Population mode

## Phase C1: Design (no feature code)

Write `docs/sampler/population-design.md`, covering:

- the runner change: split-half lockstep (E8), the thread pool, barriers, how ordinary and population blocks interleave within an iteration, and where the slowest member blocks progress;
- random streams per member, and a proof sketch that output is independent of thread count;
- shared versus per-member adaptation (E9): what is pooled, and when;
- output: CSV per member, header fields (E10), how R-hat across populations is computed, and **options for how cmdlaplacer presents K × N members**, with a recommendation;
- memory and performance for N = 32–128 members;
- the editor and check rules: `uses population`, the `others` context, the size limits (E11);
- **a shared archive (Q34):** a population-wide `@warmup` archive of past states that every member appends to during warmup and reads after it (frozen), as DREAM(ZS) uses, as well as `others` (current positions). Single-chain DE-MC-Z (A4) needed random-walk-sized budgets because each chain froze its own archive; this is the motivating case;
- a test plan.

### STOP C1
Metodi reviews the design. **No implementation before approval.**

## Phase C2: Runtime and syntax

1. **Syntax and checks:** `kernel … uses population`, `population { size; adapt; }`, E7 and E11, with editor coverage.
2. **The split-half runner** (E8) and shared adaptation (E9).
   - **Check:** the determinism test (1 vs 8 threads, byte-identical). A population kernel that never reads `others` reproduces the ordinary kernel exactly.
3. **Output and diagnostics** (E10), including the cmdlaplacer presentation decided at C1.

### STOP C2

## Phase C3: Population kernels and hardening

1. **Reference kernels as test fixtures:** DE-MC (ter Braak 2006) and the affine-invariant stretch move (Goodman and Weare 2010).
   - **Check:** both pass the must-pass suite and SBC. Report how they compare with NUTS on the reference targets (ESS per second, report only).
2. **Mixed samplers:** a population block next to a NUTS block.
   - **Check:** passes the eight-schools reference.
3. **`laplace sampler test` supports population kernels** (the population size comes from the test config).
4. **Docs:** a population-mode section in the sampler README and wiki, with when to use it (gradient-free ensembles for ODE and simulator models) and how to read its diagnostics.

### STOP C3
Write the final report for this plan.

---

## 4. Phase report template

The same as `laplace_kernels.md` section 6, plus a section **"Highlighting tokens for laplace_tools"** listing new keywords, context names and annotations.
