# Custom samplers: open questions

Questions that `laplace_kernels.md` does not settle. Each has the options seen
and a recommendation. Answered questions move to the bottom with the answer.

## Open

### Q11 — Post-v1 built-ins for the kernel context (Phase 2.3)
The built-in kernel context is one registry
(`laplace-sample/src/lapkernel/builtins.rs`). Each entry is a name, a type
rule, an implementation and its documented RNG use, so each of these is one
addition. **Not in v1**, recorded as candidates:
- `hessian(vector x)`: the dense Hessian at x (BridgeStan
  `log_density_hessian`). Opens Riemannian/Newton-type kernels; cost is
  O(dim) gradients or autodiff Hessian, so it needs a documented cost model.
- `hessian_vector_product(vector x, vector v)`: BridgeStan
  `log_density_hessian_vector_product`. Cheaper than the full Hessian.
- `is_warmup`: int, 1 during warmup. Lets a kernel behave differently while
  adapting. Note the Phase 0 lesson: anything that changes behaviour after
  warmup based on the current state breaks invariance, so a kernel using it
  must not re-tune after warmup.
- `iteration`: int, the iteration number. Same caution as `is_warmup`.

**Recommendation:** add them only when a kernel needs one, each with
registry unit tests (value and RNG use) like the v1 entries.
(`laplace_sampler_extensions.md` schedules all four: Hessians in A2,
`is_warmup` and `iteration` in A4.) **Status:** the Hessian built-ins
shipped in A2 as `log_density_hessian` and `hessian_vector`; `is_warmup`
and `iteration` shipped in A4 (experimental, Q32 for what `iteration`
counts). The invariance caution is now enforced for `@warmup` fields.

### Q28 — Shrinking a poor dense metric toward its diagonal (extensions A1 review)
A1's dense estimate is Stan's: `n/(n+5) * cov + 1e-3 * 5/(n+5) * I`, with
`n` the *number* of window draws. A random walk's window draws are strongly
autocorrelated, so `n` overstates the information in them, and the dense
estimate is used at full weight even when it is poor. On `corr_gauss_10` at
warmup 2000 that made dense AM 0.2–0.8× diagonal AM (A1 report §2).

Proposal, **not implemented**: shrink toward the estimate's own diagonal by
the window's *effective* sample size,
`S = w * cov + (1 - w) * diag(cov)` with `w` rising in `ESS / dim` (e.g.
Ledoit–Wolf-style, or `w = ESS / (ESS + c * dim)`), so that a poor dense
estimate degrades to the diagonal metric instead of below it.

Options:
1. Keep Stan's estimator only (current; matches CmdStan's `dense_e`, so a
   CSV's metric means the same thing in both).
2. Add shrinkage as an opt-in tag argument, e.g.
   `@adapt(metric, shrink = ess)`; default unchanged.
3. Make it the default for dense metrics.

Open sub-questions: which ESS (per coordinate min, or of `lp`); the
constant `c`; whether the target is the diagonal or a scaled identity; the
cost of an ESS estimate at each window end (cheap: window sizes are at most
a few thousand).

**Recommendation:** option 2 when a kernel needs it, with the
`corr_gauss_10` warmup-2000 grid as the acceptance test (dense with
shrinkage ≥ diagonal on every seed). Option 3 would make laplace's dense
metric differ from CmdStan's, which the docs currently say it equals.

**Added in the B1 review: blend the Hessian metric with the warmup
estimate.**
- Today `init { metric = hessian }` keeps `-H^-1` for the whole run, and
  `hessian_adapt` replaces it at the first window end. Neither uses both.
- A blend would shrink each window's estimate toward `-H^-1` instead of
  toward the identity or the diagonal:
  `S = w * cov + (1 - w) * (-H^-1)`, with `w` rising in the window's ESS.
- Then the exact curvature dominates early, and the posterior's own
  covariance takes over where it differs from the mode's (non-Gaussian
  posteriors).
- It shares the open sub-questions above: which ESS, and the constant.
- Acceptance test: on `corr_gauss_10`, at least as good as `hessian` kept
  at every warmup, and better than it on a non-Gaussian target.

### Q35 — Does the optimize + MCLMC trade-off shift with model size? (B1 review; report only)
The B1 showcase was axon example 1, with 35 unconstrained parameters.
- MCLMC did not beat NUTS on ESS per second there.
- optimize + MCLMC, at its pre-declared counts, used about 50× less wall
  time than NUTS, for a lower held-out log predictive density: −0.269
  against −0.249 per point.
- At NUTS's gradient budget its held-out density nearly matched NUTS
  (−0.2506), but its ESS/s was 5× lower (B1 report §6).

**Follow-up, report only:** repeat the same protocol on a larger axon
model, for example example 4 (deep residual classifier, 105 parameters).
- Same runs: NUTS, and optimize + MCLMC at fixed counts and at NUTS's
  gradient budget.
- Same measures: held-out log predictive density, wall time, and ESS/s on
  identifiable quantities.
- The question is whether MCLMC's advantage per gradient grows with the
  dimension, as its literature suggests, enough to change the verdict.
- Nothing is tuned on the model. The counts are fixed before the run.

### Q36 — Population-mode design decisions (extensions C1)
`population-design.md` §11 lists nine decisions for review before any
code is written. In short:
1. the runtime owns the shared `@warmup` archive (a read-only `archive`
   context, frozen after warmup), not a `@shared` kernel field;
2. fixed halves, as E8 says (a random split is later);
3. static round-robin pinning, one `Model` per thread, all K populations
   in one lockstep;
4. Stan's warmup schedule unchanged under `adapt = shared`;
5. nested R-hat across populations, and ESS from the mean
   autocorrelation;
6. cmdlaplacer: K × N chains plus `laplace_population_summary()`;
7. the archive's default `max`, `1000 · ceil(d / 10)`, FIFO;
8. `--init` gives every member the same start, with a warning;
9. `member` in the context.

**Recommendation:** as written in §11.
**Answer (C1 review), in part:**
- 1–3 and 6 accepted, with changes: the archive gains `initial` / `thin`
  / `max` with stated defaults; "pinned" means static assignment to a
  worker pool, never a thread per member; cmdlaplacer prints a
  population note.
- No common word is reserved, so the archive context is `shared_archive`.
- 4, 7 and the new seed and pool details are decided on the
  recommendation (design §11 B).
- **§11 C, second review: all accepted.**
  - C1: nested R-hat, and the population-mean ESS with the mean-ACF ESS
    beside it.
  - C2: the jitter, as the setting `population { init_jitter = 0.1; }`.
  - C3: no member index. A future tempering feature should give each
    member a runtime-assigned value, not an index.
  - C4: `initial`, `thin`, `max`.

### Q37 — Reshuffle the halves every iteration? (C1 review; not in v1)
E8 fixes the halves: A = 1..⌈N/2⌉ for the whole run. emcee instead
re-randomizes the split each iteration (`randomize_split`, on by
default), so that no member always updates against the same partners.

**How it would work:** at the end-of-iteration barrier, the coordinator
draws a permutation of 1..N from the population stream (§4.1), and the
first ⌈N/2⌉ members of it form half A for the next iteration. A random
partition chosen independently of the state is a mixture of exact
split-half updates, so it stays exact. It stays deterministic too: one
stream, consumed in a fixed order by one thread.

**Cost:**
- **Compute:** a Fisher–Yates shuffle, N − 1 draws per iteration per
  population. That is negligible next to N density evaluations.
- **Load balance:** members stay on their workers (kernels are `!Send`),
  so a worker's members are no longer split evenly between the halves,
  and each half-step waits for the busiest worker.
  - Simulated (4000 random splits, round-robin assignment, N = 72,
    T = 8), the busiest worker's load in a half relative to the balanced
    one is **1.47 with one population and 1.24 with K = 4**, since the
    populations' imbalances partly cancel.
  - So half-steps take about 25–45% longer than with fixed halves. This
    is the real cost.
- **Snapshots:** they are gathered through the permutation rather than
  copied as one contiguous range: a copy of `dim × N/2` either way.
- **Output:** nothing is needed for reproduction, since the same seed
  gives the same permutations. Recording each member's half would be an
  optional diagnostic column. Determinism is unaffected.
- **Syntax:** `population { split = random; }` (default `fixed`).

**Benefit:** unproven for DE-MC and the stretch move on the reference
targets. C3's benchmarks could measure it once fixed halves work.
**Recommendation:** not in v1. Revisit after C3 with a measurement.

### Q38 — Two kernel files the checker cannot run on (C1 review; follow-ups)
Found by the C1 collision scan (design §2.4). Recorded, not fixed here.
- **A laplace_tools editor fixture points at a missing kernel file.**
  `laplace_tools/vscode-laplace/fixtures/sampler/laplace-sample/hybrid_simplex.lapsampler`
  refers to `../../kernels/mala.lapkernel`, which does not exist. This is
  a bug for the editor-support work.
- **Four `import langevin` samplers cannot be checked in CI.**
  `docs/sampler/phase-4/langevin-survival/{barker,hybrid,nuts_barker}.lapsampler`
  (this repository) and
  `laplace_tools/vscode-laplace/fixtures/sampler/coverage/coverage.lapsampler`
  have no `laplace.lock` beside them, so `import langevin` does not
  resolve. Each needs a lock, or a path dependency on `laplace-langevin`,
  before the checker can run on it in CI. The `laplace-testbed` copies of
  the three survival samplers have one and pass.

### Q39 — The release gate and population kernels (C3; not fixed)
`laplace sampler test <kernel>` refuses a `uses population` kernel and
asks for a `.lapsampler` with `population { size = N; }`. `laplace
release` runs every kernel of a package through the must-pass tier, so a
kernel package that ships a population kernel cannot pass its gate today.
- **Options:** the gate wraps a population kernel in a default population
  sampler (`rest : adapt(<kernel>)`, size from the kernel's test file, or
  2·d), or the package ships a `<kernel>_suite.lapsampler` that the gate
  runs instead, as the C3 fixtures do.
- **Cost:** at the paper's threshold (1.00025) a population kernel needs
  20000–60000 draws per member on the suite, 3–4 minutes per kernel on 16
  cores.

**Recommendation:** the second option, because the population size and
the adaptation are the author's choices and no default fits every kernel.
**Done (C4):** `laplace sampler test kernels/<k>.lapkernel` on a
population kernel runs `tests/<k>.lapsampler` with `tests/<k>.test.toml`,
and refuses a missing test sampler or one that does not run `<k>`. The
gate's command is unchanged, so `laplace release` gates population
kernels through it. Tested with a package holding DE-MC, which passes,
and the stretch move without its correction, which fails
(`laplace-sample/tests/fixtures/population_package/`).

### Q40 — The default shared-archive size is small for long warmups (C3)
DE-MC-Z on the ODE benchmark warned that the archive keeps only the last
1000 of 6480 entries; on axon example 7 it kept 4000. A capped archive
still targets the posterior, since the cap only forgets old states, but
it loses part of what makes DE-MC-Z work with small N.
**Recommendation:** report only. Revisit with a measurement of ESS
against `max` on one target before changing the default.
**C4 (the user asked to raise the default): measured, and not raised.**
The obvious rule, keep everything warmup appends
(`max(initial, N) + N·⌊warmup/thin⌋`), was implemented and measured. It
made DE-MC-Z worse.

On the ODE target (K = 4, N = 32, 2000 + 2000), worst nested R-hat and
population ESS by `max`:

| `max` | seed 3 | seed 4 |
| --- | --- | --- |
| 1000 (C2 default) | 1.0006 / 4366 | 1.0017 / 1498 |
| 2000 | 1.0005 / 5466 | 1.0019 / 1774 |
| 3200 (second half of warmup) | 1.0022 / 817 | 1.0031 / 1130 |
| 6480 (everything) | 1.0043 / 547 | 1.0072 / 347 |

On the suite, "everything" made `corr_gauss_10` miss the threshold
(1.00029). SBC still passed.

**Why:** the archive is frozen after warmup, so a larger `max` keeps
earlier warmup states, and difference moves drawn from them are too large.
The premise above, that the cap "loses part of what makes DE-MC-Z work",
was wrong. Dropping early warmup is the useful part.

**What C4 did:**
- the default stays `1000·⌈d/10⌉`, with the reason in its doc comment and
  a unit test;
- the run's "keeps only the last" **warning** became a neutral **note**;
- the wiki states the rule and the numbers.

**Open for the user:** whether to raise it anyway. A rule based on the
last fraction of warmup is the only kind the data leaves room for, and it
would need more targets than one.

### Q37 follow-up (C3)
Q37 asked for a measurement after C3. None was made: C3's budget went to
the threshold-sized suite runs. It stays open.

### Q41 — Dynamic scheduling of members within a half-step (C4; not implemented)
**The problem.** C3's ODE benchmark waited at barriers 21–49% of wall time
(77% for DE-MC). The cause is uneven solver cost, not barrier latency:
members are assigned to workers round-robin once, so a worker whose
members happen to sit in stiff regions makes everyone wait.

**The proposal.** Within a half-step, workers take the next un-updated
member from a shared counter (work-stealing), instead of a fixed list. A
cheaper variant with the same goal is per-population barriers: K
populations are independent, so a worker that finishes population k's
half could start population k′'s, instead of every worker waiting at one
global barrier.

**Does the determinism proof (design §4.2) still hold? Yes, if four
conditions are kept.** The proof never uses *which* thread updates a
member. It uses only what a member reads and where its randomness comes
from:
1. **Its own random stream**, keyed by member, not by worker. This is
   already true (`2^63 | k << 32 | j`).
2. **It reads only state fixed at the barrier that starts its step:** the
   other half's positions, the shared tuning and the archive. This is
   already true. Stealing changes when a member runs inside the half-step,
   never what it reads, because nothing it reads is written during the
   half-step.
3. **Reductions happen in member order, not completion order.**
   Shared-adaptation statistics and archive appends are done by the
   coordinator after the barrier, in member order. That must stay so:
   accumulating floating-point statistics as members finish would make the
   sums depend on timing. The integer cost counters are order-free.
4. **Each member's output goes to its own sink, in iteration order.** The
   CSV writer and the in-memory buffer must travel with the member, not
   with the worker. A member is updated once per half-step and the barrier
   orders half-steps, so its rows stay in order whichever thread writes
   them.

The BridgeStan model a member is evaluated with may change from step to
step. That is harmless because a log density is a pure function of the
position: Stan's ODE solvers are deterministic, and nothing carries
between calls. Under those conditions every member's trajectory is the
same function of (seed, k, j) for any T and any schedule, so CSVs stay
byte-identical. The existing T = 1/3/8/32 test would keep proving it,
with a dynamic schedule as an extra case.

**What it costs.**
- **Members cannot move between threads today:** interpreted kernels are
  `!Send` (module doc of `population.rs`). Work-stealing needs the member
  state (kernel, adapter, RNG, sink) to be `Send`, and to live in a
  per-member `Mutex` slot that a worker locks for one update. How much
  work making kernels `Send` is was not checked: the interpreter's
  `Cell`/`RefCell` fields are `Send`, so the obstacle may be elsewhere.
  Per-population barriers do not need it.
- **It cannot beat the slowest member.** A half-step still ends when its
  most expensive member finishes. Stealing removes the bad luck of several
  slow members landing on one worker, but not one very slow member.

**Recommendation:** not in this plan. Measure first, by logging per-member
half-step times under the `profile` feature on the ODE target. If the
spread across *workers* is much larger than the largest single member, try
per-population barriers first, since they need no `Send` change.

### Q42 — The archive cap as a fraction of what warmup appends (C4; not implemented)
**Motivation (Q40's measurements).** On the ODE target the worst
population ESS depended on how much of warmup the frozen archive kept:

| `max` | share of the 6480 entries kept | seed 3 | seed 4 |
| --- | --- | --- | --- |
| 1000 | 15% | 4366 | 1498 |
| 2000 | 31% | 5466 | 1774 |
| 3200 | 49% | 817 | 1130 |
| 6480 | 100% | 547 | 347 |

So what matters is not the number of entries but **how far back into
warmup** they reach. The default `1000·⌈d/10⌉` is a count that knows
nothing about warmup. With a short warmup it keeps everything, including
the start-up transient. With a long one it keeps a thin recent slice.

**The proposal.** The default keeps the most recent X% of what warmup
appends, `max = max(initial, ⌈X/100 · N·⌊warmup/thin⌋⌉)`, with the
memory bound C4 sketched (10⁷ numbers per block per population). Q40's
data put X between about 15 and 30.

**What deciding X needs:**
- more than one target: the suite's three, the ODE model, and a target
  where DE-MC-Z's small-N advantage matters;
- two or more seeds, since seed 4 was weaker than seed 3 throughout;
- several warmup lengths, because the rule exists for long warmups.

Compare X = 10, 20, 30 and 50 against today's count, by worst population
ESS and nested R-hat against its C4 limit.

**Related:** whether the archive should stop *growing* before warmup ends
(append only in the second half), which keeps the transient out no matter
the cap. It is a different knob with the same aim.

**Not implemented** (C4, as decided). The default stays `1000·⌈d/10⌉`
until this is measured.

## Answered

### C4 review decisions (2026-11-30)
- **Version:** the extensions ship in 0.3.0, labelled experimental. 0.3.0
  is not tagged yet.
- **Q40:** keep the default archive `max` (`1000·⌈d/10⌉`); Q42 records the
  fraction-of-warmup idea.
- **Nested R-hat threshold:** the correction is approved and done.
  - The limit is `sqrt(1 + mean_k(1/ESS_k) + τ)`, ESS_k from each
    population's own series, `τ = 1/(5·400)`, never above 1.01.
  - It is used in the suite and the release gate, on stderr, and in
    cmdlaplacer's `rhat_nested_limit`.
  - The fixtures' draw counts dropped as far as every verdict stayed
    unchanged at two seeds (C4 report §10).

### Q33 — A checker warning for an unguarded `@warmup` write (extensions A4)
The after-warmup write is a run-time error (E4), because whether a write
runs depends on the kernel's own conditions. The common mistake, though,
is visible in the text: a write to a `@warmup` field that is not inside an
`if` whose condition mentions `is_warmup`. A `Severity::Warning` for that
would catch it in the editor, before a run fails at iteration 1001.
- It can't be an error: `if (n < 100) append(a, q);` may be correct when
  the author knows `n` stops growing in warmup.
- It needs no expression interpretation: "the condition mentions
  `is_warmup`" is a name search.

**Recommendation:** add it as a warning, the first the checker emits
(`Severity::Warning` already exists for this). Not done in A4 because it
is a new diagnostic class and the plan did not ask for it.
**Answer (A4 review):** add it as a warning, not an error (helper
functions may be missed). **Done:** `Checked::warnings`,
`check::check_with_warnings`, `Severity::Warning` in `check_lapkernel`,
`warning:` lines from `laplace sampler check <kernel>`. `if` and `while`
conditions mentioning `is_warmup` guard both their branches.

### Q34 — Chains with different frozen archives (extensions A4)
Single-chain DE-MC-Z freezes each chain's archive at the end of its own
warmup. After warmup the four chains are four *different* fixed kernels,
each exact for the posterior. R-hat still means what it means (do the
chains agree?), and SBC passes, but a chain whose archive came from a poor
warmup mixes worse for the whole run.
- Measured: at 1000 + 10000 draws thinned 1:10 nothing converged on 3
  seeds (R-hat 1.01–1.06). At 2000–5000 warmup and 40000–100000 draws it
  passes on 4 seeds (A4 report §2).
- This is what population mode (Part C) addresses: one archive shared by
  all chains.

**Recommendation:** nothing for A4. Record it as the motivating case for
Part C's shared state.
**Answer (A4 review):** recorded. The C1 design must cover a shared,
population-wide `@warmup` archive next to `others`: every member appends
to it during warmup and reads it after, frozen, so the members after
warmup are one kernel, not N.

### Q32 — What `iteration` counts (extensions A4)
E4 says "`iteration`" and nothing more. A4 made it **this kernel's own
step count**: 1 on its first step, warmup included, 0 in `init { }`. The
kernel keeps it, so no `Kernel` trait change was needed.
- Under `seq(...)` that equals the chain's iteration.
- Under `repeat(k, n)` it grows by n per chain iteration.
- Under `mix(...)` it counts only the steps this kernel was chosen for.

The alternative is the **chain's** iteration, passed down by the runner,
which every kernel of a `.lapsampler` would see alike. That needs the
iteration on `Kernel::step` (11 implementations).

**Recommendation:** keep the kernel's own count. What a kernel does with
`iteration` ("archive every 10th of my steps") is about its own steps;
the chain's iteration under `mix` would make "every 10th" random. Revisit
if a kernel needs the chain's.
**Answer (A4 review):** keep it per kernel. Documented (hover doc, wiki
L3): under `repeat` and `mix` it counts this kernel's own steps.

### Q31 — Dual-averaging gain for a statistic that is not an acceptance rate (extensions A3)
Q23 (b) feeds dual averaging `clamp(ln(stat / target), -1, 1)`. It works:
the energy fixture converges from 0.13× its target to within a factor of
4, and passes SBC. But it is a looser fit than for acceptance targets:
- **Measured** (`ext-phase-a3/energy-adaptation.txt`). `hmc_energy`, target
  5e-4 on the standard normal. The adapted step is 0.25–0.60 over 5 seeds;
  the step that meets the target is about 0.32. The mean error after
  warmup is +0.45 (step about 1.3× too large), median statistic 3.5×
  target. Acceptance-targeted HMC on the same model: adapted step within
  ±5%.
- **Cause** (simulated: `ext-phase-a3/da_sim.py`, Stan's dual averaging on
  synthetic statistics).
  - The clamped log error is nearly a sign under step-to-step noise: a
    squared energy error is roughly chi-square across momentum draws. Its
    noise is about 4× an acceptance error's.
  - Stan's gains (γ = 0.05, t0 = 10) are sized for the latter. After the
    final metric update, the 50-iteration terminal buffer is too short to
    average that noise out:
    - 50 iterations: step ratio 1.29, spread ×1.28 (acceptance: 0.95, ×1.09);
    - 1000 uninterrupted iterations: 1.09.
- **Options:**
  - (a) Keep (b) as is, and document the looser fit. (Done in A3.)
  - (b) Scale the error: `0.25 * clamp(ln(stat / target), -1, 1)`, the
    acceptance error's range. Simulated at 50 iterations: ratio 1.10,
    spread ×1.11. Measured on `hmc_energy` (a temporary change, not
    committed): adapted step 0.34–0.38 for ε* ≈ 0.32, mean error +0.17.
    Acceptance targets are unaffected. Any `stat = ...` kernel's
    adaptation changes, but only kernels written in A3 have one.
  - (c) A longer terminal buffer for statistic targets. 300 iterations:
    ratio 1.12, spread ×1.07. It changes the warmup schedule, which is
    shared with the metric.
- **Recommendation:** (b). It is a one-line change, keeps Stan's
  procedure and schedule, and makes the gain match the error's scale.
**Answer (A3 review):** (b), as an optional `gain = x` argument on
`@adapt(step_size, ...)`. The default is 1 for `"accept"`, so outputs are
byte-identical, and 0.25 for any other statistic. Done in the A3
follow-up. `hmc_energy` at the default now adapts to 0.34–0.38, with a
mean error of +0.17 and a median ratio of 1.4×.

### Q29 — Where `hessian = autodiff` is written (extensions A2)
Q22 settled *what*: finite differences by default, autodiff opt-in under
its own cache key. A2 implemented the opt-in as a command-line flag,
`--hessian finite-diff|autodiff`, on `laplace sample` and
`laplace sampler test` (both suite and `--sbc`). Whether to use autodiff
depends on the *model* (ODE and algebra-solver models cannot build it),
not on the kernel, so the flag sits where the model is chosen.
- (a) Flag only (current).
- (b) Also a `.lapsampler` setting, e.g. `hessian = autodiff;` at sampler
  level. That is new sampler syntax, with editor coverage; it fits beside
  the sampler-level `init { }` that B1 adds.
- (c) A kernel annotation. Rejected: the kernel cannot know the model.

**Recommendation:** (a) now, (b) together with B1's sampler-level syntax,
if a sampler file should pin it.
**Answer (A2 review):**
- (a) now, plus the mode in the CSV header (`# laplace_hessian =
  finite_difference|autodiff`, written for Hessian samplers; done).
- (b) is planned for B1: a sampler-level `hessian = autodiff;` in the
  `.lapsampler`, beside `init { }`, with precedence **CLI > file >
  default**.
  - For that, the CLI flag must stop having a clap default (`Option`), so
    that "not given" can be told from "given as finite-diff".
  - The suite and SBC paths must take the file's value when no flag is
    given.
  - Editor coverage for the new statement.
- A failed autodiff build says the model uses functions without
  forward-mode support and suggests dropping the flag. This is done and
  tested with an `ode_rk45` model, which indeed fails to build.

### Q30 — Reusing the Hessian at the accepted point (extensions A2)
A Hessian kernel that ends in `propose()` does not learn whether its
proposal was accepted, so it cannot keep `H(q')` for the next step. The
SoftAbs reference kernel therefore pays two Hessians per step instead of
one. Hessians are never cached by the runtime: at `dim`² values each, they
are too large for the evaluator's position cache.
- (a) Leave it. A kernel that cares does its own accept test, ends in
  `move()`, and keeps `H` in `state`. That works today, but then
  `@adapt(step_size)` needs E3's `stat()` (Q24).
- (b) A context value `accepted` (int, the previous step's `propose()`
  outcome), readable at the start of the next step.
- (c) Cache the last Hessian in the evaluator, keyed by position like
  gradients (one entry).

**Recommendation:** (c). It is invisible to kernels, its memory is
bounded (one `dim` x `dim` matrix), and it halves the reference kernel's
cost. It needs the cache tests extended to Hessians. Not in A2: no
feature creep.
**Answer (A2 review):** (c), with two entries, the current position and
the last proposal, keyed by the full position like the gradient cache.
Done in the A2 follow-up. The SoftAbs kernel now pays exactly one new
Hessian per step on both paths (tested); `hessian_vector` stays uncached.

### Q22 — E2: finite-difference or autodiff Hessian by default (extensions Phase 0.2)
BridgeStan's default Hessian (finite differences of the autodiff gradient)
was accurate to 1.2e-11. On eight schools (dim 10) it was faster than the
`BRIDGESTAN_AD_HESSIAN=true` build: 17.4 vs 25.9 µs. The autodiff build
cannot compile models with ODE or algebra solvers.
- (a) E2 as written: rebuild with autodiff whenever a sampler uses a Hessian.
- (b) Finite differences by default. `hessian = autodiff` opts in and
  rebuilds under its own cache key.
- (c) (a), falling back to FD when the autodiff build fails.

**Recommendation:** (b).
**Answer (extensions Phase 0 go):** the recommendation.

### Q23 — E3: the error signal for a statistic that is not an acceptance rate
Stan's dual-averaging gains assume `target − stat` is of order 1. For an
energy-variance target of 5e-4 it is not.
- (a) Feed `target − stat` unchanged.
- (b) Feed `clamp(ln(stat / target), −1, 1)`, signed by `increases`; NaN
  or ∞ counts as "step much too large".
- (c) Feed `(stat − target) / target`, clamped.

`target_accept` keeps today's exact path in every option, so existing
output is byte-identical. **Recommendation:** (b).
**Answer (extensions Phase 0 go):** the recommendation. Implemented in A3
(`adapt::stat_error`); see Q31 for how it behaves.

### Q24 — `@adapt(step_size)` on a kernel that ends in `move()`
Today it passes `sampler check`, and warmup drives the step size to 0. A
missing acceptance counts as 0: 1.3e-103 after 300 iterations
(`ext-phase-0/move-adapt-bug.txt`). **Recommendation:** in A3, make it a
check error unless the kernel reports the objective's statistic with
`stat()`. This turns a silently broken file into an error.
**Answer (extensions Phase 0 go):** the recommendation. Implemented in A3:
a check error on the tag unless the step reports `stat("accept", a)`, or
the tag names another statistic the step reports. No existing kernel in
this repository or in laplace-nexus was affected.

### Q25 — A1 built-in names
`cholesky_decompose`, `mdivide_left_tri_low`, `identity_matrix` and
matrix × vector already exist. Eigendecomposition exists as
`eigenvalues_sym` + `eigenvectors_sym`, and `discrete_range_rng` does
what `uniform_int_rng` would. **Recommendation:** add only
`eigendecompose_sym` (Stan's own tuple form), and no `uniform_int_rng`
alias.
**Answer (extensions Phase 0 go):** the recommendation.

### Q26 — "Package-level shared functions"
Section 1 of the extensions plan says they were added. No branch has
them: a `functions {}` block is local to its `.lapkernel` file.
**Recommendation:** treat it as not present. If it is wanted, it is a
separate feature, outside this plan.
**Answer (extensions Phase 0 go):** the recommendation.
**Update (A4 review):** approved as Phase A5 and implemented there
(experimental): a `functions { }` block outside the kernel is shared with
every kernel in the package (the `.lapkernel` files of one directory),
private to it, one function per name.

### Q27 — E5: a failed optimization start, and `optimize` with populations
`starts` equals the number of chains, so a failed L-BFGS run cannot just
be dropped.
- (a) An error naming the start and the reason.
- (b) Redraw the start from the same stream, up to N times, behind an
  `on_failure = restart` option, otherwise (a).

`init { optimize }` together with `population {}` is undefined in the
plan. **Recommendation:** (b), and a check error for the combination in
this round.
**Answer (extensions Phase 0 go):** the recommendation.

### Q2 — How to carry the nuts-rs `refresh_position` patch
**Answer (Phase 3):** vendor nuts-rs with the patch inside the repo, keeping
its MIT license file; no GitHub fork, no contact with upstream. Whether to
upstream it or keep a fork is decided before merge.
**Done:** `laplace-sample/vendor/nuts-rs-0.19.1` (+ `VENDORED.md` and the
patch), wired as `nuts-rs = "=0.19.1"` patched to the vendored copy by the
workspace root's `[patch.crates-io]`, so it is not a workspace member and
fmt/clippy never touch upstream code.

### Q12 — The `mala` Metropolis-ratio regrouping
**Answer:** not reviewed; go with the recommendation unless it affects
Phase 3. It does not (it only changes rounding inside `mala`), so (a): the
regrouping stays. Explained in the Phase 3 report.

### Q13 — `metric` in the context
**Answer:** (a). Context `metric` is the kernel's own `@adapt(metric)` value,
else all ones. In Phase 3 it is per block, sized to the block dimension.

### Q14 — `target_accept` for a `.lapkernel`
**Answer:** (b), required. `@adapt(step_size, target_accept = 0.574)` carries
the author's default; `adapt(k, target_accept = ...)` in a `.lapsampler`
overrides it; a missing one is a check error.
**Done:** the `.lapkernel` checker rejects `@adapt(step_size)` without
`target_accept` (so `laplace sampler check` reports it); the 0.8 fallback is
gone.

### Q6 — CI for `laplace-sample`
**Answer:** CI runs clippy and the fast `laplace-sample` tests on every push;
the `--ignored` statistical tests run on a weekly schedule and on manual
dispatch, with `~/.laplace/bridgestan/` cached.
**Done:** `.github/workflows/sampler.yml` (every push and PR, Ubuntu and
macOS) and `.github/workflows/sampler-statistical.yml` (Mondays 04:17 UTC
and `workflow_dispatch`; cache key `bridgestan-<version>-<os>`, guarded by a
unit test against the pinned version). `ci.yml` is unchanged.

### Q7 — Robbins–Monro finish and HMC path-length jitter
**Answer:** HMC jitter accepted. Robbins–Monro was to be kept only if its ESS
per gradient was at least dual averaging's for mala and hmc on both
reference targets.
**Outcome: reverted.** Over 5 seeds, RM won on three pairs and lost on hmc /
standard normal (0.0274 vs 0.0311 ESS per gradient, about 2.6 standard errors).
All of rwm, mala and hmc use Stan's dual averaging again, and the 1.5 check
is widened to +-0.15 (MALA now settles at 0.718 on the test seed). Numbers
are in the Phase 1 report, "Follow-up".

### Q8 — The non-NUTS note in cmdlaplacer
**Answer:** build the message from the data: name only the NUTS columns that
are all-NaN, and always mention tree depth when its column is NaN.
**Done:** `laplace_sample()` reads the sampler diagnostics after the fit,
runs cmdstanr's divergence / tree-depth / E-BFMI checks only for columns
with values, and names the all-NaN ones (mala: all four; hmc: tree depth
only).

### Q9 — Which C++ compiler builds the model
**Answer:** `CXX` or `LAPLACE_CXX` from the environment, then the `CXX` from
the detected CmdStan's `make/local`, then the system default; print the
compiler used; document it.
**Done:** `laplace-sample/src/compiler.rs`. `LAPLACE_CXX` is checked before
`CXX`, since it is the laplace-specific setting. CmdStan is `CMDSTAN`, else the
newest `~/.cmdstan/cmdstan-<version>`. The choice is printed as
`Compiler: ...` on every run and is part of the cache key. Documented in
`laplace-sample/README.md`.

### Q10 — Distributing `laplace-sample`
**Answer:** deferred to Phase 5 (release assets). **Phase 5 go:** prepare
the release workflow for laplace-sample binaries; do not run or publish it.

### Q1 — Where the `laplace-sample` crate lives (Phase 1.1)
**Answer: (a).** The `laplace` repo becomes a Cargo workspace with members `.`
and `laplace-sample`. `laplace_kernels.md` "Locations" is corrected:
compiler and sampler work go in `laplace`, and `laplace_tools` holds the LSP and VS Code
extension and is not touched by this plan.

### Q3 — CSV provenance key format (Phase 1.7, 4.2)
**Answer: (a).** Write one line per block, plus one line for the sampler:
```
# laplace_kernel_<label> = <name> <version> <hash>
# laplace_sampler = <name> (sha256: …)
```

### Q4 — NUTS columns for kernels that are not NUTS (Phase 1.7)
**Answer: (a), extended.** Write `NaN` in *every* NUTS column that does not
apply (`energy__`, `treedepth__`, `n_leapfrog__`, `divergent__`), because 0
would falsely say "checked, none found". If NaN breaks `$summary()`,
`$draws()` or `$diagnostic_summary()`, use 0 only for the columns that break, and list them in the report.

**Verified after review** (`spikes/sampler-phase0/R/csv_probe3.R`,
`results/csv_probe3.log`): NaN in all four columns, together and one at a
time. `as_cmdstan_fit()`, `$summary()`, `$draws()`, `$diagnostic_summary()`
and `$sampler_diagnostics()` all run, so **no column needs 0**. What the
user sees:
- `num_divergent` = NaN (honest);
- `ebfmi` = NA, with the warning "E-BFMI not computed because 'energy__' contains NAs" (honest);
- `num_max_treedepth` = 0 even when `treedepth__` is all NaN (see Q5).

### Q5 — `num_max_treedepth` reads 0 for non-NUTS runs
cmdstanr drops NAs when it counts tree-depth hits, so an all-NaN
`treedepth__` still reports `num_max_treedepth = 0`. That falsely says "checked, none found",
and the CSV cannot change it.

**Answer:** handle it in cmdlaplacer (step 1.9). When the sampler is not NUTS,
`laplace_sample()` shows one `message()` (not `warning()`) after the fit:
"Tree depth and divergence diagnostics don't apply to <sampler>; see n_grad__
and accept_stat__ instead." A testthat test covers it.

### Q15 — Hybrids against plain NUTS
**Answer (Phase 4 go):** report only, no warning threshold. Report the
ratio to plain NUTS, and ESS per second alongside ESS per gradient.
Density-only and gradient evaluations are counted apart (`n_logp__`).

### Q16 — Unsuffixed CSV columns for a single whole-model block
**Answer (Phase 4 go):** general: any single block covering the whole model
writes the unsuffixed columns.

### Q17 — Compiler version for kernel packages
**Answer (Phase 5 go):** kernel packages ship in 0.3.0, after Phase 5 and
the editor-support update. The branch stays at 0.3.0. Custom samplers are
labelled "experimental" in all 0.3.0 docs. Nothing is tagged or released.

### Q18 — `laplace new kernel` package naming
**Answer:** yes, `--package <name>`; the default is the kernel's name.

### Q19 — Interpreter overhead on cheap densities
**Answer:** agreed, no interpreter optimization before v1. The docs state
the measured overhead and when to write a Rust `Kernel` instead.

### Q21 — Barker's adaptation lands below its target
**Answer (Phase 5 review):** run SBC on langevin::barker; if it passes, the
suite failures are slow mixing: tune its test file and document the
adaptation. **Done:** SBC passes (200 replicates, same settings as MALA's;
`phase-5/sbc-barker.txt`). With `tests/barker.test.toml` at 10000 draws
(100000 on the correlated Gaussian) barker passes the must-pass tier and
its release gate (`phase-5/release-gate-tuned.txt`); the kernel and the
test file document that acceptance settles at 0.25-0.37, below 0.4.

### Q20 — `laplace-sample`'s version and distribution
**Answer (Phase 5 review):** laplace-sample takes the compiler's version
(0.3.0) and moves in lockstep; `laplace` warns on a mismatch when it hands
a command over. **Done:** both packages inherit `[workspace.package]
version` from the root Cargo.toml. Before forwarding (and in the release
gate) `laplace` runs `laplace-sample --version` and, if it is not its own
version, warns with both versions and the install command (tested: match,
mismatch, no answer). Built-in kernels' provenance now reads
`<kernel> 0.3.0`. Installer and `self-update` support stays a later
decision.
