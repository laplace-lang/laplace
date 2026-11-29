# Population mode: design (Phase C1)

*Status: design for review. **No feature code exists.** Nothing here is
implemented before approval (plan, STOP C1).*

## Contents

1. What population mode is
2. Syntax and check rules (E7, E9, E11)
3. The runner: split-half lockstep (E8)
4. Random streams, and why output does not depend on the thread count
5. Adaptation: shared and per member (E9)
6. The shared `@warmup` archive (Q34)
7. Output and diagnostics (E10), and how cmdlaplacer presents K × N members
8. Memory and performance, N = 32–128
9. Interaction with existing features
10. Test plan
11. Decisions for review

Facts about today's code come from the Phase 0 survey
(`ext-phase-0-report.md`, "Chain runner") and were re-checked for this
document:
- **Threads:** `sample.rs` runs one thread per chain from start to finish,
  through `std::thread::scope` and an atomic work index.
- **Kernels are `!Send`.** nuts-rs chains are, so a kernel tree is built
  inside its thread.
- **Random streams:** `chain_rng(seed, chain_id)` is ChaCha8 seeded with
  `seed` on stream `chain_id`. `gq_seed` is a separate SplitMix64 seed.
- **Adaptation:** `Adapt` wraps one kernel instance and owns its
  `Adapter`.
- **`@warmup` state** is per chain. It is written during warmup and
  frozen after it, and the runtime refuses a write after warmup.
- **CSVs:** one per chain, `<model>-<chain>.csv`, with `# id = <chain>`.

---

## 1. What population mode is

A **population** is N members that sample the same posterior side by
side. A member's kernel may read the other members' current positions.
Ensemble moves need that:
- differential evolution, DE-MC (ter Braak 2006);
- the affine-invariant stretch move (Goodman and Weare 2010);
- DREAM and DREAM(ZS) (Vrugt et al.).

They are gradient-free and adapt to the posterior's scale and correlation
through the ensemble itself. That makes them the natural tool for ODE and
simulator models, where gradients are expensive or unavailable.

The target of a population is the product posterior
`π(x_1) π(x_2) … π(x_N)`. Every member's saved draws are draws from π.

`--chains K` runs **K independent populations** (E10). Convergence is
judged across populations, never across the members of one population:
those members interact, so they are not independent chains.

---

## 2. Syntax and check rules

### 2.1 Kernels (E7)

```stan
kernel demc uses population {
  tuning {
    real<lower=0> scale = 1 @adapt(step_size, target_accept = 0.25);
  }
  step {
    // Two different members of the other half, uniformly.
    int r1 = discrete_range_rng(1, n_others);
    int r2 = discrete_range_rng(1, n_others - 1);
    if (r2 >= r1) r2 += 1;
    real gamma = scale * 2.38 / sqrt(2 * dim);
    propose(q + gamma * (col(others, r1) - col(others, r2)) + 1e-4 * std_normal_rng(dim), 0);
  }
}
```

**`uses population`** goes after the kernel name. It is a new grammar
production, `kernel ident (kw_uses kw_population)? {`. Only such a kernel
sees the extra read-only context:

| Name | Type | Value |
| --- | --- | --- |
| `others` | `matrix[dim, n_others]` | the other half's current positions **for this block**, one column per member, in member order |
| `others_lp` | `vector[n_others]` | their current `lp__` (the full model's, Jacobian included) |
| `n_others` | `int` | the other half's size |
| `archive` | `matrix[dim, n_archive]` | the population's `@warmup` archive for this block (§6); `n_archive = 0` without one |
| `n_archive` | `int` | the archive's size |
| `member` | `int` | this member's index in its population, 1..N (for kernels that need to tell themselves apart; read-only) |

`dim` is the block's dimension, as today.

**Check rules for a `.lapkernel`:**
- Any of the names above in a kernel without `uses population` is a check
  error:
  `` `others` is only defined in a kernel that `uses population` (kernel demc uses population { ... }) ``.
  This replaces today's "unknown name" for these six names only.
- They are read-only, like `q` and `lp`. Writing one is the existing
  read-only error.
- `others` is a value, not a function. Indexing it, `col`, `cols` and
  every matrix built-in work unchanged. Nothing new is needed in the
  interpreter's type system: `matrix[dim, n]` already exists (E1).
- A `uses population` kernel may still use `@warmup` state and every other
  feature. Its `@warmup` state stays **per member** (§6 explains the
  difference from the archive).
- In a `uses population` kernel, a `state` field, tuning value or local
  named like one of the six context names is a check error at the
  declaration. A4's DE-MC-Z fixture names its own `@warmup` field
  `archive`. It is not a population kernel, so it keeps working.

### 2.2 Samplers (E9)

```stan
sampler ensemble {
  kernel {
    block(theta) : adapt(./demc.lapkernel)
    rest         : nuts()
  }
  population {
    size = 32;
    adapt = shared;           // shared (default) | per_member
    archive { every = 10; max = 5000; }   // optional, §6
  }
}
```

`population { }` is a new section, the seventh after library, kernel,
warmup, draws, init and the `hessian` statement.

**Check rules for a `.lapsampler`:**

| Rule | Kind | Where |
| --- | --- | --- |
| A `uses population` kernel on any kernel line, with no `population { }` section | error, at the kernel | checker |
| `population { }` with no `uses population` kernel | error, at the section ("nothing reads the population; remove it, or use `--chains`") | checker |
| `size` missing, not a whole number, or a half with fewer than 3 members (`size < 6`) | error, at the value (E11) | checker |
| `size` odd | allowed; the halves are `ceil(N/2)` and `floor(N/2)` | — |
| `size < 2 × dim` for a population block | **warning** (E11) | `laplace sampler check --model`, and `sample` (needs the block's dimension, so not the model-free editor check) |
| `adapt` other than `shared` / `per_member` | error, at the word | checker |
| `archive { }` with no population kernel that reads `archive` | warning: an archive nobody reads still costs memory | checker (the kernel's use of `archive` is known statically) |
| `archive.every`, `archive.max` | whole numbers ≥ 1; `max ≥ 2` | checker |
| `init { optimize(...) }` together with `population { }` | error (Q27's answer: undefined this round) | checker |
| `--chains K` | K populations of `size` members each | runtime |
| `--parallel-chains T` | the worker thread count, for populations too (§3.2) | runtime |

**Editor coverage** follows the existing pattern:
- `sampler_sections()` gains `population`.
- A new `population_settings()` lists `size`, `adapt` (`shared`,
  `per_member`) and `archive` (`every`, `max`), with hover docs.
- `builtins()` gains the six context names, each with `needs_population`,
  so completion offers them only inside a `uses population` kernel.
- `kernel_index` marks population kernels, so completion in a
  `.lapsampler` can say so.
- Errors are reported at the offending token, as everywhere else.

---

## 3. The runner: split-half lockstep (E8)

### 3.1 One iteration

A sampler's kernel lines run in order within an iteration (today's `seq`).
With a population, the iteration is **member-parallel** inside each step,
and **barriers** separate the steps that read other members' state.

For one iteration of a population of N members, halves A (members
1..⌈N/2⌉) and B (the rest):

```
for each kernel line, in sampler order:
  ordinary block (no `uses population`):
      every member updates the block on its own position, in parallel
      -- no barrier between consecutive ordinary blocks
  population block:
      BARRIER      (positions of every member are final for this point)
      snapshot S_B = B's positions and lp           (read-only for A)
      every member of A updates the block, reading `others` = S_B, in parallel
      BARRIER
      snapshot S_A = A's new positions and lp       (read-only for B)
      every member of B updates the block, reading `others` = S_A, in parallel
      BARRIER
end of iteration:
  BARRIER, then the coordinator (one thread, fixed order):
    - shared adaptation: pool the iteration's statistics in member order (§5)
    - archive: append members' positions in member order, during warmup (§6)
    - publish the new tuning and archive for the next iteration
  each member writes its CSV row (draws only) and runs its generated quantities
```

- **Ordinary blocks need no barrier** among themselves. A member's ordinary
  update reads only its own position. A population block that follows must
  see every member's finished position, hence the barrier before it.
- **A population block reads only the other half's positions for its own
  block, and their `lp`.** The snapshot copies the block's coordinates
  (`dim × n_others`) and `lp` (`n_others`), nothing else.
- **The end-of-iteration barrier exists only when needed:** shared
  adaptation during warmup, or an archive during warmup. After warmup,
  with neither, an iteration ends at the last population block's barrier.
  CSV writing and generated quantities overlap with the next iteration's
  ordinary blocks.
- **Why split-half is exact.** For any fixed `others`, a member's kernel
  leaves π invariant: DE-MC's proposal is a symmetric random walk, and the
  stretch move's has the `z^(d-1)` correction. Holding B fixed while A
  updates therefore leaves `π(A) π(B)` invariant, and so does the
  symmetric half-step. The composition of the two leaves the product
  invariant. This is the standard ensemble argument (Goodman and Weare
  2010, §3; emcee's "red-blue" moves). Reading a member of one's own half
  mid-update would break it, so `others` never contains the own half.

### 3.2 Threads, pinning, and the pool

- **Members never move between threads.** Kernels are `!Send`, so each
  member's kernel tree, `Evaluator` and generated-quantities RNG are built
  inside the thread that will run it, and stay there for the whole run.
- **The partition is static, round-robin over the global member index**
  `g = (k − 1)·N + j` (population k, member j): thread `g mod T`.
  Round-robin rather than contiguous ranges puts members of both halves,
  and of every population, on every thread. Each half's work therefore
  spreads across all T threads.
- **One BridgeStan `Model` per thread,** shared by that thread's members
  in turn. Model evaluation is a pure function of the position, so which
  members share a `Model` cannot change any number. Per-member models
  would cost N copies of the data (§8). Each member keeps its own
  `Evaluator`, whose gradient cache is position-keyed and per member.
- **All K populations run in one lockstep** on the same T threads, with
  shared barriers. Members of different populations never read each
  other, so a shared barrier only costs waiting. The alternative,
  populations on disjoint thread groups, needs T to be a multiple of K
  and idles threads when K does not divide them.
- **The pool** is `std::thread::scope` with T workers and one
  `std::sync::Barrier` of size T, reused for every barrier. The
  coordinator is worker 0 after the end-of-iteration barrier, followed by
  a second barrier wait so that no worker reads the new tuning early.
  There is no async runtime and no work stealing, which `!Send` rules out
  anyway.
- **Snapshots** are two `Vec<f64>` buffers per population block, written
  only by their owning members between barriers and read only after the
  next barrier. No locks are taken inside a half. The barrier gives the
  happens-before, and the buffers are `UnsafeCell`-free: each member
  writes its own disjoint slice through a pre-split `&mut [f64]` borrowed
  for the half.

### 3.3 Where the slowest member blocks progress

Every barrier waits for the slowest member of the step before it.
- **Population blocks of a gradient-free kernel** cost one density
  evaluation per member, with almost no variance. The waiting is
  negligible.
- **An ordinary NUTS block next to a population block** (C3's mixed
  sampler) is the bad case. NUTS's cost per iteration varies by up to
  2^10 gradients between members, and the barrier before the population
  block makes every thread wait for the deepest tree in the population.
  Measured per iteration, the expected cost is the **maximum** over
  threads of the sum of its members' tree sizes, not the mean.
  - **What C2 records:** `laplace_population_wait` in the CSV footer, the
    seconds each thread spent waiting at barriers, so the cost is visible.
  - **Mitigation, not proposed for C2:** nothing short of desynchronising
    the ordinary block helps. One such option is letting ordinary blocks
    run k iterations between population updates. That changes the
    sampler's definition and is a later decision.
- **K × N > T** is the normal case: with 32 members and 8 threads, each
  thread runs 2 members per half sequentially. That load-balances better
  than one member per thread, because the variance of a sum is smaller
  relative to its mean.

---

## 4. Random streams, and output independent of the thread count

### 4.1 Streams

Every member gets its own ChaCha8 stream, keyed by (population, member):

```
member_rng(seed, k, j) = ChaCha8(seed), stream = 2^63 | (k << 32) | j
gq_seed(seed, member stream id)           (as today, on the new id)
```

- **Ordinary runs keep today's streams bit for bit.** Their stream ids are
  the chain ids 1..K, below 2^63, which no member id can equal. The 16
  reference CSVs stay byte-identical.
- **A member's stream is consumed only by that member's kernel**
  (initialisation first, as `initial_state` does today).
- **Population-level randomness gets its own stream:**
  `2^63 | (k << 32) | 0` (member index 0 is never a member). Today that
  means nothing, since the halves are fixed (§11, decision 2), but C2
  reserves it.

### 4.2 Proof sketch: the output does not depend on the thread count

Claim: for a given seed, sampler, data and K, N, every CSV byte is the
same for any thread count T ≥ 1.

Define the run's state after step s (one half-update, an ordinary sweep,
or an end-of-iteration coordinator step) as:
- every member's position, `lp`, kernel state, `Evaluator` cache and
  random-stream position;
- the shared tuning;
- the archive.

The claim follows by induction over steps.
1. **Base.** Each member's initial state is a function of `(seed, k, j)`
   only: its init is drawn from its own stream, or optimized from it
   (`init { optimize }` is excluded, Q27). The archive starts as a
   function of the members' initial positions in member order (§6). T
   does not appear.
2. **A half-update** of member m is a function of four things:
   - m's state;
   - the snapshot of the other half;
   - the shared tuning;
   - the archive.
   All four are fixed at the barrier that starts the step. They do not
   depend on which thread runs m, or on when within the step it runs:
   - m reads nothing written in the same step, since snapshots are
     double-buffered and the archive is only appended by the coordinator;
   - m writes only its own slots.
   So the state after the step is a function of the state before it.
3. **An ordinary sweep** is the same argument without the snapshot.
4. **The coordinator step** is single-threaded. It combines members'
   statistics and positions **in member order**: Welford updates and
   dual-averaging means are computed as sequential sums over j = 1..N,
   never as a tree reduction over threads. Floating-point results are
   therefore identical for every T.
5. **Output.** Each member writes only its own CSV, from its own state.
   The order of lines within a file is the iteration order. Files never
   interleave, so wall-clock order between files is irrelevant. Timing
   lines (`Elapsed`, `laplace_population_wait`) differ by nature. They
   are footer comments and excluded from the comparison, exactly as the
   16-CSV check excludes them today.

What would break it:
- a reduction in thread order;
- a member reading its own half;
- a shared RNG;
- a `HashMap` iteration in pooled code.

The determinism test (§10) runs T ∈ {1, 3, 8} and compares bytes.

---

## 5. Adaptation: shared and per member (E9)

**`adapt = per_member`** is today's adaptation, once per member. Each
member's `Adapt` owns its `Adapter`: its own dual averaging, Welford
windows and (E6) trajectory-length stage. Nothing is pooled and no
end-of-iteration barrier is needed for it. A population kernel that never
reads `others`, run with `per_member`, reproduces the ordinary kernel's
draws exactly. That is C2's reduction check.

**`adapt = shared`** (the default) gives one tuning per block for the
whole population. During warmup the coordinator, at the end-of-iteration
barrier, pools:

| What | Pooled how | Effect |
| --- | --- | --- |
| step size (dual averaging) | one update per iteration with the **mean** of the members' errors (accept-rate error, or A3's clamped log error) | the same DA trajectory as one chain with N× less noise in each error |
| metric (Welford, diagonal or dense) | every member's position is added in member order, in the slow windows | N times the draws per window, same Stan schedule |
| trajectory length (E6) | the length stage's per-coordinate `n / ESS` is averaged over members, then over coordinates | BlackJAX's rule over the population |
| `stat()`-driven objectives (A3) | as the step size: the mean error | — |

- **When.** Every warmup iteration, after the last block. The new tuning
  is published before the next iteration starts, so every member uses the
  same tuning at every iteration, and the population after warmup is one
  kernel (same tuning), not N.
- **Stan's schedule is unchanged** (window ends, DA restarts at window
  ends). The windows could be shortened by N, since N× the draws arrive
  per iteration, but that would change the schedule's meaning between
  population and ordinary runs. **Not proposed** (§11, decision 4).
- **Per block.** Each `adapt(...)` kernel line has its own shared adapter.
  An ordinary block under a population is pooled too: all members run the
  same ordinary kernel, and pooling its tuning is just as valid.
- **Implementation shape for C2.** A `SharedAdapter` per kernel line lives
  outside the members.
  - Each member's `Adapt` is built in a "reporting" mode: it records its
    iteration's statistics (error, position) into a per-member slot
    instead of updating its own `Adapter`.
  - The coordinator drains the slots in member order and calls the
    existing `Adapter` code once.
  - The members then read the published `Tuning` through `set_tuning`.
  - The existing `Adapter` is reused unchanged, so no second DA or
    Welford implementation can drift from it.

---

## 6. The shared `@warmup` archive (Q34)

### 6.1 Why

A4's single-chain DE-MC-Z freezes **each chain's own** archive at the end
of its warmup. After warmup the four chains are four different fixed
kernels:
- each is exact;
- one whose archive came from a poor warmup mixes worse for the whole
  run;
- it needed random-walk-sized budgets: warmup 2000–5000 and 40,000–100,000
  draws to pass, while at 1000 + 10,000 nothing converged on 3 seeds (A4
  report §2).

DREAM(ZS) keeps **one** archive Z for all chains. Every chain appends to
it, and every chain proposes from differences of its entries. The archive
then covers the posterior far sooner (N chains feed it), and all chains
share one proposal distribution.

### 6.2 Semantics

```stan
population {
  size = 16;
  archive { every = 10; max = 5000; }
}
```

- **The runtime owns it, not the kernel.** One archive per population
  block, per population. The kernel reads it as the context `archive`
  (`matrix[dim, n_archive]`) and `n_archive`, read-only. No kernel ever
  writes it.
- **Start.** The members' initial positions for the block, in member
  order: N columns. With N ≥ 6 there are always two different entries to
  difference.
- **Growth.** During warmup, at every `every`-th end-of-iteration barrier,
  the coordinator appends each member's current block position in member
  order. Appends happen only at the barrier, so within an iteration every
  member reads the same archive.
- **Cap.** When `n_archive` would exceed `max`, the oldest entries are
  dropped (a FIFO window over the most recent entries). This matches A4's
  `window`, and the early, unconverged entries leave first.
- **Frozen after warmup.** At `end_warmup` the archive stops growing and
  stays fixed for every draw. After warmup every member proposes from the
  same fixed archive, with the same tuning, so the population is **one**
  fixed kernel, symmetric and exact: Q34's requirement.
  - *Not* DREAM(ZS)'s "keep appending while sampling". That is adaptive
    MCMC, whose exactness needs diminishing-adaptation arguments. Frozen
    is exact by construction, which is laplace's rule since A4.
- **Determinism.** Every append is made by the coordinator, in member
  order, at a barrier (§4.2, step 4).

### 6.3 Why not a `@shared` kernel field

The alternative is a kernel-declared field,
`array[] vector[dim] archive @warmup @shared;`, appended by each member's
own `append(...)`.
- **Concurrent appends.** Members of a half would append concurrently,
  so the runtime would have to buffer and merge them in member order at
  the barrier, and define what a member sees of its own half's appends
  mid-step.
- **Contradicts `@warmup`.** `@warmup` state is per member today. A
  shared variant blurs the rule that a kernel's state is its own.
- **No benefit for any known algorithm.** Every one stores the current
  positions, which the runtime already has.

**Recommendation: the runtime-owned archive (§6.2).** If a kernel ever
needs to store something other than positions, a `@shared` field can be
added later, reusing the barrier-merge machinery.

### 6.4 Combining `others` and `archive`

A DE-MC-Z kernel uses the archive. DREAM-style kernels mix both: a
snooker update from current positions, and difference jumps from the
archive. Both are exact for any fixed `others` and fixed archive, so a
kernel may read both in one step.

---

## 7. Output and diagnostics (E10)

### 7.1 Files and headers

- **One CSV per member:** `<model>-<k>-<j>.csv` (population k, member j),
  for example `ex7-2-13.csv`. Ordinary runs keep `<model>-<chain>.csv`.
- **`# id = g`,** the global member index `(k − 1)·N + j`, so that
  cmdstanr can read all K × N files as distinct chains.
- **New header lines** (after the kernel lines, only in population runs):
  ```
  # laplace_population = 2 (of K = 4)
  # laplace_member = 13 (of N = 32; half A = 1..16)
  # laplace_population_adapt = shared
  # laplace_population_archive = every 10, max 5000          (only with one)
  # laplace_ensemble = population (members of a population interact: R-hat across members is not meaningful; compare populations)
  ```
  The `laplace_ensemble` line is the one B1 introduced. cmdlaplacer's
  `ensemble_note()` already gives a generic message for a kind other than
  `optimize`, and C2 adds a specific one.
- **Footer:** `laplace_population_wait` (§3.3) next to the elapsed times.

### 7.2 R-hat and ESS across populations

The members of one population are not independent chains. They interact
through `others`, the shared tuning and the archive. The diagnostics treat
**populations** as the independent units:

- **R-hat: nested R-hat** (Margossian et al. 2024, "Nested R-hat: assessing
  the convergence of MCMC when running many short chains").
  - It is defined for K *superchains* of N *subchains*: the between-variance
    is that of the superchain means, and the within-variance pools
    everything inside a superchain.
  - A population is a superchain, and its members are the subchains.
  - It needs K ≥ 2, so `laplace-sample` warns when a population run has
    `--chains 1`.
  - Rank-normalized, as `diagnostics::rhat` is today.
- **ESS: from the population's mean autocorrelation** (Goodman and
  Weare's integrated autocorrelation time, as emcee estimates it).
  - For each population, the members' autocorrelation functions are
    averaged, and τ is integrated with Geyer's initial monotone sequence
    (as `ess_of_split`).
  - ESS = K · N · T / τ̄.
  - Summing per-member ESS would overstate it when members are
    correlated, which they are early in a run.
- **`laplace sampler test`** (C3) reports these two numbers for population
  kernels, in place of ordinary R-hat and ESS, and says so in its table
  header.

### 7.3 How cmdlaplacer presents K × N members

| Option | What `laplace_sample()` returns | Problems |
| --- | --- | --- |
| 1. K × N chains, as is | a `CmdStanMCMC` with K·N chains | `$summary()`'s R-hat and ESS treat members as independent chains, which they are not: misleading by default |
| 2. K merged chains | K CSVs written by interleaving each population's members | interleaving makes consecutive draws come from different members, so autocorrelation, and hence ESS, is badly overstated; writing CSVs cmdstanr did not get from a sampler is fragile |
| 3. K chains of per-iteration population means | K CSVs of means | loses the posterior's spread; only usable for means |
| **4. K × N chains, plus a population summary** | the `CmdStanMCMC` of option 1 (so `$draws()`, `$draws(format = "df")` with `.chain` = member, and every cmdstanr helper keep working), **plus** a `population` attribute (K, N, the member → population map) and `laplace_population_summary(fit)`, which computes nested R-hat and the population ESS (§7.2) for every variable; `laplace_sample()` messages that `$summary()`'s R-hat and ESS are not the population's and points to it | `$summary()` itself stays misleading if someone ignores the message |

**Recommendation: option 4.**
- It never rewrites the sampler's output. The CSVs on disk are exactly
  what `laplace-sample` wrote.
- Everything cmdstanr does keeps working. The one thing that would be
  wrong, cross-member R-hat and ESS, gets a correct replacement and a
  message.
- `$summary()`'s columns cannot be overridden without subclassing
  `CmdStanMCMC`, which would tie cmdlaplacer to cmdstanr's R6 internals.
- If `posterior` gains (or already has, to check at C2) a nested-R-hat
  function, `laplace_population_summary()` uses it. Otherwise it carries a
  20-line implementation tested against `laplace-sample`'s.

---

## 8. Memory and performance, N = 32–128

Per member, for a block of dimension d and a model with P unconstrained
parameters:

| Item | Size | N = 128, P = d = 100 |
| --- | --- | --- |
| position, gradient, `Evaluator` cache | ~4 P × 8 B | 0.4 MB |
| kernel state (`state { }`, `@warmup`) | kernel-defined | — |
| CSV writer buffer | 8 KB | 1 MB |
| snapshot (per population block, both halves) | N · (d + 1) × 8 B per population | 0.1 MB |
| BridgeStan `Model` | data size + Stan's model object, **per thread**, not per member | T copies |
| shared adapter (dense metric) | d² × 8 B per block | 80 KB |
| archive | `min(max, N + N · warmup / every)` · d × 8 B per population | `max = 5000`: 4 MB |

- **The archive is the only item that can grow large.** Without `max`,
  N = 128, warmup 2000, `every = 1` and d = 100 would be 205 MB per
  population. Hence `max`, and a default when it is omitted:
  `max = 1000 · ⌈d / 10⌉`, which is 10,000 at d = 100. The checker warns
  when `N · warmup / every` exceeds it ("the archive keeps only the last
  ..."). The default is to confirm at review.
- **Data copies.** A model with large data, for example 100 MB of
  observations, costs T copies, not N. That is the reason for per-thread
  models (§3.2).

**Time per iteration:**
`max over threads of the members' work + B · barrier_cost`, where B is
2 per population block, 1 before it when an ordinary block precedes, and 1
at the end of a warmup iteration.
- A `std::sync::Barrier` round costs about 5–20 µs for 8 threads on this
  machine's class of CPU. C2 measures it; it is a futex wake per waiter.
- **The overhead matters for cheap densities.** A 10-d Gaussian costs
  about 1 µs per density. With N = 128 and T = 8, a half is 64 members /
  8 threads × 1 µs = 8 µs of work against 10–20 µs of barrier, so
  population mode is barrier-bound there. Single-chain kernels stay the
  right tool for cheap densities.
- **Where it pays.** For an ODE model at 1–10 ms per density, the barrier
  is under 1%, and that is what population mode is for (plan C3, docs).
- **The gradient cache** is per member and keyed by position, so it
  behaves as today. Population blocks of gradient-free kernels make only
  density calls (`n_logp__`).

---

## 9. Interaction with existing features

| Feature | With a population |
| --- | --- |
| `init { optimize }` (E5) | check error this round (Q27). Optimizing N members per population is possible later (each from its own stream) |
| `metric = hessian` (B1) | follows from the above: not available |
| `@warmup` state (A4) | per member, unchanged; the archive (§6) is the shared alternative |
| Shared functions (A5) | unchanged |
| `stat()` and adaptation targets (A3) | pooled as the step size (§5) |
| Dense metric (E1) | pooled Welford covariance; `others` gives the kernel the ensemble directly too |
| Hessian functions (E2) | available in population kernels; no interaction |
| Trajectory length (E6) | pooled (§5) |
| `--init` | one JSON per member is not supported: a radius or one JSON for every member (members then differ only by their streams after the first step; a warning, since identical starts make early DE differences zero) |
| `laplace sampler test` | C3: the population size comes from the test config (`[population] size = …`) |
| SBC | C3: each replicate is one population, and the rank statistic uses the population's thinned draws pooled over members, with thinning by τ̄ |

---

## 10. Test plan

Grouped by phase. Every C2/C3 commit keeps the 16 ordinary reference CSVs
byte-identical.

**C2: syntax and checks** (unit tests and editor tests, one per rule in
§2):
- `uses population` parses.
- The six context names are errors outside such a kernel, at the name.
- `population { }` settings: `size`, `adapt` and `archive`, and their
  errors at the value.
- The E11 limits: `size < 6` is an error; `size < 2 × dim` is a warning
  with `--model`.
- A population kernel without `population { }`, and the reverse.
- `init { optimize }` with `population { }`.
- The editor lists and hovers the new names.

**C2: runner** (the plan's checks, and more):
1. **Determinism:** a DE-MC population, K = 2, N = 8, with an ordinary
   block too, run with T ∈ {1, 3, 8}. The CSVs are byte-identical apart
   from the timing footers.
2. **Reduction:** a `uses population` kernel that never reads `others`,
   run with `adapt = per_member`, gives exactly the ordinary kernel's
   draws for each member. This compares against an ordinary run on
   stream `member_rng(seed, k, j)`, through a test hook that sets the
   stream id.
3. **Split-half correctness:** an instrumented kernel that records
   `others` for each step. A's `others` equals B's positions at the start
   of the iteration, and B's equals A's new positions. A member never
   sees its own half.
4. **Shared adaptation:**
   - the pooled Welford equals a Welford over the members' positions
     concatenated in member order;
   - the pooled dual averaging equals one DA fed the members' mean error;
   - after warmup every member has bit-identical tuning.
5. **Archive:**
   - it starts as the initial positions;
   - appends happen every `every` iterations, in member order;
   - `max` drops the oldest;
   - it is frozen after warmup (`n_archive` constant over draws);
   - it is identical for T ∈ {1, 8}.
6. **Output:**
   - file names and `id` follow §7.1;
   - the header lines are present only in population runs;
   - nested R-hat equals a reference implementation on fixed arrays
     (generated with R, as the BlackJAX ESS fixture was);
   - the population ESS on AR(1) members with a known τ.
7. **cmdlaplacer:**
   - `laplace_population_summary()` on a recorded K × N run;
   - the `population` attribute;
   - the message.

**C3: kernels and hardening:**
1. **DE-MC (ter Braak 2006) and the stretch move (Goodman and Weare
   2010)** as fixtures:
   - the must-pass suite and SBC (200 replicates);
   - ESS/s against NUTS on the reference targets (report only).
2. **DE-MC-Z with the shared archive, against A4's single-chain one:**
   - same targets, at A4's failing budget (1000 + 10,000) and at its
     passing budget;
   - report the budget at which each passes. This is Q34's motivating
     case.
3. **A mixed sampler:**
   - DE-MC on one block, NUTS on the other;
   - eight schools against the reference;
   - report `laplace_population_wait` (§3.3).
4. **`laplace sampler test`** with `[population] size` in the test
   config.
5. **Benchmark, report only: axon README example 7** (regression, fixed
   scale, 33 parameters). In the A5 survey NUTS mixed the fitted function
   worst there (bulk ESS 66 on `f[98]`, R-hat 1.05, 4 divergences), which
   *looks like* chains in different function-space modes (A5 report §8,
   not yet confirmed). Confirming or refuting that is the benchmark's
   first job.
   - Compare NUTS (4 chains) with a population kernel: DE-MC, and DE-MC-Z
     with the shared archive. K = 4. N must be at least 2 × 33 = 66 (E11);
     N = 72 gives halves of 36, a multiple of 8 threads.
   - Measures:
     - held-out log predictive density;
     - wall time;
     - nested R-hat and population ESS on identifiable quantities (lp__,
       sigma, the fitted values f);
     - how many NUTS chains, and how many members per population, sit in
       each mode (clustered by f).
   - Counts are fixed before the runs. Nothing is tuned on the model.
6. **Docs:** a population-mode section in the README and the wiki.

---

## 11. Decisions for review

1. **The runtime owns the archive** (§6.3): a context `archive`, filled
   at barriers and frozen after warmup, rather than a `@shared` kernel
   field.
2. **Fixed halves** (A = 1..⌈N/2⌉), exactly as E8 says. emcee
   re-randomizes the split each iteration by default, which is cheap and
   deterministic with the population stream (§4.1). It could become
   `population { split = random; }` later, but it is not in C2.
3. **Static round-robin pinning, one `Model` per thread, all K
   populations in one lockstep** (§3.2).
4. **Stan's warmup schedule is unchanged under shared adaptation** (§5),
   even though N× the draws arrive per iteration.
5. **Diagnostics: nested R-hat, and ESS from the mean autocorrelation**
   (§7.2).
6. **cmdlaplacer option 4** (§7.3).
7. **The archive's default `max`** is `1000 · ⌈d / 10⌉`, with FIFO
   dropping (§8).
8. **`--init` gives every member the same start,** with a warning (§9).
   An alternative is to jitter each member's start from its own stream.
9. **`member` is in the context** (§2.1). It is needed only by kernels
   that treat members differently, for example a parallel-tempering-like
   kernel. It could be dropped if you would rather not invite that.
