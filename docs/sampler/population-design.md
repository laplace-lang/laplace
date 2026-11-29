# Population mode: design (Phase C1)

*Status: design, approved at the C1 review (Q36, and the §11 C answers).
Phase C2 implements it. Where C2 departs from it, the C2 report says so.*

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
| `shared_archive` | `matrix[dim, n_shared_archive]` | the population's shared `@warmup` archive for this block (§6); 0 columns without one |
| `n_shared_archive` | `int` | the archive's size |

No common word is reserved (C1 review, item 5). In particular there is no
`member` index in the context (§11, C3) and the archive is
`shared_archive`, not `archive`.

`dim` is the block's dimension, as today.

**Check rules for a `.lapkernel`:**
- Any of the five names above in a kernel without `uses population` is a
  check error:
  `` `others` is only defined in a kernel that `uses population` (kernel demc uses population { ... }) ``.
  This replaces today's "unknown name" for these five names only. In
  an ordinary kernel they are *not* reserved: an ordinary kernel may
  still declare a local or a field called `others` and it means what it
  always meant. The error above fires only when such a name is used
  without being declared.
- They are read-only, like `q` and `lp`. Writing one is the existing
  read-only error.
- `others` is a value, not a function. Indexing it, `col`, `cols` (both
  existing built-ins) and every matrix built-in work unchanged (checked at
  C2). Nothing new is needed in the
  interpreter's type system: `matrix[dim, n]` already exists (E1).
- A `uses population` kernel may still use `@warmup` state and every other
  feature. Its `@warmup` state stays **per member** (§6 explains the
  difference from the archive).
- In a `uses population` kernel, a `state` field, tuning value or local
  named like one of the five context names is a check error at the
  declaration (it would hide the context). Nothing shipped is affected
  (§2.4).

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
    init_jitter = 0.1;        // default 0.1; only used with a JSON --init (§9)
    shared_archive { initial = 330; thin = 10; max = 4000; }   // optional, §6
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
| `shared_archive { }` with no population kernel that reads `shared_archive` | warning: an archive nobody reads still costs memory | checker (a kernel's use of the name is known statically) |
| a population kernel reads `shared_archive` but the sampler has no `shared_archive { }` | warning: it has 0 columns | checker |
| `initial`, `thin`, `max` | whole numbers ≥ 1, each optional (defaults in §6.2) | checker |
| `max < initial` | error at `max` when both are written; when a default is involved it needs the block's dimension, so `sample` and `check --model` report it | checker / runtime |
| `init_jitter` | a number ≥ 0 (default 0.1); 0 with a JSON `--init` is allowed, with a warning that the members start identical | checker / runtime |
| `init { optimize(...) }` together with `population { }` | error (Q27's answer: undefined this round) | checker |
| `--chains K` | K populations of `size` members each | runtime |
| `--parallel-chains T` | the worker thread count, for populations too (§3.2) | runtime |

**Editor coverage** follows the existing pattern:
- `sampler_sections()` gains `population`.
- A new `population_settings()` lists `size`, `adapt` (`shared`,
  `per_member`) and `shared_archive` (`initial`, `thin`, `max`), with
  hover docs that state each default.
- `builtins()` gains the five context names, each with `needs_population`,
  so completion offers them only inside a `uses population` kernel.
- `kernel_index` marks population kernels, so completion in a
  `.lapsampler` can say so.
- Errors are reported at the offending token, as everywhere else.

### 2.4 Collision scan (C1 review, item 5)

The proposed tokens were checked against every `.lapkernel` and
`.lapsampler` under `~/Data_Science_Projects` (55 files): this repository's
shipped kernels (`laplace-sample/kernels`), fixtures and targets, the
docs' showcase and survival samplers, the nexus kernels
(`R/laplace-nexus/laplace`, 8 files), `laplace-langevin`,
`laplace-testbed`, the laplace_tools editor fixtures and `R/test`.

1. **Today's checker** (`laplace-sample sampler check`): 50 of 55 pass.
   The 5 that fail do so for reasons unrelated to syntax:
   - four `import langevin` samplers checked outside a project with a
     `laplace.lock` (the `laplace-testbed` copies of the same files, which
     have one, pass);
   - one laplace_tools fixture whose relative kernel path
     (`../../kernels/mala.lapkernel`) does not exist on disk.
2. **Identifiers in code** (comments and strings stripped), per file type:

   | Proposed token | Where it would be special | Hits in code | Collision? |
   | --- | --- | --- | --- |
   | `others`, `others_lp`, `n_others` | `uses population` kernels | 0 | no |
   | `shared_archive`, `n_shared_archive` | `uses population` kernels | 0 | no |
   | `uses`, `population` | kernel header; sampler section | 0 (`uses` only in 3 comments) | no |
   | `archive` (the old proposal) | — (no longer proposed) | `demcz.lapkernel`, its own `@warmup` field | would have been; the rename removes it |
   | `member` (the old proposal) | — (dropped, §11 C3) | 0 | no |
   | `size`, `adapt`, `shared`, `per_member`, `initial`, `thin`, `max` | settings inside `population { }` only | `adapt` is the existing `adapt(...)` combinator (17 files); `thin` is the existing `draws { thin }` (1 file); `shared` is a directory in a kernel path (1 file) | no: all are outside `population { }`, where these words would be setting names |

   Two notes for laplace_tools: `adapt` becomes both a combinator and a
   setting name, and `thin` both a draws setting and an archive setting.
   Both pairs are told apart by the enclosing section, as `iterations`
   already is between `warmup` and `draws`.

C2 repeats the scan with the real checker once the names exist, as a
test (§10).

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

**What "pinned" means here.** A fixed pool of T worker threads runs the
whole run, and every member is **statically assigned** to one worker
before the first iteration. A worker runs its members one after another
within each step. There is **never one OS thread per member**: K × N is
typically 128–512 members, against a handful of cores.
- **Pool size.** T = `--parallel-chains` when given, otherwise
  `std::thread::available_parallelism()`, and in both cases at most
  K × N.
  - This differs from ordinary runs, where `--parallel-chains` defaults
    to the number of chains (`sample.rs:159`). For a population that
    default would be one thread per member, which is exactly what is
    excluded.
  - T is **not** written to the CSVs, since a CSV that recorded it would
    differ between thread counts. The run's summary on stderr prints it
    ("population: 4 x 72 members on 8 workers").
- **"Pinned" is not CPU affinity.** laplace does not bind workers to
  cores. The OS schedules the T workers as it likes. Pinning is
  member → worker, and it exists because kernels cannot move between
  threads.

- **Members never move between workers.** Kernels are `!Send`, so each
  member's kernel tree, `Evaluator` and generated-quantities RNG are built
  inside the thread that will run it, and stay there for the whole run.
- **The assignment is round-robin over the global member index**
  `g = (k − 1)·N + j` (population k, member j): worker `(g − 1) mod T`.
  With K = 4, N = 72 and T = 8, each worker owns 36 members, 18 in each
  half.
  Round-robin rather than contiguous ranges puts members of both halves,
  and of every population, on every thread. Each half's work therefore
  spreads across all T threads.
- **One BridgeStan `Model` per worker,** shared by that worker's members
  in turn. Model evaluation is a pure function of the position, so which
  members share a `Model` cannot change any number. The
  generated-quantities RNG is per member: `bridgestan::Rng` is built from
  the library, not from a `Model` (`sample.rs:269`), so sharing the
  `Model` does not share it. Per-member models
  would cost N copies of the data (§8). Each member keeps its own
  `Evaluator`, whose gradient cache is position-keyed and per member.
- **All K populations run in one lockstep** on the same T threads, with
  shared barriers. Members of different populations never read each
  other, so a shared barrier only costs waiting. The alternative,
  populations on disjoint thread groups, needs T to be a multiple of K
  and idles threads when K does not divide them.
- **The pool** is `std::thread::scope` with the T workers and one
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
  block makes every worker wait for the deepest tree in the population.
  Per iteration, the cost is the **maximum** over workers of the sum of
  their members' tree sizes, not the mean.
  - **What C2 records:** the seconds each worker spent waiting at
    barriers, in the run's summary on stderr (a line of the form
    "barrier wait: X% of wall time, worst worker Y%"), so the cost is
    visible. Not in the CSVs,
    which carry no timing today and must not depend on T (§4.2).
  - **Mitigation, not proposed for C2:** nothing short of desynchronising
    the ordinary block helps. One such option is letting ordinary blocks
    run k iterations between population updates. That changes the
    sampler's definition and is a later decision.
- **K × N > T** is the normal case: with 32 members and 8 workers, each
  worker runs 2 members per half sequentially. That load-balances better
  than one member per worker, because the variance of a sum is smaller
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
  `2^63 | (k << 32) | 0` (member index 0 is never a member).
  - It is consumed only by the coordinator, single-threaded and in a fixed
    order.
  - In v1 its one use is seeding the shared archive beyond the members'
    initial positions (§6.2).
  - A per-iteration reshuffle of the halves (Q37) would draw from the same
    stream after that.

### 4.2 Proof sketch: the output does not depend on the thread count

Claim: for a given seed, sampler, data and K, N, every CSV byte is the
same for any worker count T ≥ 1, **and for any static assignment of
members to workers.** The round-robin pool of §3.2 is one such
assignment for each T, so T enters the run *only* through the assignment
a : members → workers. It is enough to show that no state depends on a.

Define the run's state after step s (one half-update, an ordinary sweep,
or an end-of-iteration coordinator step) as:
- every member's position, `lp`, kernel state, `Evaluator` cache,
  kernel random-stream position and generated-quantities RNG;
- the shared tuning;
- the shared archive and the population stream's position.

The state deliberately does not include the workers' BridgeStan `Model`s.
A `Model` holds the data and has no state that one evaluation leaves for
the next. An evaluation's result is a function of the position alone, so
the `Model` that computes it is irrelevant.

The claim follows by induction over steps.
1. **Base.** Each member's initial state is a function of `(seed, k, j)`
   only:
   - its init is drawn from its own stream (`init { optimize }` is
     excluded, Q27);
   - its generated-quantities RNG is seeded from its own stream id.

   The archive's seed is a function of the members' initial positions in
   member order and of the population stream (§6.2), and is computed by
   the coordinator. a does not appear.
2. **A half-update** of member m is a function of four things:
   - m's state;
   - the snapshot of the other half;
   - the shared tuning;
   - the archive.

   All four are fixed at the barrier that starts the step. They do not
   depend on which worker runs m, which members share that worker, or in
   what order the worker runs them:
   - m reads nothing written in the same step: snapshots are
     double-buffered, and only the coordinator appends to the archive;
   - m writes only its own slots;
   - the worker's `Model` contributes only pure evaluations (above).

   So the state after the step is a function of the state before it.
   Running a worker's members one after another, rather than one per
   thread, changes only wall time.
3. **An ordinary sweep** is the same argument without the snapshot.
4. **The coordinator step** is single-threaded and runs on whichever
   worker is first after the barrier; nothing it computes depends on
   which. It combines members' statistics and positions **in member
   order**: Welford updates and dual-averaging means are sequential sums
   over j = 1..N, never a reduction over workers. Floating-point results
   are therefore identical for every a.
5. **Output.** Each member writes only its own CSV, from its own state,
   in iteration order. Files never interleave, so the wall-clock order
   between files is irrelevant. Nothing written to a CSV mentions T,
   workers or time (§7.1). The barrier waits and the worker count go to
   stderr only.

What would break it:
- a reduction in worker order;
- a member reading its own half;
- an RNG shared between members, or per worker;
- per-worker state that survives an evaluation (a cache keyed on the
  `Model` rather than the member);
- a `HashMap` iteration in pooled code;
- T or timings in a CSV.

The determinism test (§10) runs T ∈ {1, 3, 8, 32} and compares whole
files. T = 3 makes the assignment uneven, and T = 32 is more than the
test's K·N = 16 members, which exercises the cap.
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
  population and ordinary runs. **Not proposed** (§11, B1).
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
  size = 72;
  shared_archive {
    initial = 330;   // default 10 x block dimension
    thin    = 10;    // default 10: append every 10th warmup iteration
    max     = 4000;  // default 1000 x ceil(block dimension / 10)
  }
}
```

`shared_archive { }` may be empty (`shared_archive { }`), which means all
three defaults. Without the sub-block there is no archive.

**Settings and defaults** (d is the dimension of the population block
the archive belongs to):

| Setting | Meaning | Default | d = 33 (example 7) |
| --- | --- | --- | --- |
| `initial` | entries in the archive before the first iteration | `10 · d` (DREAM(ZS)'s M0 = 10d, ter Braak and Vrugt 2008) | 330 |
| `thin` | during warmup, append every `thin`-th iteration | `10` (DREAM(ZS)'s K = 10) | 10 |
| `max` | the archive never holds more entries; the oldest leave first | `1000 · ⌈d / 10⌉` | 4000 |

Defaults that depend on d are resolved per block when the sampler is
built, and written into the header with their values (§7.1), so a CSV
always says which archive produced it.

- **The runtime owns it, not the kernel.** There is one archive per
  population block, per population. The kernel reads it as the context
  `shared_archive` (`matrix[dim, n_shared_archive]`) and
  `n_shared_archive`, read-only. No kernel ever writes it.
- **Seed (`initial`).** Before the first iteration, the coordinator builds
  `max(initial, N)` entries:
  1. Entries 1..N are the members' initial positions for the block, in
     member order, so every member's start is in it.
  2. Entries N+1..`initial` (if `initial > N`) are entry i = the initial
     position of member `((i − 1) mod N) + 1`, plus a Gaussian jitter.
     - The jitter's per-coordinate standard deviation is that of the N
       initial positions, or 1 where those all agree.
     - It is drawn from the population stream, in entry order (§4.1).
     - This follows A4's fixture, which seeded its own archive as
       `q + std_normal_rng(dim)`, but scales the jitter to the starts
       instead of a fixed 1.
- **Growth (`thin`).** During warmup, at the end-of-iteration barrier of
  every `thin`-th iteration, the coordinator appends each member's
  current block position in member order: N entries per append. Appends
  happen only at the barrier, so within an iteration every member reads
  the same archive.
- **Bound (`max`).** When an append would take the archive past `max`
  entries, the oldest are dropped first (FIFO). The jittered seed leaves
  first, then the early, unconverged warmup entries. This matches A4's
  `window`. Memory is therefore bounded by `max · d · 8` bytes per block,
  per population (§8).
- **Frozen after warmup.** At `end_warmup` the archive stops growing and
  stays fixed for every draw.
  - **Any seed entries still present are then removed,** provided at
    least `initial` appended entries remain. The frozen archive then
    holds only states the members actually visited.
  - After warmup every member proposes from the same fixed archive, with
    the same tuning, so the population is **one** fixed kernel, symmetric
    and exact: Q34's requirement.
  - Removing the seed is a choice about efficiency, not correctness: any
    fixed archive gives an exact kernel.
  - The archive is *not* DREAM(ZS)'s "keep appending while sampling".
    That is adaptive MCMC, whose exactness needs diminishing-adaptation
    arguments. Frozen is exact by construction, which is laplace's rule
    since A4.
- **Warnings** (`sample` and `check --model`, which know d and the
  warmup length):
  - `initial + N · ⌊warmup / thin⌋ > max`: "the archive keeps only the
    last `max` entries of `…`";
  - `N · ⌊warmup / thin⌋ < initial`: "warmup appends fewer entries than
    the seed, so the frozen archive keeps seed entries; lengthen warmup
    or lower `thin`".
- **Determinism.** The seed, every append, every drop and the removal at
  freeze are done by the coordinator, in member order, at a barrier, with
  the population stream as the only randomness (§4.2, steps 1 and 4).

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

**Accepted at the C1 review: the runtime-owned archive (§6.2).** If a
kernel ever needs to store something other than positions, a `@shared`
field can be added later, reusing the barrier-merge machinery.

### 6.4 Combining `others` and `shared_archive`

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
  # laplace_population_shared_archive = initial 330, thin 10, max 4000   (only with one; defaults resolved)
  # laplace_ensemble = population (members of a population interact: R-hat across members is not meaningful; compare populations)
  ```
  The `laplace_ensemble` line is the one B1 introduced. cmdlaplacer's
  `ensemble_note()` already gives a generic message for a kind other than
  `optimize` (checked), and C2 adds the population-specific one (§7.3).
- **Nothing timing-related or thread-related goes into a CSV.** Today's
  CSVs carry no timing lines, and the 16-CSV check compares whole files.
  Barrier waits and the worker count go to stderr (§3.2, §3.3).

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
- **ESS: two candidate estimators. This is a decision for you (§11 C1),
  because it decides whether the reported ESS can be too high.** T is the
  number of draws per member.
  - **(a) Mean autocorrelation** (emcee's default).
    - Average the members' autocorrelation functions within each
      population, integrate τ̄ with Geyer's initial monotone sequence (as
      `ess_of_split`), and take ESS = K · N · T / τ̄.
    - This is stable, but it assumes members are independent *at the
      same iteration*. They are not exactly: they share an archive and
      read each other. Early in a run and for small N, (a) overstates
      ESS.
  - **(b) The population-mean series** (Goodman and Weare 2010's
    suggestion).
    - For each population form `m_k(t) = mean_j f(x_kj(t))`, estimate its
      autocorrelation time τ_m (averaged over the K series), and take
      `ESS = K · T · s² / (s_m² · τ_m)`, where s² is the pooled variance
      of f and s_m² the variance of the m_k(t).
    - If members are independent at each iteration, `s_m² = s²/N` and (b)
      equals (a). If they are positively correlated, s_m² is larger and
      (b) is lower, as it should be.
    - It is noisier with few populations.
  - **Recommendation: (b), with (a) reported beside it** (`ess_members`)
    so the gap is visible. Both on rank-normalized values, as bulk-ESS
    is today.
- **`laplace sampler test`** (C3) reports these two numbers for population
  kernels, in place of ordinary R-hat and ESS, and says so in its table
  header.

### 7.3 How cmdlaplacer presents K × N members

| Option | What `laplace_sample()` returns | Problems |
| --- | --- | --- |
| 1. K × N chains, as is | a `CmdStanMCMC` with K·N chains | `$summary()`'s R-hat and ESS treat members as independent chains, which they are not: misleading by default |
| 2. K merged chains | K CSVs written by interleaving each population's members | interleaving makes consecutive draws come from different members, so autocorrelation, and hence ESS, is badly overstated; writing CSVs cmdstanr did not get from a sampler is fragile |
| 3. K chains of per-iteration population means | K CSVs of means | loses the posterior's spread; only usable for means |
| **4. K × N chains, plus a population summary** | the `CmdStanMCMC` of option 1 (so `$draws()`, `$draws(format = "df")` with `.chain` = member, and every cmdstanr helper keep working), **plus** a `population` attribute (K, N, the member → population map) and `laplace_population_summary(fit)`, which computes nested R-hat and the population ESS (§7.2) for every variable; `laplace_sample()` prints a note (below) | `$summary()` itself stays misleading if someone ignores the note |

**Accepted at the C1 review: option 4.** On every population run,
`laplace_sample()` prints this note, through the existing `ensemble_note()`
for `laplace_ensemble = population`:

```
This is a population run: 4 populations of 72 interacting members, read
as 288 chains. R-hat and ESS in $summary() are computed across members,
which are not independent chains, so they are not meaningful here. Use
laplace_population_summary(fit) for R-hat across populations (nested
R-hat) and the population ESS.
```

The note is a `message()`, like the `optimize` one, so `suppressMessages()`
silences it. It names the counts read from the headers, so a mislabelled
run is visible at once.

Why option 4:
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
| BridgeStan `Model` | data size + Stan's model object, **per worker**, not per member | T copies |
| shared adapter (dense metric) | d² × 8 B per block | 80 KB |
| shared archive | at most `max · d × 8 B` per block, per population | default `max` = 10,000: 8 MB |

- **The archive is the only item that can grow large, and `max` bounds
  it.** Unbounded, N = 128, warmup 2000, `thin = 1` and d = 100 would be
  205 MB per population. With the defaults (`thin = 10`,
  `max = 1000 · ⌈d / 10⌉`, §6.2) it is at most 8 MB per population at
  d = 100, so 32 MB for K = 4. A warning says when the bound drops
  entries (§6.2).
- **Data copies.** A model with large data, for example 100 MB of
  observations, costs T copies, not N. That is the reason for one model
  per worker (§3.2).

**Time per iteration:**
`max over workers of the members' work + B · barrier_cost`, where B is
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
| `--init` | one JSON per member is not supported. **A JSON init** gives every member the JSON point plus uniform(−j, j) per unconstrained coordinate, with j = `population { init_jitter }` (default 0.1), drawn from the member's own stream, recorded as `# laplace_init_jitter = 0.1`. Without it, identical starts give the ensemble zero spread, and a stretch move from N identical members never moves (§11 C2). **A radius or the default random init** already gives distinct starts, so `init_jitter` is not applied |
| `laplace sampler test` | C3: the population size comes from the test config (`[population] size = …`) |
| SBC | C3: each replicate is one population, and the rank statistic uses the population's thinned draws pooled over members, with thinning by τ̄ |

---

## 10. Test plan

Grouped by phase. Every C2/C3 commit keeps the 16 ordinary reference CSVs
byte-identical.

**C2: syntax and checks** (unit tests and editor tests, one per rule in
§2):
- `uses population` parses.
- The five context names are errors outside such a kernel, at the name.
  In an ordinary kernel they can still be declared and used as ordinary
  names, so nothing is reserved.
- In a `uses population` kernel, declaring one of them is an error at the
  declaration.
- `population { }` settings: `size`, `adapt` and `shared_archive`
  (`initial`, `thin`, `max`), their errors at the value, `max < initial`,
  and the two archive warnings of §6.2.
- **The collision scan of §2.4, as a test.** Every `.lapkernel` and
  `.lapsampler` in this repository checks exactly as before. The nexus
  and laplace-langevin kernels are re-checked by hand at STOP C2 and
  reported, since they live outside the repository.
- The E11 limits: `size < 6` is an error; `size < 2 × dim` is a warning
  with `--model`.
- A population kernel without `population { }`, and the reverse.
- `init { optimize }` with `population { }`.
- The editor lists and hovers the new names.

**C2: runner** (the plan's checks, and more):
1. **Determinism:** a DE-MC population, K = 2, N = 8, with an ordinary
   block and a shared archive too, run with T ∈ {1, 3, 8, 32} (32 > K·N
   = 16, so the cap is exercised). The CSVs are byte-identical, whole
   files compared with `cmp`, as the 16-CSV check does today. The stderr
   summary names the worker count, and the test checks that this is the
   only place it appears.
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
5. **Shared archive:**
   - its seed: N initial positions in member order, then jittered copies
     up to `initial`, with the defaults resolved from d;
   - appends happen every `thin` iterations, N at a time, in member
     order;
   - `max` drops the oldest, seed first;
   - at freeze the remaining seed entries are removed when enough
     appended entries exist;
   - after that it is frozen (`n_shared_archive` is constant over draws);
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
   - the population note (§7.3), with the counts from the headers.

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
   - report the barrier wait from the stderr summary (§3.3).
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

## 11. Decisions

### A. Accepted at the C1 review (Q36)

1. **The runtime owns the archive** (§6), now named `shared_archive`, with
   `initial`, `thin` and `max` in `population { shared_archive { } }`.
   Defaults: `10 · d`, `10` and `1000 · ⌈d / 10⌉` (§6.2).
2. **Fixed halves** (A = 1..⌈N/2⌉) for v1, exactly as E8 says. A
   per-iteration reshuffle from the population stream, as emcee does
   (`randomize_split`), is recorded with its cost as Q37.
3. **One lockstep across all K populations,** on a static assignment of
   members to a worker pool sized to the cores (§3.2), never one OS
   thread per member. The proof in §4.2 covers any static assignment, and
   hence every pool size.
4. **cmdlaplacer option 4,** with the note of §7.3 on every population
   run.
5. **No common word is reserved.** The archive context is
   `shared_archive`, while `others`, `others_lp` and `n_others` are kept.
   The five names are special only inside a `uses population` kernel.
   The collision scan of 55 files found nothing (§2.4).

### B. Decided on my recommendation (no effect on correctness, determinism or syntax)

1. **Stan's warmup schedule is unchanged under `adapt = shared`** (§5),
   even though N× the draws arrive per iteration. It affects efficiency
   only. Every draw after warmup is still from a fixed, exact kernel.
2. **The archive is bounded FIFO,** and the default `max` is
   `1000 · ⌈d / 10⌉` (§6.2, §8).
3. **Archive seed details** (§6.2):
   - the seed's jitter is scaled to the spread of the initial positions;
   - seed entries are removed at freeze when at least `initial` appended
     entries remain.

   Any fixed archive gives an exact kernel, so neither choice affects
   correctness. The seed uses the population stream in a fixed order, so
   neither affects determinism.
4. **Pool size** defaults to the available cores, capped at K × N
   (§3.2). It is a CLI default, not syntax, and §4.2 shows it cannot
   change output.
5. **A correction made in this revision.** The first draft put timing in
   a CSV footer and excused it "as the 16-CSV check does". That was
   wrong: today's CSVs carry no timing, and the check compares whole
   files. Worker count and barrier waits now go to stderr only (§3.2,
   §3.3, §7.1), which the determinism requirement forces.

### C. Decided at the second C1 review (§11 C answers)

1. **C1, diagnostics.** Nested R-hat across populations. The ESS comes
   from the population-mean series, with the mean-autocorrelation ESS
   reported beside it as `ess_members` (§7.2).
2. **C2, JSON `--init`.** Each member starts at the JSON point plus
   uniform(−j, j) per unconstrained coordinate, from its own stream. The
   offset is a setting, `population { init_jitter = 0.1; }` (default
   0.1), recorded in the header (§2.2, §9).
3. **C3, no member index.** The context has no `member` or
   `member_index`. **For a future tempering feature:** the runtime should
   assign each member a per-member *value*, for example its temperature,
   exposed read-only in the context. Kernels should not get an index from
   which to compute their own role. That keeps the role a property of the
   run, recorded in the header, rather than of kernel code.
4. **C4, archive setting names.** `shared_archive { initial; thin; max; }`.

The options considered are kept below for the record.

### D. The options as presented (second C1 review)

**C1. The population ESS estimator, and R-hat** (§7.2). *Correctness of
the reported diagnostics.*

| Option | What it does | Risk |
| --- | --- | --- |
| (a) mean autocorrelation (emcee) | `K·N·T / τ̄` from member ACFs | overstates ESS when members are correlated (early, small N) |
| **(b) population-mean series** | `K·T·s² / (s_m²·τ_m)` | noisier with few populations; equals (a) when members are independent |
| (b) + (a) reported as `ess_members` | both, so the gap shows | one more column |

R-hat: **nested R-hat** (Margossian et al. 2024), with populations as
superchains. The alternative, ordinary R-hat on the K population-mean
series, ignores within-population spread.

**Recommendation:** nested R-hat, and ESS (b) with (a) beside it.

**C2. A JSON `--init` with a population** (§9). *Correctness: identical
starts give the ensemble zero spread. A stretch move from N identical
members never moves, and DE-MC moves only by its small noise term.*

| Option | Behaviour |
| --- | --- |
| (a) every member starts at the JSON point, with a warning | the first draft's choice; can leave a stretch-move population stuck forever |
| **(b) jitter each member around the JSON point** | uniform(−0.1, 0.1) per coordinate on the unconstrained scale, drawn from the member's own stream (deterministic), recorded as `# laplace_init = <file> + jitter 0.1` |
| (c) refuse | "a population needs distinct starts: use the default random init, or --init <radius>" |

**Recommendation: (b).** It keeps JSON inits usable for hard-to-initialize
models and stays deterministic. The jitter is fixed at 0.1 in v1, with no
new flag, and recorded in the header. (c) is the conservative fallback.

**C3. A member index in the context** (§2.1). *User-facing syntax.*

| Option | Name |
| --- | --- |
| **(a) drop it** | none |
| (b) keep, not as a common word | `member_index` |
| (c) keep as first proposed | `member` (a common word, against review item 5) |

**Recommendation: (a).** No v1 kernel (DE-MC, the stretch move, DE-MC-Z)
needs it. It mainly invites kernels that treat members differently, which
the product-posterior argument of §3.1 does not cover without care. It can
be added later as `member_index` without breaking anything.

**C4. The archive's setting names** (§6.2). *User-facing syntax.*

| Option | Spelling |
| --- | --- |
| **(a) a sub-block** | `shared_archive { initial = 330; thin = 10; max = 4000; }` |
| (b) a sub-block, other words | `shared_archive { seed = 330; every = 10; max = 4000; }` |
| (c) flat keys | `shared_archive_initial = 330; shared_archive_thin = 10; …` in `population { }` |

**Recommendation: (a).**
- The sub-block's name is the context's name, so a reader connects them.
- `thin` means "every k-th" exactly as in `draws { thin }`.
- `initial` avoids `seed`, which already means the RNG seed everywhere in
  laplace.
