# Sampler extensions — Phase C1 report: population-mode design

Branch `sampler-ext/phase-c1`, from the tip of `sampler-ext/phase-b1`
(`6899635`, B1 review item 4). It is a design phase: **no feature code**,
and the commits touch only `docs/`. Nothing pushed.

**Revised after the C1 review.** §7 lists what changed and what is still
open. The sections before it describe the first draft, with the token
table (§6) updated to the revised names.

**Short version (first draft).**
- **`docs/sampler/population-design.md` is written,** covering every
  bullet in the plan's Phase C1:

  | Plan bullet | Design section |
  | --- | --- |
  | split-half lockstep runner, thread pool, barriers, interleaving with ordinary blocks, where the slowest member blocks | §3 |
  | random streams per member, and a proof sketch of thread-count independence | §4 |
  | shared and per-member adaptation, what is pooled and when | §5 |
  | output, headers, R-hat across populations, cmdlaplacer options with a recommendation | §7 |
  | memory and performance for N = 32–128 | §8 |
  | editor and check rules: `uses population`, `others`, size limits | §2 |
  | **the shared `@warmup` archive (Q34)** | §6 |
  | test plan | §10 |

- **The shared archive (Q34)** belongs to the runtime, not to a kernel.
  - One archive per population block, per population.
  - It starts as the members' initial positions.
  - The coordinator appends the members' positions in member order at the
    end-of-iteration barrier, during warmup only, every `every`
    iterations, keeping the last `max` entries.
  - Frozen after warmup. Kernels read it as `shared_archive` /
    `n_shared_archive` (renamed at the review from `archive` /
    `n_archive`).
  - After warmup the population is therefore **one** fixed kernel, not N,
    which is what Q34's answer asked for.
- **Axon example 7 is in the C3 benchmarks** (design §10, C3 item 5),
  report only. It compares NUTS with DE-MC and DE-MC-Z (shared archive)
  at K = 4, N = 72. Its first job is to confirm or refute A5's guess that
  NUTS's chains sit in different function-space modes there.
- **Nine decisions for review** (design §11, Q36). The ones most worth a
  look:
  - the archive is runtime-owned (1);
  - the halves are fixed (2);
  - all populations run in one lockstep on a static partition (3);
  - **cmdlaplacer option 4** (6): K × N chains as is, plus a population
    summary with nested R-hat.

## 1. What I did

1. Read the plan's Part C and E7–E11, the Phase 0 runner survey, Q27,
   Q34, the A4 DE-MC-Z fixture, and today's `chain_rng` / `gq_seed`, CSV
   naming and `ensemble_note()`.
2. Wrote the design (§0–11 of `population-design.md`).
3. Checked the design's factual claims against the code and the reports:
   - the stream and seed functions (`runner.rs:20–33`);
   - the CSV name and `# id` (`sample.rs:324`, `csv.rs:104`);
   - cmdlaplacer's generic message for an ensemble kind other than
     `optimize`;
   - the example 7 figures (A5 report §8: 33 parameters, bulk ESS 66 on
     `f[98]`, R-hat 1.05, 4 divergences).
4. Added Q36 to `open-questions.md`.

## 2. Design choices worth arguing with

Each is in design §11 with its alternative. Here is the reasoning behind
the three that most shape C2.

- **Runtime-owned archive, not `@shared` state (design §6.3).**
  - A kernel-written shared field would need concurrent appends merged in
    member order, and a rule for what a member sees of its own half's
    appends mid-step.
  - It would also blur "a kernel's state is its own", which `@warmup`
    relies on.
  - Every known algorithm (DE-MC-Z, DREAM(ZS)) stores positions, which the
    runtime has anyway.
- **One lockstep for all K populations (design §3.2).**
  - Disjoint thread groups would need T to be a multiple of K.
  - Shared barriers cost only waiting, because populations never read each
    other.
  - Round-robin pinning over the global member index spreads both halves
    of every population over every thread.
- **Determinism argument (design §4.2).**
  - It rests on the coordinator pooling **in member order**: sequential
    Welford and dual-averaging sums, never a reduction in thread order.
  - Snapshots are written only between barriers.
  - The test is T ∈ {1, 3, 8} with byte-identical CSVs, timing footers
    excluded, exactly as the 16-CSV check excludes them today.

**Two deliberate departures from a literal reading of DREAM(ZS):**
- **The archive is frozen after warmup** rather than growing while
  sampling, so the saved draws come from a fixed, exact kernel. This is
  laplace's rule since A4.
- **The archive starts from the N initial positions,** not from a prior
  sample, because the runtime has no prior draws to offer.

## 3. Risks for C2

- **Mixed samplers wait for the deepest NUTS tree** (design §3.3). The
  barrier before a population block makes every thread wait for the
  slowest member's ordinary update. C2 records the cost
  (`laplace_population_wait`). Mitigating it would change what a sampler
  means, so it is left out.
- **Cheap densities are barrier-bound** (design §8). At about 1 µs per
  density and N = 128 on 8 threads, a half's work is comparable to a
  barrier round. C2 measures the barrier. The docs will say population
  mode is for expensive densities.
- **Nested R-hat in R.** Whether `posterior` already provides it is to
  check at C2. If not, cmdlaplacer carries a short implementation tested
  against `laplace-sample`'s.
- **The `Adapt` "reporting mode" for shared adaptation** (design §5)
  touches the adapter code that every existing run goes through. It must
  keep the 16 CSVs byte-identical. The plan is to keep the existing
  `Adapter` unchanged and only change who calls it.

## 4. Commits

| Commit | What |
| --- | --- |
| `7e17af1` | `population-design.md`, this report, Q36 |
| (this) | C1 review revision: design §2.4, §3.2, §4, §6.2, §7, §8, §10 and §11; Q36 answer; Q37; this report §6–7 |

## 5. Verification

- Docs only. `git diff --stat` touches `docs/sampler/` only.
- `verify.sh` was run anyway (see the commit), and the 16 CSVs are
  byte-identical, since no code changed.

## 6. Highlighting tokens for laplace_tools

**Proposed, not implemented.** Nothing below exists in the grammar yet.
It is listed so laplace_tools can plan; C2 will confirm or revise it.

| Token | Kind | Where |
| --- | --- | --- |
| `uses` | keyword | `.lapkernel`: `kernel name uses population { ... }` |
| `population` | keyword after `uses`; and a `.lapsampler` section name, like `init` | both |
| `others`, `others_lp`, `n_others` | read-only context names, like `q`, `lp`, `dim` | `.lapkernel`, only in a `uses population` kernel |
| `shared_archive`, `n_shared_archive` | read-only context names | as above |
| `size`, `adapt`, `init_jitter` | setting names inside `population { }` | `.lapsampler` |
| `shared`, `per_member` | setting values for `adapt` | `.lapsampler` |
| `shared_archive` (with `initial`, `thin`, `max`) | nested settings block inside `population { }` | `.lapsampler` |

There is no `member` context name (design §11 C3).

Grammar notes:
- `shared_archive` is both a context name (in kernels) and a sub-block
  name (in samplers). They live in different file types, so no ambiguity
  arises. A highlighter keyed on file type handles it.
- The context names are special **only inside a `uses population`
  kernel**. Elsewhere they are ordinary identifiers, and a highlighter
  should not colour them there.
- `adapt` becomes both the existing combinator and a setting name inside
  `population { }`, and `thin` both a `draws` setting and an archive
  setting. The enclosing section tells them apart, as it does for
  `iterations` today.

## 7. C1 review revision

### What changed, per review item

| Item | Change in `population-design.md` |
| --- | --- |
| 1. Archive | §6.2: `population { shared_archive { initial; thin; max; } }`, with defaults `10·d`, `10` and `1000·⌈d/10⌉`, written into the header with their resolved values. The seed is the N initial positions, then jittered copies up to `initial` from the population stream. Bounded FIFO, seed first. Remaining seed entries are removed at freeze. Two warnings, for entries dropped and for warmup too short to replace the seed. Memory bound in §8 |
| 2. Fixed halves | §11 A2. The reshuffle option is **Q37**, with its cost simulated: the busiest worker's half-step load is ×1.47 with one population and ×1.24 with K = 4, at N = 72 and T = 8 |
| 3. Pinning | §3.2: a pool of T workers (`--parallel-chains`, else the available cores, capped at K × N), with a static round-robin member → worker assignment. Never a thread per member, and not CPU affinity. §4.2 now proves the claim **for any static assignment**, so for every T. The state includes each member's generated-quantities RNG, and the shared `Model` is shown to be irrelevant |
| 4. cmdlaplacer | §7.3: the exact note `laplace_sample()` prints on population runs, through the existing `ensemble_note()` |
| 5. Reserved names | `archive` becomes `shared_archive`, `n_archive` becomes `n_shared_archive`, and `member` is dropped (§11 C3). The names are special only in `uses population` kernels. **Collision scan** (§2.4): 55 files |
| 6. Other decisions | §11 B (decided) and §11 C (for you) |

### Collision scan (item 5)

- **Coverage:** all 55 `.lapkernel` and `.lapsampler` files under
  `~/Data_Science_Projects`:
  - this repository's shipped kernels, fixtures, targets and docs;
  - the 8 nexus files;
  - `laplace-langevin` and `laplace-testbed`;
  - the laplace_tools fixtures;
  - `R/test`.
- **Today's checker:** 50 pass. The 5 failures are not syntax errors:
  - four `import langevin` samplers checked without a `laplace.lock`
    beside them (their `laplace-testbed` copies pass);
  - one laplace_tools fixture pointing at a kernel path that does not
    exist.
- **Proposed tokens:** none collides.
  - The only hit on an old proposal was `demcz.lapkernel`'s own `@warmup`
    field `archive`, which the rename removes.
  - In samplers, `adapt`, `thin` and `shared` occur only outside
    `population { }`: the combinator, `draws { thin }`, and a directory
    in a path.

### Found while revising

- **The first draft put timing in a CSV footer**, saying it was excluded
  "as the 16-CSV check does". That was wrong. Today's CSVs have no timing
  lines, and the check compares whole files (`cmp`). Worker count and
  barrier waits now go to stderr only. The determinism test compares
  whole files at T ∈ {1, 3, 8, 32}.
- **The first draft's ESS was inconsistent.** It called summing
  per-member ESS an overstatement, then proposed `K·N·T / τ̄`, which makes
  the same independence assumption. §7.2 now gives both estimators, and
  §11 C1 asks you to choose.
- **A JSON `--init` can freeze a population.** N identical starts give a
  stretch move nothing to move along. The first draft only warned, and
  §11 C2 now offers options.

### Second review: §11 C decided (all four recommendations accepted)

- C1: nested R-hat, and the population-mean ESS with the mean-ACF ESS
  beside it.
- C2: the jitter, configurable as `population { init_jitter = 0.1; }`.
- C3: no member index. The design notes that a future tempering feature
  should provide a runtime-assigned per-member value, not an index.
- C4: `initial`, `thin`, `max`.

**Recorded follow-ups (Q38):**
- the laplace_tools fixture with a missing kernel path is a bug for the
  editor-support work;
- the four `import langevin` samplers need a `laplace.lock` or a path
  dependency before CI can check them.

### As presented for the second review (design §11 C)

| | Question | Affects | Recommendation |
| --- | --- | --- | --- |
| C1 | population ESS estimator, and R-hat | correctness of diagnostics | nested R-hat; ESS from the population-mean series, with the mean-ACF ESS beside it |
| C2 | JSON `--init` with a population | correctness (stuck ensembles) | jitter each member by uniform(−0.1, 0.1) from its own stream, recorded in the header |
| C3 | a member index in the context | syntax | drop it (later as `member_index` if needed) |
| C4 | archive setting names | syntax | `shared_archive { initial; thin; max; }` |

**C1 is approved, and Phase C2 starts from here.**
