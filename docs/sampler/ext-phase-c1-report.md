# Sampler extensions — Phase C1 report: population-mode design

Branch `sampler-ext/phase-c1`, from the tip of `sampler-ext/phase-b1`
(`6899635`, B1 review item 4). It is a design phase: **no feature code**,
and the commits touch only `docs/`. Nothing pushed.

**Short version.**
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
  - Frozen after warmup. Kernels read it as `archive` / `n_archive`.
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
| (this) | `population-design.md`, this report, Q36 |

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
| `archive`, `n_archive` | read-only context names | as above |
| `member` | read-only context name | as above (design decision 9; may be dropped) |
| `size`, `adapt` | setting names inside `population { }` | `.lapsampler` |
| `shared`, `per_member` | setting values for `adapt` | `.lapsampler` |
| `archive` (with `every`, `max`) | nested settings block inside `population { }` | `.lapsampler` |

Grammar notes:
- `archive` is both a context name (in kernels) and a sub-block name (in
  samplers). They live in different file types, so no ambiguity arises.
  A highlighter keyed on file type handles it.
- A4's DE-MC-Z fixture names its *own* `@warmup` field `archive`. In a
  `uses population` kernel that would shadow the context name, which C2
  makes a check error ("`archive` is the population's archive in a
  `uses population` kernel; rename the field"). The fixture is not a
  population kernel, so it keeps working.

**STOP C1. Waiting for your review of the design.** No implementation
before approval (plan, STOP C1).
