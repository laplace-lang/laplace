# Sampler extensions — Phase C2 report: population mode

Branch `sampler-ext/phase-c2`, from the tip of `sampler-ext/phase-c1`
(`7ab0727`, the second C1 review). Nothing pushed. The cmdlaplacer change
is **uncommitted** in that repository, waiting for your look (§6).

**Short version.**
- **Population mode runs.** `population { size = N; }` together with
  `--chains K` gives K independent populations of N members. Population
  blocks update in two halves between barriers, ordinary blocks update
  without one, and a pool of `--parallel-chains` workers runs all members.
  The approved design (`population-design.md`) is implemented as written,
  apart from the small additions in §3.
- **Both checks the plan names pass:**
  - The CSVs are **byte-identical at T = 1, 3, 8 and 32 workers**, compared
    as whole files. Two samplers are tested: DE-MC with shared adaptation,
    and a mixed sampler with a shared archive, per-member adaptation and an
    ordinary MALA block between the barriers.
  - **A population kernel that never reads `others` reproduces the
    ordinary kernel exactly**: all 6 members of `rwm_pop` match ordinary
    `rwm` on the same streams, line for line.
- **Diagnostics (E10).** Nested R-hat, the population ESS and
  `ess_members` all equal `posterior` 1.7.0's values to 1e-9 on a shared
  fixture. `posterior` turned out to have `rhat_nested()` already.
  cmdlaplacer implements option 4 from the C1 review (§6).
- **The ordinary path is unchanged:** the 16 reference CSVs are
  byte-identical after every commit.

## 1. What was built, per plan item

| Plan item (Phase C2) | Where | Commit |
| --- | --- | --- |
| 1. Syntax and checks: `kernel … uses population`, `population { size; adapt; }`, E7, E11, editor coverage | `laplace-sampler-syntax` (grammars, checker, `symbols.rs`, `editor.rs`) | `4af05a1` |
| 2. The split-half runner (E8) and shared adaptation (E9) | `laplace-sample/src/population.rs`, `adapt.rs` (`after_steps`, `SharedAdapter`), `kernel.rs` (`Node`, `visit`), `sample.rs` (`ChainOutput`) | `8edb635` |
| 3. Output and diagnostics (E10), including cmdlaplacer | `population.rs` (headers, file names, stderr), `diagnostics.rs`, cmdlaplacer (uncommitted, §6) | `8edb635`, `d042ac4` |
| Docs, labelled experimental | wiki Level 2 "Populations", Level 3 "Population kernels" | `e82d744` |

### The runner, in brief

- **Workers and assignment.**
  - The pool has T = `--parallel-chains` workers, else the available
    cores, capped at K·N.
  - Global member g goes to worker `(g − 1) mod T` and never moves.
  - Each worker owns one BridgeStan model. Each member owns its stream
    (`2^63 | k<<32 | j`), its generated-quantities RNG, its kernel tree and
    its CSV.
- **Barriers.**
  - Every worker passes the same barriers in the same order, because the
    schedule depends only on the sampler.
  - There is a barrier before a population line, but only if an ordinary
    line ran since the last one, and one after each half.
  - When the coordinator is needed, there are two more at the end of a
    warmup iteration. It is needed when adaptation is shared and there is
    an `adapt()` node, or when there is an archive.
- **Failures.**
  - A failing worker records the error at once (keeping the
    lowest-numbered member's error, so the message is the same for any T)
    and skips its work.
  - It keeps passing barriers, so every worker stops at the same one. The
    error names the population and member.
- **Shared adaptation.**
  - Members record each warmup step `(q, info)` per `adapt()` node.
  - The coordinator (worker 0) feeds them in member order to a
    `SharedAdapter`: the existing `Adapt` logic, driven from outside
    through a probe kernel that records tuning changes.
  - Every member then applies the same changes.
  - `Adapt::after_step` is now `after_steps` over a slice, and its
    arithmetic is unchanged for one step (`mean_exact`), which keeps the
    16 CSVs identical.

## 2. Tests

| Test | Kind | What it shows |
| --- | --- | --- |
| `csvs_are_byte_identical_for_every_worker_count` | integration (ignored: compiles models) | T ∈ {1, 3, 8, 32}; DE-MC K = 2, N = 20; mixed K = 3, N = 12; no CSV mentions workers or waits |
| `a_population_kernel_that_ignores_others_is_the_ordinary_kernel` | integration | `rwm_pop` (`per_member`) = ordinary `rwm` on stream `2^63 \| 1<<32 \| j`, through the test hook `LAPLACE_SAMPLE_TEST_STREAM_OFFSET` |
| `halves_update_in_turn` | integration | a probe kernel `move(col(others, 1))` collapses each population onto one point after one iteration. It would leave two points if the halves updated simultaneously; populations stay independent |
| `shared_adaptation_gives_every_member_the_same_tuning` | integration | `stepsize__` identical across a population's 20 members and different between populations |
| `output_names_headers_and_refusals` | integration | `<stem>-<k>-<j>.csv`, `# id`, every header line, the stderr note, JSON `--init` jitter (the start is within 0.1 of the file's point and not equal to it), the `--chains 1` warning, and the refusal of `--sampler k.lapkernel` |
| `population_mode_in_the_editor` | unit (syntax) | one case per rule: context names in and out of `uses population`, no redeclaring, `uses` not reserved, every setting and word, E11, both cross-checks, both warnings, Q27, hover data |
| `population_diagnostics_match_posterior` | unit | the 4 estimators vs `posterior` 1.7.0, 3 cases, 1e-9 |
| nested R-hat / population ESS behaviour | unit | a hand-computed case; ≈1 for agreeing populations and > 1.1 for a shifted one; (b) ≈ (a) for independent AR(1) members, and (b) < ½(a) when members share a component |
| archive seed / bounded FIFO / freeze | unit | seed = starts then jittered copies, deterministic; seed dropped first; freeze only with ≥ `initial` visited states |

DE-MC on the 10-d standard normal (K = 2, N = 20, 300 draws per member)
gives means within ±0.17 and variances of 0.92–1.05. That is a sanity
check, not validation: C3 validates the kernels.

## 3. Additions and deviations from the design

None of these changes the approved syntax or semantics.

1. **The archive header names its block.** It reads
   `laplace_population_shared_archive = initial 50, thin 5, max 400 (block a)`.
   A sampler can have several population blocks, each with its own
   resolved sizes, so the line needs the label.
2. **A new error: `max` must hold the seed**, that is
   `max ≥ max(initial, N)`. Without it the seed would be silently
   truncated. It is raised by `sampler check --model` and at run time,
   because the defaults depend on d.
3. **The seed is never smaller than the population.** With
   `initial < N` it holds the N starts.
4. **The population ESS formula.** It is computed as the split ESS of the
   K population-mean series together (posterior's `ess_basic`), times
   s²/s_m². That is the design's `K·T·s²/(s_m²·τ_m)`, with τ_m estimated
   from the K series jointly rather than averaged per series, which is
   how bulk ESS treats chains.
5. **Nested R-hat is rank-normalized**, as design §7.2 asks:
   `posterior::rhat_nested(z_scale(x))`. `posterior`'s own default is on
   raw draws. Both values are in the fixture and both are tested.
6. **stderr.**
   - One line per population (members, warmup/draws, gradient and
     density-only evaluations summed over its members).
   - One pool line (`K x N members on T workers, wall time; barrier wait
     x% of wall time, worst worker y%`).
   - The interaction note.
   - Ordinary runs keep their per-chain lines.
7. **A test hook.** `LAPLACE_SAMPLE_TEST_STREAM_OFFSET` shifts an
   ordinary chain's stream. When unset (always, outside the test)
   nothing changes, which the identical-16 check confirms.

## 4. Measurements (release build, 16 cores)

DE-MC, 10-d standard normal, K = 4, N = 32, 1000 + 1000 iterations:

| workers | wall | speed-up | barrier wait (mean / worst worker) |
| --- | --- | --- | --- |
| 1 | 1.92 s | 1× | 0% |
| 4 | 0.60 s | 3.2× | 15% / 17% |
| 8 | 0.48 s | 4.0× | 33% / 36% |
| 16 | 0.48 s | 4.0× | 51% / 52% |

This is the cheap-density case that design §8 predicted would be
barrier-bound, at about 7.5 µs per member-iteration on one worker. The
docs say population mode is for expensive densities. C3's example 7
benchmark gives the expensive case.

## 5. Verification

- After each commit:
  - `verify.sh` on the staged index alone: fmt, clippy `-D warnings`, and
    the workspace tests. The last run gave **1121 passed, 0 failed, 49
    ignored**.
  - Profile-feature clippy: clean.
  - **16 reference CSVs: identical** (steps 2 and 3).
- `cargo test -p laplace-sample --test population -- --ignored`: 5 passed.
- **Collision scan, rerun with the C2 checker** over the same 55 files,
  each checked from its own directory as at C1:
  - 50 pass;
  - the same 5 environmental failures as C1 (Q38): four `import langevin`
    samplers without a lock, and the laplace_tools `hybrid_simplex`
    fixture's missing `../../kernels/mala.lapkernel`;
  - no file outside the C2 fixtures uses `uses population` or
    `population { }`.
- **Files never staged:** `docs/laplace-guide-prerelease_0.3.pdf` and
  `docs/laplace-guide-prerelease_0.3.xopp`. Every commit was staged by
  specific path.
- **Not touched:** nexus, axon, and `~/.local/bin/laplace-sample`. The
  cmdlaplacer end-to-end test ran against
  `laplace/target/debug/laplace-sample` placed first on `PATH` for that
  command only.

## 6. cmdlaplacer (uncommitted, for review)

Design §7.3, option 4. `git diff --stat` in `~/Data_Science_Projects/cmdlaplacer`:

```
 DESCRIPTION                          |  2 +     (stats in Imports, jsonlite in Suggests)
 NAMESPACE                            |  1 +     (export laplace_population_summary)
 R/laplace_sample.R                   | 62 +++-  (ensemble_note for population, population_map, attr)
 man/laplace_sample.Rd                |  9 +
 tests/testthat/test-laplace_sample.R | 92 +++-
 new: R/laplace_population_summary.R, man/laplace_population_summary.Rd,
      tests/testthat/population_diagnostics.json (copy of laplace-sample's fixture)
```

- **`laplace_sample()`:**
  - prints the note from design §7.3, with the counts read from the
    headers: "This is a population run: 2 populations of 6 interacting
    members, read as 12 chains. …";
  - sets `attr(fit, "population")` to `list(K, N, population, member)`,
    in the fit's chain order.
- **`laplace_population_summary(fit, variables = NULL)`** returns a data
  frame with `variable`, `mean`, `sd`, `rhat_nested`, `ess_population`
  and `ess_members`. It uses `posterior::rhat_nested`, `z_scale`,
  `ess_basic` and `ess_bulk`; no hand-written R-hat was needed.
- **Tests: 78 pass**, including an end-to-end DE-MC run.
- One existing assertion changed: the generic-ensemble case used
  `population` as its example kind, which now has its own message. It
  uses `scan` instead.
- Your untracked `laplace.lock` and `laplace.toml` there are untouched.

## 7. Notes for C3

- **Statistical validation of DE-MC and DE-MC-Z** belongs to C3. The C2
  fixtures (`tests/fixtures/population/demc.lapkernel`,
  `demcz.lapkernel`) are test fixtures, not shipped kernels.
- **`laplace sampler test` still reports ordinary R-hat and ESS** for a
  population sampler. Design §7.2 assigns the switch to nested R-hat and
  the population ESS to C3, and `diagnostics.rs` has both ready.
- **Example 7 (K = 4, N = 72)** is the benchmark for an expensive
  density.
- **Q38's two follow-ups** stand unchanged.

## 8. Highlighting tokens for laplace_tools

**Implemented** (C1 §6 proposed these; all confirmed, none renamed).

| Token | Kind | Where |
| --- | --- | --- |
| `uses` | contextual keyword, only in `kernel <name> uses population {` | `.lapkernel` header |
| `population` | contextual keyword after `uses`; and a section name (like `init`) | `.lapkernel` header; `.lapsampler` top level |
| `others`, `others_lp`, `n_others` | read-only context values (like `q`, `lp`, `dim`) | `.lapkernel`, **only** inside a `uses population` kernel |
| `shared_archive`, `n_shared_archive` | read-only context values | as above |
| `size`, `adapt`, `init_jitter` | setting names inside `population { }` | `.lapsampler` |
| `shared`, `per_member` | setting values of `adapt` | `.lapsampler`, inside `population { }` |
| `shared_archive` | nested settings block inside `population { }` | `.lapsampler` |
| `initial`, `thin`, `max` | setting names inside `shared_archive { }` | `.lapsampler` |

Grammar facts a highlighter can rely on:
- **`uses` and `population` are not reserved.** They are not in the
  `.lapkernel` keyword list, so `real uses = 1;` still checks (tested).
  Colour them only in the kernel header position.
- **The context names are special only in a `uses population` kernel.**
  Elsewhere they are ordinary identifiers: `vector[dim] others = q;`
  checks in an ordinary kernel and is a "cannot be redeclared" error in a
  population kernel (both tested).
- **`shared_archive` has two meanings by file type**: a context value in
  `.lapkernel`, a sub-block in `.lapsampler`.
- **`adapt` and `thin` have two meanings by section**: `adapt` is the
  combinator in `kernel { }` and a setting in `population { }`; `thin` is
  a `draws { }` setting and a `shared_archive { }` setting.

The symbol API for completion and hover (`laplace_sampler_syntax::editor`):
- `population_builtins()`: the five context values with signatures and
  docs, **separate from `builtins()`**, to offer only in
  `uses population` kernels;
- `population_settings()` and `shared_archive_settings()`: name, words,
  default (`"10 * d"` and similar) and doc for each;
- `POPULATION_DOC` and `SHARED_ARCHIVE_DOC`: hover text for the section
  and the sub-block;
- `sampler_sections()` now includes `population`.

**A behaviour change for the editor:** `check_lapsampler` can now return
**warnings (`Severity::Warning`) for a file that checks**: an archive no
kernel reads, or a kernel reading `shared_archive` with no archive. Until
now it returned only errors for a `.lapsampler`. A client that treated any
diagnostic as "does not check" should test the severity.

## 9. Commits

| Commit | What |
| --- | --- |
| `4af05a1` | step 1: syntax, checks, editor coverage, fixtures |
| `8edb635` | step 2: runner, shared adaptation, archive, output |
| `d042ac4` | step 3: nested R-hat, population ESS, `ess_members`; `--chains 1` warning |
| `e82d744` | docs: wiki (experimental), design §2.1 note |
| (this) | this report; `check_lapsampler` doc comment |

**STOP C2.** Next is Phase C3, on your go. Before then: the cmdlaplacer
diff (§6) to approve, and §3 to look over.
