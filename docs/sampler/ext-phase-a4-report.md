# Sampler extensions — Phase A4 report: warmup-only state

Branch `sampler-ext/phase-a4`, from the tip of `sampler-ext/phase-a3`
(`e15c3e3`, after the A3 review follow-up). One commit per step (§6), each
verified on its own. Nothing pushed.

**Short version.**
- **E4 works.**
  - A `state` field tagged `@warmup` can only be written during warmup.
    A write after warmup stops the run with an error naming the kernel,
    the field and the iteration.
  - Growable arrays `array[] T` with `append` and `size` work in `state`,
    as locals, and in functions.
  - `is_warmup` and `iteration` are context values.
- **The reference kernel**, single-chain DE-MC-Z, passes the must-pass
  suite (4 seeds) and SBC. It needs random-walk-sized budgets (§2).
- **Byte-identical:** existing output is unchanged (16 CSVs, checked at
  each code commit and at the tip). Existing kernels check as before.
- **One step beyond the plan.** The first DE-MC-Z run took 5 minutes,
  because every step copied the whole archive. The fix is its own commit
  (§3). It removes copies E4 introduced, nothing more; it is not the
  general interpreter optimization that stays post-v1.
- **Three new open questions**, none blocking: Q32 (what `iteration`
  counts), Q33 (a checker warning for unguarded writes) and Q34 (chains
  with different frozen archives).

## 1. E4 (A4.1)

### What a kernel author writes

```stan
state {
  array[] vector[dim] archive @warmup;   // growable, starts empty
}
init {
  append(archive, q + std_normal_rng(dim));   // init runs before warmup
}
step {
  if (is_warmup) {
    append(archive, q);
  }
  int n = size(archive);
  vector[dim] z = archive[discrete_range_rng(1, n)];
  real first = archive[1, 1];                 // into an element
  ...
}
```

### The language

- **`array[] T`.** One index, any element type (`real`, `vector[dim]`,
  another array, a tuple).
  - It starts empty. `append(a, x)` adds at the end, `size(a)` is the
    length, `a[i]` is an element (1-based, bounds-checked), `a[i, j]`
    indexes into one, and `a[i] = x` / `a[i] += x` replace one.
  - The element type keeps its evaluated sizes. So an empty
    `array[] vector[dim]` still refuses a `vector[dim + 1]`, and the checker
    refuses `append(a, 1.0)` at the call.
  - An `int` appended to an `array[] real` is promoted, as in any
    assignment. A whole `array[] int` is not an `array[] real`.
  - Allowed in `state`, as a local, and as a function parameter or result.
  - Not allowed: a tuning value that is an array (it could not be `--set`),
    or bounds on an array. The second would need the bound re-checked at
    every `append`, which nothing asked for. Both are check errors with a
    reason.
  - `array` is **not a reserved word**. `array[] ...` cannot be an
    expression, because an index is never empty, so a variable called
    `array` keeps working.
- **`@warmup`**, on a `state` field only. On a tuning value or a local it
  is a check error saying why.
- **`is_warmup`** (int, 0/1) and **`iteration`** (int) are context values.
  - Like `q` and `dim`, they are reserved, and not allowed in a tuning
    default.
  - `iteration` is this kernel's own step count (Q32). It is 1 on the
    first step, warmup included, and 0 in `init { }`.
  - The two were on the registry test's "deliberately absent (post-v1)"
    list (Q11); they are off it now.
  - **Reserving them could break a kernel that declares either name.**
    None in this repository or in `laplace-nexus` does (searched).

### The runtime

- `InterpretedKernel` keeps a `Phase { is_warmup, iteration }`. The
  iteration grows at the start of every `step`, and `end_warmup` clears
  `is_warmup`.
  - The runner calls `end_warmup` exactly once per chain, also when warmup
    is 0, and every combinator forwards it. So every kernel of a
    `.lapsampler` leaves warmup together.
  - Nothing changed in the `Kernel` trait.
- **The write check** runs at the one place each kind of write happens:
  assignment, compound assignment, destructuring and `append`. Past
  warmup, a write to a `@warmup` field fails with:

  ```
  demcz.lapkernel:LINE:COL: kernel `careless`: `archive` is a @warmup field,
  written at iteration 16 after warmup ended. A @warmup field is frozen once
  warmup ends, so the draws come from one fixed kernel; guard the write with
  `if (is_warmup)`
  ```

  - Only the state field itself is guarded. A user function sees only its
    parameters, so a function local with the same name is not the field.
    The interpreter tracks the call depth to tell the two apart, and a test
    covers it.
  - The check is at run time, as E4 specifies. Q33 proposes a checker
    *warning* for writes not under an `if (is_warmup ...)`.

### Checks

| Plan check | Result |
| --- | --- |
| A write to a `@warmup` field after warmup raises the specified error | `tests/warmup_state.rs::a_write_after_warmup_is_an_error`: `append`, `=`, `+=` and a whole-array assignment each fail at iteration warmup + 1, with kernel, field and iteration in the message; with warmup 0 they fail at iteration 1; warmup alone runs |
| Growable arrays work in `state` and as locals | `arrays_fill_in_warmup_and_freeze`: a state archive gets exactly one entry per warmup step and none after; local arrays, nested arrays, `+=` on an element, `size`, `a[i, j]`; `is_warmup` is 0 and `iteration` counts 21, 22, ... after 20 warmup steps |
| (more) | `only_the_state_field_is_guarded`; checker test `warmup_state_and_arrays` (functions taking and returning arrays, and each new check error) |

## 2. The reference kernel: single-chain DE-MC-Z (A4.2)

`laplace-sample/tests/fixtures/demcz.lapkernel` implements ter Braak and
Vrugt (2008) on one chain, without the snooker update.
- The jump is `q + gamma (z[r1] - z[r2]) + e`, for two different archive
  entries among the last `window` (500). `gamma = scale * 2.38 / sqrt(2 dim)`,
  set to 1 with probability 0.1 for mode jumps, and `e ~ N(0, 1e-4²)`.
- `scale` adapts toward 0.25 acceptance with the ordinary
  `@adapt(step_size, target_accept = 0.25)`.
- The archive is seeded in `init` with `10 dim` points around the start,
  grows by the current point on every warmup step, and is frozen after
  warmup.
- Frozen, the proposal is one fixed symmetric mixture, so `propose(..., 0)`
  is exact.

| Check | Result |
| --- | --- |
| Must-pass suite (`demcz.test.toml`: 2000 + 40000 thinned 1:40; corr_gauss and eight schools 5000 + 100000, 1:100) | **pass** on seeds 1, 2, 3 and 20261123: every target, max \|z\| ≤ 2.98, R-hat ≤ 1.0028, min ESS 1271–3323 (`ext-phase-a4/suite.txt`) |
| SBC (1000 warmup, thin 40, 200 replicates) | **pass**, smallest p 2.5e-3 (tau) against the band 2.97e-5 (`ext-phase-a4/sbc.txt`) |
| Analytic standard normal (runs by default) | means within 0.02, variances within 0.02 of 1 (assertions at 0.1 and 0.15) |

**Finding: budgets.** At 1000 + 10000 draws thinned 1:10, nothing
converged on 3 seeds (R-hat 1.01–1.06, logged).
- Each chain freezes its own archive, so after warmup the four chains are
  four different exact kernels, and a chain whose warmup archive is poor
  mixes slowly for the whole run.
- That is the case for Part C's shared archive (Q34).
- The budgets in `demcz.test.toml` are RWM-sized, the same scale as
  `tests/rwm.test.toml`.

## 3. Arrays without copies (an extra commit)

The first suite run took **5 min 12 s**. The interpreter copied the state
into the step's scope and back on every step, and a variable read
(`archive[r1]`, `size(archive)`) copied the variable. With a
thousand-entry archive that meant three copies of a thousand vectors per
step.
- The state now moves into the step's scope and back. It is restored on
  an error too.
- Indexing a variable, and `size()` of an array variable, read it in place.
- Same draws, **2.0 s**. The 16 CSVs stay byte-identical.

This is deliberately narrow. The project's rule is no interpreter
optimization before v1. These copies were new with E4 and made its own
reference kernel unusable, so they were in scope. The general
copy-on-read for vectors and matrices (A3 §10, item 2) is untouched.

## 4. Editor coverage

- The registry is the editor's source, so `is_warmup`, `iteration`,
  `append` and `int size(array[] T a)` are listed with experimental docs
  automatically. The signature test learned `array[] T`.
- Two hover constants for what is not a built-in, both exported from
  `editor`:
  - `WARMUP_DOC` for `@warmup`;
  - `ARRAY_DOC` for `array[] T`.
- Editor test `warmup_state_in_the_editor`:
  - the fixture checks clean;
  - `@warmup` on a local is diagnosed at the tag (3:16);
  - a wrong `append` element is diagnosed at the call (6:5);
  - `array[2]` is a syntax error at its line;
  - the new built-ins are listed.
- `lsp-integration.md` lists all of it.

## 5. Docs, all labelled experimental

- Wiki Level 3, a new section "Warmup-only state (experimental)". It
  covers why the feature exists, `@warmup` and its error, arrays, and what
  `iteration` counts under `seq`, `repeat` and `mix`. It also describes
  the DE-MC-Z kernel and its budgets.
- The wiki's type list, its `state` row and its context table are updated.
  So is the old line "there are no arrays": fixed-K vectors still belong in
  a matrix, and a growing collection in an array.
- README: the feature in short, and the two newly reserved names.
- `kernel-functions.md`: `is_warmup`, `iteration`, `append`, and `size` on
  an array.
- `open-questions.md`: Q32–Q34 added; Q11's status updated.

## 6. Commits

| Commit | Step |
| --- | --- |
| `3da2f03` | A4.1 E4: `@warmup`, `array[] T`, `append`, `size`, `is_warmup`, `iteration` |
| `08914a4` | Moving the state through the step instead of copying it (§3) |
| `39bb502` | A4.2 DE-MC-Z reference kernel, test config, tests, logs |
| `7b07abc` | Editor coverage |
| `fefdbaf` | Docs |
| (this) | Report, open questions |

## 7. Verification

- At every commit: `cargo fmt --check`, `cargo clippy --all-targets -D
  warnings`, and the workspace tests on a clean checkout of the index.
  At the tip: 1082 passed, 0 failed, 39 ignored.
- The ignored tests for A4 (suite and SBC, which need BridgeStan) were run
  and pass. The logs are in `docs/sampler/ext-phase-a4/`.
- Byte-identical: the 16 CSVs against the A2 tip, after `3da2f03`, after
  `08914a4` and at the tip.

## 8. Open questions

- **Q32 (new):** `iteration` is the kernel's own step count, not the
  chain's. I recommend keeping that.
- **Q33 (new):** add a checker *warning* for a `@warmup` write outside an
  `if` that mentions `is_warmup`. I recommend yes, as the checker's first
  warning.
- **Q34 (new):** each chain freezes a different archive, which is why
  DE-MC-Z needs large budgets. I recommend recording it as Part C's
  motivating case.

## 9. Highlighting tokens for laplace_tools

| Token | Class | Where |
| --- | --- | --- |
| `array` | type keyword, **contextual**: only when followed by `[]` | `.lapkernel` declarations, function parameter and return types |
| `[]` (empty brackets) | punctuation, part of the type | right after `array` |
| `@warmup` | annotation (like `@adapt`) | after a `state { }` field's declaration, before `;` |
| `is_warmup`, `iteration` | built-in context values (like `q`, `dim`) | `.lapkernel` `step`, `init`, `functions` |
| `append` | built-in function | `.lapkernel` |

`array` must not be highlighted as a keyword elsewhere: it stays a valid
identifier. `size` was already a built-in. No new block.

## 10. Review follow-up

Follow-up commits on `sampler-ext/phase-a4`, each verified alone.

1. **`select(c, a, b)` and the vectorized SMMALA fixture** (`a5d9b2c`).
   - `select` is a general elementwise if:
     - a real `c` picks all of `a` or all of `b`;
     - a vector or matrix `c` picks element by element, with reals
       broadcast;
     - NaN counts as nonzero, as in `if`;
     - both branches are computed.
   - The fixture's `softabs` is now
     `select(l, l ./ tanh(alpha * l), 1 / alpha)`. On eight schools it
     takes 0.68 s instead of 1.00 s (−32%, 3 runs each). The suite and SBC
     pass (`ext-phase-a4/review-select.txt`). Its draws are identical; only
     the CSV's source-hash lines change.
   - There is no `softabs_metric` built-in. `kernel-functions.md` now says
     algorithm-specific helpers are kernel code and belong to kernel
     packages.
   - **Caveat:** package-level shared functions do not exist (Q26, kept out
     of scope at Phase 0). Until they do, each kernel file carries its own
     copy of such a helper.
2. **Q32** answered: `iteration` stays per kernel, documented under
   `repeat` and `mix` (`191fb40`).
3. **Q33** done, as the checker's first warning (`edfd9e7`).
   - A `@warmup` write in `step { }` outside an `if`/`while` that mentions
     `is_warmup` is a `Severity::Warning` in the editor, and a `warning:`
     line in `laplace sampler check`.
   - The kernel still checks. A guard inside a helper function is not seen,
     which is why it is a warning.
4. **Q34** recorded: C1 must cover a shared, population-wide `@warmup`
   archive next to `others` (`191fb40`).

At the tip: 1084 passed, 0 failed, 39 ignored. 16 CSVs byte-identical,
counting the two SMMALA CSVs against their new source hash.

**Highlighting tokens added:** `select` (built-in function). No keyword
and no syntax change.
