# Sampler extensions — Phase A5 report: package-level shared functions

Branch `sampler-ext/phase-a5`, from the tip of `sampler-ext/phase-a4`
(`85670ae`, the commit of the updated plan). One commit per step (§5),
each verified on its own. Nothing pushed.

**Short version.**
- **A5 works.**
  - A `functions { }` block outside the kernel is shared with every kernel
    in the package, and a file may hold only such blocks
    (`kernels/common.lapkernel`).
  - Every check in the plan passes:
    - two kernels in one package call the same helper;
    - a kernel in another package cannot;
    - a duplicate name is a clear error, both across package files and
      between a shared function and a kernel's own.
  - Existing kernels and packages are unchanged: the 16 CSVs are
    byte-identical, and no fixture directory has shared functions (tested).
- **The compiler is untouched.** `laplace` itself never parses a
  `.lapkernel`, so everything lives in `laplace-sampler-syntax` and
  `laplace-sample`. One consequence: the compiler's `kernel_names` still
  lists a functions-only file, and the sampler side handles it (§1,
  "Functions-only files").
- **Decisions of mine, for review (§2):**
  - what "the package" is for a loose local file (its directory);
  - that a shared function may not call a kernel's own functions;
  - what the release gate does with a functions-only file.

## 1. The feature (A5.1)

```stan
// kernels/common.lapkernel: no kernel, only shared functions
functions {
  vector softabs(vector l, real alpha) {
    return select(l, l ./ tanh(alpha * l), 1 / alpha);
  }
}
```

Any kernel in `kernels/` may call `softabs`. A kernel file may also carry
its own `functions { }` block outside the kernel, and those are shared the
same way.

### Rules

- **The package** is the `.lapkernel` files in one directory.
  - For an installed kernel package that is its `kernels/`, loaded with
    `KernelPackage::load_kernel`. Messages name files
    `<package>/kernels/<file>`, never the cache path.
  - For a local file (`--sampler k.lapkernel`, a path in a `.lapsampler`,
    the editor) it is the file's own directory.
- **Private to the package.** No export across packages, as the plan
  specifies.
- **One function per name.** The following are check errors:
  - two package files defining one name:
    `shared function `scale` is defined twice in this package: here and at a.lapkernel:6:3`;
  - a kernel's own function with a shared function's name:
    `... is already a shared function of this package (common.lapkernel:6:3); a kernel cannot define its own: rename one of them`.
    There is no shadowing. The shared signature stays the one callers see,
    so a collision reports one error, not a cascade.
- **A shared function calls built-ins and other shared functions only.**
  It is checked once for the whole package, so it must not depend on one
  kernel's own functions. Calling one is an error at the call.
- **Errors name the file they are in**, at check time and at run time.
  The checker switches file per function, and the interpreter keeps a
  stack of the files of the functions it is running.
- **Merging.** After checking, the kernel's function list is: the
  package's shared functions (by file name), this file's, then its own.
  The interpreter runs that list unchanged.
- **Provenance.** The CSV's kernel hash covers every package file a kernel
  takes shared functions from: `full_source()` appends each one, with a
  marker line. A kernel with none hashes exactly its own file, as before.
- **A package file that does not parse** shares nothing. If the kernel
  then fails to check, the error ends with a note naming that file.
- **Cheap loading.** Sibling files without the word `functions` are not
  parsed at all.

### Functions-only files

A file of shared functions only is never a kernel:

| Where | What happens |
| --- | --- |
| `KernelPackage::kernels()`, `laplace sampler list`, the editor's kernel index | not listed |
| `pkg::common` in a `.lapsampler` | error: "is not a kernel: ... holds only shared functions" |
| `--sampler common.lapkernel` | error: "defines no kernel, only shared functions" |
| `laplace sampler check common.lapkernel` | `ok: ... (no kernel; shared functions for its package: softabs)` |
| `laplace sampler test common.lapkernel` | exit 0, "no kernel to test" |

The last row matters for releases. The release gate, in the compiler, runs
`sampler test` on every `kernels/*.lapkernel` the compiler's
`kernel_names` lists, which includes `common`. Passing it keeps the
compiler unchanged. A kernel that uses it is tested on its own anyway.

### Checks

| Plan check | Test (`laplace-sample/tests/shared_functions.rs`) |
| --- | --- |
| Two kernels in one package call the same shared helper | `two_kernels_share_a_helper`: `rw` and `rw2` both call `jump` from `common.lapkernel`, and `rw2` calls its own file's shared `twice`; both run 50 + 50 iterations. Also checked: a functions-only file is refused as a kernel, the installed-package listing, labels and errors, and provenance |
| A kernel in another package cannot | `another_package_cannot`: `unknown function `jump`` |
| A duplicate name is a clear error | `duplicate_names_are_errors`: across files (with both positions) and against a kernel's own function |
| Existing kernels and packages are unchanged | `kernels_without_shared_functions_are_unchanged` (every fixture's `full_source()` is its file); the 16-CSV byte-identical check; the full workspace suite |
| (more) | `shared_code_errors_name_its_file`: a type error, a call to a kernel's own function, and a run-time index error inside shared code are each reported in the shared file |

One message changed for existing files: a top-level syntax error. It now
reads ``expected `kernel` or `functions {` `` instead of ``expected
`kernel` ``. "End of file" is dropped from that list, since it is never
what was meant there.

## 2. Decisions to review

1. **"Package" = directory, also for loose local files.** It is the
   simplest rule that matches installed packages exactly. A side effect: a
   `.lapkernel` file in a project's top directory shares its top-level
   functions with every other `.lapkernel` there.
2. **Shared functions cannot call a kernel's own functions.** The plan did
   not say. Allowing it would make a shared helper check in one kernel and
   fail in another. This is the same rule `.laplacelib` follows: a library
   function cannot reach into its caller.
3. **A functions-only file passes `sampler test`.** The alternative was
   changing the compiler's `kernel_names`, which cannot parse a
   `.lapkernel`. That would need a lexical guess, or a parser in the
   compiler.

## 3. Editor coverage (A5.2)

- `check_lapkernel` checks the edited text against the package on disk,
  the other files of its directory. An error in a sibling's shared function
  comes back with that sibling's `file`.
- `editor::shared_functions(path, source)` lists every shared function the
  kernel can call, for hover, completion and go-to-definition. Each entry
  has:
  - `name` and `signature` (`real half(real s)`);
  - `file`, `line` and `column`;
  - `doc`, the `//` lines just above the definition.
- Editor test `shared_functions_in_the_editor`:
  - an unsaved kernel calls a sibling's helper;
  - the same text in another directory cannot;
  - a clash and a sibling's error are reported in the right files, with
    positions;
  - hover data and docs are correct;
  - a functions-only file checks.
- `lsp-integration.md` documents all of it.

## 4. Docs (A5.3), labelled experimental

- Wiki Level 3: a new section "Shared functions (experimental)", covering
  what a package is, every rule above, functions-only files and
  provenance. The table entry for `functions { }` is updated too.
- `kernel-functions.md`: the note on algorithm-specific helpers. A4's
  review note said shared functions did not exist yet. It now says a
  helper lives once per kernel package, as a shared function.
- README: the feature in short.
- `open-questions.md`: Q26 is marked implemented in A5.

## 5. Commits

| Commit | Step |
| --- | --- |
| `85670ae` | (on `phase-a4`) the updated plan, `docs/sampler/laplace_sampler_extensions.md` |
| `a268049` | A5.1 shared functions: grammar, checker, loading, runtime, provenance, CLI |
| `1db8fdc` | A5.2 editor coverage |
| `f9ec5a6` | A5.3 docs; the helper note |
| (this) | Report |

## 6. Verification

- At every commit: `cargo fmt --check`, `cargo clippy --all-targets -D
  warnings`, and the workspace tests on a clean checkout of the index.
  At the tip: 1090 passed, 0 failed, 39 ignored.
- Byte-identical: the 16 CSVs after `a268049` and at the tip.

## 7. Highlighting tokens for laplace_tools

| Token | Class | Where |
| --- | --- | --- |
| `functions` | block keyword (as inside a kernel) | now also at the **top level** of a `.lapkernel`, before or after the kernel, and alone in a file |

No new keyword. A grammar must accept a `.lapkernel` with no `kernel`
block, and a `functions { }` block outside it.

## 8. B1 showcase: the model survey (nothing compared yet)

The A4 review asked for the smallest axon model on which NUTS clearly
struggles. I have only measured NUTS; the comparison waits for "go".

**What there is to choose from.**
- The axon repository (`R/laplace-axon`, release 0.1.2) holds only the
  library, and nothing on this machine imports it.
- So the candidates are the README's examples that are complete models
  with simple data: 1, 2, 4, 5 and 7. Examples 3, 6, 8 and 9 need
  pharmacokinetic or ODE data, `reduce_sum`, or have no likelihood.
- All of them use simulated data: N = 200, P = 2, H = 8,
  y = sin(2 x1) + 0.5 x2^2 - 0.5 + noise (sd 0.3), standardised. The
  classifiers use a logit of 2 f.
- I built them against axon as a path dependency and ran NUTS once: 4
  chains, 1000 + 1000, seed 1.
- Files are in `ext-phase-a5/axon-survey/`: the data script, the summary
  script, the models and `results.txt`.

**ESS is measured on identifiable quantities.** The networks' weights have
sign and permutation symmetries, so R-hat and ESS on raw weights say
nothing (R-hat up to 2.1). The table uses lp__, the scales and the fitted
function values f instead.

| Example | Unconstrained parameters | Mean depth (max) | Divergences | Gradients per draw | Worst bulk ESS (identifiable) | Sampling s per effective draw |
| --- | --- | --- | --- | --- | --- | --- |
| 1: regression, `mlp1_tanh_block` (learned scale tau) | 35 | **8.22** (10; 1.9% at 10) | 3 | **431** | 1192 (lp__) | **0.165** |
| 2: classifier, fixed scales | 33 | 4.32 (6) | 0 | 25 | 1741 (lp__) | 0.007 |
| 4: deep residual classifier, L = 1 | 105 | 4.93 (5) | 0 | 30 | 1451 (lp__) | 0.024 |
| 7: regression, fixed scale | 33 | 6.43 (8) | 4 | 115 | **66 (f[98]), R-hat 1.05** | **0.77** |
| 5: own activation | — | — | — | — | does not initialize | — |

"Sampling s per effective draw" is the sampling time summed over the
chains, divided by the worst bulk ESS. Step sizes are 0.046–0.049 for
example 1, against 0.19–0.26 for 2 and 4.

**Recommendation: example 1.**
- It is among the smallest models (35 parameters).
- NUTS struggles there on exactly the criterion named:
  - tree depth 8.2, reaching the cap of 10;
  - 17 times the gradients per draw of the same-size classifier;
  - 24 times the time per effective draw.
- The cause is a funnel. The output weights are tau/sqrt(H) * v_raw with
  tau learned, which is the geometry a position-dependent metric
  (`metric = hessian`, SMMALA, the B1 kernels) is meant to handle.
- NUTS does get there in the end: lp__ ESS 1192 and R-hat 1.002. A
  comparison therefore measures cost per effective draw, against a correct
  reference.

**Example 7 is the alternative, and a different story.** It has a lower
depth but the worst mixing of the fitted function (ESS 66, R-hat 1.05).
That looks like chains sitting in different function-space modes. No
local metric fixes that; it would showcase ensembles (C1) rather than
B1.

**Example 5 does not initialize. This is an axon bug, not a sampler bug.**
- In axon 0.1.2, `layers.laplacelib:34`, the batch `affine(X, W, b)`
  returns `X * W' + rep_matrix(b', rows(b))`. It should be `rows(X)`.
- CmdStan's message: `add: m1 (200, 8) and m2 (8, 8) must match in size`.
- It works only when N = H. Axon's own networks do not call it, so only
  models that call `axon::affine` directly fail, as the README's example 5
  does.
- I have not touched the axon repository.

**Also found: laplace-sample hides the exception.** At a fixed init it
says only "the log density or its gradient is not finite at the given
initial values". BridgeStan's exception text, which CmdStan prints, would
have named the bug at once. This is a candidate small fix, not made.

**STOP. Waiting for "go" before Phase B1, and for the showcase model.**
