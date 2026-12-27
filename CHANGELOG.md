# Changelog

All notable changes to the laplace compiler are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project uses [Semantic Versioning](https://semver.org/).

This file tracks *compiler* releases (the `laplace` binary). A Stan library's
own versions are its business, tagged with `laplace release`.

## [Unreleased]

## [1.0.0] - 2026-12-27

The first stable release. Apart from one old file name that is no longer
read, it is laplace 0.7.2. **Update `laplace-jax` together with the
compiler.**

### What 1.0 means

- `.laplace`, `.laplacelib` and `.laplacetest` files, `laplace.toml`,
  `laplace.lock` and the `laplace` commands follow semantic versioning:
  what works in 1.0 keeps working in every 1.x.
- **Still experimental:** custom samplers (`.lapis`, `.lapsampler`, `laplace
  sample` and `laplace sampler`) and the JAX backend. They may change in a
  minor release, and the changelog says so when they do.

### Removed

- **`.lapkernel` files are no longer read** (breaking, announced in 0.7).
  Rename them to `.lapis`; nothing inside them changes. Every place that
  meets one, a command, a `.lapsampler`, a package, says so and names the
  new file.

### Upgrading

- A `laplace.toml` whose `laplace` requirement ends before 1.0, such as
  `laplace = "0.7"` or `"^0.7"`, is refused, and the message says what to
  write. `">=0.7"` keeps working.

## [0.7.2] - 2026-12-27

Faster starts on JAX, and wrong runs that no longer look right. No new
syntax. **Update `laplace-jax` together with the compiler.**

### Fixed

- **A target's functions are checked on the JAX backend.** A wrong index
  in one (`b[group[n]]` with a group the model does not have) read the
  nearest element, and the draws were wrong with no error. Now it stops
  the run and names the line, and so does an integer division by zero.
  The checks run at each chain's starting point and every 100 iterations,
  apart from the density JAX differentiates, so sampling is as fast as
  before. `laplace test` runs them too.
- A kernel's `while` condition is checked on the JAX backend, and an error
  in a `while` loop ends it.

### Changed

- **A run's files have their names only when the run is done.** Until then
  they are `<name>.csv.partial`, and stay so when it fails or is stopped,
  so half a run is not taken for a result. An earlier run's files of the
  same name are removed at the start, as they were before.
- **JAX runs start faster on a lot of data**: it goes to Python as bytes.
  A regression with 50,000 rows of JSON data takes 3 s instead of 8.
- **Another `--draws` or `--warmup` no longer compiles the kernel again**:
  about 2 s less on a GPU.

## [0.7.1] - 2026-12-27

Fixes and speed. No new syntax. **Update `laplace-jax` together with the
compiler**: 0.7.1 kernels need the 0.7.1 runtime, and say so.

### Fixed

- **A higher-order function could be compiled with the wrong function in
  it, with no error.** `lib::ap(x, g, f)`, for `ap(x, f, g)`, became
  `f(x) - f(x)`; and a function of yours that shares its name with a
  private one of the package was replaced by the package's. A template's
  or macro's `expr` argument had the same fault: `shift(2)` called the
  package's `shift` instead of yours. Names now resolve where they were
  written: in an `expr` argument, name the package (`lib::shift(2)`) to
  call its function. If you relied on the old behaviour, the build now
  stops with stanc's "function not found".
- **`/* ... */` comments are comments everywhere.** A quote, a brace, a
  URL or a `pkg::f(` in one could break the build.
- **Functions passed to Stan's own solvers** are renamed with the rest:
  `ode_rk45(rhs, ...)` and `reduce_sum(part_lpmf, ...)` inside a package,
  and `ode_rk45(lib::rhs, ...)` in a model.
- **A package's own density after `~`** (`y ~ my(m)` inside the package
  that defines `my_lpdf`), and `_lupdf` and `_lupmf` of a package's
  density, inside it and as `lib::my_lupdf(...)`.
- Higher-order functions ending in `_rng`, `_lp` or `_jacobian` keep the
  suffix on their copies, so stanc accepts them.
- A package call among a higher-order call's arguments,
  `lib::ap(lib::h(x), g)`, was left as written, which stanc rejects.
- A package function can return a `tuple(...)`.
- A UTF-8 byte-order mark at the start of a file no longer reaches stanc.
- **`CXXFLAGS=-march=native` no longer crashes the sampler** ("double free
  or corruption"): each set of compiler flags gets its own copy of the
  object every model links. A changed `STANCFLAGS` rebuilds the model.
- A Lapis function that calls itself without end is an error naming the
  function; it used to abort the process with every chain in it. Recursion
  can also go about four times as deep as before.
- **The JAX backend checks what the CPU backend checks.** An index of a
  vector or matrix out of range was moved to the nearest element, and a
  value outside its declared `<lower=, upper=>` was accepted, so a wrong
  kernel gave wrong draws with no error. Both now stop the run and name
  the place in the kernel, in functions too. So does integer division by
  zero. **A kernel with such a mistake, which ran on JAX before, now
  stops.** Not checked: the condition of a `while`, and the functions of
  a `target { }`.
- `stat("name", x)` writes its `stat_name__` column on the JAX backend
  too.
- `inv_logit` and `Phi` take an integer on the JAX backend.

### Changed

- **Large builds are faster**: a package of 1,600 functions builds in
  50 ms instead of 2 s. The compiled Stan is the same.
- **`.lapis` kernels run faster on the CPU**, with the same draws: about 2x
  for loops over the parameters, more with a dense metric, and nearly 10x
  for a kernel that keeps a long archive. Reading `q[i]` or assigning
  `v[i]` no longer copies the variables around it.
- **A JAX run that was done before starts without compiling**: 2 s
  instead of 6 for a short run. The compiled programs are kept in
  laplace's cache folder, readable only by you and at most 512 MB. Set
  `JAX_COMPILATION_CACHE_DIR` for a folder of your own, or
  `JAX_ENABLE_COMPILATION_CACHE=false` for none.
- **Writing a CSV is about twice as fast**, with the same bytes.
- Clearer errors for `lib.f(x)` (write `lib::f(x)`), for a `[package]`
  header in laplace.toml, and for a copy of a higher-order function whose
  name another function already has.

## [0.7.0] - 2026-12-23

The consistency release: the language changes 1.0 needs, so that 1.0
itself changes only documentation.

### Added

- **Lapis files import packages**: `library { import feats }` at the top
  of a `.lapis` file, then `feats::f(...)` in its functions, its kernel
  or a target's functions. A file can import model and kernel packages,
  and call their `pub` functions. A project file imports the project's
  direct dependencies. A package file imports its own `[dependencies]`,
  which a kernel or model package may now have (a Stan function library
  among them is refused). Scope is per file, as in `.laplace`: a
  dependency of a dependency is not in scope. `import feats@1.2.0`
  asserts the locked version. Each imported package is loaded once, with
  its functions named `feats__f`, the compiler's own mangling, on the CPU
  and in the JAX lowering alike; the files are part of the run's
  provenance. `laplace test` in a model package takes the dependencies
  from the package's own `laplace.lock`, and its coverage counts only the
  package's own functions. The editor finds the project above the file.
- **Lapis has Stan's remaining operators**: `A'` (transpose of a
  matrix), `c ? a : b`, `i %/% j` (integer division, truncating as int
  `/` does), `x .^ y` (elementwise power, a real broadcasts), `A \ b`
  (`mdivide_left`) and `B / A` for matrices (`mdivide_right`), with
  Stan's precedence. `? :` evaluates only the branch taken on the CPU, as
  Stan does; JAX evaluates both (as `select`), so a random draw in a
  branch is an error there, and in a target the rule is to guard inputs
  (`log(c ? x : 1)`), not outputs. Every one of these was an error before,
  so no expression changes meaning.
- **Slices**: `v[a:b]`, `v[a:]`, `v[:b]`, `M[a:b, c:d]`, `M[:, j]`,
  `M[a:b, j]`, `M[a:b]` (rows) and `xs[a:b]` on arrays, read and assigned
  (`v[2:3] = w;`, `M[:, j] += x;`, sizes checked). Bounds are inclusive
  and 1-based; `b < a` is empty, as in Stan. Under `: jax` a slice's
  bounds must be fixed for the run (`segment(v, i, n)` takes a fixed
  length from a changing start).
- **Fixed-size arrays, `array[N] T`**: exactly N elements from the
  declaration on, filled by index; `append` is an error (`array[<= N]`
  grows). Function signatures stay `array[] T` and take both. In a
  `target { data { } }`, `array[N] T y;` is checked against the data like
  `vector[N]`; `array[] T y;` still takes its length from the data.
- **`crossprod(A, B)` = `A' * B` and `tcrossprod(A, B)` = `A * B'`**, a
  laplace extension (Stan's are unary), sizes checked.
- **Batched matrix products** over a stack of matrices, `array[B]
  matrix[M, K]`: `batch_multiply(A, B)` is `A[i] * B[i]` (either side may
  be one `matrix` shared by all, or `B` an `array[] vector`),
  `batch_crossprod(A, B)` is `A[i]' * B[i]`, and `batch_transpose(A)` is
  `A[i]'`. On JAX each is one batched product. A laplace extension: Stan
  writes the loop. Two arrays of different length are an error when it
  runs, on both backends.
- **Constrained parameters in a `target { }`**: `simplex[K]`,
  `ordered[K]`, `positive_ordered[K]` and `cholesky_factor_corr[K]`, and
  `<offset=..., multiplier=...>` on `real`, `vector` and `matrix`, with
  Stan's transforms and Jacobians. An offset or multiplier may read real
  parameters declared before it, so `vector<offset=mu, multiplier=tau>[J]
  theta;` is the non-centred hierarchical model (a bound still reads data
  only). The function receives a plain vector, or a matrix for the
  Cholesky factor, and the draws are the constrained values under Stan's
  names. They are for `parameters { }`; arrays of them, and Stan's other
  constrained types, are errors that say so.
- **Three more densities in Lapis**, on the CPU and on JAX:
  `dirichlet_lpdf(theta | alpha)`, `lkj_corr_cholesky_lpdf(L | eta)` and
  `ordered_logistic_lpmf(k | eta, c)`, the usual ones for the constrained
  parameters above. Values and gradients are Stan's.
- **Data as NumPy arrays.** `--data` (of `laplace sample`, `laplace
  sampler check` and `laplace posterior`) takes an `.npz` or a directory
  of `.npy` files as well as JSON: one array per variable, in Stan's index
  order (`array[J] vector[K]` is `(J, K)`). An `int` needs an integer
  dtype. A missing array, a wrong dtype or a wrong shape is an error
  naming the variable, its declared type and the array. On the JAX backend
  NumPy loads them (a directory memory-mapped) and the numbers never pass
  through text; for a Stan model they become JSON in memory, so there it
  is a convenience, not a speed-up. The draws are those of the JSON run.
- **Draws as one `.npz`: `laplace sample --output-format npz`** writes
  `<model>.npz`, each variable an array of shape `(chains, draws, ...)`
  and each sampler column one of `(chains, draws)`, with the CSV header's
  contents and the adapted tuning in `_provenance.json`. The same run is
  the same bytes. CSV stays the default, and is what cmdstanr and
  `laplace posterior` read.
- **`laplace sample --variables mu,sigma`** saves only those variables
  (whole ones), plus `lp__` and the sampler's columns, in either format; an
  unknown name is an error that lists the model's. A `posterior quantities`
  block still runs on every variable. `laplace posterior` on a cut-down
  file names what is missing.
- **A summary after every `laplace sample` run**, on stderr: the largest
  rank-normalised R-hat and the smallest bulk and tail ESS, with the
  variables they belong to, divergences, and draws at NUTS's tree-depth
  limit. R-hat above 1.01, ESS below 100 per chain and any divergence are
  warnings. `--quiet` drops the line, not the warnings. A population run
  compares its populations (nested R-hat, population ESS).
- **The CSV header says what `lp__` is**: `stan (constants dropped by ~)`,
  `target (constants included)`, or `batch estimate (50 of 2000)`, so the
  same model's `lp__` from the two backends is not compared by mistake.
- **`--set <label>.<name>=<value>`** changes a labelled kernel line of a
  `.lapsampler` (`block(sigma, tau) as sc` takes `--set sc.step_size=0.1`;
  a line without `as` is labelled by its parameters, or `rest`). A plain
  `--set name=value` still changes the first kernel.
- **`laplace new library <name>`** scaffolds a function library:
  `laplace.toml`, a `.laplacelib` with one documented `pub` function, and a
  test that covers it.
- `v'` on a vector, `M[i]` and `M[i, a:b]` are errors that say why
  (kernels have no `row_vector` yet) and what to write instead; `^` on a
  vector suggests `.^`.

### Changed

- **`laplace posterior --draws` is now `--csv`** (breaking). `--draws` is
  a number in `laplace sample` and was a list of files here. The old
  spelling is gone, not an alias.
- **A `uses batches` kernel starts on a batch** (`sgld`, `sghmc`). The
  starting `lp` and `grad` were computed on the full data, which is slow
  or fails on data that only fits in batches, and made the first gradient
  a different estimator from every later one. They are now the estimate
  on one batch, which `log_density_grad_batch` in `init { }` reads too, so
  nothing evaluates the full data. The same seed gives different draws
  than in 0.6. A starting point whose estimate is not finite is an error
  that names the batch. `init { optimize }` with a batched target says why
  it cannot run.
- **The `.lapkernel` language is now called Lapis, extension `.lapis`.**
  "Kernel" was a working name, and already too narrow: the same language
  writes a model package's functions. Every file laplace writes or
  scaffolds (`laplace new kernel`, `laplace new model`) is `.lapis`, and
  the shipped kernels are `rwm.lapis`, `mala.lapis`, `sgld.lapis`, ...
  The `kernel` keyword, the `kernels`/`models` package kinds and the
  `kernels/` and `models/` directories keep their names: they say what a
  file holds, not its language.
- **`.lapkernel` files are still read, until 1.0,** with a warning naming
  the file to rename: as `--sampler`, on a `.lapsampler` kernel line, as a
  `target { }` function file, as a file beside a kernel whose shared
  functions it reads, and inside a kernel or model package (also from
  `laplace release`). A package with both `mala.lapis` and a leftover
  `mala.lapkernel` uses the `.lapis` file. laplace 1.0 reads `.lapis` only.
- **A model package exports its `pub` functions only** (breaking). As in
  a `.laplacelib`, functions in `models/*.lapis` are private unless written
  `pub real f(...)`; `log_density = pkg::f(...)` naming a private one is an
  error that lists the public ones, and `laplace doc pkg` lists only those.
  Private helpers still run inside the package. `laplace release` refuses a
  model package with no `pub` function, and raises a kernel or model
  package's `laplace` requirement to `>=0.7` (older compilers neither find
  `.lapis` files nor parse `pub`). `laplace new model` writes `pub`.
  `laplace new kernel` and `laplace new model` write that requirement.
  `pub kernel` and `pub` on a kernel's own function are errors saying why;
  in project-local files `pub` is accepted and changes nothing.
- **Lapis names start with a letter and do not contain `__`**, as in
  `.laplace` and `.laplacelib`: `__` is reserved for names laplace
  generates. Every declared name is checked, with a suggested rename.
- **One doc-comment syntax.** Lapis functions and kernels read the
  `.laplacelib` tags (`// @laplace`, `@brief`, `@param`, `@return`,
  `@example`, `@math`), and `laplace doc` shows them as it does for a
  library. A `/** ... */` block works as it does there. Plain `//` and
  `///` comments above a function still work as its description; a kernel's header doc is the tag run after `@laplace`.
- **`import pkg@X.Y.Z` in a `.lapsampler` is an assertion**, as in a
  `.laplace` `library { }` block: the lock must pin exactly that version,
  or loading fails with the same message. An `@` version that is not exact
  semver is an error.
- **Clearer messages for arrays in a `target { }`**: a parameter cannot
  be an array in this release (help: a vector or matrix), and a capacity,
  `array[<= N]`, is for a kernel's arrays (a target's data is `array[]` or
  `array[N]`).

### Fixed

- **float32 runs no longer refuse valid probabilities.** The checks that a
  vector sums to 1 and that a matrix is symmetric used Stan's 1e-8, which
  is below float32's rounding, so `categorical_lpmf(k | softmax(x))` could
  be `-inf`. In float32 they now allow 1e-5.
- **`size(a)` of an `array[N]` counts as fixed for the run on JAX**, and so
  does `size(a)` of an array a target's function takes: it can size a
  vector or another array, and a loop over it can be differentiated. In a
  batched target it is the batch's length.
- Numbers read from JSON data are the nearest double. Some were one unit
  in the last place beside it.
- On JAX, assigning an array of another length to an `array[N]` field of a
  kernel's `state { }` is an error, as on the CPU.

## [0.6.0] - 2026-12-19

`posterior quantities` (experimental): a last block that runs once over
the whole posterior, so decisions, summaries and other whole-posterior
computations live in the `.laplace` file instead of an R or Python script.
Also the fixes for the rough edges found while writing the website
documentation; several change compiled output or results, and are marked
**(output)**.

### Added

- **`posterior quantities` (experimental).** A last block
  that runs once over the whole posterior: inside it, every parameter,
  transformed parameter and generated quantity is an array over draws, and
  `@lp` is the log density of each draw. `laplace build` writes it as a
  second plain Stan program, `build/<model>.posterior.stan`, with a
  manifest, `build/<model>.posterior.json`; the model's own `.stan` is
  unchanged. `laplace posterior <manifest> --draws <csv>... --data <file>`
  runs it with CmdStan over stage 1's draws (any CmdStan-shaped CSV:
  CmdStan, cmdstanr, CmdStanPy, `laplace sample`) and writes the results as
  JSON (`--thin`, `--seed`, `--emit-data-only` to run stage 2 elsewhere).
  `laplace sample` runs it by itself, through BridgeStan, and writes
  `<output dir>/<model>-posterior.json`.
  A library can ship whole-posterior post-processing: a template may have a
  `posterior quantities { }` piece, and a macro may target
  `in posterior quantities` (`@lp` is allowed there, and only there). A
  whole-posterior method itself is an ordinary function over
  `array[] real` and friends, tested with `.laplacetest` like any other.
  `laplace release` adds `laplace = ">=0.6"` to a package that uses either,
  so older compilers stop at the version gate. The compiler, laplace-sample
  and laplace-jax are 0.6.0.
- `laplace remove <pkg>` drops a direct dependency and re-locks with
  nothing else moving. `laplace update` without a package updates
  everything, and `laplace update <pkg>` accepts any locked package, also
  one another library brings in. Both print what changed in the lock.
- `laplace doc` shows templates and macros: `laplace doc <pkg>` lists them
  under their own headings, and `laplace doc <pkg>::<name>` prints how to
  write it (`@use ...;` or `@expand ... : stmt in <blocks>`) and its
  `@laplace` comment. `docs.json` gains `items` (format 3).
- `laplace doc <pkg>` works in the package's own folder.
- `build --validate`: each stanc error line laplace can place gets a note
  naming the line of the `.laplace` file; the model's own folder is an
  include path, and CmdStan's `bin/stanc` is found without `LAPLACE_STANC`.
- `.lapsampler`: the population kernels `demc` and `demcz` are built in by
  name (`rest : adapt(demc());`), CPU backend.
- SBC measures the effective sample size of the kept draws ("kept ESS").
  Dependent draws give `INCONCLUSIVE` with the `--sbc-thin` to try, not
  "does not target the posterior".
- `laplace sample` reads its CSVs back: a non-finite `lp__` or a value
  beyond 1e100 fails the command; a chain or population member that moved
  in under 1% of its draws is a warning.
- `laplace release` warns about unknown doc tags and `@param` names the
  function does not have; `laplace init` adds `/build/` to `.gitignore`.
- `--set name=value` works with a `.lapsampler`: it changes the first
  kernel in the file (a note says so when there are several), and is
  recorded in `laplace_settings` (` set:name=value`).
- `.lapkernel`: multiple indexing, `v[idx]` with an `array[] int idx`
  variable: the elements of a vector at those positions (Stan's `a[group]`
  for hierarchical models). A read only. CPU backend and targets (one
  gather on JAX, differentiable); refused in a `: jax` kernel, whose arrays
  change length. In a target an index out of range is clamped, not an
  error: declare the data's bounds (`array[] int<lower=1, upper=J>`).
- `.lapkernel`: `print(...)` writes one line to stderr each time it runs,
  for debugging (CPU backend; dropped on JAX, with a checker warning in a
  `: jax` kernel). **(output)** Every name a kernel reports with
  `stat("name", v)` is a CSV column `stat_<name>__`, after the sampler
  diagnostics, NaN where a step did not report it (CPU backend).

### Changed

- `laplace add` (and `update`, `install`) checks a function library the
  way a build would before it is cached: `exports` naming a `.laplacelib`
  item, `pub` on only some overloads, and an import missing from the
  library's `[dependencies]` are refused there, and nothing is locked.
  They used to pass `add` and fail the next `laplace build` (rough
  edge 70).
- `@expand pkg::macro(...)` must end with `;`, as `@use` already had to
  (rough edge 65). A missing `;` is an error with its location and a
  `help:`. The parse errors of `@use` and `@expand` lines (such as
  "`@use` inside a block") now say where they are.
- **(output)** `sgld` and `sghmc` precondition by the mean *squared*
  curvature from warmup (they exploded on a neural network; regression
  results are unchanged).
- **(output)** A shared archive raises its `thin` so that `max` entries
  cover the second half of warmup (a small peak could vanish).
- **(output)** CSV: CmdStan's timing block (zeros) and the `algorithm` /
  `max_depth` keys, so CmdStanPy reads the files; `# laplace_settings` says
  `adapt:false` for a kernel with no `@adapt` tag.
- `laplace install` stops when laplace.toml lists dependencies and there is
  no lock; `install` and `build` warn when the lock no longer matches
  laplace.toml (nothing is re-resolved).
- A path package's checksum leaves out its top-level `build/` (git and
  registry checksums are unchanged).
- `laplace release` may tag the version laplace.toml already has, once
  (a first release of 0.1.0); it prints "would ..." in a dry run and
  "done: ..." after the work.
- Doc comments: tags match whole words, `@returns` = `@return`, every
  `@example` is kept, an unknown tag starts nothing.
- `laplace test`: public `_lp` functions are left out of coverage (they
  cannot run in a test); `@use`/`@expand` in a test say they are not
  supported yet.
- A new kernel package's test file uses `draws = 100000, thin = 100`, so it
  passes its own tests.

### Fixed

- Declarations of `column_stochastic_matrix` and `row_stochastic_matrix`
  (laplace listed them as `stochastic_column_matrix` /
  `stochastic_row_matrix`, which are not Stan's names) and of
  `sum_to_zero_matrix`, and statements declaring several names
  (`real a, b;`), are now recognised: name collisions with template and
  macro expansions are caught for them.
- `laplace sample` on a `.stan` file whose name has a `.` before the
  extension (`my.model.stan`) failed to build; BridgeStan cut the name at
  the first dot.
- `laplace sample` failed to build any model when `HOME` was written with
  `..` in it ("compiler wrote ... instead of the expected library").

- `laplace publish` names the tag when the released `laplace.toml` has
  no `license` or `authors` ("laplace.toml at tag 1.0.1 has no
  license"). When the working copy has them but the tag does not, it
  says that the tag is what gets published and suggests `laplace release
  patch`; it used to say only "laplace.toml has no `license`", next to a
  `laplace.toml` that has one (rough edge 71).
- `laplace doc` on an undocumented template or macro says "this template"
  or "this macro", not "this function" (rough edge 69).
- `laplace sampler list` lists `demc`, `demcz`, `sgld` and `sghmc` with
  their tuning values and what they need, and `laplace sampler doc
  <kernel>` documents them; both used to know only nuts, rwm, mala and hmc
  (rough edge 68).
- Mistakes in a library added with `--path` are reported in its own
  folder (`--> ../lib2/lib2.laplacelib:2:21`), not in the cached copy
  under `~/.laplace/path-packages/`, where an edit is lost on the next
  build (rough edge 67). Provenance comments are unchanged.
- `pkg::name(` calls to a function the package does not have, or to a
  package the model does not import, now say where the call is and what
  to do (rough edge 66).
- `laplace.toml` messages (rough edge 63): `laplace = "0.4"` on a newer
  compiler said "update the compiler"; it now says that a bare range means
  `^0.4` and suggests `laplace = ">=0.4"`. A wrong key in a dependency
  table (`{ path = ..., tag = ... }`) names the key instead of "did not
  match any variant of untagged enum Dependency", and `{ version = "1.2" }`
  says to write `"1.2"`. A package `version` with fewer than three numbers
  is an error naming its laplace.toml. Unknown top-level keys are a
  warning with a "did you mean". The first `laplace add` into a new
  laplace.toml writes inline dependency tables, like every later one.
- JAX targets: a loop over a data array (`for (n in 1:size(group))`)
  failed with "Reverse-mode differentiation does not work for
  lax.fori_loop with dynamic start/stop": a data array's length is now
  static. A `.lapsampler` with a `target { }` no longer gets the
  CPU-backend note that `mala()` does not adapt (a target runs only on
  JAX, where it does).
- A target's `simplex[3] p` (or another of Stan's constrained types)
  said "syntax error: expected a type"; it now names the type and says
  what a target has. "`day` is a array[] real" reads "an array[] real".
- `laplace doc <pkg>` and `laplace doc <pkg>::<name>` work in a kernel or
  model package's own folder, as they already did for a function library.
- `laplace sampler check` on a `.lapsampler` with a `target { }` sums up
  the target (both halves of a batched one) instead of asking for
  `--model` to check blocks against. A batched target with a mistake no
  longer adds "sgld uses batches: ... this sampler has no target".
- The CSV header of a batched target names both halves and the batch size
  used (`# laplace_target = prior + lik, batches of 50 (...)`), not only
  the prior, so a run can be repeated from its files.
- Every command-line argument has a help text, and the help no longer
  says "local registry" (`laplace add` resolves from the package index),
  "(BridgeStan backend)" for `laplace-sample`, or internal plan names.
  `--backend` lists sgld and sghmc among the JAX kernels.

- **(output)** Code in front of `@expand` on the same line was silently
  deleted; it is now an error.
- **(output)** A forward declaration directly above its definition was not
  mangled; a higher-order call inside another one's arguments was not
  rewritten.
- Duplicate templates, macros and higher-order functions, and a repeated
  element of an `each` list, are refused instead of one being ignored.
- Higher-order `_lpdf`/`_lpmf` functions split their arguments at `|`;
  `~` on one and binding a density are refused with a help.
- Comments inside `@use`/`@expand` lists and between template pieces.
- `init { optimize }`: NUTS starts at an exact peak; L-BFGS retries a step
  that lands on `-inf`.
- `.lapkernel`: a warning when one scalar `_rng` draw is added to a vector;
  a missing `;` is reported at the line that lacks it; a tuning default
  outside its own bounds is an error.
- Laplace syntax where it means nothing is refused instead of copied out:
  a second `library { }`, spaces around `::`, `pub` or `@template`/`@macro`
  in a `.laplace`, a misspelled `pub`, `@use` inside a block or without
  its `;`, a Stan keyword as an `ident` argument, a name inside
  `func(...)` brackets.
- Packages say which files are read: a `.stan` file with `functions { }`
  and `.stanfunctions` / subfolder files are named; an `exports` entry
  that is not found says what was read.
- Clearer messages: a repeated import, a template or macro written as a
  call, version conflicts (with a help), a package added under the wrong
  name, a private item of a `.stan` package (`exports`, not `pub`), errors
  in a `--path` library name the author's file, a missing `laplace-sample`
  (the `cargo install --git ... --tag` command), and the `.lapsampler`
  checker (unknown sections, `block(a[1])`, `nuts` without brackets,
  `rest as ...`, empty `seq()`, no design-note codes).
- `sampler check` catches `metric = hessian` without a dense-metric kernel
  and a `shared_archive` reader without `shared_archive { }` (both used to
  fail only at run time), and notes that `rwm()`/`mala()`/`hmc()` outside
  `adapt()` keep their step size.
- A library of templates only no longer leaves an empty `functions { }`.

## [0.5.0] - 2026-12-09

The JAX backend: kernels marked `: jax` run on JAX (`laplace sample
--backend jax`), against a model written as lapkernel functions and bound
by a `target { }` in the `.lapsampler`, including model packages, float32
and minibatch targets with the SGLD and SGHMC kernels.

### Added

- `.lapkernel`: a growable array can declare a **capacity**,
  `array[<= N] T`: the most elements it may ever hold. `N` is an `int`
  evaluated when the array is declared, so it may name a tuning value and be
  raised with `--set`. Appending past it, or assigning an array with more
  elements, stops the run with an error naming the kernel, the array and the
  capacity. Nested arrays take one at each level. This is step 0 of the
  planned JAX backend, which needs fixed-size buffers; the meaning is the
  same on both backends.
- `laplace sampler check` and the editor warn about a growable array
  declared without a capacity. It keeps working on the current backend; the
  JAX backend will require one.
- `.lapkernel`: `kernel name : jax { ... }` marks a kernel for the planned
  JAX backend (step 1). The checker then holds the kernel, and every
  function it reaches, to the rules that let it compile under JAX: every
  shape fixed for the run (sizes, array capacities, and the shape-giving
  arguments of built-ins such as `rep_vector(x, n)`), a capacity on every
  growable array, no recursion, and no population kernels yet. A marked
  kernel runs on the current backend exactly as an unmarked one.
- Experimental (JAX step 2): `laplace-sample sampler emit-jax <kernel>`
  compiles a kernel marked `: jax` to a readable Python module, and the new
  Python package `laplace-jax` (in `laplace-jax/`, released at the
  compiler's version) runs it: many chains at once under `jit` and `vmap`,
  on a log density written in JAX. Control flow becomes `lax.cond` /
  `fori_loop` / `while_loop`, every random call gets its own key in source
  order. Warmup adapts `@adapt(step_size)` (toward the acceptance rate or a
  reported statistic) and `@adapt(metric)` (diagonal or dense) with the Rust
  backend's algorithm, per chain: Stan's dual averaging and windows; the
  two backends' adapted step sizes agree within a few percent. `break` /
  `continue` and growable arrays lower too; the Rust backend's run-time
  errors (an array full or indexed out of range, a `@warmup` field written
  after warmup) stop a JAX run after it with the same message, the place
  in the kernel, the chain and the iteration. Not lowered yet, each a clear
  error: an early `return` in a function, and writing an array inside a
  function.
- Experimental: `laplace sample --backend jax --target file.py:fn --sampler
  <rwm|mala|kernel.lapkernel>` runs every chain at once in JAX on a JAX log
  density (the module names its parameters with `PARAM_NAMES` or gives
  `DIM`), and writes the same CmdStan-style CSVs as the CPU backend, plus
  a `# laplace_backend = jax (...)` line with the JAX version, device and
  precision. Same seed, device type and JAX version: byte-identical files.
  The draws stream off the device in stretches while the next stretch
  runs. Python: `$LAPLACE_PYTHON`, else `python3`, with `laplace-jax` at
  the compiler's version. The shipped `rwm` and `mala` twin kernels are now
  marked `: jax` (no change on the CPU backend). Stan models and
  `.lapsampler` files came in later steps (below).
- JAX backend: `n_grad__`, `n_logp__` and `n_hess__` count the evaluations
  JAX really made, with the CPU backend's rule under `--thin` (a kept row
  carries the dropped iterations' cost). The CPU backend gets repeated
  evaluations free from its cache; the JAX emitter instead reuses what it
  can prove it already has: the target at `q` (the state now keeps the
  gradient when the step evaluates one at `q`, and the Hessian when it
  evaluates `log_density_hessian(q)`), at an evaluated proposal, and at
  the point a stepping loop carries (`(q1, p1, lp1, g1) = leapfrog(q1,
  ...)`). Every test kernel now costs on JAX what it costs on the CPU
  backend, or less: a step-by-step leapfrog loop used to cost twice the
  gradients, and SMMALA two Hessians a step instead of one.
- JAX backend: float32 as an explicit opt-in. A kernel declares it
  tolerates single precision with `kernel k : jax(float32) { ... }` (the
  checker refuses it for HMC-style kernels, which call `leapfrog`, and any
  other word in the parentheses), and a run asks for it with
  `--precision float32`; neither alone switches anything. The precision is
  recorded in the `# laplace_backend` header line, and values are printed
  as the float32s they are (`0.42078963`). Consumer GPUs run float64 at
  1/32 to 1/64 of their float32 rate: on a laptop RTX 4050 a vectorized
  gradient runs about 9x faster in float32. The shipped `rwm` is now
  `: jax(float32)`; `mala` stayed float64 only until step 8 (below). In Python:
  `laplace_jax.use_precision("float32")`, set once before building the
  target (its arrays then become float32 too). The emitted helpers are
  `_rt.real` / `_rt.integer` (were `_rt.f64` / `_rt.i64`).
- JAX backend: `@adapt(trajectory_length)` (E6), as on the CPU backend:
  Stan's windows over the first 90% of warmup, then the last 10% sets `L`
  from the single-chain ESS of its draws (BlackJAX's rule), per chain. The
  JAX ESS matches BlackJAX's own values to 1e-9, and MCLMC's adapted step
  size and `L` agree with the CPU backend's. The CSV gets the CPU
  backend's `# laplace_trajectory_length = ...` line. Every kernel the
  repository ships now lowers to JAX.
- JAX backend: every kernel-language built-in now lowers, the 40
  distribution built-ins included (18 `_rng`, the `_lpdf` / `_lpmf` /
  `_lcdf` / `_lccdf` functions). Densities agree with the CPU backend to
  about 1e-15 on fixed inputs, support boundaries included; random numbers
  come from JAX's generators and agree in distribution (20,000-draw CDF
  comparisons). As documented for the JAX backend, an invalid parameter,
  an error on the CPU backend, gives NaN.
- JAX backend, conformance (step 4). **Stan models** run on `laplace
  sample model.stan --backend jax`, through BridgeStan on the CPU, with a
  warning that there is no speedup: the path exists to test kernels.
  `laplace_jax.stan` loads the library laplace compiled (`ctypes`, no
  Python package needed) and evaluates exactly what the CPU backend does
  (bit for bit); a gradient is one BridgeStan call. The draws come back
  unconstrained and laplace constrains them, transformed parameters and
  generated quantities included, with the CPU backend's gq streams. A
  model's `print` can no longer corrupt the frame stream: the runtime
  moves its frames off file descriptor 1.
- `laplace sampler test <kernel> --backend jax`: the reference suite on the
  kernel's JAX twin (rwm, mala, or a `.lapkernel` marked `: jax`), every
  chain at once, the models through BridgeStan; with `--sbc N`, one run
  where chain *r* is replicate *r* (`laplace_jax.per_chain`: a target can
  take the chain's index). Both pass and fail exactly where the CPU backend
  does: mala passes both; rwm's SBC needs `--sbc-thin 40` on either
  backend; a kernel without its Metropolis-Hastings correction fails both.
  Evaluation counts equal the CPU backend's.
- Injected-randomness conformance test: the CPU backend's interpreter
  records every random number a step draws, and `laplace_jax.replay` runs
  the compiled step on the same numbers. All 16 kernels the repository
  tests on JAX reach the same state after each of 40 steps (to 1e-9),
  with the same draw counts, acceptance probabilities and statistics; a
  compiled step with a 0.5 changed to 0.45 is caught at its second step.
- JAX backend, step 5: **the model in laplace's own language.** A
  `.lapsampler` can hold a `target { }`: `data { }` and `parameters { }`
  declarations (lapkernel syntax) and `log_density = <function>(<names>);`,
  a function in a local `.lapkernel` file (`./model.lapkernel::f`, with its
  directory's shared functions) or an imported package (`pkg::f`).
  `laplace sample --sampler fit.lapsampler --backend jax --data d.json`
  compiles the function to JAX as well, so the kernel and the target are
  one program on the GPU; JAX differentiates it. Parameters are `real`,
  `vector` and `matrix`, with `<lower=...>` and/or `<upper=...>`; the
  transforms and the unconstrained layout are Stan's, so the log density
  agrees with the same model written in Stan (checked: differences and
  gradients equal BridgeStan's to 1e-10 on three models), and the CSV
  columns and values are Stan's (`beta.1`, `m.1.2`). Data: `int`, `real`,
  `vector`, `matrix`, and `array[] T` of those, read from CmdStan-style
  JSON and checked against the declarations (presence, shapes, ints,
  bounds) before anything compiles. The function is held to the JAX
  rules plus the target rules: no `*_rng`, no sampler context (`q`, `lp`,
  `log_density()`, ...), no `while`, `break` or `continue`; a `for` loop
  over the data is a warning (vectorize it). A `# laplace_target` header
  line records the function and a hash of its files. In this release a
  target runs only on `--backend jax` (the CPU backend has no automatic
  differentiation; JAX also runs on a CPU), with one kernel line,
  `rest : <kernel>` or `rest : adapt(<kernel>, ...)`. That form of
  `.lapsampler` also gives the kernel for a `--target file.py:fn` or a Stan
  model on the JAX backend.
- JAX backend, step 6: **built-ins for models**, on both backends and
  checked against Stan's own functions. The mass functions take
  `array[] int` outcomes (`bernoulli_logit_lpmf(y | X * beta)`), and
  there are new ones: `binomial_logit`, `beta_binomial`,
  `neg_binomial_2`, `neg_binomial_2_log` (accurate for a large
  precision phi). New densities: `inv_gamma`, `weibull`, `chi_square`,
  `inv_chi_square`, `scaled_inv_chi_square`, `gumbel`, `pareto`,
  `skew_normal`. Gaussian-process covariances `gp_exp_quad_cov`,
  `gp_matern32_cov`, `gp_matern52_cov`, `gp_exponential_cov`,
  `gp_periodic_cov` and `gp_dot_prod_cov`, over an `array[] real` or an
  `array[] vector` of points, and their cross-covariance forms. Linear
  algebra: `add_diag`, `diag_pre_multiply`, `diag_post_multiply`,
  `quad_form_diag`, `quad_form_sym`, `trace_quad_form`, `mdivide_right`,
  `mdivide_right_tri_low`, `mdivide_right_spd`, `log_determinant_spd`,
  `inverse_spd`, `chol2inv`, `rows_dot_product`, `rows_dot_self`,
  `symmetrize_from_lower_tri`. Each is checked in a lapkernel target on
  the JAX backend against the same expression in Stan through BridgeStan,
  values (with constants) and gradients (2.5e-12 at worst), and the CPU
  natives against the JAX versions (2.7e-15).
- JAX step 7: **model packages**, `kind = "models"`: functions-only
  `.lapkernel` files under `models/`, the log densities a `.lapsampler`'s
  `target { }` names as `log_density = pkg::f(...)` after `library {
  import pkg; }`. Installed, locked, checksummed and published like any
  package, and shown as `models` by `laplace info`. A model package must
  declare `laplace = ">=0.5"` (0.3 and 0.4 reject the kind, older
  compilers would install it as an empty library); a kernel in
  `models/`, function sources, `exports` or `[dependencies]` are refused
  when it is copied, as are a Stan model importing it and a function
  library depending on it. `laplace new model <name>` scaffolds one, with
  a test whose expected values come from SciPy. `laplace doc pkg` lists a
  model or kernel package's functions or kernels (forwarded to
  laplace-sample), and `laplace doc pkg::f` shows a model function's
  signature and doc comment.
- **`laplace test` in model and kernel packages.** A model package's
  `tests/*.test.toml` cases call a function with given arguments on the
  JAX backend and compare its value with an independently computed one
  (relative tolerance, default 1e-8; `-inf` accepts NaN); where the value
  is finite, JAX's gradient must be finite and agree with central finite
  differences. Every function is checked under the target rules first.
  Coverage counts a function reached from a tested one; `laplace release`
  and `laplace publish` require passing tests and full coverage (in
  `laplace sampler test-models`, which `laplace test` forwards to). In a
  kernel package, `laplace test` runs each kernel's must-pass sampler
  tests. The registry template's CI installs laplace-jax for them.
- Docs: "Level 4: run on JAX", the JAX backend for users: installing,
  `target { }`, the target rules, model packages and their tests,
  precision, limits, and measured performance (`benchmarks/jax/`: the
  same models on both backends, ESS per second).
- JAX step 8: **float32 that pays.** The shipped `mala` is now
  `: jax(float32)`: in float32 it passes the reference suite's must-pass
  tier and simulation-based calibration, as in float64.
  `laplace sampler test --backend jax --precision float32` runs those
  checks in float32. Every target built-in is checked in float32 against
  Stan: all of them keep about 1e-7 relative, except the gradient of the
  negative binomial in a large `phi` (1.5e-4, where the likelihood is
  nearly flat in `phi`). The benchmarks gain float32 configurations and a
  larger logistic regression (50,000 x 50).
- JAX step 9: **batched targets and stochastic-gradient MCMC.** A
  `target { }` can split data into observations, `batch(n) { ... }`
  inside its `data { }`, and then names `log_prior` and `log_likelihood`
  instead of `log_density` (the likelihood a sum over observations,
  scaled by N / n on a batch; `--set batch_size=...` overrides n). Every
  kernel runs on such a target exactly, on the whole data. A kernel that
  declares `kernel k : jax uses batches` reads one random batch per step
  through `log_density_grad_batch(x)`, `data_size` and `batch_size`; the
  full-data built-ins and `propose` are refused in it. Two ship with the
  JAX backend: `sgld` and `sghmc`, preconditioned by the curvature warmup
  measures, `: jax(float32)`, with a `noise` setting that bounds how much
  the batch noise widens the posterior. Checked on a linear regression
  with a known posterior. A stochastic-gradient kernel anywhere it cannot
  run (the CPU backend, a Stan model, a target without batches, the
  reference suite) is refused before Python starts, saying where it runs.
- Editor API (`laplace-sampler-syntax::editor`, for laplace-lsp): `sgld`
  and `sghmc` in `kernel_index` (from their sources: docs, settings,
  terminals), `jax_kernel_entries`, `target_parts` (the parts of a
  `target { }` with their docs), `JAX_MARKER_DOC`, `BATCHES_DOC`, a
  `TARGET_DOC` that covers batched data, and `library_functions` (the
  functions a target can name as `pkg::f`).
- `.lapsampler`: a kernel's tuning value outside a literal bound
  (`real<lower=0> eps`) is an error when the file is checked, not when
  the run starts.

### Changed

- `neg_binomial_2_log_lpmf` computes `phi * log(phi / (mu + phi))` as
  `-phi * log1p_exp(eta - log(phi))`, on both backends: the old
  difference of two close logarithms lost digits for a large `phi`.

- `eigenvectors_sym` and `eigendecompose_sym` sign each eigenvector so
  that its largest-magnitude component (the first, on a tie) is positive.
  The sign used to be the linear-algebra library's choice, so a kernel
  drawing along eigenvectors (an SMMALA with SoftAbs) gave different, but
  equally valid, draws on the two backends. On the CPU backend such a
  kernel now gives different draws for the same seed than 0.4.0 did; its
  distribution is unchanged.

## [0.4.0] - 2026-12-03

The package registry and library tests. The laplace-lang package index
(`github.com/laplace-lang/laplace-registry`) opens with this release: `laplace
add stats` resolves against it, `laplace search` and `laplace info` browse it,
and `laplace publish` records a library release in it. `laplace test` runs a
library's tests.

The guide for this version is `docs/laplace-for-stan-users-0.4-prerelease.tex`
(it replaces the 0.3 pre-release guide and covers 0.3 as well): new sections
on testing a library and publishing to the registry.

### Added

- Package metadata in a package's `laplace.toml`: `description`, `authors`,
  `license` (an SPDX expression), `repository` and `credits`. All optional,
  and none of them changes a build; older compilers ignore them.
  - `laplace init` scaffolds them: `authors` from git, `license` from a
    `LICENSE` file it recognises without doubt, `repository` from the
    `origin` remote (as an `https://` URL, credentials removed).
    `laplace new kernel` does the same for a new kernel package.
    `init --update` adds missing keys and never touches present ones.
  - `laplace release` warns when `license` or `authors` is missing, and
    refuses a `license` that is not an SPDX expression or a `description`
    that spans several lines.
- `laplace doc <pkg>`: a package overview with its metadata and its public
  functions with their one-line briefs (also with `--html`).
- Library tests: `tests/*.laplacetest` files of `test "<name>" { ... }`
  blocks, run by `laplace test` with CmdStan. Assertions `expect_true`,
  `expect_eq`, `expect_near` and `expect_rel_near` (the last two also on
  vectors, row vectors, matrices and real arrays). A failure names its file
  and line, and the test goes on; an exception is reported at its line.
  `--filter`, `--no-run`, `--cmdstan`, and `--require-coverage` (every
  public function must be called by some test; a warning otherwise).
  - `laplace release` runs the tests of a library that has a `tests/`
    directory and refuses to release when one fails (`--skip-tests` to opt
    out; without CmdStan they are skipped with a warning).
  - `laplace init` scaffolds `tests/example.laplacetest`.
- The package index. `laplace add <pkg>` and `laplace update` resolve version
  ranges against the laplace-lang index
  (`https://github.com/laplace-lang/laplace-registry`, or `LAPLACE_INDEX`),
  kept as a local clone under `~/.laplace/index/` and refreshed once per
  command; `--offline` uses the clone as it is. Packages are fetched from
  their own repositories by commit and checked against the index checksum
  before they are cached. The lock records `source = "registry+<index>"` and
  `fetch = "git+<repo>@<commit>"`; `install` never reads the index. Yanked
  versions are skipped for new dependencies and kept for existing pins.
  - A project whose lock uses the index gets `laplace = ">=0.4"`, because
    older compilers would misread the lock.
  - Registered names belong to their repository. A git dependency from a
    different repository that uses a registered name works alone, with a
    warning; when something in the build also asks for that name by range,
    resolution fails naming both repositories (before, it silently unified
    whenever the versions matched). A git dependency on the registered
    repository itself is the registered package. A path dependency may
    stand in for a registered name, with a warning.
- `laplace search <query>` (registered names and descriptions, any case,
  sorted by name) and `laplace info <pkg>` (repository, owners, license,
  authors, credits, registration issue, every version with its `laplace`
  requirement and yanked flag). Both take `--offline`.
- `laplace add <pkg>@1.2` writes the range `^1.2` and takes its newest
  match; a full `@1.2.3` still pins that version.
- `laplace version --verbose` prints the index URL and its local copy.
- An unregistered name in `laplace add` or `laplace info` points at
  `laplace search` and at `laplace add <name> --git <url>`.
- `laplace publish` records an existing package release (its pushed tag) in
  the index through a pull request opened with `gh`. It checks a fresh
  checkout of the commit the way the index's CI does (registered repository,
  new version, registered dependencies by satisfiable range, license and
  authors, the checksum) and runs its tests, which must cover every public
  function. `--dry-run`, `--skip-tests`; without `gh` it prints the entry
  and the steps; for an unregistered name, a pre-filled registration form.
- `laplace yank <pkg>@<version>` (and `--undo`) opens a pull request flipping
  a version's yanked flag.
- `laplace registry check --base <rev> --head <rev> --actor <login>`, for the
  index's CI: classifies a pull request (registration, version, yank,
  unyank, metadata, ownership, policy), rejects deletions, edits to
  published versions and mixed changes, and for a version re-checks the tag,
  checksum, manifest, dependencies, license and tests on a fresh checkout.
  Exit 0 to merge, 3 for maintainer approval, 1 to reject; `--report`
  writes the Markdown report. `laplace registry new-entry` writes a
  registration in canonical form.
- `registry-template/`: the files of the index repository (policy, reserved
  names, accepted licenses, issue forms, the check and approve workflows,
  maintainers).

### Changed

- **Version ranges resolve against the package index by default.** The local
  filesystem registry (`~/.laplace/registry`) is used for resolving only when
  `LAPLACE_REGISTRY` is set. Locks with `source = "registry"` still install
  from it as before.

### Fixed

- A `/** ... */` comment directly above a function was read as part of its
  header: the comment text leaked into the return type, and with `pub` the
  function was refused ("`pub` must be followed by a library item"). Block
  comments are now comments, and a `/** @laplace ... */` block documents a
  function exactly like `// @laplace` lines.
- `laplace test` said it was building the test program even when nothing
  needed building; it now says so only for a new or changed program. The
  `release` and `publish` gates no longer rewrite an unchanged program,
  which made CmdStan rebuild it on every run.
- `laplace add`, `update` and `add --path` rewrote `laplace.toml` from
  scratch, dropping comments and every key they did not know. Run inside a
  library, that deleted the package's `name` and `version`. They now edit
  only the `[dependencies]` entries that change.

## [0.3.0] - 2026-12-03

Custom samplers. The guide for this version is
`docs/laplace-for-stan-users-0.3-prerelease.tex` (in the 0.3.0 tag; on `main`
it became the 0.4 guide).

### Read this first

- **`.laplace`, `.laplacelib` and `laplace build` are unchanged.** A 0.2
  project builds to the same bytes.
- **Custom samplers are experimental.** File formats, commands and CSV
  columns may change in 0.3.x.

### Added

- Custom samplers, run by the optional `laplace-sample` binary that
  `laplace sample`, `laplace sampler ...` and `laplace new kernel` dispatch
  to. It samples through BridgeStan 2.9.0 (downloaded and cached) and writes
  CmdStan-style CSV files with cost columns (`n_grad__`, `n_logp__`) and
  provenance comments. Same version as the compiler; a mismatch is a warning.
  - Built-in samplers: `nuts`, `mala`, `hmc`, `rwm`.
  - `.lapsampler` files: kernels over parameter blocks, with `adapt`, `seq`,
    `repeat` and `mix`.
  - `.lapkernel` files: a small Stan-like language for one transition, with
    `@adapt(step_size, ...)` / `@adapt(metric)`, `propose()` / `move()`,
    and a library of numerically safe Stan math functions
    (`docs/sampler/kernel-functions.md`).
  - `laplace sampler check`, `test` (reference suite, `--sbc N`), `doc` and
    `list`; `laplace new kernel`.
- Kernel packages: `kind = "kernels"` in `laplace.toml`, which requires
  `laplace = ">=0.3"`. `laplace release` runs each kernel through the
  must-pass tests first (`--skip-sampler-tests` to opt out). `laplace doc
  pkg::kernel` documents a kernel.
- `laplace-sampler-syntax`: the sampler parsers and checks as a library
  without BridgeStan, for editors.

### Changed

- An `@` word laplace does not recognise (anything but `@use`, `@expand`,
  `@template`, `@macro` and `@wait`) is now an error in `.laplace` and
  `.laplacelib` files, with its location. It used to be copied into the
  `.stan` output, where only stanc rejected it. Comments and strings are not
  checked, so doc-comment tags such as `/** @param x */` are unaffected, and
  plain `.stan` package files are exempt. The `@` namespace is reserved for
  future constructs.
- `laplace build` of a model that imports a kernel package is an error that
  says where kernel packages are used.

## [0.2.0] - 2026-11-20

### Read this first

- **Packages can now require a compiler version.** A package or project
  `laplace.toml` may say `laplace = ">=0.2"`. A compiler outside that range
  refuses to build, install or document it, naming the required range, its
  own version and `laplace self-update`. Library authors who use `pub`,
  `.laplacelib` files, templates, macros or functions-as-arguments should add
  `laplace = ">=0.2"`. Compilers older than 0.2.0 do not know the key and
  ignore it, so they still fail on the newer syntax itself. The key protects
  your users from 0.2 onwards.
- **`.laplacelib` + `pub` is the visibility model for library sources**
  (introduced in 0.1.0, restated here because 0.2.0 is the first version that
  ships it as a release). In a `.laplacelib` file an item is private unless
  marked `pub`, and listing it in `exports` is an error. Plain `.stan`
  package files still use `exports`, unchanged. `laplace init` no longer
  writes an `exports` key for a package whose sources are all `.laplacelib`.

### Added

- `laplace --version` prints the version and short commit
  (`laplace 0.2.0 (e8b84c9)`). `laplace version --verbose` adds the build
  date, target triple, and the cache and registry directories in use.
- The `laplace = "<semver range>"` manifest key (see above).
- `laplace init --update` syncs an existing `laplace.toml` with the sources.
  It adds newly documented `.stan` functions to `exports`, fills in a missing
  `name` or `version`, and keeps comments, order and unknown keys. It warns
  about `exports` entries whose function is gone, and removes them only with
  `--prune`. Running it twice changes nothing.
- Path dependencies: `laplace add <pkg> --path <dir> [--subdir <sub>]`, or
  `pkg = { path = "../my-lib" }`. A path package is re-read on every install,
  build and doc, so library edits show up without a version bump or tag. It
  is cached apart from versioned packages, and the lock records
  `source = "path+<dir relative to the project>"`.
- `laplace install --locked`: the CI form. It refuses a lock containing path
  dependencies. Plain `install` warns about them.
- `laplace release <version|patch|minor|major> [--dry-run]` tags a package
  release. It refuses if the working tree is dirty, the branch is behind its
  remote, or the tag already exists. It also checks that the package is
  releasable: it loads, every `// @laplace` block documents something, and a
  `.laplacelib` package has a `pub` item. It matches the repository's `v`/no
  `v` tag style, then commits, tags and pushes.
- `laplace self-update [--check] [--version X] [--yes]` updates the compiler
  from GitHub Releases, verifying the sha256 and replacing the binary
  atomically. A package-manager install is left alone (it prints the right
  command), and a `cargo install` gets the matching `cargo install` command.
  `--check` exits 10 when an update exists.
- Release automation: prebuilt binaries for Linux (x86_64, aarch64), macOS
  (x86_64, arm64) and Windows (x86_64) with sha256 checksums, a shell
  installer, and AUR `laplace-bin` / `laplace-git` PKGBUILDs.

### Changed

- A cached package whose source changed without a version bump is now
  detected by checksum and replaced, and its `docs.json` regenerated:
  `refreshed <name>@<version> (source changed)`. Previously the stale copy
  could be used silently.
- `laplace install` against a source that no longer matches the lock's
  checksum explains that the package changed without a version bump (or its
  tag moved), installs neither copy, and points at `laplace update <name>`.
- `laplace add --git <url> --tag X` with a tag the repository lacks lists the
  tags it has and suggests the newest, instead of git's raw error.
- A tag naming a different version than its `laplace.toml` (tag `0.1.2`,
  manifest `0.1.1`) is a warning.
- "private to package" errors from `laplace doc` and `laplace build` name the
  installed version (and, for `doc`, the locked source), since an old tag or a
  stale cache is the usual cause.
- `laplace init` on a `.laplacelib`-only package prints the pub/private
  summary, split into documented and undocumented public items, instead of a
  misleading "no doc comments" warning. On an existing `laplace.toml` it now
  suggests `laplace init --update`.

## [0.1.0]

The first version: everything up to and including patch 1. Never tagged or
published as a release; 0.2.0 is the first.

### Added

- `.laplace` model files compiled to plain, readable, deterministic `.stan`.
- A package manager: `laplace.toml` (ranges) + `laplace.lock` (exact pins and
  checksums), `add`, `update`, `install` (reads only the lock), a local
  filesystem registry, and git sources (`--git` with `--tag`/`--rev`,
  `--subdir`).
- Namespaced imports (`library { import pkg }`, `pkg::func()`), implemented
  as name mangling (`pkg__func`).
- `laplace doc pkg::func`, from `// @laplace` doc comments, with HTML output.
- `--split-functions`: one `#include`d `.stanfunctions` file per package.
- `.laplacelib` library sources: libraries that import libraries, with a
  dependency DAG in the lock, Cargo-style single-version unification, and
  private imports.
- Patch 1: `pub` visibility, provenance comments, functions as arguments
  (monomorphization, `@wait`), block-spanning templates (`@template`/`@use`)
  and statement macros (`@macro`/`@expand`).
- `laplace build --validate` (type-check with `stanc`) and `laplace init`.

[Unreleased]: https://github.com/laplace-lang/laplace/compare/v1.0.0...main
[1.0.0]: https://github.com/laplace-lang/laplace/releases/tag/v1.0.0
[0.7.2]: https://github.com/laplace-lang/laplace/releases/tag/v0.7.2
[0.7.1]: https://github.com/laplace-lang/laplace/releases/tag/v0.7.1
[0.7.0]: https://github.com/laplace-lang/laplace/releases/tag/v0.7.0
[0.6.0]: https://github.com/laplace-lang/laplace/releases/tag/v0.6.0
[0.5.0]: https://github.com/laplace-lang/laplace/releases/tag/v0.5.0
[0.4.0]: https://github.com/laplace-lang/laplace/releases/tag/v0.4.0
[0.3.0]: https://github.com/laplace-lang/laplace/releases/tag/v0.3.0
[0.2.0]: https://github.com/laplace-lang/laplace/releases/tag/v0.2.0
[0.1.0]: https://github.com/laplace-lang/laplace/tree/d603268
