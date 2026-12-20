//! What an editor shows about the names in sampler files: the built-ins of
//! a `.lapis` ([`builtins`]), the combinators of a `.lapsampler`
//! ([`combinators`]), and every kernel a `.lapsampler` can name
//! ([`kernel_index`]). Each is read from the table the checker uses, so it
//! cannot drift from what is checked.
//!
//! Also the kernel documentation `laplace sampler doc` prints ([`doc`]):
//! [`kernel_index`] gives each kernel the same text.

use std::path::{Component, Path, PathBuf};

use laplace::package::{KERNELS_DIR, LAPIS_EXTENSION};

use crate::builtin_kernels::BuiltIn;
use crate::lapis::builtins::{Kind, Registry};
use crate::lapis::doc::{
    brief, function_text, kernel_doc, render, render_function, FunctionDoc, KernelDoc,
};
use crate::lapis::file::LapisFile;
use crate::libraries::{installed, resolve_import, KernelPackage, Project};

// ---- .lapis built-ins ------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinKind {
    /// A context value: `q`, `lp`, `grad`, `dim`, `metric`.
    Value,
    /// A function.
    Function,
    /// A terminal statement, which ends a step: `propose`, `move`.
    Terminal,
}

/// A name a `.lapis` can use without declaring it.
#[derive(Clone, Debug, PartialEq)]
pub struct Builtin {
    pub name: &'static str,
    pub kind: BuiltinKind,
    /// One per overload, with types: `real log_density(vector[dim] x)`.
    pub signatures: &'static [&'static str],
    pub doc: &'static str,
    /// Random numbers it draws from the chain's stream ("none" if none).
    pub rng: &'static str,
    /// Needs a running chain, so it cannot appear in a tuning default.
    pub needs_chain: bool,
}

/// Every `.lapis` built-in, from the checker's registry, in its order:
/// context values, context functions, terminals, then the library.
pub fn builtins() -> Vec<Builtin> {
    Registry::standard()
        .entries()
        .iter()
        .map(to_builtin)
        .collect()
}

/// *Experimental (extensions C2).* The context values of a kernel that
/// `uses population` (`others`, `others_lp`, `n_others`, `shared_archive`,
/// `n_shared_archive`). Offer them **only** in such a kernel: elsewhere
/// they are ordinary identifiers.
pub fn population_builtins() -> Vec<Builtin> {
    Registry::standard()
        .population_entries()
        .iter()
        .map(to_builtin)
        .collect()
}

/// JAX step 9: the batch context of a kernel that `uses batches`
/// (`log_density_grad_batch`, `data_size`, `batch_size`). Offer them
/// **only** in such a kernel: elsewhere they are ordinary identifiers.
pub fn batch_builtins() -> Vec<Builtin> {
    Registry::standard()
        .batch_entries()
        .iter()
        .map(to_builtin)
        .collect()
}

fn to_builtin(e: &crate::lapis::builtins::Entry) -> Builtin {
    {
        Builtin {
            name: e.name,
            kind: match e.kind {
                Kind::Value { .. } => BuiltinKind::Value,
                Kind::Function { terminal: true, .. } => BuiltinKind::Terminal,
                Kind::Function { .. } => BuiltinKind::Function,
            },
            signatures: e.signatures,
            doc: e.doc,
            rng: e.rng,
            needs_chain: e.needs_chain,
        }
    }
}

// ---- @adapt tags ----------------------------------------------------------------

/// What `@adapt` itself does, shown on the tag.
pub const ADAPT_DOC: &str = "\
Marks a tuning value for warmup adaptation.

```lapis
real<lower=0> eps = 0.5 @adapt(step_size, target_accept = 0.574);
vector<lower=0>[dim] m = rep_vector(1, dim) @adapt(metric);
```

Adaptation is Stan's windowed warmup, run on the kernel from outside: the \
kernel only reads the tagged values, and never writes them.

- **When it runs.** `laplace sample --sampler k.lapis` adapts by default \
(`--set adapt=false` turns it off). In a `.lapsampler` it runs only under \
`adapt(k)`; a bare kernel there keeps its values.
- **Warmup only.** Everything freezes when warmup ends: saved draws always \
come from a fixed kernel.
- **Starting values.** The declared default, or `--set name=...` / \
`k(name = ...)`, is where adaptation starts.
- **Rules.** Only in `tuning { }`; at most one `step_size` (on a `real`) and \
one `metric` (on a `vector[dim]`, or a `matrix[dim, dim]` for a dense metric) \
per kernel.";

/// Hover text for `@warmup` on a `state` field (E4).
pub const WARMUP_DOC: &str = "\
*Experimental (sampler extensions A4).* Marks a `state` field that may only \
be **written during warmup**:

```lapis
state {
  array[] vector[dim] archive @warmup;
}
```

- **After warmup it is frozen.** Any write once warmup has ended (`=`, \
`+=`, `append`, destructuring) stops the run with an error naming the \
kernel, the field and the iteration. Guard writes with `if (is_warmup)`. \
Reading it is always fine.
- **Why.** Saved draws must come from one fixed kernel. A field that keeps \
changing after warmup (an archive, an estimated scale) would make every draw \
come from a different one; `@warmup` turns that convention into a check.
- **Only `state { }`.** Tuning values are never written by the kernel, and a \
local lives for one step. `init { }` runs before warmup, so it may write it.
- The rule is checked at run time: whether a write happens after warmup \
depends on the kernel's own conditions. The checker also **warns** about a \
write in `step { }` that is not inside an `if` or `while` whose condition \
mentions `is_warmup`. It is only a warning: a guard in a helper function, \
or a condition that is false after warmup for another reason, is not seen.";

/// Hover text for the `array[] T` type (E4).
pub const ARRAY_DOC: &str = "\
*Experimental (sampler extensions A4).* A **growable array**, one index:

```lapis
array[] real xs;               // empty
append(xs, 1.5);               // size(xs) is 1, xs[1] is 1.5
array[] vector[dim] archive;   // a[i] is a vector, a[i, j] a real
```

- Starts empty; `append(a, x)` adds at the end, `size(a)` is the length, \
`a[i]` an element (1-based, checked), `a[i] = x` replaces one.
- The element type includes its sizes: `x` must fit it exactly.
- Allowed in `state { }`, as a local, and as a function parameter or \
result. Not a tuning value, and no bounds (`array[] real<lower=0>` is an \
error).
- **Capacity:** `array[<= N] T` declares the most elements the array may \
ever hold. `N` is an `int` (at least 1), evaluated when the array is \
declared, so it may name a tuning value and be raised with `--set`. Going \
past it is a run-time error naming the kernel, the array and the capacity. \
The JAX backend will require a capacity at every nesting level; without \
one the checker warns. Function signatures stay `array[] T`.
- `array` is not reserved: it only means this type before `[`.";

/// One tag that `@adapt(...)` accepts.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptTag {
    pub name: &'static str,
    /// As written on a declaration.
    pub signature: &'static str,
    /// Markdown.
    pub doc: &'static str,
}

/// The `@adapt` tags, in the checker's order.
pub fn adapt_tags() -> &'static [AdaptTag] {
    &[
        AdaptTag {
            name: "step_size",
            signature: "real<lower=0> eps = 0.5 @adapt(step_size, target_accept = 0.574);",
            doc: "\
Adapts a `real` step size by **dual averaging** (Hoffman & Gelman 2014, Stan's \
constants: gamma 0.05, kappa 0.75, t0 10) toward the kernel's objective:

```lapis
@adapt(step_size, target_accept = 0.574)
@adapt(step_size, stat = \"name\", target = x, increases = true|false)
```

- **`target_accept = x`** (strictly between 0 and 1): the mean acceptance \
statistic approaches `x`. Good targets depend on the kernel: about 0.234 for \
random-walk Metropolis, 0.574 for MALA, about 0.4 for Barker. \
`--set target_accept=...` or `adapt(k, target_accept = ...)` overrides it. \
The statistic is `min(1, exp(log_alpha))` from `propose()`. A kernel ending \
in `move()` must report its own with `stat(\"accept\", a)`; without it the \
tag is a check error.
- **`stat = \"name\", target = x, increases = ...`** *(experimental, \
sampler extensions A3)*: any statistic the step reports with \
`stat(\"name\", v)`. `increases = true` for one that grows with the step \
size (an energy error), `false` for one that falls. `target_accept = x` is \
shorthand for `stat = \"accept\", target = x` and behaves identically. \
Another statistic must be `>= 0`, `target` must be positive, and the error fed \
to dual averaging is `clamp(ln(stat / target), -1, 1)` (negated when \
`increases = false`), so a target of 5e-4 adapts as readily as one of 0.8. A \
statistic that is not finite counts as \"step much too large\". A warmup step \
that does not report it stops the run.
- **`gain = x`** *(optional, positive)* scales the error: default 1 for \
`\"accept\"` (Stan's dual averaging unchanged), 0.25 for any other \
statistic, whose clamped log error is about 4x noisier.
- Updated after every warmup step; the step size used after warmup is the \
running average, not the last iterate.
- Restarted around the current value each time the metric is updated.",
        },
        AdaptTag {
            name: "metric",
            signature: "vector<lower=0>[dim] m = rep_vector(1, dim) @adapt(metric);",
            doc: "\
Adapts the **inverse metric** in Stan's warmup windows: on a `vector[dim]`, \
a diagonal one (the chain's per-coordinate variance); on a `matrix[dim, dim]`, \
a dense one (the chain's covariance, as Stan's `metric=dense_e`). \
*Dense: experimental.*

- Schedule: an initial buffer (75 iterations by default) adapts the step size \
only; then slow windows of 25, 50, 100, ... iterations each collect draws of \
`q` and end by setting the metric; a final buffer (50) adapts the step size \
only. Short warmups shrink these to 15% / 75% / 10% of warmup, and a warmup \
under 20 iterations adapts no metric.
- Each window sets `n/(n+5) * var + 1e-3 * 5/(n+5)` (Stan's regularisation \
toward 1e-3), so a variance is never 0; a dense metric gets \
`n/(n+5) * cov + 1e-3 * 5/(n+5) * I`, so it stays positive definite.
- The value is a variance (a scale squared): scale proposals by `sqrt(m)`, as \
in `eps * sqrt(m) .* std_normal_rng(dim)`; a dense one by its Cholesky \
factor, `eps * cholesky_decompose(S) * std_normal_rng(dim)`.
- Inside the kernel the same value is also readable as the built-in `metric`, \
with the same type. With no default it starts at all ones (dense: the \
identity).
- Any positive-definite metric leaves the sampler exact: after warmup the \
kernel is a fixed one. A poorly estimated dense metric costs *efficiency*, \
not correctness, and can be slower than a diagonal one. HMC estimates a \
covariance well in a normal warmup; a random walk needs a long one to \
benefit. With HMC, jitter the number of leapfrog steps.
- Takes no arguments.",
        },
        AdaptTag {
            name: "trajectory_length",
            signature: "real<lower=0> L = sqrt(dim) @adapt(trajectory_length, from = \"ess\");",
            doc: "\
*Experimental.* Sets a `real` trajectory length \
(MCLMC's momentum-decoherence length L) from the warmup draws' \
autocorrelation, by BlackJAX's rule (`mclmc_find_L_and_step_size`, stage 3). \
**MCLMC is approximate (unadjusted):** with no accept/reject step its \
draws are biased, less so at smaller step sizes.

```lapis
@adapt(trajectory_length, from = \"ess\")
@adapt(trajectory_length, from = \"ess\", factor = 0.4)
```

- Warmup then has a **length stage**: Stan's windows (step size, metric) \
run over the first 90% of warmup, and the last 10% (BlackJAX's \
`frac_tune3`) runs with everything frozen and keeps `q`.
- At the end of warmup, `L = factor * eps * mean_j(n / ESS_j)`: `eps` the \
adapted step size, `n` the stage's draws, `ESS_j` coordinate `j`'s \
single-chain, unsplit ESS (equal to BlackJAX's `effective_sample_size`), \
the mean over coordinates where it is finite. Fewer than 2 draws, or no \
finite coordinate, leave L at its default.
- `factor` (positive, default 0.4: BlackJAX's `l_factor`).
- Needs an `@adapt(step_size)` value, and is set once: never after warmup. \
The CSV records it as `# laplace_trajectory_length = ...` after warmup.",
        },
    ]
}

// ---- .lapsampler combinators ---------------------------------------------------

/// A combinator of `.lapsampler` kernel expressions.
#[derive(Clone, Debug, PartialEq)]
pub struct Combinator {
    pub name: &'static str,
    /// As written: `seq(k1, k2, ...)`.
    pub signature: &'static str,
    pub doc: &'static str,
    /// Its named arguments, after the kernel (`target_accept` for adapt).
    pub settings: &'static [&'static str],
    /// `false` for `on`: a kernel line already is `on(block, kernel)`, so
    /// writing `on(...)` in one is an error.
    pub in_kernel_lines: bool,
    /// A use that checks (tests parse it).
    pub example: &'static str,
}

const COMBINATORS: &[Combinator] = &[
    Combinator {
        name: "seq",
        signature: "seq(k1, k2, ...)",
        doc: "run each kernel in turn, every iteration",
        settings: &[],
        in_kernel_lines: true,
        example: "seq(mala(), rwm())",
    },
    Combinator {
        name: "mix",
        signature: "mix(w1 : k1, w2 : k2, ...)",
        doc:
            "each iteration, run one kernel, picked at random with probability proportional to its \
              positive weight. nuts() cannot sit under mix()",
        settings: &[],
        in_kernel_lines: true,
        example: "mix(1 : mala(), 3 : rwm())",
    },
    Combinator {
        name: "repeat",
        signature: "repeat(n, k)",
        doc: "run k n times each iteration (n a whole number >= 1)",
        settings: &[],
        in_kernel_lines: true,
        example: "repeat(3, rwm())",
    },
    Combinator {
        name: "adapt",
        signature: "adapt(k, target_accept = ...)",
        doc: "adapt k's step size and metric during warmup, then freeze them. k is one kernel: a \
              built-in other than nuts(), or a .lapis with @adapt tags. target_accept \
              (strictly between 0 and 1) overrides the kernel's default",
        settings: &["target_accept"],
        in_kernel_lines: true,
        example: "adapt(mala(), target_accept = 0.6)",
    },
    Combinator {
        name: "on",
        signature: "on(block(p1, p2, ...), k)",
        doc: "run k on the listed parameters only. A kernel line `block(...) : k` means \
              on(block(...), k), so on() is not written inside a kernel line",
        settings: &[],
        in_kernel_lines: false,
        example: "on(block(theta), rwm())",
    },
];

/// The combinators: `seq`, `mix`, `repeat`, `adapt`, `on`.
pub fn combinators() -> &'static [Combinator] {
    COMBINATORS
}

// ---- .lapsampler init { } (extensions E5, experimental) -------------------------

/// A statement of a `.lapsampler`'s `init { }` block, for hover and
/// completion.
#[derive(Clone, Debug, PartialEq)]
pub struct InitItem {
    pub name: &'static str,
    /// As written: `optimize(method = lbfgs, starts = N, ...)`.
    pub signature: &'static str,
    /// Markdown.
    pub doc: &'static str,
    /// Its named arguments, with their allowed words where they take one.
    pub settings: &'static [(&'static str, &'static [&'static str])],
    /// A use that checks (tests parse it).
    pub example: &'static str,
}

const INIT_ITEMS: &[InitItem] = &[InitItem {
    name: "optimize",
    signature: "optimize(method = lbfgs, starts = N, iterations = 2000, on_failure = restart)",
    doc: "\
*Experimental.* Each chain starts at a **mode**: \
L-BFGS from the chain's random start (the usual `--init` radius), then \
warmup and sampling from there.

- The objective is `lp__` on the unconstrained scale **with the Jacobian**, \
the density the chain samples. This differs from `$optimize()`'s default, \
which drops the Jacobian.
- **`starts = N`** sets the number of chains, one optimum each. `--chains` \
with another value is an error. Without `starts`, `--chains` decides.
- **`iterations`** (default 2000): at most this many L-BFGS iterations; not \
converging by then fails the start.
- **`on_failure = restart | error`**: a failed start (not converged, a \
non-finite density on the way, a line search that stalls away from a mode) \
is redrawn from the chain's own stream, up to 3 times (`restart`, the \
default), or stops the run, naming the reason (`error`). The CSV header \
records the redrawn starts and why each failed \
(`laplace_optimum_restarts`).
- The CSV header records each chain's optimum (`laplace_optimum_*`) and \
labels the run an optimization-started ensemble: chains that start at \
different modes may stay there, so cross-chain R-hat is not meaningful.
- Deterministic: the same seed gives the same optima.
- **`metric = hessian;`** (experimental, B1), a separate statement in \
`init { }`: each chain's dense metric is `-H^-1`, the inverse of the \
negated Hessian of `lp__` at its optimum (by the model's `--hessian` \
mode), **kept for the whole run**: warmup adapts only the step size. \
`metric = hessian_adapt;` starts there and lets warmup adapt the metric as \
usual. Either needs a kernel on the whole model with a `matrix[dim, dim]` \
@adapt(metric).
  - Suits **near-Gaussian** posteriors, where the curvature at the mode \
describes the whole posterior. Hierarchical models can have degenerate \
modes (a scale at 0), where it does not.
  - A warning when `-H` is not positive definite at an optimum (that chain \
keeps the kernel's default metric) or its condition number exceeds 1e8.",
    settings: &[
        ("method", &["lbfgs"]),
        ("starts", &[]),
        ("iterations", &[]),
        ("on_failure", &["error", "restart"]),
    ],
    example: "optimize(starts = 4, iterations = 1000, on_failure = error);",
}];

/// What an `init { }` block may contain.
pub fn init_items() -> &'static [InitItem] {
    INIT_ITEMS
}

/// The `name = word;` settings `init { }` accepts, with their words (B1).
/// Documented in the `optimize` item.
pub fn init_settings() -> &'static [(&'static str, &'static [&'static str])] {
    &[("metric", &["hessian", "hessian_adapt"])]
}

/// The sections of a `.lapsampler`, in the order they are usually written:
/// `library`, `target`, `kernel`, `warmup`, `draws`, `init`, `population`.
pub fn sampler_sections() -> &'static [&'static str] {
    &[
        "library",
        "target",
        "kernel",
        "warmup",
        "draws",
        "init",
        "population",
    ]
}

/// Hover text for the `target` section (JAX step 5).
pub const TARGET_DOC: &str = "\
*Experimental (JAX backend).* The model, as Lapis functions: runs with \
`laplace sample --sampler <file> --backend jax --data data.json`.

```lapsampler
target {
  data       { int<lower=0> N; vector[N] y; }
  parameters { real mu; real<lower=0> sigma; }
  log_density = ./model.lapis::normal_model(y, mu, sigma);
}
```

- `data { }` and `parameters { }` hold Lapis declarations. Data: \
`int`, `real`, `vector`, `matrix`, `array[] T` of those (its length is the \
data's). Parameters: `real`, `vector`, `matrix`, with `<lower=...>` and/or \
`<upper=...>`, or `<offset=..., multiplier=...>` (which may read real \
parameters declared before: `vector<offset=mu, multiplier=tau>[J] theta`); \
`simplex[K]`, `ordered[K]`, `positive_ordered[K]` (vectors in the \
function) and `cholesky_factor_corr[K]` (a matrix). The transforms are \
Stan's.
- `log_density` names a function in a local file (`./f.lapis::name`, \
with its directory's shared functions) or an imported package \
(`pkg::name`), and passes it data and parameter names, nothing else.
- The function must be pure and differentiable: no `*_rng`, no sampler \
context, no `while`/`break`/`continue`. A loop is a warning: vectorize.
- The data is checked against the declarations before anything runs. The \
CSV columns are Stan's (`beta.1`, `m.1.2`).
- **Batched data** (step 9): `batch(n) { ... }` inside `data { }` splits \
data into observations, and the target then names `log_prior` and \
`log_likelihood` instead of `log_density`; see their hovers.
- Not on the CPU backend, and on the JAX backend with one kernel line, \
`rest : <kernel>`, in this release.";

/// One part of a `target { }` (JAX steps 5 and 9), for completion and
/// hover: `data`, `batch`, `parameters`, and the three density lines.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetPart {
    pub name: &'static str,
    /// Where it is written: `"target"` or `"data"` (for `batch`).
    pub inside: &'static str,
    /// What follows the name: `" { }"`, `"(n) { }"` or `" = ...;"`.
    pub form: &'static str,
    pub doc: &'static str,
}

/// The parts of a `target { }`, in the order they are usually written.
pub fn target_parts() -> &'static [TargetPart] {
    &[
        TargetPart {
            name: "data",
            inside: "target",
            form: " { }",
            doc: "The target's **data**, given with `--data file.json` and checked against \
these declarations before anything runs: `int`, `real`, `vector`, `matrix`, \
`array[] T` of those, with `<lower=...>` / `<upper=...>`. Sizes may name an \
`int` declared above. At most one `batch(n) { }` group inside.",
        },
        TargetPart {
            name: "batch",
            inside: "data",
            form: "(n) { }",
            doc: "*JAX step 9.* **Batched data**, split into observations along its first \
axis (the rows of a matrix, the elements of a vector or an array). Every \
variable in it must have the same length N. `n` is the batch size \
(`--set batch_size=...` overrides it).

```lapsampler
data {
  int<lower=1> N;
  batch(100) { matrix[N, 5] X; vector[N] y; }
}
```

A target with batched data names `log_prior` and `log_likelihood` instead \
of `log_density`. On a batch the density is estimated as \
`log_prior + N / n * log_likelihood(batch)`; on the whole data it is \
`log_prior + log_likelihood`, which every kernel can run exactly. Only a \
`uses batches` kernel (`sgld`, `sghmc`) reads batches.",
        },
        TargetPart {
            name: "parameters",
            inside: "target",
            form: " { }",
            doc: "The constrained **parameters**: `real`, `vector`, `matrix`, with \
`<lower=...>` and/or `<upper=...>`. Kernels see them unconstrained; the \
transforms and their Jacobians are Stan's, and the CSV columns are Stan's \
(`beta.1`, `m.1.2`).",
        },
        TargetPart {
            name: "log_density",
            inside: "target",
            form: " = ",
            doc: "The **log density**: a function in a local file \
(`./model.lapis::f(...)`) or an imported model package \
(`pkg::f(...)`), given data and parameter names, nothing else. It must be \
pure and differentiable (no `*_rng`, no sampler context).",
        },
        TargetPart {
            name: "log_prior",
            inside: "target",
            form: " = ",
            doc: "*JAX step 9.* With batched data: the **prior**, everything that is not \
per observation. It may not take batched data. Written as `log_density` is.",
        },
        TargetPart {
            name: "log_likelihood",
            inside: "target",
            form: " = ",
            doc: "*JAX step 9.* With batched data: the **likelihood**, which takes the \
batched data and must be a **sum over its observations**. On a batch of n \
of N it is scaled by N / n, so anything in it that is not per observation \
(a constant, a term in the parameters alone) is scaled too: put such terms \
in `log_prior`. From the same file or package as `log_prior`.",
        },
    ]
}

/// Hover text for a kernel's backend marker `: jax` (JAX steps 1 and 8).
pub const JAX_MARKER_DOC: &str = "\
*JAX backend.* `kernel k : jax { ... }` declares that the kernel runs on \
the JAX backend, and the checker enforces what that needs on it and on \
every function it reaches: static shapes (sizes from `dim`, literals and \
`int` tuning values without `@adapt`), a capacity on every growable array \
(`array[<= N] T`), no recursion. A marked kernel stays a valid kernel for \
the CPU backend.

`: jax(float32)` also declares that the kernel tolerates single precision: \
a run may then ask for it with `--precision float32` (neither alone \
switches anything). Kernels that call `leapfrog` are refused: an energy \
error over a trajectory is where float32 rounding hurts.";

/// Hover text for `uses batches` in a kernel header (JAX step 9).
pub const BATCHES_DOC: &str = "\
*JAX step 9.* The kernel reads a **random batch** of the data each step \
instead of all of it, for a target with batched data (`batch(n) { }` in its \
`data { }`). It needs the `: jax` marker.

- One batch per step: every call in a step sees the same batch, drawn \
uniformly with replacement.
- `lp` and `grad` are the batch estimate at `q`, from the step that moved \
there.
- The full-data built-ins (`log_density`, `log_density_grad`, `leapfrog`, \
the Hessian ones) and `propose` are refused: an accept test on noisy \
estimates is biased. End a step with `move`.";

/// Hover text for the `population` section (C2).
pub const POPULATION_DOC: &str = "\
*Experimental (sampler extensions C2).* Runs `--chains K` independent \
**populations** of `size` interacting members each, for kernels that \
`uses population` (DE-MC, ensemble moves).

```lapsampler
population {
  size = 32;
  adapt = shared;
  init_jitter = 0.1;
  shared_archive { initial = 100; thin = 10; max = 1000; }
}
```

- Each population block updates in two fixed halves: members of half A \
read half B's positions (`others`), then B reads A's new ones. Ordinary \
blocks update every member on its own.
- Output: one CSV per member, `<model>-<k>-<j>.csv`. Members interact, so \
R-hat across them is not meaningful: compare populations (nested R-hat; \
cmdlaplacer's `laplace_population_summary()`).
- Deterministic: the same seed gives byte-identical CSVs for any \
`--parallel-chains`.
- Not with `init { optimize(...) }`.";

/// Hover text for `shared_archive { }` inside `population { }` (C2).
pub const SHARED_ARCHIVE_DOC: &str = "\
*Experimental (sampler extensions C2).* A per-population archive of past \
positions, owned by the runtime, read by kernels as `shared_archive` / \
`n_shared_archive` (DE-MC-Z).

- **Seed:** the members' initial positions, then jittered copies up to \
`initial` entries.
- **Warmup:** every `thin` iterations the members' positions are appended \
in member order; at most `max` entries are kept, oldest (seed) first.
- **Frozen after warmup**, with the seed removed once enough visited \
states exist, so saved draws come from one fixed kernel.
- The header records the resolved sizes \
(`laplace_population_shared_archive`).";

/// A setting of `population { }` or of its `shared_archive { }` (C2).
pub struct PopulationSetting {
    pub name: &'static str,
    /// Allowed words; empty for a number.
    pub words: &'static [&'static str],
    /// The default, as text.
    pub default: &'static str,
    /// Markdown.
    pub doc: &'static str,
}

/// The `population { }` settings (C2).
pub fn population_settings() -> &'static [PopulationSetting] {
    &[
        PopulationSetting {
            name: "size",
            words: &[],
            default: "required",
            doc: "Members per population, at least 6 (two halves of at least 3). \
                  A warning when it is less than twice a population block's dimension.",
        },
        PopulationSetting {
            name: "adapt",
            words: &["shared", "per_member"],
            default: "shared",
            doc: "`shared`: one adaptation per population, pooling every member's warmup \
                  steps in member order, so all members end warmup with identical tuning. \
                  `per_member`: each member adapts on its own, like an ordinary chain.",
        },
        PopulationSetting {
            name: "init_jitter",
            words: &[],
            default: "0.1",
            doc: "With a JSON `--init`: each member starts at the file's point plus \
                  uniform(-init_jitter, init_jitter) per unconstrained coordinate, from its own \
                  stream (recorded as `laplace_init_jitter`). Without it, identical starts give \
                  an ensemble move nothing to move along.",
        },
    ]
}

/// The `shared_archive { }` settings (C2); defaults depend on the block's
/// dimension `d`.
pub fn shared_archive_settings() -> &'static [PopulationSetting] {
    &[
        PopulationSetting {
            name: "initial",
            words: &[],
            default: "10 * d",
            doc: "Entries in the seed: the members' starts, then jittered copies.",
        },
        PopulationSetting {
            name: "thin",
            words: &[],
            default: "10",
            doc: "Append the members' positions every `thin` warmup iterations.",
        },
        PopulationSetting {
            name: "max",
            words: &[],
            default: "1000 * ceil(d / 10)",
            doc: "Keep at most this many entries; the oldest leave first.",
        },
    ]
}

/// The top-level `name = word;` statements of a `.lapsampler` (B1, Q29),
/// with their words and hover docs.
pub fn sampler_settings() -> &'static [SamplerSetting] {
    &[SamplerSetting {
        name: "hessian",
        words: crate::lapsampler::HESSIAN_MODES,
        doc: "\
*Experimental (sampler extensions B1).* `hessian = autodiff;` or \
`hessian = finite-diff;`: how the model's Hessian is computed for this \
sampler's `log_density_hessian` / `hessian_vector` calls and \
`init { metric = hessian; }`.

- Precedence: `--hessian` on the command line, then this statement, then \
finite differences.
- `laplace sampler test` and `--sbc` use it too.
- `autodiff` for a sampler that never uses a Hessian is an error.",
    }]
}

/// A top-level `.lapsampler` statement (see [`sampler_settings`]).
pub struct SamplerSetting {
    pub name: &'static str,
    pub words: &'static [&'static str],
    /// Markdown.
    pub doc: &'static str,
}

// ---- kernels -------------------------------------------------------------------

/// Where a kernel comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum KernelOrigin {
    /// `nuts`, `rwm`, `mala`, `hmc`: implemented in laplace-sample; and
    /// `sgld`, `sghmc`, shipped `.lapis` sources run on the JAX backend.
    BuiltIn,
    /// A kernel package in the project's laplace.lock.
    Package { package: String, version: String },
    /// A `.lapis` file in the project.
    Local,
}

/// A value that can be set after a kernel's name: a built-in's setting or
/// a `.lapis` tuning value.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelSetting {
    pub name: String,
    /// The declaration as written, without its tag
    /// (`real<lower=0> eps = 1`); `None` for a built-in's setting.
    pub decl: Option<String>,
    pub default: Option<String>,
    /// `@adapt(step_size, target_accept = 0.574)`, if tagged.
    pub adapt: Option<String>,
    /// Its `//@param` text.
    pub doc: Option<String>,
}

/// A kernel a `.lapsampler` can name.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelEntry {
    /// As written in a `.lapsampler`: `mala`, `langevin::mala`, or a path
    /// relative to the sampler's directory (`./kernels/mine.lapis`).
    pub name: String,
    pub origin: KernelOrigin,
    /// The `.lapis` file (`None` for a built-in; see
    /// [`BuiltIn::source`]). For a path dependency, the file in its own
    /// directory, not the cache copy builds read.
    pub file: Option<PathBuf>,
    pub brief: Option<String>,
    pub settings: Vec<KernelSetting>,
    /// The terminals its step can end in (`propose`, `move`), in source
    /// order. Empty for a built-in.
    pub ends_in: Vec<&'static str>,
    /// Its documentation, as `laplace sampler doc` prints it.
    pub doc: String,
    /// Why the file does not load or check; then only `name`, `origin` and
    /// `file` are filled in.
    pub error: Option<String>,
}

/// Every kernel a `.lapsampler` in `from` can name: the built-ins, the
/// kernels of each kernel package in `project`'s laplace.lock (installed,
/// as `laplace sample` finds them), and local `.lapis` files, named by
/// their path relative to `from`. A package that does not resolve is
/// skipped; its message is in the second list.
///
/// Local files: in a project (a laplace.lock in `project.dir`), every one
/// under `project.dir`. Without a lock, `project.dir` is just wherever the
/// sampler is, possibly `~`, so only the nearby files are listed: those in
/// the directory itself and under its `kernels/`. The same goes for `from`
/// when it is outside the project. A file elsewhere can still be named by
/// its path.
pub fn kernel_index(project: &Project, from: &Path) -> (Vec<KernelEntry>, Vec<String>) {
    let mut kernels: Vec<KernelEntry> = BuiltIn::ALL.into_iter().map(builtin_entry).collect();
    kernels.extend(jax_kernel_entries());
    let mut problems = vec![];
    for package in installed(project) {
        match package {
            Err(e) => problems.push(e),
            Ok(p) => {
                for name in p.kernels() {
                    kernels.push(package_entry(&p, &name));
                }
            }
        }
    }
    let mut files = vec![];
    if project.lockfile().is_file() {
        find_kernel_files(&project.dir, 0, &mut files);
    } else {
        find_nearby_kernel_files(&project.dir, &mut files);
    }
    // The sampler's own directory, when it is outside the project.
    if !from.starts_with(&project.dir) {
        find_nearby_kernel_files(from, &mut files);
    }
    files.sort();
    files.dedup();
    for file in files {
        let name = relative_name(from, &file);
        kernels.push(match LapisFile::load(&file) {
            // A5: shared functions only, not a kernel a sampler can name.
            Ok(f) if !f.has_kernel() => continue,
            Ok(f) => file_entry(&f, name.clone(), KernelOrigin::Local, file, "local file"),
            Err(e) => failed(name, KernelOrigin::Local, file, e),
        });
    }
    (kernels, problems)
}

fn builtin_entry(b: BuiltIn) -> KernelEntry {
    KernelEntry {
        name: b.name().to_string(),
        origin: KernelOrigin::BuiltIn,
        file: None,
        brief: Some(b.brief().to_string()),
        settings: b
            .sampler_settings()
            .iter()
            .map(|s| KernelSetting {
                name: s.to_string(),
                decl: None,
                default: b
                    .defaults()
                    .iter()
                    .find(|(k, _)| k == s)
                    .map(|(_, v)| v.to_string()),
                adapt: None,
                doc: None,
            })
            .collect(),
        ends_in: vec![],
        doc: b.doc(),
        error: None,
    }
}

/// JAX step 9: `sgld` and `sghmc`, built-in by name but written as
/// `.lapis` sources (`builtin_kernels::JAX_KERNELS`), so their entries
/// come from those sources like a file's: docs, tuning values, terminals.
/// `file` is `None`, as for the other built-ins.
pub fn jax_kernel_entries() -> Vec<KernelEntry> {
    crate::builtin_kernels::JAX_KERNELS
        .iter()
        .map(|(name, src)| (name, src, "built-in, JAX backend"))
        .chain(
            crate::builtin_kernels::POPULATION_KERNELS
                .iter()
                .map(|(name, src)| (name, src, "built-in, population")),
        )
        .map(|(name, src, label)| {
            let file = PathBuf::from(format!("{name}.lapis"));
            match LapisFile::from_source(&format!("{name}.lapis"), src.to_string()) {
                Ok(f) => KernelEntry {
                    file: None,
                    ..file_entry(&f, name.to_string(), KernelOrigin::BuiltIn, file, label)
                },
                Err(e) => failed(name.to_string(), KernelOrigin::BuiltIn, file, e),
            }
        })
        .collect()
}

fn package_entry(p: &KernelPackage, name: &str) -> KernelEntry {
    let spec = format!("{}::{name}", p.name);
    let origin = KernelOrigin::Package {
        package: p.name.clone(),
        version: p.version.clone(),
    };
    // A path dependency's own file, not the cache copy that is overwritten
    // on the next resolve: that is the one to open and edit.
    let file = laplace::package::lapis_file(
        &p.source_dir.as_ref().unwrap_or(&p.dir).join(KERNELS_DIR),
        name,
    );
    match load_package_kernel(p, name) {
        Ok(f) => file_entry(&f, spec, origin, file, &package_origin(p, name)),
        Err(e) => failed(spec, origin, file, e),
    }
}

fn file_entry(
    f: &LapisFile,
    name: String,
    origin: KernelOrigin,
    file: PathBuf,
    shown_origin: &str,
) -> KernelEntry {
    let d: KernelDoc = kernel_doc(f, &name, shown_origin);
    KernelEntry {
        settings: d
            .tuning
            .iter()
            .map(|t| KernelSetting {
                name: t.name.clone(),
                default: t.decl.split_once(" = ").map(|(_, v)| v.to_string()),
                decl: Some(t.decl.clone()),
                adapt: t.adapt.clone(),
                doc: t.doc.clone(),
            })
            .collect(),
        brief: d.brief.clone(),
        ends_in: d.ends_in.clone(),
        doc: render(&d),
        name,
        origin,
        file: Some(file),
        error: None,
    }
}

fn failed(name: String, origin: KernelOrigin, file: PathBuf, e: anyhow::Error) -> KernelEntry {
    KernelEntry {
        name,
        origin,
        file: Some(file),
        brief: None,
        settings: vec![],
        ends_in: vec![],
        doc: String::new(),
        error: Some(e.to_string()),
    }
}

/// `.lapis` files under `dir`, skipping hidden directories and build
/// output, at most 8 levels down.
/// The `.lapis` files directly in `dir`, and under `dir/kernels`.
fn find_nearby_kernel_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() && laplace::package::is_lapis_path(&path) {
                out.push(path);
            }
        }
    }
    find_kernel_files(&dir.join("kernels"), 0, out);
}

fn find_kernel_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 8 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if path.is_dir() {
            if !name.starts_with('.') && name != "target" && name != "node_modules" {
                find_kernel_files(&path, depth + 1, out);
            }
        } else if laplace::package::is_lapis_path(&path) {
            out.push(path);
        }
    }
}

/// `file` as a `.lapsampler` in `from` writes it: `./x.lapis`,
/// `../k/x.lapis`; the absolute path if they share no root.
fn relative_name(from: &Path, file: &Path) -> String {
    let a: Vec<Component> = from.components().collect();
    let b: Vec<Component> = file.components().collect();
    let common = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    if common == 0 {
        return file.display().to_string();
    }
    let mut parts: Vec<String> = vec![];
    for _ in common..a.len() {
        parts.push("..".into());
    }
    for c in &b[common..] {
        parts.push(c.as_os_str().to_string_lossy().into_owned());
    }
    let joined = parts.join("/");
    if joined.starts_with("../") {
        joined
    } else {
        format!("./{joined}")
    }
}

// ---- documentation -------------------------------------------------------------

/// A kernel of an imported package, loaded and checked.
pub fn load_package_kernel(p: &KernelPackage, name: &str) -> anyhow::Result<LapisFile> {
    p.load_kernel(name)
}

fn package_origin(p: &KernelPackage, name: &str) -> String {
    format!(
        "{} {}, {KERNELS_DIR}/{name}.{LAPIS_EXTENSION}",
        p.name, p.version
    )
}

/// A model package's functions, in file then source order, each with the
/// file it is in (`models/<file>`) and that file's text. Files that do not
/// parse are skipped (`laplace test` reports them).
fn model_functions(p: &KernelPackage) -> Vec<(crate::lapis::ast::FunDef, String, String)> {
    let dir = p.dir.join(p.functions_dir());
    let mut out = vec![];
    for stem in laplace::package::model_files(&p.dir).unwrap_or_default() {
        let path = laplace::package::lapis_file(&dir, &stem);
        let file = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let shown = format!("{}/{file}", p.functions_dir());
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        if let Ok(k) = crate::lapis::parse::parse(&shown, &src) {
            for f in k.shared {
                out.push((f, shown.clone(), src.clone()));
            }
        }
    }
    out
}

/// `laplace doc pkg::f` for a model package.
fn model_function_doc(p: &KernelPackage, name: &str) -> anyhow::Result<String> {
    let funs = model_functions(p);
    // S3: what a package exports is its `pub` functions.
    let mut public: Vec<&str> = funs
        .iter()
        .filter(|(f, _, _)| f.public)
        .map(|(f, _, _)| f.name.as_str())
        .collect();
    public.sort();
    let Some((f, file, src)) = funs.iter().find(|(f, _, _)| f.name == name && f.public) else {
        let private = funs.iter().any(|(f, _, _)| f.name == name);
        anyhow::bail!(
            "`{}` {} {}; its public functions are: {}",
            p.name,
            p.version,
            if private {
                format!("keeps `{name}` private (it is not marked `pub`)")
            } else {
                format!("has no function `{name}`")
            },
            public.join(", ")
        );
    };
    let (signature, doc) = function_text(src, f.span);
    Ok(render_function(&FunctionDoc {
        title: format!("{}::{name}", p.name),
        origin: format!("{} {}, {file}:{}", p.name, p.version, f.span.line),
        signature,
        doc,
        params: f.params.iter().map(|(_, n)| n.clone()).collect(),
    }))
}

/// `laplace doc pkg` for a kernel or model package: the compiler's
/// overview (description, license, authors), listing the kernels or the
/// model functions.
fn package_doc(project: &Project, p: &KernelPackage) -> anyhow::Result<String> {
    let mut o = laplace::docs::package_overview(&project.lockfile(), &project.cache_root, &p.name)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if p.kind == laplace::manifest::PackageKind::Models {
        o.section = "model functions";
        o.functions = model_functions(p)
            .iter()
            .filter(|(f, _, _)| f.public)
            .map(|(f, _, src)| (f.name.clone(), brief(&function_text(src, f.span).1)))
            .collect();
    } else {
        o.section = "kernels";
        o.functions = p
            .kernels()
            .into_iter()
            .map(|k| {
                let b = p
                    .load_kernel(&k)
                    .ok()
                    .and_then(|f| kernel_doc(&f, &k, "").brief);
                (k, b)
            })
            .collect();
    }
    o.functions.sort();
    Ok(laplace::docs::render_overview(&o))
}

/// The package `laplace sampler doc` describes: an import of `project`,
/// or, in a kernel or model package's own folder (no lock there), that
/// package itself, as `laplace doc` does for function libraries.
fn doc_package(project: &Project, name: &str) -> Result<KernelPackage, String> {
    resolve_import(project, name).or_else(|e| {
        let m = laplace::manifest::read_package_manifest(&project.dir.join("laplace.toml"))
            .map_err(|_| e.clone())?;
        if m.name != name || m.kind == laplace::manifest::PackageKind::Functions {
            return Err(e);
        }
        Ok(KernelPackage {
            name: m.name,
            version: m.version,
            kind: m.kind,
            dir: project.dir.clone(),
            source_dir: Some(project.dir.clone()),
            // Its own folder: its laplace.lock holds its dependencies.
            imports: crate::lapis::imports::ImportScope::project(project),
        })
    })
}

/// `laplace sampler doc <spec>`: `pkg::kernel` (a kernel package of
/// `project`), `pkg::function` (a model package), `pkg` (either), a
/// `.lapis` path, or a built-in.
pub fn doc(spec: &str, project: &Project) -> anyhow::Result<String> {
    if let Some((package, name)) = spec.split_once("::") {
        let p = doc_package(project, package).map_err(anyhow::Error::msg)?;
        if p.kind == laplace::manifest::PackageKind::Models {
            return model_function_doc(&p, name);
        }
        let file = load_package_kernel(&p, name)?;
        return Ok(render(&kernel_doc(&file, spec, &package_origin(&p, name))));
    }
    if laplace::package::is_lapis_spec(spec) {
        let file = LapisFile::load(Path::new(spec))?;
        return Ok(render(&kernel_doc(&file, spec, "local file")));
    }
    if let Ok(b) = BuiltIn::parse(spec) {
        return Ok(b.doc());
    }
    // Rough edge 68: the kernels built in by name but written as
    // `.lapis` (demc, demcz, sgld, sghmc) are documented from their
    // sources, like a kernel file.
    if let Some(entry) = jax_kernel_entries().into_iter().find(|e| e.name == spec) {
        return match entry.error {
            Some(e) => anyhow::bail!("built-in kernel `{spec}` does not load: {e}"),
            None => Ok(entry.doc),
        };
    }
    if laplace::manifest::is_valid_package_name(spec) {
        if let Ok(p) = doc_package(project, spec) {
            return package_doc(project, &p);
        }
    }
    anyhow::bail!(
        "expected `<package>::<kernel>`, `<package>::<function>`, `<package>` or a .lapis \
         file, got `{spec}`"
    )
}

#[cfg(test)]
mod tests;
