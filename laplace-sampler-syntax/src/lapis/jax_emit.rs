//! JAX step 2: a checked kernel marked `: jax`, written out as a Python
//! module for the `laplace-jax` runtime.
//!
//! The output follows the same rules as laplace's `.stan` output: it is
//! deterministic, readable and meant to be opened, with provenance comments
//! pointing back at the `.lapis` source. Its shape:
//!
//! ```python
//! def tuning_defaults(dim): ...                      # the tuning { } defaults
//! def init(key, position, logdensity_fn, tuning): ...      # -> KernelState
//! def step(key, state, logdensity_fn, tuning, is_warmup):  # -> (KernelState, StepInfo)
//! ```
//!
//! How the kernel language lowers:
//!
//! - **Variables** are Python names, rebound on assignment; `v[i] = x`
//!   becomes `v = v.at[i - 1].set(x)`. Scalars are cast on every
//!   assignment, so values keep one dtype across `lax` control flow. An
//!   `int` that sizes things stays a Python int (`jax::STATIC_HELP`).
//! - **Control flow** becomes `lax.cond` / `lax.fori_loop` /
//!   `lax.while_loop` over the variables the statement assigns (its carry),
//!   written as nested `def`s. Everything else is read by closure.
//! - **Randomness**: one `key` threaded through the step. Every random call
//!   first splits it (`key, _k3 = _rt.split(key)`), in evaluation order, so
//!   the draw order is the source order, as on the Rust backend.
//! - **Built-ins** are `_b.<name>(...)` from `laplace_jax.builtins`, which
//!   holds their laplace semantics (1-based indices and so on). [`LOWERED`]
//!   lists those the runtime has; a call to any other is an error here.
//! - **`propose` / `move`** record a terminal (`_t`); `_rt.finish` does the
//!   accept test and builds the next state. When the kernel evaluated the
//!   target at the new point itself (`log_density_grad(q_new)`), that value
//!   is passed on instead of evaluated again.
//!
//! - **`break` / `continue`** are flags carried through the loop: what
//!   follows a statement that may leave the iteration runs under a
//!   `lax.cond` on them, and a `for` with `break` becomes a `while_loop`
//!   that also stops on its flag.
//! - **Growable arrays** (`array[<= N] T`) are `_rt.GrowArray`s: a buffer of
//!   `N` elements and a length. The Rust backend's run-time errors (full,
//!   index out of range, a `@warmup` field written after warmup) cannot be
//!   raised under `jit`: each check records a code in `_err`, one per place
//!   in the kernel, and `SITES` at the end of the module says what each
//!   means. The runner raises the first after the run. Indices of vectors
//!   and matrices, declared bounds and integer division by zero are checked
//!   the same way. JAX evaluates both sides of `&&`, `||` and `? :`, so a
//!   check in one of them only counts where that side is used. The functions
//!   of a `target { }` are emitted twice when they have such checks: as
//!   JAX differentiates them, and as `TARGET_CHECKED`, which reports.
//!
//! Not supported yet, each an error naming the construct: a `return`
//! before the end of a function (other than `if (...) return a; ...
//! return b;`), writing a growable array inside a function, randomness in
//! a `while` condition or on the right of `&&` / `||`.

use std::collections::{BTreeSet, HashMap};

use super::ast::*;
use super::builtins::{Kind, Registry};
use super::check::{AdaptKind, Checked};
use super::jax;
use super::types::Ty;
use super::LapError;

/// The `laplace-jax` version an emitted module asks for: the compiler's own.
pub const RUNTIME_VERSION: &str = env!("CARGO_PKG_VERSION");

/// The built-ins `laplace_jax.builtins` implements (its `__all__`). A test
/// that runs Python keeps the two lists equal.
pub const LOWERED: &[&str] = &[
    "Phi",
    "Phi_approx",
    "abs",
    "acos",
    "acosh",
    "add_diag",
    "append_col",
    "append_row",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "batch_crossprod",
    "batch_multiply",
    "batch_transpose",
    "bernoulli_logit_lpmf",
    "bernoulli_logit_rng",
    "bernoulli_lpmf",
    "bernoulli_rng",
    "beta_binomial_lpmf",
    "beta_lpdf",
    "beta_rng",
    "binomial_logit_lpmf",
    "binomial_lpmf",
    "binomial_rng",
    "categorical_logit_lpmf",
    "categorical_logit_rng",
    "categorical_lpmf",
    "categorical_rng",
    "cauchy_lpdf",
    "cauchy_rng",
    "cbrt",
    "ceil",
    "chi_square_lpdf",
    "chi_square_rng",
    "chol2inv",
    "cholesky_decompose",
    "choose",
    "col",
    "cols",
    "cos",
    "cosh",
    "crossprod",
    "cumulative_sum",
    "determinant",
    "diag_matrix",
    "diag_post_multiply",
    "diag_pre_multiply",
    "diagonal",
    "digamma",
    "dirichlet_lpdf",
    "dirichlet_rng",
    "discrete_range_rng",
    "distance",
    "dot_product",
    "dot_self",
    "double_exponential_lpdf",
    "double_exponential_rng",
    "e",
    "eigendecompose_sym",
    "eigenvalues_sym",
    "eigenvectors_sym",
    "erf",
    "erfc",
    "exp",
    "exp2",
    "expm1",
    "exponential_lpdf",
    "exponential_rng",
    "fdim",
    "floor",
    "fmax",
    "fmin",
    "fmod",
    "gamma_lpdf",
    "gamma_rng",
    "gp_dot_prod_cov",
    "gp_exp_quad_cov",
    "gp_exponential_cov",
    "gp_matern32_cov",
    "gp_matern52_cov",
    "gp_periodic_cov",
    "gumbel_lpdf",
    "head",
    "hessian_vector",
    "hypot",
    "identity_matrix",
    "int_step",
    "inv",
    "inv_Phi",
    "inv_chi_square_lpdf",
    "inv_cloglog",
    "inv_gamma_lpdf",
    "inv_logit",
    "inv_sqrt",
    "inv_square",
    "inverse",
    "inverse_spd",
    "is_inf",
    "is_nan",
    "lbeta",
    "lchoose",
    "leapfrog",
    "lgamma",
    "linspaced_vector",
    "lkj_corr_cholesky_lpdf",
    "log",
    "log10",
    "log1m",
    "log1m_exp",
    "log1m_inv_logit",
    "log1p",
    "log1p_exp",
    "log2",
    "log_density",
    "log_density_grad",
    "log_density_hessian",
    "log_determinant",
    "log_determinant_spd",
    "log_diff_exp",
    "log_inv_logit",
    "log_mix",
    "log_softmax",
    "log_sum_exp",
    "logistic_lpdf",
    "logit",
    "lognormal_lpdf",
    "lognormal_rng",
    "max",
    "mdivide_left",
    "mdivide_left_spd",
    "mdivide_left_tri_low",
    "mdivide_right",
    "mdivide_right_spd",
    "mdivide_right_tri_low",
    "mean",
    "min",
    "multi_normal_cholesky_lpdf",
    "multi_normal_cholesky_rng",
    "multi_normal_lpdf",
    "multi_normal_rng",
    "multiply_lower_tri_self_transpose",
    "neg_binomial_2_log_lpmf",
    "neg_binomial_2_lpmf",
    "negative_infinity",
    "norm1",
    "norm2",
    "normal_lccdf",
    "normal_lcdf",
    "normal_lpdf",
    "normal_rng",
    "num_elements",
    "one_hot_vector",
    "ones_vector",
    "ordered_logistic_lpmf",
    "pareto_lpdf",
    "pi",
    "poisson_log_lpmf",
    "poisson_log_rng",
    "poisson_lpmf",
    "poisson_rng",
    "positive_infinity",
    "pow",
    "prod",
    "quad_form",
    "quad_form_diag",
    "quad_form_sym",
    "rep_matrix",
    "rep_vector",
    "reverse",
    "round",
    "row",
    "rows",
    "rows_dot_product",
    "rows_dot_self",
    "scaled_inv_chi_square_lpdf",
    "sd",
    "segment",
    "select",
    "set_col",
    "set_row",
    "sin",
    "sinh",
    "size",
    "skew_normal_lpdf",
    "softmax",
    "sort_asc",
    "sort_desc",
    "sqrt",
    "square",
    "squared_distance",
    "std_normal_lccdf",
    "std_normal_lcdf",
    "std_normal_lpdf",
    "std_normal_rng",
    "student_t_lpdf",
    "student_t_rng",
    "sum",
    "symmetrize_from_lower_tri",
    "tail",
    "tan",
    "tanh",
    "tcrossprod",
    "tgamma",
    "to_int",
    "to_matrix",
    "to_vector",
    "trace",
    "trace_quad_form",
    "trunc",
    "uniform_lpdf",
    "uniform_rng",
    "variance",
    "weibull_lpdf",
    "zeros_vector",
];

/// Context values: plain names in `init` / `step`, `_cx.<name>` in a
/// function.
const CONTEXT_VALUES: &[&str] = &[
    "q",
    "lp",
    "grad",
    "dim",
    "metric",
    "is_warmup",
    "iteration",
    "data_size",
    "batch_size",
];

/// Built-ins that read the target: `logdensity_fn` goes first.
const DENSITY_FNS: &[&str] = &[
    "log_density",
    "log_density_grad",
    "log_density_hessian",
    "hessian_vector",
    "leapfrog",
    "log_density_grad_batch",
];

/// `log_density_grad_batch` lowers to `log_density_grad`: in a `uses
/// batches` kernel the step's `logdensity_fn` is already the estimate on
/// the step's batch (`laplace_jax.batch`), so everything that reuses an
/// evaluation (`move` passing it on, loop facts) works unchanged.
fn density_name(name: &str) -> &str {
    if name == "log_density_grad_batch" {
        "log_density_grad"
    } else {
        name
    }
}

/// Names the emitted code itself uses; a kernel variable with one of them
/// (or a Python keyword, or a leading underscore) gets a trailing `_`.
const PY_RESERVED: &[&str] = &[
    "False",
    "None",
    "True",
    "and",
    "as",
    "assert",
    "async",
    "await",
    "break",
    "class",
    "continue",
    "def",
    "del",
    "elif",
    "else",
    "except",
    "finally",
    "for",
    "from",
    "global",
    "if",
    "import",
    "in",
    "is",
    "lambda",
    "nonlocal",
    "not",
    "or",
    "pass",
    "raise",
    "return",
    "try",
    "while",
    "with",
    "yield",
    "jax",
    "jnp",
    "lax",
    "key",
    "state",
    "tuning",
    "logdensity_fn",
    "position",
    "fields",
    "stats",
];

// Operator precedence in the emitted Python, low to high.
const ADD: u8 = 5;
const MUL: u8 = 6;
const UNARY: u8 = 7;
const POW: u8 = 8;
const ATOM: u8 = 10;

/// Writes `c` (which must have checked, and be marked `: jax`) as a Python
/// module. `label` names the source in provenance comments and messages,
/// e.g. `langevin v1.2.0 -- langevin/kernels/mala.lapis`.
pub fn emit(c: &Checked, reg: &Registry, label: &str) -> Result<String, Vec<LapError>> {
    let k = &c.kernel;
    if !c.jax {
        return Err(vec![LapError::new(
            &c.file,
            k.span,
            format!(
                "kernel `{}` is not marked for the JAX backend. help: write `kernel {} : jax {{`; \
                 the checker then makes sure it can be compiled",
                k.name, k.name
            ),
        )]);
    }
    let mut e = Emitter::new(c, reg);
    e.module(label);
    if e.errors.is_empty() {
        Ok(e.out)
    } else {
        e.errors
            .sort_by_key(|x| (x.file.clone(), x.span.line, x.span.col));
        e.errors.dedup();
        Err(e.errors)
    }
}

/// JAX step 5: a target's functions (checked by `check::check_target`),
/// written out as a Python module: the functions `entry` reaches, in source
/// order, and `TARGET`, the log density's Python name. The runtime
/// (`laplace_jax.target`) builds the log density on the unconstrained
/// scale around it. `label` names what the module came from.
pub fn emit_target(
    c: &Checked,
    reg: &Registry,
    label: &str,
    entry: &str,
) -> Result<String, Vec<LapError>> {
    emit_target_entries(c, reg, label, &[("TARGET", entry)])
}

/// [`emit_target`] with several entry points, each bound to a module
/// constant: `[("PRIOR", "f"), ("LIKELIHOOD", "g")]` for a batched target
/// (JAX step 9). The functions any of them reaches are emitted once.
pub fn emit_target_entries(
    c: &Checked,
    reg: &Registry,
    label: &str,
    entries: &[(&str, &str)],
) -> Result<String, Vec<LapError>> {
    let mut e = Emitter::new(c, reg);
    e.target = true;
    // A target only gives a number, and JAX differentiates it, so its
    // functions report nothing. The ones that index or divide get a second
    // copy that does (below), which the runner evaluates now and then.
    let checked: BTreeSet<String> = e
        .funs
        .iter()
        .filter(|(_, f)| f.checks)
        .map(|(name, _)| name.clone())
        .collect();
    e.funs.values_mut().for_each(|f| f.checks = false);
    e.line(format!(
        "# Generated by laplace {RUNTIME_VERSION} from {label}. Do not edit: edit the"
    ));
    e.line("# .lapis and build again.");
    e.line("\"\"\"A target's log density (a .lapsampler's `target { }`).\"\"\"");
    e.blank();
    e.line("import jax");
    e.line("import jax.numpy as jnp");
    e.line("from jax import lax");
    e.blank();
    e.line("import laplace_jax.builtins as _b");
    e.line("import laplace_jax.runtime as _rt");
    e.blank();
    e.line(format!("_rt.require(\"{RUNTIME_VERSION}\")"));
    e.blank();
    e.line(format!("SOURCE = {}", py_str(label)));
    let mut reach = BTreeSet::new();
    for (_, entry) in entries {
        reach.extend(jax::reachable_from(&c.kernel, entry));
    }
    let funs = c.kernel.functions.clone();
    let mut seen = BTreeSet::new();
    for f in funs.iter().filter(|f| reach.contains(&f.name)) {
        if seen.insert(f.name.clone()) {
            e.blank();
            e.blank();
            e.function(f, label);
        }
    }
    e.blank();
    e.blank();
    for (constant, entry) in entries {
        match e.funs.get(*entry) {
            Some(f) => {
                let py = f.py.clone();
                e.line(format!("{constant} = {py}"));
            }
            None => e.err(
                c.kernel.span,
                format!("a target without the function `{entry}`"),
            ),
        }
    }
    let with_checks: Vec<&(&str, &str)> = entries
        .iter()
        .filter(|(_, entry)| checked.contains(*entry))
        .collect();
    if !with_checks.is_empty() {
        for name in &checked {
            let f = e.funs.get_mut(name).expect("one of them");
            f.checks = true;
            // No Lapis name starts with `_`.
            f.py = format!("_checked_{}", f.py);
        }
        let mut seen = BTreeSet::new();
        for f in funs
            .iter()
            .filter(|f| reach.contains(&f.name) && checked.contains(&f.name))
        {
            if seen.insert(f.name.clone()) {
                e.blank();
                e.blank();
                e.function(f, label);
            }
        }
        e.blank();
        e.blank();
        e.line("# The same functions, which also return the code of the first error (see SITES).");
        for (constant, entry) in with_checks {
            let py = e.funs[*entry].py.clone();
            e.line(format!("{constant}_CHECKED = {py}"));
        }
        e.sites_table();
    }
    if e.errors.is_empty() {
        Ok(e.out)
    } else {
        e.errors
            .sort_by_key(|x| (x.file.clone(), x.span.line, x.span.col));
        e.errors.dedup();
        Err(e.errors)
    }
}

#[derive(Clone)]
struct Var {
    ty: Ty,
    py: String,
    /// A Python int, fixed for the run.
    fixed: bool,
    /// S8: for an array, which nesting levels were declared `array[N]`
    /// (exactly N elements): `exact[0]` the variable itself.
    exact: Vec<bool>,
    /// An array parameter of a target's function: always full, its length
    /// a Python int.
    full_param: bool,
    /// The declared sizes of a vector or matrix, as Python.
    dims: Vec<String>,
    /// A loop variable that starts at 1 or later: the loop's end.
    up_to: Option<String>,
}

#[derive(Clone)]
struct Fun {
    ret: Ty,
    py: String,
    /// Draws random numbers (directly or through another function): takes
    /// `key` and returns it.
    draws: bool,
    /// Reads a context value or the target: takes `_cx`.
    ctx: bool,
    /// Evaluates the target (directly or through another function): takes
    /// the evaluation counts `_n` and returns them.
    evals: bool,
    /// Has a run-time check (directly or through another function): takes
    /// the error code `_err` and returns it. Never in a target.
    checks: bool,
}

impl Fun {
    /// What the function threads through besides its value: `key`, `_n`.
    fn threads(&self) -> Vec<String> {
        let mut v = vec![];
        if self.draws {
            v.push("key".to_string());
        }
        if self.evals {
            v.push("_n".to_string());
        }
        if self.checks {
            v.push("_err".to_string());
        }
        v
    }
}

struct Emitter<'a> {
    c: &'a Checked,
    reg: &'a Registry,
    /// A target's functions, not a kernel.
    target: bool,
    /// The file being emitted from (a shared function's own file).
    file: String,
    out: String,
    indent: usize,
    counter: usize,
    scopes: Vec<HashMap<String, Var>>,
    /// `log_density_grad(x)` results by the Python name of `x`, per scope:
    /// `(lp, grad)` Python names, valid until any of the three is assigned.
    memo: Vec<HashMap<String, (String, Option<String>)>>,
    /// `a = b` just executed, neither assigned since: `(a, b)`, scoped like
    /// `memo`. Lets `lp1 = lp` count as the same value when a loop starts.
    copies: Vec<Vec<(String, String)>>,
    /// The Hessian at a point, where known: `x -> h`, scoped like `memo`.
    hmemo: Vec<HashMap<String, String>>,
    /// Every `propose`/`move` passed the Hessian at its point.
    all_hess_known: bool,
    funs: HashMap<String, Fun>,
    assigned: BTreeSet<String>,
    /// Emitting a function body: context values are `_cx.<name>`.
    in_fn: bool,
    /// Every `propose` / `move` passed the target's value on.
    all_evaluated: bool,
    /// The loops being emitted, innermost last: their `break` / `continue`
    /// flags, when the loop has them.
    loops: Vec<LoopFlags>,
    /// Run-time checks may record into `_err` here (in `init` / `step`, not
    /// in a function or a `while` condition).
    checks: bool,
    /// The conditions under which the value being emitted is used: a check
    /// in `v[i]` of `i > 0 && v[i] > 1` counts only where `i > 0`.
    guards: Vec<String>,
    /// Emitting `step` (a `@warmup` field written here is checked).
    in_step: bool,
    /// The error sites: code (from 100) and message, for `SITES`.
    sites: Vec<(usize, String)>,
    errors: Vec<LapError>,
}

#[derive(Clone, Default)]
struct LoopFlags {
    brk: Option<String>,
    cnt: Option<String>,
}

impl LoopFlags {
    /// The Python condition "this iteration goes on".
    fn live(&self) -> Option<String> {
        match (&self.brk, &self.cnt) {
            (Some(b), Some(c)) => Some(format!("~({b} | {c})")),
            (Some(f), None) | (None, Some(f)) => Some(format!("~{f}")),
            (None, None) => None,
        }
    }
}

impl<'a> Emitter<'a> {
    fn new(c: &'a Checked, reg: &'a Registry) -> Self {
        let mut e = Emitter {
            c,
            reg,
            target: false,
            file: c.file.clone(),
            out: String::new(),
            indent: 0,
            counter: 0,
            scopes: vec![HashMap::new()],
            memo: vec![HashMap::new()],
            copies: vec![vec![]],
            hmemo: vec![HashMap::new()],
            all_hess_known: true,
            funs: HashMap::new(),
            assigned: jax::assigned_names(&c.kernel),
            in_fn: false,
            all_evaluated: true,
            loops: vec![],
            checks: false,
            guards: vec![],
            in_step: false,
            sites: vec![],
            errors: vec![],
        };
        e.analyse_functions();
        e
    }

    fn err(&mut self, span: Span, what: impl Into<String>) {
        self.errors.push(LapError::new(
            &self.file,
            span,
            if self.c.kernel.has_kernel {
                format!(
                    "the JAX backend does not support {} yet (kernel `{}`)",
                    what.into(),
                    self.c.kernel.name
                )
            } else {
                format!(
                    "the JAX backend does not support {} yet (in a target)",
                    what.into()
                )
            },
        ));
    }

    fn line(&mut self, s: impl AsRef<str>) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(s.as_ref());
        self.out.push('\n');
    }

    fn blank(&mut self) {
        self.out.push('\n');
    }

    fn fresh(&mut self, base: &str) -> String {
        self.counter += 1;
        format!("{base}{}", self.counter)
    }

    // ---- names and scopes ----------------------------------------------------

    fn lookup(&self, name: &str) -> Option<&Var> {
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }

    fn declare(&mut self, name: &str, ty: Ty, fixed: bool) -> String {
        let py = py_name(name);
        self.scopes.last_mut().unwrap().insert(
            name.to_string(),
            Var {
                ty,
                py: py.clone(),
                fixed,
                exact: vec![],
                full_param: false,
                dims: vec![],
                up_to: None,
            },
        );
        py
    }

    /// S8: record which levels of an array declaration are `array[N]`.
    fn set_exact(&mut self, name: &str, t: &TypeExpr) {
        let mut exact = vec![];
        let mut t = t;
        while let TypeExpr::Array(inner, size) = t {
            exact.push(size.as_ref().is_some_and(|s| s.fixed));
            t = inner;
        }
        if let Some(v) = self.scopes.last_mut().unwrap().get_mut(name) {
            v.exact = exact;
        }
    }

    fn push(&mut self) {
        self.scopes.push(HashMap::new());
        self.memo.push(HashMap::new());
        self.copies.push(vec![]);
        self.hmemo.push(HashMap::new());
    }

    fn pop(&mut self) {
        self.scopes.pop();
        self.memo.pop();
        self.copies.pop();
        self.hmemo.pop();
    }

    /// A variable was assigned: forget evaluations and copies it was part of.
    fn invalidate(&mut self, py: &str) {
        for m in &mut self.memo {
            m.retain(|x, (lp, g)| x != py && lp != py && g.as_deref() != Some(py));
        }
        for c in &mut self.copies {
            c.retain(|(a, b)| a != py && b != py);
        }
        for h in &mut self.hmemo {
            h.retain(|x, m| x != py && m != py);
        }
    }

    /// The Hessian at `e`, when it is a variable whose Hessian is known.
    fn hess_at(&self, e: &Expr) -> Option<String> {
        let ExprKind::Var(x) = &e.kind else {
            return None;
        };
        let py = match self.lookup(x) {
            Some(v) => v.py.clone(),
            None if x == "q" && !self.in_fn => "q".to_string(),
            None => return None,
        };
        self.hmemo.iter().rev().find_map(|m| m.get(&py).cloned())
    }

    /// The state keeps the Hessian at `q` (field `_hess`) when the step
    /// evaluates `log_density_hessian(q)`: it is the Hessian at the last
    /// accepted proposal, which the CPU backend's cache keeps as well.
    fn keeps_hess(&self) -> bool {
        let Some(step) = &self.c.kernel.step else {
            return false;
        };
        let mut at_q = false;
        scan_block(step, &mut |e| {
            if let ExprKind::Call { name, args, .. } = &e.kind {
                if name == "log_density_hessian"
                    && matches!(args.first().map(|a| &a.kind), Some(ExprKind::Var(x)) if x == "q")
                {
                    at_q = true;
                }
            }
        });
        at_q
    }

    /// `py = value` was just emitted (after `invalidate(py)`): when `value`
    /// is a plain variable, `py` holds the same value, and the target at
    /// it is known when it is known at `value`.
    fn note_copy(&mut self, py: &str, value: &Expr) {
        let ExprKind::Var(w) = &value.kind else {
            return;
        };
        // `q`, `lp`, `grad`: the step's own names for the current point.
        let w = match self.lookup(w) {
            Some(v) => v.py.clone(),
            None if matches!(w.as_str(), "q" | "lp" | "grad") && !self.in_fn => w.clone(),
            None => return,
        };
        if let Some(known) = self.remembered(&w) {
            self.memo.last_mut().unwrap().insert(py.to_string(), known);
        }
        self.copies.last_mut().unwrap().push((py.to_string(), w));
    }

    fn same_value(&self, a: &str, b: &str) -> bool {
        a == b
            || self
                .copies
                .iter()
                .flatten()
                .any(|(x, y)| (x == a && y == b) || (x == b && y == a))
    }

    /// Facts `x -> (lp, g)` true when the loop `body` starts and kept true
    /// by it: `x`, `lp` and `g` are only ever assigned together, by
    /// `(x, _, lp, g) = leapfrog(...)` or `(lp, g) = log_density_grad(x)`.
    /// They hold in every iteration and after the loop, so evaluations at
    /// `x` there are reused rather than made again (the CPU backend's cache
    /// gives a stepping loop the same).
    fn loop_facts(&self, body: &Stmt) -> Vec<(String, String, String)> {
        let mut cands = vec![];
        loop_fact_candidates(body, &mut cands);
        let py = |n: &str| self.lookup(n).map(|v| v.py.clone());
        let mut out = vec![];
        for (x, l, g) in cands {
            if !keeps_fact(body, &x, &l, &g) {
                continue;
            }
            let (Some(xp), Some(lp), Some(gp)) = (py(&x), py(&l), py(&g)) else {
                continue;
            };
            if let Some((kl, Some(kg))) = self.remembered(&xp) {
                if self.same_value(&lp, &kl) && self.same_value(&gp, &kg) {
                    out.push((xp, lp, gp));
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }

    fn add_facts(&mut self, facts: &[(String, String, String)]) {
        for (x, l, g) in facts {
            self.memo
                .last_mut()
                .unwrap()
                .insert(x.clone(), (l.clone(), Some(g.clone())));
        }
    }

    /// The target's value (and gradient, if known) at `e`, when it is a
    /// variable the step already evaluated: `q` itself, or the `x` of an
    /// earlier `(lp_x, g_x) = log_density_grad(x)`. The CPU backend's cache
    /// gives these for free; here they are reused.
    fn known_at(&self, e: &Expr) -> Option<(String, Option<String>)> {
        let ExprKind::Var(x) = &e.kind else {
            return None;
        };
        let py = match self.lookup(x) {
            Some(v) => v.py.clone(),
            None if x == "q" && !self.in_fn => "q".to_string(),
            None => return None,
        };
        self.remembered(&py)
    }

    /// The state keeps the gradient at `q` when the step reads `grad`, or
    /// evaluates a gradient at `q` itself (`leapfrog(q, ...)`): kept, it is
    /// reused instead of evaluated again, as the CPU backend's cache does.
    fn keeps_grad(&self) -> bool {
        if self.c.uses_grad {
            return true;
        }
        let Some(step) = &self.c.kernel.step else {
            return false;
        };
        let mut at_q = false;
        scan_block(step, &mut |e| {
            if let ExprKind::Call { name, args, .. } = &e.kind {
                if matches!(
                    density_name(name),
                    "leapfrog" | "log_density_grad" | "log_density_hessian"
                ) && matches!(args.first().map(|a| &a.kind), Some(ExprKind::Var(x)) if x == "q")
                {
                    at_q = true;
                }
            }
        });
        at_q
    }

    fn remembered(&self, py: &str) -> Option<(String, Option<String>)> {
        self.memo.iter().rev().find_map(|m| m.get(py).cloned())
    }

    fn ctx_ref(&self, name: &str) -> String {
        if self.in_fn {
            format!("_cx.{name}")
        } else {
            name.to_string()
        }
    }

    fn density_ref(&self) -> String {
        self.ctx_ref("logdensity_fn")
    }

    // ---- functions: what each needs ----------------------------------------------

    fn analyse_functions(&mut self) {
        type Flags = (bool, bool, bool, bool, BTreeSet<String>);
        let mut direct: HashMap<String, Flags> = HashMap::new();
        for f in &self.c.kernel.functions {
            let (mut draws, mut ctx, mut evals, mut calls) = (false, false, false, BTreeSet::new());
            scan_block(&f.body, &mut |e| match &e.kind {
                ExprKind::Call { name, .. } => {
                    if name.ends_with("_rng") {
                        draws = true;
                    }
                    if DENSITY_FNS.contains(&name.as_str()) {
                        ctx = true;
                        evals = true;
                    }
                    calls.insert(name.clone());
                }
                ExprKind::Var(n) if CONTEXT_VALUES.contains(&n.as_str()) => ctx = true,
                _ => {}
            });
            let checks = block_has_checks(&f.body);
            direct
                .entry(f.name.clone())
                .or_insert((draws, ctx, evals, checks, calls));
        }
        // To a fixed point: calling a function that draws (reads the
        // context) means drawing (reading it) too.
        loop {
            let mut changed = false;
            let snapshot = direct.clone();
            for (draws, ctx, evals, checks, calls) in direct.values_mut() {
                for g in calls.iter() {
                    if let Some((d, c, ev, ch, _)) = snapshot.get(g) {
                        if *ch && !*checks {
                            *checks = true;
                            changed = true;
                        }
                        if *ev && !*evals {
                            *evals = true;
                            changed = true;
                        }
                        if *d && !*draws {
                            *draws = true;
                            changed = true;
                        }
                        if *c && !*ctx {
                            *ctx = true;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for f in &self.c.kernel.functions {
            let (draws, ctx, evals, checks, _) = direct[&f.name];
            self.funs.entry(f.name.clone()).or_insert(Fun {
                ret: unsized_ty(&f.ret),
                py: py_name(&f.name),
                draws,
                ctx,
                evals,
                checks,
            });
        }
    }

    fn any_fn_needs_ctx(&self) -> bool {
        self.funs.values().any(|f| f.ctx)
    }

    // ---- the module ----------------------------------------------------------------

    fn module(&mut self, label: &str) {
        let c = self.c;
        let k = &c.kernel;
        self.line(format!(
            "# Generated by laplace {RUNTIME_VERSION} from {label}. Do not edit: edit the"
        ));
        self.line("# .lapis and build again.");
        self.line(format!("# {} -- {label}:{}", k.name, k.span.line));
        if let Some(b) = &k.docs.brief {
            self.line(format!(
                "\"\"\"{}\"\"\"",
                b.replace('\\', "\\\\").replace('"', "\\\"")
            ));
        }
        self.blank();
        self.line("import jax");
        self.line("import jax.numpy as jnp");
        self.line("from jax import lax");
        self.blank();
        self.line("import laplace_jax.builtins as _b");
        self.line("import laplace_jax.runtime as _rt");
        self.blank();
        self.line(format!("_rt.require(\"{RUNTIME_VERSION}\")"));
        self.blank();
        self.line(format!("KERNEL = \"{}\"", k.name));
        self.line(format!("SOURCE = \"{label}\""));
        self.line("TUNING = (");
        for t in &c.tuning {
            let kind = ty_kind(&t.ty);
            let adapt = match t.adapt {
                None => String::new(),
                Some(AdaptKind::StepSize) => ", adapt=\"step_size\"".into(),
                Some(AdaptKind::Metric) => ", adapt=\"metric\"".into(),
                Some(AdaptKind::TrajectoryLength) => ", adapt=\"trajectory_length\"".into(),
            };
            self.line(format!(
                "    _rt.TuningSpec(\"{}\", \"{kind}\"{adapt}),",
                t.name
            ));
        }
        self.line(")");
        // `@adapt(trajectory_length, from = "ess", factor = f)` (E6).
        self.line(match c.trajectory_length {
            Some((i, f)) => format!(
                "TRAJECTORY_LENGTH = (\"{}\", {})",
                c.tuning[i].name,
                py_real(f)
            ),
            None => "TRAJECTORY_LENGTH = None".into(),
        });
        self.line(format!(
            "TARGET_ACCEPT = {}",
            c.target_accept.map_or("None".into(), py_real)
        ));
        let name_of = |i: Option<usize>| match i {
            Some(i) => format!("\"{}\"", c.tuning[i].name),
            None => "None".into(),
        };
        self.line(format!("STEP_SIZE = {}", name_of(c.step_size)));
        self.line(format!("METRIC = {}", name_of(c.metric)));
        self.line(format!(
            "METRIC_DENSE = {}",
            if c.metric_dense { "True" } else { "False" }
        ));
        match (&c.step_objective, c.step_size) {
            (Some(o), Some(_)) => self.line(format!(
                "STEP_OBJECTIVE = _rt.Objective(\"{}\", {}, {}, {})",
                o.stat,
                py_real(o.target),
                if o.increases { "True" } else { "False" },
                py_real(o.gain)
            )),
            _ => self.line("STEP_OBJECTIVE = None"),
        }
        let stats: Vec<String> = c.stats.iter().map(|s| format!("\"{s}\"")).collect();
        self.line(format!(
            "STATS = ({}{})",
            stats.join(", "),
            if stats.len() == 1 { "," } else { "" }
        ));
        self.line(format!(
            "USES_GRAD = {}",
            if self.keeps_grad() { "True" } else { "False" }
        ));
        self.line(if c.jax_float32 {
            "PRECISIONS = (\"float64\", \"float32\")  # kernel k : jax(float32)"
        } else {
            "PRECISIONS = (\"float64\",)"
        });
        if c.uses_batches {
            self.line("USES_BATCHES = True  # kernel k : jax uses batches");
        }

        // Shared and kernel functions, in source order.
        let funs = k.functions.clone();
        let mut seen = BTreeSet::new();
        for f in &funs {
            if seen.insert(f.name.clone()) {
                self.blank();
                self.blank();
                self.function(f, label);
            }
        }

        self.blank();
        self.blank();
        self.tuning_defaults();
        self.blank();
        self.blank();
        self.init();
        self.blank();
        self.blank();
        self.step();
        self.sites_table();
    }

    fn sites_table(&mut self) {
        self.blank();
        self.blank();
        self.line("# What each error code in this module means (see laplace_jax.runtime).");
        if self.sites.is_empty() {
            self.line("SITES = {}");
        } else {
            self.line("SITES = {");
            for (code, msg) in self.sites.clone() {
                self.line(format!("    {code}: {},", py_str(&msg)));
            }
            self.line("}");
        }
    }

    /// A new error site at `span`: its code.
    fn site(&mut self, span: Span, msg: String) -> usize {
        let code = 100 + self.sites.len();
        let at = format!("{}:{span}", self.file);
        self.sites.push((code, format!("{at}: {msg}")));
        code
    }

    /// `_err = ...` if `cond` holds, when checks are on.
    fn check(&mut self, cond: &str, span: Span, msg: String) {
        if self.checks {
            let code = self.site(span, msg);
            let cond = self.guarded(cond);
            self.line(format!("_err = _rt.fail(_err, {cond}, {code})"));
        }
    }

    fn guarded(&self, cond: &str) -> String {
        if self.guards.is_empty() {
            cond.to_string()
        } else {
            format!("_rt.all_of({}, {cond})", self.guards.join(", "))
        }
    }

    /// `self.expr(e)`, for an `e` whose value is used only where `guard`
    /// holds.
    fn guarded_by<T>(&mut self, guard: String, emit: impl FnOnce(&mut Self) -> T) -> T {
        self.guards.push(guard);
        let out = emit(self);
        self.guards.pop();
        out
    }

    /// The indices `idx` of the vector or matrix `base`, checked.
    fn check_indices(&mut self, base: &str, idx: &[Idx], span: Span, name: &str) {
        if !self.checks || !self.may_be_outside(name, idx) {
            return;
        }
        let mut parts = vec![];
        for i in idx {
            parts.push(match i {
                Idx::At(e) => self.expr(e).0,
                Idx::Range(lo, hi) => {
                    let (lo, hi) = self.py_range(lo.as_ref(), hi.as_ref());
                    format!("({lo}, {hi})")
                }
            });
        }
        self.check(
            &format!("_rt.outside({base}, {})", parts.join(", ")),
            span,
            format!("`{name}`: index out of range"),
        );
    }

    /// False when every index is known to be inside: `i` of a loop over
    /// `1:dim` in a `vector[dim]`, or a number no larger than a size that
    /// is one. It spares the usual loop a check in every iteration.
    fn may_be_outside(&self, name: &str, idx: &[Idx]) -> bool {
        let context = ["dim".to_string(), "dim".to_string()];
        let dims: &[String] = match self.lookup(name) {
            Some(v) if matches!(v.ty, Ty::Vector(_) | Ty::Matrix(..)) => &v.dims,
            None if ["q", "grad", "metric"].contains(&name) => &context,
            _ => return true,
        };
        let inside = |(k, i): (usize, &Idx)| {
            let (Idx::At(e), Some(size)) = (i, dims.get(k)) else {
                return false;
            };
            match &e.kind {
                ExprKind::Int(n) => *n >= 1 && size.parse::<i64>().is_ok_and(|size| *n <= size),
                // Only `dim` and numbers mean the same everywhere.
                ExprKind::Var(v) if size == "dim" || size.parse::<i64>().is_ok() => self
                    .lookup(v)
                    .is_some_and(|v| v.up_to.as_ref() == Some(size)),
                _ => false,
            }
        };
        !idx.iter().enumerate().all(inside)
    }

    /// Record the declared sizes of the vector or matrix `name`.
    fn set_dims(&mut self, name: &str, t: &TypeExpr) {
        let sizes: Vec<&Expr> = match t {
            TypeExpr::Vector(Some(n)) => vec![n],
            TypeExpr::Matrix(Some((r, c))) => vec![r, c],
            _ => return,
        };
        let dims = sizes
            .into_iter()
            .map(|e| match &e.kind {
                ExprKind::Int(n) => n.to_string(),
                ExprKind::Var(n) if n == "dim" => "dim".to_string(),
                _ => String::new(),
            })
            .collect();
        if let Some(v) = self.scopes.last_mut().unwrap().get_mut(name) {
            v.dims = dims;
        }
    }

    /// Declared bounds, checked where a value is given with the declaration.
    fn check_bounds(&mut self, d: &Decl, py: &str) {
        // A target's own variable outside its bounds depends on the
        // parameters: that is the density's matter, not a mistake.
        if !self.checks || self.target || d.init.is_none() {
            return;
        }
        let bounds = [
            (&d.bounds.lower, "below", ">="),
            (&d.bounds.upper, "above", "<="),
        ];
        for (bound, test, sign) in bounds {
            let Some(e) = bound else { continue };
            let code = self.expr(e).0;
            self.check(
                &format!("_rt.{test}({py}, {code})"),
                e.span,
                format!("`{}` must be {sign} {code}", d.name),
            );
        }
    }

    /// E4: writing a `@warmup` field in `step` after warmup is an error.
    fn warmup_guard(&mut self, name: &str, span: Span) {
        if self.in_step
            && self.checks
            && self.c.warmup_fields.iter().any(|f| f == name)
            && self.lookup(name).is_some_and(|v| v.py == py_name(name))
        {
            let k = self.c.kernel.name.clone();
            self.check(
                "is_warmup == 0",
                span,
                format!(
                    "kernel `{k}`: `{name}` is a @warmup field, written after warmup ended. A \
                     @warmup field is frozen once warmup ends, so the draws come from one fixed \
                     kernel; guard the write with `if (is_warmup)`"
                ),
            );
        }
    }

    fn tuning_defaults(&mut self) {
        let c = self.c;
        self.line("def tuning_defaults(dim):");
        self.indent += 1;
        self.line("\"\"\"The tuning values' defaults, for a target of dimension `dim`.\"\"\"");
        let mut names = vec![];
        for (d, t) in c.kernel.tuning.iter().zip(&c.tuning) {
            let fixed = t.ty == Ty::Int && t.adapt.is_none();
            let code = match &d.init {
                Some(e) => {
                    let (code, ety, _) = self.expr(e);
                    if fixed {
                        format!("_rt.static_int({code})")
                    } else {
                        cast(&t.ty, &ety, &code)
                    }
                }
                // Only @adapt(metric) may go without a default.
                None => match t.ty {
                    Ty::Matrix(..) => "jnp.eye(dim)".to_string(),
                    _ => "jnp.ones(dim)".to_string(),
                },
            };
            let py = self.declare(&t.name, t.ty.clone(), fixed);
            self.line(format!("{py} = {code}"));
            names.push((t.name.clone(), py));
        }
        let dict: Vec<String> = names
            .iter()
            .map(|(n, py)| format!("\"{n}\": {py}"))
            .collect();
        self.line(format!("return {{{}}}", dict.join(", ")));
        self.indent -= 1;
        self.scopes = vec![HashMap::new()];
    }

    /// Binds the context and the tuning values at the top of `init`/`step`,
    /// and remembers the target at `q` (`lp`, and `grad` when computed).
    fn bind_context(&mut self) {
        let c = self.c;
        let g = self.keeps_grad().then(|| "grad".to_string());
        // In a batch kernel `lp` and `grad` are estimates on an earlier
        // batch: not this step's target at `q`.
        self.memo = if c.uses_batches {
            vec![HashMap::new()]
        } else {
            vec![HashMap::from([("q".to_string(), ("lp".to_string(), g))])]
        };
        self.line("dim = q.shape[0]");
        if c.uses_batches {
            self.line("data_size = logdensity_fn.data_size");
            self.line("batch_size = logdensity_fn.batch_size");
        }
        for (d, t) in c.kernel.tuning.iter().zip(&c.tuning) {
            let fixed = t.ty == Ty::Int && t.adapt.is_none();
            let py = self.declare(&t.name, t.ty.clone(), fixed);
            self.set_dims(&t.name, &d.ty);
            self.line(format!("{py} = tuning[\"{}\"]", t.name));
        }
        match c.metric {
            Some(i) => {
                let py = py_name(&c.tuning[i].name);
                self.line(format!("metric = {py}"));
            }
            None => self.line("metric = jnp.ones(dim)"),
        }
        if self.any_fn_needs_ctx() {
            self.line(
                "_cx = _rt.Context(q, lp, grad, dim, metric, is_warmup, iteration, logdensity_fn)",
            );
        }
    }

    fn init(&mut self) {
        let c = self.c;
        self.line("def init(key, position, logdensity_fn, tuning):");
        self.indent += 1;
        self.line(
            "\"\"\"The chain's first state, at `position`, and an error code (0: none).\"\"\"",
        );
        self.line("q = _rt.real(position)");
        self.line("lp, grad = _rt.evaluate(logdensity_fn, q, USES_GRAD)");
        self.line("is_warmup = _rt.integer(1)");
        self.line("iteration = _rt.integer(0)");
        self.bind_context();
        self.line("_err = _rt.no_error()");
        self.line("_n = _rt.no_counts()  # not reported: the first saved row starts after warmup");
        self.checks = true;
        for d in &c.kernel.state {
            // As on the CPU: a state variable's bounds are not checked.
            let d = Decl {
                bounds: Default::default(),
                ..d.clone()
            };
            self.decl(&d);
        }
        if let Some(b) = &c.kernel.init {
            self.block(b);
        }
        self.checks = false;
        let mut fields = self.state_fields();
        if self.keeps_hess() {
            self.line("_, _, _hess = _b.log_density_hessian(logdensity_fn, q)");
            fields.insert_str(
                fields.len() - 1,
                if c.kernel.state.is_empty() {
                    "\"_hess\": _hess"
                } else {
                    ", \"_hess\": _hess"
                },
            );
        }
        self.line(format!(
            "return _rt.KernelState(q, lp, grad, {fields}, iteration), _err"
        ));
        self.indent -= 1;
        self.scopes = vec![HashMap::new()];
    }

    fn state_fields(&self) -> String {
        let fields: Vec<String> = self
            .c
            .kernel
            .state
            .iter()
            .map(|d| format!("\"{}\": {}", d.name, py_name(&d.name)))
            .collect();
        format!("{{{}}}", fields.join(", "))
    }

    fn step(&mut self) {
        let c = self.c;
        let k = &c.kernel;
        self.line("def step(key, state, logdensity_fn, tuning, is_warmup):");
        self.indent += 1;
        self.line(format!(
            "\"\"\"One step of `{}`. Returns the next state and what the step reports.\"\"\"",
            k.name
        ));
        self.line("q, lp, grad = state.q, state.lp, state.grad");
        self.line("iteration = state.iteration + 1");
        self.bind_context();
        for d in &k.state {
            let ty = decl_ty(&d.ty).unwrap_or(Ty::Void);
            let py = self.declare(&d.name, ty, false);
            self.set_exact(&d.name, &d.ty);
            self.set_dims(&d.name, &d.ty);
            self.line(format!("{py} = state.fields[\"{}\"]", d.name));
        }
        let keeps_hess = self.keeps_hess();
        if keeps_hess {
            self.line("_hess = state.fields[\"_hess\"]");
            self.hmemo = vec![HashMap::from([("q".to_string(), "_hess".to_string())])];
            self.line("_t = _rt.no_terminal(q, hess=_hess)");
        } else {
            self.line("_t = _rt.no_terminal(q)");
        }
        self.line("_err = _rt.no_error()");
        self.line("_n = _rt.no_counts()");
        for s in &c.stats {
            self.line(format!("{} = _rt.real(_rt.NAN)", stat_py(s)));
            self.line(format!("{} = _rt.integer(0)", seen_py(s)));
        }
        self.checks = true;
        self.in_step = true;
        if let Some(b) = &k.step {
            self.block(b);
        }
        self.checks = false;
        self.in_step = false;
        let stats: Vec<String> = c
            .stats
            .iter()
            .map(|s| format!("\"{s}\": {}", stat_py(s)))
            .collect();
        let seen: Vec<String> = c
            .stats
            .iter()
            .map(|s| format!("\"{s}\": {}", seen_py(s)))
            .collect();
        let fields = self.state_fields();
        self.line("return _rt.finish(");
        self.indent += 1;
        self.line("key, state, _t, logdensity_fn,");
        self.line("iteration=iteration,");
        self.line(format!("fields={fields},"));
        self.line(format!("stats={{{}}},", stats.join(", ")));
        self.line(format!("reported={{{}}},", seen.join(", ")));
        self.line("uses_grad=USES_GRAD,");
        self.line("error=_err,");
        self.line("counts=_n,");
        self.line(format!(
            "evaluated={},",
            if self.all_evaluated { "True" } else { "False" }
        ));
        if keeps_hess {
            self.line(format!(
                "hess_evaluated={},",
                if self.all_hess_known { "True" } else { "False" }
            ));
        }
        self.indent -= 1;
        self.line(")");
        self.indent -= 1;
    }

    fn function(&mut self, f: &FunDef, label: &str) {
        let info = self.funs[&f.name].clone();
        self.file = f.origin.clone().unwrap_or_else(|| self.c.file.clone());
        let at = match &f.origin {
            Some(o) => format!("{o}:{}", f.span.line),
            None => format!("{label}:{}", f.span.line),
        };
        let mut params = vec![];
        if info.ctx {
            params.push("_cx".to_string());
        }
        params.extend(info.threads());
        let saved = std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
        self.memo = vec![HashMap::new()];
        self.hmemo = vec![HashMap::new()];
        self.in_fn = true;
        for (t, n) in &f.params {
            params.push(self.declare(n, unsized_ty(t), false));
            if self.target {
                self.scopes
                    .last_mut()
                    .unwrap()
                    .get_mut(n)
                    .unwrap()
                    .full_param = true;
            }
        }
        self.line(format!("# {} -- {at}", f.name));
        self.line(format!("def {}({}):", info.py, params.join(", ")));
        self.indent += 1;
        self.checks = info.checks;
        self.fn_body(&f.body.stmts, &info);
        self.checks = false;
        self.indent -= 1;
        self.in_fn = false;
        self.scopes = saved;
        self.memo = vec![HashMap::new()];
        self.hmemo = vec![HashMap::new()];
        self.file = self.c.file.clone();
    }

    /// A function body: statements, then a value returned at the end, or
    /// `if (c) return a; ...; return b;`, which becomes a `lax.cond`.
    fn fn_body(&mut self, stmts: &[Stmt], f: &Fun) {
        for (i, s) in stmts.iter().enumerate() {
            let last = i + 1 == stmts.len();
            match s {
                Stmt::Return(e, _) if last => {
                    let ret = match e {
                        Some(e) => {
                            let (code, ety, _) = self.expr(e);
                            cast(&f.ret, &ety, &code)
                        }
                        None => "None".into(),
                    };
                    let mut parts = vec![ret];
                    parts.extend(f.threads());
                    self.line(format!("return {}", parts.join(", ")));
                    return;
                }
                Stmt::If {
                    cond, then, els, ..
                } if always_returns_stmt(then)
                    && (els.as_ref().is_some_and(|e| always_returns_stmt(e))
                        || (els.is_none() && !last)) =>
                {
                    let c = self.cond(cond);
                    let n = self.fresh("");
                    let (t, el) = (format!("_then{n}"), format!("_else{n}"));
                    // `key` / `_n` go in as operands: a branch that draws
                    // rebinds them, which would make them its own locals.
                    let threads = f.threads();
                    let (params, unpack, operands) = if threads.is_empty() {
                        (String::new(), None, String::new())
                    } else {
                        let (lhs, rhs) = tuple_code(&threads);
                        (
                            "_c".to_string(),
                            Some(format!("{lhs} = _c")),
                            format!(", {rhs}"),
                        )
                    };
                    for (name, body) in [(&t, None), (&el, Some(()))] {
                        self.line(format!("def {name}({params}):"));
                        self.indent += 1;
                        if let Some(u) = &unpack {
                            self.line(u);
                        }
                        self.push();
                        match (body, els) {
                            (None, _) => self.fn_body(stmt_list(then), f),
                            (Some(()), Some(e)) => self.fn_body(stmt_list(e), f),
                            (Some(()), None) => self.fn_body(&stmts[i + 1..], f),
                        }
                        self.pop();
                        self.indent -= 1;
                    }
                    self.line(format!("return lax.cond({c}, {t}, {el}{operands})"));
                    return;
                }
                Stmt::Block(b) if last => {
                    self.push();
                    self.fn_body(&b.stmts, f);
                    self.pop();
                    return;
                }
                s if contains_return(s) => {
                    self.err(
                        s.span(),
                        "a `return` before the end of a function (other than \
                         `if (...) return a; ... return b;`)",
                    );
                    return;
                }
                s => self.stmt(s),
            }
        }
        // A void function that ends without `return`.
        let mut parts = vec!["None".to_string()];
        parts.extend(f.threads());
        self.line(format!("return {}", parts.join(", ")));
    }

    // ---- statements --------------------------------------------------------------

    fn block(&mut self, b: &Block) {
        self.push();
        self.stmts(&b.stmts);
        self.pop();
    }

    /// A statement list. Inside a loop with `break` / `continue`, what
    /// follows a statement that may leave the iteration runs only while the
    /// iteration goes on.
    fn stmts(&mut self, list: &[Stmt]) {
        for (i, s) in list.iter().enumerate() {
            self.stmt(s);
            let rest = &list[i + 1..];
            if rest.is_empty() || !exits_iteration(s) {
                continue;
            }
            let Some(live) = self.loops.last().and_then(LoopFlags::live) else {
                continue;
            };
            let refs: Vec<&Stmt> = rest.iter().collect();
            let carry = self.carry(&refs);
            if carry.is_empty() {
                self.dry_run(&refs);
                return;
            }
            let n = self.fresh("");
            let (t, el) = (format!("_live{n}"), format!("_skip{n}"));
            let (lhs, rhs) = tuple_code(&carry);
            self.line(format!("def {t}(_c):"));
            self.indent += 1;
            self.line(format!("{lhs} = _c"));
            self.push();
            self.stmts(rest);
            self.pop();
            self.line(format!("return {rhs}"));
            self.indent -= 1;
            self.line(format!("def {el}(_c):"));
            self.indent += 1;
            self.line("return _c");
            self.indent -= 1;
            self.line(format!("{lhs} = lax.cond({live}, {t}, {el}, {rhs})"));
            for v in &carry {
                self.invalidate(v);
            }
            return;
        }
    }

    fn decl(&mut self, d: &Decl) {
        let Some(ty) = decl_ty(&d.ty) else {
            return;
        };
        if let TypeExpr::Array(_, cap) = &d.ty {
            let Some(cap) = cap else {
                self.err(d.span, "a growable array without a capacity");
                return;
            };
            let fixed = cap.fixed;
            let (cap, _, _) = self.expr(&cap.expr);
            let py = py_name(&d.name);
            match &d.init {
                Some(e) => {
                    let (code, _, _) = self.expr(e);
                    let exact = if fixed { ", exact=True" } else { "" };
                    self.line(format!("{py}, _over = _rt.array_fit({cap}, {code}{exact})"));
                    let k = self.c.kernel.name.clone();
                    let msg = if fixed {
                        fixed_msg(&d.name)
                    } else {
                        capacity_msg(&d.name, &k)
                    };
                    self.check("_over", d.span, msg);
                }
                None => {
                    let z = self.zero(&d.ty);
                    self.line(format!("{py} = {z}"));
                }
            }
            self.declare(&d.name, ty, false);
            self.set_exact(&d.name, &d.ty);
            return;
        }
        let fixed = ty == Ty::Int
            && !self.assigned.contains(&d.name)
            && d.init.as_ref().is_some_and(|e| self.is_fixed(e));
        let code = match &d.init {
            Some(e) => {
                let (code, ety, _) = self.expr(e);
                if fixed {
                    code
                } else {
                    cast(&ty, &ety, &code)
                }
            }
            None => self.zero(&d.ty),
        };
        let py = self.declare(&d.name, ty, fixed);
        self.set_dims(&d.name, &d.ty);
        self.line(format!("{py} = {code}"));
        self.check_bounds(d, &py);
        self.invalidate(&py);
        if let Some(e) = &d.init {
            self.note_copy(&py, e);
        }
    }

    fn zero(&mut self, t: &TypeExpr) -> String {
        match t {
            TypeExpr::Int => "_rt.integer(0)".into(),
            TypeExpr::Real => "_rt.real(0)".into(),
            TypeExpr::Vector(Some(n)) => {
                let (n, _, _) = self.expr(n);
                format!("jnp.zeros({n})")
            }
            TypeExpr::Matrix(Some((r, c))) => {
                let (r, _, _) = self.expr(r);
                let (c, _, _) = self.expr(c);
                format!("jnp.zeros(({r}, {c}))")
            }
            TypeExpr::Array(t, Some(cap)) => {
                let fixed = cap.fixed;
                let (cap, _, _) = self.expr(&cap.expr);
                let elem = self.zero(t);
                if fixed {
                    format!("_rt.array_full({cap}, {elem})")
                } else {
                    format!("_rt.array_empty({cap}, {elem})")
                }
            }
            TypeExpr::Tuple(ts) => {
                let parts: Vec<String> = ts.iter().map(|t| self.zero(t)).collect();
                format!(
                    "({}{})",
                    parts.join(", "),
                    if parts.len() == 1 { "," } else { "" }
                )
            }
            _ => "None".into(),
        }
    }

    fn stmt(&mut self, s: &Stmt) {
        match s {
            Stmt::Decl(d) => self.decl(d),
            Stmt::Assign {
                target, op, value, ..
            } => self.assign(target, *op, value),
            Stmt::Destructure { targets, value, .. } => self.destructure(targets, value),
            Stmt::If {
                cond, then, els, ..
            } => self.if_stmt(cond, then, els.as_deref()),
            Stmt::For {
                var, lo, hi, body, ..
            } => self.for_stmt(var, lo, hi, body),
            Stmt::While { cond, body, span } => self.while_stmt(cond, body, *span),
            Stmt::Return(_, sp) => self.err(*sp, "a `return` here"),
            Stmt::Break(sp) | Stmt::Continue(sp) => {
                let brk = matches!(s, Stmt::Break(_));
                let flags = self.loops.last().cloned().unwrap_or_default();
                match if brk { flags.brk } else { flags.cnt } {
                    Some(f) => self.line(format!("{f} = jnp.asarray(True)")),
                    None => self.err(*sp, "`break` / `continue` here"),
                }
            }
            Stmt::Block(b) => self.block(b),
            Stmt::Expr(e) => self.expr_stmt(e),
        }
    }

    fn assign(&mut self, target: &LValue, op: AssignOp, value: &Expr) {
        let Some(var) = self.lookup(&target.name).cloned() else {
            return;
        };
        self.warmup_guard(&target.name, target.span);
        let idx = lvalue_idx(target);
        if let Ty::Array(elem, _) = &var.ty {
            self.assign_array(target, &idx, &var, elem, op, value);
            return;
        }
        let rhs = self.expr(value);
        let bin = match op {
            AssignOp::Set => None,
            AssignOp::Add => Some(BinOp::Add),
            AssignOp::Sub => Some(BinOp::Sub),
            AssignOp::Mul => Some(BinOp::Mul),
            AssignOp::Div => Some(BinOp::Div),
        };
        self.check_int_division(&var.ty, op, value, &rhs, target.span);
        if idx.is_empty() {
            let new = match bin {
                None => rhs,
                Some(op) => self.binop(op, (var.py.clone(), var.ty.clone(), ATOM), rhs),
            };
            let code = cast(&var.ty, &new.1, &new.0);
            self.line(format!("{} = {code}", var.py));
            self.invalidate(&var.py);
            if bin.is_none() {
                self.note_copy(&var.py, value);
            }
            return;
        } else {
            let ety = sliced_ty(&var.ty, &idx);
            self.check_indices(&var.py, &idx, target.span, &target.name);
            let idx = self.py_index(&idx);
            let elem = (format!("{}[{idx}]", var.py), ety, ATOM);
            let new = match bin {
                None => rhs,
                Some(op) => self.binop(op, elem, rhs),
            };
            self.line(format!("{0} = {0}.at[{idx}].set({1})", var.py, new.0));
        }
        self.invalidate(&var.py);
    }

    /// `a = b`, `a[i] = x`, `a[i, j] += x`, `a[2:3] = b` on an array.
    fn assign_array(
        &mut self,
        target: &LValue,
        idx: &[Idx],
        var: &Var,
        elem: &Ty,
        op: AssignOp,
        value: &Expr,
    ) {
        let k = self.c.kernel.name.clone();
        if self.in_fn {
            self.err(target.span, "writing an array inside a function");
            return;
        }
        let exact = |level: usize| var.exact.get(level).copied().unwrap_or(false);
        let msg = |level: usize| {
            if exact(level) {
                fixed_msg(&target.name)
            } else {
                capacity_msg(&target.name, &k)
            }
        };
        if idx.is_empty() {
            let (code, _, _) = self.expr(value);
            let ex = if exact(0) { ", exact=True" } else { "" };
            self.line(format!(
                "{0}, _over = _rt.array_assign({0}, {code}{ex})",
                var.py
            ));
            self.check("_over", target.span, msg(0));
            self.invalidate(&var.py);
            return;
        }
        if let [Idx::Range(lo, hi)] = idx {
            // S7: `a[lo:hi] = b` (a whole array of the same length).
            let (lo, hi) = self.py_range(lo.as_ref(), hi.as_ref());
            self.check(
                &format!("_rt.slice_out_of_range({}, {lo}, {hi})", var.py),
                target.span,
                format!(
                    "`{}`: a slice out of range 1..size({})",
                    target.name, target.name
                ),
            );
            let (code, _, _) = self.expr(value);
            self.line(format!(
                "{0}, _over = _rt.array_set_slice({0}, {lo}, {hi}, {code})",
                var.py
            ));
            self.check(
                "_over",
                target.span,
                format!(
                    "`{}`: a slice is assigned an array of a different length",
                    target.name
                ),
            );
            self.invalidate(&var.py);
            return;
        }
        let Idx::At(first) = &idx[0] else {
            self.err(target.span, "a range over an array before another index");
            return;
        };
        let i = self.expr(first).0;
        self.check(
            &format!("_rt.out_of_range({}, {i})", var.py),
            target.span,
            format!(
                "`{}`: index out of range 1..size({})",
                target.name, target.name
            ),
        );
        let current = format!("_rt.array_get({}, {i})", var.py);
        let new = self.update_elem((current, elem.clone()), &idx[1..], op, value);
        let ex = if exact(1) { ", exact=True" } else { "" };
        self.line(format!(
            "{0}, _over = _rt.array_set({0}, {i}, {new}{ex})",
            var.py
        ));
        if matches!(elem, Ty::Array(..)) {
            self.check("_over", target.span, msg(1));
        }
        self.invalidate(&var.py);
    }

    /// `h /= n` on ints.
    fn check_int_division(
        &mut self,
        ty: &Ty,
        op: AssignOp,
        value: &Expr,
        rhs: &(String, Ty, u8),
        span: Span,
    ) {
        if op == AssignOp::Div
            && *ty == Ty::Int
            && rhs.1 == Ty::Int
            && may_divide_by_zero(BinOp::Div, value)
        {
            let test = format!("_rt.is_zero({})", rhs.0);
            self.check(&test, span, "integer division by zero".into());
        }
    }

    /// The new value of an element after `elem[rest] op= value`.
    fn update_elem(
        &mut self,
        (cur, ty): (String, Ty),
        rest: &[Idx],
        op: AssignOp,
        value: &Expr,
    ) -> String {
        let bin = match op {
            AssignOp::Set => None,
            AssignOp::Add => Some(BinOp::Add),
            AssignOp::Sub => Some(BinOp::Sub),
            AssignOp::Mul => Some(BinOp::Mul),
            AssignOp::Div => Some(BinOp::Div),
        };
        if rest.is_empty() {
            let rhs = self.expr(value);
            self.check_int_division(&ty, op, value, &rhs, value.span);
            let new = match bin {
                None => rhs,
                Some(op) => self.binop(op, (cur, ty.clone(), ATOM), rhs),
            };
            return cast(&ty, &new.1, &new.0);
        }
        if let Ty::Array(inner, _) = &ty {
            match &rest[0] {
                Idx::At(i) => {
                    let i = self.expr(i).0;
                    let get = format!("_rt.array_get({cur}, {i})");
                    let new = self.update_elem((get, (**inner).clone()), &rest[1..], op, value);
                    return format!("_rt.array_set({cur}, {i}, {new})[0]");
                }
                Idx::Range(lo, hi) => {
                    let (lo, hi) = self.py_range(lo.as_ref(), hi.as_ref());
                    let (code, _, _) = self.expr(value);
                    return format!("_rt.array_set_slice({cur}, {lo}, {hi}, {code})[0]");
                }
            }
        }
        let ety = sliced_ty(&ty, rest);
        let span = value.span;
        self.check_indices(&cur, rest, span, "an element");
        let idx = self.py_index(rest);
        let elem = (format!("{cur}[{idx}]"), ety, ATOM);
        let rhs = self.expr(value);
        let new = match bin {
            None => rhs,
            Some(op) => self.binop(op, elem, rhs),
        };
        format!("{cur}.at[{idx}].set({})", new.0)
    }

    fn destructure(&mut self, targets: &[DestructTarget], value: &Expr) {
        for t in targets {
            if let DestructTarget::Existing(n, sp) = t {
                self.warmup_guard(n, *sp);
                if matches!(self.lookup(n).map(|v| &v.ty), Some(Ty::Array(..))) {
                    self.err(*sp, "a growable array assigned by destructuring");
                }
            }
        }
        let (code, ty, _) = self.expr(value);
        let elems = match &ty {
            Ty::Tuple(ts) => ts.clone(),
            _ => vec![Ty::Void; targets.len()],
        };
        let mut names = vec![];
        for (t, ety) in targets.iter().zip(elems) {
            match t {
                DestructTarget::Declare(te, n, _) => {
                    let ty = decl_ty(te).unwrap_or(ety);
                    names.push(self.declare(n, ty, false));
                }
                DestructTarget::Existing(n, _) => {
                    let py = self.lookup(n).map_or_else(|| py_name(n), |v| v.py.clone());
                    names.push(py);
                }
            }
        }
        // `_v1, _n = _rt.counted(...)` just written for this value:
        // destructure there, `(a, b), _n = _rt.counted(...)`.
        let counted = format!("{code}, _n = _rt.counted(");
        let last_start = self.out[..self.out.len().saturating_sub(1)]
            .rfind('\n')
            .map_or(0, |i| i + 1);
        if code.starts_with("_v") && self.out[last_start..].trim_start().starts_with(&counted) {
            let line = self.out.split_off(last_start);
            self.out.push_str(&line.replacen(
                &format!("{code}, _n ="),
                &format!("({}), _n =", names.join(", ")),
                1,
            ));
        } else {
            self.line(format!("{} = {code}", names.join(", ")));
        }
        for n in &names {
            self.invalidate(n);
        }
        // `(lp_x, g_x) = log_density_grad(x)`: the target at `x`;
        // `(q1, p1, lp1, g1) = leapfrog(...)`: the target at `q1`.
        // Remembered for `propose(x)` and later evaluations at `x`.
        if let ExprKind::Call { name, args, .. } = &value.kind {
            let at = match (density_name(name), &args[..], names.len()) {
                (
                    "log_density_grad",
                    [Expr {
                        kind: ExprKind::Var(x),
                        ..
                    }],
                    2,
                ) => self.lookup(x).map(|v| (v.py.clone(), 0, 1)),
                ("leapfrog", _, 4) => Some((names[0].clone(), 2, 3)),
                (
                    "log_density_hessian",
                    [Expr {
                        kind: ExprKind::Var(x),
                        ..
                    }],
                    3,
                ) => {
                    let x = self
                        .lookup(x)
                        .map(|v| v.py.clone())
                        .or_else(|| (x == "q" && !self.in_fn).then(|| "q".to_string()));
                    if let Some(x) = &x {
                        let h = names[2].clone();
                        self.hmemo.last_mut().unwrap().insert(x.clone(), h);
                    }
                    x.map(|x| (x, 0, 1))
                }
                _ => None,
            };
            if let Some((x, lp, g)) = at {
                let entry = (names[lp].clone(), Some(names[g].clone()));
                self.memo.last_mut().unwrap().insert(x, entry);
            }
        }
    }

    fn expr_stmt(&mut self, e: &Expr) {
        let ExprKind::Call { name, args, .. } = &e.kind else {
            let (code, _, _) = self.expr(e);
            self.line(code);
            return;
        };
        match name.as_str() {
            "propose" | "move" => {
                let (q_new, _, _) = self.expr(&args[0]);
                let mut parts = vec![q_new.clone()];
                if name == "propose" {
                    let (corr, _, _) = self.expr(&args[1]);
                    parts.push(corr);
                }
                // Known when the gradient is too, or when none is needed.
                let uses_grad = self.keeps_grad();
                // A batch kernel staying at `q` keeps the estimates it holds
                // there: they are not this step's target at `q` (so not
                // reused for an evaluation), but they are what `lp` and
                // `grad` mean in such a kernel.
                let stays = self.c.uses_batches
                    && !self.in_fn
                    && matches!(&args[0].kind, ExprKind::Var(x) if x == "q" && self.lookup(x).is_none());
                let known = self.known_at(&args[0]).or_else(|| {
                    stays.then(|| ("lp".to_string(), uses_grad.then(|| "grad".to_string())))
                });
                match known {
                    Some((lp, Some(g))) => {
                        parts.push(format!("lp={lp}"));
                        parts.push(format!("grad={g}"));
                    }
                    Some((lp, None)) if !uses_grad => parts.push(format!("lp={lp}")),
                    _ => self.all_evaluated = false,
                }
                if self.keeps_hess() {
                    match self.hess_at(&args[0]) {
                        Some(h) => parts.push(format!("hess={h}")),
                        None => {
                            parts.push("hess=_rt.no_hess(_hess)".into());
                            self.all_hess_known = false;
                        }
                    }
                }
                self.line(format!("_t = _rt.{name}({})", parts.join(", ")));
            }
            // Rough edge 56: print lowers to nothing on JAX (no host
            // callbacks); the checker warns.
            "print" => {}
            "stat" => {
                let ExprKind::Str(s) = &args[0].kind else {
                    return;
                };
                let (v, _, _) = self.expr(&args[1]);
                self.line(format!("{} = _rt.real({v})", stat_py(s)));
                self.line(format!("{} = _rt.integer(1)", seen_py(s)));
            }
            "append" => {
                let ExprKind::Var(a) = &args[0].kind else {
                    return;
                };
                let Some(var) = self.lookup(a).cloned() else {
                    return;
                };
                if self.in_fn {
                    self.err(e.span, "writing a growable array inside a function");
                    return;
                }
                self.warmup_guard(a, e.span);
                let (x, _, _) = self.expr(&args[1]);
                self.line(format!("{0}, _over = _rt.array_append({0}, {x})", var.py));
                let k = self.c.kernel.name.clone();
                self.check(
                    "_over",
                    e.span,
                    format!(
                        "append(): `{a}` is full: kernel `{k}` declared it to hold at most its \
                         capacity. help: raise the capacity in its declaration \
                         (`array[<= N] ...`), or with --set if it names a tuning value"
                    ),
                );
                self.invalidate(&var.py);
            }
            _ => match self.funs.get(name).cloned() {
                Some(f) if !f.threads().is_empty() => {
                    let args = self.call_args(args, &f);
                    self.threaded_call("_", &f, &args);
                }
                _ => {
                    let (code, _, _) = self.expr(e);
                    self.line(code);
                }
            },
        }
    }

    /// A statement with no visible effect is not written out, but it is
    /// still lowered (into a scratch buffer), so that anything in it the
    /// backend cannot lower is reported.
    fn dry_run(&mut self, stmts: &[&Stmt]) {
        let (out, counter) = (std::mem::take(&mut self.out), self.counter);
        self.push();
        for s in stmts {
            self.stmt(s);
        }
        self.pop();
        self.out = out;
        self.counter = counter;
    }

    fn if_stmt(&mut self, cond: &Expr, then: &Stmt, els: Option<&Stmt>) {
        let c = self.cond(cond);
        let mut both = vec![then];
        both.extend(els);
        let carry = self.carry(&both);
        if carry.is_empty() {
            // Nothing it does is visible after it: no effect.
            self.dry_run(&both);
            return;
        }
        let n = self.fresh("");
        let (t, el) = (format!("_then{n}"), format!("_else{n}"));
        let (lhs, rhs) = tuple_code(&carry);
        self.branch_def(&t, &lhs, &rhs, Some(then));
        self.branch_def(&el, &lhs, &rhs, els);
        self.line(format!("{lhs} = lax.cond({c}, {t}, {el}, {rhs})"));
        for v in &carry {
            self.invalidate(v);
        }
    }

    fn branch_def(&mut self, name: &str, lhs: &str, rhs: &str, body: Option<&Stmt>) {
        self.line(format!("def {name}(_c):"));
        self.indent += 1;
        self.line(format!("{lhs} = _c"));
        self.push();
        if let Some(b) = body {
            self.stmt(b);
        }
        self.pop();
        self.line(format!("return {rhs}"));
        self.indent -= 1;
    }

    /// A loop's `break` / `continue` flags, declared before it.
    fn loop_flags(&mut self, body: &Stmt) -> LoopFlags {
        let (b, c) = loop_exits(body);
        let mut f = LoopFlags::default();
        if b {
            let n = self.fresh("_brk");
            self.line(format!("{n} = jnp.asarray(False)"));
            f.brk = Some(n);
        }
        if c {
            let n = self.fresh("_cnt");
            self.line(format!("{n} = jnp.asarray(False)"));
            f.cnt = Some(n);
        }
        f
    }

    /// A loop body: the `continue` flag starts each iteration cleared.
    fn loop_body(&mut self, body: &Stmt, flags: &LoopFlags) {
        if let Some(c) = &flags.cnt {
            self.line(format!("{c} = jnp.asarray(False)"));
        }
        self.loops.push(flags.clone());
        self.stmts(stmt_list(body));
        self.loops.pop();
    }

    fn set_up_to(&mut self, var: &str, start: &ExprKind, end: &str) {
        if matches!(start, ExprKind::Int(n) if *n >= 1) {
            if let Some(v) = self.scopes.last_mut().unwrap().get_mut(var) {
                v.up_to = Some(end.to_string());
            }
        }
    }

    fn for_stmt(&mut self, var: &str, lo: &Expr, hi: &Expr, body: &Stmt) {
        let start = lo.kind.clone();
        let (lo, _, _) = self.expr(lo);
        let (hi, _, hp) = self.expr(hi);
        let facts = self.loop_facts(body);
        let flags = self.loop_flags(body);
        self.push();
        let iv = self.declare(var, Ty::Int, false);
        self.set_up_to(var, &start, &hi);
        self.loops.push(flags.clone());
        let carry = self.carry(&[body]);
        self.loops.pop();
        if carry.is_empty() {
            self.loops.push(flags.clone());
            self.dry_run(&[body]);
            self.loops.pop();
            self.pop();
            return;
        }
        self.pop();
        // What the body assigns is not what it was before the loop in a
        // later iteration: only facts the body keeps survive.
        for v in &carry {
            self.invalidate(v);
        }
        if let Some(brk) = flags.brk.clone() {
            // `break`: a while loop that also stops on the flag.
            let n = self.fresh("");
            let (cf, bf, hv) = (format!("_cond{n}"), format!("_body{n}"), format!("_hi{n}"));
            let iname = format!("_i{n}");
            let mut all = vec![iname.clone()];
            all.extend(carry.iter().cloned());
            let (lhs, rhs) = tuple_code(&all);
            self.line(format!("{hv} = {hi}"));
            self.line(format!("{iname} = _rt.integer({lo})"));
            self.line(format!("def {cf}(_c):"));
            self.indent += 1;
            self.line(format!("{lhs} = _c"));
            self.line(format!("return ({iname} <= {hv}) & ~{brk}"));
            self.indent -= 1;
            self.line(format!("def {bf}(_c):"));
            self.indent += 1;
            self.line(format!("{lhs} = _c"));
            self.push();
            self.add_facts(&facts);
            let iv = self.declare(var, Ty::Int, false);
            self.set_up_to(var, &start, &hi);
            self.line(format!("{iv} = {iname}"));
            self.loop_body(body, &flags);
            self.pop();
            let mut ret = vec![format!("{iname} + 1")];
            ret.extend(carry.iter().cloned());
            self.line(format!("return ({})", ret.join(", ")));
            self.indent -= 1;
            self.line(format!("{lhs} = lax.while_loop({cf}, {bf}, {rhs})"));
        } else {
            let n = self.fresh("_for");
            let (lhs, rhs) = tuple_code(&carry);
            self.line(format!("def {n}({iv}, _c):"));
            self.indent += 1;
            self.line(format!("{lhs} = _c"));
            self.push();
            self.add_facts(&facts);
            self.declare(var, Ty::Int, false);
            self.set_up_to(var, &start, &hi);
            self.loop_body(body, &flags);
            self.pop();
            self.line(format!("return {rhs}"));
            self.indent -= 1;
            self.line(format!(
                "{lhs} = lax.fori_loop({lo}, {} + 1, {n}, {rhs})",
                wrap(&hi, hp, ADD)
            ));
        }
        for v in &carry {
            self.invalidate(v);
        }
        self.add_facts(&facts);
    }

    fn while_stmt(&mut self, cond: &Expr, body: &Stmt, span: Span) {
        if self.draws(cond) {
            self.err(span, "random numbers in a `while` condition");
            return;
        }
        if self.evaluates(cond) {
            self.err(span, "evaluating the target in a `while` condition");
            return;
        }
        let facts = self.loop_facts(body);
        let flags = self.loop_flags(body);
        self.loops.push(flags.clone());
        let mut carry = self.carry(&[body]);
        self.loops.pop();
        if carry.is_empty() {
            self.loops.push(flags.clone());
            self.dry_run(&[body]);
            self.loops.pop();
            return;
        }
        // A condition gives no `_err`. What it checks is checked where it is
        // about to be evaluated: before the loop, and at the end of its body.
        let cond_may_fail = self.checks && self.expr_may_fail(cond);
        if cond_may_fail {
            self.cond(cond);
            if !carry.iter().any(|v| v == "_err") {
                carry.push("_err".to_string());
            }
        }
        for v in &carry {
            self.invalidate(v);
        }
        let n = self.fresh("");
        let (cf, bf) = (format!("_cond{n}"), format!("_body{n}"));
        let (lhs, rhs) = tuple_code(&carry);
        self.line(format!("def {cf}(_c):"));
        self.indent += 1;
        self.line(format!("{lhs} = _c"));
        let checks = std::mem::replace(&mut self.checks, false);
        let c = self.cond(cond);
        self.checks = checks;
        let mut goes_on = vec![];
        if carry.iter().any(|v| v == "_err") {
            // After an error the values are not the kernel's: the loop
            // might never end.
            goes_on.push("(_err == 0)".to_string());
        }
        goes_on.extend(flags.brk.iter().map(|b| format!("~{b}")));
        if goes_on.is_empty() {
            self.line(format!("return {c}"));
        } else {
            self.line(format!("return {} & ({c})", goes_on.join(" & ")));
        }
        self.indent -= 1;
        self.line(format!("def {bf}(_c):"));
        self.indent += 1;
        self.line(format!("{lhs} = _c"));
        self.push();
        self.add_facts(&facts);
        self.loop_body(body, &flags);
        self.pop();
        if cond_may_fail {
            match &flags.brk {
                Some(b) => self.guarded_by(format!("~{b}"), |s| s.cond(cond)),
                None => self.cond(cond),
            };
        }
        self.line(format!("return {rhs}"));
        self.indent -= 1;
        self.line(format!("{lhs} = lax.while_loop({cf}, {bf}, {rhs})"));
        for v in &carry {
            self.invalidate(v);
        }
        self.add_facts(&facts);
    }

    /// The Python names a statement assigns that live outside it: its
    /// carry through `lax` control flow, in first-assignment order.
    fn carry(&self, stmts: &[&Stmt]) -> Vec<String> {
        let mut out: Vec<String> = vec![];
        let mut local: BTreeSet<String> = BTreeSet::new();
        for s in stmts {
            self.carry_stmt(s, &mut local, &mut out, false);
        }
        out
    }

    /// `inner`: inside a loop nested in the statements, whose `break` /
    /// `continue` are its own.
    fn carry_stmt(
        &self,
        s: &Stmt,
        local: &mut BTreeSet<String>,
        out: &mut Vec<String>,
        inner: bool,
    ) {
        let add = |name: String, out: &mut Vec<String>| {
            if !out.contains(&name) {
                out.push(name);
            }
        };
        let mut exprs: Vec<&Expr> = vec![];
        let mut may_fail = false;
        match s {
            Stmt::Decl(d) => {
                local.insert(d.name.clone());
                exprs.extend(d.init.iter());
                if d.init.is_some() && decl_has_check(d) {
                    may_fail = true;
                }
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                exprs.push(value);
                exprs.extend(target.exprs());
                may_fail |= *op == AssignOp::Div && may_divide_by_zero(BinOp::Div, value);
                if self.c.warmup_fields.contains(&target.name)
                    || local.contains(&target.name)
                    || (!lvalue_idx(target).is_empty()
                        && self.may_be_outside(&target.name, &lvalue_idx(target)))
                    || matches!(
                        self.lookup(&target.name).map(|v| &v.ty),
                        Some(Ty::Array(..))
                    )
                {
                    may_fail = true;
                }
                if !local.contains(&target.name) {
                    if let Some(v) = self.lookup(&target.name) {
                        add(v.py.clone(), out);
                    }
                }
            }
            Stmt::Destructure { targets, value, .. } => {
                exprs.push(value);
                for t in targets {
                    match t {
                        DestructTarget::Declare(_, n, _) => {
                            local.insert(n.clone());
                        }
                        DestructTarget::Existing(n, _) => {
                            if self.c.warmup_fields.contains(n) {
                                may_fail = true;
                            }
                            if !local.contains(n) {
                                if let Some(v) = self.lookup(n) {
                                    add(v.py.clone(), out);
                                }
                            }
                        }
                    }
                }
            }
            Stmt::If {
                cond, then, els, ..
            } => {
                exprs.push(cond);
                self.carry_stmt(then, local, out, inner);
                if let Some(e) = els {
                    self.carry_stmt(e, local, out, inner);
                }
            }
            Stmt::For {
                var, lo, hi, body, ..
            } => {
                exprs.push(lo);
                exprs.push(hi);
                local.insert(var.clone());
                self.carry_stmt(body, local, out, true);
            }
            Stmt::While { cond, body, .. } => {
                exprs.push(cond);
                self.carry_stmt(body, local, out, true);
            }
            Stmt::Block(b) => {
                for s in &b.stmts {
                    self.carry_stmt(s, local, out, inner);
                }
            }
            Stmt::Expr(e) => {
                exprs.push(e);
                if let ExprKind::Call { name, args, .. } = &e.kind {
                    match name.as_str() {
                        "propose" | "move" => add("_t".into(), out),
                        "append" => {
                            may_fail = true;
                            // It writes its first argument.
                            if let Some(Expr {
                                kind: ExprKind::Var(a),
                                ..
                            }) = args.first()
                            {
                                if !local.contains(a) {
                                    if let Some(v) = self.lookup(a) {
                                        add(v.py.clone(), out);
                                    }
                                }
                            }
                        }
                        "stat" => {
                            if let Some(Expr {
                                kind: ExprKind::Str(s),
                                ..
                            }) = args.first()
                            {
                                add(stat_py(s), out);
                                add(seen_py(s), out);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Stmt::Return(e, _) => exprs.extend(e.iter()),
            Stmt::Break(_) | Stmt::Continue(_) if !inner => {
                let f = self.loops.last().cloned().unwrap_or_default();
                let flag = if matches!(s, Stmt::Break(_)) {
                    f.brk
                } else {
                    f.cnt
                };
                if let Some(flag) = flag {
                    add(flag, out);
                }
            }
            Stmt::Break(_) | Stmt::Continue(_) => {}
        }
        if exprs.iter().any(|e| self.draws(e)) {
            add("key".into(), out);
        }
        if exprs.iter().any(|e| self.evaluates(e)) {
            add("_n".into(), out);
        }
        if exprs.iter().any(|e| self.expr_may_fail(e)) {
            may_fail = true;
        }
        if may_fail && self.checks {
            add("_err".into(), out);
        }
    }

    /// Can evaluating `e` record an error?
    fn expr_may_fail(&self, e: &Expr) -> bool {
        let mut found = false;
        scan_expr(e, &mut |x| {
            found |= match &x.kind {
                ExprKind::Index(b, idx) => {
                    let idx: Vec<Idx> = idx.iter().cloned().map(Idx::At).collect();
                    self.may_be_outside(&base_name(b), &idx)
                }
                ExprKind::Call { name, .. } => match self.funs.get(name) {
                    Some(f) => f.checks,
                    None => has_check(x),
                },
                _ => has_check(x),
            }
        });
        found
    }

    /// Does evaluating `e` evaluate the target?
    fn evaluates(&self, e: &Expr) -> bool {
        let mut d = false;
        scan_expr(e, &mut |x| {
            if let ExprKind::Call { name, .. } = &x.kind {
                if DENSITY_FNS.contains(&name.as_str())
                    || self.funs.get(name).is_some_and(|f| f.evals)
                {
                    d = true;
                }
            }
        });
        d
    }

    /// Does evaluating `e` draw random numbers?
    fn draws(&self, e: &Expr) -> bool {
        let mut d = false;
        scan_expr(e, &mut |x| {
            if let ExprKind::Call { name, .. } = &x.kind {
                if name.ends_with("_rng") || self.funs.get(name).is_some_and(|f| f.draws) {
                    d = true;
                }
            }
        });
        d
    }

    // ---- expressions -------------------------------------------------------------

    /// A condition, as a Python boolean.
    fn cond(&mut self, e: &Expr) -> String {
        match &e.kind {
            ExprKind::Binary(op, a, b) if is_comparison(*op) => {
                let (a, _, ap) = self.expr(a);
                let (b, _, bp) = self.expr(b);
                format!(
                    "{} {} {}",
                    wrap(&a, ap, ADD),
                    py_cmp(*op),
                    wrap(&b, bp, ADD)
                )
            }
            ExprKind::Binary(op @ (BinOp::And | BinOp::Or), a, b) => {
                if self.draws(b) {
                    self.err(b.span, "random numbers on the right of `&&` or `||`");
                }
                let a = self.cond(a);
                let b = self.guarded_by(used_if(*op, &a), |s| s.cond(b));
                let sym = if *op == BinOp::And { "&" } else { "|" };
                format!("({a}) {sym} ({b})")
            }
            ExprKind::Unary(UnOp::Not, a) => {
                let a = self.cond(a);
                format!("~({a})")
            }
            _ => {
                let (code, _, _) = self.expr(e);
                format!("_rt.truthy({code})")
            }
        }
    }

    /// `(code, type, precedence)`.
    fn expr(&mut self, e: &Expr) -> (String, Ty, u8) {
        match &e.kind {
            ExprKind::Int(i) => (i.to_string(), Ty::Int, ATOM),
            ExprKind::Real(x) => (py_real(*x), Ty::Real, ATOM),
            ExprKind::Str(s) => (format!("\"{s}\""), Ty::Str, ATOM),
            ExprKind::Var(n) => {
                if let Some(v) = self.lookup(n) {
                    return (v.py.clone(), v.ty.clone(), ATOM);
                }
                let ty = if n == "metric" && self.c.metric_dense {
                    Ty::Matrix(super::types::Size::Unknown, super::types::Size::Unknown)
                } else {
                    match self
                        .reg
                        .get(n)
                        .or_else(|| self.reg.get_batches(n))
                        .map(|e| &e.kind)
                    {
                        Some(Kind::Value { ty }) => ty(None),
                        _ => Ty::Void,
                    }
                };
                (self.ctx_ref(n), ty, ATOM)
            }
            ExprKind::Call { name, args, .. } => self.call(name, args, e.span),
            ExprKind::Binary(op, a, b) => {
                if matches!(op, BinOp::And | BinOp::Or) && self.draws(b) {
                    self.err(b.span, "random numbers on the right of `&&` or `||`");
                }
                let left = self.expr(a);
                let right = match op {
                    BinOp::And | BinOp::Or => {
                        let left = format!("_rt.truthy({})", left.0);
                        self.guarded_by(used_if(*op, &left), |s| s.expr(b))
                    }
                    _ => self.expr(b),
                };
                if left.1 == Ty::Int && right.1 == Ty::Int && may_divide_by_zero(*op, b) {
                    let test = format!("_rt.is_zero({})", right.0);
                    self.check(&test, e.span, "integer division by zero".into());
                }
                self.binop(*op, left, right)
            }
            ExprKind::Unary(UnOp::Neg, a) => {
                let (a, t, p) = self.expr(a);
                (format!("-{}", wrap(&a, p, POW)), t, UNARY)
            }
            ExprKind::Unary(UnOp::Not, a) => {
                let (a, _, _) = self.expr(a);
                (format!("_rt.not_({a})"), Ty::Int, ATOM)
            }
            ExprKind::Unary(UnOp::Transpose, a) => {
                let (a, t, p) = self.expr(a);
                let t = match t {
                    Ty::Matrix(r, c) => Ty::Matrix(c, r),
                    t => t,
                };
                (format!("{}.T", wrap(&a, p, ATOM)), t, ATOM)
            }
            ExprKind::Cond(c, a, b) => {
                if self.draws(a) || self.draws(b) {
                    self.err(
                        e.span,
                        "random numbers in a branch of `? :` (JAX evaluates both)",
                    );
                }
                let c = self.cond(c);
                let (a, at, _) = self.guarded_by(used_if(BinOp::And, &c), |s| s.expr(a));
                let (b, bt, _) = self.guarded_by(used_if(BinOp::Or, &c), |s| s.expr(b));
                let ty = match (&at, &bt) {
                    (Ty::Int, Ty::Int) => Ty::Int,
                    (Ty::Int | Ty::Real, Ty::Int | Ty::Real) => Ty::Real,
                    _ => at,
                };
                (format!("_rt.where({c}, {a}, {b})"), ty, ATOM)
            }
            ExprKind::Index(base, idx) => {
                let (b, bt, bp) = self.expr(base);
                self.index_expr((b, bt, bp), idx, e.span, &base_name(base))
            }
            ExprKind::Slice(base, idx) => {
                let (b, bt, bp) = self.expr(base);
                self.slice_expr((b, bt, bp), idx, e.span, &base_name(base))
            }
            ExprKind::TupleIndex(t, k) => {
                let (code, ty, p) = self.expr(t);
                let ety = match ty {
                    Ty::Tuple(ts) => ts.get(k - 1).cloned().unwrap_or(Ty::Void),
                    _ => Ty::Void,
                };
                (format!("{}[{}]", wrap(&code, p, ATOM), k - 1), ety, ATOM)
            }
            ExprKind::Tuple(es) => {
                let parts: Vec<(String, Ty, u8)> = es.iter().map(|x| self.expr(x)).collect();
                let code: Vec<&str> = parts.iter().map(|p| p.0.as_str()).collect();
                let tys = parts.iter().map(|p| p.1.clone()).collect();
                (format!("({})", code.join(", ")), Ty::Tuple(tys), ATOM)
            }
        }
    }

    /// `base[idx...]`: an array element (checked), then indices into it.
    fn index_expr(
        &mut self,
        (b, bt, bp): (String, Ty, u8),
        idx: &[Expr],
        span: Span,
        name: &str,
    ) -> (String, Ty, u8) {
        if idx.is_empty() {
            return (b, bt, bp);
        }
        if let Ty::Array(elem, _) = bt {
            let (i, _, _) = self.expr(&idx[0]);
            self.check(
                &format!("_rt.out_of_range({b}, {i})"),
                span,
                format!("`{name}`: index out of range 1..size({name})"),
            );
            let got = (format!("_rt.array_get({b}, {i})"), *elem, ATOM);
            return self.index_expr(got, &idx[1..], span, name);
        }
        // `v[idx]` with an array of indices: only in a target, where the
        // array is the data, full, so the gather has a fixed shape.
        if let (Ty::Vector(_), [ix]) = (&bt, idx) {
            let (i, it, _) = self.expr(ix);
            if matches!(it, Ty::Array(..)) {
                self.check(
                    &format!("_rt.multi_out_of_range({b}, {i})"),
                    span,
                    format!("`{name}`: an index out of range 1..size({name})"),
                );
                return (
                    format!("_rt.multi_get({b}, {i})"),
                    Ty::Vector(super::types::Size::Unknown),
                    ATOM,
                );
            }
        }
        let at: Vec<Idx> = idx.iter().cloned().map(Idx::At).collect();
        self.check_indices(&b, &at, span, name);
        let i = self.indices(idx);
        (format!("{}[{i}]", wrap(&b, bp, ATOM)), Ty::Real, ATOM)
    }

    /// S7: `base[...]` with a range: array elements first (checked), then
    /// a range over the array, or Python slicing of a vector or matrix.
    fn slice_expr(
        &mut self,
        (b, bt, bp): (String, Ty, u8),
        idx: &[Idx],
        span: Span,
        name: &str,
    ) -> (String, Ty, u8) {
        if let Ty::Array(elem, _) = &bt {
            match idx {
                [Idx::At(i), rest @ ..] => {
                    let (i, _, _) = self.expr(i);
                    self.check(
                        &format!("_rt.out_of_range({b}, {i})"),
                        span,
                        format!("`{name}`: index out of range 1..size({name})"),
                    );
                    let got = (format!("_rt.array_get({b}, {i})"), (**elem).clone(), ATOM);
                    return self.slice_expr(got, rest, span, name);
                }
                [Idx::Range(lo, hi)] => {
                    let (lo, hi) = self.py_range(lo.as_ref(), hi.as_ref());
                    self.check(
                        &format!("_rt.slice_out_of_range({b}, {lo}, {hi})"),
                        span,
                        format!("`{name}`: a slice out of range 1..size({name})"),
                    );
                    return (format!("_rt.array_slice({b}, {lo}, {hi})"), bt, ATOM);
                }
                _ => {}
            }
        }
        let ty = sliced_ty(&bt, idx);
        self.check_indices(&b, idx, span, name);
        let i = self.py_index(idx);
        (format!("{}[{i}]", wrap(&b, bp, ATOM)), ty, ATOM)
    }

    /// A range's bounds, 1-based and inclusive, as Python: `lo` and `hi`
    /// (`None` for an open end, which `_rt` reads as the array's end).
    fn py_range(&mut self, lo: Option<&Expr>, hi: Option<&Expr>) -> (String, String) {
        let lo = match lo {
            Some(e) => self.expr(e).0,
            None => "1".into(),
        };
        let hi = match hi {
            Some(e) => self.expr(e).0,
            None => "None".into(),
        };
        (lo, hi)
    }

    /// Positions in a vector or matrix as a Python index: an int becomes
    /// 0-based, a range `a:b` the slice `a - 1:b`.
    fn py_index(&mut self, idx: &[Idx]) -> String {
        let parts: Vec<String> = idx
            .iter()
            .map(|i| match i {
                Idx::At(e) => self.indices(std::slice::from_ref(e)),
                Idx::Range(lo, hi) => {
                    let lo = match lo {
                        Some(e) => self.indices(std::slice::from_ref(e)),
                        None => String::new(),
                    };
                    let hi = match hi {
                        Some(e) => {
                            let (c, _, p) = self.expr(e);
                            wrap(&c, p, ADD)
                        }
                        None => String::new(),
                    };
                    format!("{lo}:{hi}")
                }
            })
            .collect();
        parts.join(", ")
    }

    /// 1-based indices as 0-based Python ones.
    fn indices(&mut self, idx: &[Expr]) -> String {
        let parts: Vec<String> = idx
            .iter()
            .map(|i| match &i.kind {
                ExprKind::Int(n) => (n - 1).to_string(),
                _ => {
                    let (c, _, p) = self.expr(i);
                    format!("{} - 1", wrap(&c, p, ADD))
                }
            })
            .collect();
        parts.join(", ")
    }

    fn binop(&mut self, op: BinOp, a: (String, Ty, u8), b: (String, Ty, u8)) -> (String, Ty, u8) {
        let (ac, at, ap) = a;
        let (bc, bt, bp) = b;
        let scalar = |t: &Ty| matches!(t, Ty::Int | Ty::Real);
        let both_int = at == Ty::Int && bt == Ty::Int;
        let shape = |a: &Ty, b: &Ty| -> Ty {
            match (a, b) {
                (Ty::Matrix(..), _) | (_, Ty::Matrix(..)) => a_or_b(a, b, true),
                (Ty::Vector(_), _) | (_, Ty::Vector(_)) => a_or_b(a, b, false),
                _ if *a == Ty::Int && *b == Ty::Int => Ty::Int,
                _ => Ty::Real,
            }
        };
        let infix = |sym: &str, prec: u8, ty: Ty| {
            (
                format!("{} {sym} {}", wrap(&ac, ap, prec), wrap(&bc, bp, prec + 1)),
                ty,
                prec,
            )
        };
        match op {
            BinOp::Add => infix("+", ADD, shape(&at, &bt)),
            BinOp::Sub => infix("-", ADD, shape(&at, &bt)),
            BinOp::ElMul => infix("*", MUL, shape(&at, &bt)),
            BinOp::ElDiv => infix("/", MUL, shape(&at, &bt)),
            BinOp::Mul if scalar(&at) || scalar(&bt) => infix("*", MUL, shape(&at, &bt)),
            BinOp::Mul => {
                let ty = match (&at, &bt) {
                    (Ty::Matrix(r, _), Ty::Vector(_)) => Ty::Vector(*r),
                    (Ty::Matrix(r, _), Ty::Matrix(_, c)) => Ty::Matrix(*r, *c),
                    _ => Ty::Void,
                };
                infix("@", MUL, ty)
            }
            BinOp::Div | BinOp::IntDiv if both_int => {
                (format!("_rt.idiv({ac}, {bc})"), Ty::Int, ATOM)
            }
            // S6: B / A and A \ b are mdivide_right and mdivide_left.
            BinOp::Div if matches!((&at, &bt), (Ty::Matrix(..), Ty::Matrix(..))) => {
                (format!("_b.mdivide_right({ac}, {bc})"), at.clone(), ATOM)
            }
            BinOp::LDiv => (format!("_b.mdivide_left({ac}, {bc})"), bt.clone(), ATOM),
            BinOp::Div | BinOp::IntDiv => infix("/", MUL, shape(&at, &bt)),
            BinOp::ElPow if scalar(&at) && scalar(&bt) => (
                format!("{} ** {}", wrap(&ac, ap, POW + 1), wrap(&bc, bp, UNARY)),
                Ty::Real,
                POW,
            ),
            BinOp::ElPow => (format!("jnp.power({ac}, {bc})"), shape(&at, &bt), ATOM),
            BinOp::Mod => (format!("_rt.imod({ac}, {bc})"), Ty::Int, ATOM),
            BinOp::Pow => (
                format!("{} ** {}", wrap(&ac, ap, POW + 1), wrap(&bc, bp, UNARY)),
                Ty::Real,
                POW,
            ),
            BinOp::And => (format!("_rt.and_({ac}, {bc})"), Ty::Int, ATOM),
            BinOp::Or => (format!("_rt.or_({ac}, {bc})"), Ty::Int, ATOM),
            cmp => (format!("_rt.i({ac} {} {bc})", py_cmp(cmp)), Ty::Int, ATOM),
        }
    }

    /// `out, key, _n, _err = f(args)`, for what `f` threads through.
    fn threaded_call(&mut self, out: &str, f: &Fun, args: &str) {
        let mut lhs = vec![out.to_string()];
        lhs.extend(f.threads());
        let guarded = f.checks && self.checks && !self.guards.is_empty();
        if guarded || (f.checks && !self.checks) {
            *lhs.last_mut().unwrap() = if guarded { "_failed" } else { "_" }.to_string();
        }
        self.line(format!("{} = {}({args})", lhs.join(", "), f.py));
        if guarded {
            let used = self.guards.join(", ");
            self.line(format!(
                "_err = jnp.where(_rt.all_of({used}), _failed, _err)"
            ));
        }
    }

    fn call_args(&mut self, args: &[Expr], f: &Fun) -> String {
        let mut parts = vec![];
        if f.ctx {
            parts.push("_cx".to_string());
        }
        parts.extend(f.threads().into_iter().map(|t| {
            // Where nothing is checked there is no `_err` to pass on.
            if t == "_err" && !self.checks {
                "_rt.no_error()".to_string()
            } else {
                t
            }
        }));
        for a in args {
            parts.push(self.expr(a).0);
        }
        parts.join(", ")
    }

    /// Is `n` a variable declared `array[N]` (S8)?
    fn is_exact(&self, n: &str) -> bool {
        self.lookup(n)
            .is_some_and(|v| v.exact.first() == Some(&true))
    }

    fn call(&mut self, name: &str, args: &[Expr], span: Span) -> (String, Ty, u8) {
        if let Some(f) = self.funs.get(name).cloned() {
            let a = self.call_args(args, &f);
            if !f.threads().is_empty() {
                let r = self.fresh("_r");
                self.threaded_call(&r, &f, &a);
                return (r, f.ret, ATOM);
            }
            return (format!("{}({a})", f.py), f.ret, ATOM);
        }
        // The length of an `array[N]` is its buffer's, a Python int even
        // where a loop wrote the array.
        if let ("size", [a]) = (name, args) {
            if matches!(&a.kind, ExprKind::Var(n) if self.is_exact(n)) {
                let code = self.expr(a).0;
                return (format!("_rt.capacity({code})"), Ty::Int, ATOM);
            }
        }
        let mut codes = vec![];
        let mut tys = vec![];
        for a in args {
            let (c, t, _) = self.expr(a);
            codes.push(c);
            tys.push(t);
        }
        let consts: Vec<Option<i64>> = args
            .iter()
            .map(|a| match a.kind {
                ExprKind::Int(i) => Some(i),
                _ => None,
            })
            .collect();
        let ty = match self
            .reg
            .get(name)
            .or_else(|| self.reg.get_batches(name))
            .map(|e| &e.kind)
        {
            Some(Kind::Function { sig, .. }) => sig(&tys, &consts, None).unwrap_or(Ty::Void),
            _ => Ty::Void,
        };
        let name = density_name(name);
        if !LOWERED.contains(&name) {
            self.err(span, format!("the built-in `{name}()`"));
            return ("None".into(), ty, ATOM);
        }
        if DENSITY_FNS.contains(&name) {
            // At a point already evaluated: reused, not evaluated again.
            let known = args.first().and_then(|a| self.known_at(a));
            let mut extra = String::new();
            match (name, known) {
                ("log_density", Some((lp, _))) => return (lp, ty, ATOM),
                ("log_density_grad", Some((lp, Some(g)))) => {
                    return (format!("({lp}, {g})"), ty, ATOM)
                }
                ("log_density_hessian", Some((lp, Some(g)))) => {
                    if let Some(h) = args.first().and_then(|a| self.hess_at(a)) {
                        return (format!("({lp}, {g}, {h})"), ty, ATOM);
                    }
                }
                ("leapfrog", Some((lp, Some(g)))) => extra = format!(", lp0={lp}, g0={g}"),
                _ => {}
            }
            // Counted: `_n` gains what the call evaluated.
            let v = self.fresh("_v");
            let d = self.density_ref();
            self.line(format!(
                "{v}, _n = _rt.counted(\"{name}\", _n, {d}, {}{extra})",
                codes.join(", ")
            ));
            return (v, ty, ATOM);
        }
        // S10: two arrays must be equally long. Their lengths are run-time
        // values, so a difference is an error code, like a bad index.
        if let ("batch_multiply" | "batch_crossprod", [Ty::Array(..), Ty::Array(..)]) =
            (name, &tys[..])
        {
            if self.checks {
                for code in &mut codes {
                    if !code.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                        let v = self.fresh("_v");
                        self.line(format!("{v} = {code}"));
                        *code = v;
                    }
                }
            }
            self.check(
                &format!("_rt.lengths_differ({})", codes.join(", ")),
                span,
                format!("{name}(): the two arrays need the same length"),
            );
        }
        if name.ends_with("_rng") {
            let k = self.fresh("_k");
            self.line(format!("key, {k} = _rt.split(key)"));
            codes.insert(0, k);
        }
        (format!("_b.{name}({})", codes.join(", ")), ty, ATOM)
    }

    /// Fixed for the run (`jax::STATIC_HELP`): the checker's rule, again.
    fn is_fixed(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Int(_) => true,
            ExprKind::Var(n) => match self.lookup(n) {
                Some(v) => v.fixed,
                None => matches!(n.as_str(), "dim" | "data_size" | "batch_size"),
            },
            ExprKind::Binary(_, a, b) => self.is_fixed(a) && self.is_fixed(b),
            ExprKind::Unary(_, a) => self.is_fixed(a),
            ExprKind::Call { name, args, .. } if !self.funs.contains_key(name) => {
                match (name.as_str(), &args[..]) {
                    ("rows" | "cols" | "num_elements", [_]) => true,
                    (
                        "size",
                        [Expr {
                            kind: ExprKind::Var(v),
                            ..
                        }],
                    ) => match self.lookup(v) {
                        Some(v) => {
                            matches!(v.ty, Ty::Vector(_) | Ty::Matrix(..))
                                || v.exact.first() == Some(&true)
                                || v.full_param
                        }
                        None => ["q", "grad", "metric"].contains(&v.as_str()),
                    },
                    _ => false,
                }
            }
            _ => false,
        }
    }
}

// ---- helpers -----------------------------------------------------------------------

fn a_or_b(a: &Ty, b: &Ty, matrix: bool) -> Ty {
    let pick = |t: &Ty| {
        if matrix {
            matches!(t, Ty::Matrix(..))
        } else {
            matches!(t, Ty::Vector(_))
        }
    };
    if pick(a) {
        a.clone()
    } else {
        b.clone()
    }
}

fn py_name(name: &str) -> String {
    if name.starts_with('_') {
        format!("u{name}")
    } else if PY_RESERVED.contains(&name) {
        format!("{name}_")
    } else {
        name.to_string()
    }
}

/// Whether the step reported `stat(name, ...)`: an unreported statistic
/// is not the same as a reported NaN (the adapter needs the difference).
fn seen_py(name: &str) -> String {
    stat_py(name).replacen("_stat_", "_seen_", 1)
}

fn stat_py(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    format!("_stat_{clean}")
}

fn py_real(x: f64) -> String {
    let s = format!("{x:?}");
    if s.contains(['.', 'e', 'E']) || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        format!("{s}.0")
    }
}

fn py_cmp(op: BinOp) -> &'static str {
    match op {
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        _ => unreachable!("not a comparison"),
    }
}

fn is_comparison(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
    )
}

/// Parenthesizes `code` (of precedence `prec`) where `need` is required.
fn wrap(code: &str, prec: u8, need: u8) -> String {
    if prec < need {
        format!("({code})")
    } else {
        code.to_string()
    }
}

/// A scalar stored where `ty` is declared, in `ty`'s dtype.
fn cast(ty: &Ty, value_ty: &Ty, code: &str) -> String {
    match ty {
        Ty::Int => format!("_rt.integer({code})"),
        Ty::Real => format!("_rt.real({code})"),
        Ty::Vector(_) | Ty::Matrix(..) if matches!(value_ty, Ty::Int | Ty::Real) => {
            format!("_rt.real({code})")
        }
        _ => code.to_string(),
    }
}

fn tuple_code(names: &[String]) -> (String, String) {
    if names.len() == 1 {
        (format!("{},", names[0]), format!("({},)", names[0]))
    } else {
        (names.join(", "), format!("({})", names.join(", ")))
    }
}

fn ty_kind(t: &Ty) -> &'static str {
    match t {
        Ty::Int => "int",
        Ty::Real => "real",
        Ty::Vector(_) => "vector",
        Ty::Matrix(..) => "matrix",
        _ => "other",
    }
}

fn decl_ty(t: &TypeExpr) -> Option<Ty> {
    use super::types::Size;
    Some(match t {
        TypeExpr::Int => Ty::Int,
        TypeExpr::Real => Ty::Real,
        TypeExpr::Vector(_) => Ty::Vector(Size::Unknown),
        TypeExpr::Matrix(_) => Ty::Matrix(Size::Unknown, Size::Unknown),
        TypeExpr::Tuple(ts) => Ty::Tuple(ts.iter().map(decl_ty).collect::<Option<_>>()?),
        TypeExpr::Array(t, _) => Ty::Array(Box::new(decl_ty(t)?), None),
        TypeExpr::Void => return None,
    })
}

fn fixed_msg(name: &str) -> String {
    format!(
        "`{name}` is declared `array[N]` and holds exactly N elements; the value has a \
         different number. help: declare it `array[<= N]` if its length changes"
    )
}

/// The brackets of an assignment's target, plain or with a range.
fn lvalue_idx(lv: &LValue) -> Vec<Idx> {
    match &lv.slice {
        Some(s) => s.clone(),
        None => lv.index.iter().cloned().map(Idx::At).collect(),
    }
}

/// The type of `base[idx]` for a vector or matrix (S7).
/// The Python condition under which the right side of `left op right` is
/// used: `&&` needs a true left side, `||` a false one.
fn used_if(op: BinOp, left: &str) -> String {
    match op {
        BinOp::And => left.to_string(),
        _ => format!("jnp.logical_not({left})"),
    }
}

/// `a / b`, `a %/% b`, `a % b` with a `b` that is not a number written out.
fn may_divide_by_zero(op: BinOp, b: &Expr) -> bool {
    matches!(op, BinOp::Div | BinOp::IntDiv | BinOp::Mod)
        && !matches!(b.kind, ExprKind::Int(n) if n != 0)
        && !matches!(b.kind, ExprKind::Real(_))
}

/// Can `e` itself (not what is in it) be out of range or divide by zero?
fn has_check(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Index(..) | ExprKind::Slice(..) => true,
        ExprKind::Binary(op, _, b) => may_divide_by_zero(*op, b),
        ExprKind::Call { name, .. } => name == "batch_multiply" || name == "batch_crossprod",
        _ => false,
    }
}

fn decl_has_check(d: &Decl) -> bool {
    matches!(d.ty, TypeExpr::Array(..)) || d.bounds.lower.is_some() || d.bounds.upper.is_some()
}

/// Does a function with this body have a run-time check of its own?
fn block_has_checks(b: &Block) -> bool {
    fn stmt(s: &Stmt) -> bool {
        match s {
            Stmt::Decl(d) => decl_has_check(d),
            Stmt::Assign {
                target, op, value, ..
            } => {
                !lvalue_idx(target).is_empty()
                    || (*op == AssignOp::Div && may_divide_by_zero(BinOp::Div, value))
            }
            Stmt::If { then, els, .. } => stmt(then) || els.as_ref().is_some_and(|e| stmt(e)),
            Stmt::For { body, .. } | Stmt::While { body, .. } => stmt(body),
            Stmt::Block(b) => b.stmts.iter().any(stmt),
            _ => false,
        }
    }
    let mut found = b.stmts.iter().any(stmt);
    scan_block(b, &mut |e| found |= has_check(e));
    found
}

fn sliced_ty(base: &Ty, idx: &[Idx]) -> Ty {
    use super::types::Size::Unknown;
    let range = |i: &Idx| matches!(i, Idx::Range(..));
    match (base, idx) {
        (Ty::Vector(_), [i]) if range(i) => Ty::Vector(Unknown),
        (Ty::Matrix(..), [i]) if range(i) => Ty::Matrix(Unknown, Unknown),
        (Ty::Matrix(..), [r, c]) if range(r) && range(c) => Ty::Matrix(Unknown, Unknown),
        (Ty::Matrix(..), [r, _]) if range(r) => Ty::Vector(Unknown),
        _ => Ty::Real,
    }
}

fn capacity_msg(name: &str, kernel: &str) -> String {
    format!(
        "`{name}` holds at most its capacity (a capacity kernel `{kernel}` declared), the value \
         has more elements. help: raise the capacity in its declaration (`array[<= N] ...`), or \
         with --set if it names a tuning value"
    )
}

/// A Python string literal.
fn py_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// The variable an index expression starts from, for messages.
fn base_name(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Var(n) => n.clone(),
        ExprKind::Index(b, _) | ExprKind::Slice(b, _) | ExprKind::TupleIndex(b, _) => base_name(b),
        _ => "array".into(),
    }
}

/// Does `s` contain a `break` / `continue` (`(break, continue)`) for the
/// loop it is in, i.e. not inside a loop nested in it?
fn loop_exits(s: &Stmt) -> (bool, bool) {
    match s {
        Stmt::Break(_) => (true, false),
        Stmt::Continue(_) => (false, true),
        Stmt::Block(b) => b.stmts.iter().fold((false, false), |(a, c), s| {
            let (x, y) = loop_exits(s);
            (a || x, c || y)
        }),
        Stmt::If { then, els, .. } => {
            let (a, c) = loop_exits(then);
            let (x, y) = els.as_ref().map_or((false, false), |e| loop_exits(e));
            (a || x, c || y)
        }
        _ => (false, false),
    }
}

fn exits_iteration(s: &Stmt) -> bool {
    let (b, c) = loop_exits(s);
    b || c
}

fn unsized_ty(t: &TypeExpr) -> Ty {
    decl_ty(t).unwrap_or(Ty::Void)
}

fn stmt_list(s: &Stmt) -> &[Stmt] {
    match s {
        Stmt::Block(b) => &b.stmts,
        s => std::slice::from_ref(s),
    }
}

fn always_returns_stmt(s: &Stmt) -> bool {
    match s {
        Stmt::Return(..) => true,
        Stmt::Block(b) => b.stmts.last().is_some_and(always_returns_stmt),
        Stmt::If {
            then, els: Some(e), ..
        } => always_returns_stmt(then) && always_returns_stmt(e),
        _ => false,
    }
}

/// `(x, lp, g)` for each `(x, _, lp, g) = leapfrog(...)` and
/// `(lp, g) = log_density_grad(x)` in `s`, assigning existing variables.
fn loop_fact_candidates(s: &Stmt, out: &mut Vec<(String, String, String)>) {
    match s {
        Stmt::Destructure { targets, value, .. } => {
            let existing: Option<Vec<&str>> = targets
                .iter()
                .map(|t| match t {
                    DestructTarget::Existing(n, _) => Some(n.as_str()),
                    DestructTarget::Declare(..) => None,
                })
                .collect();
            let (Some(t), ExprKind::Call { name, args, .. }) = (existing, &value.kind) else {
                return;
            };
            match (density_name(name), &t[..], &args[..]) {
                ("leapfrog", [x, _, l, g], _) => {
                    out.push((x.to_string(), l.to_string(), g.to_string()))
                }
                (
                    "log_density_grad",
                    [l, g],
                    [Expr {
                        kind: ExprKind::Var(x),
                        ..
                    }],
                ) => out.push((x.clone(), l.to_string(), g.to_string())),
                _ => {}
            }
        }
        Stmt::If { then, els, .. } => {
            loop_fact_candidates(then, out);
            if let Some(e) = els {
                loop_fact_candidates(e, out);
            }
        }
        Stmt::For { body, .. } | Stmt::While { body, .. } => loop_fact_candidates(body, out),
        Stmt::Block(b) => b.stmts.iter().for_each(|s| loop_fact_candidates(s, out)),
        _ => {}
    }
}

/// Does `s` assign `x`, `l` and `g` only together, in a way that keeps
/// "the target at `x` is `(l, g)`" true? A declaration of one of the names
/// (shadowing) counts as breaking it.
fn keeps_fact(s: &Stmt, x: &str, l: &str, g: &str) -> bool {
    let ours = |n: &str| n == x || n == l || n == g;
    match s {
        Stmt::Decl(d) => !ours(&d.name),
        Stmt::Assign { target, .. } => !ours(&target.name),
        Stmt::Destructure { targets, value, .. } => {
            let names: Vec<(&str, bool)> = targets
                .iter()
                .map(|t| match t {
                    DestructTarget::Existing(n, _) => (n.as_str(), true),
                    DestructTarget::Declare(_, n, _) => (n.as_str(), false),
                })
                .collect();
            if !names.iter().any(|(n, _)| ours(n)) {
                return true;
            }
            if names.iter().any(|(n, existing)| ours(n) && !existing) {
                return false;
            }
            let n: Vec<&str> = names.iter().map(|(n, _)| *n).collect();
            match (&value.kind, &n[..]) {
                (ExprKind::Call { name, .. }, [a, p, b, c]) if name == "leapfrog" => {
                    *a == x && *b == l && *c == g && !ours(p)
                }
                (ExprKind::Call { name, args, .. }, [b, c])
                    if density_name(name) == "log_density_grad" =>
                {
                    *b == l
                        && *c == g
                        && matches!(&args[..], [Expr { kind: ExprKind::Var(a), .. }] if a == x)
                }
                _ => false,
            }
        }
        Stmt::If { then, els, .. } => {
            keeps_fact(then, x, l, g) && els.as_ref().is_none_or(|e| keeps_fact(e, x, l, g))
        }
        Stmt::For { var, body, .. } => !ours(var) && keeps_fact(body, x, l, g),
        Stmt::While { body, .. } => keeps_fact(body, x, l, g),
        Stmt::Block(b) => b.stmts.iter().all(|s| keeps_fact(s, x, l, g)),
        _ => true,
    }
}

fn contains_return(s: &Stmt) -> bool {
    match s {
        Stmt::Return(..) => true,
        Stmt::Block(b) => b.stmts.iter().any(contains_return),
        Stmt::If { then, els, .. } => {
            contains_return(then) || els.as_ref().is_some_and(|e| contains_return(e))
        }
        Stmt::For { body, .. } | Stmt::While { body, .. } => contains_return(body),
        _ => false,
    }
}

fn scan_block(b: &Block, f: &mut impl FnMut(&Expr)) {
    for s in &b.stmts {
        scan_stmt(s, f);
    }
}

fn scan_stmt(s: &Stmt, f: &mut impl FnMut(&Expr)) {
    match s {
        Stmt::Decl(d) => {
            if let Some(e) = &d.init {
                scan_expr(e, f);
            }
        }
        Stmt::Assign { target, value, .. } => {
            target.exprs().into_iter().for_each(|e| scan_expr(e, f));
            scan_expr(value, f);
        }
        Stmt::Destructure { value, .. } => scan_expr(value, f),
        Stmt::If {
            cond, then, els, ..
        } => {
            scan_expr(cond, f);
            scan_stmt(then, f);
            if let Some(e) = els {
                scan_stmt(e, f);
            }
        }
        Stmt::For { lo, hi, body, .. } => {
            scan_expr(lo, f);
            scan_expr(hi, f);
            scan_stmt(body, f);
        }
        Stmt::While { cond, body, .. } => {
            scan_expr(cond, f);
            scan_stmt(body, f);
        }
        Stmt::Return(Some(e), _) | Stmt::Expr(e) => scan_expr(e, f),
        Stmt::Return(None, _) | Stmt::Break(_) | Stmt::Continue(_) => {}
        Stmt::Block(b) => scan_block(b, f),
    }
}

fn scan_expr(e: &Expr, f: &mut impl FnMut(&Expr)) {
    f(e);
    e.children().into_iter().for_each(|a| scan_expr(a, f));
}

#[cfg(test)]
mod tests {
    use super::super::check::check;
    use super::super::parse::parse;
    use super::*;

    fn emit_src(src: &str) -> Result<String, Vec<String>> {
        let k = parse("k.lapis", src).unwrap_or_else(|e| panic!("parse: {e}"));
        let reg = Registry::standard();
        let c = check("k.lapis", &k, None, &reg).unwrap_or_else(|e| panic!("check: {e:#?}"));
        emit(&c, &reg, "k.lapis").map_err(|es| es.iter().map(|e| e.to_string()).collect())
    }

    /// JAX step 9: the shipped batch kernels check and lower; a batch
    /// estimate lowers to `log_density_grad` on the step's (batch) target,
    /// is passed on by `move`, and `lp`/`grad` are never taken as the
    /// target at `q`.
    #[test]
    fn batch_kernels_lower() {
        for (name, src) in crate::builtin_kernels::JAX_KERNELS {
            let py = emit_src(src).unwrap_or_else(|e| panic!("{name}: {e:#?}"));
            for want in [
                "USES_BATCHES = True",
                "data_size = logdensity_fn.data_size\n",
                "_rt.counted(\"log_density_grad\", _n, logdensity_fn, q_new)",
                "PRECISIONS = (\"float64\", \"float32\")",
            ] {
                assert!(py.contains(want), "{name}: missing {want:?} in\n{py}");
            }
            // Evaluated at q on this step's batch, not reused from `lp`.
            assert!(
                py.contains("_rt.counted(\"log_density_grad\", _n, logdensity_fn, q)"),
                "{name}:\n{py}"
            );
            assert_eq!(py, emit_src(src).unwrap());
            if std::env::var_os("SHOW_EMIT").is_some() {
                eprintln!("{py}");
            }
        }
    }

    /// S6-S9 (0.7): every new construct, as written in a `: jax` kernel.
    const OPS07: &str = "kernel ops : jax {
  step {
    int h = dim %/% 2;
    array[3] vector[dim] dirs;
    for (k in 1:3) {
      dirs[k] = std_normal_rng(dim);
    }
    matrix[dim, 3] D = rep_matrix(0, dim, 3);
    for (k in 1:3) {
      D[:, k] = dirs[k];
    }
    matrix[3, 3] G = add_diag(D' * D, 1.0);
    vector[3] w = G \\ (D' * grad);
    matrix[3, 3] H = crossprod(D, D) / add_diag(tcrossprod(D', D'), 1.0);
    vector[dim] q_new = q + 0.1 * (D * (H * w)) / (1 + dot_self(w));
    q_new[1:h] = q_new[1:h] + 0.01 * (q[1:h] .^ 2);
    real scale = h > 1 ? 1 : 0.5;
    q_new[h + 1:] = q_new[h + 1:] * scale;
    array[2] vector[dim] two = dirs[2:3];
    two[1, 1:h] = q[1:h];
    propose(q_new, 0);
  }
}
";

    #[test]
    fn the_new_constructs_lower() {
        let py = emit_src(OPS07).unwrap_or_else(|e| panic!("{e:#?}"));
        if std::env::var_os("SHOW_EMIT").is_some() {
            eprintln!("{py}");
        }
        for want in [
            "    h = _rt.idiv(dim, 2)\n",
            "    dirs = _rt.array_full(3, jnp.zeros(dim))\n",
            "        D = D.at[:, k - 1].set(_rt.array_get(dirs, k))\n",
            "    G = _b.add_diag(D.T @ D, 1.0)\n",
            "    w = _b.mdivide_left(G, D.T @ grad)\n",
            "    H = _b.mdivide_right(_b.crossprod(D, D), _b.add_diag(_b.tcrossprod(D.T, D.T), 1.0))\n",
            "    q_new = q_new.at[0:h].set(q_new[0:h] + 0.01 * jnp.power(q[0:h], 2))\n",
            "    scale = _rt.real(_rt.where(h > 1, 1, 0.5))\n",
            "    _err = _rt.fail(_err, _rt.slice_out_of_range(dirs, 2, 3), 108)\n",
            "    two, _over = _rt.array_fit(2, _rt.array_slice(dirs, 2, 3), exact=True)\n",
            "    two, _over = _rt.array_set(two, 1, _rt.array_get(two, 1).at[0:h].set(q[0:h]))\n",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
        assert!(
            py.contains("is declared `array[N]` and holds exactly N elements"),
            "{py}"
        );
        assert_eq!(py, emit_src(OPS07).unwrap());
    }

    /// Indices of vectors, declared bounds and integer division are
    /// checked, in functions too; a side of `&&` or `? :` that is not used
    /// reports nothing; the usual loop over `1:dim` costs no check.
    #[test]
    fn indices_bounds_and_division_are_checked() {
        let src = "kernel k : jax {\n  functions {\n    real pick(vector v, int i) {\n      \
                   return v[i];\n    }\n  }\n  tuning { int n = 3; }\n  step {\n    \
                   vector[dim] a = q;\n    for (i in 1:dim) a[i] = q[i] * 2;\n    \
                   real<lower=0> s = a[n];\n    \
                   real t = n > 0 && q[n] > 0 ? pick(q, n) : 0;\n    int h = dim / n;\n    \
                   while (q[n] + s > 1) s = s / 2;\n    move(a + s + t + h);\n  }\n}\n";
        let py = emit_src(src).unwrap_or_else(|e| panic!("{e:#?}"));
        for want in [
            "def pick(_err, v, i):\n    _err = _rt.fail(_err, _rt.outside(v, i), 100)\n    return _rt.real(v[i - 1]), _err\n",
            "    def _for1(i, _c):\n        a, = _c\n        a = a.at[i - 1].set(q[i - 1] * 2)\n",
            "    _err = _rt.fail(_err, _rt.outside(a, n), 101)\n    s = _rt.real(a[n - 1])\n    _err = _rt.fail(_err, _rt.below(s, 0), 102)\n",
            "_rt.fail(_err, _rt.all_of(n > 0, _rt.outside(q, n)), 103)\n",
            ", _failed = pick(_err, q, n)\n    _err = jnp.where(_rt.all_of(",
            "_rt.fail(_err, _rt.is_zero(n), 104)\n    h = _rt.idiv(dim, n)\n",
            // A condition cannot report: it is checked before the loop and
            // at the end of its body, and an error ends the loop.
            "        return (_err == 0) & (q[n - 1] + s > 1)\n",
            "        s = _rt.real(s / 2)\n        _err = _rt.fail(_err, _rt.outside(q, n), 106)\n        return (s, _err)\n",
            "integer division by zero",
            "`s` must be >= 0",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
        assert_eq!(py, emit_src(src).unwrap());
    }

    /// S10: one batched call each; two arrays' lengths are compared first,
    /// with an argument that is not a name computed once.
    #[test]
    fn batched_products_lower() {
        let src = "kernel k : jax {\n  step {\n    array[2] matrix[dim, 3] A;\n    \
                   array[<= 4] matrix[dim, 3] B;\n    append(B, A[1]);\n    \
                   array[2] matrix[3, 3] C = batch_crossprod(A, B);\n    \
                   array[2] matrix[dim, dim] D = batch_multiply(A, batch_transpose(A));\n    \
                   array[2] matrix[dim, 3] E = batch_multiply(A, C[1]);\n    \
                   move(q + E[1][:, 1] + D[1][:, 1]);\n  }\n}\n";
        let py = emit_src(src).unwrap_or_else(|e| panic!("{e:#?}"));
        for want in [
            "_err = _rt.fail(_err, _rt.lengths_differ(A, B), ",
            "C, _over = _rt.array_fit(2, _b.batch_crossprod(A, B), exact=True)\n",
            " = _b.batch_transpose(A)\n",
            "_b.batch_multiply(A, _rt.array_get(C, 1))",
            "batch_crossprod(): the two arrays need the same length",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
        assert_eq!(py.matches("batch_transpose(A)").count(), 1, "{py}");
        assert_eq!(py.matches("lengths_differ").count(), 2, "{py}");
        assert_eq!(py, emit_src(src).unwrap());
    }

    /// S8: an `array[N]` state field keeps its exact length in `step`, and
    /// its `size` is the buffer's, a Python int.
    #[test]
    fn a_fixed_state_array_stays_fixed() {
        let src = "kernel k : jax {\n  state { array[2] real h; }\n  step {\n    \
                   array[<= 2] real g;\n    append(g, 1.0);\n    h = g;\n    \
                   vector[size(h)] v;\n    move(q + sum(v));\n  }\n}\n";
        let py = emit_src(src).unwrap_or_else(|e| panic!("{e:#?}"));
        assert!(py.contains("_rt.array_assign(h, g, exact=True)"), "{py}");
        assert!(py.contains("jnp.zeros(_rt.capacity(h))"), "{py}");
    }

    /// S6: JAX evaluates both branches of `? :`, so a draw in one would
    /// change the draw order the CPU backend has.
    #[test]
    fn a_draw_in_a_conditional_branch_is_refused() {
        let src = "kernel k : jax {\n  step {\n    real s = dim > 1 ? normal_rng(0, 1) : 0;\n    move(q + s);\n  }\n}\n";
        let es = emit_src(src).unwrap_err();
        assert!(
            es.iter()
                .any(|e| e.contains("random numbers in a branch of `? :`")),
            "{es:#?}"
        );
    }

    const MALA: &str = "//@brief MALA\nkernel mala : jax {\n  tuning {\n    real<lower=0> eps = 1 @adapt(step_size, target_accept = 0.574);\n    vector<lower=0>[dim] m = rep_vector(1, dim) @adapt(metric);\n  }\n  step {\n    vector[dim] mu_fwd = q + 0.5 * eps^2 * m .* grad;\n    vector[dim] q_new = mu_fwd + eps * sqrt(m) .* std_normal_rng(dim);\n    (real lp_new, vector[dim] g_new) = log_density_grad(q_new);\n    vector[dim] mu_bwd = q_new + 0.5 * eps^2 * m .* g_new;\n    propose(q_new, normal_lpdf(q | mu_bwd, eps * sqrt(m)) - normal_lpdf(q_new | mu_fwd, eps * sqrt(m)));\n  }\n}\n";

    /// The module's shape, the draw before its use, and the target's value
    /// at `q_new` passed on to `propose`. Emitting twice gives the same
    /// bytes.
    #[test]
    fn mala_lowers_readably_and_deterministically() {
        let py = emit_src(MALA).unwrap();
        for want in [
            "# mala -- k.lapis:2\n\"\"\"MALA\"\"\"\n",
            "_rt.require(\"",
            "TUNING = (\n    _rt.TuningSpec(\"eps\", \"real\", adapt=\"step_size\"),\n    _rt.TuningSpec(\"m\", \"vector\", adapt=\"metric\"),\n)\n",
            "TARGET_ACCEPT = 0.574\n",
            "STEP_SIZE = \"eps\"\nMETRIC = \"m\"\nMETRIC_DENSE = False\nSTEP_OBJECTIVE = _rt.Objective(\"accept\", 0.574, False, 1.0)\n",
            "def tuning_defaults(dim):",
            "    eps = _rt.real(1)\n    m = _b.rep_vector(1, dim)\n    return {\"eps\": eps, \"m\": m}\n",
            "def init(key, position, logdensity_fn, tuning):",
            "def step(key, state, logdensity_fn, tuning, is_warmup):",
            "    mu_fwd = q + 0.5 * eps ** 2 * m * grad\n    key, _k1 = _rt.split(key)\n    q_new = mu_fwd + eps * _b.sqrt(m) * _b.std_normal_rng(_k1, dim)\n",
            "    (lp_new, g_new), _n = _rt.counted(\"log_density_grad\", _n, logdensity_fn, q_new)\n",
            "        counts=_n,\n",
            "lp=lp_new, grad=g_new)\n",
            "        evaluated=True,\n",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
        assert_eq!(py, emit_src(MALA).unwrap());
    }

    fn kernel(tuning: &str, step: &str) -> String {
        format!("kernel k : jax {{\n  tuning {{\n{tuning}\n  }}\n  step {{\n{step}\n  }}\n}}\n")
    }

    /// Control flow carries exactly what it assigns, `key` when it draws,
    /// and `_t` when it ends the step; indices shift to 0-based; ints
    /// divide toward zero.
    #[test]
    fn control_flow_and_carries() {
        let py = emit_src(&kernel(
            "    int<lower=1> n = 3;",
            "    real s = 0;\n    int h = n / 2;\n    vector[dim] v = q;\n    for (i in 1:n) {\n      s += v[i] * i / 2;\n      v[i] = std_normal_rng();\n    }\n    while (s > 1) s = s / 2;\n    if (s > 0) {\n      propose(v, 0);\n    } else {\n      move(q);\n    }",
        ))
        .unwrap();
        for want in [
            "    def _for1(i, _c):\n        s, _err, v, key = _c\n        _err = _rt.fail(_err, _rt.outside(v, i), 100)\n",
            "    h = _rt.idiv(n, 2)\n",
            "        s = _rt.real(s + v[i - 1] * i / 2)\n",
            "        key, _k2 = _rt.split(key)\n        _err = _rt.fail(_err, _rt.outside(v, i), 101)\n        v = v.at[i - 1].set(_b.std_normal_rng(_k2))\n",
            "    s, _err, v, key = lax.fori_loop(1, n + 1, _for1, (s, _err, v, key))\n",
            "    def _cond3(_c):\n        s, = _c\n        return s > 1\n",
            "    s, = lax.while_loop(_cond3, _body3, (s,))\n",
            "    _t, = lax.cond(s > 0, _then4, _else4, (_t,))\n",
            "        evaluated=False,\n",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
    }

    /// Functions take `_cx` / `key` only when they need them, and
    /// `if (...) return a; return b;` becomes a `lax.cond`.
    #[test]
    fn functions() {
        let src = "kernel k : jax {\n  functions {\n    real half(real x) {\n      if (x < 1) return x;\n      return x / 2;\n    }\n    vector jitter(vector x) {\n      return x + 0.1 * std_normal_rng(rows(x));\n    }\n    real here() {\n      return log_density(q);\n    }\n  }\n  step {\n    propose(jitter(q), half(here()));\n  }\n}\n";
        let py = emit_src(src).unwrap();
        for want in [
            "# half -- k.lapis:3\ndef half(x):\n    def _then1():\n        return _rt.real(x)\n    def _else1():\n        return _rt.real(x / 2)\n    return lax.cond(x < 1, _then1, _else1)\n",
            "def jitter(key, x):\n    key, _k2 = _rt.split(key)\n    return x + 0.1 * _b.std_normal_rng(_k2, _b.rows(x)), key\n",
            "def here(_cx, _n):\n    _v3, _n = _rt.counted(\"log_density\", _n, _cx.logdensity_fn, _cx.q)\n    return _rt.real(_v3), _n\n",
            "    _cx = _rt.Context(q, lp, grad, dim, metric, is_warmup, iteration, logdensity_fn)\n",
            "    _r4, key = jitter(key, q)\n    _r5, _n = here(_cx, _n)\n    _t = _rt.propose(_r4, half(_r5))\n",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
    }

    #[test]
    fn python_names_are_escaped() {
        let py = emit_src(&kernel(
            "",
            "    real lambda = 1;\n    real def = lambda;\n    propose(q, def);",
        ))
        .unwrap();
        // (A Lapis name cannot start with `_` since 0.7, so no hand-written
        // name can meet the emitter's own `_rt`, `_cx`, ...)
        assert!(
            py.contains("    lambda_ = _rt.real(1)\n    def_ = _rt.real(lambda_)\n"),
            "{py}"
        );
    }

    /// What the emitter cannot lower yet is an error naming it, never
    /// wrong code.
    #[test]
    fn unsupported_constructs_are_errors() {
        let e = |src: &str| emit_src(src).unwrap_err().join("\n");
        let unmarked = MALA.replace("kernel mala : jax {", "kernel mala {");
        assert!(e(&unmarked).contains("is not marked for the JAX backend"));
        for (step, want) in [
            (
                "    real s = 0;\n    while (s < 1) s = s + uniform_rng(0, 1);\n    propose(q, s);",
                "",
            ),
            (
                "    real s = 0;\n    while (uniform_rng(0, 1) < 0.5) s += 1;\n    propose(q, s);",
                "random numbers in a `while` condition",
            ),
            (
                "    if (is_warmup && uniform_rng(0, 1) < 0.5) { }\n    propose(q, 0);",
                "random numbers on the right of `&&`",
            ),
        ] {
            if want.is_empty() {
                emit_src(&kernel("", step)).unwrap();
                continue;
            }
            let msg = e(&kernel("", step));
            assert!(msg.contains(want), "{step}: {msg}");
            assert!(msg.contains("(kernel `k`)"), "{msg}");
        }
    }

    /// `break` turns a `for` into a `while_loop` that stops on a flag;
    /// `continue` is a flag cleared each iteration; what follows a
    /// statement that may leave the iteration is guarded.
    #[test]
    fn break_and_continue() {
        let py = emit_src(&kernel(
            "",
            "    real s = 0;\n    for (i in 1:10) {\n      if (i == 3) continue;\n      s += i;\n      if (s > 20) break;\n      s += 0.5;\n    }\n    propose(q, s);",
        ))
        .unwrap();
        for want in [
            "    _brk1 = jnp.asarray(False)\n    _cnt2 = jnp.asarray(False)\n",
            "    _hi3 = 10\n    _i3 = _rt.integer(1)\n",
            "        return (_i3 <= _hi3) & ~_brk1\n",
            "    def _body3(_c):\n        _i3, _cnt2, s, _brk1 = _c\n        i = _i3\n        _cnt2 = jnp.asarray(False)\n",
            "        _cnt2, = lax.cond(i == 3, _then4, _else4, (_cnt2,))\n",
            "lax.cond(~(_brk1 | _cnt2), _live",
            "        return (_i3 + 1, _cnt2, s, _brk1)\n",
            "    _i3, _cnt2, s, _brk1 = lax.while_loop(_cond3, _body3, (_i3, _cnt2, s, _brk1))\n",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
    }

    /// Arrays: a buffer of their capacity; appends, reads and writes are
    /// checked, each check a site with its own message.
    #[test]
    fn growable_arrays() {
        let src = "kernel k : jax {\n  tuning {\n    int<lower=1> cap = 50;\n  }\n  state {\n    array[<= cap] vector[dim] hist @warmup;\n  }\n  step {\n    if (is_warmup) append(hist, q);\n    int n = size(hist);\n    vector[dim] last = q;\n    if (n > 0) last = hist[n];\n    hist[1, 1] = 0;\n    propose(last, 0);\n  }\n}\n";
        let py = emit_src(src).unwrap();
        for want in [
            "    hist = _rt.array_empty(cap, jnp.zeros(dim))\n",
            "    def _then1(_c):\n        hist, _err = _c\n        _err = _rt.fail(_err, is_warmup == 0, 100)\n        hist, _over = _rt.array_append(hist, q)\n        _err = _rt.fail(_err, _over, 101)\n",
            "    n = _rt.integer(_b.size(hist))\n",
            "        _err = _rt.fail(_err, _rt.out_of_range(hist, n), 102)\n        last = _rt.array_get(hist, n)\n",
            "    _err = _rt.fail(_err, is_warmup == 0, 103)\n",
            "    hist, _over = _rt.array_set(hist, 1, _rt.array_get(hist, 1).at[0].set(0))\n",
            "SITES = {\n    100: \"k.lapis:9:20: kernel `k`: `hist` is a @warmup field",
            "    101: \"k.lapis:9:20: append(): `hist` is full",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
    }

    /// A drawing function with `if (...) return a; return b;`: its
    /// branches take `key` as an operand (rebinding a closed-over name
    /// would make it local to the branch).
    #[test]
    fn branches_of_a_drawing_function_thread_the_key() {
        let src = "kernel k : jax {\n  functions {\n    real pick(real x) {\n      if (x > 0) return normal_rng(x, 1);\n      return x;\n    }\n  }\n  step {\n    propose(q, pick(1));\n  }\n}\n";
        let py = emit_src(src).unwrap();
        let want = "def pick(key, x):\n    def _then1(_c):\n        key, = _c\n        key, _k2 = _rt.split(key)\n        return _rt.real(_b.normal_rng(_k2, x, 1)), key\n    def _else1(_c):\n        key, = _c\n        return _rt.real(x), key\n    return lax.cond(x > 0, _then1, _else1, (key,))\n";
        assert!(py.contains(want), "{py}");
    }

    /// Evaluations are counted, and an evaluation the step can prove it
    /// already has is reused instead: the target at `q`, at a stepping
    /// loop's carried point, and after it.
    #[test]
    fn known_evaluations_are_reused_and_the_rest_counted() {
        let src = "kernel k : jax {\n  tuning {\n    real eps = 0.1;\n  }\n  step {\n    vector[dim] q1 = q;\n    vector[dim] p1 = std_normal_rng(dim);\n    real lp1 = lp;\n    vector[dim] g1 = grad;\n    for (i in 1:4) {\n      (q1, p1, lp1, g1) = leapfrog(q1, p1, eps, 1, metric);\n    }\n    propose(q1, lp - lp1);\n  }\n}\n";
        let py = emit_src(src).unwrap();
        for want in [
            "_rt.counted(\"leapfrog\", _n, logdensity_fn, q1, p1, eps, 1, metric, lp0=lp1, g0=g1)",
            "_t = _rt.propose(q1, lp - lp1, lp=lp1, grad=g1)",
            "        evaluated=True,\n",
            "        counts=_n,\n",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
        // Assigned another way in the loop: the fact is not kept, and
        // nothing from before the loop is trusted inside it.
        let broken = src.replace("metric);\n    }", "metric);\n      q1 = q1 * 2;\n    }");
        let py = emit_src(&broken).unwrap();
        assert!(!py.contains("lp0="), "{py}");
        assert!(py.contains("        evaluated=False,\n"), "{py}");
        // A Hessian at `q`: kept in the state, so one per step.
        let src = "kernel k : jax {\n  step {\n    (real l0, vector[dim] g0, matrix[dim, dim] h0) = log_density_hessian(q);\n    vector[dim] q1 = q + 0.1 * (h0 * g0);\n    (real l1, vector[dim] g1, matrix[dim, dim] h1) = log_density_hessian(q1);\n    propose(q1, 0);\n  }\n}\n";
        let py = emit_src(src).unwrap();
        for want in [
            "    _, _, _hess = _b.log_density_hessian(logdensity_fn, q)\n    return _rt.KernelState(q, lp, grad, {\"_hess\": _hess}, iteration), _err\n",
            "    l0, g0, h0 = (lp, grad, _hess)\n",
            "_t = _rt.propose(q1, 0, lp=l1, grad=g1, hess=h1)",
            "        hess_evaluated=True,\n",
            "USES_GRAD = True\n",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
        assert_eq!(py.matches("_rt.counted(").count(), 1, "{py}");
    }

    /// The precisions a kernel allows, for the runtime to check.
    #[test]
    fn the_module_says_which_precisions_the_kernel_allows() {
        let src = "kernel k : jax {\n  step { propose(q + std_normal_rng(dim), 0); }\n}\n";
        assert!(emit_src(src)
            .unwrap()
            .contains("\nPRECISIONS = (\"float64\",)\n"));
        let py = emit_src(&src.replace(": jax", ": jax(float32)")).unwrap();
        assert!(
            py.contains("\nPRECISIONS = (\"float64\", \"float32\")  # kernel k : jax(float32)\n")
        );
    }

    /// Every lowered built-in exists in the registry, and (JAX step 3)
    /// every built-in function of the registry is lowered, apart from the
    /// statements the emitter handles itself.
    #[test]
    fn lowered_builtins_exist() {
        let reg = Registry::standard();
        for n in LOWERED {
            assert!(reg.get(n).is_some(), "{n}");
        }
        let missing: Vec<&str> = reg
            .entries()
            .iter()
            .filter(|e| matches!(e.kind, Kind::Function { .. }))
            .map(|e| e.name)
            .filter(|n| {
                !LOWERED.contains(n) && !["append", "propose", "move", "stat", "print"].contains(n)
            })
            .collect();
        assert!(missing.is_empty(), "not lowered: {missing:?}");
        let mut sorted = LOWERED.to_vec();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), LOWERED.len());
    }
}
