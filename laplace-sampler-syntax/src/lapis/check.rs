//! Static checks (Phase 2.2). Every error points at `file:line:column`.
//!
//! - **Types and sizes.** `int`, `real`, `vector[n]`, `matrix[r, c]` and
//!   tuples; `int` promotes to `real`. With `dim` bound to the block size,
//!   sizes made of literals, `dim` and integer arithmetic are checked here;
//!   other sizes are checked at run time.
//! - **Terminals.** Every path through `step { }` ends in exactly one
//!   `propose()` or `move()`: none may be missing, none may follow another,
//!   no statement may run after one, and none may sit inside a loop (the
//!   count would depend on the data). They are only allowed in `step`.
//! - **`@adapt`.** Only on tuning declarations; the tag is `step_size` (on a
//!   `real`, with the author's objective, which is required because the
//!   right target depends on the kernel: `target_accept = <real in (0, 1)>`,
//!   or (E3) `stat = "name", target = <real > 0>, increases = true|false`
//!   for a statistic the step reports with `stat("name", v)`;
//!   `target_accept = x` is shorthand for `stat = "accept", target = x`, and
//!   a kernel ending in `move()` must report `stat("accept", a)` to use it,
//!   Q24) or `metric` (on a
//!   `vector[dim]` for a diagonal inverse metric, or a `matrix[dim, dim]`
//!   for a dense one; the context `metric` then has the same type); at most
//!   one of each.
//! - **Scopes.** Tuning values are read-only to the kernel (adaptation and
//!   `--set` change them); context values (`q`, `lp`, ...) are read-only;
//!   names may not shadow a variable, a function or a reserved built-in
//!   (a context value or function, a terminal, an RNG). A library function
//!   (one allowed in tuning defaults, such as `log1p_exp`) may be reused as
//!   a kernel function or variable name, which then wins inside that kernel:
//!   the library can grow without breaking published kernels. Tuning
//!   defaults may use only literals, `dim`, earlier tuning values and
//!   built-ins that need no running chain.

use std::collections::{BTreeSet, HashMap};

use super::ast::*;
use super::builtins::{Kind, Registry};
use super::jax;
use super::types::{Size, Ty};
use super::LapError;

/// What the runtime needs to know about one tuning value.
#[derive(Clone, Debug, PartialEq)]
pub struct TuningInfo {
    pub name: String,
    pub ty: Ty,
    pub adapt: Option<AdaptKind>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AdaptKind {
    StepSize,
    Metric,
    /// `@adapt(trajectory_length, from = "ess")` (extensions E6).
    TrajectoryLength,
}

/// `@adapt(trajectory_length, from = "ess", factor = x)` when not given:
/// BlackJAX's `l_factor` (`mclmc_find_L_and_step_size`).
pub const DEFAULT_LENGTH_FACTOR: f64 = 0.4;

/// A kernel that passed every check.
#[derive(Clone, Debug)]
pub struct Checked {
    pub file: String,
    pub kernel: KernelFile,
    pub tuning: Vec<TuningInfo>,
    /// Index into `tuning` of the `@adapt(step_size)` value.
    pub step_size: Option<usize>,
    /// Index into `tuning` of the `@adapt(metric)` value.
    pub metric: Option<usize>,
    /// Index into `tuning` of the `@adapt(trajectory_length, ...)` value
    /// (E6), with its `factor`.
    pub trajectory_length: Option<(usize, f64)>,
    /// The `@adapt(metric)` value is a `matrix[dim, dim]` (a dense inverse
    /// metric) rather than a `vector[dim]`.
    pub metric_dense: bool,
    /// `@adapt(step_size, target_accept = ...)`, if given; also set for the
    /// long form with `stat = "accept"`.
    pub target_accept: Option<f64>,
    /// What `@adapt(step_size, ...)` adapts toward (E3), if tagged.
    pub step_objective: Option<StepObjective>,
    /// The names the step reports with `stat("name", v)`, sorted.
    pub stats: Vec<String>,
    /// The `@warmup` state fields (E4), in declaration order.
    pub warmup_fields: Vec<String>,
    /// `kernel name : jax` (JAX step 1): it checked under the marker's
    /// rules. It runs on the Rust backend exactly as an unmarked kernel.
    pub jax: bool,
    /// `kernel name : jax(float32)`: the kernel also tolerates single
    /// precision; a run still has to ask for it (`--precision float32`).
    pub jax_float32: bool,
    /// Warnings (Q33): the kernel checks, but something looks wrong.
    pub warnings: Vec<LapError>,
    /// The kernel reads the built-in `grad` (the gradient at `q`). When it
    /// does not, the chain never pays for a gradient on its behalf.
    pub uses_grad: bool,
    /// The kernel calls `log_density_hessian` or `hessian_vector` (E2): the
    /// CSV then has an `n_hess__` column, and `--hessian autodiff` applies.
    pub uses_hessian: bool,
    /// `kernel name uses population` (extensions C2, E7).
    pub uses_population: bool,
    /// `kernel name : jax uses batches` (JAX step 9).
    pub uses_batches: bool,
    /// The kernel reads `others`, `others_lp` or `n_others`.
    pub reads_others: bool,
    /// The kernel reads `shared_archive` or `n_shared_archive`.
    pub reads_shared_archive: bool,
    /// S6: every `c ? a : b` with one `int` and one `real` branch, as
    /// (file, line, column of the `?`): its value is a `real` whichever
    /// branch runs. The interpreter evaluates only one, so it promotes.
    pub real_conds: BTreeSet<(String, usize, usize)>,
}

/// What dual averaging steers the step size toward (E3).
#[derive(Clone, Debug, PartialEq)]
pub struct StepObjective {
    /// `"accept"` for the acceptance probability (`target_accept = x` is
    /// shorthand for it), else a name the step reports with `stat()`.
    pub stat: String,
    pub target: f64,
    /// The statistic grows with the step size (an energy error); `false`
    /// for one that falls (an acceptance probability).
    pub increases: bool,
    /// Scales the dual-averaging error (Q31): `gain = x` in the tag, else
    /// [`default_gain`].
    pub gain: f64,
}

/// The default `gain` (Q31): 1 for the acceptance rate, Stan's dual
/// averaging unchanged; 0.25 for any other statistic, whose clamped log
/// error is about 4x noisier than an acceptance error.
pub fn default_gain(stat: &str) -> f64 {
    if stat == ACCEPT_STAT {
        1.0
    } else {
        0.25
    }
}

impl StepObjective {
    pub fn is_accept(&self) -> bool {
        self.stat == ACCEPT_STAT
    }
}

/// The statistic `target_accept` is shorthand for.
pub const ACCEPT_STAT: &str = "accept";

/// The context functions that evaluate the Hessian (E2).
pub const HESSIAN_FUNCTIONS: [&str; 2] = ["log_density_hessian", "hessian_vector"];

/// The built-ins that evaluate the whole target; a `uses batches` kernel
/// reads it through `log_density_grad_batch` instead (JAX step 9).
pub const FULL_DENSITY_FUNCTIONS: [&str; 5] = [
    "log_density",
    "log_density_grad",
    "log_density_hessian",
    "hessian_vector",
    "leapfrog",
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ctx {
    TuningDefault,
    StateDefault,
    Init,
    Step,
    Function,
}

#[derive(Clone, Debug)]
struct Var {
    ty: Ty,
    writable: bool,
    what: &'static str,
    span: Span,
    /// JAX step 1: an `int` whose value is fixed for the whole run, so it
    /// may size a vector, matrix or array (`jax::STATIC_HELP`).
    static_int: bool,
    /// S8: declared `array[N] T`, so it cannot grow.
    fixed_array: bool,
    /// S10: that `N`, when it is known here.
    array_len: Option<i64>,
}

#[derive(Clone, Debug)]
struct FunSig {
    ret: Ty,
    params: Vec<Ty>,
    /// A package-level shared function (A5).
    shared: bool,
}

struct Checker<'r> {
    real_conds: BTreeSet<(String, usize, usize)>,
    file: String,
    reg: &'r Registry,
    dim: Option<usize>,
    errors: Vec<LapError>,
    funs: HashMap<String, FunSig>,
    scopes: Vec<HashMap<String, Var>>,
    ctx: Ctx,
    fun_ret: Option<Ty>,
    uses_grad: bool,
    uses_hessian: bool,
    /// The kernel tags a `matrix[dim, dim]` @adapt(metric): the context
    /// `metric` is then that matrix.
    metric_dense: bool,
    /// Enclosing `for`/`while` loops at the statement being checked, for
    /// `break` and `continue`. Function bodies start again at 0.
    loop_depth: usize,
    /// `stat("name", v)` calls in step, with their spans (E3).
    stats: Vec<(String, Span)>,
    /// The step calls `propose()` / `move()` somewhere.
    has_propose: bool,
    has_move: bool,
    /// `@warmup` state fields (E4).
    warmup_fields: Vec<String>,
    warnings: Vec<LapError>,
    /// Checking a shared function's body (A5).
    in_shared: bool,
    /// Enclosing `if`/`while` statements whose condition mentions
    /// `is_warmup` (Q33).
    warmup_guards: usize,
    /// `kernel name uses population` (C2, E7): the population context is
    /// defined. `kernel_name` names the kernel in messages.
    population: bool,
    /// `kernel name : jax uses batches` (JAX step 9): the batch context is
    /// defined and the full-data target is not.
    batches: bool,
    kernel_name: String,
    reads_others: bool,
    reads_shared_archive: bool,
    /// JAX step 1: the kernel is marked `: jax`.
    jax_marked: bool,
    /// `: jax(float32)`, accepted.
    jax_float32: bool,
    /// The marker's rules apply to what is being checked now: the kernel's
    /// own sections, and the functions it reaches (`jax::reachable`).
    jax_rules: bool,
    /// `jax::assigned_names`: never static.
    jax_assigned: BTreeSet<String>,
    /// JAX step 5: checking a target's functions; the log density's name.
    target: Option<String>,
    /// The target rules apply to what is being checked now (a function
    /// the log density reaches): no randomness, no sampler context, no
    /// `while` / `break` / `continue`.
    target_rules: bool,
}

/// Check a parsed kernel. `dim` is the size of the block it will update,
/// when known (Level 1: the model's unconstrained dimension).
pub fn check(
    file: &str,
    k: &KernelFile,
    dim: Option<usize>,
    reg: &Registry,
) -> Result<Checked, Vec<LapError>> {
    check_in_package(file, k, &[], dim, reg)
}

/// [`check`] with the shared functions of the other files in the kernel's
/// package (A5), each with its `origin`. The result's `kernel.functions`
/// is every shared function (the package's, then this file's) followed by
/// the kernel's own: what the interpreter runs.
pub fn check_in_package(
    file: &str,
    k: &KernelFile,
    package: &[FunDef],
    dim: Option<usize>,
    reg: &Registry,
) -> Result<Checked, Vec<LapError>> {
    let mut c = Checker::new(file, reg, dim);
    let mut checked = c.kernel(&merged(k, package));
    c.warnings.sort_by_key(|e| (e.span.line, e.span.col));
    if c.errors.is_empty() {
        checked.warnings = c.warnings;
        Ok(checked)
    } else {
        c.errors.sort_by_key(|e| (e.span.line, e.span.col));
        Err(c.errors)
    }
}

/// [`check`], plus the warnings whether or not the kernel checks: an
/// editor shows both.
pub fn check_with_warnings(
    file: &str,
    k: &KernelFile,
    package: &[FunDef],
    dim: Option<usize>,
    reg: &Registry,
) -> (Result<Checked, Vec<LapError>>, Vec<LapError>) {
    let mut c = Checker::new(file, reg, dim);
    let mut checked = c.kernel(&merged(k, package));
    c.warnings.sort_by_key(|e| (e.span.line, e.span.col));
    let warnings = c.warnings.clone();
    if c.errors.is_empty() {
        checked.warnings = c.warnings;
        (Ok(checked), warnings)
    } else {
        c.errors.sort_by_key(|e| (e.span.line, e.span.col));
        (Err(c.errors), warnings)
    }
}

/// JAX step 5: a target's log density, `entry`, called with arguments of
/// types `args` (named, for messages) at `call` (`(file, span)`, the
/// `.lapsampler`'s `log_density = ...;`). `functions` is every function in
/// scope, each with its `origin` file. The functions `entry` reaches are
/// held to the JAX rules and the target rules; an error in one is reported
/// in its own file. The result's `kernel.functions` is `functions`.
pub fn check_target(
    functions: &[FunDef],
    entry: &str,
    args: &[(String, Ty)],
    call: (&str, Span),
    reg: &Registry,
) -> Result<Checked, Vec<LapError>> {
    let (call_file, call_span) = call;
    let k = KernelFile {
        docs: Docs::default(),
        name: String::new(),
        span: call_span,
        tuning: vec![],
        state: vec![],
        init: None,
        // As `merged` would give for a file of shared functions.
        functions: functions.to_vec(),
        step: None,
        sections: vec![],
        has_kernel: false,
        shared: functions.to_vec(),
        uses_population: false,
        uses_batches: false,
        backend: Some((jax::BACKEND.to_string(), call_span)),
        backend_option: None,
        imports: vec![],
    };
    let mut c = Checker::new(call_file, reg, None);
    c.target = Some(entry.to_string());
    let mut checked = c.kernel(&k);
    c.file = call_file.to_string();
    match functions.iter().find(|f| f.name == entry) {
        None => {
            let mut names: Vec<&str> = functions.iter().map(|f| f.name.as_str()).collect();
            names.sort();
            names.dedup();
            c.err(
                call_span,
                if names.is_empty() {
                    format!("there is no function `{entry}`: no functions were found")
                } else {
                    format!(
                        "there is no function `{entry}`; the functions are: {}",
                        names.join(", ")
                    )
                },
            );
        }
        Some(f) => {
            let sig = c.funs.get(entry).cloned();
            if let Some(sig) = sig {
                if sig.ret != Ty::Real {
                    c.err(
                        call_span,
                        format!(
                            "`{entry}` returns {}; a log density returns a real",
                            sig.ret
                        ),
                    );
                }
                if sig.params.len() != args.len() {
                    c.err(
                        call_span,
                        format!(
                            "`{entry}` takes {} arguments, {} are passed",
                            sig.params.len(),
                            args.len()
                        ),
                    );
                } else {
                    for (((n, t), p), (_, pname)) in args.iter().zip(&sig.params).zip(&f.params) {
                        if !p.accepts(t) {
                            c.err(
                                call_span,
                                format!(
                                    "`{n}` is {}, but `{entry}` takes {} as `{pname}`",
                                    with_article(&t.to_string()),
                                    with_article(&p.to_string())
                                ),
                            );
                        }
                    }
                }
            }
        }
    }
    c.warnings
        .sort_by_key(|e| (e.file.clone(), e.span.line, e.span.col));
    if c.errors.is_empty() {
        checked.warnings = c.warnings;
        checked.file = call_file.to_string();
        Ok(checked)
    } else {
        c.errors
            .sort_by_key(|e| (e.file.clone(), e.span.line, e.span.col));
        c.errors.dedup();
        Err(c.errors)
    }
}

/// The kernel with every function it can call (A5): the package's shared
/// functions, this file's, then its own.
fn merged(k: &KernelFile, package: &[FunDef]) -> KernelFile {
    let mut m = k.clone();
    m.functions = package
        .iter()
        .chain(&k.shared)
        .chain(&k.functions)
        .cloned()
        .collect();
    m
}

/// Does `e` mention the name `n` anywhere (Q33: a name search, not an
/// interpretation of the condition)?
fn mentions(e: &Expr, n: &str) -> bool {
    match &e.kind {
        ExprKind::Var(v) => v == n,
        _ => e.children().into_iter().any(|a| mentions(a, n)),
    }
}

const TERMINALS: &str = "propose()/move()";

/// F4: `M[i]` and `M[i, a:b]` would be row vectors.
const ROW_HELP: &str = "a row of a matrix is a row vector, and kernels have no row_vector yet. \
                        help: row(M, i) gives row i as a vector; M[i, j] is one element";

impl<'r> Checker<'r> {
    fn new(file: &str, reg: &'r Registry, dim: Option<usize>) -> Self {
        Checker {
            file: file.to_string(),
            reg,
            dim,
            errors: vec![],
            funs: HashMap::new(),
            scopes: vec![HashMap::new()],
            ctx: Ctx::TuningDefault,
            fun_ret: None,
            uses_grad: false,
            uses_hessian: false,
            metric_dense: false,
            loop_depth: 0,
            stats: vec![],
            has_propose: false,
            has_move: false,
            warmup_fields: vec![],
            warnings: vec![],
            in_shared: false,
            warmup_guards: 0,
            population: false,
            batches: false,
            kernel_name: String::new(),
            reads_others: false,
            reads_shared_archive: false,
            jax_marked: false,
            jax_float32: false,
            jax_rules: false,
            jax_assigned: BTreeSet::new(),
            target: None,
            target_rules: false,
            real_conds: BTreeSet::new(),
        }
    }

    /// Who the JAX rules apply to, for messages: "kernel `k` is marked
    /// `: jax`", or the target's log density.
    fn jax_subject(&self) -> String {
        match &self.target {
            Some(f) => format!("`{f}` is a target's log density, which runs on JAX"),
            None => format!("kernel `{}` is marked `: jax`", self.kernel_name),
        }
    }

    /// Under the target rules: `what` (a phrase) is not allowed.
    fn target_err(&mut self, span: Span, what: &str, help: &str) {
        let f = self.target.clone().unwrap_or_default();
        self.err(
            span,
            format!(
                "{what} in a target: `{f}` is a log density, which must be a pure, \
                     differentiable function of its arguments. help: {help}"
            ),
        );
    }

    fn err(&mut self, span: Span, msg: impl Into<String>) {
        self.errors.push(LapError::new(&self.file, span, msg));
    }

    /// Q33: a write in step to a `@warmup` state field, not inside an `if`
    /// or `while` whose condition mentions `is_warmup`. A warning: the
    /// guard may be elsewhere (a helper function's condition, a counter
    /// that stops growing in warmup), and the run-time check (E4) is the
    /// rule.
    fn warmup_write(&mut self, name: &str, span: Span) {
        if self.ctx != Ctx::Step
            || self.warmup_guards > 0
            || !self.warmup_fields.iter().any(|f| f == name)
            || self.lookup(name).is_none_or(|v| v.what != "state variable")
        {
            return;
        }
        self.warnings.push(LapError::new(
            &self.file,
            span,
            format!(
                "`{name}` is a @warmup field written outside `if (is_warmup)`: if this runs \
                 after warmup, the run stops with an error. Guard the write (or ignore this \
                 if a condition elsewhere ensures it)"
            ),
        ));
    }

    // ---- kernel ------------------------------------------------------------

    fn kernel(&mut self, k: &KernelFile) -> Checked {
        self.population = k.uses_population;
        self.batches = k.uses_batches;
        self.kernel_name = k.name.clone();
        let jax_reachable = self.backend_marker(k);
        let mut seen: Vec<Section> = vec![];
        for (s, sp) in &k.sections {
            if seen.contains(s) {
                self.err(*sp, format!("duplicate `{}` block", s.name()));
            }
            seen.push(*s);
        }
        if !k.has_kernel {
            // A5: a file of shared functions only.
            if k.shared.is_empty() {
                self.err(
                    k.span,
                    "this file defines no kernel (`kernel <name> { ... }`) and no shared \
                     functions (`functions { ... }`)",
                );
            }
        } else if k.step.is_none() {
            self.err(
                k.span,
                format!("kernel `{}` has no `step {{ }}` block", k.name),
            );
        }

        // Function signatures first, so any block can call any function.
        // A shared function's errors are reported in its own file.
        let mut defined: HashMap<String, &FunDef> = HashMap::new();
        let own_file = self.file.clone();
        for f in &k.functions {
            self.file = f.origin.clone().unwrap_or_else(|| own_file.clone());
            if self.reg.reserved(&f.name)
                || (self.population && self.reg.get_population(&f.name).is_some())
                || (self.batches && self.reg.get_batches(&f.name).is_some())
            {
                self.err(
                    f.span,
                    format!("function `{}` has the name of a built-in", f.name),
                );
            } else if let Some(first) = defined.get(&f.name) {
                let msg = match (&first.origin, &f.origin) {
                    (None, None) => format!("function `{}` is defined twice", f.name),
                    (Some(o), Some(_)) => format!(
                        "shared function `{}` is defined twice in this package: here and at \
                         {o}:{}; a package has one function of each name",
                        f.name, first.span
                    ),
                    (Some(o), None) => format!(
                        "function `{}` is already a shared function of this package ({o}:{}); \
                         a kernel cannot define its own: rename one of them",
                        f.name, first.span
                    ),
                    (None, Some(_)) => unreachable!("shared functions come first"),
                };
                self.err(f.span, msg);
            }
            // A shared function that a later definition collides with stays
            // the one callers see, so its callers report nothing more.
            let keep_shared = defined.get(&f.name).is_some_and(|d| d.origin.is_some());
            defined.entry(f.name.clone()).or_insert(f);
            if keep_shared {
                continue;
            }
            let sig = FunSig {
                ret: self.unsized_ty(&f.ret),
                params: f.params.iter().map(|(t, _)| self.unsized_ty(t)).collect(),
                shared: f.origin.is_some(),
            };
            self.funs.insert(f.name.clone(), sig);
        }
        self.file = own_file.clone();

        // Tuning.
        self.jax_rules = self.jax_marked;
        let mut tuning = vec![];
        let (mut step_size, mut metric) = (None, None);
        let mut trajectory_length: Option<(usize, f64, Span)> = None;
        let mut objective: Option<(StepObjective, Span)> = None;
        for d in &k.tuning {
            self.ctx = Ctx::TuningDefault;
            let ty = self.declared_ty(&d.ty, d.span);
            if let Some(sp) = d.warmup {
                self.err(
                    sp,
                    "@warmup is only allowed on state fields: tuning values are never written \
                     by the kernel",
                );
            }
            if matches!(ty, Ty::Array(..)) {
                self.err(
                    d.span,
                    format!(
                        "tuning value `{}` cannot be an array: arrays are for state and locals",
                        d.name
                    ),
                );
            }
            self.bounds(&d.bounds);
            let adapt = d.adapt.as_ref().and_then(|t| self.adapt_tag(t, d, &ty));
            match adapt {
                Some(AdaptKind::StepSize) if step_size.is_some() => self.err(
                    d.adapt.as_ref().unwrap().span,
                    "only one tuning value may be tagged @adapt(step_size)",
                ),
                Some(AdaptKind::Metric) if metric.is_some() => self.err(
                    d.adapt.as_ref().unwrap().span,
                    "only one tuning value may be tagged @adapt(metric)",
                ),
                Some(AdaptKind::TrajectoryLength) if trajectory_length.is_some() => self.err(
                    d.adapt.as_ref().unwrap().span,
                    "only one tuning value may be tagged @adapt(trajectory_length)",
                ),
                Some(AdaptKind::TrajectoryLength) => {
                    let tag = d.adapt.as_ref().unwrap();
                    if let Some(f) = self.length_factor(tag) {
                        trajectory_length = Some((tuning.len(), f, tag.span));
                    }
                }
                Some(AdaptKind::StepSize) => {
                    step_size = Some(tuning.len());
                    let tag = d.adapt.as_ref().unwrap();
                    objective = self.step_objective(tag).map(|o| (o, tag.span));
                }
                Some(AdaptKind::Metric) => {
                    metric = Some(tuning.len());
                    self.metric_dense = matches!(ty, Ty::Matrix(..));
                }
                None => {}
            }
            match &d.init {
                Some(e) => {
                    if let Some(t) = self.expr(e) {
                        self.assignable(&ty, &t, e.span, &format!("tuning value `{}`", d.name));
                    }
                    // Rough edge 56: `real<lower=0> eps = -1;` was accepted.
                    // Only when both are plain numbers: anything else is
                    // checked when the run starts.
                    let value = literal_number(e);
                    let below = d.bounds.lower.as_ref().and_then(literal_number);
                    let above = d.bounds.upper.as_ref().and_then(literal_number);
                    if let Some(v) = value {
                        if let Some(lo) = below.filter(|&lo| v < lo) {
                            self.err(
                                e.span,
                                format!(
                                    "the default {} of `{}` is below its own lower bound {}",
                                    show_number(v),
                                    d.name,
                                    show_number(lo)
                                ),
                            );
                        }
                        if let Some(hi) = above.filter(|&hi| v > hi) {
                            self.err(
                                e.span,
                                format!(
                                    "the default {} of `{}` is above its own upper bound {}",
                                    show_number(v),
                                    d.name,
                                    show_number(hi)
                                ),
                            );
                        }
                    }
                }
                None if adapt == Some(AdaptKind::Metric) => {} // all ones, or the identity
                None => self.err(
                    d.span,
                    format!(
                        "tuning value `{}` needs a default (`= ...`); --set can override it",
                        d.name
                    ),
                ),
            }
            self.declare(&d.name, ty.clone(), false, "tuning value", d.span);
            // Fixed for the whole run unless adaptation changes it.
            if ty == Ty::Int && adapt.is_none() {
                self.mark_static(&d.name);
            }
            tuning.push(TuningInfo {
                name: d.name.clone(),
                ty,
                adapt,
                span: d.span,
            });
        }

        if let (Some((_, _, sp)), None) = (&trajectory_length, step_size) {
            self.err(
                *sp,
                "@adapt(trajectory_length) sets L = factor * step size * the warmup draws' \
                 autocorrelation time, so the kernel needs an @adapt(step_size) value",
            );
        }

        // State.
        self.ctx = Ctx::StateDefault;
        for d in &k.state {
            self.decl(d, true, "state variable");
        }

        // Function bodies: parameters, other functions and built-ins only.
        for f in &k.functions {
            self.file = f.origin.clone().unwrap_or_else(|| own_file.clone());
            self.in_shared = f.origin.is_some();
            self.ctx = Ctx::Function;
            self.jax_rules = self.jax_marked && jax_reachable.contains(&f.name);
            self.target_rules = self.target.is_some() && jax_reachable.contains(&f.name);
            let saved = std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
            let sig = self.funs[&f.name].clone();
            for ((_, name), t) in f.params.iter().zip(&sig.params) {
                self.declare(name, t.clone(), false, "parameter", f.span);
            }
            self.fun_ret = Some(sig.ret.clone());
            self.block(&f.body, true);
            if sig.ret != Ty::Void && !always_returns(&f.body.stmts) {
                self.err(
                    f.span,
                    format!(
                        "function `{}` can end without returning a {}",
                        f.name, sig.ret
                    ),
                );
            }
            self.fun_ret = None;
            self.scopes = saved;
        }
        self.file = own_file;
        self.in_shared = false;
        self.jax_rules = self.jax_marked;
        self.target_rules = false;

        if let Some(b) = &k.init {
            self.ctx = Ctx::Init;
            self.block(b, true);
        }
        if let Some(b) = &k.step {
            self.ctx = Ctx::Step;
            self.block(b, true);
            let out = self.terminals(&b.stmts, BTreeSet::from([0u8]));
            if out.contains(&0) {
                let msg = if out.len() == 1 {
                    format!(
                        "step {{ }} never calls {TERMINALS}: every step must end in exactly one"
                    )
                } else {
                    format!("some path through step {{ }} ends without {TERMINALS}")
                };
                self.err(b.span, msg);
            }
        }
        self.stat_rules(objective.as_ref());
        let target_accept = objective
            .as_ref()
            .filter(|(o, _)| o.is_accept())
            .map(|(o, _)| o.target);
        let mut stats: Vec<String> = self.stats.iter().map(|(n, _)| n.clone()).collect();
        stats.sort();
        stats.dedup();

        Checked {
            file: self.file.clone(),
            kernel: k.clone(),
            tuning,
            step_size,
            metric,
            trajectory_length: trajectory_length.map(|(i, f, _)| (i, f)),
            metric_dense: self.metric_dense,
            target_accept,
            step_objective: objective.map(|(o, _)| o),
            stats,
            warmup_fields: self.warmup_fields.clone(),
            warnings: vec![],
            uses_grad: self.uses_grad,
            uses_hessian: self.uses_hessian,
            uses_population: self.population,
            uses_batches: self.batches,
            jax: self.jax_marked,
            jax_float32: self.jax_float32,
            reads_others: self.reads_others,
            reads_shared_archive: self.reads_shared_archive,
            real_conds: self.real_conds.clone(),
        }
    }

    fn adapt_tag(&mut self, t: &AdaptTag, d: &Decl, ty: &Ty) -> Option<AdaptKind> {
        let kind = match t.name.as_str() {
            "step_size" => AdaptKind::StepSize,
            "metric" => AdaptKind::Metric,
            "trajectory_length" => AdaptKind::TrajectoryLength,
            other => {
                self.err(
                    t.span,
                    format!(
                        "unknown @adapt tag `{other}`: expected step_size, metric or \
                         trajectory_length"
                    ),
                );
                return None;
            }
        };
        match kind {
            AdaptKind::StepSize => {
                if *ty != Ty::Real {
                    self.err(
                        t.span,
                        format!("@adapt(step_size) needs a real, `{}` is {ty}", d.name),
                    );
                }
            }
            AdaptKind::TrajectoryLength => {
                if *ty != Ty::Real {
                    self.err(
                        t.span,
                        format!(
                            "@adapt(trajectory_length) needs a real, `{}` is {ty}",
                            d.name
                        ),
                    );
                }
            }
            AdaptKind::Metric => {
                let is_dim = |e: &Expr| e.kind == ExprKind::Var("dim".into());
                let sized = |n: &Size| match n {
                    Size::Known(n) => Some(*n) == self.dim || self.dim.is_none(),
                    Size::Unknown => false,
                };
                let ok = match (ty, &d.ty) {
                    (Ty::Vector(n), TypeExpr::Vector(e)) => {
                        sized(n) || e.as_deref().is_some_and(is_dim)
                    }
                    (Ty::Matrix(r, c), TypeExpr::Matrix(e)) => {
                        let (er, ec) = match e {
                            Some((er, ec)) => (is_dim(er), is_dim(ec)),
                            None => (false, false),
                        };
                        (sized(r) || er) && (sized(c) || ec)
                    }
                    _ => false,
                };
                if !ok {
                    self.err(
                        t.span,
                        format!(
                            "@adapt(metric) needs a vector[dim] (diagonal) or a matrix[dim, dim] \
                             (dense), `{}` is {ty}",
                            d.name
                        ),
                    );
                }
                if !t.args.is_empty() {
                    self.err(t.span, "@adapt(metric) takes no arguments");
                }
            }
        }
        Some(kind)
    }

    /// `@adapt(trajectory_length, from = "ess", factor = x)` (E6): the
    /// factor, or `None` after reporting what is wrong.
    fn length_factor(&mut self, t: &AdaptTag) -> Option<f64> {
        let mut from = None;
        let mut factor = DEFAULT_LENGTH_FACTOR;
        for (i, (n, e)) in t.args.iter().enumerate() {
            if t.args[..i].iter().any(|(m, _)| m == n) {
                self.err(e.span, format!("`{n}` is given twice"));
                return None;
            }
            match n.as_str() {
                "from" => match &e.kind {
                    ExprKind::Str(s) if s == "ess" => from = Some(()),
                    _ => {
                        self.err(
                            e.span,
                            "from = \"ess\" is the only rule: L from the effective sample size \
                             of the last warmup draws",
                        );
                        return None;
                    }
                },
                "factor" => match literal(e) {
                    Some(f) if f > 0.0 && f.is_finite() => factor = f,
                    _ => {
                        self.err(
                            e.span,
                            "factor must be a positive number (BlackJAX's l_factor)",
                        );
                        return None;
                    }
                },
                other => {
                    self.err(
                        e.span,
                        format!("@adapt(trajectory_length) takes from and factor; not `{other}`"),
                    );
                    return None;
                }
            }
        }
        if from.is_none() {
            self.err(
                t.span,
                "@adapt(trajectory_length) needs from = \"ess\" (the rule that sets it)",
            );
            return None;
        }
        Some(factor)
    }

    /// The objective of `@adapt(step_size, ...)` (E3): `target_accept = x`,
    /// or `stat = "name", target = x, increases = true|false`.
    fn step_objective(&mut self, t: &AdaptTag) -> Option<StepObjective> {
        const ARGS: [&str; 5] = ["target_accept", "stat", "target", "increases", "gain"];
        let mut ok = true;
        for (i, (n, e)) in t.args.iter().enumerate() {
            if !ARGS.contains(&n.as_str()) {
                self.err(
                    e.span,
                    format!(
                        "@adapt(step_size) takes target_accept, or stat, target and increases, \
                         and optionally gain; not `{n}`"
                    ),
                );
                ok = false;
            } else if t.args[..i].iter().any(|(m, _)| m == n) {
                self.err(e.span, format!("`{n}` is given twice"));
                ok = false;
            }
        }
        if !ok {
            return None;
        }
        let arg = |n: &str| t.args.iter().find(|(m, _)| m == n).map(|(_, e)| e);
        let gain = match arg("gain") {
            None => None,
            Some(e) => match literal(e) {
                Some(g) if g > 0.0 && g.is_finite() => Some(g),
                _ => {
                    self.err(
                        e.span,
                        "gain must be a positive number: it scales dual averaging's error",
                    );
                    return None;
                }
            },
        };
        let (ta, stat, target, increases) = (
            arg("target_accept"),
            arg("stat"),
            arg("target"),
            arg("increases"),
        );
        if let Some(e) = ta {
            if let Some(o) = stat.or(target).or(increases) {
                self.err(
                    o.span,
                    "write either target_accept = x or stat = ..., target = ...: target_accept = x \
                     is shorthand for stat = \"accept\", target = x",
                );
                return None;
            }
            let x = self.probability(e, "target_accept")?;
            return Some(StepObjective {
                stat: ACCEPT_STAT.into(),
                target: x,
                increases: false,
                gain: gain.unwrap_or(default_gain(ACCEPT_STAT)),
            });
        }
        let Some(stat) = stat else {
            let at = target.or(increases).map_or(t.span, |e| e.span);
            self.err(
                at,
                "@adapt(step_size) needs the kernel's objective: a default acceptance target, \
                 e.g. @adapt(step_size, target_accept = 0.574) (adapt(k, target_accept = ...) in \
                 a .lapsampler can override it), or a statistic the step reports, \
                 @adapt(step_size, stat = \"name\", target = x, increases = true|false)",
            );
            return None;
        };
        let name = match &stat.kind {
            ExprKind::Str(s) if valid_stat_name(s) => s.clone(),
            ExprKind::Str(s) => {
                self.err(
                    stat.span,
                    format!("`\"{s}\"` is not a statistic name: use letters, digits and `_`"),
                );
                return None;
            }
            _ => {
                self.err(
                    stat.span,
                    "stat takes the statistic's name in quotes, e.g. stat = \"energy\"",
                );
                return None;
            }
        };
        let accept = name == ACCEPT_STAT;
        let Some(target) = target else {
            self.err(
                stat.span,
                format!(
                    "@adapt(step_size, stat = \"{name}\") needs target = <the value to aim for>"
                ),
            );
            return None;
        };
        let target = if accept {
            self.probability(target, "target")?
        } else {
            match literal(target) {
                Some(x) if x > 0.0 && x.is_finite() => x,
                _ => {
                    self.err(
                        target.span,
                        "target must be a positive number: the error is scale-free, \
                         ln(stat / target)",
                    );
                    return None;
                }
            }
        };
        let increases = match increases.map(|e| (&e.kind, e.span)) {
            None if accept => false,
            None => {
                self.err(
                    stat.span,
                    format!(
                        "@adapt(step_size, stat = \"{name}\") needs increases = true (the \
                         statistic grows with the step size, like an energy error) or \
                         increases = false (it falls, like an acceptance rate)"
                    ),
                );
                return None;
            }
            Some((ExprKind::Var(v), sp)) => match v.as_str() {
                "true" if accept => {
                    self.err(
                        sp,
                        "the acceptance probability falls as the step size grows: \
                         increases = false, or leave it out",
                    );
                    return None;
                }
                "true" => true,
                "false" => false,
                _ => {
                    self.err(sp, "increases must be true or false");
                    return None;
                }
            },
            Some((_, sp)) => {
                self.err(sp, "increases must be true or false");
                return None;
            }
        };
        Some(StepObjective {
            gain: gain.unwrap_or(default_gain(&name)),
            stat: name,
            target,
            increases,
        })
    }

    fn probability(&mut self, e: &Expr, what: &str) -> Option<f64> {
        match literal(e) {
            Some(x) if x > 0.0 && x < 1.0 => Some(x),
            _ => {
                self.err(
                    e.span,
                    format!("{what} must be a number strictly between 0 and 1"),
                );
                None
            }
        }
    }

    /// E3 rules that need the whole step: the tagged statistic is reported,
    /// a `move()` kernel reports its own acceptance (Q24), and `"accept"` is
    /// not reported where `propose()` already reports it.
    fn stat_rules(&mut self, objective: Option<&(StepObjective, Span)>) {
        if self.has_propose {
            let dup: Vec<Span> = self
                .stats
                .iter()
                .filter(|(n, _)| n == ACCEPT_STAT)
                .map(|(_, s)| *s)
                .collect();
            for sp in dup {
                self.err(
                    sp,
                    "propose() already reports the acceptance probability as \"accept\"; give \
                     this statistic another name",
                );
            }
        }
        let Some((o, span)) = objective else { return };
        let reported = self.stats.iter().any(|(n, _)| *n == o.stat);
        if o.is_accept() {
            if self.has_move && !reported && !self.has_propose {
                self.err(
                    *span,
                    "this kernel ends in move(), which reports no acceptance probability, so \
                     @adapt(step_size) would shrink the step size to 0: report one with \
                     stat(\"accept\", a) before move(), or adapt toward another statistic the \
                     step reports (stat = \"name\", target = x, increases = ...)",
                );
            } else if self.has_move && self.has_propose {
                self.err(
                    *span,
                    "this kernel ends in move() on some paths and propose() on others; only \
                     propose() reports an acceptance probability, so @adapt(step_size) toward \
                     target_accept would see none on the move() paths: adapt toward a \
                     statistic every path reports with stat(\"name\", v)",
                );
            }
        } else if !reported {
            self.err(
                *span,
                format!(
                    "@adapt(step_size, stat = \"{0}\"): step {{ }} never reports \
                     stat(\"{0}\", ...)",
                    o.stat
                ),
            );
        }
    }

    // ---- scopes --------------------------------------------------------------

    fn lookup(&self, name: &str) -> Option<&Var> {
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }

    fn declare(&mut self, name: &str, ty: Ty, writable: bool, what: &'static str, span: Span) {
        if let Some(v) = self.lookup(name) {
            let (vw, vs) = (v.what, v.span);
            self.err(
                span,
                format!("`{name}` is already declared as a {vw} at {vs}"),
            );
            return;
        }
        if self.reg.reserved(name) {
            self.err(
                span,
                format!("`{name}` is a built-in and cannot be redeclared"),
            );
            return;
        }
        if self.population && self.reg.get_population(name).is_some() {
            self.err(
                span,
                format!(
                    "`{name}` is the population's in a `uses population` kernel and cannot be \
                     redeclared; rename this one"
                ),
            );
            return;
        }
        if self.batches && self.reg.get_batches(name).is_some() {
            self.err(
                span,
                format!(
                    "`{name}` is the batch context's in a `uses batches` kernel and cannot be \
                     redeclared; rename this one"
                ),
            );
            return;
        }
        if self.funs.contains_key(name) {
            self.err(
                span,
                format!("`{name}` is a function and cannot be redeclared"),
            );
            return;
        }
        self.scopes.last_mut().unwrap().insert(
            name.to_string(),
            Var {
                ty,
                writable,
                what,
                span,
                static_int: false,
                fixed_array: false,
                array_len: None,
            },
        );
    }

    // ---- types ---------------------------------------------------------------

    fn const_int(&self, e: &Expr) -> Option<i64> {
        match &e.kind {
            ExprKind::Int(i) => Some(*i),
            ExprKind::Var(n) if n == "dim" && self.lookup(n).is_none() => {
                self.dim.map(|d| d as i64)
            }
            ExprKind::Unary(UnOp::Neg, x) => self.const_int(x).map(|v| -v),
            ExprKind::Binary(op, a, b) => {
                let (a, b) = (self.const_int(a)?, self.const_int(b)?);
                match op {
                    BinOp::Add => a.checked_add(b),
                    BinOp::Sub => a.checked_sub(b),
                    BinOp::Mul => a.checked_mul(b),
                    BinOp::Div | BinOp::IntDiv if b != 0 => Some(a / b),
                    BinOp::Mod if b != 0 => Some(a % b),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn size(&mut self, e: &Expr) -> Size {
        if let Some(t) = self.expr(e) {
            if t != Ty::Int {
                self.err(e.span, format!("a size must be an int, this is {t}"));
            }
        }
        match self.const_int(e) {
            Some(n) if n < 0 => {
                self.err(e.span, format!("size {n} is negative"));
                Size::Unknown
            }
            Some(n) => Size::Known(n as usize),
            None => Size::Unknown,
        }
    }

    // ---- the `: jax` marker (JAX step 1) ---------------------------------------

    /// Reads `kernel name : jax`: refuses another word, refuses it on a
    /// population kernel (not yet), refuses recursion among the functions
    /// the kernel reaches. Returns those functions: the rules apply to them
    /// and to the kernel's own sections, not to the rest of its package.
    fn backend_marker(&mut self, k: &KernelFile) -> BTreeSet<String> {
        let Some((word, sp)) = &k.backend else {
            if k.uses_batches {
                self.err(
                    k.span,
                    format!(
                        "kernel `{}` uses batches, which only the JAX backend runs (its target \
                         is a `target {{ }}` with `batch(n) {{ }}` data). help: write `kernel {} \
                         : jax uses batches {{`",
                        k.name, k.name
                    ),
                );
            }
            return BTreeSet::new();
        };
        if word != jax::BACKEND {
            self.err(
                *sp,
                format!(
                    "unknown backend `{word}` after `kernel {} :`; the only one is `{}`",
                    k.name,
                    jax::BACKEND
                ),
            );
            return BTreeSet::new();
        }
        self.jax_marked = true;
        if k.uses_population {
            self.err(
                *sp,
                format!(
                    "kernel `{}` uses population, which the JAX backend does not support yet. \
                     help: remove `: jax` for now; the kernel runs on the CPU backend as it is",
                    k.name
                ),
            );
        }
        self.jax_assigned = jax::assigned_names(k);
        let reachable = match &self.target {
            Some(entry) => jax::reachable_from(k, entry),
            None => jax::reachable(k),
        };
        if let Some((opt, osp)) = &k.backend_option {
            if opt != jax::FLOAT32 {
                self.err(
                    *osp,
                    format!(
                        "unknown option `{opt}` in `kernel {} : jax(...)`; the only one is \
                         `{}` (the kernel tolerates single precision)",
                        k.name,
                        jax::FLOAT32
                    ),
                );
            } else {
                let calls = jax::all_calls(k, &reachable);
                match jax::FLOAT64_ONLY.iter().find(|f| calls.contains(**f)) {
                    Some(f) => self.err(
                        *osp,
                        format!(
                            "kernel `{}` calls `{f}()`, so it runs in float64 only: energy \
                             errors and acceptance ratios of an HMC-style kernel need double \
                             precision. help: write `: jax`",
                            k.name
                        ),
                    ),
                    None => self.jax_float32 = true,
                }
            }
        }
        if let Some(cycle) = jax::recursion(k, &reachable) {
            let f = k.functions.iter().find(|f| f.name == cycle[0]);
            let own = self.file.clone();
            if let Some(f) = f {
                self.file = f.origin.clone().unwrap_or(own.clone());
            }
            self.err(
                f.map_or(*sp, |f| f.span),
                format!(
                    "{}, and these functions call each other in a cycle: {}. JAX cannot \
                     trace recursion. help: rewrite it as a loop",
                    self.jax_subject(),
                    cycle.join(" -> ")
                ),
            );
            self.file = own;
        }
        reachable
    }

    fn mark_static(&mut self, name: &str) {
        if let Some(v) = self.scopes.last_mut().unwrap().get_mut(name) {
            v.static_int = true;
        }
    }

    /// An int expression whose value is fixed for the whole run
    /// (`jax::STATIC_HELP`). Under `: jax`, every shape is one.
    fn is_static(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Int(_) => true,
            ExprKind::Var(n) => match self.lookup(n) {
                Some(v) => v.static_int,
                None => {
                    n == "dim" || (self.batches && matches!(n.as_str(), "data_size" | "batch_size"))
                }
            },
            ExprKind::Binary(_, a, b) => self.is_static(a) && self.is_static(b),
            ExprKind::Unary(_, a) => self.is_static(a),
            // A vector's or matrix's shape is fixed; a growable array's
            // length is not.
            ExprKind::Call { name, args, .. } if !self.funs.contains_key(name.as_str()) => {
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
                                || v.fixed_array
                                // A target's functions cannot grow an
                                // array: a parameter is the data's, or an
                                // array[N].
                                || (self.target_rules && v.what == "parameter")
                        }
                        None => ["q", "grad", "metric"].contains(&v.as_str()),
                    },
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Under `: jax`: `e` gives a shape, so it must be static.
    fn static_size(&mut self, e: &Expr, what: &str) {
        if self.jax_rules && !self.is_static(e) {
            self.err(
                e.span,
                format!(
                    "{}, so {what} must be fixed for the whole run, and this one can \
                     change. help: {}",
                    self.jax_subject(),
                    jax::STATIC_HELP
                ),
            );
        }
    }

    fn declared_ty(&mut self, t: &TypeExpr, span: Span) -> Ty {
        match t {
            TypeExpr::Void => {
                self.err(span, "a variable cannot be void");
                Ty::Void
            }
            TypeExpr::Int => Ty::Int,
            TypeExpr::Real => Ty::Real,
            TypeExpr::Vector(Some(n)) => {
                self.static_size(n, "a vector's size");
                Ty::Vector(self.size(n))
            }
            TypeExpr::Vector(None) => Ty::Vector(Size::Unknown),
            TypeExpr::Matrix(Some((r, c))) => {
                self.static_size(r, "a matrix's row count");
                self.static_size(c, "a matrix's column count");
                Ty::Matrix(self.size(r), self.size(c))
            }
            TypeExpr::Matrix(None) => Ty::Matrix(Size::Unknown, Size::Unknown),
            TypeExpr::Tuple(ts) => {
                Ty::Tuple(ts.iter().map(|t| self.declared_ty(t, span)).collect())
            }
            TypeExpr::Array(t, size) => {
                if let Some(c) = size {
                    let what = if c.fixed { "length" } else { "capacity" };
                    self.capacity(&c.expr, what);
                    self.static_size(&c.expr, &format!("an array's {what}"));
                }
                Ty::Array(Box::new(self.declared_ty(t, span)), None)
            }
        }
    }

    /// `array[<= N] T` (JAX step 0) and `array[N] T` (S8, `what` is
    /// "length"): `N` is an int, at least 1 when it is a constant.
    /// Anything else is checked when the array is declared.
    fn capacity(&mut self, e: &Expr, what: &str) {
        if let Some(t) = self.expr(e) {
            if t != Ty::Int {
                self.err(e.span, format!("a {what} must be an int, this is {t}"));
            }
        }
        if let Some(n) = self.const_int(e) {
            if n < 1 {
                self.err(
                    e.span,
                    format!("{what} {n}: an array's {what} must be at least 1"),
                );
            }
        }
    }

    /// JAX step 0: a growable array declared without a capacity, at any
    /// nesting level. A warning on the Rust backend, which keeps accepting
    /// it; the JAX backend will refuse it.
    fn capacity_warning(&mut self, t: &TypeExpr, name: &str, span: Span) {
        fn missing(t: &TypeExpr) -> bool {
            match t {
                TypeExpr::Array(_, None) => true,
                TypeExpr::Array(e, Some(_)) => missing(e),
                TypeExpr::Tuple(ts) => ts.iter().any(missing),
                _ => false,
            }
        }
        if missing(t) && self.jax_rules {
            self.err(
                span,
                format!(
                    "`{name}` is a growable array without a capacity, and {}, where every \
                     array needs one. help: declare the most elements it may hold, as \
                     `array[<= N] ...` (at every nesting level); `N` may name a tuning value",
                    self.jax_subject()
                ),
            );
        } else if missing(t) {
            self.warnings.push(LapError::new(
                &self.file,
                span,
                format!(
                    "`{name}` is a growable array without a capacity. It works on this \
                     backend, but the JAX backend will require one. help: declare the most \
                     elements it may hold, as `array[<= N] ...` (at every nesting level); \
                     `N` may name a tuning value"
                ),
            ));
        }
    }

    fn unsized_ty(&self, t: &TypeExpr) -> Ty {
        match t {
            TypeExpr::Void => Ty::Void,
            TypeExpr::Int => Ty::Int,
            TypeExpr::Real => Ty::Real,
            TypeExpr::Vector(_) => Ty::Vector(Size::Unknown),
            TypeExpr::Matrix(_) => Ty::Matrix(Size::Unknown, Size::Unknown),
            TypeExpr::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| self.unsized_ty(t)).collect()),
            TypeExpr::Array(t, _) => Ty::Array(Box::new(self.unsized_ty(t)), None),
        }
    }

    fn bounds(&mut self, b: &Bounds) {
        for e in [&b.lower, &b.upper].into_iter().flatten() {
            if let Some(t) = self.expr(e) {
                if !t.is_scalar() {
                    self.err(e.span, format!("a bound must be a number, this is {t}"));
                }
            }
        }
    }

    fn assignable(&mut self, target: &Ty, value: &Ty, span: Span, what: &str) {
        if !target.accepts(value) {
            self.err(span, format!("{what} is {target}, but this is {value}"));
        }
    }

    // ---- statements ------------------------------------------------------------

    fn decl(&mut self, d: &Decl, writable: bool, what: &'static str) {
        if let Some(t) = &d.adapt {
            self.err(t.span, "@adapt(...) is only allowed on tuning declarations");
        }
        match (d.warmup, what) {
            (Some(_), "state variable") => self.warmup_fields.push(d.name.clone()),
            (Some(sp), _) => self.err(
                sp,
                "@warmup is only allowed on state fields: it marks one that may only be \
                 written during warmup",
            ),
            (None, _) => {}
        }
        if d.bounds.lower.is_some() || d.bounds.upper.is_some() {
            self.bounds(&d.bounds);
        }
        let ty = self.declared_ty(&d.ty, d.span);
        self.capacity_warning(&d.ty, &d.name, d.span);
        if matches!(ty, Ty::Array(..)) && (d.bounds.lower.is_some() || d.bounds.upper.is_some()) {
            self.err(
                d.span,
                format!(
                    "`{}`: an array cannot have bounds; check its elements where they are \
                     computed",
                    d.name
                ),
            );
        }
        if let Some(e) = &d.init {
            if let Some(t) = self.expr(e) {
                self.assignable(&ty, &t, e.span, &format!("`{}`", d.name));
            }
        }
        let fixed = ty == Ty::Int
            && what == "local variable"
            && !self.jax_assigned.contains(&d.name)
            && d.init.as_ref().is_some_and(|e| self.is_static(e));
        self.declare(&d.name, ty, writable, what, d.span);
        if fixed {
            self.mark_static(&d.name);
        }
        if let TypeExpr::Array(_, Some(ArraySize { fixed: true, expr })) = &d.ty {
            let n = self.const_int(expr);
            if let Some(v) = self.scopes.last_mut().unwrap().get_mut(&d.name) {
                v.fixed_array = true;
                v.array_len = n;
            }
        }
    }

    fn block(&mut self, b: &Block, new_scope: bool) {
        if new_scope {
            self.scopes.push(HashMap::new());
        }
        for s in &b.stmts {
            self.stmt(s);
        }
        if new_scope {
            self.scopes.pop();
        }
    }

    fn stmt_in_scope(&mut self, s: &Stmt) {
        self.scopes.push(HashMap::new());
        self.stmt(s);
        self.scopes.pop();
    }

    fn stmt(&mut self, s: &Stmt) {
        match s {
            Stmt::Decl(d) => self.decl(d, true, "local variable"),
            Stmt::Block(b) => self.block(b, true),
            Stmt::Expr(e) => {
                let ExprKind::Call { name, .. } = &e.kind else {
                    self.err(e.span, "an expression on its own does nothing; only a function call can be a statement");
                    self.expr(e);
                    return;
                };
                if let Some(t) = self.expr(e) {
                    if t != Ty::Void {
                        self.err(
                            e.span,
                            format!("the {t} returned by `{name}(...)` is not used"),
                        );
                    }
                }
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                self.warmup_write(&target.name, target.span);
                let tt = self.lvalue(target);
                let vt = self.expr(value);
                if let (Some(tt), Some(vt)) = (tt, vt) {
                    match op {
                        AssignOp::Set => {
                            self.assignable(&tt, &vt, value.span, &format!("`{}`", target.name))
                        }
                        _ => {
                            let bin = match op {
                                AssignOp::Add => BinOp::Add,
                                AssignOp::Sub => BinOp::Sub,
                                AssignOp::Mul => BinOp::Mul,
                                _ => BinOp::Div,
                            };
                            if let Some(r) = self.binop_ty(bin, &tt, &vt, value.span) {
                                self.assignable(&tt, &r, value.span, &format!("`{}`", target.name));
                            }
                        }
                    }
                }
            }
            Stmt::Destructure { targets, value, .. } => {
                let vt = self.expr(value);
                let elems = match &vt {
                    Some(Ty::Tuple(ts)) => Some(ts.clone()),
                    Some(t) => {
                        self.err(
                            value.span,
                            format!("destructuring needs a tuple, this is {t}"),
                        );
                        None
                    }
                    None => None,
                };
                if let Some(ts) = &elems {
                    if ts.len() != targets.len() {
                        self.err(
                            value.span,
                            format!(
                                "{} names on the left, {} values on the right",
                                targets.len(),
                                ts.len()
                            ),
                        );
                    }
                }
                for (i, t) in targets.iter().enumerate() {
                    let et = elems.as_ref().and_then(|ts| ts.get(i)).cloned();
                    match t {
                        DestructTarget::Declare(te, name, sp) => {
                            let ty = self.declared_ty(te, *sp);
                            self.capacity_warning(te, name, *sp);
                            if let Some(et) = &et {
                                self.assignable(&ty, et, *sp, &format!("`{name}`"));
                            }
                            self.declare(name, ty, true, "local variable", *sp);
                        }
                        DestructTarget::Existing(name, sp) => {
                            self.warmup_write(name, *sp);
                            let lv = LValue::plain(name.clone(), *sp);
                            if let (Some(tt), Some(et)) = (self.lvalue(&lv), &et) {
                                self.assignable(&tt, et, *sp, &format!("`{name}`"));
                            }
                        }
                    }
                }
            }
            Stmt::If {
                cond, then, els, ..
            } => {
                self.condition(cond);
                let guard = mentions(cond, "is_warmup") as usize;
                self.warmup_guards += guard;
                self.stmt_in_scope(then);
                if let Some(e) = els {
                    self.stmt_in_scope(e);
                }
                self.warmup_guards -= guard;
            }
            Stmt::For {
                var,
                lo,
                hi,
                body,
                span,
            } => {
                for e in [lo, hi] {
                    if let Some(t) = self.expr(e) {
                        if t != Ty::Int {
                            self.err(e.span, format!("a loop bound must be an int, this is {t}"));
                        }
                    }
                }
                if self.target_rules
                    && !(self.const_int(lo).is_some() && self.const_int(hi).is_some())
                {
                    let f = self.target.clone().unwrap_or_default();
                    self.warnings.push(LapError::new(
                        &self.file,
                        *span,
                        format!(
                            "a loop in a target (`{f}` reaches it): JAX runs its iterations \
                             one after another, typically 10-100x slower on a GPU than the \
                             same work on whole vectors. help: write it with vector \
                             operations, e.g. `normal_lpdf(y | mu, sigma)` over a vector `y` \
                             instead of a sum over `y[n]`"
                        ),
                    ));
                }
                self.scopes.push(HashMap::new());
                self.declare(var, Ty::Int, false, "loop variable", *span);
                self.loop_depth += 1;
                self.stmt(body);
                self.loop_depth -= 1;
                self.scopes.pop();
            }
            Stmt::While { cond, body, span } => {
                if self.target_rules {
                    self.target_err(
                        *span,
                        "`while`",
                        "JAX cannot differentiate a loop whose length depends on values; use \
                         `for` over a range fixed by the data",
                    );
                }
                self.condition(cond);
                let guard = mentions(cond, "is_warmup") as usize;
                self.warmup_guards += guard;
                self.loop_depth += 1;
                self.stmt_in_scope(body);
                self.loop_depth -= 1;
                self.warmup_guards -= guard;
            }
            Stmt::Break(span) | Stmt::Continue(span) => {
                if self.target_rules {
                    let kw = if matches!(s, Stmt::Break(_)) {
                        "`break`"
                    } else {
                        "`continue`"
                    };
                    self.target_err(
                        *span,
                        kw,
                        "JAX cannot differentiate a loop that leaves early; compute every \
                         iteration and select with `if` (or a mask)",
                    );
                }
                if self.loop_depth == 0 {
                    let kw = if matches!(s, Stmt::Break(_)) {
                        "break"
                    } else {
                        "continue"
                    };
                    self.err(
                        *span,
                        format!("`{kw}` is only allowed inside a `for` or `while` loop"),
                    );
                }
            }
            Stmt::Return(e, span) => match (self.ctx, self.fun_ret.clone()) {
                (Ctx::Function, Some(ret)) => match (e, &ret) {
                    (None, Ty::Void) => {}
                    (None, r) => self.err(
                        *span,
                        format!("this function returns a {r}; `return` needs a value"),
                    ),
                    (Some(e), Ty::Void) => {
                        self.err(e.span, "a void function cannot return a value")
                    }
                    (Some(e), r) => {
                        if let Some(t) = self.expr(e) {
                            self.assignable(r, &t, e.span, "the return value");
                        }
                    }
                },
                _ => self.err(
                    *span,
                    format!("`return` is only allowed in functions; a step ends with {TERMINALS}"),
                ),
            },
        }
    }

    fn condition(&mut self, e: &Expr) {
        if let Some(t) = self.expr(e) {
            if !t.is_scalar() {
                self.err(
                    e.span,
                    format!("a condition must be an int or real, this is {t}"),
                );
            }
        }
    }

    fn lvalue(&mut self, lv: &LValue) -> Option<Ty> {
        let Some(v) = self.lookup(&lv.name).cloned() else {
            if self.reg.get(&lv.name).is_some()
                || (self.population && self.reg.get_population(&lv.name).is_some())
                || (self.batches && self.reg.get_batches(&lv.name).is_some())
            {
                self.err(
                    lv.span,
                    format!("`{}` is a built-in and cannot be assigned", lv.name),
                );
            } else {
                self.err(lv.span, format!("unknown variable `{}`", lv.name));
            }
            return None;
        };
        if !v.writable {
            let why = match v.what {
                "tuning value" => "; adaptation and --set change tuning values",
                _ => "",
            };
            self.err(
                lv.span,
                format!("`{}` is a {} and cannot be assigned{why}", lv.name, v.what),
            );
            return None;
        }
        if let Some(slice) = &lv.slice {
            return self.slice_ty(&v.ty, slice, &lv.name, lv.span);
        }
        if lv.index.is_empty() {
            return Some(v.ty);
        }
        self.index_ty(&v.ty, &lv.index, lv.span, false)
    }

    /// `rvalue`: a read, where `v[idx]` with an `array[] int idx` picks
    /// several elements (Stan's multiple indexing). Never on the left of
    /// an assignment.
    fn index_ty(&mut self, base: &Ty, idx: &[Expr], span: Span, rvalue: bool) -> Option<Ty> {
        if let (true, Ty::Vector(_), [i]) = (rvalue, base, idx) {
            if let Some(t) = self.expr(i) {
                if matches!(&t, Ty::Array(elem, _) if **elem == Ty::Int) {
                    if !matches!(i.kind, ExprKind::Var(_)) {
                        self.err(
                            i.span,
                            "an array of indices must be a variable: write it into one first",
                        );
                    }
                    self.multi_index(span);
                    return Some(Ty::Vector(Size::Unknown));
                }
                if t != Ty::Int {
                    self.err(
                        i.span,
                        format!("an index must be an int or an array[] int, this is {t}"),
                    );
                }
            }
            return Some(Ty::Real);
        }
        for e in idx {
            if let Some(t) = self.expr(e) {
                if t != Ty::Int {
                    self.err(e.span, format!("an index must be an int, this is {t}"));
                }
            }
        }
        match (base, idx.len()) {
            (Ty::Vector(_), 1) | (Ty::Matrix(_, _), 2) => Some(Ty::Real),
            // E4: a[i] is an element; a[i, ...] indexes into it.
            (Ty::Array(t, _), 1) => Some(t.as_ref().clone()),
            (Ty::Array(t, _), _) => self.index_ty(t, &idx[1..], span, rvalue),
            // F4: kept an error until there is a row_vector, so that it
            // never means anything else.
            (Ty::Matrix(..), 1) => {
                self.err(span, ROW_HELP);
                None
            }
            (t, n) => {
                self.err(
                    span,
                    format!("cannot index a {t} with {n} index(es); use v[i] or m[i, j]"),
                );
                None
            }
        }
    }

    /// S7: `base[...]` where a position is a range. Leading plain indices
    /// pick array elements; a range over an array must come last; a vector
    /// takes one position, a matrix one (rows) or two.
    fn slice_ty(&mut self, base: &Ty, idx: &[Idx], name: &str, span: Span) -> Option<Ty> {
        let mut ok = true;
        for i in idx {
            for e in i.exprs() {
                if let Some(t) = self.expr(e) {
                    if t != Ty::Int {
                        self.err(e.span, format!("an index must be an int, this is {t}"));
                        ok = false;
                    }
                }
            }
        }
        if !ok {
            return None;
        }
        match (base, idx) {
            (Ty::Array(t, _), [Idx::At(_), rest @ ..]) => self.slice_ty(t, rest, name, span),
            (Ty::Array(_, _), [r @ Idx::Range(..)]) => {
                self.range_size(r, Size::Unknown, name, span, true);
                Some(base.clone())
            }
            (Ty::Array(..), [Idx::Range(..), ..]) => {
                self.err(
                    span,
                    format!(
                        "`{name}[a:b, ...]`: a range over an array's elements must be the last \
                         index. help: take the elements first (`x = {name}[a:b];`), or index \
                         each one in a loop"
                    ),
                );
                None
            }
            (Ty::Vector(n), [r]) => Some(Ty::Vector(self.range_size(r, *n, name, span, false))),
            (Ty::Matrix(r, c), [ri]) => {
                Some(Ty::Matrix(self.range_size(ri, *r, name, span, false), *c))
            }
            (Ty::Matrix(r, c), [ri @ Idx::Range(..), ci]) => {
                let rows = self.range_size(ri, *r, name, span, false);
                match ci {
                    Idx::At(_) => Some(Ty::Vector(rows)),
                    Idx::Range(..) => {
                        Some(Ty::Matrix(rows, self.range_size(ci, *c, name, span, false)))
                    }
                }
            }
            (Ty::Matrix(..), [Idx::At(_), Idx::Range(..)]) => {
                self.err(span, ROW_HELP);
                None
            }
            (t, _) => {
                self.err(
                    span,
                    format!(
                        "cannot index a {t} with {} index(es); a range goes in v[a:b], \
                         m[a:b, c:d], m[:, j] or a[a:b]",
                        idx.len()
                    ),
                );
                None
            }
        }
    }

    /// The length of one range position over a dimension of size `n`, and
    /// its checks: int bounds, inside `1..n` when both are known (an empty
    /// range, `b < a`, is fine anywhere, as in Stan), and under `: jax` a
    /// length fixed for the whole run.
    fn range_size(&mut self, i: &Idx, n: Size, name: &str, span: Span, array: bool) -> Size {
        let Idx::Range(lo, hi) = i else {
            return Size::Known(1);
        };
        if self.jax_rules {
            for e in [lo, hi].into_iter().flatten() {
                if !self.is_static(e) {
                    self.err(
                        e.span,
                        format!(
                            "{}, so a slice's length must be fixed for the whole run, and this \
                             bound can change. help: segment(v, i, n) with a fixed n takes n \
                             elements from a changing start",
                            self.jax_subject()
                        ),
                    );
                }
            }
            if array && lo.is_some() && hi.is_none() && !self.target_rules {
                self.err(
                    span,
                    format!(
                        "`{name}[a:]`: {}, and an array's length changes as it grows, so the \
                         slice would have no fixed length. help: give the end, `{name}[a:b]`",
                        self.jax_subject()
                    ),
                );
            }
        }
        let lo_v = match lo {
            Some(e) => self.const_int(e),
            None => Some(1),
        };
        let hi_v = match (hi, n) {
            (Some(e), _) => self.const_int(e),
            (None, Size::Known(n)) => Some(n as i64),
            (None, Size::Unknown) => None,
        };
        if let (Some(a), Some(b), Size::Known(len)) = (lo_v, hi_v, n) {
            if b >= a && (a < 1 || b > len as i64) {
                self.err(span, format!("`{name}[{a}:{b}]` is out of range 1..{len}"));
                // Reported; no size, so no second error about it.
                return Size::Unknown;
            }
        }
        match (lo_v, hi_v) {
            (Some(a), Some(b)) => Size::Known((b - a + 1).max(0) as usize),
            _ => Size::Unknown,
        }
    }

    /// S6: `c ? a : b`. The branches have one type (`int` promotes).
    fn cond_ty(&mut self, c: &Expr, a: &Expr, b: &Expr, span: Span) -> Option<Ty> {
        if let Some(t) = self.expr(c) {
            if t != Ty::Int {
                self.err(
                    c.span,
                    format!(
                        "the condition of `? :` must be an int, this is {t}. help: compare it, \
                         as in `x > 0 ? a : b`"
                    ),
                );
            }
        }
        let (ta, tb) = (self.expr(a)?, self.expr(b)?);
        match (&ta, &tb) {
            (Ty::Int, Ty::Int) => Some(Ty::Int),
            (x, y) if x.is_scalar() && y.is_scalar() => {
                if x != y {
                    self.real_conds
                        .insert((self.file.clone(), span.line, span.col));
                }
                Some(Ty::Real)
            }
            (Ty::Vector(n), Ty::Vector(m)) if n.agrees(*m) => Some(Ty::Vector(n.meet(*m))),
            (Ty::Matrix(r, c), Ty::Matrix(r2, c2)) if r.agrees(*r2) && c.agrees(*c2) => {
                Some(Ty::Matrix(r.meet(*r2), c.meet(*c2)))
            }
            _ if ta.accepts(&tb) => Some(ta),
            _ if tb.accepts(&ta) => Some(tb),
            _ => {
                self.err(
                    span,
                    format!("the two branches of `? :` differ: {ta} and {tb}"),
                );
                None
            }
        }
    }

    /// The type a built-in gives these argument types (`\` and matrix `/`
    /// are `mdivide_left` and `mdivide_right`, so they share its rule).
    fn builtin_ty(&mut self, name: &str, args: &[Ty], sym: &str, span: Span) -> Option<Ty> {
        let Some(Kind::Function { sig, .. }) = self.reg.get(name).map(|e| &e.kind) else {
            return None;
        };
        match sig(args, &vec![None; args.len()], self.dim) {
            Ok(t) => Some(t),
            Err(m) => {
                self.err(span, format!("`{sym}` ({name}): {m}"));
                None
            }
        }
    }

    /// Possible terminal counts (0 or 1) on the paths through `stmts`.
    fn terminals(&mut self, stmts: &[Stmt], mut paths: BTreeSet<u8>) -> BTreeSet<u8> {
        for s in stmts {
            if paths.contains(&1) {
                let msg = if is_terminal_stmt(s, self.reg) {
                    format!("a second {TERMINALS} on this path: every path through step {{ }} must end in exactly one")
                } else {
                    format!("this statement can run after {TERMINALS}, which must be the last thing a step does")
                };
                self.err(s.span(), msg);
                // Reported; treat the path as ended so the missing-terminal
                // check does not report it again.
                return BTreeSet::from([1u8]);
            }
            paths = match s {
                s if is_terminal_stmt(s, self.reg) => paths.iter().map(|c| c + 1).collect(),
                Stmt::If { then, els, .. } => {
                    let mut a = self.terminals(std::slice::from_ref(then.as_ref()), paths.clone());
                    let b = match els {
                        Some(e) => self.terminals(std::slice::from_ref(e.as_ref()), paths.clone()),
                        None => paths.clone(),
                    };
                    a.extend(b);
                    a
                }
                Stmt::Block(b) => self.terminals(&b.stmts, paths),
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    if let Some(sp) = find_terminal(body, self.reg) {
                        self.err(sp, format!("{TERMINALS} inside a loop: a step must end in exactly one, on every path"));
                    }
                    paths
                }
                _ => paths,
            };
        }
        paths
    }

    // ---- expressions -----------------------------------------------------------

    fn expr(&mut self, e: &Expr) -> Option<Ty> {
        match &e.kind {
            ExprKind::Int(_) => Some(Ty::Int),
            ExprKind::Real(_) => Some(Ty::Real),
            ExprKind::Str(_) => Some(Ty::Str),
            ExprKind::Var(name) => {
                if let Some(v) = self.lookup(name) {
                    return Some(v.ty.clone());
                }
                match self.reg.get(name).map(|en| (en.needs_chain, &en.kind)) {
                    Some((_, Kind::Value { .. })) if self.target_rules => {
                        self.target_err(
                            e.span,
                            &format!("`{name}` (the sampler's context)"),
                            "a target sees only its arguments: pass what it needs",
                        );
                        None
                    }
                    Some((needs_chain, Kind::Value { ty, .. })) => {
                        let ty = if name == "metric" && self.metric_dense {
                            let n = self.dim.map_or(Size::Unknown, Size::Known);
                            Ty::Matrix(n, n)
                        } else {
                            ty(self.dim)
                        };
                        if name == "grad" {
                            self.uses_grad = true;
                        }
                        self.chain_allowed(name, needs_chain, e.span);
                        Some(ty)
                    }
                    Some((_, Kind::Function { .. })) => {
                        self.err(
                            e.span,
                            format!("`{name}` is a function; call it as {name}(...)"),
                        );
                        None
                    }
                    None => self.population_value(name, e.span),
                }
            }
            ExprKind::Tuple(es) => {
                let ts: Vec<Option<Ty>> = es.iter().map(|x| self.expr(x)).collect();
                ts.into_iter().collect::<Option<Vec<_>>>().map(Ty::Tuple)
            }
            ExprKind::TupleIndex(b, n) => match self.expr(b)? {
                Ty::Tuple(ts) if *n >= 1 && *n <= ts.len() => Some(ts[n - 1].clone()),
                Ty::Tuple(ts) => {
                    self.err(
                        e.span,
                        format!("tuple has {} elements; .{n} is out of range", ts.len()),
                    );
                    None
                }
                t => {
                    self.err(e.span, format!(".{n} needs a tuple, this is {t}"));
                    None
                }
            },
            ExprKind::Index(b, idx) => {
                let bt = self.expr(b)?;
                self.index_ty(&bt, idx, e.span, true)
            }
            ExprKind::Slice(b, idx) => {
                let bt = self.expr(b)?;
                let name = match &b.kind {
                    ExprKind::Var(n) => n.clone(),
                    _ => "x".to_string(),
                };
                self.slice_ty(&bt, idx, &name, e.span)
            }
            ExprKind::Cond(c, a, b) => self.cond_ty(c, a, b, e.span),
            ExprKind::Unary(op, x) => {
                let t = self.expr(x)?;
                match op {
                    UnOp::Neg
                        if matches!(t, Ty::Int | Ty::Real | Ty::Vector(_) | Ty::Matrix(_, _)) =>
                    {
                        Some(t)
                    }
                    UnOp::Not if t.is_scalar() => Some(Ty::Int),
                    UnOp::Transpose => match t {
                        Ty::Matrix(r, c) => Some(Ty::Matrix(c, r)),
                        // F4: an error until there is a row_vector.
                        Ty::Vector(_) => {
                            let v = match &x.kind {
                                ExprKind::Var(n) => n.as_str(),
                                _ => "v",
                            };
                            self.err(
                                e.span,
                                format!(
                                    "`{v}'`: the transpose of a vector is a row vector, and \
                                     kernels have no row_vector yet. help: dot_product({v}, w) \
                                     for v' * w, to_matrix({v})' for a 1-row matrix, or \
                                     crossprod for products"
                                ),
                            );
                            None
                        }
                        t => {
                            self.err(e.span, format!("cannot apply `'` to a {t}"));
                            None
                        }
                    },
                    _ => {
                        let sym = op.symbol();
                        self.err(e.span, format!("cannot apply `{sym}` to a {t}"));
                        None
                    }
                }
            }
            ExprKind::Binary(op, a, b) => {
                let (ta, tb) = (self.expr(a), self.expr(b));
                let (ta, tb) = (ta?, tb?);
                if matches!(op, BinOp::Add | BinOp::Sub) {
                    self.shared_random_number(&ta, b, &tb, e.span);
                    self.shared_random_number(&tb, a, &ta, e.span);
                }
                self.binop_ty(*op, &ta, &tb, e.span)
            }
            ExprKind::Call {
                name,
                args,
                conditional,
            } => self.call(name, args, *conditional, e.span),
        }
    }

    /// Rough edge 56a: `q + eps * std_normal_rng()` adds *one* random
    /// number to every coordinate, so the chain can only move along the
    /// diagonal. It is nearly always a forgotten `dim`, but it can be meant
    /// (a common shift), so a warning, not an error.
    fn shared_random_number(&mut self, vector: &Ty, scalar: &Expr, scalar_ty: &Ty, span: Span) {
        if !matches!(vector, Ty::Vector(_)) || !scalar_ty.is_scalar() {
            return;
        }
        let Some(rng) = scalar_rng_call(scalar) else {
            return;
        };
        self.warnings.push(LapError::new(
            &self.file,
            span,
            format!(
                "this adds the same random number (one `{rng}()` draw) to every element of \
                 the vector, so all of them move together. help: did you mean \
                 `{rng}(dim)`, one draw per element?"
            ),
        ));
    }

    /// JAX step 9: a batch context value (`data_size`, `batch_size`), only
    /// in a `uses batches` kernel.
    fn batch_value(&mut self, name: &str, span: Span) -> Option<Ty> {
        let en = self.reg.get_batches(name).expect("a batch name");
        if !self.batches {
            self.err(span, self.batch_only(name));
            return None;
        }
        match &en.kind {
            Kind::Value { ty } => Some(ty(self.dim)),
            Kind::Function { .. } => {
                self.err(
                    span,
                    format!("`{name}` is a function; call it as {name}(...)"),
                );
                None
            }
        }
    }

    fn batch_only(&self, name: &str) -> String {
        let k = if self.kernel_name.is_empty() {
            "name"
        } else {
            &self.kernel_name
        };
        format!(
            "`{name}` is only defined in a kernel that `uses batches` (kernel {k} : jax uses \
             batches {{ ... }}), on a target with `batch(n) {{ }}` data"
        )
    }

    /// C2 (E7): a population context name, or an unknown name.
    fn population_value(&mut self, name: &str, span: Span) -> Option<Ty> {
        if self.reg.get_batches(name).is_some() {
            return self.batch_value(name, span);
        }
        let Some(en) = self.reg.get_population(name) else {
            self.err(span, format!("unknown name `{name}`"));
            return None;
        };
        if !self.population {
            let k = if self.kernel_name.is_empty() {
                "name"
            } else {
                &self.kernel_name
            };
            self.err(
                span,
                format!(
                    "`{name}` is only defined in a kernel that `uses population` \
                     (kernel {k} uses population {{ ... }})"
                ),
            );
            return None;
        }
        let Kind::Value { ty } = &en.kind else {
            unreachable!("population entries are values")
        };
        if name.ends_with("shared_archive") {
            self.reads_shared_archive = true;
        } else {
            self.reads_others = true;
        }
        self.chain_allowed(name, true, span);
        Some(ty(self.dim))
    }

    fn chain_allowed(&mut self, name: &str, needs_chain: bool, span: Span) {
        if needs_chain && self.ctx == Ctx::TuningDefault {
            self.err(
                span,
                format!(
                    "`{name}` needs a running chain; a tuning default may use only literals, dim, \
                     earlier tuning values and functions such as rep_vector"
                ),
            );
        }
    }

    fn call(&mut self, name: &str, args: &[Expr], conditional: bool, span: Span) -> Option<Ty> {
        let tys: Vec<Option<Ty>> = args.iter().map(|a| self.expr(a)).collect();
        let consts: Vec<Option<i64>> = args.iter().map(|a| self.const_int(a)).collect();
        // Densities, mass functions and log CDFs take the outcome before `|`.
        let is_lpdf = ["_lpdf", "_lpmf", "_lcdf", "_lccdf"]
            .iter()
            .any(|suffix| name.ends_with(suffix));
        if conditional && !is_lpdf {
            self.err(
                span,
                format!("`|` separates the outcome in a density call; `{name}` is not one"),
            );
        }
        if is_lpdf && args.len() > 1 && !conditional {
            self.err(
                span,
                format!("write {name}(y | ...): the outcome is separated by `|`, as in Stan"),
            );
        }
        let tys: Vec<Ty> = tys.into_iter().collect::<Option<_>>()?;
        if self.jax_rules && !self.funs.contains_key(name) {
            for &i in jax::shape_args(name) {
                if let Some(a) = args.get(i) {
                    self.static_size(a, &format!("argument {} of {name}()", i + 1));
                }
            }
        }
        if let Some(f) = self.funs.get(name).cloned() {
            // A5: a shared function is checked once for the whole package,
            // so it cannot depend on one kernel's own functions.
            if self.in_shared && !f.shared {
                self.err(
                    span,
                    format!(
                        "a shared function can only call built-ins and other shared functions; \
                         `{name}` is this kernel's own function"
                    ),
                );
                return None;
            }
            if f.params.len() != tys.len() || f.params.iter().zip(&tys).any(|(p, t)| !p.accepts(t))
            {
                let want: Vec<String> = f.params.iter().map(|t| t.to_string()).collect();
                let got: Vec<String> = tys.iter().map(|t| t.to_string()).collect();
                self.err(
                    span,
                    format!(
                        "`{name}` takes ({}), got ({})",
                        want.join(", "),
                        got.join(", ")
                    ),
                );
                return None;
            }
            return Some(f.ret);
        }
        let batch_fn = self.reg.get(name).is_none() && self.reg.get_batches(name).is_some();
        let Some(entry) = self.reg.get(name).or_else(|| self.reg.get_batches(name)) else {
            self.err(span, format!("unknown function `{name}`"));
            return None;
        };
        let (sig, terminal) = match &entry.kind {
            Kind::Function { sig, terminal, .. } => (*sig, *terminal),
            Kind::Value { .. } => {
                self.err(span, format!("`{name}` is a value, not a function"));
                return None;
            }
        };
        let needs_chain = entry.needs_chain;
        if needs_chain && self.target_rules {
            if name.ends_with("_rng") {
                self.target_err(
                    span,
                    &format!("`{name}()` draws random numbers, which is not allowed"),
                    "a log density is deterministic; draws belong in a kernel",
                );
            } else {
                self.target_err(
                    span,
                    &format!("`{name}()` (the sampler's context)"),
                    "a target cannot evaluate itself or end a step; it only returns a log \
                     density",
                );
            }
            return None;
        }
        if batch_fn && !self.batches {
            self.err(span, self.batch_only(name));
            return None;
        }
        if self.batches && (FULL_DENSITY_FUNCTIONS.contains(&name) || name == "propose") {
            self.err(
                span,
                if name == "propose" {
                    "`propose()` in a `uses batches` kernel: its accept test would compare \
                     noisy batch estimates, which is not a valid Metropolis-Hastings step. \
                     help: end the step with move()"
                        .to_string()
                } else {
                    format!(
                        "`{name}()` reads the full data; a `uses batches` kernel reads the \
                         target through log_density_grad_batch(x)"
                    )
                },
            );
            return None;
        }
        if HESSIAN_FUNCTIONS.contains(&name) {
            self.uses_hessian = true;
        }
        if self.ctx == Ctx::Step {
            match name {
                "propose" => self.has_propose = true,
                "move" => self.has_move = true,
                _ => {}
            }
        }
        if name == "stat" {
            self.stat_call(args, span);
        }
        if name == "print" && self.jax_rules {
            self.warnings.push(LapError::new(
                &self.file,
                span,
                "print() is dropped on the JAX backend (it would need a host callback); it \
                 prints only on the CPU backend",
            ));
        }
        if name == "append" {
            self.append_call(args, span);
        }
        if terminal && self.ctx != Ctx::Step {
            self.err(
                span,
                format!("`{name}()` ends a step and is only allowed in step {{ }}"),
            );
        }
        self.chain_allowed(name, needs_chain, span);
        if matches!(name, "batch_multiply" | "batch_crossprod") {
            self.batch_lengths(name, args, span);
        }
        match sig(&tys, &consts, self.dim) {
            Ok(t) => Some(t),
            Err(m) => {
                // Rules shared by many functions write the name as `f`.
                let m = m
                    .replace("expected f(", &format!("expected {name}("))
                    .replace(" or f(", &format!(" or {name}("));
                self.err(span, format!("{name}: {m}"));
                None
            }
        }
    }

    /// `v[idx]` with an `array[] int idx`: in a target its arrays are the
    /// data, whose lengths are fixed, so JAX gathers with a static shape. A
    /// `: jax` kernel's arrays have a capacity and a changing length, so
    /// the result would have no fixed size there.
    fn multi_index(&mut self, span: Span) {
        if self.jax_rules && !self.target_rules {
            self.err(
                span,
                "v[idx] with an array of indices is not available in a `: jax` kernel: its \
                 arrays change length, and JAX needs a fixed size. It works in a target, and \
                 on the CPU backend. help: loop over the indices",
            );
        }
    }

    /// S10: two `array[N]` variables taken element by element, when both
    /// lengths are known here (others are compared when it runs).
    fn batch_lengths(&mut self, name: &str, args: &[Expr], span: Span) {
        let len = |e: &Expr| match &e.kind {
            ExprKind::Var(n) => self.lookup(n).and_then(|v| v.array_len),
            _ => None,
        };
        if let [a, b] = args {
            if let (Some(x), Some(y)) = (len(a), len(b)) {
                if x != y {
                    self.err(
                        span,
                        format!("{name}: the two arrays need the same length: {x} and {y}"),
                    );
                }
            }
        }
    }

    /// `append(a, x)` (E4): `a` must be a variable the kernel may write.
    /// The types are the registry's rule.
    fn append_call(&mut self, args: &[Expr], span: Span) {
        let Some(Expr {
            kind: ExprKind::Var(n),
            ..
        }) = args.first()
        else {
            self.err(
                span,
                "append(a, x) needs an array variable as its first argument",
            );
            return;
        };
        if let Some(v) = self.lookup(n) {
            if !v.writable {
                let what = v.what;
                self.err(
                    span,
                    format!("cannot append to `{n}`: it is a read-only {what}"),
                );
            } else if v.fixed_array {
                self.err(
                    span,
                    format!(
                        "cannot append to `{n}`: it is declared `array[N]`, with exactly N \
                         elements. help: declare it `array[<= N]` to grow it"
                    ),
                );
            }
        }
        let n = n.clone();
        self.warmup_write(&n, span);
    }

    /// `stat("name", v)` (E3): only in step, with a literal, well-formed
    /// name. The types are the registry's rule.
    fn stat_call(&mut self, args: &[Expr], span: Span) {
        if self.ctx != Ctx::Step {
            self.err(
                span,
                "stat() reports a statistic of the step and is only allowed in step { }",
            );
        }
        if let Some(Expr {
            kind: ExprKind::Str(n),
            span: nsp,
        }) = args.first()
        {
            if valid_stat_name(n) {
                self.stats.push((n.clone(), span));
            } else {
                self.err(
                    *nsp,
                    format!("`\"{n}\"` is not a statistic name: use letters, digits and `_`"),
                );
            }
        } else if let Some(e) = args.first() {
            self.err(
                e.span,
                "stat() takes the statistic's name as a string literal, e.g. stat(\"accept\", a)",
            );
        }
    }

    fn binop_ty(&mut self, op: BinOp, a: &Ty, b: &Ty, span: Span) -> Option<Ty> {
        let sym = op.symbol();
        let errors_before = self.errors.len();
        let num = |t: &Ty| matches!(t, Ty::Int | Ty::Real);
        let scal = |x: &Ty, y: &Ty| {
            if *x == Ty::Int && *y == Ty::Int {
                Ty::Int
            } else {
                Ty::Real
            }
        };
        let r = match op {
            BinOp::Or
            | BinOp::And
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge => (num(a) && num(b)).then_some(Ty::Int),
            BinOp::Mod | BinOp::IntDiv => (*a == Ty::Int && *b == Ty::Int).then_some(Ty::Int),
            BinOp::Pow if num(a) && num(b) => Some(Ty::Real),
            BinOp::Pow => {
                self.err(
                    span,
                    format!("`^` is not defined for {a} and {b}. help: `.^` raises each element"),
                );
                return None;
            }
            BinOp::ElPow => match (a, b) {
                (x, y) if num(x) && num(y) => Some(Ty::Real),
                (Ty::Vector(n), Ty::Vector(m)) => self.same(*n, *m, sym, span).map(Ty::Vector),
                (Ty::Matrix(r1, c1), Ty::Matrix(r2, c2)) => {
                    let r = self.same(*r1, *r2, sym, span)?;
                    Some(Ty::Matrix(r, self.same(*c1, *c2, sym, span)?))
                }
                (t @ (Ty::Vector(_) | Ty::Matrix(..)), s)
                | (s, t @ (Ty::Vector(_) | Ty::Matrix(..)))
                    if num(s) =>
                {
                    Some(t.clone())
                }
                _ => None,
            },
            BinOp::LDiv => match (a, b) {
                (Ty::Matrix(..), Ty::Vector(_) | Ty::Matrix(..)) => {
                    return self.builtin_ty("mdivide_left", &[a.clone(), b.clone()], sym, span)
                }
                _ => None,
            },
            BinOp::Add | BinOp::Sub => match (a, b) {
                (x, y) if num(x) && num(y) => Some(scal(x, y)),
                (Ty::Vector(n), Ty::Vector(m)) => self.same(*n, *m, sym, span).map(Ty::Vector),
                (Ty::Vector(n), s) | (s, Ty::Vector(n)) if num(s) => Some(Ty::Vector(*n)),
                (Ty::Matrix(r1, c1), Ty::Matrix(r2, c2)) => {
                    let r = self.same(*r1, *r2, sym, span)?;
                    Some(Ty::Matrix(r, self.same(*c1, *c2, sym, span)?))
                }
                (Ty::Matrix(r, c), s) | (s, Ty::Matrix(r, c)) if num(s) => Some(Ty::Matrix(*r, *c)),
                _ => None,
            },
            BinOp::Mul => {
                match (a, b) {
                    (x, y) if num(x) && num(y) => Some(scal(x, y)),
                    (s, t @ (Ty::Vector(_) | Ty::Matrix(_, _)))
                    | (t @ (Ty::Vector(_) | Ty::Matrix(_, _)), s)
                        if num(s) =>
                    {
                        Some(t.clone())
                    }
                    (Ty::Matrix(r, c), Ty::Vector(n)) => {
                        self.same(*c, *n, sym, span)?;
                        Some(Ty::Vector(*r))
                    }
                    (Ty::Matrix(r, c), Ty::Matrix(r2, c2)) => {
                        self.same(*c, *r2, sym, span)?;
                        Some(Ty::Matrix(*r, *c2))
                    }
                    (Ty::Vector(_), Ty::Vector(_)) => {
                        self.err(span, "vector * vector is not defined; use .* (elementwise) or dot_product(a, b)");
                        return None;
                    }
                    _ => None,
                }
            }
            BinOp::Div => match (a, b) {
                (x, y) if num(x) && num(y) => Some(scal(x, y)),
                (t @ (Ty::Vector(_) | Ty::Matrix(_, _)), s) if num(s) => Some(t.clone()),
                // S6: B / A is mdivide_right(B, A).
                (Ty::Matrix(..), Ty::Matrix(..)) => {
                    return self.builtin_ty("mdivide_right", &[a.clone(), b.clone()], sym, span)
                }
                _ => None,
            },
            BinOp::ElMul | BinOp::ElDiv => match (a, b) {
                (Ty::Vector(n), Ty::Vector(m)) => self.same(*n, *m, sym, span).map(Ty::Vector),
                (Ty::Matrix(r1, c1), Ty::Matrix(r2, c2)) => {
                    let r = self.same(*r1, *r2, sym, span)?;
                    Some(Ty::Matrix(r, self.same(*c1, *c2, sym, span)?))
                }
                (Ty::Vector(n), s) | (s, Ty::Vector(n)) if num(s) => Some(Ty::Vector(*n)),
                _ => None,
            },
        };
        if r.is_none() && self.errors.len() == errors_before {
            self.err(span, format!("`{sym}` is not defined for {a} and {b}"));
        }
        r
    }

    fn same(&mut self, a: Size, b: Size, sym: &str, span: Span) -> Option<Size> {
        if a.agrees(b) {
            Some(a.meet(b))
        } else {
            self.err(span, format!("size mismatch in `{sym}`: {a} and {b}"));
            None
        }
    }
}

fn is_terminal_stmt(s: &Stmt, reg: &Registry) -> bool {
    matches!(s, Stmt::Expr(Expr { kind: ExprKind::Call { name, .. }, .. })
        if matches!(reg.get(name).map(|e| &e.kind), Some(Kind::Function { terminal: true, .. })))
}

fn find_terminal(s: &Stmt, reg: &Registry) -> Option<Span> {
    if is_terminal_stmt(s, reg) {
        return Some(s.span());
    }
    match s {
        Stmt::Block(b) => b.stmts.iter().find_map(|x| find_terminal(x, reg)),
        Stmt::If { then, els, .. } => {
            find_terminal(then, reg).or_else(|| els.as_ref().and_then(|e| find_terminal(e, reg)))
        }
        Stmt::For { body, .. } | Stmt::While { body, .. } => find_terminal(body, reg),
        _ => None,
    }
}

fn always_returns(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Return(..) => true,
        Stmt::Block(b) => always_returns(&b.stmts),
        Stmt::If {
            then, els: Some(e), ..
        } => {
            always_returns(std::slice::from_ref(then.as_ref()))
                && always_returns(std::slice::from_ref(e.as_ref()))
        }
        _ => false,
    })
}

/// A statistic's name: letters, digits and `_`, not starting with a digit.
fn valid_stat_name(s: &str) -> bool {
    let mut c = s.chars();
    c.next()
        .is_some_and(|f| f.is_ascii_alphabetic() || f == '_')
        && c.all(|x| x.is_ascii_alphanumeric() || x == '_')
}

/// A numeric literal in a tag, possibly negated.
fn literal(e: &Expr) -> Option<f64> {
    match &e.kind {
        ExprKind::Real(x) => Some(*x),
        ExprKind::Int(i) => Some(*i as f64),
        ExprKind::Unary(UnOp::Neg, x) => literal(x).map(|v| -v),
        _ => None,
    }
}

/// The `_rng` call a scalar expression is built directly from: the call
/// itself, or the call scaled, shifted by a constant, negated or
/// parenthesized (`eps * std_normal_rng()`, `-normal_rng(0, s)`). Only
/// calls without arguments or with scalar arguments reach here as scalars.
fn scalar_rng_call(e: &Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Call { name, .. } if name.ends_with("_rng") => Some(name),
        ExprKind::Unary(_, x) => scalar_rng_call(x),
        ExprKind::Binary(BinOp::Mul | BinOp::Div, a, b) => {
            scalar_rng_call(a).or_else(|| scalar_rng_call(b))
        }
        _ => None,
    }
}

/// The value of a numeric literal, with any number of unary minus signs.
fn literal_number(e: &Expr) -> Option<f64> {
    match &e.kind {
        ExprKind::Int(i) => Some(*i as f64),
        ExprKind::Real(r) => Some(*r),
        ExprKind::Unary(UnOp::Neg, inner) => literal_number(inner).map(|v| -v),
        _ => None,
    }
}

fn show_number(v: f64) -> String {
    format!("{v}")
}

/// "a vector", "an array[] real", "an int".
fn with_article(t: &str) -> String {
    let an = t.starts_with(|c: char| "aeiou".contains(c));
    format!("{} {t}", if an { "an" } else { "a" })
}

#[cfg(test)]
mod tests {
    use super::super::parse::parse;
    use super::*;

    fn run(src: &str, dim: Option<usize>) -> Result<Checked, Vec<String>> {
        let k = parse("k.lapis", src).unwrap_or_else(|e| panic!("parse: {e}"));
        check("k.lapis", &k, dim, &Registry::standard())
            .map_err(|es| es.iter().map(|e| e.to_string()).collect())
    }

    /// The single error a file produces, as "line:col: message".
    fn one_error(src: &str, dim: Option<usize>) -> String {
        let es = run(src, dim).expect_err("should fail");
        assert_eq!(es.len(), 1, "expected one error, got {es:#?}");
        es[0].trim_start_matches("k.lapis:").to_string()
    }

    fn kernel(step: &str) -> String {
        format!("kernel k {{\n  tuning {{\n    real<lower=0> eps = 0.5;\n  }}\n  step {{\n{step}\n  }}\n}}\n")
    }

    const MALA: &str = r#"kernel mala {
  tuning {
    real<lower=0> eps = 1 @adapt(step_size, target_accept = 0.574);
    vector<lower=0>[dim] m = rep_vector(1, dim) @adapt(metric);
  }
  step {
    vector[dim] mu_fwd = q + 0.5 * eps^2 * m .* grad;
    vector[dim] q_new = mu_fwd + eps * sqrt(m) .* std_normal_rng(dim);
    (real lp_new, vector[dim] g_new) = log_density_grad(q_new);
    vector[dim] mu_bwd = q_new + 0.5 * eps^2 * m .* g_new;
    propose(q_new, normal_lpdf(q | mu_bwd, eps * sqrt(m)) - normal_lpdf(q_new | mu_fwd, eps * sqrt(m)));
  }
}
"#;

    #[test]
    fn a_valid_kernel_checks_with_and_without_dim() {
        for dim in [None, Some(10)] {
            let c = run(MALA, dim).unwrap_or_else(|e| panic!("{e:#?}"));
            assert_eq!(c.step_size, Some(0));
            assert_eq!(c.metric, Some(1));
            assert_eq!(c.target_accept, Some(0.574));
            assert_eq!(
                c.tuning[1].ty,
                Ty::Vector(dim.map_or(Size::Unknown, Size::Known))
            );
        }
    }

    #[test]
    fn branches_that_each_propose_are_fine() {
        let src = kernel("    if (lp > 0) {\n      propose(q, 0);\n    } else if (lp < -5) {\n      move(q);\n    } else {\n      { propose(q + eps, 1); }\n    }");
        run(&src, Some(3)).unwrap_or_else(|e| panic!("{e:#?}"));
    }

    // ---- uses batches (JAX step 9) -------------------------------------------

    fn batch_kernel(step: &str) -> String {
        format!("kernel k : jax uses batches {{\n  step {{\n{step}\n  }}\n}}\n")
    }

    /// `v[idx]` with an array of indices: fine in a CPU kernel, refused in
    /// a `: jax` kernel, whose arrays change length.
    #[test]
    fn multiple_indexing_is_for_the_cpu_and_targets() {
        let src = "kernel k {\n  state {\n    array[<= 4] int idx;\n  }\n  step {\n    \
                   append(idx, 1);\n    vector[size(idx)] x = q[idx];\n    propose(q, 0);\n  }\n}\n";
        let reg = Registry::standard();
        assert!(check("k", &parse("k.lapis", src).unwrap(), Some(2), &reg).is_ok());
        let jax = src.replace("kernel k {", "kernel k : jax {");
        let errs = check("k", &parse("k.lapis", &jax).unwrap(), Some(2), &reg).unwrap_err();
        assert!(
            errs.iter()
                .any(|e| e.to_string().contains("not available in a `: jax` kernel")),
            "{errs:?}"
        );
    }

    /// Rough edge 56: print() checks anywhere, and is a warning in a
    /// `: jax` kernel, where it is dropped.
    #[test]
    fn print_checks_and_warns_on_jax() {
        let src =
            "kernel k {\n  step {\n    print(\"q = \", q, 1, dim);\n    propose(q, 0);\n  }\n}\n";
        let c = check(
            "k",
            &parse("k.lapis", src).unwrap(),
            Some(2),
            &Registry::standard(),
        )
        .unwrap();
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        let jax = src.replace("kernel k {", "kernel k : jax {");
        let c = check(
            "k",
            &parse("k.lapis", &jax).unwrap(),
            Some(2),
            &Registry::standard(),
        )
        .unwrap();
        assert!(
            c.warnings.iter().any(|w| w
                .to_string()
                .contains("print() is dropped on the JAX backend")),
            "{:?}",
            c.warnings
        );
        let bad = src.replace("print(\"q = \", q, 1, dim)", "print()");
        assert!(check(
            "k",
            &parse("k.lapis", &bad).unwrap(),
            Some(2),
            &Registry::standard()
        )
        .is_err());
    }

    /// Rough edge 55: the shipped population kernels check.
    #[test]
    fn the_shipped_population_kernels_check() {
        for (name, src) in crate::builtin_kernels::POPULATION_KERNELS {
            let k = parse(&format!("{name}.lapis"), src).unwrap();
            let c = check(name, &k, Some(4), &Registry::standard())
                .unwrap_or_else(|e| panic!("{name}: {e:#?}"));
            assert!(c.uses_population, "{name}");
        }
    }

    #[test]
    fn the_built_in_sg_kernels_check() {
        for (name, src) in crate::builtin_kernels::JAX_KERNELS {
            let k = parse(&format!("{name}.lapis"), src).unwrap();
            let c = check(name, &k, Some(4), &Registry::standard())
                .unwrap_or_else(|e| panic!("{name}: {e:#?}"));
            assert!(c.uses_batches, "{name}");
        }
    }

    #[test]
    fn a_batch_kernel_reads_its_batch() {
        let src = batch_kernel(
            "    real r = 1.0 * data_size / batch_size;\n    (real l, vector[dim] g) = log_density_grad_batch(q + r * grad);\n    move(q);",
        );
        assert!(run(&src, Some(3)).unwrap().uses_batches);
    }

    /// S11: `init { }` is on a batch too, so the batch context is there and
    /// the full data is not.
    #[test]
    fn a_batch_kernels_init_is_on_a_batch() {
        let src = |init: &str| {
            format!(
                "kernel k : jax uses batches {{\n  state {{ real s; }}\n  init {{\n{init}\n  }}\n  \
                 step {{ move(q); }}\n}}\n"
            )
        };
        run(
            &src("    (real l, vector[dim] g) = log_density_grad_batch(q);\n    s = l * batch_size / data_size;"),
            Some(3),
        )
        .unwrap();
        let es = run(&src("    s = log_density(q);"), Some(3)).unwrap_err();
        assert!(
            es.iter()
                .any(|e| e.contains("`log_density()` reads the full data")),
            "{es:#?}"
        );
    }

    #[test]
    fn batch_rules() {
        for (src, want) in [
            (
                kernel("    (real l, vector[dim] g) = log_density_grad_batch(q);\n    move(q);"),
                "`log_density_grad_batch` is only defined in a kernel that `uses batches`",
            ),
            (
                batch_kernel("    real l = log_density(q);\n    move(q);"),
                "`log_density()` reads the full data",
            ),
            (
                batch_kernel("    propose(q, 0);"),
                "`propose()` in a `uses batches` kernel",
            ),
            (
                batch_kernel("    int batch_size = 3;\n    move(q);"),
                "`batch_size` is the batch context's",
            ),
            (
                "kernel k uses batches {\n  step {\n    move(q);\n  }\n}\n".to_string(),
                "uses batches, which only the JAX backend runs",
            ),
        ] {
            let es = run(&src, Some(3)).expect_err(&src);
            assert!(es.iter().any(|e| e.contains(want)), "{src}: {es:#?}");
        }
    }

    // ---- types and sizes ---------------------------------------------------

    #[test]
    fn type_mismatch() {
        let e = one_error(&kernel("    real x = q;\n    move(q);"), None);
        assert_eq!(e, "6:14: `x` is real, but this is vector");
    }

    #[test]
    fn size_mismatch_with_dim_bound() {
        let src = kernel("    vector[3] v = rep_vector(0, 3);\n    move(q + v);");
        let e = one_error(&src, Some(10));
        assert_eq!(e, "7:10: size mismatch in `+`: 10 and 3");
        // Without dim the sizes are only known at run time: no error.
        run(&src, None).unwrap();
    }

    #[test]
    fn vector_times_vector_is_explained() {
        let e = one_error(&kernel("    move(q * grad);"), None);
        assert_eq!(
            e,
            "6:10: vector * vector is not defined; use .* (elementwise) or dot_product(a, b)"
        );
    }

    #[test]
    fn unknown_names_and_bad_builtin_arguments() {
        assert_eq!(
            one_error(&kernel("    move(q + foo);"), None),
            "6:14: unknown name `foo`"
        );
        assert_eq!(
            one_error(&kernel("    move(bar(q));"), None),
            "6:10: unknown function `bar`"
        );
        assert_eq!(
            one_error(&kernel("    real s = sum(1.5);\n    move(q);"), None),
            "6:14: sum: expected sum(vector v) or sum(matrix m), got (real)"
        );
    }

    #[test]
    fn density_calls_use_the_bar() {
        assert_eq!(
            one_error(
                &kernel("    real a = normal_lpdf(q, q, 1);\n    move(q);"),
                None
            ),
            "6:14: write normal_lpdf(y | ...): the outcome is separated by `|`, as in Stan"
        );
        assert_eq!(
            one_error(
                &kernel("    real a = dot_product(q | q);\n    move(q);"),
                None
            ),
            "6:14: `|` separates the outcome in a density call; `dot_product` is not one"
        );
    }

    #[test]
    fn tuning_values_are_read_only() {
        assert_eq!(
            one_error(&kernel("    eps = 1;\n    move(q);"), None),
            "6:5: `eps` is a tuning value and cannot be assigned; adaptation and --set change tuning values"
        );
        assert_eq!(
            one_error(&kernel("    q = q;\n    move(q);"), None),
            "6:5: `q` is a built-in and cannot be assigned"
        );
    }

    #[test]
    fn no_shadowing() {
        assert_eq!(
            one_error(&kernel("    real eps = 1;\n    move(q);"), None),
            "6:5: `eps` is already declared as a tuning value at 3:5"
        );
        assert_eq!(
            one_error(&kernel("    real lp = 1;\n    move(q);"), None),
            "6:5: `lp` is a built-in and cannot be redeclared"
        );
        assert_eq!(
            one_error(&kernel("    real normal_rng = 1;\n    move(q);"), None),
            "6:5: `normal_rng` is a built-in and cannot be redeclared"
        );
    }

    /// A library function's name is free for a kernel's own function or
    /// variable (which then wins), so growing the library never breaks a
    /// published kernel: laplace-langevin's barker defines log1p_exp.
    #[test]
    fn library_function_names_may_be_reused() {
        let src = "kernel k {\n  functions {\n    real log1p_exp(real x) {\n      return x;\n    }\n  }\n  step {\n    real e = log1p_exp(1);\n    real max = e + pi();\n    propose(q, max);\n  }\n}\n";
        assert!(run(src, None).is_ok(), "{:?}", run(src, None).err());
        let src = "kernel k {\n  functions {\n    real propose(real x) {\n      return x;\n    }\n  }\n  step {\n    move(q);\n  }\n}\n";
        assert!(run(src, None).is_err());
    }

    #[test]
    fn the_math_library_type_checks() {
        let ok = [
            "real a = inv_logit(1) + log1p_exp(q[1]) - log1m_exp(-1) + log_diff_exp(2, 1);",
            "vector[dim] v = log1p_exp(q) .* inv_logit(grad) + fmax(q, 0) - fmin(0, q);",
            "real b = log_sum_exp(q) + log_sum_exp(1, 2.5) + max(q) + min(1, 2) + mean(q);",
            "real c = norm2(q) + dot_self(grad) + squared_distance(q, grad) + sum(softmax(q));",
            "vector[dim] w = log_softmax(q) + abs(q) + inv(q) + inv_sqrt(q) + inv_square(q) + tanh(q);",
            "real d = expm1(1) + log1p(1) + log1m(0.5) + logit(0.5) + log_inv_logit(1) + log1m_inv_logit(1);",
            "real f = is_inf(lp) + is_nan(lp) + e() + negative_infinity() + positive_infinity();",
        ];
        for stmt in ok {
            let src = kernel(&format!("    {stmt}\n    move(q);"));
            assert!(
                run(&src, Some(3)).is_ok(),
                "{stmt}: {:?}",
                run(&src, Some(3)).err()
            );
        }
        assert_eq!(
            one_error(&kernel("    real a = mean(1);\n    move(q);"), None),
            "6:14: mean: expected mean(vector x) or mean(matrix x), got (int)"
        );
    }

    // ---- terminals -----------------------------------------------------------

    #[test]
    fn step_without_a_terminal() {
        assert_eq!(
            one_error(&kernel("    real x = 1;"), None),
            "5:8: step { } never calls propose()/move(): every step must end in exactly one"
        );
    }

    #[test]
    fn a_path_without_a_terminal() {
        assert_eq!(
            one_error(
                &kernel("    if (lp > 0) {\n      propose(q, 0);\n    }"),
                None
            ),
            "5:8: some path through step { } ends without propose()/move()"
        );
    }

    #[test]
    fn two_terminals_on_one_path() {
        assert_eq!(
            one_error(&kernel("    propose(q, 0);\n    move(q);"), None),
            "7:5: a second propose()/move() on this path: every path through step { } must end in exactly one"
        );
        // ... including after an if whose branch already proposed.
        assert_eq!(
            one_error(&kernel("    if (lp > 0) move(q);\n    propose(q, 0);"), None),
            "7:5: a second propose()/move() on this path: every path through step { } must end in exactly one"
        );
    }

    #[test]
    fn statement_after_a_terminal() {
        assert_eq!(
            one_error(&kernel("    move(q);\n    real x = 1;"), None),
            "7:5: this statement can run after propose()/move(), which must be the last thing a step does"
        );
    }

    #[test]
    fn terminal_inside_a_loop() {
        let es = run(&kernel("    for (i in 1:3) {\n      move(q);\n    }"), None).unwrap_err();
        assert!(
            es.iter()
                .any(|e| e.contains(":7:7: propose()/move() inside a loop")),
            "{es:#?}"
        );
    }

    #[test]
    fn break_and_continue_need_a_loop() {
        assert_eq!(
            one_error(&kernel("    break;\n    move(q);"), None),
            "6:5: `break` is only allowed inside a `for` or `while` loop"
        );
        assert_eq!(
            one_error(&kernel("    if (lp > 0) { continue; }\n    move(q);"), None),
            "6:19: `continue` is only allowed inside a `for` or `while` loop"
        );
        // After a loop ends, its body's depth no longer counts.
        assert_eq!(
            one_error(
                &kernel("    while (lp > 0) { break; }\n    break;\n    move(q);"),
                None
            ),
            "7:5: `break` is only allowed inside a `for` or `while` loop"
        );
        // A function body is not inside the caller's loop.
        let src = "kernel k {\n  functions {\n    void f() { break; }\n  }\n  step {\n    for (i in 1:2) f();\n    move(q);\n  }\n}\n";
        assert_eq!(
            one_error(src, None),
            "3:16: `break` is only allowed inside a `for` or `while` loop"
        );
    }

    #[test]
    fn break_and_continue_inside_loops_check() {
        // Nested loops, `while (1)`, and inside an if or a block in a loop;
        // in step and in functions.
        let src = kernel(
            "    for (i in 1:dim) {\n      for (j in 1:dim) {\n        if (j > i) break;\n        { continue; }\n      }\n      if (i == 2) continue; else break;\n    }\n    int n = 0;\n    while (1) {\n      n += 1;\n      if (n > 3) break;\n    }\n    move(q);",
        );
        run(&src, None).unwrap_or_else(|e| panic!("{e:#?}"));
        let src = "kernel k {\n  functions {\n    int first_over(real x) {\n      int i = 0;\n      while (1) {\n        i += 1;\n        if (i * i > x) break;\n      }\n      return i;\n    }\n  }\n  step {\n    int n = first_over(10);\n    move(q);\n  }\n}\n";
        run(src, None).unwrap_or_else(|e| panic!("{e:#?}"));
    }

    #[test]
    fn break_does_not_change_the_terminal_rule() {
        // A loop that may break is still not a terminal: the one after it is.
        run(
            &kernel(
                "    for (i in 1:dim) {\n      if (q[i] > 0) break;\n    }\n    propose(q, 0);",
            ),
            None,
        )
        .unwrap_or_else(|e| panic!("{e:#?}"));
        // ... and an if whose branches each end in one is fine around it.
        run(
            &kernel("    if (lp > 0) {\n      while (1) { break; }\n      move(q);\n    } else {\n      for (i in 1:2) continue;\n      propose(q, 0);\n    }"),
            None,
        )
        .unwrap_or_else(|e| panic!("{e:#?}"));

        // A terminal followed by `break` is still a terminal inside a loop,
        // even in `while (1)`: the rule is about where it is, not about
        // whether the loop runs exactly once.
        for (step, at) in [
            ("    while (1) {\n      propose(q, 0);\n      break;\n    }", "7:7"),
            ("    for (i in 1:dim) {\n      if (i == 1) {\n        move(q);\n        break;\n      }\n    }", "8:9"),
            ("    for (i in 1:2) {\n      for (j in 1:2) {\n        move(q);\n        break;\n      }\n      break;\n    }", "8:9"),
        ] {
            let es = run(&kernel(step), None).unwrap_err();
            assert!(
                es.iter().any(|e| e
                    .contains(&format!(":{at}: propose()/move() inside a loop"))),
                "{step}\n{es:#?}"
            );
        }
        // Nor does `continue` after one, with the real terminal after the loop.
        let es = run(
            &kernel("    for (i in 1:2) {\n      move(q);\n      continue;\n    }\n    move(q);"),
            None,
        )
        .unwrap_err();
        assert!(
            es.iter()
                .any(|e| e.contains(":7:7: propose()/move() inside a loop")),
            "{es:#?}"
        );
    }

    #[test]
    fn terminal_outside_step() {
        let src = "kernel k {\n  init {\n    move(q);\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "3:5: `move()` ends a step and is only allowed in step { }"
        );
        let src = "kernel k {\n  functions {\n    void f(vector x) { propose(x, 0); }\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "3:24: `propose()` ends a step and is only allowed in step { }"
        );
    }

    #[test]
    fn return_in_step() {
        assert_eq!(
            one_error(&kernel("    return;\n    move(q);"), None),
            "6:5: `return` is only allowed in functions; a step ends with propose()/move()"
        );
    }

    // ---- @adapt --------------------------------------------------------------

    #[test]
    fn adapt_only_on_tuning() {
        let src = "kernel k {\n  state {\n    real s = 1 @adapt(step_size);\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "3:16: @adapt(...) is only allowed on tuning declarations"
        );
        assert_eq!(
            one_error(
                &kernel("    real x = 1 @adapt(step_size);\n    move(q);"),
                None
            ),
            "6:16: @adapt(...) is only allowed on tuning declarations"
        );
    }

    #[test]
    fn step_size_tag_needs_a_target() {
        let src = "kernel k {\n  tuning {\n    real eps = 1 @adapt(step_size);\n  }\n  step { move(q); }\n}\n";
        let e = one_error(src, None);
        assert!(
            e.starts_with(
                "3:18: @adapt(step_size) needs the kernel's objective: a default acceptance target"
            ),
            "{e}"
        );
        assert!(e.contains("stat = \"name\", target = x, increases = true|false"));
    }

    fn adapt_kernel(tag: &str, step: &str) -> String {
        format!(
            "kernel k {{\n  tuning {{\n    real<lower=0> eps = 0.5 @adapt(step_size{tag});\n  }}\n  step {{\n{step}\n  }}\n}}\n"
        )
    }

    /// E3: the long form, and `target_accept` as its shorthand.
    #[test]
    fn step_size_objectives() {
        let obj = |tag: &str, step: &str| {
            let src = adapt_kernel(tag, step);
            let k = super::super::parse::parse("k.lapis", &src).unwrap();
            let c = check("k.lapis", &k, None, &Registry::standard()).unwrap();
            (c.step_objective.unwrap(), c.target_accept, c.stats)
        };
        let accept = StepObjective {
            stat: "accept".into(),
            target: 0.6,
            increases: false,
            gain: 1.0,
        };
        // Shorthand and long form are the same objective.
        assert_eq!(
            obj(", target_accept = 0.6", "    propose(q, 0);"),
            (accept.clone(), Some(0.6), vec![])
        );
        assert_eq!(
            obj(", stat = \"accept\", target = 0.6", "    propose(q, 0);"),
            (accept.clone(), Some(0.6), vec![])
        );
        // move() reporting its own acceptance (Q24's way out).
        assert_eq!(
            obj(
                ", target_accept = 0.6",
                "    stat(\"accept\", 0.5);\n    move(q);"
            ),
            (accept, Some(0.6), vec!["accept".into()])
        );
        // An increasing statistic, reported more than once.
        let (o, ta, stats) = obj(
            ", stat = \"energy_err\", target = 5e-4, increases = true",
            "    stat(\"energy_err\", 1);\n    stat(\"energy_err\", 2);\n    stat(\"other\", 0);\n    move(q);",
        );
        assert_eq!(
            o,
            StepObjective {
                stat: "energy_err".into(),
                target: 5e-4,
                increases: true,
                gain: 0.25,
            }
        );
        // Q31: an explicit gain, on either form.
        let g = |tag: &str| obj(tag, "    stat(\"e\", 1);\n    propose(q, 0);").0.gain;
        assert_eq!(g(", target_accept = 0.6, gain = 0.5"), 0.5);
        assert_eq!(
            g(", stat = \"e\", target = 1, increases = true, gain = 1"),
            1.0
        );
        assert_eq!(ta, None, "not an acceptance target");
        assert_eq!(stats, ["energy_err", "other"]);
    }

    #[test]
    fn step_size_objective_errors() {
        let e = |tag: &str, step: &str| one_error(&adapt_kernel(tag, step), None);
        let p = "    propose(q, 0);";
        // Q24: move() with an acceptance target and no stat("accept").
        let m = e(", target_accept = 0.6", "    move(q);");
        assert!(
            m.starts_with(
                "3:29: this kernel ends in move(), which reports no acceptance probability"
            ),
            "{m}"
        );
        assert!(m.contains("stat(\"accept\", a)"));
        let m = e(
            ", target_accept = 0.6",
            "    if (lp > 0) { propose(q, 0); } else { stat(\"x\", 1); move(q); }",
        );
        assert!(
            m.contains("move() on some paths and propose() on others"),
            "{m}"
        );
        // The named statistic must be reported.
        assert_eq!(
            e(", stat = \"energy\", target = 1, increases = true", p),
            "3:29: @adapt(step_size, stat = \"energy\"): step { } never reports stat(\"energy\", ...)"
        );
        // propose() already reports "accept".
        assert_eq!(
            e(", target_accept = 0.6", "    stat(\"accept\", 1);\n    propose(q, 0);"),
            "6:5: propose() already reports the acceptance probability as \"accept\"; give this statistic another name"
        );
        // Argument shapes.
        let m = e(", target_accept = 0.6, target = 0.5", p);
        assert!(
            m.starts_with("3:") && m.contains("write either target_accept = x or stat"),
            "{m}"
        );
        assert!(e(", stat = \"e\", increases = true", p)
            .contains("needs target = <the value to aim for>"));
        assert!(e(
            ", stat = \"e\", target = 1",
            "    stat(\"e\", 1);\n    propose(q, 0);"
        )
        .contains("needs increases = true"));
        assert!(e(
            ", stat = \"e\", target = 0, increases = true",
            "    stat(\"e\", 1);\n    propose(q, 0);"
        )
        .contains("target must be a positive number"));
        assert!(e(", stat = \"accept\", target = 2", p)
            .contains("target must be a number strictly between 0 and 1"));
        assert!(e(", stat = \"accept\", target = 0.5, increases = true", p)
            .contains("falls as the step size grows"));
        assert!(e(
            ", stat = \"e\", target = 1, increases = yes",
            "    stat(\"e\", 1);\n    propose(q, 0);"
        )
        .contains("increases must be true or false"));
        assert!(e(", stat = energy, target = 1, increases = true", p).contains("name in quotes"));
        assert!(e(", stat = \"a b\", target = 1, increases = true", p)
            .contains("is not a statistic name"));
        assert!(e(", goal = 1", p).contains("not `goal`"));
        for bad in ["0", "-1", "x"] {
            let m = e(&format!(", target_accept = 0.5, gain = {bad}"), p);
            assert!(m.contains("gain must be a positive number"), "{m}");
        }
        assert!(e(", target_accept = 0.5, target_accept = 0.6", p).contains("given twice"));
    }

    #[test]
    fn stat_calls() {
        let e = |src: &str| one_error(src, None);
        // Only in step.
        let src = "kernel k {\n  functions {\n    void f() { stat(\"x\", 1); }\n  }\n  step { propose(q, 0); }\n}\n";
        assert!(e(src).contains("only allowed in step { }"), "{}", e(src));
        // A literal name, a real value.
        assert!(e(&kernel("    stat(\"x\", q);\n    propose(q, 0);",))
            .contains("stat: expected stat(\"name\", real value)"));
        assert!(e(&kernel("    stat(\"1x\", 1);\n    propose(q, 0);"))
            .contains("is not a statistic name"));
        // A string is nothing but a name.
        assert!(e(&kernel("    real x = \"a\";\n    propose(q, 0);")).contains("string"));
    }

    /// Extensions A4 (E4): growable arrays, `@warmup`, `is_warmup`,
    /// `iteration`.
    #[test]
    fn warmup_state_and_arrays() {
        let ok = |src: &str| {
            let c = run(src, Some(3)).unwrap_or_else(|e| panic!("{e:?}"));
            c.warmup_fields
        };
        let src = "kernel k {\n  state {\n    array[] vector[dim] a @warmup;\n    real s @warmup;\n    int n;\n  }\n  step {\n    array[] array[] real xs;\n    array[] real x;\n    append(x, 1);\n    append(xs, x);\n    real y = xs[1, 1] + x[size(x)];\n    vector[dim] v = a[1];\n    real w = a[1, 2];\n    if (is_warmup == 1 && iteration > 1) {\n      append(a, q);\n      s = y + w;\n    }\n    n = size(a);\n    propose(q + v, 0);\n  }\n}\n";
        assert_eq!(ok(src), ["a", "s"]);
        // Functions take and return arrays.
        let src = "kernel k {\n  functions {\n    array[] real two(array[] real a) {\n      array[] real b = a;\n      append(b, 2);\n      return b;\n    }\n  }\n  step {\n    array[] real a;\n    a = two(a);\n    propose(q, a[1]);\n  }\n}\n";
        assert!(ok(src).is_empty());

        let e = |src: &str| one_error(src, None);
        assert!(e(&kernel("    real x @warmup;\n    propose(q, 0);"))
            .contains("@warmup is only allowed on state fields"));
        let src = "kernel k {\n  tuning {\n    real eps = 1 @warmup;\n  }\n  step { propose(q, 0); }\n}\n";
        assert!(
            e(src).contains("tuning values are never written"),
            "{}",
            e(src)
        );
        let src =
            "kernel k {\n  tuning {\n    array[] real eps;\n  }\n  step { propose(q, 0); }\n}\n";
        let all = format!("{:?}", run(src, None).unwrap_err());
        assert!(all.contains("cannot be an array"), "{all}");
        assert!(
            e(&kernel("    array[] real<lower=0> x;\n    propose(q, 0);"))
                .contains("cannot have bounds")
        );
        assert!(e(&kernel(
            "    array[] vector[dim] x;\n    append(x, 1.0);\n    propose(q, 0);"
        ))
        .contains("append: a holds vector, x is real"));
        assert!(e(&kernel(
            "    array[] array[] real x;\n    append(x[1], 1.0);\n    propose(q, 0);"
        ))
        .contains("needs an array variable"));
        assert!(e(&kernel("    append(q, 1.0);\n    propose(q, 0);")).contains("append"));
        // No promotion of a whole array.
        assert!(e(&kernel(
            "    array[] int i;\n    array[] real r = i;\n    propose(q, 0);"
        ))
        .contains("array[] int"));
        // Reserved: a kernel cannot declare them.
        assert!(e(&kernel("    int iteration = 1;\n    propose(q, 0);")).contains("iteration"));
        // Not in a tuning default (no chain there).
        let src = "kernel k {\n  tuning {\n    real eps = iteration;\n  }\n  step { propose(q, 0); }\n}\n";
        assert!(e(src).contains("iteration"), "{}", e(src));
    }

    /// Q33: a write to a `@warmup` field outside `if (is_warmup)` is a
    /// warning; the kernel still checks.
    #[test]
    fn unguarded_warmup_writes_warn() {
        let warnings = |step: &str| {
            let src = format!(
                "kernel k {{\n  state {{\n    array[<= 100] vector[dim] a @warmup;\n    real s @warmup;\n    real t;\n  }}\n  step {{\n{step}\n    propose(q, 0);\n  }}\n}}\n"
            );
            let c = run(&src, None).unwrap_or_else(|e| panic!("{e:?}"));
            c.warnings
                .iter()
                .map(|w| format!("{}:{} {}", w.span.line, w.span.col, w.message))
                .collect::<Vec<_>>()
        };
        // Guarded, in any branch of an if or while mentioning is_warmup.
        for ok in [
            "    if (is_warmup) {\n      append(a, q);\n      s = 1;\n    }",
            "    if (is_warmup == 1 && iteration % 10 == 0) s += 1;",
            "    if (!is_warmup) { t = 1; } else { (s, t) = (1.0, 2.0); }",
            "    while (is_warmup && size(a) < 5) append(a, q);",
            "    t = 2;",
        ] {
            assert_eq!(warnings(ok), Vec::<String>::new(), "{ok}");
        }
        let w = warnings("    append(a, q);\n    s = 1;\n    if (t > 0) {\n      s += t;\n      (s, t) = (1.0, 2.0);\n    }");
        assert_eq!(w.len(), 4, "{w:#?}");
        assert!(
            w[0].starts_with("8:5 `a` is a @warmup field written outside `if (is_warmup)`"),
            "{w:#?}"
        );
        assert!(w[1].starts_with("9:5 `s`"));
        assert!(w[2].starts_with("11:7 `s`"));
        assert!(w[3].starts_with("12:8 `s`"));
        // init may write it; there is no warning outside step.
        let src = "kernel k {\n  state {\n    real s @warmup;\n  }\n  init {\n    s = 1;\n  }\n  step {\n    propose(q, s);\n  }\n}\n";
        assert!(run(src, None).unwrap().warnings.is_empty());
    }

    #[test]
    fn adapt_tag_must_be_known() {
        let src = "kernel k {\n  tuning {\n    real eps = 1 @adapt(stepsize);\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "3:18: unknown @adapt tag `stepsize`: expected step_size, metric or trajectory_length"
        );
    }

    /// E6: `@adapt(trajectory_length, from = "ess", factor = x)`.
    #[test]
    fn trajectory_length_tag() {
        let src = |tag: &str, ty: &str| {
            format!(
                "kernel k {{\n  tuning {{\n    real eps = 1 @adapt(step_size, stat = \"e\", target = 1, increases = true);\n    {ty} L = 1 {tag};\n  }}\n  step {{\n    stat(\"e\", 1);\n    move(q);\n  }}\n}}\n"
            )
        };
        let ok = run(
            &src("@adapt(trajectory_length, from = \"ess\")", "real"),
            None,
        )
        .unwrap();
        assert_eq!(ok.trajectory_length, Some((1, DEFAULT_LENGTH_FACTOR)));
        let ok = run(
            &src(
                "@adapt(trajectory_length, from = \"ess\", factor = 0.25)",
                "real",
            ),
            None,
        )
        .unwrap();
        assert_eq!(ok.trajectory_length, Some((1, 0.25)));
        for (tag, ty, msg) in [
            ("@adapt(trajectory_length)", "real", "4:16: @adapt(trajectory_length) needs from = \"ess\" (the rule that sets it)"),
            (
                "@adapt(trajectory_length, from = \"acf\")",
                "real",
                "4:49: from = \"ess\" is the only rule: L from the effective sample size of the last warmup draws",
            ),
            (
                "@adapt(trajectory_length, from = \"ess\", factor = -1)",
                "real",
                "4:65: factor must be a positive number (BlackJAX's l_factor)",
            ),
            (
                "@adapt(trajectory_length, from = \"ess\", jitter = 1)",
                "real",
                "4:65: @adapt(trajectory_length) takes from and factor; not `jitter`",
            ),
            (
                "@adapt(trajectory_length, from = \"ess\")",
                "int",
                "4:15: @adapt(trajectory_length) needs a real, `L` is int",
            ),
        ] {
            assert_eq!(one_error(&src(tag, ty), None), msg, "{tag}");
        }
        // L = factor * step size * tau: no step size, no rule.
        let src = "kernel k {\n  tuning {\n    real L = 1 @adapt(trajectory_length, from = \"ess\");\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "3:16: @adapt(trajectory_length) sets L = factor * step size * the warmup draws' \
             autocorrelation time, so the kernel needs an @adapt(step_size) value"
        );
        let src = "kernel k {\n  tuning {\n    real eps = 1 @adapt(step_size, target_accept = 0.5);\n    real L = 1 @adapt(trajectory_length, from = \"ess\");\n    real M = 1 @adapt(trajectory_length, from = \"ess\");\n  }\n  step { propose(q, 0); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "5:16: only one tuning value may be tagged @adapt(trajectory_length)"
        );
    }

    /// Extensions A1 (E1): a `matrix[dim, dim]` @adapt(metric) is a dense
    /// inverse metric, and the context `metric` takes its type.
    #[test]
    fn dense_metric_tag() {
        let src = "kernel k {\n  tuning {\n    real<lower=0> eps = 0.5 @adapt(step_size, target_accept = 0.234);\n    matrix[dim, dim] S = identity_matrix(dim) @adapt(metric);\n  }\n  step {\n    matrix[dim, dim] L = cholesky_decompose(metric);\n    propose(q + eps * L * std_normal_rng(dim), 0);\n  }\n}\n";
        for dim in [Some(3), None] {
            let c = run(src, dim).unwrap();
            assert_eq!(c.metric, Some(1));
            assert!(c.metric_dense);
        }
        // no default: the identity (checked at run time), like all ones for a vector
        let src = "kernel k {\n  tuning {\n    matrix[dim, dim] S @adapt(metric);\n  }\n  step { move(q); }\n}\n";
        assert!(run(src, Some(2)).unwrap().metric_dense);
        // a diagonal tag keeps the vector context
        let src = "kernel k {\n  tuning {\n    vector[dim] m = rep_vector(1, dim) @adapt(metric);\n  }\n  step { move(q + metric .* q); }\n}\n";
        assert!(!run(src, Some(2)).unwrap().metric_dense);
        // ...and the dense context is a matrix: elementwise with a vector is an error
        let src = "kernel k {\n  tuning {\n    matrix[dim, dim] S = identity_matrix(dim) @adapt(metric);\n  }\n  step { move(q + metric .* q); }\n}\n";
        let e = one_error(src, Some(2));
        assert!(e.starts_with("5:"), "{e}");
        // leapfrog takes either form
        let lf = |m: &str| {
            format!("kernel k {{\n  tuning {{\n    {m} @adapt(metric);\n  }}\n  step {{\n    (vector[dim] q1, vector[dim] p1, real lp1, vector[dim] g1) = leapfrog(q, std_normal_rng(dim), 0.1, 3, metric);\n    move(q1);\n  }}\n}}\n")
        };
        run(&lf("matrix[dim, dim] S = identity_matrix(dim)"), Some(3)).unwrap();
        run(&lf("vector[dim] m = rep_vector(1, dim)"), Some(3)).unwrap();
    }

    #[test]
    fn adapt_tag_types() {
        let src = "kernel k {\n  tuning {\n    vector[dim] eps = rep_vector(1, dim) @adapt(step_size, target_accept = 0.5);\n  }\n  step { propose(q, 0); }\n}\n";
        assert_eq!(
            one_error(src, Some(4)),
            "3:42: @adapt(step_size) needs a real, `eps` is vector[4]"
        );
        let src = "kernel k {\n  tuning {\n    vector[3] m = rep_vector(1, 3) @adapt(metric);\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, Some(4)),
            "3:36: @adapt(metric) needs a vector[dim] (diagonal) or a matrix[dim, dim] (dense), `m` is vector[3]"
        );
        let src = "kernel k {\n  tuning {\n    matrix[dim, 2] m = rep_matrix(0, dim, 2) @adapt(metric);\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, Some(4)),
            "3:46: @adapt(metric) needs a vector[dim] (diagonal) or a matrix[dim, dim] (dense), `m` is matrix[4, 2]"
        );
        let src = "kernel k {\n  tuning {\n    real a = 1 @adapt(step_size, target_accept = 1.5);\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "3:50: target_accept must be a number strictly between 0 and 1"
        );
        let src = "kernel k {\n  tuning {\n    real a = 1 @adapt(step_size, target_accept = 0.5);\n    real b = 1 @adapt(step_size, target_accept = 0.5);\n  }\n  step { propose(q, 0); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "4:16: only one tuning value may be tagged @adapt(step_size)"
        );
    }

    #[test]
    fn tuning_defaults_cannot_use_the_chain() {
        let src = "kernel k {\n  tuning {\n    real eps = lp;\n  }\n  step { move(q); }\n}\n";
        assert!(one_error(src, None).starts_with("3:16: `lp` needs a running chain"));
        let src = "kernel k {\n  tuning {\n    real eps = std_normal_rng();\n  }\n  step { move(q); }\n}\n";
        assert!(one_error(src, None).starts_with("3:16: `std_normal_rng` needs a running chain"));
        let src = "kernel k {\n  tuning {\n    real eps;\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "3:5: tuning value `eps` needs a default (`= ...`); --set can override it"
        );
    }

    #[test]
    fn a_tuning_default_outside_its_own_bounds_is_an_error() {
        let src =
            "kernel k {\n  tuning {\n    real<lower=0> eps = -1;\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "3:25: the default -1 of `eps` is below its own lower bound 0"
        );
        let src = "kernel k {\n  tuning {\n    real<lower=0, upper=1> a = 1.5;\n  }\n  step { move(q); }\n}\n";
        assert!(one_error(src, None).contains("is above its own upper bound 1"));
        let src = "kernel k {\n  tuning {\n    real<lower=0, upper=1> a = 1;\n  }\n  step { move(q); }\n}\n";
        assert!(run(src, None).is_ok());
    }

    // ---- structure -------------------------------------------------------------

    #[test]
    fn missing_and_duplicate_sections() {
        assert_eq!(
            one_error("kernel k {\n  tuning { }\n}\n", None),
            "1:1: kernel `k` has no `step { }` block"
        );
        assert_eq!(
            one_error(
                "kernel k {\n  step { move(q); }\n  step { move(q); }\n}\n",
                None
            ),
            "3:3: duplicate `step` block"
        );
    }

    #[test]
    fn functions_are_checked() {
        let src = "kernel k {\n  functions {\n    real f(real x) { if (x > 0) return x; }\n  }\n  step { move(q); }\n}\n";
        assert_eq!(
            one_error(src, None),
            "3:5: function `f` can end without returning a real"
        );
        let src = "kernel k {\n  functions {\n    real f(real x) { return x; }\n  }\n  step { move(q * f(q)); }\n}\n";
        assert_eq!(one_error(src, None), "5:19: `f` takes (real), got (vector)");
    }

    #[test]
    fn every_error_is_reported() {
        let es = run(
            &kernel("    real x = q;\n    eps = 2;\n    move(foo);"),
            None,
        )
        .unwrap_err();
        assert_eq!(es.len(), 3, "{es:#?}");
    }

    // ---- array capacity (JAX step 0) ----------------------------------------

    fn capacity_warnings(src: &str) -> Vec<String> {
        run(src, None)
            .unwrap_or_else(|e| panic!("{e:#?}"))
            .warnings
            .iter()
            .filter(|w| w.message.contains("without a capacity"))
            .map(|w| format!("{}:{} {}", w.span.line, w.span.col, w.message))
            .collect()
    }

    /// `array[<= N] T` checks, with a constant or a tuning value, at every
    /// level, in state, locals and destructuring; nothing warns then.
    #[test]
    fn a_declared_capacity_checks_without_a_warning() {
        let src = "kernel k {\n  tuning {\n    int<lower=1> cap = 100;\n  }\n  state {\n    array[<= cap] vector[dim] a;\n  }\n  functions {\n    array[] real two(array[] real a) {\n      array[<= 4] real b = a;\n      append(b, 2);\n      return b;\n    }\n  }\n  step {\n    array[<= 2 * cap] array[<= 3] real xs;\n    array[<= 3] real w;\n    array[<= 3] real x = two(w);\n    append(xs, x);\n    (array[<= 3] real y, real z) = (x, 1.0);\n    append(a, q);\n    propose(q, xs[1, 1] + y[1] + z);\n  }\n}\n";
        assert_eq!(capacity_warnings(src), Vec::<String>::new());
    }

    /// No capacity at some level: one warning per declaration, at it, in
    /// state, locals (also inside functions) and destructuring. Function
    /// signatures are unsized and never warn.
    #[test]
    fn an_array_without_a_capacity_warns() {
        let src = "kernel k {\n  state {\n    array[] vector[dim] a;\n  }\n  functions {\n    array[] real f(array[] real p) {\n      array[] real b = p;\n      return b;\n    }\n  }\n  step {\n    array[<= 3] array[] real xs;\n    (array[] real y, real z) = (f(xs[1]), 1.0);\n    propose(q, z);\n  }\n}\n";
        let w = capacity_warnings(src);
        assert_eq!(w.len(), 4, "{w:#?}");
        for (i, (at, name)) in [("3:5", "a"), ("7:7", "b"), ("12:5", "xs"), ("13:6", "y")]
            .iter()
            .enumerate()
        {
            assert!(
                w[i].starts_with(&format!(
                    "{at} `{name}` is a growable array without a capacity"
                )),
                "{w:#?}"
            );
        }
        assert!(w[0].contains("the JAX backend will require one"));
        assert!(w[0].contains("help: declare the most elements it may hold"));
    }

    #[test]
    fn a_capacity_must_be_a_positive_int() {
        let e = |cap: &str| {
            one_error(
                &kernel(&format!("    array[<= {cap}] real xs;\n    propose(q, 0);")),
                None,
            )
        };
        assert!(
            e("eps").contains("a capacity must be an int, this is real"),
            "{}",
            e("eps")
        );
        assert!(e("0").contains("capacity 0: an array's capacity must be at least 1"));
        assert!(e("2 - 5").contains("capacity -3"));
        // A tuning value is checked at run time instead.
        let src = "kernel k {\n  tuning {\n    int n = 0;\n  }\n  step {\n    array[<= n] real xs;\n    propose(q, 0);\n  }\n}\n";
        assert!(run(src, None).is_ok());
    }

    // ---- the `: jax` marker (JAX step 1) --------------------------------------

    fn jax_errors(src: &str) -> Vec<String> {
        match run(src, None) {
            Ok(_) => vec![],
            Err(es) => es
                .into_iter()
                .map(|e| e.trim_start_matches("k.lapis:").to_string())
                .collect(),
        }
    }

    /// The marker is recorded and changes nothing else about a kernel that
    /// meets the rules.
    #[test]
    fn a_marked_kernel_checks_and_says_so() {
        let marked = MALA.replace("kernel mala {", "kernel mala : jax {");
        let c = run(&marked, None).unwrap_or_else(|e| panic!("{e:#?}"));
        assert!(c.jax);
        assert!(!run(MALA, None).unwrap().jax);
        let errs = jax_errors(&MALA.replace("kernel mala {", "kernel mala : cuda {"));
        assert_eq!(errs.len(), 1, "{errs:#?}");
        assert!(
            errs[0].starts_with("1:15: unknown backend `cuda`"),
            "{errs:#?}"
        );
        let pop = "kernel p : jax uses population {\n  step { propose(q, 0); }\n}\n";
        let errs = jax_errors(pop);
        assert!(
            errs.iter()
                .any(|e| e.contains("uses population, which the JAX backend")),
            "{errs:#?}"
        );
    }

    /// `: jax(float32)`: recorded; refused for an HMC-style kernel and for
    /// any other word.
    #[test]
    fn the_float32_option() {
        let rwm = "kernel rwm : jax(float32) {\n  tuning { real eps = 0.5; }\n  step { propose(q + eps * std_normal_rng(dim), 0); }\n}\n";
        let c = run(rwm, None).unwrap_or_else(|e| panic!("{e:#?}"));
        assert!(c.jax && c.jax_float32);
        let plain = run(&rwm.replace("jax(float32)", "jax"), None).unwrap();
        assert!(plain.jax && !plain.jax_float32);
        let errs = jax_errors(&rwm.replace("float32", "float16"));
        assert_eq!(errs.len(), 1, "{errs:#?}");
        assert!(
            errs[0].starts_with("1:18: unknown option `float16`"),
            "{errs:#?}"
        );
        // Through a function, too.
        let hmc = "kernel h : jax(float32) {\n  functions {\n    vector go(vector p) {\n      (vector[dim] q1, vector[dim] p1, real l1, vector[dim] g1) = leapfrog(q, p, 0.1, 3, metric);\n      return q1;\n    }\n  }\n  step { propose(go(std_normal_rng(dim)), 0); }\n}\n";
        let errs = jax_errors(hmc);
        assert!(
            errs.iter()
                .any(|e| e.contains("calls `leapfrog()`, so it runs in float64 only")),
            "{errs:#?}"
        );
    }

    /// Under the marker an array without a capacity is an error (and not
    /// also a warning); without it, a warning.
    #[test]
    fn a_marked_kernel_needs_array_capacities() {
        let src = |mark: &str| {
            format!("kernel k{mark} {{\n  step {{\n    array[<= 4] array[] real xs;\n    propose(q, 0);\n  }}\n}}\n")
        };
        let errs = jax_errors(&src(" : jax"));
        assert_eq!(errs.len(), 1, "{errs:#?}");
        assert!(errs[0].starts_with(
            "3:5: `xs` is a growable array without a capacity, and kernel `k` is marked `: jax`"
        ));
        assert!(jax_errors(&src("")).is_empty());
        assert_eq!(capacity_warnings(&src("")).len(), 1);
    }

    /// Sizes, capacities and shape-giving built-in arguments must be fixed
    /// for the run; what counts as fixed is `jax::STATIC_HELP`.
    #[test]
    fn a_marked_kernel_needs_static_shapes() {
        let k = |step: &str| {
            format!(
                "kernel k : jax {{\n  tuning {{\n    int<lower=1> cap = 8;\n    real<lower=0> eps = 0.1;\n  }}\n  state {{\n    array[<= cap] vector[dim] a;\n  }}\n  step {{\n{step}\n    propose(q, 0);\n  }}\n}}\n"
            )
        };
        // Static: numbers, dim, unadapted int tuning, shapes of vectors and
        // matrices, never-assigned int locals built from those.
        let ok = "    int h = dim / 2;\n    matrix[dim, 2 * h] m;\n    vector[rows(m)] v = head(q, rows(m));\n    vector[size(q)] w = std_normal_rng(size(grad));\n    array[<= cap * 2] real xs;\n    matrix[cols(m), h] z = rep_matrix(0, num_elements(v), h);\n    vector[dim] t = segment(q, size(a), dim);";
        assert_eq!(jax_errors(&k(ok)), Vec::<String>::new());
        for (step, at, what) in [
            (
                "    int n = 2;\n    n += 1;\n    vector[n] v;",
                "12:12",
                "a vector's size",
            ),
            (
                "    int n = size(a);\n    matrix[dim, n] m;",
                "11:17",
                "a matrix's column count",
            ),
            (
                "    for (i in 1:3) {\n      vector[dim] v = rep_vector(0, i);\n    }",
                "11:37",
                "argument 2 of rep_vector()",
            ),
            (
                "    array[<= to_int(eps)] real xs;",
                "10:14",
                "an array's capacity",
            ),
            (
                "    vector[dim] v = head(q, iteration);",
                "10:29",
                "argument 2 of head()",
            ),
        ] {
            let errs = jax_errors(&k(step));
            assert_eq!(errs.len(), 1, "{step}: {errs:#?}");
            assert!(
                errs[0].starts_with(&format!(
                    "{at}: kernel `k` is marked `: jax`, so {what} must be fixed"
                )),
                "{step}: {errs:#?}"
            );
            assert!(errs[0].contains("help: build it from numbers, `dim`"));
            // Unmarked, the same code checks.
            assert_eq!(
                jax_errors(&k(step).replace(" : jax", "")),
                Vec::<String>::new(),
                "{step}"
            );
        }
    }

    /// The rules follow calls: a reached function is held to them, an
    /// unreached one (another kernel's helper) is not; recursion among
    /// reached functions is refused.
    #[test]
    fn the_marker_follows_calls() {
        let src = |extra: &str, call: &str| {
            format!("kernel k : jax {{\n  functions {{\n    vector fill(int n) {{\n      vector[n] v = rep_vector(1, n);\n      return v;\n    }}\n    real wrap(vector x) {{\n      return sum(fill(rows(x)));\n    }}\n{extra}  }}\n  step {{\n    propose(q, {call});\n  }}\n}}\n")
        };
        assert_eq!(jax_errors(&src("", "0")), Vec::<String>::new());
        let errs = jax_errors(&src("", "wrap(q)"));
        assert_eq!(errs.len(), 2, "{errs:#?}");
        assert!(errs[0].starts_with("4:14: kernel `k` is marked `: jax`, so a vector's size"));
        assert!(
            errs[1]
                .starts_with("4:35: kernel `k` is marked `: jax`, so argument 2 of rep_vector()"),
            "{errs:#?}"
        );
        let rec = "    real down(real x) {\n      if (x < 1) return x;\n      return down(x / 2);\n    }\n";
        let errs = jax_errors(&src(rec, "down(1.0)"));
        assert_eq!(errs.len(), 1, "{errs:#?}");
        assert!(
            errs[0].starts_with("10:5: kernel `k` is marked `: jax`, and these functions call each other in a cycle: down -> down"),
            "{errs:#?}"
        );
        assert!(jax_errors(&src(rec, "0")).is_empty());
    }

    /// Rough edge 56a: one scalar random number added to a whole vector.
    #[test]
    fn one_random_number_added_to_every_parameter_is_a_warning() {
        let warnings = |step: &str| -> Vec<String> {
            run(&kernel(step), None)
                .unwrap()
                .warnings
                .iter()
                .map(|w| w.to_string())
                .collect()
        };
        for bad in [
            "    propose(q + eps * std_normal_rng(), 0);",
            "    propose(q - std_normal_rng() * eps, 0);",
            "    propose(eps * normal_rng(0, 1) + q, 0);",
        ] {
            let w = warnings(bad);
            assert_eq!(w.len(), 1, "{bad}: {w:?}");
            assert!(
                w[0].contains("std_normal_rng(dim)") || w[0].contains("normal_rng(dim)"),
                "{}",
                w[0]
            );
            assert!(w[0].contains("same random number"), "{}", w[0]);
        }
        for good in [
            "    propose(q + eps * std_normal_rng(dim), 0);",
            "    real s = eps * std_normal_rng();\n    propose(q, s);",
            "    propose(q + eps, 0);",
        ] {
            assert_eq!(warnings(good), Vec::<String>::new(), "{good}");
        }
    }

    // ---- 0.7: operators, slices, fixed-size arrays (S6-S9) ------------------

    /// The one error a step body produces, without its position.
    fn step_error(step: &str) -> String {
        let e = one_error(&kernel(step), Some(3));
        e.split_once(": ").map(|(_, m)| m.to_string()).unwrap_or(e)
    }

    #[test]
    fn the_new_operators_and_slices_type_check() {
        let src = kernel(
            "    matrix[3, 2] A = rep_matrix(1, 3, 2);
    matrix[2, 3] t = A';
    matrix[2, 2] c = crossprod(A, A);
    matrix[3, 3] tc = tcrossprod(A, A);
    vector[2] s = add_diag(c, 1) \\ rep_vector(1, 2);
    matrix[3, 2] r = A / add_diag(c, 1);
    int i = 7 %/% 2;
    vector[dim] p = q .^ 2;
    matrix[3, 2] pa = 2 .^ A;
    real x = i > 2 ? 1 : 0.5;
    vector[dim] v = i > 2 ? q : 2 * q;
    vector[2] h = q[1:2];
    vector[3] col2 = tc[:, 2];
    matrix[2, 2] sub = tc[2:3, 1:2];
    matrix[2, 3] top = tc[1:2];
    array[3] vector[dim] xs;
    xs[1] = q;
    xs[2, 2:3] = h;
    array[2] vector[dim] two = xs[2:3];
    vector[2] e = xs[1, :2];
    propose(q, 0);",
        );
        let c = run(&src, Some(3)).unwrap_or_else(|e| panic!("{e:#?}"));
        // `i > 2 ? 1 : 0.5` mixes int and real: recorded at its `?`.
        assert_eq!(
            c.real_conds.iter().collect::<Vec<_>>(),
            vec![&("k.lapis".to_string(), 15, 20)]
        );
    }

    #[test]
    fn row_vectors_stay_errors() {
        let help = "kernels have no row_vector yet. help: row(M, i) gives row i as a vector";
        for step in [
            "    matrix[3, 3] M = identity_matrix(3);\n    vector[3] r = M[1];\n    move(q);",
            "    matrix[3, 3] M = identity_matrix(3);\n    vector[2] r = M[1, 2:3];\n    move(q);",
        ] {
            assert!(step_error(step).contains(help), "{step}");
        }
        assert_eq!(
            step_error("    vector[3] w = q';\n    move(q);"),
            "`q'`: the transpose of a vector is a row vector, and kernels have no row_vector \
             yet. help: dot_product(q, w) for v' * w, to_matrix(q)' for a 1-row matrix, or \
             crossprod for products"
        );
    }

    #[test]
    fn operator_mistakes() {
        for (step, want) in [
            (
                "    real x = 2.5 %/% 2;",
                "`%/%` is not defined for real and int",
            ),
            (
                "    vector[3] w = q ^ 2;",
                "`^` is not defined for vector[3] and int. help: `.^` raises each element",
            ),
            (
                "    vector[3] w = q[1] > 0 ? 1 : q;",
                "the two branches of `? :` differ: int and vector[3]",
            ),
            (
                "    real x = 0.5 ? 1 : 2;",
                "the condition of `? :` must be an int, this is real",
            ),
            (
                "    vector[2] s = rep_matrix(1, 2, 2) \\ q;",
                "`\\` (mdivide_left): a 2 x 2 matrix with a right-hand side of 3 rows",
            ),
            (
                "    matrix[2, 2] c = crossprod(rep_matrix(1, 3, 2), rep_matrix(1, 2, 2));",
                "crossprod(A, B) is A' * B, so A and B need as many rows: 3 and 2",
            ),
            (
                "    matrix[3, 3] c = tcrossprod(rep_matrix(1, 3, 2), rep_matrix(1, 3, 3));",
                "tcrossprod(A, B) is A * B', so A and B need as many columns: 2 and 3",
            ),
        ] {
            let e = step_error(&format!("{step}\n    move(q);"));
            assert!(e.contains(want), "{step}: {e}");
        }
    }

    #[test]
    fn slice_mistakes() {
        for (step, want) in [
            ("    vector[2] w = q[2:5];", "`q[2:5]` is out of range 1..3"),
            (
                "    vector[2] w = q[1:3];",
                "`w` is vector[2], but this is vector[3]",
            ),
            (
                "    vector[2] w = q[1.5:3];",
                "an index must be an int, this is real",
            ),
            (
                "    array[3] vector[3] xs;\n    vector[2] z = xs[1:2, 1];",
                "`xs[a:b, ...]`: a range over an array's elements must be the last index",
            ),
        ] {
            let e = step_error(&format!("{step}\n    move(q);"));
            assert!(e.contains(want), "{step}: {e}");
        }
    }

    /// S10: the matrix sizes of a batched product are checked here (the
    /// arrays' lengths when it runs).
    #[test]
    fn batched_products() {
        let decls = "    array[3] matrix[2, 4] A;\n    array[3] matrix[4, 5] B;\n    \
                     matrix[4, 2] W;\n    array[3] vector[4] x;\n";
        for ok in [
            "    array[3] matrix[2, 5] C = batch_multiply(A, B);",
            "    array[3] matrix[2, 2] C = batch_multiply(A, W);",
            "    array[3] matrix[4, 4] C = batch_multiply(W, A);",
            "    array[3] vector[2] C = batch_multiply(A, x);",
            "    array[3] matrix[4, 4] C = batch_crossprod(A, A);",
            "    array[3] matrix[4, 2] C = batch_transpose(A);",
            "    real e = batch_multiply(A, B)[1][2, 5];",
        ] {
            run(&kernel(&format!("{decls}{ok}\n    move(q);")), None)
                .unwrap_or_else(|e| panic!("{ok}: {e:#?}"));
        }
        for (step, want) in [
            (
                "    array[3] matrix[2, 4] C = batch_multiply(A, A);",
                "each product is matrix[2, 4] * matrix[2, 4], so the left side needs as many \
                 columns as the right has rows: 4 and 2",
            ),
            (
                "    array[3] matrix[4, 4] C = batch_multiply(A, B);",
                "`C` is array[] matrix[4, 4], but this is array[] matrix[2, 5]",
            ),
            (
                "    array[3] vector[2] C = batch_multiply(A, q);",
                "expected batch_multiply(array[] matrix A, array[] matrix B)",
            ),
            (
                "    matrix[4, 2] C = batch_multiply(W, W);",
                "expected batch_multiply(array[] matrix A, array[] matrix B)",
            ),
            (
                "    array[3] matrix[4, 5] C = batch_crossprod(A, B);",
                "so A's and B's matrices need as many rows: 2 and 4",
            ),
            (
                "    array[2] matrix[4, 5] D;\n    array[3] matrix[2, 5] C = batch_multiply(A, D);",
                "batch_multiply: the two arrays need the same length: 3 and 2",
            ),
            (
                "    matrix[2, 4] C = batch_transpose(W);",
                "expected batch_transpose(array[] matrix A)",
            ),
        ] {
            let e = step_error(&format!("{decls}{step}\n    move(q);"));
            assert!(e.contains(want), "{step}: {e}");
        }
    }

    #[test]
    fn fixed_size_array_mistakes() {
        for (step, want) in [
            (
                "    array[3] real a;\n    append(a, 1.0);",
                "cannot append to `a`: it is declared `array[N]`, with exactly N elements. help: \
                 declare it `array[<= N]` to grow it",
            ),
            (
                "    array[0] real a;",
                "length 0: an array's length must be at least 1",
            ),
            (
                "    array[1.5] real a;",
                "a length must be an int, this is real",
            ),
            (
                "    array[2] real<lower=0> a;",
                "`a`: an array cannot have bounds",
            ),
        ] {
            let e = step_error(&format!("{step}\n    move(q);"));
            assert!(e.contains(want), "{step}: {e}");
        }
        // Its length is fixed for the run, a growable one's is not.
        let sized = |decl: &str| {
            format!(
                "kernel k : jax {{\n  step {{\n    {decl} real a;\n    \
                 vector[size(a)] v;\n    move(q + size(v));\n  }}\n}}\n"
            )
        };
        run(&sized("array[3]"), Some(3)).unwrap();
        let es = jax_errors(&sized("array[<= 3]"));
        assert!(
            es.iter()
                .any(|e| e.contains("must be fixed for the whole run")),
            "{es:#?}"
        );
        // A fixed-size array is not a growable one without a capacity.
        let src = kernel("    array[3] real a;\n    move(q);");
        assert!(run(&src, Some(3)).unwrap().warnings.is_empty());
    }

    /// Under `: jax` a slice's length and a fixed array's length are
    /// static; an open-ended slice of a kernel's array is not.
    #[test]
    fn jax_slices_have_static_lengths() {
        let src =
            |step: &str| format!("kernel k : jax {{\n  step {{\n{step}\n    move(q);\n  }}\n}}\n");
        let es = jax_errors(&src(
            "    int j = categorical_rng(rep_vector(0.5, 2));\n    vector[2] w = q[j:j + 1];",
        ));
        assert!(
            es.iter().any(
                |e| e.contains("a slice's length must be fixed for the whole run")
                    && e.contains("help: segment(v, i, n) with a fixed n")
            ),
            "{es:#?}"
        );
        let es = jax_errors(&src(
            "    array[<= 4] real xs;\n    append(xs, 1.0);\n    array[<= 4] real ys = xs[2:];",
        ));
        assert!(
            es.iter()
                .any(|e| e.contains("`xs[a:]`") && e.contains("help: give the end, `xs[a:b]`")),
            "{es:#?}"
        );
        let es = jax_errors(&src(
            "    int j = categorical_rng(rep_vector(0.5, 2));\n    array[j] real xs;",
        ));
        assert!(
            es.iter()
                .any(|e| e.contains("so an array's length must be fixed for the whole run")),
            "{es:#?}"
        );
        // Static bounds, `M[:, j]` with any j, and array[N] with a static N
        // all meet the rules.
        assert!(jax_errors(&src(
            "    int h = dim %/% 2;\n    vector[h] a = q[1:h];\n    int j = categorical_rng(rep_vector(0.5, 2));\n    matrix[dim, dim] M = identity_matrix(dim);\n    vector[dim] c = M[:, j];\n    array[h] real xs;"
        ))
        .is_empty());
    }
}
