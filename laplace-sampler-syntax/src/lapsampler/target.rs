//! JAX step 5: a `.lapsampler`'s `target { }`, checked without data.
//!
//! ```text
//! target {
//!   data       { int<lower=0> N; vector[N] y; }
//!   parameters { real mu; real<lower=0> sigma; }
//!   log_density = ./model.lapis::normal_model(y, mu, sigma);
//! }
//! ```
//!
//! The declarations are Lapis declarations (the same parser). What a
//! target may declare, in version 1:
//!
//! - **data**: `int`, `real`, `vector[n]`, `matrix[r, c]`, and `array[] T`
//!   of those (one level; its length is the data's). Bounds are checked
//!   against the data.
//! - **parameters**: `real`, `vector[n]`, `matrix[r, c]`, each with
//!   `<lower=a>`, `<upper=b>` or both, or with `<offset=m, multiplier=s>`;
//!   and (S13) `simplex[K]`, `ordered[K]`, `positive_ordered[K]` and
//!   `cholesky_factor_corr[K]`. Stan's transforms, so the unconstrained
//!   scale is Stan's. The function receives the plain type (a vector; a
//!   matrix for the Cholesky factor).
//! - **sizes** are int expressions of earlier int data and numbers (`+ - *
//!   /`, `/` rounding toward zero as in Stan); **bounds** are expressions of
//!   earlier int or real data and numbers; an `offset` or `multiplier` may
//!   also use real parameters declared before it (`multiplier=tau`).
//!
//! `log_density` names a function in a local `.lapis` file (with the
//! shared functions of its directory, as for kernels) or in an imported
//! package: a model package's `models/` files, or a kernel package's
//! `kernels/` shared functions. It passes the function data and parameter
//! names. The
//! function is checked as the JAX backend runs it (`check::check_target`).

use std::collections::HashMap;
use std::path::Path;

use crate::lapis::ast::{
    BinOp, Constraint, Expr, ExprKind, FunDef, Span, TargetDecl, TypeExpr, UnOp,
};
use crate::lapis::builtins::Registry;
use crate::lapis::check::{check_target, Checked};
use crate::lapis::file::{package_functions, with_imports};
use crate::lapis::imports::{resolve_file, ImportScope, Imports};
use crate::lapis::types::{Size, Ty};
use crate::lapis::LapError;
use crate::libraries::{KernelPackage, Project};

use super::parse::{Density, DensitySource, TargetBlock};

/// What a declared variable holds.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Int,
    Real,
    /// `vector[n]`.
    Vector(Expr),
    /// `matrix[r, c]`.
    Matrix(Expr, Expr),
    /// `array[] T` (data only): as many elements as the data has; S8,
    /// `array[N] T`: exactly `N`, checked against the data.
    Array(Box<Shape>, Option<Expr>),
}

impl Shape {
    /// The type its value has in a Lapis function.
    pub fn ty(&self) -> Ty {
        match self {
            Shape::Int => Ty::Int,
            Shape::Real => Ty::Real,
            Shape::Vector(_) => Ty::Vector(Size::Unknown),
            Shape::Matrix(..) => Ty::Matrix(Size::Unknown, Size::Unknown),
            Shape::Array(e, _) => Ty::Array(Box::new(e.ty()), None),
        }
    }
}

/// A `data { }` or `parameters { }` declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetVar {
    pub name: String,
    pub shape: Shape,
    pub lower: Option<Expr>,
    pub upper: Option<Expr>,
    /// S13 (parameters only).
    pub constraint: Constraint,
    pub span: Span,
}

/// A checked `target { }`.
#[derive(Clone, Debug)]
pub struct TargetSpec {
    pub data: Vec<TargetVar>,
    pub parameters: Vec<TargetVar>,
    /// The log density's function, and the names passed to it: the
    /// `log_density`, or for a batched target the `log_prior`.
    pub entry: String,
    pub args: Vec<String>,
    /// JAX step 9: `batch(n) { }` data, and the likelihood.
    pub batch: Option<BatchSpec>,
    /// Its functions, checked (`kernel.functions`: every function in scope).
    pub checked: Checked,
    /// Where the functions come from, for provenance: `./model.lapis`
    /// as written, or `package <name> <version>`.
    pub label: String,
    /// The files the functions come from, `(name, source)`: hashed into
    /// the compiled module's cache key and the CSV provenance.
    pub sources: Vec<(String, String)>,
    pub span: Span,
}

/// A batched target (JAX step 9): the log density on a batch of `size`
/// of N observations is `prior + (N / size) * likelihood(batch)`, and on
/// the full data `prior + likelihood(all)`.
#[derive(Clone, Debug)]
pub struct BatchSpec {
    pub size: u64,
    /// The batched data, in declaration order.
    pub vars: Vec<String>,
    pub likelihood: String,
    pub likelihood_args: Vec<String>,
    pub span: Span,
}

/// A number from a size or bound expression.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Num {
    Int(i64),
    Real(f64),
}

impl Num {
    pub fn as_f64(self) -> f64 {
        match self {
            Num::Int(i) => i as f64,
            Num::Real(x) => x,
        }
    }
}

/// Evaluate a size or bound expression with the data's scalars `env`.
/// Checked expressions only (`Err` is a message for a run-time failure,
/// such as a division by zero).
pub fn eval(e: &Expr, env: &HashMap<String, Num>) -> Result<Num, String> {
    Ok(match &e.kind {
        ExprKind::Int(i) => Num::Int(*i),
        ExprKind::Real(x) => Num::Real(*x),
        ExprKind::Var(n) => *env.get(n).ok_or_else(|| format!("`{n}` has no value"))?,
        ExprKind::Unary(UnOp::Neg, a) => match eval(a, env)? {
            Num::Int(i) => Num::Int(-i),
            Num::Real(x) => Num::Real(-x),
        },
        ExprKind::Binary(op, a, b) => {
            let (a, b) = (eval(a, env)?, eval(b, env)?);
            match (a, b) {
                (Num::Int(a), Num::Int(b)) => Num::Int(match op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    BinOp::Div if b == 0 => return Err("a division by zero".into()),
                    BinOp::Div => a / b,
                    _ => unreachable!("checked"),
                }),
                (a, b) => {
                    let (a, b) = (a.as_f64(), b.as_f64());
                    Num::Real(match op {
                        BinOp::Add => a + b,
                        BinOp::Sub => a - b,
                        BinOp::Mul => a * b,
                        BinOp::Div => a / b,
                        _ => unreachable!("checked"),
                    })
                }
            }
        }
        _ => unreachable!("checked"),
    })
}

struct Ctx<'a> {
    file: &'a str,
    errors: Vec<LapError>,
    warnings: Vec<LapError>,
}

impl Ctx<'_> {
    fn err(&mut self, span: Span, msg: impl Into<String>) {
        self.errors.push(LapError::new(self.file, span, msg));
    }
}

/// The type of a size or bound expression over `scalars` (what `allowed`
/// describes: name -> int or real), or an error at the first thing it may
/// not use.
fn scalar_expr(
    c: &mut Ctx,
    e: &Expr,
    scalars: &HashMap<String, Ty>,
    what: &str,
    allowed: &str,
) -> Option<Ty> {
    match &e.kind {
        ExprKind::Int(_) => Some(Ty::Int),
        ExprKind::Real(_) => Some(Ty::Real),
        ExprKind::Var(n) => match scalars.get(n) {
            Some(t) => Some(t.clone()),
            None => {
                c.err(
                    e.span,
                    format!(
                        "`{n}` in {what}: it may use only numbers and {allowed} declared before it"
                    ),
                );
                None
            }
        },
        ExprKind::Unary(UnOp::Neg, a) => scalar_expr(c, a, scalars, what, allowed),
        ExprKind::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, a, b) => {
            let (a, b) = (
                scalar_expr(c, a, scalars, what, allowed),
                scalar_expr(c, b, scalars, what, allowed),
            );
            match (a?, b?) {
                (Ty::Int, Ty::Int) => Some(Ty::Int),
                _ => Some(Ty::Real),
            }
        }
        _ => {
            c.err(
                e.span,
                format!("{what} may use only numbers, names, `+`, `-`, `*` and `/`"),
            );
            None
        }
    }
}

const DATA: &str = "int or real data";

fn int_size(c: &mut Ctx, e: &Expr, scalars: &HashMap<String, Ty>, what: &str) {
    if let Some(t) = scalar_expr(c, e, scalars, what, DATA) {
        if t != Ty::Int {
            c.err(e.span, format!("{what} must be an int, this is a {t}"));
        }
    }
}

/// One declaration, data (`data = true`) or a parameter. `reals`: the real
/// parameters before it.
fn declaration(
    c: &mut Ctx,
    d: &TargetDecl,
    data: bool,
    scalars: &HashMap<String, Ty>,
    reals: &[String],
) -> Option<TargetVar> {
    let (d, constraint) = (&d.decl, &d.constraint);
    let block = if data { "data" } else { "parameters" };
    if d.init.is_some() {
        c.err(
            d.span,
            format!(
                "`{}` has a value here; `{block} {{ }}` only declares (the values come from {})",
                d.name,
                if data { "--data" } else { "the sampler" }
            ),
        );
    }
    if let Some(a) = &d.adapt {
        c.err(a.span, "@adapt is for a kernel's tuning values");
    }
    if let Some(sp) = d.warmup {
        c.err(sp, "@warmup is for a kernel's state");
    }
    let shape_of = |c: &mut Ctx, t: &TypeExpr, top: bool| -> Option<Shape> {
        let size = |c: &mut Ctx, e: &Expr, what: &str| int_size(c, e, scalars, what);
        Some(match t {
            TypeExpr::Int if data => Shape::Int,
            TypeExpr::Int => {
                c.err(
                    d.span,
                    format!(
                        "parameter `{}` is an int: parameters are continuous (real, vector, \
                         matrix)",
                        d.name
                    ),
                );
                return None;
            }
            TypeExpr::Real => Shape::Real,
            TypeExpr::Vector(Some(n)) => {
                size(c, n, "a vector's size");
                Shape::Vector((**n).clone())
            }
            TypeExpr::Matrix(Some((r, k))) => {
                size(c, r, "a matrix's row count");
                size(c, k, "a matrix's column count");
                Shape::Matrix((**r).clone(), (**k).clone())
            }
            TypeExpr::Array(_, Some(cap)) if top && data && !cap.fixed => {
                c.err(
                    cap.expr.span,
                    format!(
                        "`{}`: an array in a target takes its length from the data \
                         (`array[] ...`) or declares it (`array[N] ...`); a capacity, \
                         `array[<= N]`, is for a kernel's arrays that grow",
                        d.name
                    ),
                );
                return None;
            }
            // S16: an array parameter is not "in a target's data".
            TypeExpr::Array(..) if top && !data => {
                c.err(
                    d.span,
                    format!(
                        "`{}` is an array: a target's parameters cannot be arrays in this \
                         release. help: declare a vector (`vector[N] {}`) or a matrix",
                        d.name, d.name
                    ),
                );
                return None;
            }
            _ => {
                c.err(
                    d.span,
                    format!(
                        "`{}`: a target's {block} may be {} in this release",
                        d.name,
                        if data {
                            "int, real, vector, matrix, or array[] of those"
                        } else {
                            "real, vector, matrix, simplex, ordered, positive_ordered or \
                             cholesky_factor_corr"
                        }
                    ),
                );
                return None;
            }
        })
    };
    let shape = match &d.ty {
        TypeExpr::Array(inner, size) if data && size.as_ref().is_none_or(|s| s.fixed) => {
            let len = size.as_ref().map(|s| {
                int_size(c, &s.expr, scalars, "an array's length");
                (*s.expr).clone()
            });
            let inner = shape_of(c, inner, false)?;
            Shape::Array(Box::new(inner), len)
        }
        t => shape_of(c, t, true)?,
    };
    for (b, which) in [(&d.bounds.lower, "lower"), (&d.bounds.upper, "upper")] {
        if let Some(e) = b {
            scalar_expr(c, e, scalars, &format!("a {which} bound"), DATA);
        }
    }
    // S13.
    let refused = match constraint {
        Constraint::None => None,
        Constraint::Affine { offset, multiplier } => {
            let mut scalars = scalars.clone();
            scalars.extend(reals.iter().map(|n| (n.clone(), Ty::Real)));
            for (e, what) in [(offset, "an offset"), (multiplier, "a multiplier")] {
                if let (Some(e), false) = (e, data) {
                    let allowed = "int or real data and real parameters";
                    scalar_expr(c, e, &scalars, what, allowed);
                }
            }
            Some("`offset` and `multiplier` change how a parameter is sampled")
        }
        Constraint::CholeskyFactorCorr => {
            Some("`cholesky_factor_corr` is for parameters. help: declare `matrix[K, K]`")
        }
        _ => Some("a constrained type is for parameters. help: declare `vector[K]`"),
    };
    if let (Some(why), true) = (refused, data) {
        c.err(d.span, format!("`{}` is data: {why}", d.name));
    }
    Some(TargetVar {
        name: d.name.clone(),
        shape,
        lower: d.bounds.lower.clone(),
        upper: d.bounds.upper.clone(),
        constraint: constraint.clone(),
        span: d.span,
    })
}

/// Check `target { }`. `dir`: the sampler file's directory; `imported`:
/// every name in `library { }`; `libraries`: those that resolved.
/// `Err` holds every error; `Ok` carries the warnings in the spec's
/// `checked.warnings`.
pub fn check(
    file: &str,
    t: &TargetBlock,
    dir: &Path,
    imported: &[String],
    libraries: &[KernelPackage],
    project: &Project,
) -> Result<TargetSpec, Vec<LapError>> {
    let mut c = Ctx {
        file,
        errors: vec![],
        warnings: vec![],
    };
    let mut seen: Vec<&str> = vec![];
    for (p, sp) in &t.parts {
        if seen.contains(p) {
            c.err(*sp, format!("`{p}` is given twice in `target {{ }}`"));
        }
        seen.push(p);
    }

    // Declarations, in order: sizes and bounds see the data before them.
    let mut scalars: HashMap<String, Ty> = HashMap::new();
    let mut names: HashMap<String, Span> = HashMap::new();
    let (mut data, mut parameters) = (vec![], vec![]);
    let mut reals: Vec<String> = vec![];
    for (list, is_data) in [(&t.data, true), (&t.parameters, false)] {
        for t in list {
            let d = &t.decl;
            if let Some(sp) = names.get(&d.name) {
                let sp = *sp;
                c.err(d.span, format!("`{}` is already declared at {sp}", d.name));
                continue;
            }
            names.insert(d.name.clone(), d.span);
            if let Some(v) = declaration(&mut c, t, is_data, &scalars, &reals) {
                if is_data {
                    if matches!(v.shape, Shape::Int | Shape::Real) {
                        scalars.insert(v.name.clone(), v.shape.ty());
                    }
                    data.push(v);
                } else {
                    if v.shape == Shape::Real {
                        reals.push(v.name.clone());
                    }
                    parameters.push(v);
                }
            }
        }
    }
    if t.parameters.is_empty() {
        c.err(
            t.span,
            "the target declares no parameters: add `parameters { real theta; }` (what the \
             sampler draws)",
        );
    }

    // JAX step 9: batched data, and which functions the target names.
    let batch_names: Vec<String> = t.batch.as_ref().map_or(vec![], |b| b.names.clone());
    if let Some(b) = &t.batch {
        if b.size == 0 {
            c.err(b.span, "batch(0): a batch needs at least one observation");
        }
        for v in data.iter().filter(|v| batch_names.contains(&v.name)) {
            if matches!(v.shape, Shape::Int | Shape::Real) {
                c.err(
                    v.span,
                    format!(
                        "`{}` in batch(n) {{ }} is a single number, with no axis to split: \
                         batched data is vectors (elements), matrices (rows) or arrays \
                         (elements), all of the same length. help: declare it before the \
                         batch(n) {{ }} group",
                        v.name
                    ),
                );
            }
        }
        if batch_names.is_empty() {
            c.err(b.span, "batch(n) { } declares no data");
        }
    }
    let roles: Vec<(&str, &Density)> = match (&t.batch, &t.density, &t.prior, &t.likelihood) {
        (None, Some(d), None, None) => vec![("log_density", d)],
        (None, None, None, None) => {
            c.err(
                t.span,
                "the target has no `log_density = <function>(<data and parameter names>);`",
            );
            return Err(c.errors);
        }
        (None, _, p, l) => {
            let sp = p.as_ref().or(l.as_ref()).map_or(t.span, |d| d.span);
            c.err(
                sp,
                "`log_prior` and `log_likelihood` are for a target with batched data \
                 (`batch(n) { }` in its `data { }`). help: write `log_density = ...;`, or \
                 batch the data",
            );
            return Err(c.errors);
        }
        (Some(b), d, p, l) => {
            if let Some(d) = d {
                c.err(
                    d.span,
                    "a target with `batch(n) { }` data names `log_prior = ...;` (no batched \
                     data) and `log_likelihood = ...;` (the batched data), not `log_density`: \
                     a batch scales the likelihood, not the prior",
                );
            }
            match (p, l) {
                (Some(p), Some(l)) => vec![("log_prior", p), ("log_likelihood", l)],
                _ => {
                    c.err(
                        b.span,
                        format!(
                            "a target with `batch(n) {{ }}` data needs {}",
                            match (p, l) {
                                (None, None) => "`log_prior = ...;` and `log_likelihood = ...;`",
                                (None, _) => "`log_prior = ...;` too",
                                _ => "`log_likelihood = ...;` too",
                            }
                        ),
                    );
                    return Err(c.errors);
                }
            }
        }
    };

    // The names passed.
    let mut all_args: Vec<Vec<(String, Ty)>> = vec![];
    for (role, den) in &roles {
        let mut args = vec![];
        let mut batched = false;
        for (n, sp) in &den.args {
            let v = data.iter().chain(&parameters).find(|v| &v.name == n);
            match v {
                Some(v) => args.push((n.clone(), v.shape.ty())),
                None if names.contains_key(n) => {} // declared, but in error
                None => c.err(
                    *sp,
                    format!(
                        "`{n}` is not declared in the target's `data {{ }}` or `parameters {{ }}`"
                    ),
                ),
            }
            if batch_names.contains(n) {
                batched = true;
                if *role == "log_prior" {
                    c.err(
                        *sp,
                        format!(
                            "`{n}` is batched data: the prior is computed once per step, not per \
                             batch. help: pass it to `log_likelihood`"
                        ),
                    );
                }
            }
        }
        if *role == "log_likelihood" && !batched {
            c.err(
                den.span,
                format!(
                    "`log_likelihood` takes none of the batched data ({}): it is the part of \
                     the target a batch estimates",
                    batch_names.join(", ")
                ),
            );
        }
        all_args.push(args);
    }
    for p in &parameters {
        if !roles
            .iter()
            .any(|(_, d)| d.args.iter().any(|(n, _)| n == &p.name))
        {
            c.warnings.push(LapError::new(
                file,
                p.span,
                format!(
                    "parameter `{}` is not passed to the log density, so nothing constrains it: \
                     its draws wander without bound",
                    p.name
                ),
            ));
        }
    }
    if let [(_, p), (_, l)] = &roles[..] {
        if p.source != l.source {
            c.err(
                l.span,
                "`log_prior` and `log_likelihood` must come from the same file or package in \
                 this release",
            );
            return Err(c.errors);
        }
    }

    // The functions.
    let den = roles[0].1;
    let Some((functions, sources, label)) =
        density_functions(&mut c, den, dir, imported, libraries, project)
    else {
        return Err(c.errors);
    };
    // S3: a package exports exactly its `pub` functions. Everything in it
    // still reaches everything else in it; only the name a target gives
    // must be public.
    for (_, den) in &roles {
        let DensitySource::Library(pkg) = &den.source else {
            continue;
        };
        let mut public: Vec<&str> = functions
            .iter()
            .filter(|f| f.public)
            .map(|f| f.name.as_str())
            .collect();
        public.sort();
        public.dedup();
        let listed = if public.is_empty() {
            format!("`{pkg}` exports no functions (none is marked `pub`)")
        } else {
            format!("its public functions are: {}", public.join(", "))
        };
        match functions.iter().find(|f| f.name == den.name) {
            Some(f) if f.public => {}
            Some(_) => c.err(
                den.span,
                format!(
                    "`{pkg}::{}` is private to package `{pkg}` (it is not marked `pub`); {listed}",
                    den.name
                ),
            ),
            None => c.err(
                den.span,
                format!("`{pkg}` has no function `{}`; {listed}", den.name),
            ),
        }
    }
    if !c.errors.is_empty() {
        return Err(c.errors);
    }
    let mut checked = None;
    for ((_, den), args) in roles.iter().zip(&all_args) {
        match check_target(
            &functions,
            &den.name,
            args,
            (file, den.span),
            &Registry::standard(),
        ) {
            Ok(k) => {
                if checked.is_none() {
                    checked = Some(k);
                } else if let Some(first) = checked.as_mut() {
                    first.warnings.extend(k.warnings);
                }
            }
            Err(es) => c.errors.extend(es),
        }
    }
    if !c.errors.is_empty() {
        c.errors.dedup();
        return Err(c.errors);
    }
    let mut checked = checked.expect("no errors");
    checked.warnings.dedup();
    checked.warnings.extend(c.warnings);
    let names_of = |d: &Density| d.args.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
    let batch = match (&t.batch, roles.get(1)) {
        (Some(b), Some((_, l))) => Some(BatchSpec {
            size: b.size,
            vars: batch_names.clone(),
            likelihood: l.name.clone(),
            likelihood_args: names_of(l),
            span: b.span,
        }),
        _ => None,
    };
    Ok(TargetSpec {
        data,
        parameters,
        entry: den.name.clone(),
        args: names_of(den),
        batch,
        checked,
        label,
        sources,
        span: t.span,
    })
}

/// The functions `den` names, from its file or package: `(functions,
/// sources, label)`, or `None` after recording why not.
#[allow(clippy::type_complexity)]
fn density_functions(
    c: &mut Ctx,
    den: &Density,
    dir: &Path,
    imported: &[String],
    libraries: &[KernelPackage],
    project: &Project,
) -> Option<(Vec<FunDef>, Vec<(String, String)>, String)> {
    match &den.source {
        DensitySource::None => {
            c.err(
                den.span,
                format!(
                    "say where `{}` is defined: `./file.lapis::{0}(...)` for a local \
                     file, or `package::{0}(...)` for an imported package",
                    den.name
                ),
            );
            None
        }
        DensitySource::Path(p) => {
            let path = dir.join(p.strip_prefix("./").unwrap_or(p));
            let shown = path.display().to_string();
            if !path.is_file() {
                c.err(den.span, format!("{shown} does not exist"));
                return None;
            }
            let src = match std::fs::read_to_string(&path) {
                Ok(s) => s,
                Err(e) => {
                    c.err(den.span, format!("cannot read {shown}: {e}"));
                    return None;
                }
            };
            if let Some(m) = laplace::package::legacy_extension_message(&shown) {
                c.warnings
                    .push(LapError::new(&shown, Span { line: 1, col: 1 }, m));
            }
            // Parsed here, checked by check_target: an error in the
            // file is reported at its own line.
            match crate::lapis::parse::parse(&shown, &src) {
                Err(e) => {
                    c.errors.push(e);
                    None
                }
                Ok(mut k) => {
                    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
                    let own = path.file_name().map(|n| n.to_string_lossy().to_string());
                    let label = |n: &str| match parent {
                        Some(p) => p.join(n).display().to_string(),
                        None => n.to_string(),
                    };
                    // S2: a project file imports the project's dependencies.
                    let scope = ImportScope::project(project);
                    let mut acc = Imports::default();
                    let errors = resolve_file(&shown, &mut k, Some(&scope), &mut acc);
                    let package = package_functions(
                        parent.unwrap_or(Path::new(".")),
                        own.as_deref(),
                        &label,
                        Some(&scope),
                        &mut acc,
                    );
                    let all = with_imports(k.shared, package, acc);
                    c.errors.extend(errors);
                    c.errors.extend(all.errors);
                    if !c.errors.is_empty() {
                        return None;
                    }
                    let mut sources = vec![(shown.clone(), src)];
                    sources.extend(all.sources);
                    Some((all.functions, sources, p.clone()))
                }
            }
        }
        DensitySource::Library(pkg) => {
            let Some(lib) = libraries.iter().find(|l| &l.name == pkg) else {
                if !imported.contains(pkg) {
                    c.err(
                        den.span,
                        format!("`{pkg}` is not imported: add `library {{ import {pkg}; }}`"),
                    );
                }
                return None;
            };
            let name = lib.name.clone();
            let sub = lib.functions_dir();
            // S2: the package's files import its own dependencies.
            let mut acc = Imports::default();
            let package = package_functions(
                &lib.dir.join(sub),
                None,
                &move |f: &str| format!("{name}/{sub}/{f}"),
                Some(&lib.imports),
                &mut acc,
            );
            let all = with_imports(vec![], package, acc);
            if !all.errors.is_empty() {
                c.errors.extend(all.errors);
                return None;
            }
            Some((
                all.functions,
                all.sources,
                format!("package {} {}", lib.name, lib.version),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::SamplerFile;
    use super::{Constraint, Shape};
    use crate::lapis::builtins::Registry;
    use crate::lapis::jax_emit::emit_target;

    /// A directory with `model.lapis` holding `functions`.
    fn dir(name: &str, functions: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("laplace_target_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("model.lapis"), functions).unwrap();
        d
    }

    fn sampler(body: &str) -> String {
        format!("sampler s {{\n  target {{\n{body}\n  }}\n  kernel {{ rest : mala(); }}\n}}\n")
    }

    fn load(d: &std::path::Path, body: &str) -> Result<SamplerFile, Vec<String>> {
        SamplerFile::from_source("s.lapsampler", sampler(body), d)
            .map_err(|es| es.iter().map(|e| e.to_string()).collect())
    }

    const MODEL: &str = "functions {
  real helper(real x) { return -0.5 * square(x); }
  real unused(real x) { return normal_rng(0, 1); }
  real m(vector y, real mu, real sigma) {
    return normal_lpdf(y | mu, sigma) + helper(mu);
  }
}
";

    const BODY: &str = "    data { int<lower=0> N; vector[N] y; }
    parameters { real mu; real<lower=0> sigma; }
    log_density = ./model.lapis::m(y, mu, sigma);";

    #[test]
    fn a_target_parses_and_checks() {
        let d = dir("ok", MODEL);
        let f = load(&d, BODY).unwrap();
        let t = f.target.as_ref().unwrap();
        assert_eq!(t.entry, "m");
        assert_eq!(t.args, ["y", "mu", "sigma"]);
        assert_eq!(
            t.data.iter().map(|v| v.name.as_str()).collect::<Vec<_>>(),
            ["N", "y"]
        );
        assert!(t.parameters[1].lower.is_some() && t.parameters[1].upper.is_none());
        // Spans are the .lapsampler's own.
        assert_eq!(
            (t.parameters[0].span.line, t.parameters[0].span.col),
            (4, 18)
        );
        // The module: the reachable functions only (not `unused`, which
        // draws and is not held to the target rules), then TARGET.
        let py = emit_target(&t.checked, &Registry::standard(), &t.label, &t.entry).unwrap();
        assert!(
            py.contains("\ndef helper(x):\n") && py.contains("\ndef m(y, mu, sigma):\n"),
            "{py}"
        );
        assert!(
            !py.contains("unused") && py.ends_with("\nTARGET = m\n"),
            "{py}"
        );
    }

    /// Functions that index get a second copy that reports; the ones JAX
    /// differentiates stay as they are, and so do the others.
    #[test]
    fn a_target_that_indexes_has_a_checked_copy() {
        let model = "functions {\n  real at(vector b, int g) { return b[g]; }\n  \
                     real sq(real x) { return x * x; }\n  \
                     real m(array[] int g, vector b) {\n    real s = 0;\n    \
                     for (n in 1:size(g)) s += sq(at(b, g[n]));\n    return -s;\n  }\n}\n";
        let d = dir("checked", model);
        let f = load(
            &d,
            "    data { int N; int K; array[N] int g; }
    parameters { vector[K] b; }
    log_density = ./model.lapis::m(g, b);",
        )
        .unwrap();
        let t = f.target.unwrap();
        let py = emit_target(&t.checked, &Registry::standard(), &t.label, &t.entry).unwrap();
        for want in [
            "\ndef at(b, g):\n    return _rt.real(b[g - 1])\n",
            "\ndef _checked_at(_err, b, g):\n    _err = _rt.fail(_err, _rt.outside(b, g), 100)\n",
            " = _checked_at(_err, b, ",
            "\nTARGET = m\n",
            "\nTARGET_CHECKED = _checked_m\n",
            "model.lapis:2:",
        ] {
            assert!(py.contains(want), "missing {want:?} in\n{py}");
        }
        assert_eq!(py.matches("def sq(").count(), 1, "{py}");
        assert!(!py.contains("_checked_sq"), "{py}");
    }

    #[test]
    fn declarations_are_checked_where_they_are_written() {
        let d = dir("decls", MODEL);
        let errs = load(
            &d,
            "    data { int N; vector[N] y; real<lower=N> x; matrix[N, z] M; }
    parameters { real mu; real<lower=0> sigma; vector[M] v; }
    log_density = ./model.lapis::m(y, mu, sigma);",
        )
        .unwrap_err();
        assert!(
            errs.iter()
                .any(|e| e.starts_with("s.lapsampler:3:59: `z` in a matrix's column count")),
            "{errs:?}"
        );
        assert!(
            errs.iter().any(|e| e.contains("`M` in a vector's size")),
            "{errs:?}"
        );
        // A syntax error inside `data { }` points into the .lapsampler.
        let errs = load(&d, "    data { int N vector[N] y; }\n    parameters { real mu; }\n    log_density = ./model.lapis::m(y, mu, mu);").unwrap_err();
        assert!(
            errs[0].starts_with("s.lapsampler:3:18: syntax error"),
            "{errs:?}"
        );
    }

    #[test]
    fn the_call_is_checked_against_the_function() {
        let d = dir("call", MODEL);
        for (density, want) in [
            (
                "./model.lapis::m(mu, y, sigma)",
                "`mu` is a real, but `m` takes a vector as `y`",
            ),
            (
                "./model.lapis::m(y, mu)",
                "`m` takes 3 arguments, 2 are passed",
            ),
            (
                "./model.lapis::nope(y, mu, sigma)",
                "there is no function `nope`; the functions are: helper, m, unused",
            ),
            (
                "./missing.lapis::m(y, mu, sigma)",
                "missing.lapis does not exist",
            ),
            ("gp::m(y, mu, sigma)", "`gp` is not imported"),
            ("./model.lapis::m(y, mu, tau)", "`tau` is not declared"),
        ] {
            let body = BODY.replace("./model.lapis::m(y, mu, sigma)", density);
            let errs = load(&d, &body).unwrap_err();
            assert!(errs.iter().any(|e| e.contains(want)), "{density}: {errs:?}");
        }
    }

    #[test]
    fn the_target_rules_hold_in_every_function_the_density_reaches() {
        let d = dir(
            "rules",
            "functions {
  real inner(real x) {
    real s = 0;
    while (s < x) { s += 1; }
    for (i in 1:3) { if (i == 2) break; s += normal_rng(0, 1); }
    return s + lp + log_density(q) + log_density(rep_vector(x, 1));
  }
  real m(vector y, real mu, real sigma) { return inner(mu) + normal_lpdf(y | mu, sigma); }
}
",
        );
        let errs = load(&d, BODY).unwrap_err();
        for want in [
            "model.lapis:4:5: `while` in a target: `m` is a log density",
            "model.lapis:5:34: `break` in a target",
            "model.lapis:5:46: `normal_rng()` draws random numbers",
            "model.lapis:6:16: `lp` (the sampler's context) in a target",
            "model.lapis:6:33: `q` (the sampler's context) in a target",
            "model.lapis:6:38: `log_density()` (the sampler's context) in a target",
        ] {
            assert!(errs.iter().any(|e| e.contains(want)), "{want}: {errs:?}");
        }
    }

    /// A batched target with a mistake reports that mistake only, not also
    /// "sgld uses batches: ... this sampler has no target".
    #[test]
    fn a_broken_batched_target_is_one_error_not_two() {
        let d = dir(
            "batch_cascade",
            "functions {\n  real p(real mu) { return normal_lpdf(mu | 0, 1); }\n  \
             real l(vector y, real mu) { return normal_lpdf(y | mu, 1); }\n}\n",
        );
        let src = "sampler s {\n  target {\n    data { int<lower=1> N; batch(10) { vector[N] y; } }\n    \
                   parameters { real mu; }\n    log_prior = ./model.lapis::p(mu);\n    \
                   log_likelihood = ./model.lapis::p(mu);\n  }\n  kernel { rest : sgld(); }\n}\n";
        let errs: Vec<String> = SamplerFile::from_source("s.lapsampler", src.to_string(), &d)
            .unwrap_err()
            .iter()
            .map(|e| e.to_string())
            .collect();
        assert!(
            errs.iter()
                .any(|e| e.contains("takes none of the batched data")),
            "{errs:?}"
        );
        assert!(!errs.iter().any(|e| e.contains("uses batches")), "{errs:?}");
    }

    /// S13: the constrained types and offset/multiplier, and what they
    /// become in the function.
    #[test]
    fn constrained_parameters_parse_and_check() {
        let d = dir(
            "s13",
            "functions {
  real m(vector y, real mu, real tau, vector th, vector s, vector c, vector p, matrix L) {
    return normal_lpdf(y | mu, tau) + sum(th) + sum(s) + sum(c) + sum(p) + L[2, 1];
  }
}
",
        );
        let body = |params: &str| {
            format!(
                "    data {{ int N; int K; vector[N] y; }}\n    parameters {{ {params} }}\n    \
                 log_density = ./model.lapis::m(y, mu, tau, th, s, c, p, L);"
            )
        };
        let rest = "simplex[K] s; ordered[K - 1] c; positive_ordered[2] p; \
                    cholesky_factor_corr[K] L;";
        let f = load(
            &d,
            &body(&format!(
                "real mu; real<lower=0> tau; vector<offset=mu, multiplier=2 * tau>[N] th; {rest}"
            )),
        )
        .unwrap();
        let p = &f.target.as_ref().unwrap().parameters;
        assert!(matches!(
            &p[2].constraint,
            Constraint::Affine {
                offset: Some(_),
                multiplier: Some(_)
            }
        ));
        assert_eq!(
            p[3..].iter().map(|v| &v.constraint).collect::<Vec<_>>(),
            [
                &Constraint::Simplex,
                &Constraint::Ordered,
                &Constraint::PositiveOrdered,
                &Constraint::CholeskyFactorCorr
            ]
        );
        assert!(matches!(p[6].shape, Shape::Matrix(..)));

        for (params, want) in [
            // Only what is declared before it, and only scalars.
            (
                "vector<offset=mu>[N] th; real mu; real<lower=0> tau;",
                "`mu` in an offset: it may use only numbers and int or real data and real \
                 parameters declared before it",
            ),
            (
                "real mu; real<lower=0> tau; vector<multiplier=y>[N] th;",
                "`y` in a multiplier",
            ),
            // A bound still reads data only.
            (
                "real mu; real<lower=mu> tau; vector[N] th;",
                "`mu` in a lower bound: it may use only numbers and int or real data declared",
            ),
        ] {
            let errs = load(&d, &body(&format!("{params} {rest}"))).unwrap_err();
            assert!(errs.iter().any(|e| e.contains(want)), "{params}: {errs:?}");
        }
        for (data, params, want) in [
            (
                "simplex[3] y;",
                "real mu;",
                "`y` is data: a constrained type is for parameters. help: declare `vector[K]`",
            ),
            (
                "real<offset=1> y;",
                "real mu;",
                "`y` is data: `offset` and `multiplier`",
            ),
            (
                "array[2] simplex[3] y;",
                "real mu;",
                "`simplex` is for a target's parameters",
            ),
            ("int K;", "array[K] ordered[3] mu;", "an array of `ordered`"),
        ] {
            let errs = load(
                &d,
                &format!(
                    "    data {{ {data} }}\n    parameters {{ {params} }}\n    \
                     log_density = ./model.lapis::m(mu);"
                ),
            )
            .unwrap_err();
            assert!(errs.iter().any(|e| e.contains(want)), "{params}: {errs:?}");
        }
    }

    /// Stan's other constrained types name themselves, not "expected a type".
    #[test]
    fn a_stan_only_type_is_named() {
        let d = dir("simplex", MODEL);
        let errs = load(
            &d,
            "    data { int<lower=0> N; vector[N] y; }
    parameters { unit_vector[3] mu; real<lower=0> sigma; }
    log_density = ./model.lapis::m(y, mu, sigma);",
        )
        .unwrap_err();
        assert!(
            errs.iter().any(|e| e.contains(
                "s.lapsampler:4:18: `unit_vector` is a Stan type that a target does not have"
            )),
            "{errs:?}"
        );
    }

    /// `a[group]` (Stan's multiple indexing) in a target: a vector read
    /// at an array of data indices, lowered to one gather. Not assignable,
    /// and the indices must be a variable.
    #[test]
    fn a_vector_can_be_indexed_by_an_array_of_ints() {
        let d = dir(
            "multi",
            "functions {
  real m(array[] int g, vector y, vector a, real sigma) {
    return normal_lpdf(y | a[g], sigma);
  }
}
",
        );
        let body = "    data { int<lower=1> N; int<lower=1> J; array[] int<lower=1, upper=J> g; vector[N] y; }
    parameters { vector[J] a; real<lower=0> sigma; }
    log_density = ./model.lapis::m(g, y, a, sigma);";
        let f = load(&d, body).unwrap();
        let module = &f.target.as_ref().unwrap().checked;
        let py = crate::lapis::jax_emit::emit_target_entries(
            module,
            &crate::lapis::builtins::Registry::standard(),
            "t",
            &[("TARGET", "m")],
        )
        .unwrap();
        assert!(py.contains("_rt.multi_get(a, g)"), "{py}");
        // What JAX differentiates has no run-time checks; its copy has.
        let (plain, checked) = py.split_once("def _checked_m").expect("a checked copy");
        assert!(!plain.contains("multi_out_of_range"), "{py}");
        assert!(checked.contains("_rt.multi_out_of_range(a, g)"), "{py}");

        let assign = dir(
            "multi_assign",
            "functions {
  real m(array[] int g, vector y, vector a, real sigma) {
    vector[rows(a)] b = a;
    b[g] = y;
    return normal_lpdf(y | b[g], sigma);
  }
}
",
        );
        let errs = load(&assign, body).unwrap_err();
        assert!(
            errs.iter().any(
                |e| e.contains("model.lapis:4:7: an index must be an int, this is array[] int")
            ),
            "{errs:?}"
        );
    }

    #[test]
    fn a_loop_is_a_warning_and_a_fixed_one_is_not() {
        let d = dir(
            "loops",
            "functions {
  real m(vector y, real mu, real sigma) {
    real s = 0;
    for (n in 1:rows(y)) { s += normal_lpdf(y[n] | mu, sigma); }
    for (k in 1:3) { s += 0; }
    return s;
  }
}
",
        );
        let f = load(&d, BODY).unwrap();
        let w: Vec<String> = f
            .warnings
            .iter()
            .map(|e| e.to_string())
            // A target runs only on JAX, where mala() adapts: no CPU note.
            .collect();
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(
            w[0].contains("model.lapis:4:5: a loop in a target"),
            "{w:?}"
        );
    }

    #[test]
    fn structure_errors() {
        let d = dir("structure", MODEL);
        for (body, want) in [
            ("    data { int N; }\n    log_density = ./model.lapis::m(N);", "declares no parameters"),
            ("    parameters { real mu; }", "has no `log_density"),
            ("    parameters { int k; }\n    log_density = ./model.lapis::helper(k);", "parameter `k` is an int"),
            ("    data { real x = 1; }\n    parameters { real mu; }\n    log_density = ./model.lapis::helper(mu);", "has a value here"),
            ("    data { array[<= 3] int g; }\n    parameters { real mu; }\n    log_density = ./model.lapis::helper(mu);", "takes its length from the data"),
            // S1: target declarations follow the Lapis name rule.
            ("    data { int n__obs; }\n    parameters { real mu; }\n    log_density = ./model.lapis::helper(mu);", "`n__obs`: `__` is reserved for names laplace generates"),
            // S16: an array parameter is not "in a target's data".
            ("    parameters { real mu; array[2] real z; }\n    log_density = ./model.lapis::helper(mu);", "`z` is an array: a target's parameters cannot be arrays in this release"),
            ("    parameters { real mu; real mu; }\n    log_density = ./model.lapis::helper(mu);", "`mu` is already declared"),
            ("    parameters { real mu; }\n    parameters { real nu; }\n    log_density = ./model.lapis::helper(mu);", "`parameters` is given twice"),
        ] {
            let errs = load(&d, body).unwrap_err();
            assert!(errs.iter().any(|e| e.contains(want)), "{body}: {errs:?}");
        }
        // A parameter the density never sees: a warning.
        let f = load(
            &d,
            "    parameters { real mu; real nu; }\n    log_density = ./model.lapis::helper(mu);",
        )
        .unwrap();
        assert!(f
            .warnings
            .iter()
            .any(|w| w.message.contains("parameter `nu` is not passed")));
    }

    const BATCHED: &str = "functions {
  real prior(vector beta) { return normal_lpdf(beta | 0, 10); }
  real lik(matrix X, vector y, vector beta) { return normal_lpdf(y | X * beta, 1); }
}
";

    const BATCHED_BODY: &str = "    data {
      int<lower=1> N;
      int<lower=1> D;
      batch(100) { matrix[N, D] X; vector[N] y; }
      real mybatch_scale;
    }
    parameters { vector[D] beta; }
    log_prior = ./model.lapis::prior(beta);
    log_likelihood = ./model.lapis::lik(X, y, beta);";

    /// JAX step 9: `batch(n) { }` data, `log_prior` and `log_likelihood`;
    /// the batched declarations stay in `data`, in order, and a name like
    /// `mybatch_scale` is not taken for a batch group.
    #[test]
    fn a_batched_target_parses_and_checks() {
        let d = dir("batched", BATCHED);
        let f = load(&d, BATCHED_BODY).unwrap();
        let t = f.target.as_ref().unwrap();
        assert_eq!(
            t.data.iter().map(|v| v.name.as_str()).collect::<Vec<_>>(),
            ["N", "D", "X", "y", "mybatch_scale"]
        );
        assert_eq!(
            (t.entry.as_str(), &t.args[..]),
            ("prior", &["beta".to_string()][..])
        );
        let b = t.batch.as_ref().unwrap();
        assert_eq!(b.size, 100);
        assert_eq!(b.vars, ["X", "y"]);
        assert_eq!(b.likelihood, "lik");
        assert_eq!(b.likelihood_args, ["X", "y", "beta"]);
        // Both functions are emitted, once each.
        let py = crate::lapis::jax_emit::emit_target_entries(
            &t.checked,
            &Registry::standard(),
            &t.label,
            &[("PRIOR", "prior"), ("LIKELIHOOD", "lik")],
        )
        .unwrap();
        assert!(py.contains("\nPRIOR = prior\nLIKELIHOOD = lik\n"), "{py}");
        assert_eq!(py.matches("\ndef prior(").count(), 1);
    }

    #[test]
    fn batched_targets_are_checked() {
        let d = dir("batched_errors", BATCHED);
        let data = "    data { int<lower=1> N; int<lower=1> D; batch(100) { matrix[N, D] X; vector[N] y; } }\n    parameters { vector[D] beta; }\n";
        for (body, want) in [
            (
                format!("{data}    log_density = ./model.lapis::prior(beta);"),
                "names `log_prior = ...;` (no batched",
            ),
            (
                format!("{data}    log_prior = ./model.lapis::prior(beta);"),
                "needs `log_likelihood = ...;` too",
            ),
            (
                "    data { int<lower=1> N; vector[N] y; }\n    parameters { vector[1] beta; }\n    log_prior = ./model.lapis::prior(beta);\n    log_likelihood = ./model.lapis::prior(beta);".to_string(),
                "are for a target with batched data",
            ),
            (
                format!("{data}    log_prior = ./model.lapis::lik(X, y, beta);\n    log_likelihood = ./model.lapis::lik(X, y, beta);"),
                "`X` is batched data: the prior",
            ),
            (
                format!("{data}    log_prior = ./model.lapis::prior(beta);\n    log_likelihood = ./model.lapis::prior(beta);"),
                "takes none of the batched data (X, y)",
            ),
            (
                "    data { int N; batch(10) { int k; vector[N] y; } }\n    parameters { vector[1] beta; }\n    log_prior = ./model.lapis::prior(beta);\n    log_likelihood = ./model.lapis::lik(y, y, beta);".to_string(),
                "`k` in batch(n) { } is a single number",
            ),
            (
                // Rough edge 61, after S8: a size that is not an int.
                "    data { int N; batch(10) { array[real] int k; } }\n    parameters { vector[1] beta; }\n    log_prior = ./model.lapis::prior(beta);\n    log_likelihood = ./model.lapis::prior(beta);".to_string(),
                "`array[real] int k`: an array's length is an int, `array[N] ...`. help: or \
                 write `array[] int k` to take the length from the data",
            ),
            (
                "    data { int N; batch(0) { vector[N] y; } }\n    parameters { vector[1] beta; }\n    log_prior = ./model.lapis::prior(beta);\n    log_likelihood = ./model.lapis::prior(beta);".to_string(),
                "batch(0)",
            ),
            (
                "    data { int N; batch(5) { vector[N] y; } batch(5) { vector[N] z; } }\n    parameters { vector[1] beta; }\n    log_prior = ./model.lapis::prior(beta);\n    log_likelihood = ./model.lapis::prior(beta);".to_string(),
                "`batch(n)` is given twice",
            ),
        ] {
            let errs = load(&d, &body).unwrap_err();
            assert!(errs.iter().any(|e| e.contains(want)), "{body}: {errs:?}");
        }
    }

    /// S11: optimizing reads the full density, which a batched target is
    /// there to avoid; the message says so.
    #[test]
    fn a_batched_target_cannot_be_optimized_first() {
        let d = dir("batched_optimize", BATCHED);
        let src = format!(
            "sampler s {{\n  target {{\n{BATCHED_BODY}\n  }}\n  init {{ optimize(method = lbfgs); }}\n  \
             kernel {{ rest : sgld(); }}\n}}\n"
        );
        let errs = SamplerFile::from_source("s.lapsampler", src, &d).unwrap_err();
        assert!(
            errs.iter()
                .any(|e| e.to_string().contains("needs the full log density")
                    && e.to_string().contains("`--init <radius>`")),
            "{errs:?}"
        );
    }

    /// A `uses batches` kernel needs a batched target; sgld and sghmc
    /// are found by name and take no `step_size`.
    #[test]
    fn sg_kernels_need_a_batched_target() {
        let d = dir("sg", BATCHED);
        let with = |kernel: &str, body: &str| {
            let src = format!(
                "sampler s {{\n  target {{\n{body}\n  }}\n  kernel {{ rest : {kernel}; }}\n}}\n"
            );
            SamplerFile::from_source("s.lapsampler", src, &d)
                .map_err(|es| es.iter().map(|e| e.to_string()).collect::<Vec<_>>())
        };
        for k in ["sgld()", "sghmc(noise = 0.05, friction = 2)"] {
            with(k, BATCHED_BODY).unwrap_or_else(|e| panic!("{k}: {e:#?}"));
        }
        let unbatched = "    data { int<lower=1> N; vector[N] y; }\n    parameters { vector[1] beta; }\n    log_density = ./model.lapis::prior(beta);";
        for (k, body, want) in [
            (
                "sgld()",
                unbatched,
                "sgld uses batches: it needs a `target { }` with batched data",
            ),
            ("sgld(step_size = 0.1)", BATCHED_BODY, "step_size"),
            ("sgld(noise = -1)", BATCHED_BODY, "noise"),
        ] {
            let errs = with(k, body).unwrap_err();
            assert!(errs.iter().any(|e| e.contains(want)), "{k}: {errs:?}");
        }
    }
}
