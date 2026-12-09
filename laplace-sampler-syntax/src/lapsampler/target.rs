//! JAX step 5: a `.lapsampler`'s `target { }`, checked without data.
//!
//! ```text
//! target {
//!   data       { int<lower=0> N; vector[N] y; }
//!   parameters { real mu; real<lower=0> sigma; }
//!   log_density = ./model.lapkernel::normal_model(y, mu, sigma);
//! }
//! ```
//!
//! The declarations are lapkernel declarations (the same parser). What a
//! target may declare, in version 1:
//!
//! - **data**: `int`, `real`, `vector[n]`, `matrix[r, c]`, and `array[] T`
//!   of those (one level; its length is the data's). Bounds are checked
//!   against the data.
//! - **parameters**: `real`, `vector[n]`, `matrix[r, c]`, each with
//!   `<lower=a>`, `<upper=b>` or both: Stan's transforms, so the
//!   unconstrained scale is Stan's.
//! - **sizes** are int expressions of earlier int data and numbers (`+ - *
//!   /`, `/` rounding toward zero as in Stan); **bounds** are expressions of
//!   earlier int or real data and numbers.
//!
//! `log_density` names a function in a local `.lapkernel` file (with the
//! shared functions of its directory, as for kernels) or in an imported
//! package: a model package's `models/` files, or a kernel package's
//! `kernels/` shared functions. It passes the function data and parameter
//! names. The
//! function is checked as the JAX backend runs it (`check::check_target`).

use std::collections::HashMap;
use std::path::Path;

use crate::lapkernel::ast::{BinOp, Decl, Expr, ExprKind, FunDef, Span, TypeExpr, UnOp};
use crate::lapkernel::builtins::Registry;
use crate::lapkernel::check::{check_target, Checked};
use crate::lapkernel::file::package_functions;
use crate::lapkernel::types::{Size, Ty};
use crate::lapkernel::LapError;
use crate::libraries::KernelPackage;

use super::parse::{DensitySource, TargetBlock};

/// What a declared variable holds.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Int,
    Real,
    /// `vector[n]`.
    Vector(Expr),
    /// `matrix[r, c]`.
    Matrix(Expr, Expr),
    /// `array[] T` (data only): as many elements as the data has.
    Array(Box<Shape>),
}

impl Shape {
    /// The type its value has in a lapkernel function.
    pub fn ty(&self) -> Ty {
        match self {
            Shape::Int => Ty::Int,
            Shape::Real => Ty::Real,
            Shape::Vector(_) => Ty::Vector(Size::Unknown),
            Shape::Matrix(..) => Ty::Matrix(Size::Unknown, Size::Unknown),
            Shape::Array(e) => Ty::Array(Box::new(e.ty()), None),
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
    pub span: Span,
}

/// A checked `target { }`.
#[derive(Clone, Debug)]
pub struct TargetSpec {
    pub data: Vec<TargetVar>,
    pub parameters: Vec<TargetVar>,
    /// The log density's function, and the names passed to it.
    pub entry: String,
    pub args: Vec<String>,
    /// Its functions, checked (`kernel.functions`: every function in scope).
    pub checked: Checked,
    /// Where the functions come from, for provenance: `./model.lapkernel`
    /// as written, or `package <name> <version>`.
    pub label: String,
    /// The files the functions come from, `(name, source)`: hashed into
    /// the compiled module's cache key and the CSV provenance.
    pub sources: Vec<(String, String)>,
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

/// The type of a size or bound expression over `scalars` (earlier data:
/// name -> int or real), or an error at the first thing it may not use.
fn scalar_expr(c: &mut Ctx, e: &Expr, scalars: &HashMap<String, Ty>, what: &str) -> Option<Ty> {
    match &e.kind {
        ExprKind::Int(_) => Some(Ty::Int),
        ExprKind::Real(_) => Some(Ty::Real),
        ExprKind::Var(n) => match scalars.get(n) {
            Some(t) => Some(t.clone()),
            None => {
                c.err(
                    e.span,
                    format!(
                        "`{n}` in {what}: it may use only numbers and int or real data declared \
                         before it"
                    ),
                );
                None
            }
        },
        ExprKind::Unary(UnOp::Neg, a) => scalar_expr(c, a, scalars, what),
        ExprKind::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, a, b) => {
            let (a, b) = (
                scalar_expr(c, a, scalars, what),
                scalar_expr(c, b, scalars, what),
            );
            match (a?, b?) {
                (Ty::Int, Ty::Int) => Some(Ty::Int),
                _ => Some(Ty::Real),
            }
        }
        _ => {
            c.err(
                e.span,
                format!("{what} may use only numbers, data names, `+`, `-`, `*` and `/`"),
            );
            None
        }
    }
}

fn int_size(c: &mut Ctx, e: &Expr, scalars: &HashMap<String, Ty>, what: &str) {
    if let Some(t) = scalar_expr(c, e, scalars, what) {
        if t != Ty::Int {
            c.err(e.span, format!("{what} must be an int, this is a {t}"));
        }
    }
}

/// One declaration, data (`data = true`) or a parameter.
fn declaration(
    c: &mut Ctx,
    d: &Decl,
    data: bool,
    scalars: &HashMap<String, Ty>,
) -> Option<TargetVar> {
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
            TypeExpr::Array(_, Some(cap)) if top => {
                c.err(
                    cap.span,
                    format!(
                        "`{}`: an array in a target takes its length from the data; write \
                         `array[] ...` without a capacity",
                        d.name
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
                            "real, vector or matrix"
                        }
                    ),
                );
                return None;
            }
        })
    };
    let shape = match &d.ty {
        TypeExpr::Array(inner, None) if data => {
            let inner = shape_of(c, inner, false)?;
            Shape::Array(Box::new(inner))
        }
        t => shape_of(c, t, true)?,
    };
    for (b, which) in [(&d.bounds.lower, "lower"), (&d.bounds.upper, "upper")] {
        if let Some(e) = b {
            scalar_expr(c, e, scalars, &format!("a {which} bound"));
        }
    }
    Some(TargetVar {
        name: d.name.clone(),
        shape,
        lower: d.bounds.lower.clone(),
        upper: d.bounds.upper.clone(),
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
    for (list, is_data) in [(&t.data, true), (&t.parameters, false)] {
        for d in list {
            if let Some(sp) = names.get(&d.name) {
                let sp = *sp;
                c.err(d.span, format!("`{}` is already declared at {sp}", d.name));
                continue;
            }
            names.insert(d.name.clone(), d.span);
            if let Some(v) = declaration(&mut c, d, is_data, &scalars) {
                if is_data {
                    if matches!(v.shape, Shape::Int | Shape::Real) {
                        scalars.insert(v.name.clone(), v.shape.ty());
                    }
                    data.push(v);
                } else {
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

    let Some(den) = &t.density else {
        c.err(
            t.span,
            "the target has no `log_density = <function>(<data and parameter names>);`",
        );
        return Err(c.errors);
    };
    // The names passed.
    let mut args = vec![];
    for (n, sp) in &den.args {
        let v = data.iter().chain(&parameters).find(|v| &v.name == n);
        match v {
            Some(v) => args.push((n.clone(), v.shape.ty())),
            None if names.contains_key(n) => {} // declared, but in error
            None => c.err(
                *sp,
                format!("`{n}` is not declared in the target's `data {{ }}` or `parameters {{ }}`"),
            ),
        }
    }
    for p in &parameters {
        if !den.args.iter().any(|(n, _)| n == &p.name) {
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

    // The functions.
    let (functions, sources, label): (Vec<FunDef>, Vec<(String, String)>, String) = match &den
        .source
    {
        DensitySource::None => {
            c.err(
                den.span,
                format!(
                    "say where `{}` is defined: `./file.lapkernel::{0}(...)` for a local \
                         file, or `package::{0}(...)` for an imported package",
                    den.name
                ),
            );
            return Err(c.errors);
        }
        DensitySource::Path(p) => {
            let path = dir.join(p.strip_prefix("./").unwrap_or(p));
            let shown = path.display().to_string();
            if !path.is_file() {
                c.err(den.span, format!("{shown} does not exist"));
                return Err(c.errors);
            }
            let src = match std::fs::read_to_string(&path) {
                Ok(s) => s,
                Err(e) => {
                    c.err(den.span, format!("cannot read {shown}: {e}"));
                    return Err(c.errors);
                }
            };
            // Parsed here, checked by check_target: an error in the
            // file is reported at its own line.
            match crate::lapkernel::parse::parse(&shown, &src) {
                Err(e) => {
                    c.errors.push(e);
                    return Err(c.errors);
                }
                Ok(k) => {
                    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
                    let own = path.file_name().map(|n| n.to_string_lossy().to_string());
                    let label = |n: &str| match parent {
                        Some(p) => p.join(n).display().to_string(),
                        None => n.to_string(),
                    };
                    let (mut funs, package_sources, _skipped) =
                        package_functions(parent.unwrap_or(Path::new(".")), own.as_deref(), &label);
                    funs.extend(k.shared.iter().cloned());
                    let mut sources = vec![(shown.clone(), src)];
                    sources.extend(package_sources);
                    (funs, sources, p.clone())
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
                return Err(c.errors);
            };
            let name = lib.name.clone();
            let sub = lib.functions_dir();
            let (funs, sources, _skipped) =
                package_functions(&lib.dir.join(sub), None, &move |f: &str| {
                    format!("{name}/{sub}/{f}")
                });
            (
                funs,
                sources,
                format!("package {} {}", lib.name, lib.version),
            )
        }
    };
    let checked = match check_target(
        &functions,
        &den.name,
        &args,
        (file, den.span),
        &Registry::standard(),
    ) {
        Ok(k) => Some(k),
        Err(es) => {
            c.errors.extend(es);
            None
        }
    };
    if !c.errors.is_empty() {
        return Err(c.errors);
    }
    let mut checked = checked.expect("no errors");
    checked.warnings.extend(c.warnings);
    Ok(TargetSpec {
        data,
        parameters,
        entry: den.name.clone(),
        args: den.args.iter().map(|(n, _)| n.clone()).collect(),
        checked,
        label,
        sources,
        span: t.span,
    })
}

#[cfg(test)]
mod tests {
    use super::super::SamplerFile;
    use crate::lapkernel::builtins::Registry;
    use crate::lapkernel::jax_emit::emit_target;

    /// A directory with `model.lapkernel` holding `functions`.
    fn dir(name: &str, functions: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("laplace_target_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("model.lapkernel"), functions).unwrap();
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
    log_density = ./model.lapkernel::m(y, mu, sigma);";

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

    #[test]
    fn declarations_are_checked_where_they_are_written() {
        let d = dir("decls", MODEL);
        let errs = load(
            &d,
            "    data { int N; vector[N] y; real<lower=N> x; matrix[N, z] M; }
    parameters { real mu; real<lower=0> sigma; vector[M] v; }
    log_density = ./model.lapkernel::m(y, mu, sigma);",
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
        let errs = load(&d, "    data { int N vector[N] y; }\n    parameters { real mu; }\n    log_density = ./model.lapkernel::m(y, mu, mu);").unwrap_err();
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
                "./model.lapkernel::m(mu, y, sigma)",
                "`mu` is a real, but `m` takes a vector as `y`",
            ),
            (
                "./model.lapkernel::m(y, mu)",
                "`m` takes 3 arguments, 2 are passed",
            ),
            (
                "./model.lapkernel::nope(y, mu, sigma)",
                "there is no function `nope`; the functions are: helper, m, unused",
            ),
            (
                "./missing.lapkernel::m(y, mu, sigma)",
                "missing.lapkernel does not exist",
            ),
            ("gp::m(y, mu, sigma)", "`gp` is not imported"),
            ("./model.lapkernel::m(y, mu, tau)", "`tau` is not declared"),
        ] {
            let body = BODY.replace("./model.lapkernel::m(y, mu, sigma)", density);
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
            "model.lapkernel:4:5: `while` in a target: `m` is a log density",
            "model.lapkernel:5:34: `break` in a target",
            "model.lapkernel:5:46: `normal_rng()` draws random numbers",
            "model.lapkernel:6:16: `lp` (the sampler's context) in a target",
            "model.lapkernel:6:33: `q` (the sampler's context) in a target",
            "model.lapkernel:6:38: `log_density()` (the sampler's context) in a target",
        ] {
            assert!(errs.iter().any(|e| e.contains(want)), "{want}: {errs:?}");
        }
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
        let w: Vec<String> = f.warnings.iter().map(|e| e.to_string()).collect();
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(
            w[0].contains("model.lapkernel:4:5: a loop in a target"),
            "{w:?}"
        );
    }

    #[test]
    fn structure_errors() {
        let d = dir("structure", MODEL);
        for (body, want) in [
            ("    data { int N; }\n    log_density = ./model.lapkernel::m(N);", "declares no parameters"),
            ("    parameters { real mu; }", "has no `log_density"),
            ("    parameters { int k; }\n    log_density = ./model.lapkernel::helper(k);", "parameter `k` is an int"),
            ("    data { real x = 1; }\n    parameters { real mu; }\n    log_density = ./model.lapkernel::helper(mu);", "has a value here"),
            ("    data { array[<= 3] int g; }\n    parameters { real mu; }\n    log_density = ./model.lapkernel::helper(mu);", "takes its length from the data"),
            ("    parameters { real mu; real mu; }\n    log_density = ./model.lapkernel::helper(mu);", "`mu` is already declared"),
            ("    parameters { real mu; }\n    parameters { real nu; }\n    log_density = ./model.lapkernel::helper(mu);", "`parameters` is given twice"),
        ] {
            let errs = load(&d, body).unwrap_err();
            assert!(errs.iter().any(|e| e.contains(want)), "{body}: {errs:?}");
        }
        // A parameter the density never sees: a warning.
        let f = load(&d, "    parameters { real mu; real nu; }\n    log_density = ./model.lapkernel::helper(mu);").unwrap();
        assert!(f
            .warnings
            .iter()
            .any(|w| w.message.contains("parameter `nu` is not passed")));
    }
}
