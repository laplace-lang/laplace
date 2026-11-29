//! `.lapsampler` files: composing kernels over parameter blocks (Level 2,
//! Phase 3.5).
//!
//! [`SamplerFile::load`] parses a file and checks everything that does not
//! need the model: kernel names and settings, local `.lapkernel` files
//! (parsed and checked), library kernels (`import` + `pkg::kernel`, resolved
//! through the project's laplace.lock, Phase 4.2), the adapt contracts,
//! structure. laplace-sample's `SamplerRuntime::instantiate` then checks the
//! blocks against the model's parameters (coverage, D2) and builds the
//! kernel tree. `laplace sampler check` runs both, the second when given a
//! model.
//!
//! Every error is `file:line:column`.

pub mod parse;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::builtin_kernels::{BuiltIn, SamplerSpec};
use crate::lapkernel::ast::Span;
use crate::lapkernel::check::AdaptKind;
use crate::lapkernel::file::LapKernelFile;
use crate::lapkernel::LapError;
use crate::libraries::{resolve_import, KernelPackage, Project};
use parse::{Arg, ArgValue, InitBlock, KExpr, LineTarget, SamplerAst, WordValue};

/// `optimize(iterations = ...)` when not given: Stan's `optimize` default.
pub const DEFAULT_OPTIMIZE_ITERATIONS: u64 = 2000;
/// `on_failure = restart`: new random starts tried after the first, at most.
pub const MAX_OPTIMIZE_RESTARTS: u64 = 3;

/// `init { optimize(...) }` (extensions E5), checked.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizeSettings {
    /// The number of chains, one optimum each; `None`: `--chains` decides.
    pub starts: Option<u64>,
    /// L-BFGS iterations at most; reaching it without converging fails the
    /// start.
    pub iterations: u64,
    /// `on_failure = restart` (the default since the B1 review): a failed
    /// start is redrawn from the chain's own stream, up to
    /// [`MAX_OPTIMIZE_RESTARTS`] times. `on_failure = error`: an error.
    pub restart: bool,
    /// `metric = hessian | hessian_adapt;` (B1): each chain's dense metric
    /// is -H^-1, the Hessian at its optimum; `None` without one.
    pub metric: Option<InitMetric>,
}

/// `init { metric = ...; }` (B1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitMetric {
    /// `metric = hessian`: -H^-1, kept for the whole run; warmup adapts
    /// only the step size (the default since the B1 review).
    Hessian,
    /// `metric = hessian_adapt`: -H^-1 to start, then Stan's windows adapt
    /// the metric as usual.
    HessianAdapt,
}

impl InitMetric {
    /// As written in the file.
    pub fn word(self) -> &'static str {
        match self {
            Self::Hessian => "hessian",
            Self::HessianAdapt => "hessian_adapt",
        }
    }
}

impl OptimizeSettings {
    /// Canonical text, for the CSV header: every setting, defaults filled in.
    pub fn text(&self) -> String {
        let starts = match self.starts {
            Some(n) => format!("starts = {n}, "),
            None => String::new(),
        };
        let metric = match self.metric {
            Some(m) => format!("; metric = {}", m.word()),
            None => String::new(),
        };
        format!(
            "optimize(method = lbfgs, {starts}iterations = {}, on_failure = {}){metric}",
            self.iterations,
            if self.restart { "restart" } else { "error" }
        )
    }
}

/// The values of a `.lapsampler`'s `hessian = ...;` (B1), as `--hessian`
/// spells them.
pub const HESSIAN_MODES: &[&str] = &["finite-diff", "autodiff"];

/// The `init { }` block's checks; the settings when they pass.
fn check_init(c: &mut Ctx, init: &InitBlock) -> Option<OptimizeSettings> {
    let mut settings = OptimizeSettings {
        starts: None,
        iterations: DEFAULT_OPTIMIZE_ITERATIONS,
        restart: true,
        metric: None,
    };
    if init.optimize.is_empty() && init.settings.is_empty() {
        c.err(
            init.span,
            "`init { }` is empty: write `optimize(...);` or remove it",
        );
        return None;
    }
    for extra in init.optimize.iter().skip(1) {
        c.err(extra.span, "`optimize(...)` is given twice in `init { }`");
    }
    let mut seen_settings: Vec<&str> = vec![];
    for s in &init.settings {
        if seen_settings.contains(&s.name.as_str()) {
            c.err(
                s.span,
                format!("`{}` is given twice in `init {{ }}`", s.name),
            );
            continue;
        }
        seen_settings.push(&s.name);
        match (s.name.as_str(), s.value.as_str()) {
            ("metric", "hessian") => settings.metric = Some(InitMetric::Hessian),
            ("metric", "hessian_adapt") => settings.metric = Some(InitMetric::HessianAdapt),
            ("metric", v) => c.err(
                s.value_span,
                format!(
                    "`metric = {v}`: expected hessian (the dense metric -H^-1 at each chain's \
                     optimum, kept) or hessian_adapt (-H^-1, then adapted in warmup)"
                ),
            ),
            (other, _) => c.err(
                s.span,
                format!("unknown init setting `{other}`; expected metric"),
            ),
        }
    }
    let Some(opt) = init.optimize.first() else {
        c.err(init.span, "`init { }` needs `optimize(...);`");
        return None;
    };
    let whole = |v: &WordValue| match v {
        WordValue::Number(x) if *x >= 1.0 && x.fract() == 0.0 && *x <= u32::MAX as f64 => {
            Some(*x as u64)
        }
        _ => None,
    };
    let mut seen: Vec<&str> = vec![];
    for a in &opt.args {
        if seen.contains(&a.name.as_str()) {
            c.err(a.span, format!("`{}` is given twice", a.name));
            continue;
        }
        seen.push(&a.name);
        match (a.name.as_str(), &a.value) {
            ("method", WordValue::Word(w)) if w == "lbfgs" => {}
            ("method", v) => c.err(a.span, format!("`method = {v}`: the only method is lbfgs")),
            ("starts", v) => match whole(v) {
                Some(n) => settings.starts = Some(n),
                None => c.err(
                    a.span,
                    format!("`starts` must be a whole number >= 1, got {v}"),
                ),
            },
            ("iterations", v) => match whole(v) {
                Some(n) => settings.iterations = n,
                None => c.err(
                    a.span,
                    format!("`iterations` must be a whole number >= 1, got {v}"),
                ),
            },
            ("on_failure", WordValue::Word(w)) if w == "error" => settings.restart = false,
            ("on_failure", WordValue::Word(w)) if w == "restart" => {}
            ("on_failure", v) => c.err(
                a.span,
                format!("`on_failure = {v}`: expected error or restart"),
            ),
            (other, _) => c.err(
                a.span,
                format!(
                    "unknown optimize setting `{other}`; expected method, starts, iterations or \
                     on_failure"
                ),
            ),
        }
    }
    Some(settings)
}

/// A loaded, model-free-checked `.lapsampler` file.
#[derive(Debug)]
pub struct SamplerFile {
    pub path: String,
    pub source: String,
    pub ast: SamplerAst,
    /// `.lapkernel` files by key: the path written in the sampler for a
    /// local file, `package::kernel` for a library kernel.
    pub kernels: Vec<(String, Arc<LapKernelFile>)>,
    /// The kernel packages this file imports, as locked and installed.
    pub libraries: Vec<KernelPackage>,
}

impl SamplerFile {
    /// Some kernel in the file calls the Hessian (E2), or `init { }` sets
    /// the metric from it (B1).
    pub fn uses_hessian(&self) -> bool {
        self.kernels.iter().any(|(_, k)| k.uses_hessian())
            || self.optimize().is_some_and(|o| o.metric.is_some())
    }
}

/// What a kernel expression is checked against.
struct Scope<'a> {
    /// The sampler file's directory (local paths resolve against it).
    dir: &'a Path,
    /// Every name in `library { }`, resolved or not.
    imported: Vec<String>,
    /// The imports that resolved.
    libraries: &'a [KernelPackage],
}

/// The key a `.lapkernel` leaf is stored under.
pub fn kernel_key(k: &KExpr) -> Option<String> {
    match k {
        KExpr::Path { path, .. } => Some(path.clone()),
        KExpr::Library { package, name, .. } => Some(format!("{package}::{name}")),
        _ => None,
    }
}

struct Ctx<'a> {
    file: &'a str,
    errors: Vec<LapError>,
}

impl Ctx<'_> {
    fn err(&mut self, span: Span, msg: impl Into<String>) {
        self.errors.push(LapError::new(self.file, span, msg));
    }
}

/// Canonical text of a kernel expression (provenance names).
pub fn render(k: &KExpr) -> String {
    let args = |a: &[Arg]| {
        a.iter()
            .map(|x| match x.value {
                ArgValue::Number(v) => format!("{} = {v}", x.name),
                ArgValue::Bool(v) => format!("{} = {v}", x.name),
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    match k {
        KExpr::BuiltIn { name, args: a, .. } => format!("{name}({})", args(a)),
        KExpr::Path { path, args: a, .. } if a.is_empty() => path.clone(),
        KExpr::Path { path, args: a, .. } => format!("{path}({})", args(a)),
        KExpr::Library {
            package,
            name,
            args: a,
            ..
        } if a.is_empty() => format!("{package}::{name}"),
        KExpr::Library {
            package,
            name,
            args: a,
            ..
        } => format!("{package}::{name}({})", args(a)),
        KExpr::Seq(ks, _) => format!(
            "seq({})",
            ks.iter().map(render).collect::<Vec<_>>().join(", ")
        ),
        KExpr::Mix(ks, _) => format!(
            "mix({})",
            ks.iter()
                .map(|(w, k)| format!("{w}: {}", render(k)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        KExpr::Repeat(n, k, _) => format!("repeat({n}, {})", render(k)),
        KExpr::Adapt(k, a, _) if a.is_empty() => format!("adapt({})", render(k)),
        KExpr::Adapt(k, a, _) => format!("adapt({}, {})", render(k), args(a)),
        KExpr::On(b, k, _) => format!("on(block({}), {})", b.join(", "), render(k)),
    }
}

/// A numeric argument's value (`None` for `true`/`false`).
pub fn number(a: &Arg) -> Option<f64> {
    match a.value {
        ArgValue::Number(v) => Some(v),
        ArgValue::Bool(_) => None,
    }
}

impl SamplerFile {
    pub fn load(path: &Path) -> Result<Self, Vec<LapError>> {
        Self::load_in(path, &Project::current())
    }

    /// [`SamplerFile::load`] with library imports resolved in `project`.
    pub fn load_in(path: &Path, project: &Project) -> Result<Self, Vec<LapError>> {
        let shown = path.display().to_string();
        let source = std::fs::read_to_string(path).map_err(|e| {
            vec![LapError::new(
                &shown,
                Span::default(),
                format!("cannot read: {e}"),
            )]
        })?;
        let dir = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        Self::from_source_in(&shown, source, &dir, project)
    }

    /// Parse and check `source`; relative `.lapkernel` paths resolve
    /// against `dir` (the sampler file's directory), imports in the current
    /// directory's project.
    pub fn from_source(path: &str, source: String, dir: &Path) -> Result<Self, Vec<LapError>> {
        Self::from_source_in(path, source, dir, &Project::current())
    }

    pub fn from_source_in(
        path: &str,
        source: String,
        dir: &Path,
        project: &Project,
    ) -> Result<Self, Vec<LapError>> {
        let ast = parse::parse(path, &source).map_err(|e| vec![e])?;
        let mut c = Ctx {
            file: path,
            errors: vec![],
        };
        let mut kernels = vec![];

        // Structure.
        let mut seen: Vec<&str> = vec![];
        for (s, sp) in &ast.sections {
            if seen.contains(s) && *s == "hessian" {
                c.err(*sp, "`hessian = ...;` is given twice");
            } else if seen.contains(s) {
                c.err(*sp, format!("duplicate `{s}` block"));
            }
            seen.push(s);
        }
        if let Some(h) = &ast.hessian {
            if !HESSIAN_MODES.contains(&h.value.as_str()) {
                c.err(
                    h.value_span,
                    format!("`hessian = {}`: expected finite-diff or autodiff", h.value),
                );
            }
        }
        match ast.kernel_block {
            None => c.err(
                ast.span,
                format!("sampler `{}` has no `kernel {{ }}` block", ast.name),
            ),
            Some(sp) if ast.lines.is_empty() => c.err(sp, "`kernel { }` is empty"),
            _ => {}
        }
        for (list, allowed) in [
            (&ast.warmup, &["iterations"][..]),
            (&ast.draws, &["iterations", "thin"][..]),
        ] {
            for s in list.iter() {
                if !allowed.contains(&s.name.as_str()) {
                    c.err(
                        s.span,
                        format!(
                            "unknown setting `{}`; expected {}",
                            s.name,
                            allowed.join(" or ")
                        ),
                    );
                } else if !(s.value >= 0.0 && s.value.fract() == 0.0) {
                    c.err(
                        s.span,
                        format!("`{}` must be a whole number, got {}", s.name, s.value),
                    );
                } else if s.name == "thin" && s.value < 1.0 {
                    c.err(s.span, "`thin` must be at least 1");
                }
            }
        }

        // init { } (E5).
        if let Some(init) = &ast.init {
            check_init(&mut c, init);
        }

        // Imports: kernel packages from laplace.lock, never a version here.
        let mut libraries: Vec<KernelPackage> = vec![];
        let mut imported: Vec<String> = vec![];
        for imp in &ast.imports {
            if imported.contains(&imp.name) {
                c.err(imp.span, format!("`{}` is imported twice", imp.name));
                continue;
            }
            imported.push(imp.name.clone());
            if let Some(v) = &imp.version {
                c.err(
                    imp.span,
                    format!(
                        "`import {name}@{v}`: versions come only from laplace.toml and laplace.lock; write \
                         `import {name}` and choose the version with `laplace add {name}@{v}` (or --tag)",
                        name = imp.name
                    ),
                );
                continue;
            }
            match resolve_import(project, &imp.name) {
                Ok(lib) => libraries.push(lib),
                Err(e) => c.err(imp.span, e),
            }
        }
        let scope = Scope {
            dir,
            imported,
            libraries: &libraries,
        };

        // Lines: rest at most once and last; labels unique; no repeats in a block.
        let mut labels: Vec<(String, Span)> = vec![];
        for (i, l) in ast.lines.iter().enumerate() {
            let label = match &l.target {
                LineTarget::Rest => {
                    if i + 1 != ast.lines.len() {
                        c.err(l.span, "`rest` must be the last kernel line: it takes whatever the lines above left");
                    }
                    "rest".to_string()
                }
                LineTarget::Block { params, label } => {
                    for (j, p) in params.iter().enumerate() {
                        if params[..j].contains(p) {
                            c.err(l.span, format!("`{p}` is listed twice in this block"));
                        }
                    }
                    label.clone().unwrap_or_else(|| params.join("_"))
                }
            };
            if let Some((_, sp)) = labels.iter().find(|(x, _)| *x == label) {
                let sp = *sp;
                c.err(
                    l.span,
                    format!(
                        "block label `{label}` is already used at {sp}; name one with `as <label>`"
                    ),
                );
            }
            labels.push((label, l.span));
            check_kexpr(&mut c, &l.kernel, &scope, &mut kernels, false);
        }

        if c.errors.is_empty() {
            Ok(Self {
                path: path.to_string(),
                source,
                ast,
                kernels,
                libraries,
            })
        } else {
            c.errors
                .sort_by_key(|e| (e.file.clone(), e.span.line, e.span.col));
            Err(c.errors)
        }
    }

    /// `hessian = finite-diff | autodiff;` (B1, Q29), as written; `None`
    /// without one. `--hessian` overrides it.
    pub fn hessian(&self) -> Option<&str> {
        self.ast.hessian.as_ref().map(|h| h.value.as_str())
    }

    /// `init { optimize(...) }`, if the file has one (E5).
    pub fn optimize(&self) -> Option<OptimizeSettings> {
        let init = self.ast.init.as_ref()?;
        let mut c = Ctx {
            file: &self.path,
            errors: vec![],
        };
        check_init(&mut c, init)
    }

    pub fn warmup(&self) -> Option<u64> {
        self.ast
            .warmup
            .iter()
            .find(|s| s.name == "iterations")
            .map(|s| s.value as u64)
    }
    pub fn draws(&self) -> Option<u64> {
        self.ast
            .draws
            .iter()
            .find(|s| s.name == "iterations")
            .map(|s| s.value as u64)
    }
    pub fn thin(&self) -> Option<u64> {
        self.ast
            .draws
            .iter()
            .find(|s| s.name == "thin")
            .map(|s| s.value as u64)
    }
}

pub fn errors(es: Vec<LapError>) -> anyhow::Error {
    anyhow::anyhow!(
        "{}",
        es.iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    )
}

/// Can `adapt(k)` drive `k`? `Ok(())` or the reason. Model-free.
fn adaptable(k: &KExpr, kernels: &[(String, Arc<LapKernelFile>)]) -> Result<(), String> {
    match k {
        KExpr::BuiltIn { name, .. } => match name.as_str() {
            "nuts" => {
                Err("nuts() adapts its own step size and metric; use it without adapt()".into())
            }
            _ => Ok(()),
        },
        KExpr::Path { .. } | KExpr::Library { .. } => {
            let key = kernel_key(k).unwrap();
            match kernels.iter().find(|(p, _)| *p == key) {
                Some((_, f)) if f.has_adapt(AdaptKind::StepSize) || f.has_adapt(AdaptKind::Metric) => Ok(()),
                Some(_) => Err(format!(
                    "{key} has nothing to adapt: tag its step size @adapt(step_size, target_accept = ...) \
                     and/or its inverse metric @adapt(metric)"
                )),
                None => Ok(()), // its own load error is reported
            }
        }
        other => Err(format!(
            "adapt() wraps a single kernel, not {}(...); put adapt() around each kernel inside it",
            match other {
                KExpr::Seq(..) => "seq",
                KExpr::Mix(..) => "mix",
                KExpr::Repeat(..) => "repeat",
                KExpr::Adapt(..) => "adapt",
                _ => "on",
            }
        )),
    }
}

/// Model-free checks of one kernel expression.
fn check_kexpr(
    c: &mut Ctx,
    k: &KExpr,
    scope: &Scope,
    kernels: &mut Vec<(String, Arc<LapKernelFile>)>,
    under_mix: bool,
) {
    match k {
        KExpr::BuiltIn { name, args, span } => match BuiltIn::parse(name) {
            Err(_) => c.err(
                *span,
                format!(
                    "unknown kernel `{name}`: the built-in kernels are nuts, rwm, mala and hmc; a local kernel is a \
                     path such as ./kernels/{name}.lapkernel; a library kernel is <package>::{name}"
                ),
            ),
            Ok(b) => {
                if b == BuiltIn::Nuts && under_mix {
                    c.err(
                        *span,
                        "nuts() cannot sit under mix(): it adapts for a fixed number of warmup steps, and \
                         mix() makes that number random",
                    );
                }
                let allowed = b.sampler_settings();
                for a in args {
                    if !allowed.contains(&a.name.as_str()) {
                        c.err(
                            a.span,
                            format!(
                                "{name}() has no setting `{}`; its settings are: {}{}",
                                a.name,
                                allowed.join(", "),
                                if a.name == "target_accept" || a.name == "adapt" {
                                    " (adaptation is explicit here: adapt(kernel, target_accept = ...))"
                                } else {
                                    ""
                                }
                            ),
                        );
                    }
                }
                let sets: Vec<String> = args
                    .iter()
                    .filter(|a| allowed.contains(&a.name.as_str()))
                    .map(|a| match a.value {
                        ArgValue::Number(v) => format!("{}={v}", a.name),
                        ArgValue::Bool(v) => format!("{}={v}", a.name),
                    })
                    .collect();
                if let Err(e) = SamplerSpec::new(b, &sets) {
                    c.err(*span, format!("{name}(): {e}"));
                }
            }
        },
        KExpr::Path { path, args, span } => {
            if !path.ends_with(".lapkernel") {
                c.err(*span, format!("`{path}`: a local kernel is a .lapkernel file"));
                return;
            }
            let full = scope.dir.join(path);
            load_kernel(c, path, LapKernelFile::load(&full), args, *span, kernels);
        }
        KExpr::Library {
            package,
            name,
            args,
            span,
        } => {
            if !scope.imported.contains(package) {
                c.err(
                    *span,
                    format!(
                        "`{package}::{name}`: `{package}` is not imported; add `import {package}` to this \
                         file's library {{ }} block"
                    ),
                );
                return;
            }
            // An import that did not resolve has its own error.
            let Some(lib) = scope.libraries.iter().find(|l| &l.name == package) else {
                return;
            };
            match lib.kernel_file(name) {
                Err(e) => c.err(*span, e),
                Ok(_) => {
                    let loaded = lib.load_kernel(name);
                    load_kernel(c, &format!("{package}::{name}"), loaded, args, *span, kernels);
                }
            }
        }
        KExpr::Seq(ks, _) => ks.iter().for_each(|k| check_kexpr(c, k, scope, kernels, under_mix)),
        KExpr::Mix(ks, span) => {
            if ks.iter().any(|(w, _)| !(w.is_finite() && *w > 0.0)) {
                c.err(*span, "mix() weights must be positive numbers");
            }
            ks.iter().for_each(|(_, k)| check_kexpr(c, k, scope, kernels, true));
        }
        KExpr::Repeat(n, k, span) => {
            if !(*n >= 1.0 && n.fract() == 0.0) {
                c.err(*span, format!("repeat(n, ...) needs a whole number n >= 1, got {n}"));
            }
            check_kexpr(c, k, scope, kernels, under_mix);
        }
        KExpr::Adapt(k, args, span) => {
            check_kexpr(c, k, scope, kernels, under_mix);
            for a in args {
                match (a.name.as_str(), number(a)) {
                    ("target_accept", Some(v)) if v > 0.0 && v < 1.0 => {}
                    ("target_accept", _) => c.err(a.span, "target_accept must be a number strictly between 0 and 1"),
                    (other, _) => c.err(a.span, format!("adapt() takes only target_accept, not `{other}`")),
                }
            }
            if let Err(m) = adaptable(k, kernels) {
                c.err(*span, format!("adapt(): {m}"));
            }
        }
        KExpr::On(_, _, span) => c.err(
            *span,
            "on(block(...), ...) cannot be used inside a kernel line: the line already names its block",
        ),
    }
}

/// Record a `.lapkernel` leaf under `key` (once) and check the tuning
/// values given to it. A file that does not load or check is reported at
/// the leaf, with the kernel's own errors indented below it.
fn load_kernel(
    c: &mut Ctx,
    key: &str,
    loaded: anyhow::Result<LapKernelFile>,
    args: &[Arg],
    span: Span,
    kernels: &mut Vec<(String, Arc<LapKernelFile>)>,
) {
    let file = if let Some((_, f)) = kernels.iter().find(|(p, _)| p == key) {
        Some(f.clone())
    } else {
        match loaded {
            Ok(f) => {
                let f = Arc::new(f);
                kernels.push((key.to_string(), f.clone()));
                Some(f)
            }
            Err(e) => {
                let msg = e.to_string();
                if msg.starts_with("cannot read") {
                    c.err(span, msg);
                } else {
                    // Its own errors keep their file:line:col.
                    let indented: Vec<String> = msg.lines().map(|l| format!("  {l}")).collect();
                    c.err(
                        span,
                        format!("{key} does not check:\n{}", indented.join("\n")),
                    );
                }
                None
            }
        }
    };
    if let Some(f) = file {
        let settable = f.settable();
        for a in args {
            if !settable.contains(&a.name) {
                c.err(
                    a.span,
                    format!(
                        "{key} has no tuning value `{}`; its tuning values are: {}",
                        a.name,
                        settable.join(", ")
                    ),
                );
            } else if number(a).is_none() {
                c.err(a.span, format!("`{}` must be a number", a.name));
            }
        }
    }
}
