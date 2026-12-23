//! `.lapsampler` files: composing kernels over parameter blocks (Level 2,
//! Phase 3.5).
//!
//! [`SamplerFile::load`] parses a file and checks everything that does not
//! need the model: kernel names and settings, local `.lapis` files
//! (parsed and checked), library kernels (`import` + `pkg::kernel`, resolved
//! through the project's laplace.lock, Phase 4.2), the adapt contracts,
//! structure. laplace-sample's `SamplerRuntime::instantiate` then checks the
//! blocks against the model's parameters (coverage, D2) and builds the
//! kernel tree. `laplace sampler check` runs both, the second when given a
//! model.
//!
//! Every error is `file:line:column`.

pub mod parse;
pub mod target;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::builtin_kernels::{BuiltIn, SamplerSpec};
use crate::lapis::ast::Span;
use crate::lapis::check::AdaptKind;
use crate::lapis::file::LapisFile;
use crate::lapis::imports::{pin_problem, ImportScope};
use crate::lapis::LapError;
use crate::libraries::{resolve_import, KernelPackage, Project};
use parse::{Arg, ArgValue, InitBlock, KExpr, LineTarget, PopulationBlock, SamplerAst, WordValue};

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

/// `population { init_jitter }` when not given (C1 review, design §11 C2).
pub const DEFAULT_INIT_JITTER: f64 = 0.1;
/// E11: each half of a population needs at least this many members.
pub const MIN_HALF: u64 = 3;
/// `shared_archive { thin }` when not given (DREAM(ZS)'s K = 10).
pub const DEFAULT_ARCHIVE_THIN: u64 = 10;

/// `population { adapt = ... }` (E9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PopulationAdapt {
    /// One tuning per adapted kernel, from statistics pooled over the
    /// population's members (the default).
    Shared,
    /// Every member adapts on its own, as an ordinary chain does.
    PerMember,
}

impl PopulationAdapt {
    pub fn word(self) -> &'static str {
        match self {
            PopulationAdapt::Shared => "shared",
            PopulationAdapt::PerMember => "per_member",
        }
    }
}

/// `shared_archive { initial; thin; max; }` as written: `None` takes the
/// default, which depends on the block's dimension (design §6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchiveSettings {
    pub initial: Option<u64>,
    pub thin: Option<u64>,
    pub max: Option<u64>,
}

/// An archive's settings with every default resolved for a block of
/// dimension `d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchiveSize {
    pub initial: u64,
    pub thin: u64,
    pub max: u64,
}

impl ArchiveSettings {
    /// Defaults: `initial = 10 d` (DREAM(ZS)'s M0), `thin = 10`,
    /// `max = 1000 ceil(d / 10)`.
    ///
    /// `max` deliberately does not grow with warmup (C4, Q40). The archive
    /// is frozen after warmup, so a larger `max` keeps earlier warmup
    /// states, and on the C3 ODE benchmark that made DE-MC-Z mix worse:
    /// the minimum population ESS fell from 4366 at 1000 entries to 547
    /// when all 6480 were kept (two seeds, same trend).
    pub fn resolve(&self, d: usize) -> ArchiveSize {
        let d = d.max(1) as u64;
        ArchiveSize {
            initial: self.initial.unwrap_or(10 * d),
            thin: self.thin.unwrap_or(DEFAULT_ARCHIVE_THIN),
            max: self.max.unwrap_or(1000 * d.div_ceil(10)),
        }
    }
}

/// `population { }` (extensions C2, E9), checked.
#[derive(Clone, Debug, PartialEq)]
pub struct PopulationSettings {
    pub size: u64,
    pub adapt: PopulationAdapt,
    /// A JSON `--init` starts each member at the point plus uniform(-j, j)
    /// per unconstrained coordinate (design §9).
    pub init_jitter: f64,
    pub archive: Option<ArchiveSettings>,
}

impl PopulationSettings {
    /// Half A is members 1..=ceil(N/2), half B the rest (E8).
    pub fn half_a(&self) -> u64 {
        self.size.div_ceil(2)
    }
}

fn check_population(c: &mut Ctx, p: &PopulationBlock) -> Option<PopulationSettings> {
    let mut out = PopulationSettings {
        size: 0,
        adapt: PopulationAdapt::Shared,
        init_jitter: DEFAULT_INIT_JITTER,
        archive: None,
    };
    let mut seen: Vec<&str> = vec![];
    let mut size = None;
    for s in &p.settings {
        if seen.contains(&s.name.as_str()) {
            c.err(
                s.span,
                format!("`{}` is given twice in `population {{ }}`", s.name),
            );
            continue;
        }
        seen.push(&s.name);
        match (s.name.as_str(), &s.value) {
            ("size", WordValue::Number(x)) if *x >= 0.0 && x.fract() == 0.0 => {
                let n = *x as u64;
                if n / 2 < MIN_HALF {
                    c.err(
                        s.span,
                        format!(
                            "`size = {n}`: each half of a population needs at least {MIN_HALF} \
                             members, so size must be at least {}",
                            2 * MIN_HALF
                        ),
                    );
                } else {
                    size = Some(n);
                }
            }
            ("size", v) => c.err(s.span, format!("`size` must be a whole number, got {v}")),
            ("adapt", WordValue::Word(w)) if w == "shared" => out.adapt = PopulationAdapt::Shared,
            ("adapt", WordValue::Word(w)) if w == "per_member" => {
                out.adapt = PopulationAdapt::PerMember
            }
            ("adapt", v) => c.err(
                s.span,
                format!(
                    "`adapt = {v}`: expected shared (one tuning pooled over the members) or \
                     per_member"
                ),
            ),
            ("init_jitter", WordValue::Number(x)) if x.is_finite() && *x >= 0.0 => {
                out.init_jitter = *x
            }
            ("init_jitter", v) => c.err(
                s.span,
                format!("`init_jitter` must be a number >= 0, got {v}"),
            ),
            (other, _) => c.err(
                s.span,
                format!(
                    "unknown population setting `{other}`; expected size, adapt, init_jitter or \
                     shared_archive {{ }}"
                ),
            ),
        }
    }
    for extra in p.archives.iter().skip(1) {
        c.err(extra.span, "`shared_archive { }` is given twice");
    }
    if let Some(a) = p.archives.first() {
        let mut arch = ArchiveSettings {
            initial: None,
            thin: None,
            max: None,
        };
        let mut seen: Vec<&str> = vec![];
        for s in &a.settings {
            if seen.contains(&s.name.as_str()) {
                c.err(
                    s.span,
                    format!("`{}` is given twice in `shared_archive {{ }}`", s.name),
                );
                continue;
            }
            seen.push(&s.name);
            let slot = match s.name.as_str() {
                "initial" => &mut arch.initial,
                "thin" => &mut arch.thin,
                "max" => &mut arch.max,
                other => {
                    c.err(
                        s.span,
                        format!("unknown shared_archive setting `{other}`; expected initial, thin or max"),
                    );
                    continue;
                }
            };
            if s.value >= 1.0 && s.value.fract() == 0.0 && s.value <= u32::MAX as f64 {
                *slot = Some(s.value as u64);
            } else {
                c.err(
                    s.span,
                    format!("`{}` must be a whole number >= 1, got {}", s.name, s.value),
                );
            }
        }
        if let (Some(i), Some(m)) = (arch.initial, arch.max) {
            if m < i {
                let sp = a.settings.iter().find(|s| s.name == "max").unwrap().span;
                c.err(
                    sp,
                    format!("`max = {m}` is less than `initial = {i}`: the seed would not fit"),
                );
            }
        }
        out.archive = Some(arch);
    }
    match size {
        Some(n) => out.size = n,
        None => {
            if !seen.contains(&"size") {
                c.err(
                    p.span,
                    "`population { }` needs `size = N;` (the members per population)",
                );
            }
            return None;
        }
    }
    Some(out)
}

/// Every `.lapis` leaf of a kernel expression, with its span.
fn leaves(k: &KExpr, out: &mut Vec<(String, Span)>) {
    match k {
        KExpr::Path { span, .. } | KExpr::Library { span, .. } => {
            out.push((kernel_key(k).unwrap(), *span))
        }
        // JAX step 9: sgld and sghmc are .lapis sources under their names.
        KExpr::BuiltIn { name, span, .. } => {
            if crate::builtin_kernels::shipped_kernel(name).is_some() {
                out.push((name.clone(), *span));
            }
        }
        KExpr::Seq(ks, _) => ks.iter().for_each(|k| leaves(k, out)),
        KExpr::Mix(ks, _) => ks.iter().for_each(|(_, k)| leaves(k, out)),
        KExpr::Repeat(_, k, _) | KExpr::Adapt(k, _, _) | KExpr::On(_, k, _) => leaves(k, out),
    }
}

/// Built-in kernels with a step size that sit outside every `adapt()` and
/// set no `step_size`.
fn unadapted(k: &KExpr, inside: bool, out: &mut Vec<(String, Span)>) {
    match k {
        KExpr::BuiltIn { name, args, span } => {
            if !inside
                && matches!(name.as_str(), "rwm" | "mala" | "hmc")
                && !args.iter().any(|a| a.name == "step_size")
            {
                out.push((name.clone(), *span));
            }
        }
        KExpr::Path { .. } | KExpr::Library { .. } => {}
        KExpr::Seq(ks, _) => ks.iter().for_each(|k| unadapted(k, inside, out)),
        KExpr::Mix(ks, _) => ks.iter().for_each(|(_, k)| unadapted(k, inside, out)),
        KExpr::Adapt(k, _, _) => unadapted(k, true, out),
        KExpr::Repeat(_, k, _) | KExpr::On(_, k, _) => unadapted(k, inside, out),
    }
}

/// Apply `--set` values. `key=value` changes the first kernel in the file
/// (rough edge 59); `label.key=value` the first kernel of the line so
/// labelled (S15), where a line's label is its `as` name, else its
/// parameters joined with `_`, else `rest`: as in the CSV's
/// `laplace_kernel_<label>`. `target_accept` goes to the `adapt()` around
/// the kernel, when there is one. A value replaces the file's own, or is
/// added. `Ok(Some(note))` when a plain `key=value`
/// left other kernels unchanged.
pub fn apply_sets(
    path: &str,
    ast: &mut SamplerAst,
    sets: &[String],
) -> Result<Option<LapError>, LapError> {
    let fail = |message: String| LapError::new(path, Span::default(), message);
    if sets.is_empty() || ast.lines.is_empty() {
        return Ok(None);
    }
    let labels: Vec<String> = ast.lines.iter().map(|l| l.target.label()).collect();
    // By line; `None` is a plain `key=value`.
    let mut plain = vec![];
    let mut labelled: Vec<Vec<(String, ArgValue)>> = vec![vec![]; labels.len()];
    for s in sets {
        let Some((name, value)) = s.split_once('=') else {
            return Err(fail(format!("--set expects name=value, got `{s}`")));
        };
        let name = name.trim();
        let value = match value.trim() {
            "true" => ArgValue::Bool(true),
            "false" => ArgValue::Bool(false),
            v => ArgValue::Number(v.parse::<f64>().map_err(|_| {
                fail(format!(
                    "--set {name}: `{v}` is not a number, true or false"
                ))
            })?),
        };
        match name.split_once('.') {
            None => plain.push((name.to_string(), value)),
            Some((label, key)) => match labels.iter().position(|l| l == label) {
                Some(i) => labelled[i].push((key.to_string(), value)),
                None => {
                    return Err(fail(format!(
                        "--set {name}: no kernel line is labelled `{label}`; the labels are: {}",
                        labels.join(", ")
                    )))
                }
            },
        }
    }
    let mut count = 0;
    for l in &ast.lines {
        let mut ls = vec![];
        all_leaves(&l.kernel, &mut ls);
        count += ls.len();
    }
    let mut note = None;
    if !plain.is_empty() {
        let (shown, span) =
            first_leaf(&mut ast.lines[0].kernel, &plain, None).expect("a kernel line has a kernel");
        note = (count > 1).then(|| {
            LapError::new(
                path,
                span,
                format!(
                    "--set applies to the first kernel in the file, {shown}; the other kernels \
                     keep their settings (--set <label>.<name>=<value> changes another line's; \
                     the labels are: {})",
                    labels.join(", ")
                ),
            )
        });
    }
    for (line, sets) in ast.lines.iter_mut().zip(&labelled) {
        if !sets.is_empty() {
            first_leaf(&mut line.kernel, sets, None);
        }
    }
    Ok(note)
}

/// The largest `max_depth` among the `nuts` kernels of `k`, if it has any.
pub fn nuts_max_depth(k: &KExpr) -> Option<u64> {
    match k {
        KExpr::BuiltIn { name, args, .. } if name == "nuts" => Some(
            args.iter()
                .find(|a| a.name == "max_depth")
                .and_then(number)
                .map_or(10, |d| d as u64),
        ),
        KExpr::BuiltIn { .. } | KExpr::Path { .. } | KExpr::Library { .. } => None,
        KExpr::Seq(ks, _) => ks.iter().filter_map(nuts_max_depth).max(),
        KExpr::Mix(ks, _) => ks.iter().filter_map(|(_, k)| nuts_max_depth(k)).max(),
        KExpr::Repeat(_, k, _) | KExpr::Adapt(k, _, _) | KExpr::On(_, k, _) => nuts_max_depth(k),
    }
}

/// Every leaf kernel of `k`, in the order written.
fn all_leaves(k: &KExpr, out: &mut Vec<Span>) {
    match k {
        KExpr::BuiltIn { span, .. } | KExpr::Path { span, .. } | KExpr::Library { span, .. } => {
            out.push(*span)
        }
        KExpr::Seq(ks, _) => ks.iter().for_each(|k| all_leaves(k, out)),
        KExpr::Mix(ks, _) => ks.iter().for_each(|(_, k)| all_leaves(k, out)),
        KExpr::Repeat(_, k, _) | KExpr::Adapt(k, _, _) | KExpr::On(_, k, _) => all_leaves(k, out),
    }
}

fn set_arg(args: &mut Vec<Arg>, name: &str, value: &ArgValue, span: Span) {
    match args.iter_mut().find(|a| a.name == name) {
        Some(a) => a.value = value.clone(),
        None => args.push(Arg {
            name: name.to_string(),
            value: value.clone(),
            span,
        }),
    }
}

/// Apply `sets` to the first leaf of `k`; `adapt` is the enclosing
/// `adapt()`'s arguments, if any. Returns the leaf as written and its span.
fn first_leaf(
    k: &mut KExpr,
    sets: &[(String, ArgValue)],
    adapt: Option<&mut Vec<Arg>>,
) -> Option<(String, Span)> {
    match k {
        KExpr::BuiltIn { args, span, .. }
        | KExpr::Path { args, span, .. }
        | KExpr::Library { args, span, .. } => {
            let span = *span;
            let mut adapt = adapt;
            for (name, value) in sets {
                match (name.as_str(), adapt.as_deref_mut()) {
                    ("target_accept", Some(a)) => set_arg(a, name, value, span),
                    _ => set_arg(args, name, value, span),
                }
            }
            Some((render(k), span))
        }
        KExpr::Seq(ks, _) => ks.first_mut().and_then(|k| first_leaf(k, sets, adapt)),
        KExpr::Mix(ks, _) => ks.first_mut().and_then(|(_, k)| first_leaf(k, sets, adapt)),
        KExpr::Adapt(k, args, _) => first_leaf(k, sets, Some(args)),
        KExpr::Repeat(_, k, _) | KExpr::On(_, k, _) => first_leaf(k, sets, adapt),
    }
}

/// A loaded, model-free-checked `.lapsampler` file.
#[derive(Debug)]
pub struct SamplerFile {
    pub path: String,
    /// `--set` values applied to the first kernel (rough edge 59), as
    /// given; recorded in the CSV's settings line.
    pub sets: Vec<String>,
    pub source: String,
    pub ast: SamplerAst,
    /// `.lapis` files by key: the path written in the sampler for a
    /// local file, `package::kernel` for a library kernel.
    pub kernels: Vec<(String, Arc<LapisFile>)>,
    /// The kernel packages this file imports, as locked and installed.
    pub libraries: Vec<KernelPackage>,
    /// The file checks, but something looks wrong (C2: an archive nobody
    /// reads, or a kernel reading an archive that does not exist).
    pub warnings: Vec<LapError>,
    /// `target { }` (JAX step 5), checked without data.
    pub target: Option<target::TargetSpec>,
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
    /// S2: where a local kernel's own `library { }` resolves.
    project: &'a Project,
}

/// The key a `.lapis` leaf is stored under.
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

    /// Parse and check `source`; relative `.lapis` paths resolve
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
        Self::from_source_with_sets(path, source, dir, project, &[])
    }

    /// [`SamplerFile::load`] with `--set name=value` values applied to the
    /// first kernel in the file (rough edge 59).
    pub fn load_with_sets(path: &Path, sets: &[String]) -> Result<Self, Vec<LapError>> {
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
        Self::from_source_with_sets(&shown, source, &dir, &Project::current(), sets)
    }

    /// Parse, apply `sets` (see [`apply_sets`]), and check.
    pub fn from_source_with_sets(
        path: &str,
        source: String,
        dir: &Path,
        project: &Project,
        sets: &[String],
    ) -> Result<Self, Vec<LapError>> {
        let mut ast = parse::parse(path, &source).map_err(|e| vec![e])?;
        let set_note = apply_sets(path, &mut ast, sets).map_err(|e| vec![e])?;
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
        let optimize = ast.init.as_ref().and_then(|init| check_init(&mut c, init));
        // population { } (C2).
        let population = ast
            .population
            .as_ref()
            .map(|p| (p, check_population(&mut c, p)));

        // Imports: kernel packages from laplace.lock. `import pkg@X` asserts
        // the lock pins X, exactly as in a `.laplace` (S5).
        let mut libraries: Vec<KernelPackage> = vec![];
        let mut imported: Vec<String> = vec![];
        for imp in &ast.imports {
            if imported.contains(&imp.name) {
                c.err(imp.span, format!("`{}` is imported twice", imp.name));
                continue;
            }
            imported.push(imp.name.clone());
            if let Some(m) = imp
                .version
                .as_deref()
                .filter(|v| semver::Version::parse(v).is_err())
                .and_then(|v| pin_problem(&imp.name, v, ""))
            {
                c.err(imp.span, m);
                continue;
            }
            match resolve_import(project, &imp.name) {
                Ok(lib) => {
                    if let Some(m) = imp
                        .version
                        .as_deref()
                        .and_then(|v| pin_problem(&imp.name, v, &lib.version))
                    {
                        c.err(imp.span, m);
                    }
                    libraries.push(lib)
                }
                Err(e) => c.err(imp.span, e),
            }
        }
        // target { } (JAX step 5).
        let target = ast.target.as_ref().and_then(|t| {
            match target::check(path, t, dir, &imported, &libraries, project) {
                Ok(spec) => Some(spec),
                Err(es) => {
                    c.errors.extend(es);
                    None
                }
            }
        });
        let scope = Scope {
            dir,
            imported,
            libraries: &libraries,
            project,
        };

        // Lines: rest at most once and last; labels unique; no repeats in a block.
        let mut labels: Vec<(String, Span)> = vec![];
        for (i, l) in ast.lines.iter().enumerate() {
            match &l.target {
                LineTarget::Rest => {
                    if i + 1 != ast.lines.len() {
                        c.err(l.span, "`rest` must be the last kernel line: it takes whatever the lines above left");
                    }
                }
                LineTarget::Block { params, .. } => {
                    for (j, p) in params.iter().enumerate() {
                        if params[..j].contains(p) {
                            c.err(l.span, format!("`{p}` is listed twice in this block"));
                        }
                    }
                }
            }
            let label = l.target.label();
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

        // C2 (E7): population kernels and `population { }` go together.
        let mut warnings: Vec<LapError> = set_note.into_iter().collect();
        // 0.7: a local kernel file (or a file beside it that it reads) still
        // named `.lapkernel`. Not an installed package's: that is its
        // author's to rename, and `laplace release` tells them.
        for (key, f) in &kernels {
            if laplace::package::is_lapis_spec(key) {
                warnings.extend(f.legacy_extension_warnings());
            }
        }
        // Rough edge 51: `--sampler rwm` learns its step size, `rwm()` in a
        // sampler file does not -- say so. Not for a `target { }`, which
        // runs only on JAX, where the built-ins do adapt.
        for l in ast.lines.iter().filter(|_| ast.target.is_none()) {
            let mut fixed = vec![];
            unadapted(&l.kernel, false, &mut fixed);
            for (name, sp) in fixed {
                warnings.push(LapError::new(
                    path,
                    sp,
                    format!(
                        "on the CPU backend, {name}() keeps its default step size and does not adapt here; \
                         write adapt({name}()) to tune it in warmup, or give it step_size = ..."
                    ),
                ));
            }
        }
        let mut any_population = false;
        let mut reads_archive = false;
        for l in &ast.lines {
            let mut ls = vec![];
            leaves(&l.kernel, &mut ls);
            for (key, sp) in ls {
                let Some((_, f)) = kernels.iter().find(|(k, _)| *k == key) else {
                    continue;
                };
                if !f.uses_population() {
                    continue;
                }
                any_population = true;
                if population.is_none() {
                    c.err(
                        sp,
                        format!(
                            "{key} is a population kernel (`uses population`): the sampler needs \
                             a `population {{ size = N; }}` section"
                        ),
                    );
                }
                if f.reads_shared_archive() {
                    reads_archive = true;
                    // Rough edge 54: was a warning, but such a run always
                    // stops ("lower 1 is above upper 0").
                    if population
                        .as_ref()
                        .is_some_and(|(p, _)| p.archives.is_empty())
                    {
                        c.err(
                            sp,
                            format!(
                                "{key} reads `shared_archive`, but `population {{ }}` has no \
                                 `shared_archive {{ }}` section, so there is nothing to read\n  \
                                 help: add `shared_archive {{ }}` inside `population {{ }}`"
                            ),
                        );
                    }
                }
            }
        }
        if let Some((p, _)) = &population {
            if !any_population {
                c.err(
                    p.span,
                    "`population { }`: no kernel in this sampler `uses population`, so nothing \
                     reads the population; remove it, or use --chains for independent chains",
                );
            }
            if let (Some(a), false) = (p.archives.first(), reads_archive) {
                warnings.push(LapError::new(
                    path,
                    a.span,
                    "`shared_archive { }`: no kernel reads `shared_archive`, so it only costs \
                     memory",
                ));
            }
            if optimize.is_some() {
                c.err(
                    p.span,
                    "`init { optimize }` cannot be combined with `population { }` in this \
                     release",
                );
            }
        }

        // JAX step 9: a batch kernel needs batched data, and a batched
        // target is only worth having with a kernel that reads batches.
        let batched = target.as_ref().is_some_and(|t| t.batch.is_some());
        // A target with errors of its own has already said what is wrong:
        // no second error claiming there is no target.
        let target_failed = ast.target.is_some() && target.is_none();
        for l in ast.lines.iter().filter(|_| !target_failed) {
            let mut ls = vec![];
            leaves(&l.kernel, &mut ls);
            for (key, sp) in ls {
                let Some((_, f)) = kernels.iter().find(|(k, _)| *k == key) else {
                    continue;
                };
                if f.uses_batches() && !batched {
                    c.err(
                        sp,
                        format!(
                            "{key} uses batches: it needs a `target {{ }}` with batched data \
                             (`batch(n) {{ ... }}` in its `data {{ }}`, `log_prior` and \
                             `log_likelihood`){}",
                            if target.is_none() {
                                "; this sampler has no target"
                            } else {
                                ""
                            }
                        ),
                    );
                }
            }
        }
        if let Some(t) = &target {
            warnings.extend(t.checked.warnings.iter().cloned());
            if population.is_some() {
                c.err(
                    t.span,
                    "`target { }` cannot be combined with `population { }` in this release: \
                     population mode does not run on the JAX backend yet",
                );
            }
            if optimize.is_some() {
                c.err(
                    t.span,
                    if batched {
                        "`init { optimize }` needs the full log density, and this target is read \
                         in batches (`batch(n) { }`). help: remove it; the chains start at \
                         random points (`--init <radius>` sets how far from 0)"
                    } else {
                        "`target { }` cannot be combined with `init { optimize }` in this release"
                    },
                );
            }
        }
        // Rough edge 54: `metric = hessian` needs a kernel with a dense
        // metric; without one only the run failed, naming an internal `seq`.
        if let (Some(o), Some(init)) = (&optimize, &ast.init) {
            if let (Some(m), true) = (o.metric, c.errors.is_empty()) {
                let mut ls = vec![];
                for l in &ast.lines {
                    leaves(&l.kernel, &mut ls);
                }
                let dense = ls.iter().any(|(key, _)| {
                    kernels.iter().any(|(k, f)| {
                        k == key && f.check(None).map(|c| c.metric_dense).unwrap_or(false)
                    })
                });
                if !dense {
                    let word = match m {
                        InitMetric::Hessian => "hessian",
                        InitMetric::HessianAdapt => "hessian_adapt",
                    };
                    c.err(
                        init.span,
                        format!(
                            "`metric = {word};` sets a dense metric, but no kernel here has one: it \
                             needs a kernel on the whole model (`rest : ...`) whose .lapis \
                             declares a `matrix[dim, dim]` @adapt(metric); the built-in kernels \
                             have none\n  help: remove `metric = {word};` to keep only the start \
                             at the optimum"
                        ),
                    );
                }
            }
        }
        if c.errors.is_empty() {
            Ok(Self {
                path: path.to_string(),
                sets: sets.to_vec(),
                source,
                ast,
                kernels,
                libraries,
                warnings,
                target,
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

    /// The kernel lines (indices) with a population kernel (C2), and
    /// whether one of that line's kernels reads `shared_archive`.
    pub fn population_lines(&self) -> Vec<(usize, bool)> {
        let mut out = vec![];
        for (i, l) in self.ast.lines.iter().enumerate() {
            let mut ls = vec![];
            leaves(&l.kernel, &mut ls);
            let files: Vec<&Arc<LapisFile>> = ls
                .iter()
                .filter_map(|(key, _)| self.kernels.iter().find(|(k, _)| k == key).map(|(_, f)| f))
                .filter(|f| f.uses_population())
                .collect();
            if !files.is_empty() {
                out.push((i, files.iter().any(|f| f.reads_shared_archive())));
            }
        }
        out
    }

    /// `population { }`, if the file has one (C2).
    pub fn population(&self) -> Option<PopulationSettings> {
        let p = self.ast.population.as_ref()?;
        let mut c = Ctx {
            file: &self.path,
            errors: vec![],
        };
        check_population(&mut c, p)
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
fn adaptable(k: &KExpr, kernels: &[(String, Arc<LapisFile>)]) -> Result<(), String> {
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
    kernels: &mut Vec<(String, Arc<LapisFile>)>,
    under_mix: bool,
) {
    match k {
        KExpr::BuiltIn { name, args, span } => match BuiltIn::parse(name) {
            Err(_) if crate::builtin_kernels::shipped_kernel(name).is_some() => {
                // JAX step 9: a JAX-only kernel, by name; its arguments are
                // its tuning values, as for any .lapis. Rough edge 55:
                // the population kernels demc and demcz too.
                let src = crate::builtin_kernels::shipped_kernel(name).unwrap();
                let loaded = LapisFile::from_source(&format!("{name}.lapis"), src.to_string());
                load_kernel(c, name, loaded, args, *span, kernels);
            }
            // Rough edge 51: `seq()` with nothing inside falls through the
            // grammar to an ordinary call.
            Err(_) if matches!(name.as_str(), "seq" | "mix" | "repeat" | "adapt" | "on") => c.err(
                *span,
                format!(
                    "{name}() needs {}",
                    match name.as_str() {
                        "seq" => "at least one kernel: `seq(rwm(), mala())`",
                        "mix" => "weighted kernels: `mix(0.5 : rwm(), 0.5 : mala())`",
                        "repeat" => "a count and a kernel: `repeat(5, rwm())`",
                        "adapt" => "a kernel: `adapt(rwm())`",
                        _ => "a block and a kernel: `on(block(a), rwm())`",
                    }
                ),
            ),
            Err(_) => c.err(
                *span,
                format!(
                    "unknown kernel `{name}`: the built-in kernels are nuts, rwm, mala and hmc, demc and demcz for a population (and sgld and sghmc on the JAX backend); a local kernel is a \
                     path such as ./kernels/{name}.lapis; a library kernel is <package>::{name}"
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
            if !laplace::package::is_lapis_spec(path) {
                c.err(*span, format!("`{path}`: a local kernel is a .lapis file"));
                return;
            }
            let full = scope.dir.join(path);
            let imports = ImportScope::project(scope.project);
            load_kernel(c, path, LapisFile::load_in(&full, Some(&imports)), args, *span, kernels);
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

/// Record a `.lapis` leaf under `key` (once) and check the tuning
/// values given to it. A file that does not load or check is reported at
/// the leaf, with the kernel's own errors indented below it.
fn load_kernel(
    c: &mut Ctx,
    key: &str,
    loaded: anyhow::Result<LapisFile>,
    args: &[Arg],
    span: Span,
    kernels: &mut Vec<(String, Arc<LapisFile>)>,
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
            } else if let Some(v) = number(a) {
                // A literal bound is checked here, before anything runs;
                // one that reads `dim` waits for the run.
                use crate::lapis::ast::ExprKind;
                let literal =
                    |e: &Option<crate::lapis::ast::Expr>| match e.as_ref().map(|e| &e.kind) {
                        Some(ExprKind::Int(i)) => Some(*i as f64),
                        Some(ExprKind::Real(r)) => Some(*r),
                        _ => None,
                    };
                if let Some(d) = f.parsed.tuning.iter().find(|d| d.name == a.name) {
                    if let Some(lo) = literal(&d.bounds.lower).filter(|lo| v < *lo) {
                        c.err(a.span, format!("`{}` must be >= {lo}, got {v}", a.name));
                    }
                    if let Some(hi) = literal(&d.bounds.upper).filter(|hi| v > *hi) {
                        c.err(a.span, format!("`{}` must be <= {hi}, got {v}", a.name));
                    }
                }
            } else {
                c.err(a.span, format!("`{}` must be a number", a.name));
            }
        }
    }
}
