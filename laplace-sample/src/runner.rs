//! Chains: random streams, initial values, the warmup/draw loop, and the
//! built-in sampler table (`--sampler` and `--set`).

use std::sync::Arc;

use rand::{RngExt, SeedableRng};

use crate::adapt::Adapt;
use crate::kernel::{ChainRng, Kernel, StepInfo, Tuning};
use crate::kernels::{hmc::Hmc, mala::Mala, nuts::Nuts, rwm::Rwm};
use crate::lapis::check::AdaptKind;
use crate::lapis::kernel::{InterpretedKernel, LapisFile};
use crate::lapsampler::SamplerRuntime;
use crate::state::{ChainState, Evaluator};
use crate::target::Target;

/// The random stream of chain `chain_id`: ChaCha8 seeded with `seed`, on
/// stream `chain_id`. Chains of one run share the seed and differ by stream,
/// so they are independent and each is reproducible on its own.
pub fn chain_rng(seed: u64, chain_id: u64) -> ChainRng {
    let mut r = ChainRng::seed_from_u64(seed);
    r.set_stream(chain_id);
    r
}

/// Seed for BridgeStan's generated-quantities RNG of one chain. Derived
/// separately from the kernel stream (SplitMix64 of seed and chain id), so
/// generated quantities never shift the kernel's random numbers.
pub fn gq_seed(seed: u64, chain_id: u64) -> u32 {
    let mut z = seed ^ chain_id.rotate_left(32) ^ 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) as u32
}

/// Where a chain starts.
#[derive(Clone, Debug, PartialEq)]
pub enum Init {
    /// Uniform(-r, r) on every unconstrained coordinate (Stan's default
    /// r = 2). `r = 0` means all zeros and draws nothing.
    Radius(f64),
    /// An explicit unconstrained point (from a user JSON via
    /// `param_unconstrain`).
    Point(Vec<f64>),
}

/// Stan's limit on attempts to find a random initial point with a finite
/// density and gradient.
pub const MAX_INIT_TRIES: usize = 100;

/// RNG: `Init::Radius(r > 0)` draws `dim` uniforms (`rng.random_range(-r..r)`)
/// per attempt, in index order, before the kernel draws anything.
pub fn initial_state(
    init: &Init,
    ev: &mut Evaluator,
    rng: &mut ChainRng,
) -> anyhow::Result<ChainState> {
    let d = ev.dim();
    let ok = |s: &ChainState| s.lp.is_finite() && s.grad.iter().flatten().all(|g| g.is_finite());
    match init {
        Init::Point(q) => {
            anyhow::ensure!(q.len() == d, "init has {} values, model has {d}", q.len());
            let s = ChainState::at(q.clone(), ev)?;
            anyhow::ensure!(
                ok(&s),
                "the log density or its gradient is not finite at the given initial values; {}",
                ev.explain(&s)
            );
            Ok(s)
        }
        Init::Radius(r) if *r == 0.0 => {
            let s = ChainState::at(vec![0.0; d], ev)?;
            anyhow::ensure!(
                ok(&s),
                "the log density or its gradient is not finite at zero; {}",
                ev.explain(&s)
            );
            Ok(s)
        }
        Init::Radius(r) => {
            anyhow::ensure!(
                r.is_finite() && *r > 0.0,
                "init radius must be >= 0, got {r}"
            );
            let mut last = None;
            for _ in 0..MAX_INIT_TRIES {
                let q: Vec<f64> = (0..d).map(|_| rng.random_range(-r..*r)).collect();
                let s = ChainState::at(q, ev)?;
                if ok(&s) {
                    return Ok(s);
                }
                last = Some(s);
            }
            // Explained once, at the last point tried: the same RNG draws
            // and evaluations as before for every chain that starts.
            let why = last.map(|s| ev.explain(&s)).unwrap_or_default();
            anyhow::bail!(
                "no finite log density after {MAX_INIT_TRIES} random initial points in (-{r}, {r}); \
                 at the last one, {why}; try --init with a JSON file or a smaller radius"
            )
        }
    }
}

/// The stack of a thread that runs chains: room for a kernel's recursive
/// functions. Only the part that is used takes memory.
const CHAIN_STACK: usize = 16 << 20;

/// Start a thread that runs chains (every command's chains run in one).
pub(crate) fn spawn_chains<'scope, T: Send + 'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    run: impl FnOnce() -> T + Send + 'scope,
) -> std::thread::ScopedJoinHandle<'scope, T> {
    std::thread::Builder::new()
        .stack_size(CHAIN_STACK)
        .spawn_scoped(scope, || {
            crate::lapis::interp::allow_call_stack(CHAIN_STACK / 2);
            run()
        })
        .expect("the system can start another thread")
}

/// What a finished chain reports beyond its draws.
#[derive(Clone, Debug)]
pub struct ChainSummary {
    /// Tuning in force for every saved draw (frozen after warmup).
    pub final_tuning: Tuning,
    pub warmup_grads: u64,
    pub draw_grads: u64,
    /// Density-only evaluations (cost accounting, Phase 4).
    pub warmup_logps: u64,
    pub draw_logps: u64,
    /// Hessian and Hessian-vector evaluations (E2).
    pub warmup_hess: u64,
    pub draw_hess: u64,
}

/// Run one chain: `warmup` adapted iterations, then `draws` saved ones.
/// `on_draw` sees every saved iteration with the state after the step, the
/// step's statistics, and the tuning that step used.
#[allow(clippy::too_many_arguments)]
pub fn run_chain(
    target: &dyn Target,
    kernel: &mut dyn Kernel,
    init: &Init,
    warmup: u64,
    draws: u64,
    rng: &mut ChainRng,
    mut on_end_of_warmup: impl FnMut(&dyn Kernel) -> anyhow::Result<()>,
    mut on_draw: impl FnMut(&ChainState, &StepInfo, &Tuning) -> anyhow::Result<()>,
) -> anyhow::Result<ChainSummary> {
    let mut ev = Evaluator::new(target);
    let mut state = initial_state(init, &mut ev, rng)?;
    kernel.init(&state, &mut ev, rng)?;
    let (mut warmup_grads, mut draw_grads) = (0, 0);
    let (mut warmup_logps, mut draw_logps) = (0, 0);
    let (mut warmup_hess, mut draw_hess) = (0, 0);
    let mut tuning: Option<Tuning> = None;
    for it in 0..warmup + draws {
        if it == warmup {
            kernel.end_warmup()?;
            on_end_of_warmup(&*kernel)?;
        }
        // The tuning a saved step uses. It is frozen after warmup, and a
        // dense metric is large, so it is read once; nuts() settles on its
        // final step size in the first saved step, hence the comparison.
        if it >= warmup {
            let step_size = kernel.step_size();
            if tuning.as_ref().is_none_or(|t| t.step_size != step_size) {
                tuning = Some(kernel.tuning());
            }
        }
        let info = kernel.step(&mut state, &mut ev, rng)?;
        if it < warmup {
            warmup_grads += info.n_grad;
            warmup_logps += info.n_logp;
            warmup_hess += info.n_hess;
        } else {
            draw_grads += info.n_grad;
            draw_logps += info.n_logp;
            draw_hess += info.n_hess;
            on_draw(&state, &info, tuning.as_ref().expect("read above"))?;
        }
    }
    if draws == 0 {
        kernel.end_warmup()?;
        on_end_of_warmup(&*kernel)?;
    }
    Ok(ChainSummary {
        final_tuning: kernel.tuning(),
        warmup_grads,
        draw_grads,
        warmup_logps,
        draw_logps,
        warmup_hess,
        draw_hess,
    })
}

/// The built-in samplers of `--sampler` and their settings: defined in
/// laplace-sampler-syntax (the checker and the editor need them without a
/// runtime), re-exported here.
pub use laplace_sampler_syntax::builtin_kernels::{BuiltIn, SamplerSpec};

/// Building a [`SamplerSpec`]'s kernel: the runtime half of the spec.
pub trait BuildKernel {
    /// The bare kernel (no adaptation wrapper). `target` is only used by
    /// nuts, which runs its own integrator; `num_tune` is its warmup length.
    fn kernel(
        &self,
        target: Arc<dyn Target>,
        num_tune: u64,
        draws: u64,
    ) -> anyhow::Result<Box<dyn Kernel>>;

    /// Level 1: the kernel on the whole model, inside `adapt()` unless it is
    /// nuts (which adapts itself) or `adapt=false`.
    fn build(
        &self,
        target: Arc<dyn Target>,
        warmup: u64,
        draws: u64,
    ) -> anyhow::Result<Box<dyn Kernel>>;
}

impl BuildKernel for SamplerSpec {
    fn kernel(
        &self,
        target: Arc<dyn Target>,
        num_tune: u64,
        draws: u64,
    ) -> anyhow::Result<Box<dyn Kernel>> {
        let eps = self.f64("step_size")?;
        Ok(match self.kind {
            BuiltIn::Nuts => {
                let mut k = Nuts::new(target, num_tune, draws);
                k.set_initial_step_size(eps);
                k.set_target_accept(self.f64("target_accept")?);
                k.set_max_depth(self.u64("max_depth")?);
                Box::new(k)
            }
            BuiltIn::Rwm => Box::new(Rwm::new(eps)),
            BuiltIn::Mala => Box::new(Mala::new(eps)),
            BuiltIn::Hmc => {
                let mut k = Hmc::new(eps, self.u64("steps")?);
                k.jitter = self.bool("jitter")?;
                Box::new(k)
            }
        })
    }

    fn build(
        &self,
        target: Arc<dyn Target>,
        warmup: u64,
        draws: u64,
    ) -> anyhow::Result<Box<dyn Kernel>> {
        let kernel = self.kernel(target, warmup, draws)?;
        if self.kind == BuiltIn::Nuts || !self.bool("adapt")? {
            return Ok(kernel);
        }
        Ok(Box::new(Adapt::new(
            kernel,
            Some(self.f64("target_accept")?),
            warmup,
        )?))
    }
}

/// What `--sampler` names: a built-in, or a `.lapis` file (Level 3,
/// run at Level 1 with the same automatic warmup adaptation).
#[derive(Clone, Debug)]
pub enum Sampler {
    BuiltIn(SamplerSpec),
    File(FileSampler),
    /// A `.lapsampler` (Level 2): kernels composed over parameter blocks.
    Composite(Arc<crate::lapsampler::SamplerFile>),
}

/// One chain's kernel tree, with what the CSV header and columns need.
pub struct ChainKernel {
    pub kernel: Box<dyn Kernel>,
    pub lines: Vec<crate::csv::KernelLine>,
    /// Block labels in update order; empty for a kernel on the whole model.
    pub blocks: Vec<String>,
    /// Each block's number of unconstrained coordinates.
    pub block_dims: Vec<usize>,
}

/// A `.lapis` file plus its `--set` values.
#[derive(Clone, Debug)]
pub struct FileSampler {
    pub file: Arc<LapisFile>,
    /// Scalar tuning values from `--set name=value`, in order.
    pub sets: Vec<(String, f64)>,
    /// `--set adapt=false` turns warmup adaptation off.
    pub adapt: bool,
    /// `--set target_accept=...`; else the kernel's own (its `@adapt` tag
    /// must carry one, Q14).
    pub target_accept: Option<f64>,
}

impl Sampler {
    /// NUTS's tree-depth limits, by the CSV column that reports the depth:
    /// the built-in, or each `.lapsampler` line that runs one.
    pub fn max_tree_depths(&self) -> Vec<(String, u64)> {
        let standard = || "treedepth__".to_string();
        match self {
            Sampler::BuiltIn(s) if s.kind == BuiltIn::Nuts => s
                .u64("max_depth")
                .map(|d| vec![(standard(), d)])
                .unwrap_or_default(),
            Sampler::BuiltIn(_) | Sampler::File(_) => vec![],
            Sampler::Composite(f) => {
                // One block covering the model reports in the standard
                // column, several in their own (the standard one is NaN).
                f.ast
                    .lines
                    .iter()
                    .filter_map(|l| Some((l, crate::lapsampler::nuts_max_depth(&l.kernel)?)))
                    .flat_map(|(l, depth)| {
                        let own = format!("treedepth_{}__", l.target.label());
                        [(standard(), depth), (own, depth)]
                    })
                    .collect()
            }
        }
    }

    /// `--sampler` value: a path ending in `.lapis`, or a built-in name.
    pub fn from_arg(arg: &str, sets: &[String]) -> anyhow::Result<Self> {
        if arg.ends_with(".lapsampler") {
            // Rough edge 59: --set changes the first kernel in the file.
            let f = crate::lapsampler::SamplerFile::load_with_sets(std::path::Path::new(arg), sets)
                .map_err(crate::lapsampler::errors)?;
            // A file's other warnings belong to `sampler check`; these are
            // about the command line, or (0.7) about a file that 1.0 will no
            // longer read, which nobody should first learn from `check`.
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                for w in &f.warnings {
                    let text = w.to_string();
                    if text.contains("--set applies") {
                        eprintln!("note: {w}");
                    } else if text.contains("extension is renamed .lapis") {
                        eprintln!("warning: {w}");
                    }
                }
            });
            return Ok(Sampler::Composite(Arc::new(f)));
        }
        if !laplace::package::is_lapis_spec(arg) {
            return Ok(Sampler::BuiltIn(SamplerSpec::new(
                BuiltIn::parse(arg)?,
                sets,
            )?));
        }
        let file = Arc::new(LapisFile::load(std::path::Path::new(arg))?);
        static SAID_LEGACY: std::sync::Once = std::sync::Once::new();
        SAID_LEGACY.call_once(|| {
            for w in file.legacy_extension_warnings() {
                eprintln!("warning: {w}");
            }
        });
        anyhow::ensure!(
            !file.uses_population(),
            "{arg} is a population kernel (`uses population`): run it from a .lapsampler with \
             `population {{ size = N; }}`, e.g. `rest : adapt({arg})`"
        );
        let mut fs = FileSampler {
            file: file.clone(),
            sets: vec![],
            adapt: true,
            target_accept: None,
        };
        let has_step = file.has_adapt(AdaptKind::StepSize);
        for s in sets {
            let (k, v) = s
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("--set expects key=value, got `{s}`"))?;
            let (k, v) = (k.trim(), v.trim());
            match k {
                "adapt" => {
                    fs.adapt = match v {
                        "true" => true,
                        "false" => false,
                        _ => anyhow::bail!("adapt: expected true or false, got `{v}`"),
                    }
                }
                "target_accept" if has_step => {
                    let x: f64 = v
                        .parse()
                        .map_err(|_| anyhow::anyhow!("target_accept: `{v}` is not a number"))?;
                    anyhow::ensure!(
                        x > 0.0 && x < 1.0,
                        "target_accept must be in (0, 1), got {x}"
                    );
                    fs.target_accept = Some(x);
                }
                name if file.settable().iter().any(|n| n == name) => {
                    let x: f64 = v
                        .parse()
                        .map_err(|_| anyhow::anyhow!("{name}: `{v}` is not a number"))?;
                    fs.sets.push((name.to_string(), x));
                }
                other => {
                    let mut keys = file.settable();
                    keys.push("adapt".into());
                    if has_step {
                        keys.push("target_accept".into());
                    }
                    anyhow::bail!(
                        "`{}` has no setting `{other}`; its settings are: {}",
                        file.path,
                        keys.join(", ")
                    )
                }
            }
        }
        Ok(Sampler::File(fs))
    }

    /// Whether a kernel can evaluate the Hessian (E2): the CSV then has an
    /// `n_hess__` column, and `--hessian autodiff` applies. The built-in
    /// Rust kernels never do.
    pub fn uses_hessian(&self) -> bool {
        match self {
            Sampler::BuiltIn(_) => false,
            Sampler::File(f) => f.file.uses_hessian(),
            Sampler::Composite(c) => c.uses_hessian(),
        }
    }

    /// Whether the metric is dense (E1): a `.lapis`, or a `.lapsampler`
    /// kernel, that tags a `matrix[dim, dim]` @adapt(metric). Decides the
    /// CSV's `# metric = dense_e`.
    pub fn dense_metric(&self) -> bool {
        let dense = |f: &LapisFile| f.check(None).map(|c| c.metric_dense).unwrap_or(false);
        match self {
            Sampler::BuiltIn(_) => false,
            Sampler::File(f) => dense(&f.file),
            Sampler::Composite(c) => c.kernels.iter().any(|(_, k)| dense(k)),
        }
    }

    /// The names the kernels report with `stat("name", v)`, in the order
    /// first written, without repeats and without `accept` (which is
    /// `accept_stat__`): one CSV column each (rough edge 56).
    pub fn stat_names(&self) -> Vec<String> {
        let of = |f: &LapisFile| f.check(None).map(|c| c.stats).unwrap_or_default();
        let all: Vec<String> = match self {
            Sampler::BuiltIn(_) => vec![],
            Sampler::File(f) => of(&f.file),
            Sampler::Composite(c) => c.kernels.iter().flat_map(|(_, k)| of(k)).collect(),
        };
        let mut out: Vec<String> = vec![];
        for n in all {
            // "accept" already fills accept_stat__.
            if n != "accept" && !out.contains(&n) {
                out.push(n);
            }
        }
        out
    }

    /// Whether warmup adapts anything (the CSV then records the adapted
    /// step size and metric, as CmdStan does).
    pub fn adapts(&self) -> bool {
        match self {
            Sampler::Composite(_) => false, // per-block tuning: see the stepsize_<label>__ columns
            Sampler::BuiltIn(s) => s.kind == BuiltIn::Nuts || s.bool("adapt").unwrap_or(false),
            Sampler::File(f) => {
                f.adapt
                    && (f.file.has_adapt(AdaptKind::StepSize)
                        || f.file.has_adapt(AdaptKind::Metric))
            }
        }
    }

    /// The name in the CSV `laplace_sampler` line.
    pub fn name(&self) -> String {
        match self {
            Sampler::BuiltIn(s) => s.kind.name().to_string(),
            Sampler::File(f) => f.file.path.clone(),
            Sampler::Composite(f) => f.path.clone(),
        }
    }

    /// A `.lapsampler`'s `init { optimize(...) }` (E5).
    /// The `.lapsampler`'s `hessian = ...;` (B1, Q29); `None` without one.
    pub fn hessian(&self) -> Option<crate::model::HessianMode> {
        match self {
            // The checker accepted it, so it parses.
            Sampler::Composite(f) => f
                .hessian()
                .map(|h| crate::model::HessianMode::parse(h).expect("checked")),
            _ => None,
        }
    }

    /// How this run computes the Hessian (Q29): `--hessian` (`cli`), else the
    /// `.lapsampler`'s `hessian = ...;`, else finite differences. Autodiff for
    /// a sampler that never uses a Hessian is an error naming where it was
    /// asked for.
    pub fn resolve_hessian(
        &self,
        cli: Option<crate::model::HessianMode>,
    ) -> anyhow::Result<crate::model::HessianMode> {
        use crate::model::HessianMode;
        let (mode, from) = match (cli, self.hessian()) {
            (Some(m), _) => (m, "--hessian autodiff".to_string()),
            (None, Some(m)) => (m, format!("`hessian = autodiff;` in {}", self.name())),
            (None, None) => (HessianMode::FiniteDiff, String::new()),
        };
        anyhow::ensure!(
            mode == HessianMode::FiniteDiff || self.uses_hessian(),
            "{from}: `{}` never calls log_density_hessian or hessian_vector, so there is no \
             Hessian to build for",
            self.name()
        );
        Ok(mode)
    }

    pub fn optimize(&self) -> Option<crate::optimize::OptimizeSettings> {
        match self {
            Sampler::Composite(f) => f.optimize(),
            _ => None,
        }
    }

    /// `population { }` (C2), for a `.lapsampler` that has one.
    pub fn population(&self) -> Option<crate::lapsampler::PopulationSettings> {
        match self {
            Sampler::Composite(f) => f.population(),
            _ => None,
        }
    }

    /// The file's `warmup`/`draws`/`thin` (defaults the CLI overrides).
    pub fn file_run(&self) -> (Option<u64>, Option<u64>, Option<u64>) {
        match self {
            Sampler::Composite(f) => (f.warmup(), f.draws(), f.thin()),
            _ => (None, None, None),
        }
    }

    /// One chain's kernel tree. `params` are the model's parameters (only
    /// a `.lapsampler` uses them).
    pub fn build_chain(
        &self,
        target: Arc<dyn Target>,
        params: &[crate::blocks::Param],
        warmup: u64,
        draws: u64,
    ) -> anyhow::Result<ChainKernel> {
        if let Sampler::Composite(f) = self {
            let b = f.instantiate(params, target, warmup, draws)?;
            return Ok(ChainKernel {
                kernel: b.kernel,
                lines: b.lines,
                blocks: b.labels,
                block_dims: b.dims,
            });
        }
        let kernel = self.build(target, warmup, draws)?;
        // Level 1: one kernel over the whole model, i.e. `rest : <kernel>`.
        let lines = vec![crate::csv::KernelLine {
            label: "rest".to_string(),
            name: kernel.name().to_string(),
            version: kernel.version(),
            source: kernel.source().into_owned(),
        }];
        Ok(ChainKernel {
            kernel,
            lines,
            blocks: vec![],
            block_dims: vec![],
        })
    }

    pub fn settings_text(&self) -> String {
        match self {
            Sampler::Composite(f) => {
                let mut text = format!("file_sha256:{}", crate::sha256_hex(f.source.as_bytes()));
                for s in &f.sets {
                    text.push_str(&format!(" set:{s}"));
                }
                text
            }
            Sampler::BuiltIn(s) => s.settings_text(),
            Sampler::File(f) => {
                // Rough edge 56: a kernel with no @adapt tag adapts
                // nothing, whatever `adapt` says.
                let adapts = f.adapt
                    && [
                        AdaptKind::StepSize,
                        AdaptKind::Metric,
                        AdaptKind::TrajectoryLength,
                    ]
                    .into_iter()
                    .any(|k| f.file.has_adapt(k));
                let mut items: Vec<String> = vec![format!("adapt:{adapts}")];
                if let Some(t) = f.target_accept {
                    items.push(format!("target_accept:{t}"));
                }
                items.extend(f.sets.iter().map(|(k, v)| format!("{k}:{v}")));
                items.sort();
                items.join(" ")
            }
        }
    }

    /// Level 1: the kernel on the whole model. A `.lapis` with
    /// `@adapt` tags runs inside `adapt()`, exactly like the built-ins.
    pub fn build(
        &self,
        target: Arc<dyn Target>,
        warmup: u64,
        draws: u64,
    ) -> anyhow::Result<Box<dyn Kernel>> {
        let f = match self {
            Sampler::BuiltIn(s) => return s.build(target, warmup, draws),
            Sampler::File(f) => f,
            Sampler::Composite(f) => {
                anyhow::bail!("{} needs the model's parameters: use build_chain", f.path)
            }
        };
        let kernel = InterpretedKernel::new(f.file.clone(), target.dim(), &f.sets)?;
        let adaptable = kernel.adapts(AdaptKind::StepSize) || kernel.adapts(AdaptKind::Metric);
        if !(f.adapt && adaptable) {
            return Ok(Box::new(kernel));
        }
        Ok(Box::new(Adapt::new(
            Box::new(kernel),
            f.target_accept,
            warmup,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::analytic::DiagGaussian;

    fn run(
        kind: BuiltIn,
        sets: &[&str],
        target: Arc<dyn Target>,
        warmup: u64,
        draws: u64,
        seed: u64,
    ) -> (Vec<(ChainState, StepInfo, Tuning)>, ChainSummary) {
        let sets: Vec<String> = sets.iter().map(|s| s.to_string()).collect();
        let spec = SamplerSpec::new(kind, &sets).unwrap();
        let mut k = spec.build(target.clone(), warmup, draws).unwrap();
        let mut rng = chain_rng(seed, 1);
        let mut out = vec![];
        let s = run_chain(
            target.as_ref(),
            k.as_mut(),
            &Init::Radius(2.0),
            warmup,
            draws,
            &mut rng,
            |_| Ok(()),
            |st, info, t| {
                out.push((st.clone(), info.clone(), t.clone()));
                Ok(())
            },
        )
        .unwrap();
        (out, s)
    }

    /// Accepted plan change (Phase 0 review): never re-tune after warmup.
    /// The tuning in force is identical at every post-warmup iteration, for
    /// every built-in sampler, and equals the chain's final tuning.
    #[test]
    fn tuning_is_frozen_after_warmup_for_every_sampler() {
        for kind in BuiltIn::ALL {
            let target: Arc<dyn Target> = Arc::new(DiagGaussian {
                mu: vec![1.0, -2.0, 0.5],
                sd: vec![1.0, 3.0, 0.2],
            });
            let (draws, summary) = run(kind, &[], target, 300, 200, 7);
            assert_eq!(draws.len(), 200);
            let first = &draws[0].2;
            assert!(
                first.step_size.is_some(),
                "{}: no step size reported",
                kind.name()
            );
            for (i, (_, _, t)) in draws.iter().enumerate() {
                assert_eq!(
                    t,
                    first,
                    "{}: tuning changed at post-warmup draw {i}",
                    kind.name()
                );
            }
            assert_eq!(&summary.final_tuning, first, "{}", kind.name());
            {
                assert!(
                    first.inv_metric.is_some(),
                    "{}: metric not adapted",
                    kind.name()
                );
            }
        }
    }

    #[test]
    fn same_seed_same_chain_different_stream_different_chain() {
        let target: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(4));
        for kind in BuiltIn::ALL {
            let (a, _) = run(kind, &[], target.clone(), 100, 50, 3);
            let (b, _) = run(kind, &[], target.clone(), 100, 50, 3);
            let (c, _) = run(kind, &[], target.clone(), 100, 50, 4);
            assert_eq!(a, b, "{}", kind.name());
            assert_ne!(a, c, "{}", kind.name());
        }
        let mut r1 = chain_rng(1, 1);
        let mut r2 = chain_rng(1, 2);
        let x: u64 = r1.random();
        let y: u64 = r2.random();
        assert_ne!(x, y);
    }

    #[test]
    fn set_rejects_unknown_keys_and_bad_values() {
        let e = SamplerSpec::new(BuiltIn::Mala, &["eps=0.1".into()]).unwrap_err();
        assert!(e.to_string().contains("has no setting `eps`"), "{e}");
        assert!(SamplerSpec::new(BuiltIn::Mala, &["step_size=-1".into()]).is_err());
        assert!(SamplerSpec::new(BuiltIn::Mala, &["target_accept=1.5".into()]).is_err());
        assert!(SamplerSpec::new(BuiltIn::Hmc, &["steps=0".into()]).is_err());
        assert!(SamplerSpec::new(BuiltIn::Rwm, &["adapt=maybe".into()]).is_err());
        assert!(SamplerSpec::new(BuiltIn::Rwm, &["noequals".into()]).is_err());
        let s = SamplerSpec::new(BuiltIn::Hmc, &["steps=20".into()]).unwrap();
        assert_eq!(
            s.settings_text(),
            "adapt:true jitter:true step_size:1 steps:20 target_accept:0.8"
        );
    }

    #[test]
    fn a_kernel_with_nothing_to_adapt_says_adapt_false() {
        // Rough edge 56: `# laplace_settings` said `adapt:true` anyway.
        let dir = tempfile::tempdir().unwrap();
        let plain = dir.path().join("plain.lapis");
        std::fs::write(
            &plain,
            "kernel plain {\n  tuning {\n    real<lower=0> eps = 0.5;\n  }\n  step {\n    \
             propose(q + eps * std_normal_rng(dim), 0);\n  }\n}\n",
        )
        .unwrap();
        let s = Sampler::from_arg(plain.to_str().unwrap(), &[]).unwrap();
        assert_eq!(s.settings_text(), "adapt:false");
        let tagged = dir.path().join("tagged.lapis");
        std::fs::write(
            &tagged,
            "kernel tagged {\n  tuning {\n    real<lower=0> eps = 0.5 @adapt(step_size, \
             target_accept = 0.234);\n  }\n  step {\n    propose(q + eps * \
             std_normal_rng(dim), 0);\n  }\n}\n",
        )
        .unwrap();
        let s = Sampler::from_arg(tagged.to_str().unwrap(), &[]).unwrap();
        assert!(
            s.settings_text().starts_with("adapt:true"),
            "{}",
            s.settings_text()
        );
    }

    #[test]
    fn adapt_false_keeps_the_given_step_size() {
        let target: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(2));
        let (draws, _) = run(
            BuiltIn::Mala,
            &["adapt=false", "step_size=0.3"],
            target,
            50,
            20,
            1,
        );
        assert!(draws
            .iter()
            .all(|d| d.2.step_size == Some(0.3) && d.2.inv_metric.is_none()));
    }

    #[test]
    fn init_radius_zero_starts_at_zero_and_draws_nothing() {
        let t = DiagGaussian::std_normal(3);
        let mut ev = Evaluator::new(&t);
        let mut a = chain_rng(1, 1);
        let s = initial_state(&Init::Radius(0.0), &mut ev, &mut a).unwrap();
        assert_eq!(s.q, vec![0.0; 3]);
        let mut b = chain_rng(1, 1);
        assert_eq!(a.random::<u64>(), b.random::<u64>());
    }

    #[test]
    fn init_gives_up_on_a_target_with_no_finite_density() {
        struct Nowhere;
        impl Target for Nowhere {
            fn dim(&self) -> usize {
                1
            }
            fn log_density_gradient(&self, _: &[f64], _: &mut [f64]) -> anyhow::Result<f64> {
                Ok(f64::NEG_INFINITY)
            }
        }
        let mut ev = Evaluator::new(&Nowhere);
        let e = initial_state(&Init::Radius(2.0), &mut ev, &mut chain_rng(1, 1)).unwrap_err();
        assert!(
            e.to_string().contains("no finite log density after 100"),
            "{e}"
        );
        assert!(e.to_string().contains("the log density is -inf"), "{e}");
    }

    /// A model that throws: its own message reaches the init error, for
    /// every kind of init, and under a block view.
    #[test]
    fn init_errors_carry_the_models_exception() {
        struct Throws;
        impl Target for Throws {
            fn dim(&self) -> usize {
                2
            }
            fn log_density_gradient(&self, _: &[f64], _: &mut [f64]) -> anyhow::Result<f64> {
                Ok(f64::NEG_INFINITY)
            }
            fn explain_failure(&self, _: &[f64]) -> Option<String> {
                Some("Exception: add: m1 (200, 8) and m2 (8, 8) must match in size".into())
            }
        }
        let msg = "the model threw: Exception: add: m1 (200, 8) and m2 (8, 8) must match in size";
        for init in [
            Init::Radius(2.0),
            Init::Radius(0.0),
            Init::Point(vec![0.5, 0.5]),
        ] {
            let mut ev = Evaluator::new(&Throws);
            let e = initial_state(&init, &mut ev, &mut chain_rng(1, 1)).unwrap_err();
            assert!(e.to_string().contains(msg), "{init:?}: {e}");
        }
        // A finite density with a non-finite gradient says which coordinate.
        struct BadGrad;
        impl Target for BadGrad {
            fn dim(&self) -> usize {
                2
            }
            fn log_density_gradient(&self, _: &[f64], g: &mut [f64]) -> anyhow::Result<f64> {
                g[0] = 0.0;
                g[1] = f64::NAN;
                Ok(0.0)
            }
        }
        let mut ev = Evaluator::new(&BadGrad);
        let e = initial_state(&Init::Radius(0.0), &mut ev, &mut chain_rng(1, 1)).unwrap_err();
        assert!(
            e.to_string()
                .contains("the gradient is not finite (coordinate 2)"),
            "{e}"
        );
    }
}
