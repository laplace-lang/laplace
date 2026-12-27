//! `laplace-sample sample --backend jax` (experimental, JAX step 2).
//!
//! The kernel, marked `: jax`, is compiled to Python
//! (`laplace_sampler_syntax::lapis::jax_emit`) and run by the
//! `laplace-jax` package in a child process (`python -m laplace_jax.cli`),
//! every chain at once. The child streams the saved draws back in frames
//! (see that module for the protocol) and this side writes them with the
//! same CSV writer as the CPU backend, so the files have the same columns,
//! header and provenance lines; they add `# laplace_backend = jax ...`.
//!
//! The target is a Python function, `--target file.py:fn` (a JAX log
//! density on an unconstrained vector), or a Stan model (JAX step 4). A
//! Stan model runs through BridgeStan, on the CPU, for conformance testing
//! only (the JAX backend spec, section 5): laplace compiles it as for the
//! CPU backend, `laplace_jax.stan` loads the library, and the draws come
//! back unconstrained, so this side constrains them (generated quantities
//! included) with the CPU backend's own model and gq streams.
//! A `.lapsampler`'s `target { }` (JAX step 5) is the main path: its
//! functions compiled to JAX too, the data checked here first
//! ([`crate::jax_target`]); the draws are constrained here, with the
//! layout worked out from its declarations. A `.lapsampler` runs on this
//! backend when its `kernel { }` is one line, `rest : <kernel>` (blocks and
//! combinators come later).
//!
//! `n_grad__` / `n_logp__` / `n_hess__` count the evaluations JAX really
//! made. The CPU backend's cache makes a repeated evaluation at the same
//! point free; JAX has no cache, the emitter reuses what it can prove it
//! already has instead (see `jax_emit`), and costs on par or lower.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use bridgestan::{Model, StanLibrary};

use laplace_sampler_syntax::lapis::builtins::Registry;
use laplace_sampler_syntax::lapis::jax_emit;

use crate::csv::{lp_batch, num, stat_columns, Header, KernelLine, LP_PYTHON, LP_STAN, LP_TARGET};
use crate::kernel::{InvMetric, Kernel, Tuning};
use crate::lapis::kernel::InterpretedKernel;
use crate::output::{self, Chain, ChainSink};
use crate::runner::{gq_seed, Sampler};
use crate::sample::{names, resolve_run, stan_data, SampleArgs, DEFAULT_CHAINS};

/// What `--backend jax` samples.
#[derive(Clone, Copy, Debug)]
pub enum JaxTarget<'a> {
    /// `--target file.py:function`.
    Python(&'a str),
    /// The model argument, a `.stan` or `.laplace` file, through BridgeStan.
    Stan,
    /// The `--sampler` `.lapsampler`'s own `target { }` (JAX step 5).
    Sampler,
}

/// The warning a Stan model on the JAX backend gets (spec, section 5).
pub const STAN_WARNING: &str = "warning: a Stan model on the JAX backend runs through BridgeStan, \
on the CPU: every evaluation leaves JAX, so there is no speedup and the CPU backend (drop \
--backend jax) is faster. This path is for conformance testing. help: for the GPU, write \
the model as a `target { }` in a .lapsampler, or as a JAX function (--target file.py:function)";

/// How a draw reaches the CSV: as it is (a Python target), constrained by
/// the Stan model, or by a `target { }`'s transforms.
enum Constrain {
    No,
    Stan(StanSide),
    Target(crate::jax_target::Layout, Vec<f64>),
}

/// A Stan target's host side: the CPU backend's model, for the CSV
/// columns and to constrain each draw, and one gq stream per chain.
struct StanSide {
    model: Model<Arc<StanLibrary>>,
    rngs: Vec<bridgestan::Rng<Arc<StanLibrary>>>,
    names: Vec<String>,
    out: Vec<f64>,
}

/// The built-in kernels that have a `.lapis` twin, marked `: jax`.
const BUILTIN_KERNELS: [(&str, &str); 2] = [
    ("rwm", include_str!("../kernels/rwm.lapis")),
    ("mala", include_str!("../kernels/mala.lapis")),
];

/// Where compiled kernels go: `$LAPLACE_JAX_CACHE`, else
/// `~/.laplace/cache/jax`.
pub fn cache_root() -> anyhow::Result<PathBuf> {
    if let Some(p) = std::env::var_os("LAPLACE_JAX_CACHE") {
        return Ok(PathBuf::from(p));
    }
    Ok(crate::bridgestan_src::laplace_home()?
        .join("cache")
        .join("jax"))
}

/// `LAPLACE_PYTHON`, else `python3`.
pub fn python() -> String {
    std::env::var("LAPLACE_PYTHON").unwrap_or_else(|_| "python3".to_string())
}

/// The most the compiled programs kept between runs may take.
const COMPILED_MAX: u64 = 512 << 20;

/// JAX's own cache of compiled programs, in a folder of ours: a run of a
/// kernel and target that ran before starts without compiling. Empty (no
/// cache) when the user chose a folder, or when ours cannot be private:
/// what is in it is run.
fn compile_cache() -> Vec<(&'static str, std::ffi::OsString)> {
    const DIR: &str = "JAX_COMPILATION_CACHE_DIR";
    if std::env::var_os(DIR).is_some() {
        return vec![];
    }
    let Some(dir) = cache_root().ok().and_then(|r| compiled_dir(&r)) else {
        return vec![];
    };
    prune(&dir, COMPILED_MAX);
    let mut vars = vec![(DIR, dir.into_os_string())];
    // Keep every program: by default only those that took a second.
    let least = "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS";
    if std::env::var_os(least).is_none() {
        vars.push((least, "0".into()));
    }
    vars
}

/// `<root>/compiled/<processor>`, readable by its owner only. A program is
/// compiled for one processor, and a home folder may be shared by several.
#[cfg(unix)]
fn compiled_dir(root: &Path) -> Option<PathBuf> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let cpu: Vec<&str> = cpu
        .lines()
        .filter(|l| {
            l.starts_with("model name") || l.starts_with("flags") || l.starts_with("Features")
        })
        .take(2)
        .collect();
    let root = std::path::absolute(root).ok()?;
    let compiled = root.join("compiled");
    let dir = compiled.join(&crate::sha256_hex(cpu.join("\n").as_bytes())[..16]);
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&dir)
        .ok()?;
    let private = std::fs::Permissions::from_mode(0o700);
    // Fails for a folder of another user, which is then not used.
    std::fs::set_permissions(&compiled, private.clone()).ok()?;
    std::fs::set_permissions(&dir, private).ok()?;
    Some(dir)
}

#[cfg(not(unix))]
fn compiled_dir(root: &Path) -> Option<PathBuf> {
    let dir = std::path::absolute(root).ok()?.join("compiled");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// Over `max` bytes, delete the files of `dir` used longest ago until half
/// of that is left. A run that loses a file compiles again.
fn prune(dir: &Path, max: u64) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<_> = entries
        .flatten()
        .filter_map(|e| {
            let m = e.metadata().ok().filter(|m| m.is_file())?;
            let used = m.modified().ok()?.max(m.accessed().ok()?);
            Some((used, m.len(), e.path()))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    if total <= max {
        return;
    }
    files.sort();
    for (_, len, path) in files {
        if total <= max / 2 {
            break;
        }
        if std::fs::remove_file(path).is_ok() {
            total -= len;
        }
    }
}

fn write_if_changed(path: &Path, text: &str) -> anyhow::Result<()> {
    if std::fs::read_to_string(path).ok().as_deref() != Some(text) {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, text)?;
    }
    Ok(())
}

/// `--sampler` as a `.lapis` path: a file as given, or a built-in's
/// twin written to the cache.
fn kernel_path(sampler: &str) -> anyhow::Result<String> {
    if laplace::package::is_lapis_spec(sampler) {
        return Ok(sampler.to_string());
    }
    anyhow::ensure!(
        !sampler.ends_with(".lapsampler"),
        "a .lapsampler does not run on the JAX backend yet: give --sampler a kernel \
         (rwm, mala, or a .lapis marked `: jax`)"
    );
    let found = BUILTIN_KERNELS
        .iter()
        .chain(laplace_sampler_syntax::builtin_kernels::JAX_KERNELS.iter())
        .find(|(n, _)| *n == sampler);
    let Some((name, src)) = found else {
        anyhow::ensure!(
            sampler != "nuts",
            "the default sampler, nuts, does not run on the JAX backend yet. help: give \
             --sampler rwm, mala, or a .lapis marked `: jax`"
        );
        anyhow::bail!(
            "`{sampler}` does not run on the JAX backend yet. help: use rwm, mala, or a \
             .lapis marked `: jax`"
        );
    };
    let p = cache_root()?.join("builtin").join(format!("{name}.lapis"));
    write_if_changed(&p, src)?;
    Ok(p.to_string_lossy().into_owned())
}

/// What the child reports first.
#[derive(serde::Deserialize)]
struct Hello {
    dim: usize,
    param_names: Vec<String>,
    /// What the kernel reports with `stat()`, in the order of the columns.
    #[serde(default)]
    stats: Vec<String>,
    jax_version: String,
    runtime_version: String,
    device: String,
    precision: String,
}

impl Hello {
    /// The runtime checks a kernel's version at import, but 0.7.0 does not
    /// look at the patch version, and lacks functions 0.7.1 kernels call.
    fn check_runtime(&self) -> anyhow::Result<()> {
        let parts = |v: &str| -> Vec<u64> { v.split('.').map_while(|p| p.parse().ok()).collect() };
        anyhow::ensure!(
            parts(&self.runtime_version) >= parts(crate::VERSION),
            "laplace-jax {} is older than laplace-sample {}. help: {}",
            self.runtime_version,
            crate::VERSION,
            install_help()
        );
        Ok(())
    }
}

/// Each chain's tuning after warmup.
#[derive(serde::Deserialize)]
struct Adapted {
    step_size: Option<Vec<f64>>,
    /// Per chain: a vector (diagonal) or a matrix (rows).
    metric: Option<Vec<serde_json::Value>>,
    dense: bool,
    /// `@adapt(trajectory_length)` (E6): per chain. Absent from an older
    /// runtime, which had none.
    #[serde(default)]
    trajectory_length: Option<Vec<f64>>,
}

#[derive(serde::Deserialize)]
struct Failure {
    message: String,
}

enum Frame {
    Hello(Hello),
    Adapted(Adapted),
    Draws {
        chains: usize,
        rows: usize,
        cols: usize,
        values: Vec<f64>,
    },
    Error(String),
    /// The end; the evaluations after the last saved row, summed over
    /// chains (gradients, densities, Hessians), if the runtime sent them.
    Done([u64; 3]),
}

#[derive(serde::Deserialize)]
struct Finished {
    #[serde(default)]
    unsaved: Option<[f64; 3]>,
}

fn read_frame(r: &mut impl Read) -> anyhow::Result<Option<Frame>> {
    let mut head = [0u8; 9];
    match r.read_exact(&mut head) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let len = u64::from_le_bytes(head[1..].try_into().unwrap()) as usize;
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload)?;
    Ok(Some(match head[0] {
        b'H' => Frame::Hello(serde_json::from_slice(&payload)?),
        b'A' => Frame::Adapted(serde_json::from_slice(&payload)?),
        b'E' => Frame::Error(serde_json::from_slice::<Failure>(&payload)?.message),
        b'Z' => {
            let unsaved = if payload.is_empty() {
                None
            } else {
                serde_json::from_slice::<Finished>(&payload)?.unsaved
            };
            Frame::Done(unsaved.map_or([0; 3], |u| u.map(|x| x as u64)))
        }
        b'D' => {
            anyhow::ensure!(payload.len() >= 12, "a short draws frame");
            let u = |i: usize| u32::from_le_bytes(payload[i..i + 4].try_into().unwrap()) as usize;
            let (chains, rows, cols) = (u(0), u(4), u(8));
            let values: Vec<f64> = payload[12..]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect();
            anyhow::ensure!(
                values.len() == chains * rows * cols,
                "a draws frame of the wrong size"
            );
            Frame::Draws {
                chains,
                rows,
                cols,
                values,
            }
        }
        k => anyhow::bail!("unknown frame `{}` from laplace-jax", k as char),
    }))
}

/// A float32 value, as the shortest decimal that is that float32: `0.1`,
/// not the `0.10000000149011612` its float64 widening would print.
fn shortest_f32(x: f64) -> f64 {
    (x as f32).to_string().parse().unwrap_or(x)
}

fn tuning_of(a: &Adapted, chain: usize) -> anyhow::Result<Tuning> {
    let inv_metric = match &a.metric {
        None => None,
        Some(m) => {
            let m = &m[chain];
            Some(if a.dense {
                let rows: Vec<Vec<f64>> = serde_json::from_value(m.clone())?;
                let n = rows.len();
                InvMetric::Dense(nalgebra::DMatrix::from_fn(n, n, |i, j| rows[i][j]))
            } else {
                InvMetric::Diag(serde_json::from_value(m.clone())?)
            })
        }
    };
    Ok(Tuning {
        step_size: a.step_size.as_ref().map(|s| s[chain]),
        inv_metric,
    })
}

/// Run `--backend jax`.
/// `precision`: "float64" or "float32" (the kernel must declare it).
pub fn sample(
    args: &SampleArgs,
    target: JaxTarget<'_>,
    precision: &str,
) -> anyhow::Result<output::Run> {
    if let JaxTarget::Python(_) = target {
        anyhow::ensure!(
            args.data.is_none(),
            "--data does not apply to a Python target: it loads its own data"
        );
        anyhow::ensure!(
            args.hessian.is_none(),
            "--hessian does not apply to a Python target: its Hessians are exact (autodiff)"
        );
    }
    anyhow::ensure!(
        args.parallel_chains.is_none(),
        "--parallel-chains means nothing on the JAX backend: every chain runs at once, in \
         one program"
    );
    let init_radius = match &args.init[..] {
        [] => 2.0,
        [r] => r
            .parse::<f64>()
            .ok()
            .filter(|r| r.is_finite() && *r >= 0.0)
            .ok_or_else(|| {
                anyhow::anyhow!("--init on the JAX backend is a radius (a number >= 0), got `{r}`")
            })?,
        _ => anyhow::bail!("--init on the JAX backend is one radius"),
    };
    if let JaxTarget::Python(target) = target {
        let (path, fn_name) = target
            .rsplit_once(':')
            .ok_or_else(|| anyhow::anyhow!("--target expects file.py:function, got `{target}`"))?;
        let target_path = PathBuf::from(path);
        anyhow::ensure!(
            target_path.is_file(),
            "--target: {} does not exist",
            target_path.display()
        );
        anyhow::ensure!(
            !fn_name.is_empty(),
            "--target expects file.py:function, got `{target}`"
        );
    }

    // JAX step 9: `--set batch_size=n` is the target's, not the kernel's.
    let mut batch_size = None;
    let mut sets = vec![];
    for s in &args.set {
        match s.split_once('=') {
            Some(("batch_size", v)) => {
                batch_size = Some(v.trim().parse::<u64>().map_err(|_| {
                    anyhow::anyhow!("--set batch_size: `{v}` is not a whole number")
                })?)
            }
            _ => sets.push(s.clone()),
        }
    }

    // The kernel: checked, marked, compiled. A .lapsampler gives it (one
    // line, `rest : <kernel>`), its run lengths and maybe the target.
    let (kernel_spec, label, file) = if args.sampler.ends_with(".lapsampler") {
        // Rough edge 59: the other --set values change the first kernel.
        let f = crate::lapsampler::SamplerFile::load_with_sets(Path::new(&args.sampler), &sets)
            .map_err(crate::lapsampler::errors)?;
        for w in &f.warnings {
            eprintln!("warning: {w}");
        }
        let (spec, label) = lapsampler_kernel(&f)?;
        (spec, label, Some(f))
    } else {
        let label = if laplace::package::is_lapis_spec(&args.sampler) {
            None
        } else {
            Some(format!("{} (built-in)", args.sampler))
        };
        (
            Sampler::from_arg(&kernel_path(&args.sampler)?, &sets)?,
            label,
            None,
        )
    };
    let builtin = label.is_some();
    let file_target = file.as_ref().and_then(|f| f.target.as_ref());
    match (target, file_target) {
        (JaxTarget::Sampler, None) => anyhow::bail!(
            "{} has no `target {{ }}`: give the target with --target file.py:function, or a \
             Stan model",
            args.sampler
        ),
        (JaxTarget::Python(_) | JaxTarget::Stan, Some(_)) => anyhow::bail!(
            "{} has a `target {{ }}`, so it is the target: give a model or --target, or a \
             .lapsampler with a target, not both",
            args.sampler
        ),
        _ => {}
    }
    let kernel = compile(kernel_spec, label)?;
    let (spec, checked) = (&kernel.spec, &kernel.checked);
    let fs = kernel.file();
    let batched =
        matches!(target, JaxTarget::Sampler) && file_target.is_some_and(|t| t.batch.is_some());
    if checked.uses_batches && !matches!(target, JaxTarget::Python(_)) && !batched {
        anyhow::bail!(
            "kernel `{}` uses batches: it needs a target with batched data (`batch(n) {{ }}` in \
             its `target {{ data {{ }} }}`, with `log_prior` and `log_likelihood`); {}",
            checked.kernel.name,
            match target {
                JaxTarget::Stan => "a Stan model has none",
                _ => "this target has none",
            }
        );
    }
    anyhow::ensure!(
        batch_size.is_none() || batched,
        "--set batch_size is for a target with batched data (`batch(n) {{ }}`)"
    );
    if batch_size.is_some() && !checked.uses_batches {
        eprintln!(
            "warning: --set batch_size has no effect: kernel `{}` does not use batches (it \
             reads the whole data every step)",
            checked.kernel.name
        );
    }
    anyhow::ensure!(
        precision == "float64" || checked.jax_float32,
        "kernel `{k}` runs in float64 only: it does not declare that it tolerates float32. \
         help: drop --precision, or, if the kernel does tolerate it, write \
         `kernel {k} : jax(float32) {{` (not for HMC-style kernels)",
        k = checked.kernel.name
    );

    let run = match &file {
        // The file's warmup { } and draws { }, unless the command line says.
        Some(f) => {
            let r = crate::sample::Run {
                warmup: args
                    .warmup
                    .or(f.warmup())
                    .unwrap_or(crate::sample::DEFAULT_WARMUP),
                draws: args
                    .draws
                    .or(f.draws())
                    .unwrap_or(crate::sample::DEFAULT_DRAWS),
                thin: args.thin.or(f.thin()).unwrap_or(1),
            };
            anyhow::ensure!(r.draws >= 1, "draws must be at least 1");
            anyhow::ensure!(r.thin >= 1, "thin must be at least 1");
            r
        }
        None => resolve_run(args, spec)?,
    };
    let chains = args.chains.unwrap_or(DEFAULT_CHAINS);
    anyhow::ensure!(chains >= 1, "--chains must be at least 1");
    let seed = args.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    // The target: a Python function, or a compiled Stan model.
    let mut output = args.output.clone();
    let mut lp = LP_TARGET.to_string();
    let mut data = vec![];
    let (stem, model_name, stan, target_cfg) = match target {
        JaxTarget::Python(t) => {
            lp = LP_PYTHON.to_string();
            let stem = Path::new(t.rsplit_once(':').map_or(t, |(p, _)| p))
                .file_stem()
                .map_or("target".into(), |s| s.to_string_lossy().into_owned());
            let model_name = format!("{stem}_model");
            (
                stem,
                model_name,
                Constrain::No,
                ("target", serde_json::json!(t)),
            )
        }
        JaxTarget::Sampler => {
            let f = file.as_ref().expect("checked above");
            let t = f.target.as_ref().expect("checked above");
            anyhow::ensure!(
                args.hessian.is_none(),
                "--hessian does not apply to a target {{ }}: its Hessians are exact (autodiff)"
            );
            let prepared = crate::jax_target::prepare_with(t, args.data.as_deref(), batch_size)?;
            if let (true, Some((size, of))) = (checked.uses_batches, prepared.batch) {
                lp = lp_batch(size, of);
            }
            data = prepared.data;
            let stem = Path::new(&args.sampler)
                .file_stem()
                .map_or("target".into(), |s| s.to_string_lossy().into_owned());
            (
                stem,
                f.ast.name.clone(),
                Constrain::Target(prepared.layout, vec![]),
                ("lapis_target", prepared.config),
            )
        }
        JaxTarget::Stan => {
            lp = LP_STAN.to_string();
            if let Some(d) = &args.data {
                anyhow::ensure!(d.exists(), "--data {} does not exist", d.display());
            }
            let stan_file = crate::model::stan_file_for(&args.model)?;
            output = crate::posterior::with_stage2(&output, &args.model)?;
            let prepared = crate::model::prepare_for(&stan_file, args.hessian.unwrap_or_default())?;
            eprintln!("{STAN_WARNING}");
            if prepared.cache_hit {
                eprintln!("Using cached model build {}", prepared.library.display());
            }
            let lib = Arc::new(bridgestan::open_library(&prepared.library)?);
            // The child takes the same argument: a path or JSON text.
            let data = stan_data(
                args.data
                    .as_ref()
                    .map(std::path::absolute)
                    .transpose()?
                    .as_deref(),
                &stan_file,
            )?;
            let model = Model::new(lib.clone(), data.clone(), seed as u32)?;
            let model_name = model.name()?.to_string();
            let names = names(model.param_names(true, true));
            let rngs = (1..=chains)
                .map(|c| bridgestan::Rng::new(lib.clone(), gq_seed(seed, c)))
                .collect::<Result<Vec<_>, _>>()?;
            let data = data.map(|d| d.to_string_lossy().into_owned());
            let cfg = serde_json::json!({
                "library": prepared.library,
                "data": data,
                "seed": seed as u32,
            });
            let out = vec![0.0; names.len()];
            let side = StanSide {
                model,
                rngs,
                names,
                out,
            };
            (
                prepared.stem,
                model_name,
                Constrain::Stan(side),
                ("stan", cfg),
            )
        }
    };
    let mut cfg = kernel.config(
        target_cfg,
        &RunCounts {
            chains,
            warmup: run.warmup,
            draws: run.draws,
            thin: run.thin,
            seed,
        },
        init_radius,
        precision,
    );
    drive(&mut cfg, &data, |out| {
        consume(
            out,
            args,
            &output,
            spec,
            fs,
            checked,
            run,
            chains,
            seed,
            Names {
                stem: &stem,
                model: &model_name,
                builtin,
                lp,
                target: file_target.map(|t| {
                    let mut all = String::new();
                    // The files' text only: their paths depend on where
                    // laplace runs from.
                    for (_, src) in &t.sources {
                        all.push_str(src);
                    }
                    // A batched target: both halves, and the batch size
                    // actually used (`--set batch_size` included), so the
                    // run can be repeated from its files.
                    let density = match &t.batch {
                        None => t.entry.clone(),
                        Some(b) => format!(
                            "{} + {}, batches of {}",
                            t.entry,
                            b.likelihood,
                            batch_size.unwrap_or(b.size)
                        ),
                    };
                    format!(
                        "{density} ({}, sha256: {})",
                        t.label,
                        crate::sha256_hex(all.as_bytes())
                    )
                }),
            },
            stan,
        )
    })
}

/// The kernel of a `.lapsampler` on this backend: its one kernel line,
/// `rest : <kernel>` or `rest : adapt(<kernel>, ...)`, where the kernel is
/// rwm, mala, a local `.lapis` or a library kernel, with its settings.
/// As on the CPU backend, a `.lapis` adapts only inside `adapt(...)`;
/// the built-ins adapt unless told `adapt = false`. The label is the
/// built-in's, `None` for a file.
fn lapsampler_kernel(
    f: &crate::lapsampler::SamplerFile,
) -> anyhow::Result<(Sampler, Option<String>)> {
    use crate::lapsampler::parse::{ArgValue, KExpr, LineTarget};
    let one_line = || {
        anyhow::anyhow!(
            "{}: on the JAX backend a .lapsampler has one kernel line, `rest : <kernel>` \
             (or `rest : adapt(<kernel>)`), in this release; blocks and combinators run on \
             the CPU backend",
            f.path
        )
    };
    let [line] = &f.ast.lines[..] else {
        return Err(one_line());
    };
    if !matches!(line.target, LineTarget::Rest) {
        return Err(one_line());
    }
    let (k, adapt, target_accept) = match &line.kernel {
        KExpr::Adapt(k, args, _) => (
            k.as_ref(),
            true,
            args.iter()
                .find(|a| a.name == "target_accept")
                .and_then(crate::lapsampler::number),
        ),
        k => (k, false, None),
    };
    let numbers = |args: &[crate::lapsampler::parse::Arg]| -> Vec<(String, f64)> {
        args.iter()
            .filter_map(|a| Some((a.name.clone(), crate::lapsampler::number(a)?)))
            .collect()
    };
    match k {
        KExpr::BuiltIn { name, args, .. } => {
            let twin = kernel_path(name)?;
            let file = crate::lapis::kernel::LapisFile::load(Path::new(&twin))?;
            // The built-in's `step_size` is the twin's @adapt(step_size) value.
            let step = file
                .check(None)?
                .step_size
                .map(|i| file.check(None).map(|c| c.tuning[i].name.clone()))
                .transpose()?;
            let mut sets: Vec<String> = args
                .iter()
                .map(|a| {
                    let key = match (&step, a.name.as_str()) {
                        (Some(s), "step_size") => s.clone(),
                        (_, n) => n.to_string(),
                    };
                    match a.value {
                        ArgValue::Number(v) => format!("{key}={v}"),
                        ArgValue::Bool(v) => format!("{key}={v}"),
                    }
                })
                .collect();
            if let Some(ta) = target_accept {
                sets.push(format!("target_accept={ta}"));
            }
            Ok((
                Sampler::from_arg(&twin, &sets)?,
                Some(format!("{name} (built-in)")),
            ))
        }
        KExpr::Path { .. } | KExpr::Library { .. } => {
            let key = crate::lapsampler::kernel_key(k).expect("a file");
            let file = f
                .kernels
                .iter()
                .find(|(kk, _)| *kk == key)
                .map(|(_, f)| f.clone())
                .ok_or_else(|| anyhow::anyhow!("kernel {key} was not loaded"))?;
            let settable = file.settable();
            let sets = numbers(match k {
                KExpr::Path { args, .. } | KExpr::Library { args, .. } => args,
                _ => unreachable!(),
            });
            for (n, _) in &sets {
                anyhow::ensure!(
                    settable.contains(n),
                    "`{key}` has no setting `{n}`; its settings are: {}",
                    settable.join(", ")
                );
            }
            Ok((
                Sampler::File(crate::runner::FileSampler {
                    file,
                    sets,
                    adapt,
                    target_accept,
                }),
                None,
            ))
        }
        _ => Err(one_line()),
    }
}

/// A kernel compiled for the JAX runtime: checked, marked, emitted into the
/// cache.
pub struct JaxKernel {
    /// A `Sampler::File`: the kernel and its settings.
    pub spec: Sampler,
    pub checked: laplace_sampler_syntax::lapis::check::Checked,
    /// The emitted module.
    pub module: PathBuf,
    /// What the suite and SBC run it in: `float64` unless asked for
    /// `float32` (which the kernel must declare; [`JaxKernel::with_precision`]).
    pub precision: String,
}

/// How long and how many chains a run is.
pub struct RunCounts {
    pub chains: u64,
    pub warmup: u64,
    pub draws: u64,
    pub thin: u64,
    pub seed: u64,
}

impl JaxKernel {
    /// Run it in `precision`; float32 only for a kernel declaring
    /// `: jax(float32)`.
    pub fn with_precision(mut self, precision: &str) -> anyhow::Result<Self> {
        anyhow::ensure!(
            precision == "float64" || self.checked.jax_float32,
            "kernel `{k}` runs in float64 only: it does not declare that it tolerates float32. \
             help: drop --precision, or, if the kernel does tolerate it, write \
             `kernel {k} : jax(float32) {{` (not for HMC-style kernels)",
            k = self.checked.kernel.name
        );
        self.precision = precision.to_string();
        Ok(self)
    }

    pub fn file(&self) -> &crate::runner::FileSampler {
        match &self.spec {
            Sampler::File(fs) => fs,
            _ => unreachable!("compile takes a Sampler::File"),
        }
    }

    /// The child's run configuration; `target` is `("target", "file.py:fn")`
    /// or `("stan", {library, data, seed})`.
    pub fn config(
        &self,
        target: (&str, serde_json::Value),
        n: &RunCounts,
        init_radius: f64,
        precision: &str,
    ) -> serde_json::Value {
        let fs = self.file();
        let tuning: serde_json::Map<String, serde_json::Value> = fs
            .sets
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::json!(v)))
            .collect();
        let mut cfg = serde_json::json!({
            "kernel": self.module,
            "chains": n.chains,
            "warmup": n.warmup,
            "draws": n.draws,
            "thin": n.thin,
            "seed": n.seed,
            "init_radius": init_radius,
            "tuning": tuning,
            "adapt": fs.adapt,
            "target_accept": fs.target_accept,
            "precision": precision,
        });
        cfg[target.0] = target.1;
        cfg
    }
}

/// Check, mark and emit a `.lapis` sampler. `label`: what the module
/// says it came from (default: the file).
pub fn compile(spec: Sampler, label: Option<String>) -> anyhow::Result<JaxKernel> {
    let Sampler::File(fs) = &spec else {
        anyhow::bail!(
            "only a single .lapis kernel runs on the JAX backend (not `{}`)",
            spec.name()
        )
    };
    let checked = fs.file.check(None)?;
    anyhow::ensure!(
        checked.jax,
        "{}: kernel `{}` is not marked for the JAX backend. help: write `kernel {} : jax {{`; \
         `laplace sampler check` then says whether it can run there",
        fs.file.path,
        checked.kernel.name,
        checked.kernel.name
    );
    let label = label.unwrap_or_else(|| fs.file.path.clone());
    let module = jax_emit::emit(&checked, &Registry::standard(), &label).map_err(|es| {
        anyhow::anyhow!(
            "{}",
            es.iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("\n")
        )
    })?;
    let key = &crate::sha256_hex(module.as_bytes())[..16];
    let module_path = cache_root()?
        .join("kernels")
        .join(key)
        .join(format!("{}.py", checked.kernel.name));
    write_if_changed(&module_path, &module)?;
    Ok(JaxKernel {
        spec,
        checked,
        module: module_path,
        precision: "float64".to_string(),
    })
}

/// The JAX twin of a sampler the reference suite or SBC was asked to
/// test: a `.lapis` as it is, a built-in through its marked twin with
/// `sets` (the test file's and `--set`).
pub fn for_test(sampler: &Sampler, sets: &[String]) -> anyhow::Result<JaxKernel> {
    match sampler {
        Sampler::File(_) => compile(sampler.clone(), None),
        Sampler::BuiltIn(b) => {
            let name = b.kind.name();
            compile(
                Sampler::from_arg(&kernel_path(name)?, sets)?,
                Some(format!("{name} (built-in)")),
            )
        }
        other => anyhow::bail!(
            "`{}` does not run on the JAX backend: it takes a kernel (rwm, mala, or a \
             .lapis marked `: jax`), not a .lapsampler",
            other.name()
        ),
    }
}

/// Run `python -m laplace_jax.cli` on `cfg` and hand its frames to
/// `consume`, which returns `Ok(None)` if the child said nothing at all
/// (it could not start). The child is always waited for.
fn drive<T>(
    cfg: &mut serde_json::Value,
    data: &[u8],
    consume: impl FnOnce(&mut BufReader<std::process::ChildStdout>) -> anyhow::Result<Option<T>>,
) -> anyhow::Result<T> {
    let py = python();
    let mut child = Command::new(&py)
        .args(["-m", "laplace_jax.cli"])
        .envs(compile_cache())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| anyhow::anyhow!("cannot run `{py}` ({e}). help: {}", install_help()))?;
    {
        let mut stdin = child.stdin.take().expect("piped");
        cfg["data_bytes"] = data.len().into();
        // A child that could not start has closed its end: `consume` finds
        // no frame, which says more than "broken pipe".
        match writeln!(stdin, "{cfg}").and_then(|()| stdin.write_all(data)) {
            Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => return Err(e.into()),
            _ => {}
        }
    }
    let mut out = BufReader::with_capacity(1 << 20, child.stdout.take().expect("piped"));
    let result = consume(&mut out);
    // Whatever happened, do not leave the child running.
    drop(out);
    let status = child.wait()?;
    match result {
        Ok(Some(v)) => Ok(v),
        Ok(None) => anyhow::bail!(
            "the JAX backend stopped before it started (Python: {status}). help: {}",
            install_help()
        ),
        Err(e) => Err(e),
    }
}

/// A run's draws, kept in memory (the suite, SBC).
pub struct Collected {
    pub dim: usize,
    /// `draws[c][i]`: chain c's i-th saved draw, unconstrained.
    pub draws: Vec<Vec<Vec<f64>>>,
    pub grads: u64,
    pub logps: u64,
    pub hess: u64,
    /// Wall time from the end of warmup to the end of the run.
    pub secs: f64,
}

/// Run `cfg` and keep every saved draw in memory.
pub fn collect(cfg: &mut serde_json::Value) -> anyhow::Result<Collected> {
    drive(cfg, &[], |out| {
        let mut c = Collected {
            dim: 0,
            draws: vec![],
            grads: 0,
            logps: 0,
            hess: 0,
            secs: 0.0,
        };
        let mut started = false;
        let mut since = None;
        let mut first = 5;
        loop {
            let Some(frame) = read_frame(out)? else {
                if !started {
                    return Ok(None);
                }
                anyhow::bail!("the JAX backend stopped in the middle of the run (see above)");
            };
            started = true;
            match frame {
                Frame::Hello(h) => {
                    h.check_runtime()?;
                    c.dim = h.dim;
                    first = 5 + h.stats.len();
                }
                Frame::Adapted(_) => since = Some(std::time::Instant::now()),
                Frame::Draws {
                    chains,
                    rows,
                    cols,
                    values,
                } => {
                    anyhow::ensure!(cols == first + c.dim, "laplace-jax sent {cols} columns");
                    if c.draws.is_empty() {
                        c.draws = vec![vec![]; chains];
                    }
                    for (k, chain) in c.draws.iter_mut().enumerate() {
                        for r in 0..rows {
                            let row = &values[(k * rows + r) * cols..(k * rows + r + 1) * cols];
                            c.grads += row[2] as u64;
                            c.logps += row[3] as u64;
                            c.hess += row[4] as u64;
                            chain.push(row[first..].to_vec());
                        }
                    }
                }
                Frame::Error(m) => anyhow::bail!("{m}"),
                Frame::Done([g, l, h]) => {
                    c.grads += g;
                    c.logps += l;
                    c.hess += h;
                    break;
                }
            }
        }
        c.secs = since.map_or(0.0, |t| t.elapsed().as_secs_f64());
        Ok(Some(c))
    })
}

/// laplace-jax is not on PyPI yet, so the hint installs it from the
/// compiler's release tag, the same version by construction.
pub(crate) fn install_help() -> String {
    format!(
        "the JAX backend runs `$LAPLACE_PYTHON -m laplace_jax.cli` (else python3); that \
         Python needs jax and laplace-jax {v}: `pip install \
         \"laplace-jax @ git+https://github.com/laplace-lang/laplace@v{v}#subdirectory=laplace-jax\"` \
         (add \"jax[cuda12]\" for an NVIDIA GPU)",
        v = crate::VERSION
    )
}

/// The CSV files' stem and the header's model name; whether the kernel
/// is a built-in's twin (part of this release).
struct Names<'a> {
    stem: &'a str,
    model: &'a str,
    builtin: bool,
    /// The `# lp__` line's value.
    lp: String,
    /// The `# laplace_target` line's value, for a `target { }`.
    target: Option<String>,
}

/// Reads the child's frames and writes the draws. `Ok(None)`: it said
/// nothing at all (it could not start).
#[allow(clippy::too_many_arguments)]
fn consume(
    out: &mut impl BufRead,
    args: &SampleArgs,
    options: &output::Options,
    spec: &Sampler,
    fs: &crate::runner::FileSampler,
    checked: &laplace_sampler_syntax::lapis::check::Checked,
    run: crate::sample::Run,
    chains: u64,
    seed: u64,
    names: Names<'_>,
    mut stan: Constrain,
) -> anyhow::Result<Option<output::Run>> {
    let stem = names.stem;
    let suffixes: Vec<String> = (1..=chains).map(|c| c.to_string()).collect();
    let hess = checked.uses_hessian;
    let mut writers: Vec<ChainSink> = vec![];
    let mut step_sizes = vec![f64::NAN; chains as usize];
    let mut started = false;
    let mut adapted_seen = false;
    let mut dim = 0;
    let mut single = false;
    // Where the parameters start in a row of draws.
    let mut first = 5;
    loop {
        let Some(frame) = read_frame(out)? else {
            if !started {
                return Ok(None);
            }
            anyhow::bail!("the JAX backend stopped in the middle of the run (see above)");
        };
        started = true;
        match frame {
            Frame::Hello(h) => {
                h.check_runtime()?;
                anyhow::ensure!(
                    h.param_names.len() == h.dim,
                    "laplace-jax sent {} names for {} parameters",
                    h.param_names.len(),
                    h.dim
                );
                dim = h.dim;
                first = 5 + h.stats.len();
                let target_columns;
                let columns = match &stan {
                    Constrain::No => &h.param_names,
                    Constrain::Stan(s) => {
                        anyhow::ensure!(
                            h.dim == s.model.param_unc_num(),
                            "laplace-jax sees {} parameters, the Stan model {}",
                            h.dim,
                            s.model.param_unc_num()
                        );
                        &s.names
                    }
                    Constrain::Target(l, _) => {
                        anyhow::ensure!(
                            h.dim == l.dim(),
                            "laplace-jax sees {} parameters, the target {}",
                            h.dim,
                            l.dim()
                        );
                        target_columns = l.columns();
                        &target_columns
                    }
                };
                single = h.precision == "float32";
                // The Rust kernel's own view: its name, version and source
                // for the provenance lines, and the --set values checked.
                let k = InterpretedKernel::new(fs.file.clone(), h.dim, &fs.sets)?;
                std::fs::create_dir_all(&args.output_dir)?;
                for (i, suffix) in suffixes.iter().enumerate() {
                    let header = Header {
                        model: names.model.to_string(),
                        chain_id: i as u64 + 1,
                        seed,
                        warmup: run.warmup,
                        draws: run.draws,
                        thin: run.thin,
                        sampler: if laplace::package::is_lapis_spec(&args.sampler) {
                            spec.name()
                        } else {
                            args.sampler.clone()
                        },
                        settings: spec.settings_text(),
                        kernels: vec![KernelLine {
                            label: "rest".to_string(),
                            name: k.name().to_string(),
                            // A built-in's twin is part of this release.
                            version: if names.builtin {
                                crate::VERSION.to_string()
                            } else {
                                k.version()
                            },
                            source: k.source().into_owned(),
                        }],
                        dense_metric: checked.metric_dense,
                        hessian: None,
                        init: vec![],
                        backend: Some(format!(
                            "jax (jax {}, laplace-jax {}, {}, {})",
                            h.jax_version, h.runtime_version, h.device, h.precision
                        )),
                        target: names.target.clone(),
                        variables: None,
                        lp: names.lp.clone(),
                    };
                    let mut block_cols = if hess {
                        vec!["n_hess__".to_string()]
                    } else {
                        vec![]
                    };
                    block_cols.extend(stat_columns(&h.stats));
                    writers.push(ChainSink::create(
                        options,
                        &args.output_dir,
                        stem,
                        suffix,
                        header,
                        &block_cols,
                        columns,
                    )?);
                }
                eprintln!(
                    "JAX backend: {chains} chains of `{}` on {} (jax {})",
                    checked.kernel.name, h.device, h.jax_version
                );
            }
            Frame::Adapted(a) => {
                adapted_seen = true;
                for (c, w) in writers.iter_mut().enumerate() {
                    let mut t = tuning_of(&a, c)?;
                    if single {
                        t.step_size = t.step_size.map(shortest_f32);
                        match &mut t.inv_metric {
                            Some(InvMetric::Diag(v)) => {
                                v.iter_mut().for_each(|x| *x = shortest_f32(*x))
                            }
                            Some(InvMetric::Dense(m)) => {
                                m.iter_mut().for_each(|x| *x = shortest_f32(*x))
                            }
                            None => {}
                        }
                    }
                    step_sizes[c] = t.step_size.unwrap_or(f64::NAN);
                    if spec.adapts() && run.warmup > 0 {
                        w.tuning(t)?;
                    }
                    // E6, as the CPU backend writes it.
                    if let (Some(ls), true) = (&a.trajectory_length, run.warmup > 0) {
                        let l = if single { shortest_f32(ls[c]) } else { ls[c] };
                        w.note(format!(
                            "laplace_trajectory_length = {l:?} ({})",
                            checked.kernel.name
                        ))?;
                    }
                }
            }
            Frame::Draws {
                chains: n,
                rows,
                cols,
                mut values,
            } => {
                if single {
                    values.iter_mut().for_each(|x| *x = shortest_f32(*x));
                }
                anyhow::ensure!(
                    adapted_seen && n == writers.len(),
                    "laplace-jax sent draws out of order"
                );
                // lp, accept, three counts, the stat() values, then the
                // parameters.
                anyhow::ensure!(
                    cols == first + dim,
                    "laplace-jax sent {cols} columns for {dim} parameters (laplace-jax and \
                     laplace-sample are different versions?)"
                );
                let nan = num(f64::NAN);
                let count = |x: f64| (x as u64).to_string();
                for (c, w) in writers.iter_mut().enumerate() {
                    for r in 0..rows {
                        let row = &values[(c * rows + r) * cols..(c * rows + r + 1) * cols];
                        let mut sampler = vec![
                            num(row[0]),
                            num(row[1]),
                            num(step_sizes[c]),
                            nan.clone(),
                            nan.clone(),
                            nan.clone(),
                            nan.clone(),
                            count(row[2]),
                            count(row[3]),
                        ];
                        if hess {
                            sampler.push(count(row[4]));
                        }
                        sampler.extend(row[5..first].iter().map(|&x| num(x)));
                        match &mut stan {
                            Constrain::No => w.row(&sampler, &row[first..])?,
                            Constrain::Target(l, out) => {
                                l.constrain(&row[first..], out);
                                w.row(&sampler, out)?;
                            }
                            Constrain::Stan(s) => {
                                s.model.param_constrain(
                                    &row[first..],
                                    true,
                                    true,
                                    &mut s.out,
                                    Some(&mut s.rngs[c]),
                                )?;
                                w.row(&sampler, &s.out)?;
                            }
                        }
                    }
                }
            }
            Frame::Error(m) => anyhow::bail!("{m}"),
            // A CSV row carries the iterations up to it, as on the CPU
            // backend: the ones after the last saved row are not written.
            Frame::Done(_) => break,
        }
    }
    let chains = writers
        .into_iter()
        .map(ChainSink::finish)
        .collect::<Result<Vec<Chain>, _>>()?;
    Ok(Some(output::Run::finish(
        options,
        &args.output_dir,
        stem,
        &suffixes,
        chains,
        None,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_older_runtime_is_refused() {
        let hello = |v: &str| Hello {
            dim: 1,
            param_names: vec!["a".into()],
            stats: vec![],
            jax_version: "0.1".into(),
            runtime_version: v.into(),
            device: "cpu".into(),
            precision: "float64".into(),
        };
        assert!(hello(crate::VERSION).check_runtime().is_ok());
        let e = hello("0.7.0").check_runtime().unwrap_err().to_string();
        assert!(
            e.contains("laplace-jax 0.7.0 is older") && e.contains("pip install"),
            "{e}"
        );
    }

    /// The files used longest ago go first, down to half the limit.
    #[test]
    fn compiled_programs_are_pruned_by_last_use() {
        let root = std::env::temp_dir().join(format!("laplace-prune-{}", std::process::id()));
        let dir = compiled_dir(&root).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&dir).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700);
        }
        let now = std::time::SystemTime::now();
        for (name, age) in [("old", 300), ("mid", 200), ("new", 100)] {
            let f = std::fs::File::create(dir.join(name)).unwrap();
            f.set_len(100).unwrap();
            let t = now - std::time::Duration::from_secs(age);
            f.set_times(std::fs::FileTimes::new().set_accessed(t).set_modified(t))
                .unwrap();
        }
        let left = || {
            let mut v: Vec<_> = std::fs::read_dir(&dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            v.sort();
            v
        };
        prune(&dir, 300);
        assert_eq!(left(), ["mid", "new", "old"]);
        prune(&dir, 250);
        assert_eq!(left(), ["new"]);
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn frame(kind: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![kind];
        v.extend((payload.len() as u64).to_le_bytes());
        v.extend(payload);
        v
    }

    /// The frames `laplace_jax.cli` writes, read back.
    #[test]
    fn frames_round_trip() {
        let mut bytes = frame(b'H', br#"{"dim": 2, "param_names": ["a", "b"], "jax_version": "0.1", "runtime_version": "0.4.0", "device": "cpu", "precision": "float64"}"#);
        let mut d = vec![];
        for x in [1u32, 2, 3] {
            d.extend(x.to_le_bytes());
        }
        for x in [1.0f64, 0.5, -2.0, 3.0, 0.25, f64::NAN] {
            d.extend(x.to_le_bytes());
        }
        bytes.extend(frame(b'D', &d));
        bytes.extend(frame(b'E', br#"{"message": "chain 1: no"}"#));
        bytes.extend(frame(b'Z', br#"{"unsaved": [3.0, 1.0, 0.0]}"#));
        // An older runtime's done frame was empty.
        bytes.extend(frame(b'Z', b""));
        let mut r = &bytes[..];
        assert!(matches!(read_frame(&mut r).unwrap(), Some(Frame::Hello(h)) if h.dim == 2));
        match read_frame(&mut r).unwrap() {
            Some(Frame::Draws {
                chains: 1,
                rows: 2,
                cols: 3,
                values,
            }) => {
                assert_eq!(&values[..5], &[1.0, 0.5, -2.0, 3.0, 0.25]);
                assert!(values[5].is_nan());
            }
            _ => panic!("draws"),
        }
        assert!(matches!(read_frame(&mut r).unwrap(), Some(Frame::Error(m)) if m == "chain 1: no"));
        assert!(matches!(
            read_frame(&mut r).unwrap(),
            Some(Frame::Done([3, 1, 0]))
        ));
        assert!(matches!(
            read_frame(&mut r).unwrap(),
            Some(Frame::Done([0, 0, 0]))
        ));
        assert!(read_frame(&mut r).unwrap().is_none());
        // A draws frame that does not add up is refused.
        let bad = frame(b'D', &[1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]);
        assert!(read_frame(&mut &bad[..]).is_err());
    }

    /// The built-in twins are marked, so they run on JAX.
    #[test]
    fn the_builtin_twins_are_marked() {
        // Both tolerate float32 (mala since JAX step 8, measured).
        for (name, marker) in [("rwm", "jax(float32)"), ("mala", "jax(float32)")] {
            let src = BUILTIN_KERNELS.iter().find(|(n, _)| *n == name).unwrap().1;
            assert!(
                src.contains(&format!("kernel {name} : {marker} {{")),
                "{name}"
            );
        }
        assert_eq!(BUILTIN_KERNELS.len(), 2);
    }
}
