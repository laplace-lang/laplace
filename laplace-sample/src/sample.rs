//! `laplace-sample sample`: load a model, run chains in parallel, write one
//! CSV per chain.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bridgestan::{Model, StanLibrary};

use crate::csv::{
    adaptation_lines, block_columns, block_values, composite_values, sampler_values,
    single_block_values, Header, Writer,
};
use crate::lapsampler::SamplerRuntime;
use crate::model;
use crate::runner::{chain_rng, gq_seed, run_chain, Init, Sampler};
use crate::target::{BridgeStanTarget, Target};

/// Everything `laplace-sample sample` was asked to do.
#[derive(Clone, Debug)]
pub struct SampleArgs {
    pub model: PathBuf,
    pub data: Option<PathBuf>,
    pub sampler: String,
    /// `None`: `init { optimize(starts = N) }`'s N, else 4.
    pub chains: Option<u64>,
    pub parallel_chains: Option<u64>,
    /// `None`: the .lapsampler's value, else 1000.
    pub warmup: Option<u64>,
    /// `None`: the .lapsampler's value, else 1000.
    pub draws: Option<u64>,
    /// Keep every `thin`-th draw. `None`: the .lapsampler's, else 1.
    pub thin: Option<u64>,
    pub seed: Option<u64>,
    /// Empty: radius 2. One value: a radius (number) or a JSON file for every
    /// chain. `chains` values: one JSON file per chain.
    pub init: Vec<String>,
    pub set: Vec<String>,
    pub output_dir: PathBuf,
    /// `--hessian`: how the model's Hessian is computed (E2). `None`: the
    /// `.lapsampler`'s `hessian = ...;`, else finite differences (Q29).
    pub hessian: Option<model::HessianMode>,
}

/// Where each chain's inits come from.
#[derive(Clone, Debug)]
enum InitSpec {
    Radius(f64),
    Files(Vec<PathBuf>),
}

fn parse_init(init: &[String], chains: u64) -> anyhow::Result<InitSpec> {
    match init {
        [] => Ok(InitSpec::Radius(2.0)),
        [one] => match one.parse::<f64>() {
            Ok(r) => {
                anyhow::ensure!(
                    r.is_finite() && r >= 0.0,
                    "--init radius must be >= 0, got {one}"
                );
                Ok(InitSpec::Radius(r))
            }
            Err(_) => Ok(InitSpec::Files(vec![PathBuf::from(one); chains as usize])),
        },
        many => {
            anyhow::ensure!(
                many.len() as u64 == chains,
                "--init was given {} times; give it once (for every chain) or once per chain ({chains})",
                many.len()
            );
            Ok(InitSpec::Files(many.iter().map(PathBuf::from).collect()))
        }
    }
}

fn names(s: &str) -> Vec<String> {
    if s.is_empty() {
        vec![]
    } else {
        s.split(',').map(str::to_owned).collect()
    }
}

/// Run lengths after the CLI overrides the `.lapsampler` defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Run {
    pub warmup: u64,
    pub draws: u64,
    pub thin: u64,
}

pub const DEFAULT_WARMUP: u64 = 1000;
pub const DEFAULT_DRAWS: u64 = 1000;

/// CLI value, else the sampler file's, else the default.
pub fn resolve_run(args: &SampleArgs, spec: &Sampler) -> anyhow::Result<Run> {
    let (fw, fd, ft) = spec.file_run();
    let run = Run {
        warmup: args.warmup.or(fw).unwrap_or(DEFAULT_WARMUP),
        draws: args.draws.or(fd).unwrap_or(DEFAULT_DRAWS),
        thin: args.thin.or(ft).unwrap_or(1),
    };
    anyhow::ensure!(run.draws >= 1, "draws must be at least 1");
    anyhow::ensure!(run.thin >= 1, "thin must be at least 1");
    Ok(run)
}

pub const DEFAULT_CHAINS: u64 = 4;

/// The number of chains: `--chains`, else `optimize(starts = N)`, else 4.
/// With both, they must agree (E5: one chain per start).
pub fn resolve_chains(
    cli: Option<u64>,
    optimize: Option<&crate::optimize::OptimizeSettings>,
) -> anyhow::Result<u64> {
    let starts = optimize.and_then(|o| o.starts);
    let n = match (cli, starts) {
        (Some(c), Some(s)) if c != s => anyhow::bail!(
            "--chains {c} disagrees with the sampler's `optimize(starts = {s})`: each chain \
             starts at its own optimum, so the two must match; drop --chains or change starts"
        ),
        (c, s) => c.or(s).unwrap_or(DEFAULT_CHAINS),
    };
    anyhow::ensure!(n >= 1, "--chains must be at least 1");
    Ok(n)
}

/// Run the sampler; returns the CSV paths, in chain order.
pub fn sample(args: &SampleArgs) -> anyhow::Result<Vec<PathBuf>> {
    let spec = Sampler::from_arg(&args.sampler, &args.set)?;
    let optimize = spec.optimize();
    let chains = resolve_chains(args.chains, optimize.as_ref())?;
    let args = &SampleArgs {
        chains: Some(chains),
        ..args.clone()
    };
    let run = resolve_run(args, &spec)?;
    let init = parse_init(&args.init, chains)?;
    let seed = args.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    if let Some(d) = &args.data {
        anyhow::ensure!(d.is_file(), "--data {} does not exist", d.display());
    }

    let stan = model::stan_file_for(&args.model)?;
    let hessian = spec.resolve_hessian(args.hessian)?;
    let prepared = model::prepare_for(&stan, hessian)?;
    // The chains see the resolved mode.
    let args = &SampleArgs {
        hessian: Some(hessian),
        ..args.clone()
    };
    if prepared.cache_hit {
        eprintln!("Using cached model build {}", prepared.library.display());
    }
    let lib = Arc::new(bridgestan::open_library(&prepared.library)?);
    std::fs::create_dir_all(&args.output_dir)?;

    let parallel = args.parallel_chains.unwrap_or(chains).clamp(1, chains) as usize;
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<anyhow::Result<PathBuf>>>> =
        Mutex::new((0..chains).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..parallel {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i as u64 >= chains {
                    break;
                }
                let r = run_one_chain(
                    args,
                    &spec,
                    optimize.as_ref(),
                    run,
                    &init,
                    seed,
                    i as u64 + 1,
                    &lib,
                    &prepared.stem,
                );
                results.lock().unwrap()[i] = Some(r);
            });
        }
    });
    let mut paths = vec![];
    for (i, r) in results.into_inner().unwrap().into_iter().enumerate() {
        match r.expect("every chain ran") {
            Ok(p) => paths.push(p),
            Err(e) => {
                let e = anyhow::anyhow!(model_paths(&format!("{e:#}"), &stan));
                return Err(e.context(format!("chain {}", i + 1)));
            }
        }
    }
    if optimize.is_some() {
        eprintln!("{}", crate::optimize::ENSEMBLE_NOTE);
    }
    Ok(paths)
}

/// A Stan exception names the copy of the model compiled in the cache
/// (`(in '<cache>/.build-<key>/m.stan', line 12, ...)`), which is gone by
/// the time anyone reads the message: name the user's `stan` file instead.
fn model_paths(msg: &str, stan: &std::path::Path) -> String {
    let Some(name) = stan.file_name() else {
        return msg.to_string();
    };
    let mut out = String::new();
    let mut rest = msg;
    while let Some(i) = rest.find("(in '") {
        let start = i + "(in '".len();
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let Some(end) = rest.find('\'') else { break };
        let quoted = std::path::Path::new(&rest[..end]);
        if quoted.file_name() == Some(name) && quoted != stan {
            out.push_str(&stan.display().to_string());
        } else {
            out.push_str(&rest[..end]);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

fn data_arg(data: &Option<PathBuf>) -> anyhow::Result<Option<CString>> {
    data.as_ref()
        .map(|p| Ok(CString::new(p.to_string_lossy().as_bytes())?))
        .transpose()
}

/// The model's parameters, from BridgeStan's unconstrained names.
pub fn model_params(model: &Model<Arc<StanLibrary>>) -> anyhow::Result<Vec<crate::blocks::Param>> {
    crate::blocks::parameters(&names(model.param_unc_names()))
}

#[allow(clippy::too_many_arguments)]
fn run_one_chain(
    args: &SampleArgs,
    spec: &Sampler,
    optimize: Option<&crate::optimize::OptimizeSettings>,
    run: Run,
    init: &InitSpec,
    seed: u64,
    chain_id: u64,
    lib: &Arc<StanLibrary>,
    stem: &str,
) -> anyhow::Result<PathBuf> {
    // Transformed-data RNG: the run's seed, the same for every chain (as in
    // CmdStan), so every chain sees the same data.
    let model = Model::new(lib.clone(), data_arg(&args.data)?, seed as u32)?;
    let init = match init {
        InitSpec::Radius(r) => Init::Radius(*r),
        InitSpec::Files(files) => {
            let path = &files[chain_id as usize - 1];
            let json = std::fs::read_to_string(path)
                .map_err(|e| anyhow::anyhow!("--init {}: {e}", path.display()))?;
            let mut q = vec![0.0; model.param_unc_num()];
            model
                .param_unconstrain_json(CString::new(json)?, &mut q)
                .map_err(|e| anyhow::anyhow!("--init {}: {e}", path.display()))?;
            Init::Point(q)
        }
    };
    let param_names = names(model.param_names(true, true));
    let params = model_params(&model)?;
    let model_name = model.name()?.to_string();
    let mut gq_rng = bridgestan::Rng::new(lib.clone(), gq_seed(seed, chain_id))?;
    let target = Arc::new(BridgeStanTarget { model });
    let dyn_target: Arc<dyn Target> = target.clone();
    // E5: the start, then L-BFGS to a mode; the chain starts there. The
    // start's random numbers come first in the chain's stream, exactly as a
    // random init's; the optimizer draws none.
    let mut rng = chain_rng(seed, chain_id);
    let (init, init_lines, optimum) = match optimize {
        Some(o) => {
            let opt = crate::optimize::optimize(target.as_ref(), &init, o, &mut rng)?;
            let lines = crate::optimize::header_lines(o, &opt);
            (Init::Point(opt.q.clone()), lines, Some(opt.q))
        }
        None => (init, vec![], None),
    };
    let built = spec.build_chain(dyn_target, &params, run.warmup, run.draws)?;
    let mut kernel = built.kernel;
    // B1: `metric = hessian`, the dense metric -H^-1 at the optimum.
    let mut init_lines = init_lines;
    if let (Some(o), Some(q)) = (optimize, &optimum) {
        if let Some(kind) = o.metric {
            let (lines, warnings) =
                crate::optimize::apply_init_metric(target.as_ref(), q, kind, kernel.as_mut())?;
            for w in warnings {
                eprintln!("warning: chain {chain_id}: {w}");
            }
            init_lines.extend(lines);
        }
    }
    // Columns (Phase 3.6): a kernel on the whole model, or a single block
    // covering it, writes the standard columns; several blocks add
    // per-block columns and leave the standard ones NaN where one value
    // cannot describe several kernels.
    let n_coords = target.dim();
    let layout = match built.blocks.len() {
        0 => Layout::Whole,
        1 if built.block_dims.first() == Some(&n_coords) => Layout::SingleBlock,
        _ => Layout::Blocks(built.blocks.clone()),
    };

    let hess = spec.uses_hessian();
    let header = Header {
        model: model_name,
        chain_id,
        seed,
        warmup: run.warmup,
        draws: run.draws,
        thin: run.thin,
        sampler: spec.name(),
        settings: spec.settings_text(),
        kernels: built.lines,
        dense_metric: spec.dense_metric(),
        hessian: hess.then_some(args.hessian.unwrap_or(model::HessianMode::FiniteDiff)),
        init: init_lines,
    };
    let path = args.output_dir.join(format!("{stem}-{chain_id}.csv"));
    let file = std::io::BufWriter::new(std::fs::File::create(&path)?);
    // E2: `n_hess__` right after the standard columns, only for a sampler
    // that can evaluate a Hessian (every other CSV keeps its columns).
    let mut block_cols = if hess {
        vec!["n_hess__".to_string()]
    } else {
        vec![]
    };
    if let Layout::Blocks(labels) = &layout {
        block_cols.extend(block_columns(labels));
    }
    let w = std::cell::RefCell::new(Writer::with_block_columns(
        file,
        &header,
        &block_cols,
        &param_names,
    )?);
    let mut out = vec![0.0; param_names.len()];
    let adapted = spec.adapts();
    // Wall-clock timing goes to stderr only: the CSV must stay
    // byte-identical across runs.
    let started = std::time::Instant::now();
    let warmup_done = std::cell::Cell::new(None);
    let mut i = 0u64;
    let mut since = (0, 0, 0);
    let summary = run_chain(
        target.as_ref(),
        kernel.as_mut(),
        &init,
        run.warmup,
        run.draws,
        &mut rng,
        |k| {
            warmup_done.set(Some(std::time::Instant::now()));
            // CmdStan's adaptation block: the whole-model kernel's tuning,
            // or the single block's.
            let t = match &layout {
                Layout::Whole if adapted => Some(k.tuning()),
                Layout::SingleBlock => k
                    .tunings()
                    .into_iter()
                    .next()
                    .map(|(_, t)| t)
                    .filter(|t| t.step_size.is_some() || t.inv_metric.is_some()),
                _ => None,
            };
            if let (Some(t), true) = (t, run.warmup > 0) {
                w.borrow_mut().comment_lines(&adaptation_lines(&t))?;
            }
            // E6: an adapted trajectory length, one line per kernel that has
            // one (none: nothing written).
            let lengths: Vec<String> = k
                .lengths()
                .into_iter()
                .map(|(path, l)| format!("# laplace_trajectory_length = {l:?} ({path})"))
                .collect();
            if !lengths.is_empty() && run.warmup > 0 {
                w.borrow_mut().comment_lines(&lengths)?;
            }
            Ok(())
        },
        |state, info, tuning| {
            let keep = i.is_multiple_of(run.thin);
            i += 1;
            if let Some(info) = saved_row_cost(&mut since, info, keep) {
                let info = &info;
                target
                    .model
                    .param_constrain(&state.q, true, true, &mut out, Some(&mut gq_rng))?;
                let mut cols = match &layout {
                    Layout::Whole => sampler_values(state.lp, info, tuning),
                    Layout::SingleBlock => single_block_values(state.lp, info),
                    Layout::Blocks(_) => composite_values(state.lp, info),
                };
                if hess {
                    cols.push(info.n_hess.to_string());
                }
                if let Layout::Blocks(labels) = &layout {
                    cols.extend(block_values(info, labels));
                }
                w.borrow_mut().row(&cols, &out)?;
            }
            Ok(())
        },
    )?;
    w.into_inner().finish()?;
    let sampling = warmup_done.get().map_or(0.0, |t| t.elapsed().as_secs_f64());
    let warmup_secs = started.elapsed().as_secs_f64() - sampling;
    // Density-only evaluations (rwm, propose()/move()) are listed apart:
    // they skip the reverse sweep, so they cost less than a gradient.
    let logps = if summary.warmup_logps + summary.draw_logps > 0 {
        format!(
            " and {} + {} density-only",
            summary.warmup_logps, summary.draw_logps
        )
    } else {
        String::new()
    };
    let logps = if hess {
        format!(
            "{logps}, {} + {} Hessian",
            summary.warmup_hess, summary.draw_hess
        )
    } else {
        logps
    };
    eprintln!(
        "chain {chain_id}: {} warmup + {} draws, {} + {} gradient evaluations{logps}; \
         {warmup_secs:.2} s warmup, {sampling:.2} s sampling",
        run.warmup, run.draws, summary.warmup_grads, summary.draw_grads,
    );
    Ok(path)
}

/// For messages: a path relative to the current directory when possible.
pub fn display(p: &Path) -> String {
    std::env::current_dir()
        .ok()
        .and_then(|cwd| p.strip_prefix(cwd).ok().map(Path::to_path_buf))
        .unwrap_or_else(|| p.to_path_buf())
        .display()
        .to_string()
}

/// `laplace sampler check <file> [--model m --data d]`: a summary on
/// success; every error (each `file:line:col`) on failure.
pub fn check_sampler(
    file: &Path,
    model_path: Option<&Path>,
    data: Option<&Path>,
) -> anyhow::Result<String> {
    let f = crate::lapsampler::SamplerFile::load(file).map_err(crate::lapsampler::errors)?;
    let mut out = format!(
        "ok: {} ({} kernel line(s); kernels resolve, settings and adapt() contracts check)",
        f.path,
        f.ast.lines.len()
    );
    match model_path {
        None => {
            out +=
                "\nblocks not checked against a model: pass --model (and --data) to check coverage"
        }
        Some(m) => {
            let stan = model::stan_file_for(m)?;
            let prepared = model::prepare(&stan)?;
            let lib = Arc::new(bridgestan::open_library(&prepared.library)?);
            let data = data.map(Path::to_path_buf);
            let model = Model::new(lib, data_arg(&data)?, 1)?;
            let params = model_params(&model)?;
            let blocks = f.blocks(&params).map_err(crate::lapsampler::errors)?;
            for b in blocks {
                out += &format!(
                    "\n  block {}: {} ({} unconstrained coordinate(s))",
                    b.label,
                    b.params.join(", "),
                    b.dim()
                );
            }
            out += &format!(
                "\nevery parameter of {} is in exactly one block",
                stan.display()
            );
        }
    }
    Ok(out)
}

/// Which sampler columns a run writes (Phase 3.6).
enum Layout {
    /// A kernel on the whole model (Level 1): the standard columns.
    Whole,
    /// One block covering the whole model: its statistics, unsuffixed.
    SingleBlock,
    /// Several blocks: per-block columns for these labels.
    Blocks(Vec<String>),
}

/// The statistics a saved row reports, or `None` for an iteration thinning
/// drops. The cost columns count every iteration since the previous saved
/// row, so summing `n_grad__` / `n_logp__` over the file gives the sampling
/// cost whatever `thin` is (up to the last saved draw); every other column
/// describes the saved iteration itself, as in CmdStan.
fn saved_row_cost(
    since: &mut (u64, u64, u64),
    info: &crate::kernel::StepInfo,
    keep: bool,
) -> Option<crate::kernel::StepInfo> {
    since.0 += info.n_grad;
    since.1 += info.n_logp;
    since.2 += info.n_hess;
    if !keep {
        return None;
    }
    let mut row = info.clone();
    (row.n_grad, row.n_logp, row.n_hess) = std::mem::take(since);
    Some(row)
}

#[cfg(test)]
mod cost_tests {
    use super::*;
    use crate::kernel::StepInfo;

    #[test]
    fn exceptions_name_the_users_model_file() {
        let stan = std::path::Path::new("models/ex5.stan");
        let msg = "the model threw: Exception: add: a (200, 8) and b (8, 8) must match in size \
                   (in '/home/u/.laplace/cache/bridgestan/.build-ab12-7/ex5.stan', line 198, column 4 to column 44) \
                   (in '/elsewhere/other.stan', line 3, column 1 to column 2)";
        assert_eq!(
            model_paths(msg, stan),
            "the model threw: Exception: add: a (200, 8) and b (8, 8) must match in size \
             (in 'models/ex5.stan', line 198, column 4 to column 44) \
             (in '/elsewhere/other.stan', line 3, column 1 to column 2)"
        );
        assert_eq!(model_paths("no location", stan), "no location");
    }

    #[test]
    fn thinned_rows_carry_the_cost_of_the_iterations_dropped_before_them() {
        let mut since = (0, 0, 0);
        let mut rows = vec![];
        for i in 0..10u64 {
            let info = StepInfo {
                n_grad: i,
                n_logp: 1,
                accept_prob: Some(i as f64),
                ..Default::default()
            };
            if let Some(r) = saved_row_cost(&mut since, &info, i % 4 == 0) {
                rows.push((r.n_grad, r.n_logp, r.accept_prob));
            }
        }
        // Saved: 0, 4, 8. Costs: {0}, {1..4}, {5..8}; 9 comes after the last.
        assert_eq!(
            rows,
            vec![
                (0, 1, Some(0.0)),
                (1 + 2 + 3 + 4, 4, Some(4.0)),
                (5 + 6 + 7 + 8, 4, Some(8.0))
            ]
        );
        assert_eq!(since, (9, 1, 0), "the tail after the last saved draw");
    }
}
