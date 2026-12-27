//! Extensions C2: population mode (`docs/sampler/population-design.md`).
//!
//! `--chains K` runs K independent populations of N members each. Members
//! of one population update a population block in two halves (E8): every
//! member of half A reads half B's current positions (`others`, frozen for
//! the update), then half B reads A's new ones. Ordinary blocks update every
//! member on its own position, with no barrier between them.
//!
//! **Threads.** A fixed pool of T workers (`--parallel-chains`, else the
//! available cores, at most K × N). Members are assigned to workers
//! round-robin over their global index before the first iteration and never
//! move: kernels are `!Send`. Each worker owns one BridgeStan model, shared
//! by its members, whose evaluations are pure.
//!
//! **Determinism** (design §4.2). Every member has its own random stream
//! (and its own generated-quantities RNG). A member reads only state fixed
//! at the barrier that starts its step: the other half's positions, the
//! shared tuning and the archive. Only one thread, the coordinator, writes
//! shared tuning and archives, always in member order. Nothing in a CSV
//! mentions T, workers or time. So the CSVs are byte-identical for every T.
//!
//! **Errors.** Every worker passes through the same barriers in the same
//! order (the schedule depends only on the sampler). A worker that fails
//! records the error and skips its work until the next barrier, after which
//! every worker sees the failure and stops.

use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use bridgestan::{Model, StanLibrary};
use nalgebra::{DMatrix, DVector};
use rand::RngExt;
use rand_distr::StandardNormal;

use crate::adapt::{SharedAdapter, TuningOp};
use crate::blocks::Block;
use crate::combinators::{fold, Seq};
use crate::csv::Header;
use crate::kernel::ChainRng;
use crate::kernel::{Kernel, Node, StepInfo};
use crate::lapis::natives::PopulationContext;
use crate::lapis::types::Value;
use crate::lapsampler::{
    ArchiveSize, PopulationAdapt, PopulationSettings, SamplerFile, SamplerRuntime,
};
use crate::model;
use crate::runner::{chain_rng, gq_seed, initial_state, Init, Sampler};
use crate::sample::{model_params, ChainOutput, InitSpec, Layout, Run, SampleArgs};
use crate::state::{ChainState, Evaluator};
use crate::suite::Cost;
use crate::target::{BridgeStanTarget, Target};

/// The kernel stream of member `j` (1-based) of population `k` (1-based):
/// above 2^63, so no ordinary chain id (1..K) can equal it, and ordinary runs
/// keep their streams bit for bit.
pub fn member_stream(k: u64, j: u64) -> u64 {
    (1 << 63) | (k << 32) | j
}

/// Population `k`'s own stream (member index 0 is never a member): the
/// shared archive's seed draws from it.
pub fn population_stream(k: u64) -> u64 {
    member_stream(k, 0)
}

/// The worker that runs global member `g` (1-based) in a pool of `t`.
pub fn worker_of(g: u64, t: usize) -> usize {
    ((g - 1) % t as u64) as usize
}

/// The pool size: `--parallel-chains`, else the available cores, capped at
/// the number of members (never one thread per member beyond that).
pub fn workers(cli: Option<u64>, members: u64) -> usize {
    let t =
        cli.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get() as u64));
    t.clamp(1, members.max(1)) as usize
}

/// A population's shared archive for one block (design §6.2): owned by the
/// coordinator, read by members through `snapshot`.
#[derive(Clone, Debug)]
pub struct Archive {
    pub size: ArchiveSize,
    entries: std::collections::VecDeque<Vec<f64>>,
    /// Seed entries still at the front.
    seed_left: usize,
    rows: usize,
}

impl Archive {
    /// The seed: the members' initial block positions in member order, then
    /// `initial - N` copies of them (cycling) plus a Gaussian jitter, scaled
    /// per coordinate to the spread of the initial positions (1 where they
    /// all agree), drawn from `rng` in entry order.
    pub fn seed(size: ArchiveSize, starts: &[Vec<f64>], rng: &mut ChainRng) -> Self {
        let n = starts.len();
        let rows = starts.first().map_or(0, Vec::len);
        let sd: Vec<f64> = (0..rows)
            .map(|c| {
                let mean = starts.iter().map(|s| s[c]).sum::<f64>() / n as f64;
                let var = starts.iter().map(|s| (s[c] - mean).powi(2)).sum::<f64>() / n as f64;
                if var > 0.0 {
                    var.sqrt()
                } else {
                    1.0
                }
            })
            .collect();
        let mut entries: std::collections::VecDeque<Vec<f64>> = starts.iter().cloned().collect();
        let total = (size.initial as usize).max(n);
        for i in n..total {
            let base = &starts[i % n];
            let e: Vec<f64> = (0..rows)
                .map(|c| {
                    let z: f64 = rng.sample(StandardNormal);
                    base[c] + sd[c] * z
                })
                .collect();
            entries.push_back(e);
        }
        Archive {
            size,
            entries,
            seed_left: total,
            rows,
        }
    }

    /// Append the members' positions, in member order, dropping the oldest
    /// entries beyond `max` (the seed first).
    pub fn append(&mut self, positions: &[Vec<f64>]) {
        for p in positions {
            self.entries.push_back(p.clone());
            while self.entries.len() > self.size.max as usize {
                self.entries.pop_front();
                self.seed_left = self.seed_left.saturating_sub(1);
            }
        }
    }

    /// End of warmup: drop the remaining seed entries when at least
    /// `initial` visited states remain, so the frozen archive holds only
    /// states the members actually visited.
    pub fn freeze(&mut self) {
        let visited = self.entries.len() - self.seed_left;
        if self.seed_left > 0 && visited as u64 >= self.size.initial {
            self.entries.drain(..self.seed_left);
            self.seed_left = 0;
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// `dim` x entries, oldest first.
    pub fn matrix(&self) -> DMatrix<f64> {
        DMatrix::from_fn(self.rows, self.entries.len(), |r, c| self.entries[c][r])
    }
}

/// A member's published position: written only by its owner, between
/// barriers; read by the other half and the coordinator after one.
#[derive(Clone, Debug, Default)]
struct Slot {
    q: Vec<f64>,
    lp: f64,
}

/// One population line of the sampler.
#[derive(Clone, Debug)]
struct PopLine {
    line: usize,
    indices: Vec<usize>,
    /// Some kernel on the line reads `shared_archive` (and the sampler has
    /// `shared_archive { }`).
    archived: bool,
}

/// One member's warmup steps of an iteration, per `adapt()` node in tree
/// order, each `(q, info)`.
type Records = Vec<Vec<(Vec<f64>, StepInfo)>>;

/// What every worker shares.
struct Shared {
    barrier: Barrier,
    failed: AtomicBool,
    error: Mutex<Option<(u64, anyhow::Error)>>,
    slots: Vec<Mutex<Slot>>,
    /// Per member, per `adapt()` node in tree order: the warmup steps of
    /// this iteration.
    records: Vec<Mutex<Records>>,
    /// Per population: its shared adapters, until the coordinator takes them.
    adapters: Vec<Mutex<Option<Vec<SharedAdapter>>>>,
    /// Per population, per node: the tuning changes of this iteration.
    ops: Vec<Mutex<Vec<Vec<TuningOp>>>>,
    /// Per population, per population line: the archive members read.
    archives: Vec<Mutex<Vec<Arc<Value>>>>,
    /// Per worker: seconds spent at barriers.
    waits: Vec<Mutex<f64>>,
    /// Per population: cost summed over members, as
    /// [`Member::cost`].
    costs: Vec<Mutex<[u64; 6]>>,
    /// Per member, with [`Sink::Memory`]: the kept constrained draws.
    kept: Vec<Mutex<Vec<Vec<f64>>>>,
    /// Per member, with [`Sink::Chains`]: its finished output.
    chains: Vec<Mutex<Option<crate::output::Chain>>>,
    /// The constrained quantity names (with [`Sink::Memory`]).
    names: Mutex<Vec<String>>,
    /// When worker 0 started the first sampling iteration.
    sampling: Mutex<Option<std::time::Instant>>,
}

impl Shared {
    /// Wait at the barrier; `true` if some worker has failed (every worker
    /// sees the same answer here, so all stop at the same barrier).
    fn wait(&self, worker: usize) -> bool {
        let t = std::time::Instant::now();
        self.barrier.wait();
        *self.waits[worker].lock().unwrap() += t.elapsed().as_secs_f64();
        self.failed.load(Ordering::SeqCst)
    }

    fn fail(&self, g: u64, e: anyhow::Error) {
        let mut slot = self.error.lock().unwrap();
        // The lowest member's error, so the message does not depend on
        // scheduling either.
        if slot.as_ref().is_none_or(|(h, _)| g < *h) {
            *slot = Some((g, e));
        }
        self.failed.store(true, Ordering::SeqCst);
    }
}

/// Where members' draws go.
pub(crate) enum Sink {
    /// As `laplace-sample sample` writes them: `<dir>/<stem>-<k>-<j>.csv`,
    /// or kept for one `.npz`.
    Chains {
        options: crate::output::Options,
        dir: PathBuf,
        stem: String,
    },
    /// Constrained parameters and transformed parameters (no generated
    /// quantities), every `thin`-th draw, for `laplace sampler test`.
    Memory,
}

/// A population run's inputs (`laplace-sample sample` and the suite).
pub(crate) struct Inputs<'a> {
    pub spec: &'a Sampler,
    pub file: &'a SamplerFile,
    pub pop: PopulationSettings,
    pub run: Run,
    pub init: &'a InitSpec,
    pub seed: u64,
    pub lib: &'a Arc<StanLibrary>,
    pub data: Option<CString>,
    pub parallel: Option<u64>,
    pub hessian: Option<model::HessianMode>,
    pub populations: u64,
    pub sink: Sink,
    /// No warnings on stderr (the suite reports its own way).
    pub quiet: bool,
}

/// What a run returns.
pub(crate) struct Outcome {
    /// With [`Sink::Chains`]: every member's, in (population, member) order.
    pub chains: Vec<crate::output::Chain>,
    /// With [`Sink::Memory`]: `draws[k][j]` is member j+1 of population
    /// k+1's kept draws, each in `names` order.
    pub draws: Vec<Vec<Vec<Vec<f64>>>>,
    pub names: Vec<String>,
    /// Sampling-phase cost over every member; `secs` is the sampling
    /// phase's wall time times the workers (thread-seconds, barrier waits
    /// included, as the suite sums ordinary chains' seconds).
    pub cost: Cost,
    /// Per population: `[grad warmup, grad draws, logp warmup, logp draws,
    /// hess warmup, hess draws]`.
    pub per_population: Vec<[u64; 6]>,
    pub workers: usize,
    pub wall: f64,
    /// Mean and worst worker's share of wall time spent at barriers.
    pub wait: (f64, f64),
}

/// Everything fixed for the run.
struct Plan<'a> {
    spec: &'a Sampler,
    file: &'a SamplerFile,
    pop: PopulationSettings,
    run: Run,
    init: &'a InitSpec,
    seed: u64,
    lib: &'a Arc<StanLibrary>,
    data: Option<CString>,
    hessian: Option<model::HessianMode>,
    sink: Sink,
    quiet: bool,
    populations: u64,
    workers: usize,
}

impl Plan<'_> {
    fn n(&self) -> u64 {
        self.pop.size
    }
    /// The archive of a `d`-dimensional block, as the run uses it: the
    /// resolved settings with `thin` raised by [`covering_thin`].
    fn archive_size(&self, d: usize) -> ArchiveSize {
        let s = self.pop.archive.expect("archived").resolve(d);
        covering_thin(s, self.n(), self.run.warmup)
    }
    fn members(&self) -> u64 {
        self.populations * self.n()
    }
    /// (population, member) of global member `g`, all 1-based.
    fn split(&self, g: u64) -> (u64, u64) {
        ((g - 1) / self.n() + 1, (g - 1) % self.n() + 1)
    }
    fn global(&self, k: u64, j: u64) -> u64 {
        (k - 1) * self.n() + j
    }
    fn in_a(&self, j: u64) -> bool {
        j <= self.pop.half_a()
    }
    /// Shared adaptation or an archive needs the coordinator at the end of
    /// each warmup iteration.
    fn coordinated(&self, lines: &[PopLine], nodes: usize) -> bool {
        (self.pop.adapt == PopulationAdapt::Shared && nodes > 0) || lines.iter().any(|l| l.archived)
    }
}

/// One member on its worker.
struct Member<'t> {
    g: u64,
    k: u64,
    j: u64,
    seq: Seq,
    ev: Evaluator<'t>,
    state: ChainState,
    rng: ChainRng,
    gq_rng: bridgestan::Rng<Arc<StanLibrary>>,
    output: Output,
    infos: Vec<StepInfo>,
    tuning: crate::kernel::Tuning,
    /// `[grad warmup, grad draws, logp warmup, logp draws, hess warmup,
    /// hess draws]`.
    cost: [u64; 6],
}

/// A member's draws: a chain's output, or only its parameters.
enum Output {
    Chain(Box<ChainOutput>),
    Memory {
        kept: Vec<Vec<f64>>,
        buf: Vec<f64>,
        i: u64,
        thin: u64,
    },
}

impl Output {
    fn end_of_warmup(&mut self, seq: &Seq) -> anyhow::Result<()> {
        match self {
            Output::Chain(c) => c.end_of_warmup(seq),
            Output::Memory { .. } => Ok(()),
        }
    }

    fn draw(
        &mut self,
        model: &Model<Arc<StanLibrary>>,
        state: &ChainState,
        info: &StepInfo,
        tuning: &crate::kernel::Tuning,
        gq_rng: &mut bridgestan::Rng<Arc<StanLibrary>>,
    ) -> anyhow::Result<()> {
        match self {
            Output::Chain(c) => c.draw(model, state, info, tuning, gq_rng),
            Output::Memory { kept, buf, i, thin } => {
                if i.is_multiple_of(*thin) {
                    model.param_constrain::<&StanLibrary>(&state.q, true, false, buf, None)?;
                    kept.push(buf.clone());
                }
                *i += 1;
                Ok(())
            }
        }
    }
}

/// `laplace-sample sample` for a sampler with `population { }`: K
/// populations of N members, in (population, member) order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample(
    args: &SampleArgs,
    spec: &Sampler,
    file: &SamplerFile,
    pop: PopulationSettings,
    run: Run,
    init: &InitSpec,
    seed: u64,
    data: Option<CString>,
    lib: &Arc<StanLibrary>,
    stem: &str,
    populations: u64,
) -> anyhow::Result<crate::output::Run> {
    if populations < 2 {
        eprintln!(
            "warning: --chains 1 runs one population: nested R-hat compares populations, so it \
             needs --chains 2 or more"
        );
    }
    let n = pop.size;
    let o = run_population(Inputs {
        spec,
        file,
        pop,
        run,
        init,
        seed,
        lib,
        data,
        parallel: args.parallel_chains,
        hessian: args.hessian,
        populations,
        sink: Sink::Chains {
            options: args.output.clone(),
            dir: args.output_dir.clone(),
            stem: stem.to_string(),
        },
        quiet: false,
    })?;
    for (k, c) in o.per_population.iter().enumerate() {
        eprintln!(
            "population {}: {} members, {} warmup + {} draws, {} + {} gradient and {} + {} \
             density-only evaluations",
            k + 1,
            n,
            run.warmup,
            run.draws,
            c[0],
            c[1],
            c[2],
            c[3]
        );
    }
    eprintln!(
        "population: {} x {} members on {} workers, {:.2} s; barrier wait {:.0}% of wall time, \
         worst worker {:.0}%",
        populations,
        n,
        o.workers,
        o.wall,
        100.0 * o.wait.0,
        100.0 * o.wait.1
    );
    eprintln!("{POPULATION_NOTE}");
    eprintln!(
        "note: {} (`laplace sampler test` applies it; cmdlaplacer's \
         laplace_population_summary() reports it per variable)",
        crate::diagnostics::NESTED_RHAT_GUIDANCE
    );
    let suffixes: Vec<String> = (1..=populations)
        .flat_map(|k| (1..=n).map(move |j| format!("{k}-{j}")))
        .collect();
    crate::output::Run::finish(
        &args.output,
        &args.output_dir,
        stem,
        &suffixes,
        o.chains,
        Some(populations as usize),
    )
}

/// Run K populations (see the module docs).
pub(crate) fn run_population(inp: Inputs) -> anyhow::Result<Outcome> {
    if let InitSpec::Files(files) = inp.init {
        anyhow::ensure!(
            files.windows(2).all(|w| w[0] == w[1]),
            "a population run takes one --init (a radius, or one JSON file for every member, \
             jittered by population {{ init_jitter }}); one file per chain does not apply"
        );
    }
    let populations = inp.populations;
    let members = populations * inp.pop.size;
    let plan = Plan {
        spec: inp.spec,
        file: inp.file,
        run: inp.run,
        init: inp.init,
        seed: inp.seed,
        lib: inp.lib,
        data: inp.data,
        hessian: inp.hessian,
        sink: inp.sink,
        quiet: inp.quiet,
        populations,
        workers: workers(inp.parallel, members),
        pop: inp.pop,
    };
    let shared = Shared {
        barrier: Barrier::new(plan.workers),
        failed: AtomicBool::new(false),
        error: Mutex::new(None),
        slots: (0..members).map(|_| Mutex::default()).collect(),
        records: (0..members).map(|_| Mutex::default()).collect(),
        adapters: (0..populations).map(|_| Mutex::new(None)).collect(),
        ops: (0..populations).map(|_| Mutex::default()).collect(),
        archives: (0..populations).map(|_| Mutex::default()).collect(),
        waits: (0..plan.workers).map(|_| Mutex::new(0.0)).collect(),
        costs: (0..populations).map(|_| Mutex::new([0; 6])).collect(),
        kept: (0..members).map(|_| Mutex::default()).collect(),
        chains: (0..members).map(|_| Mutex::default()).collect(),
        names: Mutex::default(),
        sampling: Mutex::new(None),
    };
    let started = std::time::Instant::now();
    std::thread::scope(|s| {
        for w in 0..plan.workers {
            let (plan, shared) = (&plan, &shared);
            crate::runner::spawn_chains(s, move || worker(w, plan, shared));
        }
    });
    if let Some((g, e)) = shared.error.into_inner().unwrap() {
        let (k, j) = plan.split(g);
        return Err(e.context(format!("population {k}, member {j}")));
    }
    let wall = started.elapsed().as_secs_f64();
    let per_population: Vec<[u64; 6]> = shared
        .costs
        .into_iter()
        .map(|c| c.into_inner().unwrap())
        .collect();
    let waits: Vec<f64> = shared
        .waits
        .into_iter()
        .map(|w| w.into_inner().unwrap() / wall.max(1e-12))
        .collect();
    let mean = waits.iter().sum::<f64>() / waits.len() as f64;
    let worst = waits.iter().cloned().fold(0.0, f64::max);
    let sampling_secs = shared
        .sampling
        .into_inner()
        .unwrap()
        .map_or(0.0, |t| t.elapsed().as_secs_f64());
    let mut kept = shared.kept.into_iter().map(|m| m.into_inner().unwrap());
    let draws = (0..populations)
        .map(|_| (0..plan.n()).map(|_| kept.next().unwrap()).collect())
        .collect();
    let cost = Cost {
        grads: per_population.iter().map(|c| c[1]).sum(),
        logps: per_population.iter().map(|c| c[3]).sum(),
        hess: per_population.iter().map(|c| c[5]).sum(),
        secs: sampling_secs * plan.workers as f64,
    };
    let chains = shared
        .chains
        .into_iter()
        .filter_map(|c| c.into_inner().unwrap())
        .collect();
    Ok(Outcome {
        chains,
        draws,
        names: shared.names.into_inner().unwrap(),
        cost,
        per_population,
        workers: plan.workers,
        wall,
        wait: (mean, worst),
    })
}

/// What `sample` prints after a population run (and what cmdlaplacer's
/// note repeats).
pub const POPULATION_NOTE: &str = "note: the members of a population interact, so R-hat and ESS \
across members are not meaningful; compare populations (nested R-hat) instead";

/// The `# laplace_ensemble` value of a population run.
pub const ENSEMBLE_LINE: &str = "laplace_ensemble = population (members of a population \
interact: R-hat across members is not meaningful; compare populations)";

/// One worker: its members, start to finish. A failure is recorded in
/// `shared` at once; the worker then skips its members' work but keeps
/// the barrier schedule, so every worker stops at the same next barrier.
fn worker(w: usize, plan: &Plan, shared: &Shared) {
    let ours: Vec<u64> = (1..=plan.members())
        .filter(|g| worker_of(*g, plan.workers) == w)
        .collect();
    // ---- setup ------------------------------------------------------------
    let setup = (|| -> anyhow::Result<_> {
        let model = Model::new(plan.lib.clone(), plan.data.clone(), plan.seed as u32)?;
        let param_names = crate::sample::names(model.param_names(true, true));
        let params = model_params(&model)?;
        let model_name = model.name()?.to_string();
        let blocks: Vec<Block> = plan
            .file
            .blocks(&params)
            .map_err(crate::lapsampler::errors)?;
        let json_point = match plan.init {
            InitSpec::Files(files) => Some(json_init(&model, &files[0])?),
            InitSpec::Radius(_) => None,
        };
        Ok((model, param_names, params, model_name, blocks, json_point))
    })();
    let (model, param_names, params, model_name, blocks, json_point) = match setup {
        Ok(x) => x,
        Err(e) => {
            shared.fail(ours[0], e);
            shared.wait(w);
            return;
        }
    };
    let target = Arc::new(BridgeStanTarget { model });
    let dyn_target: Arc<dyn Target> = target.clone();
    let mut members: Vec<Member> = vec![];
    let mut lines: Vec<PopLine> = vec![];
    let mut nodes = 0;
    for &g in &ours {
        match new_member(
            plan,
            g,
            &target,
            &dyn_target,
            &params,
            &blocks,
            &json_point,
            &param_names,
            &model_name,
        ) {
            Ok((m, l, n)) => {
                lines = l;
                nodes = n;
                members.push(m);
            }
            Err(e) => {
                shared.fail(g, e);
                shared.wait(w);
                return;
            }
        }
    }
    // Every worker sees the same lines, so all fail here together.
    if plan.pop.archive.is_some() {
        for l in lines.iter().filter(|l| l.archived) {
            if let Err(e) = check_archive(
                &plan.pop,
                &plan.archive_size(l.indices.len()),
                &blocks[l.line].label,
            ) {
                shared.fail(ours[0], e);
                shared.wait(w);
                return;
            }
        }
    }
    for m in members.iter_mut() {
        publish(shared, m);
        if m.j == 1 && plan.pop.adapt == PopulationAdapt::Shared {
            let mut adapters = vec![];
            m.seq.visit(&mut |n| {
                if let Node::Adapt(a) = n {
                    adapters.push(a.shared_adapter(plan.run.warmup));
                }
            });
            *shared.adapters[(m.k - 1) as usize].lock().unwrap() = Some(adapters);
        }
    }
    if w == 0 && !plan.quiet {
        population_warnings(plan, &lines, &blocks);
    }
    if w == 0 && matches!(plan.sink, Sink::Memory) {
        *shared.names.lock().unwrap() = target
            .model
            .param_names(true, false)
            .split(',')
            .map(str::to_owned)
            .collect();
    }
    if shared.wait(w) {
        return;
    }
    // The coordinator: archive seeds and the shared adapters.
    let coordinated = plan.coordinated(&lines, nodes);
    let mut coord = (w == 0).then(|| Coordinator::new(plan, shared, &lines, &blocks));
    if shared.wait(w) {
        return;
    }
    // ---- iterations -------------------------------------------------------
    // `dead`: this worker has failed and only keeps the barrier schedule.
    let mut dead = false;
    let fail = |dead: &mut bool, g: u64, e: anyhow::Error| {
        shared.fail(g, e);
        *dead = true;
    };
    for it in 0..plan.run.warmup + plan.run.draws {
        if it == plan.run.warmup && w == 0 {
            *shared.sampling.lock().unwrap() = Some(std::time::Instant::now());
        }
        if it == plan.run.warmup && !dead {
            for m in members.iter_mut() {
                if let Err(e) = m
                    .seq
                    .end_warmup()
                    .and_then(|_| m.output.end_of_warmup(&m.seq))
                {
                    fail(&mut dead, m.g, e);
                    break;
                }
            }
        }
        for m in members.iter_mut() {
            m.tuning = m.seq.tuning();
            m.infos.clear();
        }
        // Positions changed since the last barrier (an ordinary line ran,
        // or the iteration started without one). The same for every
        // worker: it depends only on the sampler.
        let mut moved = true;
        for li in 0..blocks.len() {
            let Some(pl) = lines.iter().find(|p| p.line == li) else {
                for m in members.iter_mut().filter(|_| !dead) {
                    if let Err(e) = step_line(m, li, None) {
                        fail(&mut dead, m.g, e);
                        break;
                    }
                    publish(shared, m);
                }
                moved = true;
                continue;
            };
            if moved && shared.wait(w) {
                return;
            }
            for half_a in [true, false] {
                if !dead {
                    let mut contexts: Vec<Option<Arc<PopulationContext>>> =
                        vec![None; plan.populations as usize];
                    for m in members.iter_mut().filter(|m| plan.in_a(m.j) == half_a) {
                        // Members of this half read the other half.
                        let ctx = contexts[(m.k - 1) as usize]
                            .get_or_insert_with(|| context(plan, shared, m.k, !half_a, pl))
                            .clone();
                        if let Err(e) = step_line(m, li, Some(ctx)) {
                            fail(&mut dead, m.g, e);
                            break;
                        }
                        publish(shared, m);
                    }
                }
                if shared.wait(w) {
                    return;
                }
            }
            moved = false;
        }
        // ---- the coordinator, at the end of a warmup iteration ------------
        if it < plan.run.warmup && coordinated {
            for m in members.iter_mut() {
                let mut recs = vec![];
                m.seq.visit(&mut |n| {
                    if let Node::Adapt(a) = n {
                        recs.push(a.take_records());
                    }
                });
                *shared.records[(m.g - 1) as usize].lock().unwrap() = recs;
            }
            if shared.wait(w) {
                return;
            }
            if let Some(c) = coord.as_mut() {
                if let Err(e) = c.end_iteration(plan, shared, it) {
                    fail(&mut dead, 0, e);
                }
            }
            if shared.wait(w) {
                return;
            }
            for m in members.iter_mut().filter(|_| !dead) {
                let ops = shared.ops[(m.k - 1) as usize].lock().unwrap().clone();
                let mut n = 0;
                let mut r = Ok(());
                m.seq.visit(&mut |node| {
                    if let Node::Adapt(a) = node {
                        if let (Ok(()), Some(o)) = (&r, ops.get(n)) {
                            r = a.apply(o);
                        }
                        n += 1;
                    }
                });
                if let Err(e) = r {
                    fail(&mut dead, m.g, e);
                    break;
                }
            }
        }
        // ---- the iteration's statistics and rows ----------------------------
        for m in members.iter_mut().filter(|_| !dead) {
            let info = fold(&m.infos);
            let d = usize::from(it >= plan.run.warmup);
            m.cost[d] += info.n_grad;
            m.cost[2 + d] += info.n_logp;
            m.cost[4 + d] += info.n_hess;
            if d == 1 {
                if let Err(e) =
                    m.output
                        .draw(&target.model, &m.state, &info, &m.tuning, &mut m.gq_rng)
                {
                    fail(&mut dead, m.g, e);
                    break;
                }
            }
        }
    }
    if dead {
        return;
    }
    for m in members {
        {
            let mut c = shared.costs[(m.k - 1) as usize].lock().unwrap();
            for (a, b) in c.iter_mut().zip(m.cost) {
                *a += b;
            }
        }
        let g = m.g;
        match m.output {
            Output::Chain(c) => match c.finish() {
                Ok(chain) => *shared.chains[(g - 1) as usize].lock().unwrap() = Some(chain),
                Err(e) => {
                    shared.fail(g, e);
                    return;
                }
            },
            Output::Memory { kept, .. } => *shared.kept[(g - 1) as usize].lock().unwrap() = kept,
        }
    }
}

/// Rough edge 62: a full archive drops its oldest entries, so with a small
/// `thin` it covers only the end of warmup, and a peak the members left
/// early can vanish for good (99.7% of the draws at one of two peaks
/// instead of 70%). The number of entries is known before the run, so
/// `thin` is raised until `max` entries span at least the second half of
/// warmup. The first half may still be dropped: that mixed better on the
/// C4 measurements (Q40). `thin` is never lowered.
pub fn covering_thin(s: ArchiveSize, members: u64, warmup: u64) -> ArchiveSize {
    let half = warmup - warmup / 2;
    let needed = (members * half).div_ceil(s.max.max(1));
    ArchiveSize {
        thin: s.thin.max(needed).max(1),
        ..s
    }
}

/// The resolved archive must hold its seed: at least `initial` entries and
/// at least the population.
pub fn check_archive(pop: &PopulationSettings, s: &ArchiveSize, label: &str) -> anyhow::Result<()> {
    let seed = s.initial.max(pop.size);
    anyhow::ensure!(
        s.max >= seed,
        "block `{label}`: shared_archive max = {} cannot hold its seed of {seed} entries \
         (initial {}, population size {}); raise max or lower initial",
        s.max,
        s.initial,
        pop.size
    );
    Ok(())
}

/// E11 and the archive's size warnings (design §2.2, §6.2): they need the
/// blocks' dimensions, so they come from the run, once.
fn population_warnings(plan: &Plan, lines: &[PopLine], blocks: &[Block]) {
    for l in lines {
        let d = l.indices.len() as u64;
        let label = &blocks[l.line].label;
        if plan.n() < 2 * d {
            eprintln!(
                "warning: population size {} is less than 2 x the dimension of block `{label}` \
                 ({d}): an ensemble move spans at most the members' differences",
                plan.n()
            );
        }
        if !l.archived {
            continue;
        }
        let asked = plan.pop.archive.expect("archived").resolve(d as usize);
        let s = plan.archive_size(d as usize);
        if s.thin > asked.thin {
            eprintln!(
                "note: block `{label}`: the shared archive appends every {} warmup steps instead \
                 of every {}, so that its {} entries cover at least the second half of warmup; \
                 with fewer, a peak visited only early could be forgotten for good",
                s.thin, asked.thin, s.max
            );
        }
        let grown = plan.n() * (plan.run.warmup / s.thin);
        if s.initial.max(plan.n()) + grown > s.max {
            eprintln!(
                "note: block `{label}`: the shared archive keeps the last {} of {} entries \
                 (initial {} + {grown} appended in warmup); earlier warmup states are dropped, \
                 which mixed better than keeping them in tests",
                s.max,
                s.initial.max(plan.n()) + grown,
                s.initial
            );
        }
        if grown < s.initial {
            eprintln!(
                "warning: block `{label}`: warmup appends {grown} entries, fewer than the seed's \
                 {}, so the frozen archive keeps seed entries; lengthen warmup or lower `thin`",
                s.initial
            );
        }
    }
}

/// A JSON init's unconstrained point.
fn json_init(model: &Model<Arc<StanLibrary>>, path: &std::path::Path) -> anyhow::Result<Vec<f64>> {
    let json = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("--init {}: {e}", path.display()))?;
    let mut q = vec![0.0; model.param_unc_num()];
    model
        .param_unconstrain_json(std::ffi::CString::new(json)?, &mut q)
        .map_err(|e| anyhow::anyhow!("--init {}: {e}", path.display()))?;
    Ok(q)
}

fn count_nodes(seq: &mut Seq) -> usize {
    let mut n = 0;
    seq.visit(&mut |node| {
        if let Node::Adapt(_) = node {
            n += 1;
        }
    });
    n
}

/// The population lines of a member's tree, with whether each reads the
/// shared archive.
fn pop_lines(plan: &Plan, blocks: &[Block], seq: &mut Seq) -> Vec<PopLine> {
    let mut out = vec![];
    for (i, item) in seq.items.iter_mut().enumerate() {
        let (mut uses, mut reads) = (false, false);
        item.visit(&mut |n| {
            if let Node::Interpreted(k) = n {
                uses |= k.uses_population();
                reads |= k.reads_shared_archive();
            }
        });
        if uses {
            out.push(PopLine {
                line: i,
                indices: blocks[i].indices.clone(),
                archived: reads && plan.pop.archive.is_some(),
            });
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn new_member<'t>(
    plan: &Plan,
    g: u64,
    target: &'t Arc<BridgeStanTarget>,
    dyn_target: &Arc<dyn Target>,
    params: &[crate::blocks::Param],
    blocks: &[Block],
    json_point: &Option<Vec<f64>>,
    param_names: &[String],
    model_name: &str,
) -> anyhow::Result<(Member<'t>, Vec<PopLine>, usize)> {
    let (k, j) = plan.split(g);
    let stream = member_stream(k, j);
    let mut rng = chain_rng(plan.seed, stream);
    let gq_rng = bridgestan::Rng::new(plan.lib.clone(), gq_seed(plan.seed, stream))?;
    let (mut seq, built) =
        plan.file
            .instantiate_seq(params, dyn_target.clone(), plan.run.warmup, plan.run.draws)?;
    if plan.pop.adapt == PopulationAdapt::Shared {
        seq.visit(&mut |n| {
            if let Node::Adapt(a) = n {
                a.set_shared();
            }
        });
    }
    let lines = pop_lines(plan, blocks, &mut seq);
    let nodes = count_nodes(&mut seq);
    // The start: a radius draws from the member's stream, as an ordinary
    // chain's does; a JSON point is jittered from it (design §9).
    let init = match (plan.init, json_point) {
        (InitSpec::Radius(r), _) => Init::Radius(*r),
        (InitSpec::Files(_), Some(q)) => {
            let jit = plan.pop.init_jitter;
            Init::Point(
                q.iter()
                    .map(|x| x + jit * (2.0 * rng.random::<f64>() - 1.0))
                    .collect(),
            )
        }
        (InitSpec::Files(_), None) => unreachable!("read by the worker"),
    };
    let target_ref: &'t dyn Target = target.as_ref();
    let mut ev = Evaluator::new(target_ref);
    let state = initial_state(&init, &mut ev, &mut rng)?;
    seq.init(&state, &mut ev, &mut rng)?;

    let n_coords = target.dim();
    let layout = match built.labels.len() {
        0 => Layout::Whole,
        1 if built.dims.first() == Some(&n_coords) => Layout::SingleBlock,
        _ => Layout::Blocks(built.labels.clone()),
    };
    let hess = plan.spec.uses_hessian();
    let mut init_lines = header_lines(plan, k, j, &lines, blocks);
    if json_point.is_some() {
        init_lines.push(format!("laplace_init_jitter = {:?}", plan.pop.init_jitter));
    }
    let header = Header {
        model: model_name.to_string(),
        chain_id: g,
        seed: plan.seed,
        warmup: plan.run.warmup,
        draws: plan.run.draws,
        thin: plan.run.thin,
        sampler: plan.spec.name(),
        settings: plan.spec.settings_text(),
        kernels: built.lines,
        dense_metric: plan.spec.dense_metric(),
        hessian: hess.then_some(plan.hessian.unwrap_or(model::HessianMode::FiniteDiff)),
        init: init_lines,
        backend: None,
        target: None,
        variables: None,
        lp: crate::csv::LP_STAN.to_string(),
    };
    let output = match &plan.sink {
        Sink::Chains { options, dir, stem } => Output::Chain(Box::new(ChainOutput::create(
            options,
            dir,
            stem,
            &format!("{k}-{j}"),
            header,
            layout,
            hess,
            plan.spec.adapts(),
            plan.run,
            plan.spec.stat_names(),
            param_names,
        )?)),
        Sink::Memory => Output::Memory {
            kept: vec![],
            buf: vec![0.0; target.model.param_num(true, false)],
            i: 0,
            thin: plan.run.thin.max(1),
        },
    };
    Ok((
        Member {
            g,
            k,
            j,
            seq,
            ev,
            state,
            rng,
            gq_rng,
            output,
            infos: vec![],
            tuning: crate::kernel::Tuning {
                step_size: None,
                inv_metric: None,
            },
            cost: [0; 6],
        },
        lines,
        nodes,
    ))
}

/// The header lines of a member's CSV (design §7.1), without `# `.
fn header_lines(plan: &Plan, k: u64, j: u64, lines: &[PopLine], blocks: &[Block]) -> Vec<String> {
    let mut out = vec![
        format!("laplace_population = {k} (of K = {})", plan.populations),
        format!(
            "laplace_member = {j} (of N = {}; half A = 1..{})",
            plan.n(),
            plan.pop.half_a()
        ),
        format!("laplace_population_adapt = {}", plan.pop.adapt.word()),
    ];
    if plan.pop.archive.is_some() {
        for l in lines.iter().filter(|l| l.archived) {
            let s = plan.archive_size(l.indices.len());
            out.push(format!(
                "laplace_population_shared_archive = initial {}, thin {}, max {} (block {})",
                s.initial, s.thin, s.max, blocks[l.line].label
            ));
        }
    }
    out.push(ENSEMBLE_LINE.to_string());
    out
}

/// Step line `li` of member `m`, reading `ctx` if it is a population line.
fn step_line(m: &mut Member, li: usize, ctx: Option<Arc<PopulationContext>>) -> anyhow::Result<()> {
    let item = &mut m.seq.items[li];
    if ctx.is_some() {
        item.visit(&mut |n| {
            if let Node::Interpreted(k) = n {
                if k.uses_population() {
                    k.set_population(ctx.clone());
                }
            }
        });
    }
    let info = item.step(&mut m.state, &mut m.ev, &mut m.rng)?;
    m.infos.push(info);
    Ok(())
}

fn publish(shared: &Shared, m: &Member) {
    let mut s = shared.slots[(m.g - 1) as usize].lock().unwrap();
    s.q.clone_from(&m.state.q);
    s.lp = m.state.lp;
}

/// The context of population `k`'s half (`half_a`: A, else B) for a
/// population line: the half's current block positions in member order.
fn context(
    plan: &Plan,
    shared: &Shared,
    k: u64,
    half_a: bool,
    pl: &PopLine,
) -> Arc<PopulationContext> {
    let js: Vec<u64> = (1..=plan.n()).filter(|j| plan.in_a(*j) == half_a).collect();
    let d = pl.indices.len();
    let mut others = DMatrix::zeros(d, js.len());
    let mut lps = DVector::zeros(js.len());
    for (c, j) in js.iter().enumerate() {
        let s = shared.slots[(plan.global(k, *j) - 1) as usize]
            .lock()
            .unwrap();
        for (r, i) in pl.indices.iter().enumerate() {
            others[(r, c)] = s.q[*i];
        }
        lps[c] = s.lp;
    }
    // Published per population, indexed by line (0 columns for a line
    // without an archive).
    let archive = shared.archives[(k - 1) as usize]
        .lock()
        .unwrap()
        .get(pl.line)
        .cloned()
        .unwrap_or_else(|| Arc::new(Value::Matrix(DMatrix::zeros(d, 0))));
    Arc::new(PopulationContext::new(others, lps, archive))
}

/// The coordinator's own state (worker 0).
struct Coordinator {
    /// Per population, per `adapt()` node.
    adapters: Vec<Vec<SharedAdapter>>,
    /// Per population, per line: an archive for an archived population line.
    archives: Vec<Vec<Option<Archive>>>,
    lines: Vec<PopLine>,
}

impl Coordinator {
    fn new(plan: &Plan, shared: &Shared, lines: &[PopLine], blocks: &[Block]) -> Self {
        let adapters = shared
            .adapters
            .iter()
            .map(|a| a.lock().unwrap().take().unwrap_or_default())
            .collect();
        let mut archives = vec![];
        for k in 1..=plan.populations {
            let mut rng = chain_rng(plan.seed, population_stream(k));
            let mut per_line: Vec<Option<Archive>> = vec![None; blocks.len()];
            let mut published: Vec<Arc<Value>> = blocks
                .iter()
                .map(|b| Arc::new(Value::Matrix(DMatrix::zeros(b.dim(), 0))))
                .collect();
            for l in lines.iter().filter(|l| l.archived) {
                let size = plan.archive_size(l.indices.len());
                let starts = positions(plan, shared, k, &l.indices);
                let a = Archive::seed(size, &starts, &mut rng);
                published[l.line] = Arc::new(Value::Matrix(a.matrix()));
                per_line[l.line] = Some(a);
            }
            *shared.archives[(k - 1) as usize].lock().unwrap() = published;
            archives.push(per_line);
        }
        Coordinator {
            adapters,
            archives,
            lines: lines.to_vec(),
        }
    }

    /// The end of warmup iteration `it`: pooled adaptation, then archive
    /// growth (and, after the last warmup iteration, the freeze).
    fn end_iteration(&mut self, plan: &Plan, shared: &Shared, it: u64) -> anyhow::Result<()> {
        let last = it + 1 == plan.run.warmup;
        for k in 1..=plan.populations {
            let ki = (k - 1) as usize;
            // Every member's records, in member order.
            let recs: Vec<Records> = (1..=plan.n())
                .map(|j| {
                    std::mem::take(
                        &mut *shared.records[(plan.global(k, j) - 1) as usize]
                            .lock()
                            .unwrap(),
                    )
                })
                .collect();
            let mut ops = vec![];
            for (n, ad) in self.adapters[ki].iter_mut().enumerate() {
                let steps: Vec<(usize, &[f64], &StepInfo)> = recs
                    .iter()
                    .enumerate()
                    .flat_map(|(j, r)| {
                        r.get(n)
                            .into_iter()
                            .flatten()
                            .map(move |(q, info)| (j, q.as_slice(), info))
                    })
                    .collect();
                let mut o = ad.update(it, &steps)?;
                if last {
                    o.extend(ad.finish()?);
                }
                ops.push(o);
            }
            *shared.ops[ki].lock().unwrap() = ops;
            let mut changed = false;
            for l in &self.lines {
                let Some(a) = self.archives[ki][l.line].as_mut() else {
                    continue;
                };
                if (it + 1).is_multiple_of(a.size.thin) {
                    a.append(&positions(plan, shared, k, &l.indices));
                    changed = true;
                }
                if last {
                    a.freeze();
                    changed = true;
                }
            }
            if changed {
                let mut published = shared.archives[ki].lock().unwrap();
                for l in &self.lines {
                    if let Some(a) = &self.archives[ki][l.line] {
                        published[l.line] = Arc::new(Value::Matrix(a.matrix()));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Population `k`'s current block positions, in member order.
fn positions(plan: &Plan, shared: &Shared, k: u64, indices: &[usize]) -> Vec<Vec<f64>> {
    (1..=plan.n())
        .map(|j| {
            let s = shared.slots[(plan.global(k, j) - 1) as usize]
                .lock()
                .unwrap();
            indices.iter().map(|i| s.q[*i]).collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn member_streams_never_meet_chain_ids() {
        assert!(member_stream(1, 1) > u32::MAX as u64);
        assert_ne!(member_stream(1, 2), member_stream(2, 1));
        assert_eq!(population_stream(3), member_stream(3, 0));
        assert!(member_stream(1, 1) >= 1 << 63);
    }

    #[test]
    fn round_robin_assignment_covers_every_worker() {
        let t = 3;
        let owners: Vec<usize> = (1..=7).map(|g| worker_of(g, t)).collect();
        assert_eq!(owners, vec![0, 1, 2, 0, 1, 2, 0]);
        assert_eq!(workers(Some(64), 16), 16);
        assert_eq!(workers(Some(0), 16), 1);
    }

    fn size(initial: u64, thin: u64, max: u64) -> ArchiveSize {
        ArchiveSize { initial, thin, max }
    }

    #[test]
    fn the_archive_seed_is_the_starts_then_jittered_copies() {
        let starts = vec![vec![0.0, 1.0], vec![2.0, 1.0], vec![4.0, 1.0]];
        let mut rng = ChainRng::seed_from_u64(1);
        let a = Archive::seed(size(7, 10, 100), &starts, &mut rng);
        assert_eq!(a.len(), 7);
        let m = a.matrix();
        // The first N are the starts, in member order.
        for (c, s) in starts.iter().enumerate() {
            assert_eq!(m.column(c).as_slice(), s.as_slice());
        }
        // Coordinate 1 has no spread among the starts: jitter sd 1, so the
        // copies differ from 1.0; coordinate 0's spread is sd(0, 2, 4).
        assert!((3..7).all(|c| m[(1, c)] != 1.0));
        // Deterministic from the stream.
        let b = Archive::seed(size(7, 10, 100), &starts, &mut ChainRng::seed_from_u64(1));
        assert_eq!(a.matrix(), b.matrix());
        // Never smaller than the population.
        let c = Archive::seed(size(2, 10, 100), &starts, &mut rng);
        assert_eq!(c.len(), 3);
    }

    /// Rough edge 62: `thin = 10; max = 300`, 16 members, 1000 warmup kept
    /// only the last ~190 steps. `thin` rises until `max` entries span the
    /// second half of warmup, and never falls.
    #[test]
    fn the_archive_thin_rises_to_cover_the_second_half_of_warmup() {
        let s = covering_thin(size(30, 10, 300), 16, 1000);
        assert_eq!(s.thin, 27);
        assert_eq!((s.initial, s.max), (30, 300));
        // 16 members x 500 / 27 = 296 entries <= 300.
        assert!(16 * (500 / s.thin) <= 300);
        // Already covering: unchanged.
        assert_eq!(covering_thin(size(30, 50, 300), 16, 1000).thin, 50);
        assert_eq!(covering_thin(size(30, 10, 1000), 4, 1000).thin, 10);
        // No warmup: nothing to cover.
        assert_eq!(covering_thin(size(30, 10, 300), 16, 0).thin, 10);
    }

    /// C4 (Q40): the default `max` is C2's rule and does not grow with
    /// warmup (keeping more measured worse); an explicit `max` is kept.
    #[test]
    fn the_default_archive_max_is_c2s_rule() {
        use laplace_sampler_syntax::lapsampler::ArchiveSettings;
        let none = ArchiveSettings {
            initial: None,
            thin: None,
            max: None,
        };
        let s = none.resolve(8);
        assert_eq!((s.initial, s.thin, s.max), (80, 10, 1000));
        assert_eq!(none.resolve(10).max, 1000);
        assert_eq!(none.resolve(11).max, 2000);
        assert_eq!(none.resolve(33).max, 4000);
        let given = ArchiveSettings {
            max: Some(400),
            ..none
        };
        assert_eq!(given.resolve(8).max, 400);
    }

    #[test]
    fn the_archive_is_bounded_and_drops_the_seed_first_and_at_freeze() {
        let starts = vec![vec![0.0], vec![1.0]];
        let mut rng = ChainRng::seed_from_u64(2);
        let mut a = Archive::seed(size(4, 1, 6), &starts, &mut rng);
        assert_eq!(a.len(), 4);
        a.append(&[vec![10.0], vec![11.0]]);
        assert_eq!(a.len(), 6);
        a.append(&[vec![12.0], vec![13.0]]);
        // Bounded at 6: the two oldest (seed) entries left first.
        assert_eq!(a.len(), 6);
        assert_eq!(a.seed_left, 2);
        // 4 visited states >= initial: the rest of the seed goes at freeze.
        a.freeze();
        assert_eq!(a.matrix().as_slice(), &[10.0, 11.0, 12.0, 13.0]);
        // Too few visited states: the seed stays.
        let mut b = Archive::seed(size(4, 1, 100), &starts, &mut rng);
        b.append(&[vec![10.0]]);
        b.freeze();
        assert_eq!(b.len(), 5);
    }
}
