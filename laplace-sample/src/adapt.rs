//! Warmup adaptation as reusable parts (Phase 3 turns [`Adapter`] into the
//! `adapt()` combinator).
//!
//! - [`DualAveraging`]: Stan's step-size adaptation toward a target
//!   acceptance rate (Hoffman & Gelman 2014, with Stan's defaults).
//! - [`Welford`]: running per-coordinate variance.
//! - [`WelfordCov`]: running covariance, for a dense metric (E1).
//! - [`Schedule`]: Stan's windowed warmup (init buffer, doubling slow
//!   windows, term buffer).
//! - [`Adapter`]: drives any kernel through its `tuning()` / `set_tuning()`
//!   hooks during warmup, and **freezes** after warmup: nothing here can
//!   change a kernel's tuning once `iteration >= warmup`.

use nalgebra::{DMatrix, DVector};

use crate::kernel::{InvMetric, Kernel, StepInfo, Tuning};

/// Stan's dual averaging (`stepsize_adaptation` in Stan, same constants).
#[derive(Clone, Debug)]
pub struct DualAveraging {
    pub target: f64,
    pub gamma: f64,
    pub kappa: f64,
    pub t0: f64,
    mu: f64,
    counter: f64,
    s_bar: f64,
    x_bar: f64,
}

impl DualAveraging {
    pub fn new(target: f64, initial_step: f64) -> Self {
        let mut da = Self {
            target,
            gamma: 0.05,
            kappa: 0.75,
            t0: 10.0,
            mu: 0.0,
            counter: 0.0,
            s_bar: 0.0,
            x_bar: 0.0,
        };
        da.restart(initial_step);
        da
    }

    /// Restart around `step` (Stan: after every metric update).
    pub fn restart(&mut self, step: f64) {
        self.mu = (10.0 * step).ln();
        self.counter = 0.0;
        self.s_bar = 0.0;
        self.x_bar = 0.0;
    }

    /// Feed one acceptance statistic; returns the next step size to use.
    /// Stan's error `target - accept`, exactly.
    pub fn update(&mut self, accept: f64) -> f64 {
        self.update_scaled(accept, 1.0)
    }

    /// [`DualAveraging::update`] with the error scaled by `gain` (Q31).
    /// `gain = 1` is Stan's update exactly: `x * 1.0 == x` in IEEE.
    pub fn update_scaled(&mut self, accept: f64, gain: f64) -> f64 {
        let accept = if accept.is_nan() {
            0.0
        } else {
            accept.clamp(0.0, 1.0)
        };
        self.update_error(gain * (self.target - accept))
    }

    /// Feed one error signal: positive means "the step is too large" (E3).
    /// Returns the next step size to use.
    pub fn update_error(&mut self, error: f64) -> f64 {
        self.counter += 1.0;
        let eta = 1.0 / (self.counter + self.t0);
        self.s_bar = (1.0 - eta) * self.s_bar + eta * error;
        let x = self.mu - self.s_bar * self.counter.sqrt() / self.gamma;
        let x_eta = self.counter.powf(-self.kappa);
        self.x_bar = (1.0 - x_eta) * self.x_bar + x_eta * x;
        x.exp()
    }

    /// The averaged step size, used once adaptation ends.
    pub fn final_step(&self) -> f64 {
        self.x_bar.exp()
    }
}

/// Running mean and variance per coordinate.
#[derive(Clone, Debug)]
pub struct Welford {
    n: u64,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl Welford {
    pub fn new(dim: usize) -> Self {
        Self {
            n: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim],
        }
    }
    pub fn add(&mut self, x: &[f64]) {
        self.n += 1;
        let n = self.n as f64;
        for ((xi, mean), m2) in x.iter().zip(&mut self.mean).zip(&mut self.m2) {
            let d = xi - *mean;
            *mean += d / n;
            *m2 += d * (xi - *mean);
        }
    }
    pub fn count(&self) -> u64 {
        self.n
    }
    /// Stan's regularised variance:
    /// `n/(n+5) * var + 1e-3 * 5/(n+5)`.
    pub fn regularized_variance(&self) -> Vec<f64> {
        let n = self.n as f64;
        self.m2
            .iter()
            .map(|m2| {
                let var = m2 / (n - 1.0);
                (n / (n + 5.0)) * var + 1e-3 * (5.0 / (n + 5.0))
            })
            .collect()
    }
    pub fn reset(&mut self) {
        let d = self.mean.len();
        *self = Self::new(d);
    }
}

/// Running mean and covariance (Welford, outer-product form), for a dense
/// metric: Stan's `welford_covar_estimator`.
#[derive(Clone, Debug)]
pub struct WelfordCov {
    n: u64,
    mean: DVector<f64>,
    m2: DMatrix<f64>,
}

impl WelfordCov {
    pub fn new(dim: usize) -> Self {
        Self {
            n: 0,
            mean: DVector::zeros(dim),
            m2: DMatrix::zeros(dim, dim),
        }
    }
    pub fn add(&mut self, x: &[f64]) {
        self.n += 1;
        let x = DVector::from_column_slice(x);
        let delta = &x - &self.mean;
        self.mean += &delta / self.n as f64;
        // m2 += (x - mean_old) (x - mean_new)'
        self.m2 += &delta * (&x - &self.mean).transpose();
    }
    pub fn count(&self) -> u64 {
        self.n
    }
    /// Stan's regularised covariance (`dense_e_metric` adaptation):
    /// `n/(n+5) * cov + 1e-3 * 5/(n+5) * I`, with `cov` the sample
    /// covariance. Symmetrised exactly, so a Cholesky factor of it exists
    /// whenever it is positive definite.
    pub fn regularized_covariance(&self) -> DMatrix<f64> {
        let n = self.n as f64;
        let d = self.mean.len();
        let cov = &self.m2 / (n - 1.0);
        let cov = (&cov + cov.transpose()) * 0.5;
        cov * (n / (n + 5.0)) + DMatrix::identity(d, d) * (1e-3 * (5.0 / (n + 5.0)))
    }
    pub fn reset(&mut self) {
        let d = self.mean.len();
        *self = Self::new(d);
    }
}

/// Stan's warmup windows. Iterations `[0, init_buffer)` adapt the step size
/// only; slow windows `[init_buffer, warmup - term_buffer)` also collect
/// draws for the metric, doubling in length, the last one stretched to the
/// end; `[warmup - term_buffer, warmup)` adapt the step size only.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    pub warmup: u64,
    pub init_buffer: u64,
    pub term_buffer: u64,
    /// Exclusive end of every slow window, increasing.
    pub window_ends: Vec<u64>,
}

impl Schedule {
    /// Stan defaults: `init_buffer = 75`, `term_buffer = 50`, `window = 25`,
    /// shrunk to 15% / 10% / 75% of warmup when warmup is too short for them
    /// (Stan's `windowed_adaptation::restart` rule). Warmup under 20: no
    /// metric adaptation at all.
    pub fn stan(warmup: u64) -> Self {
        Self::with_buffers(warmup, 75, 50, 25)
    }

    /// Stan's window rule with explicit `init_buffer`, `term_buffer` and
    /// first `window` sizes.
    pub fn with_buffers(warmup: u64, init: u64, term: u64, window: u64) -> Self {
        let (mut init, mut term, mut window) = (init, term, window);
        if warmup < 20 {
            return Self {
                warmup,
                init_buffer: warmup,
                term_buffer: 0,
                window_ends: vec![],
            };
        }
        if init + window + term > warmup {
            init = (0.15 * warmup as f64) as u64;
            term = (0.1 * warmup as f64) as u64;
            window = warmup - (init + term);
        }
        let end = warmup - term;
        let mut ends = vec![];
        let mut start = init;
        let mut size = window;
        while start < end {
            let mut stop = start + size;
            // Stan: if the window after this one would not fit, stretch
            // this one to the end of the slow phase.
            if stop + 2 * size > end {
                stop = end;
            }
            ends.push(stop);
            start = stop;
            size *= 2;
        }
        Self {
            warmup,
            init_buffer: init,
            term_buffer: term,
            window_ends: ends,
        }
    }

    pub fn in_slow_window(&self, iteration: u64) -> bool {
        iteration >= self.init_buffer && iteration < self.warmup - self.term_buffer
    }

    pub fn ends_window(&self, iteration: u64) -> bool {
        self.window_ends.contains(&(iteration + 1))
    }
}

/// What dual averaging steers the step size toward (E3).
#[derive(Clone, Debug, PartialEq)]
pub enum Objective {
    /// The acceptance probability (`accept_stat__`), on Stan's error
    /// `gain * (target - accept)`; at the default gain 1, today's path
    /// unchanged.
    Accept { target: f64, gain: f64 },
    /// A `stat("name", v)` value `>= 0` the step reports, on the scale-free
    /// error `clamp(ln(v / target), -1, 1)`, negated when the statistic
    /// falls as the step grows (Q23), times `gain` (Q31, default 0.25).
    Stat {
        name: String,
        target: f64,
        increases: bool,
        gain: f64,
    },
}

impl Objective {
    pub fn target(&self) -> f64 {
        match self {
            Objective::Accept { target, .. } | Objective::Stat { target, .. } => *target,
        }
    }

    /// The acceptance rate at Stan's own gain: the built-ins' objective.
    pub fn accept(target: f64) -> Self {
        Objective::Accept { target, gain: 1.0 }
    }

    pub fn gain(&self) -> f64 {
        match self {
            Objective::Accept { gain, .. } | Objective::Stat { gain, .. } => *gain,
        }
    }

    /// A `.lapkernel` tag's objective.
    pub fn from_tag(o: &crate::lapkernel::check::StepObjective) -> Self {
        if o.is_accept() {
            Objective::Accept {
                target: o.target,
                gain: o.gain,
            }
        } else {
            Objective::Stat {
                name: o.stat.clone(),
                target: o.target,
                increases: o.increases,
                gain: o.gain,
            }
        }
    }
}

/// The dual-averaging error for a reported statistic `v` (Q23): positive
/// means the step is too large. Not finite counts as much too large;
/// negative is an error (the log needs `v >= 0`).
pub fn stat_error(v: f64, target: f64, increases: bool) -> Result<f64, String> {
    if !v.is_finite() {
        return Ok(1.0);
    }
    if v < 0.0 {
        return Err(format!(
            "is {v}: a statistic adapted on ln(stat / target) must be >= 0 (report |x| or x^2)"
        ));
    }
    let r = (v / target).ln();
    Ok((if increases { r } else { -r }).clamp(-1.0, 1.0))
}

/// Which tuning values to adapt.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptConfig {
    /// What the step size aims for (unused without `step_size`).
    pub objective: Objective,
    pub step_size: bool,
    pub metric: bool,
    /// Estimate a dense metric (the covariance) instead of a diagonal one.
    pub dense_metric: bool,
    /// Set the trajectory length from ESS at the end of warmup (E6), with
    /// this factor.
    pub trajectory_length: Option<f64>,
}

/// BlackJAX's `frac_tune3`: the share of warmup, at its end, whose draws
/// set the trajectory length (E6).
pub const LENGTH_STAGE_FRACTION: f64 = 0.1;

/// E6, BlackJAX's `make_adaptation_L`: from `n` draws taken at step size
/// `step` with everything else fixed, `L = factor * step * mean(n / ESS)`,
/// the mean over coordinates whose `n / ESS` is finite (ESS is the unsplit
/// single-chain one, [`crate::diagnostics::ess_single`]). `None` when no
/// coordinate gives a finite value: L is then left as it is.
pub fn length_from_ess(draws: &[Vec<f64>], step: f64, factor: f64) -> Option<f64> {
    let n = draws.len();
    let dim = draws.first()?.len();
    let taus: Vec<f64> = (0..dim)
        .map(|j| {
            let x: Vec<f64> = draws.iter().map(|q| q[j]).collect();
            n as f64 / crate::diagnostics::ess_single(&x)
        })
        .filter(|t| t.is_finite())
        .collect();
    if taus.is_empty() {
        return None;
    }
    Some(factor * step * taus.iter().sum::<f64>() / taus.len() as f64)
}

/// The mean of `xs`, and exactly `xs[0]` for one value (so pooling one
/// member's statistics changes no bit of an ordinary run).
fn mean_exact(xs: &[f64]) -> f64 {
    match xs {
        [x] => *x,
        _ => xs.iter().sum::<f64>() / xs.len() as f64,
    }
}

/// [`length_from_ess`] over several members' draws (C2): per coordinate
/// the mean over members of `n / ESS`, then BlackJAX's mean over
/// coordinates. One member: exactly `length_from_ess`.
pub fn length_from_ess_members(members: &[Vec<Vec<f64>>], step: f64, factor: f64) -> Option<f64> {
    let members: Vec<&Vec<Vec<f64>>> = members.iter().filter(|d| d.len() >= 2).collect();
    match members.as_slice() {
        [] => None,
        [one] => length_from_ess(one, step, factor),
        many => {
            let dim = many[0].first()?.len();
            let taus: Vec<f64> = (0..dim)
                .map(|j| {
                    let per: Vec<f64> = many
                        .iter()
                        .map(|d| {
                            let x: Vec<f64> = d.iter().map(|q| q[j]).collect();
                            d.len() as f64 / crate::diagnostics::ess_single(&x)
                        })
                        .collect();
                    per.iter().sum::<f64>() / per.len() as f64
                })
                .filter(|t| t.is_finite())
                .collect();
            if taus.is_empty() {
                return None;
            }
            Some(factor * step * taus.iter().sum::<f64>() / taus.len() as f64)
        }
    }
}

/// Drives a kernel's tuning during warmup.
pub struct Adapter {
    pub config: AdaptConfig,
    /// Stan's windows, over all of warmup, or over all but the length stage
    /// when the trajectory length is adapted (E6).
    pub schedule: Schedule,
    pub da: DualAveraging,
    var: Welford,
    /// Used instead of `var` for a dense metric.
    cov: Option<WelfordCov>,
    /// The final averaged step size has been installed.
    finished: bool,
    /// E6: the whole warmup, and the length stage's draws so far.
    warmup: u64,
    /// The length stage's draws, per member (one entry for a chain; C2
    /// shared adaptation keeps one per population member).
    length_draws: Vec<Vec<Vec<f64>>>,
    length_done: bool,
}

impl Adapter {
    pub fn new(config: AdaptConfig, warmup: u64, dim: usize, initial_step: f64) -> Self {
        // E6: Stan's windows over the first 90% of warmup, then a length
        // stage of round(0.1 * warmup) iterations (BlackJAX's frac_tune3),
        // step size and metric frozen.
        let stage = match config.trajectory_length {
            Some(_) => (LENGTH_STAGE_FRACTION * warmup as f64).round() as u64,
            None => 0,
        };
        Self {
            schedule: Schedule::stan(warmup - stage),
            warmup,
            length_draws: vec![],
            length_done: false,
            da: DualAveraging::new(config.objective.target(), initial_step),
            var: Welford::new(if config.dense_metric { 0 } else { dim }),
            cov: config.dense_metric.then(|| WelfordCov::new(dim)),
            finished: false,
            config,
        }
    }

    /// End of warmup: install the final averaged step size if the schedule
    /// has not already (the kernel ran fewer warmup steps than expected,
    /// e.g. inside mix). Nothing changes tuning after this.
    pub fn finish(&mut self, kernel: &mut dyn Kernel) -> anyhow::Result<()> {
        if !self.finished {
            self.finished = true;
            if self.config.step_size {
                kernel.set_tuning(&Tuning {
                    step_size: Some(self.da.final_step()),
                    inv_metric: None,
                })?;
            }
        }
        self.set_length(kernel)
    }

    /// E6: set L from the length stage's draws, once (BlackJAX needs at
    /// least 2; fewer leave L unchanged).
    fn set_length(&mut self, kernel: &mut dyn Kernel) -> anyhow::Result<()> {
        let Some(factor) = self.config.trajectory_length else {
            return Ok(());
        };
        if self.length_done {
            return Ok(());
        }
        self.length_done = true;
        if self.length_draws.iter().map(Vec::len).max().unwrap_or(0) < 2 {
            return Ok(());
        }
        let step = kernel.tuning().step_size.unwrap_or(self.da.final_step());
        if let Some(l) = length_from_ess_members(&self.length_draws, step, factor) {
            kernel.set_trajectory_length(l)?;
        }
        self.length_draws = vec![];
        Ok(())
    }

    /// Call after every step. `iteration` counts from 0 over warmup and
    /// draws together. A no-op from `iteration >= warmup - 1` on, apart from
    /// installing the final averaged step size at the end of warmup.
    pub fn after_step(
        &mut self,
        iteration: u64,
        q: &[f64],
        info: &StepInfo,
        kernel: &mut dyn Kernel,
    ) -> anyhow::Result<()> {
        self.after_steps(iteration, &[(0, q, info)], kernel)
    }

    /// [`Adapter::after_step`] for several steps taken at one iteration
    /// (C2 shared adaptation: one per population member, `(member, q,
    /// info)` in member order). Dual averaging makes one update with the
    /// mean error, the metric estimate takes every position, and the
    /// trajectory length's ESS is taken per member. With one step this is
    /// exactly `after_step`: the mean of one value is that value.
    pub fn after_steps(
        &mut self,
        iteration: u64,
        steps: &[(usize, &[f64], &StepInfo)],
        kernel: &mut dyn Kernel,
    ) -> anyhow::Result<()> {
        let warmup = self.schedule.warmup;
        // E6's length stage: after the windows, collect q; at the end of
        // warmup, set L.
        if self.config.trajectory_length.is_some() && iteration >= warmup && iteration < self.warmup
        {
            for (m, q, _) in steps {
                if self.length_draws.len() <= *m {
                    self.length_draws.resize(m + 1, vec![]);
                }
                self.length_draws[*m].push(q.to_vec());
            }
            if iteration + 1 == self.warmup {
                return self.set_length(kernel);
            }
            return Ok(());
        }
        if iteration >= warmup || self.finished {
            return Ok(()); // frozen
        }
        let mut t = Tuning {
            step_size: None,
            inv_metric: None,
        };
        if self.config.step_size && !steps.is_empty() {
            t.step_size = Some(match &self.config.objective {
                Objective::Accept { gain, .. } => {
                    let accepts = steps
                        .iter()
                        .map(|(_, _, info)| {
                            info.accept_prob.ok_or_else(|| {
                                anyhow::anyhow!(
                                    "the step reported no acceptance probability, which \
                                     @adapt(step_size) needs on every warmup step: a step ending \
                                     in move() reports one with stat(\"accept\", a)"
                                )
                            })
                        })
                        .collect::<anyhow::Result<Vec<f64>>>()?;
                    self.da.update_scaled(mean_exact(&accepts), *gain)
                }
                Objective::Stat {
                    name,
                    target,
                    increases,
                    gain,
                } => {
                    let errors = steps
                        .iter()
                        .map(|(_, _, info)| {
                            let v = info
                                .stats
                                .iter()
                                .find(|(n, _)| n == name)
                                .map(|(_, v)| *v)
                                .ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "the step did not report stat(\"{name}\", ...), which \
                                         @adapt(step_size, stat = \"{name}\") needs on every \
                                         warmup step"
                                    )
                                })?;
                            stat_error(v, *target, *increases)
                                .map_err(|m| anyhow::anyhow!("stat(\"{name}\") {m}"))
                        })
                        .collect::<anyhow::Result<Vec<f64>>>()?;
                    self.da.update_error(gain * mean_exact(&errors))
                }
            });
        }
        if self.config.metric && self.schedule.in_slow_window(iteration) {
            for (_, q, _) in steps {
                match &mut self.cov {
                    Some(cov) => cov.add(q),
                    None => self.var.add(q),
                }
            }
            if self.schedule.ends_window(iteration) {
                t.inv_metric = Some(match &mut self.cov {
                    Some(cov) => {
                        let m = cov.regularized_covariance();
                        cov.reset();
                        InvMetric::Dense(m)
                    }
                    None => {
                        let v = self.var.regularized_variance();
                        self.var.reset();
                        InvMetric::Diag(v)
                    }
                });
                if self.config.step_size {
                    // Stan restarts dual averaging around the current step.
                    let current = t.step_size.unwrap_or(self.da.final_step());
                    self.da.restart(current);
                }
            }
        }
        if iteration + 1 == warmup {
            self.finished = true;
            if self.config.step_size {
                t.step_size = Some(self.da.final_step());
            }
        }
        kernel.set_tuning(&t)
    }
}

/// A tuning change [`SharedAdapter`] made, to apply to every member.
#[derive(Clone, Debug, PartialEq)]
pub enum TuningOp {
    Tuning(Tuning),
    Length(f64),
}

/// Stands in for the kernel when the [`Adapter`] runs for a whole
/// population: it keeps the current tuning and records every change.
struct TuningProbe {
    current: Tuning,
    ops: Vec<TuningOp>,
}

impl Kernel for TuningProbe {
    fn name(&self) -> &'static str {
        "shared adaptation"
    }
    fn source(&self) -> std::borrow::Cow<'static, str> {
        "".into()
    }
    fn step(
        &mut self,
        _: &mut crate::state::ChainState,
        _: &mut crate::state::Evaluator,
        _: &mut crate::kernel::ChainRng,
    ) -> anyhow::Result<StepInfo> {
        anyhow::bail!("the shared adaptation probe does not step")
    }
    fn tuning(&self) -> Tuning {
        self.current.clone()
    }
    fn set_tuning(&mut self, t: &Tuning) -> anyhow::Result<()> {
        if t.step_size.is_none() && t.inv_metric.is_none() {
            return Ok(());
        }
        if let Some(s) = t.step_size {
            self.current.step_size = Some(s);
        }
        if let Some(m) = &t.inv_metric {
            self.current.inv_metric = Some(m.clone());
        }
        self.ops.push(TuningOp::Tuning(t.clone()));
        Ok(())
    }
    fn set_trajectory_length(&mut self, l: f64) -> anyhow::Result<()> {
        self.ops.push(TuningOp::Length(l));
        Ok(())
    }
}

/// C2 `adapt = shared` (design §5): one [`Adapter`] for an `adapt()` node
/// across a population, fed every member's steps in member order at the
/// end of each warmup iteration. Its decisions are [`TuningOp`]s that every
/// member applies, so all members carry bit-identical tuning.
pub struct SharedAdapter {
    adapter: Adapter,
    probe: TuningProbe,
}

impl SharedAdapter {
    /// One population iteration: `steps` are `(member, q, info)`.
    pub fn update(
        &mut self,
        iteration: u64,
        steps: &[(usize, &[f64], &StepInfo)],
    ) -> anyhow::Result<Vec<TuningOp>> {
        self.adapter
            .after_steps(iteration, steps, &mut self.probe)?;
        Ok(std::mem::take(&mut self.probe.ops))
    }

    /// End of warmup ([`Adapter::finish`]).
    pub fn finish(&mut self) -> anyhow::Result<Vec<TuningOp>> {
        self.adapter.finish(&mut self.probe)?;
        Ok(std::mem::take(&mut self.probe.ops))
    }
}

/// `adapt(k)` (Phase 3.3): warmup adaptation of one kernel, as a kernel.
///
/// Stan's windowed adaptation (dual averaging toward `target_accept`, the
/// diagonal metric from the slow windows) driven through `k`'s tuning
/// hooks, for whatever `k` declares adaptable ([`Kernel::adaptable`]: the
/// `@adapt` tags of a `.lapkernel`, the tuning of a built-in). The schedule
/// is sized to the warmup steps `k` is expected to take (warmup x uses per
/// sweep); at `end_warmup` everything freezes wherever the schedule is.
pub struct Adapt {
    pub inner: Box<dyn Kernel>,
    config: AdaptConfig,
    expected: u64,
    adapter: Option<Adapter>,
    count: u64,
    warm: bool,
    /// C2 `population { adapt = shared; }`: record each warmup step for
    /// the population's [`SharedAdapter`] instead of adapting here.
    shared: bool,
    records: Vec<(Vec<f64>, StepInfo)>,
    /// The block's dimension, known from `init`.
    dim: usize,
}

impl Adapt {
    /// `target_accept`: `adapt(k, target_accept = ...)`, else `k`'s own
    /// default (a `.lapkernel`'s tag, a built-in's documented default).
    /// `expected_warmup_steps`: warmup iterations x the times `k` runs per
    /// iteration.
    pub fn new(
        inner: Box<dyn Kernel>,
        target_accept: Option<f64>,
        expected_warmup_steps: u64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !inner.adapts_itself(),
            "adapt({0}): {0} adapts its own step size and metric; use it without adapt()",
            inner.name()
        );
        let a = inner.adaptable();
        anyhow::ensure!(
            a.step_size || a.metric,
            "adapt({}): {}",
            inner.name(),
            a.missing
        );
        let objective = match (target_accept, a.step_size) {
            (Some(t), true) => {
                let kernel = inner.adapt_objective();
                if let Some(Objective::Stat { name, .. }) = &kernel {
                    anyhow::bail!(
                        "adapt({0}): target_accept does not apply: {0} adapts its step size \
                         toward stat(\"{name}\"), not the acceptance rate; its target is set by \
                         the kernel's @adapt(step_size, ...) tag",
                        inner.name()
                    );
                }
                // The override replaces the target; the tag's gain stays.
                Objective::Accept {
                    target: t,
                    gain: kernel.map_or(1.0, |k| k.gain()),
                }
            }
            (Some(t), false) => Objective::accept(t),
            (None, true) => inner.adapt_objective().ok_or_else(|| {
                anyhow::anyhow!(
                    "adapt({}): no target_accept given and the kernel has no default",
                    inner.name()
                )
            })?,
            (None, false) => Objective::accept(0.5), // metric only: no step size to aim
        };
        if let Objective::Accept { target, .. } = objective {
            anyhow::ensure!(
                target > 0.0 && target < 1.0,
                "target_accept must be in (0, 1), got {target}"
            );
        }
        Ok(Self {
            config: AdaptConfig {
                objective,
                step_size: a.step_size,
                metric: a.metric,
                dense_metric: a.metric && a.dense_metric,
                trajectory_length: a.trajectory_length,
            },
            inner,
            expected: expected_warmup_steps,
            adapter: None,
            count: 0,
            warm: true,
            shared: false,
            records: vec![],
            dim: 0,
        })
    }

    /// C2: adapt with the population (call before `init`). The steps are
    /// recorded for [`Adapt::take_records`]; tuning arrives through
    /// [`SharedAdapter`] instead.
    pub fn set_shared(&mut self) {
        self.shared = true;
    }

    /// The warmup steps since the last call, each `(q, info)` in order.
    pub fn take_records(&mut self) -> Vec<(Vec<f64>, StepInfo)> {
        std::mem::take(&mut self.records)
    }

    /// The population's adapter for this node, from this member's copy of
    /// the kernel (every member's is identical): its schedule spans
    /// `warmup` population iterations.
    pub fn shared_adapter(&self, warmup: u64) -> SharedAdapter {
        let initial = self.inner.tuning().step_size.unwrap_or(1.0);
        SharedAdapter {
            adapter: Adapter::new(self.config.clone(), warmup, self.dim, initial),
            probe: TuningProbe {
                current: self.inner.tuning(),
                ops: vec![],
            },
        }
    }

    /// Apply what the population's adapter decided to this member's kernel.
    pub fn apply(&mut self, ops: &[TuningOp]) -> anyhow::Result<()> {
        for op in ops {
            match op {
                TuningOp::Tuning(t) => self.inner.set_tuning(t)?,
                TuningOp::Length(l) => self.inner.set_trajectory_length(*l)?,
            }
        }
        Ok(())
    }

    /// The objective's target (the acceptance rate for `target_accept`).
    pub fn target_accept(&self) -> f64 {
        self.config.objective.target()
    }

    pub fn objective(&self) -> &Objective {
        &self.config.objective
    }
}

impl Kernel for Adapt {
    fn visit(&mut self, f: &mut dyn FnMut(crate::kernel::Node<'_>)) {
        f(crate::kernel::Node::Adapt(self));
        self.inner.visit(f)
    }
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn source(&self) -> std::borrow::Cow<'static, str> {
        self.inner.source()
    }
    fn version(&self) -> String {
        self.inner.version()
    }
    fn init(
        &mut self,
        state: &crate::state::ChainState,
        ev: &mut crate::state::Evaluator,
        rng: &mut crate::kernel::ChainRng,
    ) -> anyhow::Result<()> {
        self.inner.init(state, ev, rng)?;
        self.dim = state.q.len();
        if self.shared {
            return Ok(());
        }
        let initial = self.inner.tuning().step_size.unwrap_or(1.0);
        self.adapter = Some(Adapter::new(
            self.config.clone(),
            self.expected,
            state.q.len(),
            initial,
        ));
        Ok(())
    }
    fn step(
        &mut self,
        state: &mut crate::state::ChainState,
        ev: &mut crate::state::Evaluator,
        rng: &mut crate::kernel::ChainRng,
    ) -> anyhow::Result<StepInfo> {
        let info = self.inner.step(state, ev, rng)?;
        if self.warm && self.shared {
            self.records.push((state.q.clone(), info.clone()));
        } else if self.warm {
            let name = self.inner.name();
            let a = self.adapter.as_mut().expect("init before step");
            a.after_step(self.count, &state.q, &info, self.inner.as_mut())
                .map_err(|e| e.context(format!("{name}: warmup iteration {}", self.count + 1)))?;
            self.count += 1;
        }
        Ok(info)
    }
    fn tuning(&self) -> Tuning {
        self.inner.tuning()
    }
    fn set_tuning(&mut self, t: &Tuning) -> anyhow::Result<()> {
        self.inner.set_tuning(t)
    }
    fn end_warmup(&mut self) -> anyhow::Result<()> {
        self.warm = false;
        if let Some(a) = self.adapter.as_mut() {
            a.finish(self.inner.as_mut())?;
        }
        self.inner.end_warmup()
    }
    fn tunings(&self) -> Vec<(String, Tuning)> {
        self.inner
            .tunings()
            .into_iter()
            .map(|(p, t)| (format!("adapt/{p}"), t))
            .collect()
    }
    fn trajectory_length(&self) -> Option<f64> {
        self.inner.trajectory_length()
    }
    fn set_trajectory_length(&mut self, l: f64) -> anyhow::Result<()> {
        self.inner.set_trajectory_length(l)
    }
    fn set_dense_metrics(
        &mut self,
        m: &nalgebra::DMatrix<f64>,
        adapt: bool,
    ) -> anyhow::Result<usize> {
        let n = self.inner.set_dense_metrics(m, adapt)?;
        if n > 0 && !adapt {
            // Kept: the windows no longer replace it; dual averaging runs
            // over the whole warmup, as with no metric to adapt.
            self.config.metric = false;
            self.config.dense_metric = false;
            anyhow::ensure!(
                self.adapter.is_none(),
                "metric = hessian is set before warmup starts"
            );
        }
        Ok(n)
    }
    fn lengths(&self) -> Vec<(String, f64)> {
        self.inner
            .lengths()
            .into_iter()
            .map(|(p, l)| (format!("adapt/{p}"), l))
            .collect()
    }
    fn adaptable(&self) -> crate::kernel::Adaptable {
        crate::kernel::Adaptable::none("it is already inside adapt()")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// E6: with a trajectory length to adapt, Stan's windows cover the
    /// first 90% of warmup and the last 10% is the length stage.
    #[test]
    fn length_stage_takes_the_last_tenth_of_warmup() {
        let config = |l: Option<f64>| AdaptConfig {
            objective: Objective::accept(0.8),
            step_size: true,
            metric: true,
            dense_metric: false,
            trajectory_length: l,
        };
        assert_eq!(
            Adapter::new(config(None), 1000, 3, 1.0).schedule,
            Schedule::stan(1000)
        );
        assert_eq!(
            Adapter::new(config(Some(0.4)), 1000, 3, 1.0).schedule,
            Schedule::stan(900)
        );
        assert_eq!(
            Adapter::new(config(Some(0.4)), 2000, 3, 1.0).schedule,
            Schedule::stan(1800)
        );
    }

    #[test]
    fn length_from_ess_is_blackjaxs_rule() {
        // Independent draws: ESS ~ n, so L ~ factor * step.
        use rand::{RngExt, SeedableRng};
        let mut r = rand::rngs::ChaCha8Rng::seed_from_u64(1);
        let draws: Vec<Vec<f64>> = (0..400)
            .map(|_| vec![r.random::<f64>(), r.random::<f64>(), 1.0])
            .collect();
        let l = length_from_ess(&draws, 2.0, 0.4).unwrap();
        // The constant third coordinate has no finite tau and is left out.
        let tau = |j: usize| {
            let x: Vec<f64> = draws.iter().map(|q| q[j]).collect();
            400.0 / crate::diagnostics::ess_single(&x)
        };
        assert!(!tau(2).is_finite());
        assert!((l - 0.4 * 2.0 * (tau(0) + tau(1)) / 2.0).abs() < 1e-12);
        assert!((l / 0.8 - 1.0).abs() < 0.3, "{l}");
        assert_eq!(length_from_ess(&vec![vec![1.0, 1.0]; 50], 2.0, 0.4), None);
    }

    #[test]
    fn stan_schedule_for_1000() {
        let s = Schedule::stan(1000);
        assert_eq!(s.init_buffer, 75);
        assert_eq!(s.term_buffer, 50);
        // Stan's windows for 1000 warmup: 25, 50, 100, 200, 500 (stretched).
        assert_eq!(s.window_ends, vec![100, 150, 250, 450, 950]);
    }

    #[test]
    fn short_warmup_shrinks_buffers() {
        let s = Schedule::stan(100);
        assert_eq!((s.init_buffer, s.term_buffer), (15, 10));
        assert_eq!(*s.window_ends.last().unwrap(), 90);
        let tiny = Schedule::stan(10);
        assert!(tiny.window_ends.is_empty());
    }

    #[test]
    fn dual_averaging_moves_toward_target() {
        // Acceptance always above target -> step grows; below -> shrinks.
        let mut up = DualAveraging::new(0.8, 1.0);
        let mut down = DualAveraging::new(0.8, 1.0);
        for _ in 0..200 {
            up.update(1.0);
            down.update(0.0);
        }
        assert!(up.final_step() > 1.0);
        assert!(down.final_step() < 1.0);
    }

    /// E1: the dense estimate is the regularised sample covariance, and its
    /// diagonal is exactly what the diagonal estimator would regularise.
    #[test]
    fn welford_cov_matches_two_pass() {
        let xs = [
            [1.0, 10.0],
            [2.0, 25.0],
            [4.0, 38.0],
            [7.0, 71.0],
            [3.0, 20.0],
        ];
        let mut w = WelfordCov::new(2);
        let mut d = Welford::new(2);
        for x in &xs {
            w.add(x);
            d.add(x);
        }
        assert_eq!(w.count(), 5);
        let n = xs.len() as f64;
        let mean = |j: usize| xs.iter().map(|x| x[j]).sum::<f64>() / n;
        let cov = |i: usize, j: usize| {
            xs.iter()
                .map(|x| (x[i] - mean(i)) * (x[j] - mean(j)))
                .sum::<f64>()
                / (n - 1.0)
        };
        let reg = w.regularized_covariance();
        for i in 0..2 {
            for j in 0..2 {
                let want = (n / (n + 5.0)) * cov(i, j)
                    + if i == j {
                        1e-3 * (5.0 / (n + 5.0))
                    } else {
                        0.0
                    };
                assert!((reg[(i, j)] - want).abs() < 1e-12, "({i}, {j})");
            }
        }
        assert_eq!(reg[(0, 1)], reg[(1, 0)]);
        let diag = d.regularized_variance();
        for i in 0..2 {
            assert!((reg[(i, i)] - diag[i]).abs() < 1e-12);
        }
        w.reset();
        assert_eq!(w.count(), 0);
    }

    #[test]
    fn welford_matches_two_pass() {
        let xs = [[1.0, 10.0], [2.0, 20.0], [4.0, 40.0], [7.0, 70.0]];
        let mut w = Welford::new(2);
        for x in &xs {
            w.add(x);
        }
        let n = 4.0;
        let mean0 = 14.0 / n;
        let var0: f64 = xs.iter().map(|x| (x[0] - mean0).powi(2)).sum::<f64>() / (n - 1.0);
        let reg = (n / (n + 5.0)) * var0 + 1e-3 * (5.0 / (n + 5.0));
        assert!((w.regularized_variance()[0] - reg).abs() < 1e-12);
    }
}

#[cfg(test)]
mod adapt_combinator_tests {
    use super::*;
    use crate::combinators::Mix;
    use crate::kernels::{mala::Mala, nuts::Nuts};
    use crate::lapkernel::kernel::{InterpretedKernel, LapKernelFile};
    use crate::runner::{chain_rng, run_chain, Init};
    use crate::target::analytic::DiagGaussian;
    use crate::target::Target;
    use std::sync::Arc;

    fn shipped(name: &str) -> Arc<LapKernelFile> {
        let p = format!("{}/kernels/{name}.lapkernel", env!("CARGO_MANIFEST_DIR"));
        Arc::new(LapKernelFile::load(std::path::Path::new(&p)).unwrap())
    }

    fn mean_accept(k: &mut dyn Kernel, t: &dyn Target, seed: u64, chain: u64) -> f64 {
        let mut acc = vec![];
        run_chain(
            t,
            k,
            &Init::Radius(2.0),
            1000,
            1000,
            &mut chain_rng(seed, chain),
            |_| Ok(()),
            |_, i, _| {
                acc.push(i.accept_prob.unwrap());
                Ok(())
            },
        )
        .unwrap();
        acc.iter().sum::<f64>() / acc.len() as f64
    }

    /// 3.3: adapt(./kernels/mala.lapkernel) reaches its target acceptance
    /// (0.574, the tag's) on the standard normal: the mean over 5 seeds x 4
    /// chains is within +-0.15, the band the Phase 1 review set for Stan's
    /// dual averaging.
    #[test]
    fn adapt_of_the_mala_lapkernel_reaches_its_target() {
        let t = DiagGaussian::std_normal(10);
        let mut means = vec![];
        for seed in [11, 22, 33, 44, 55] {
            for chain in 1..=4 {
                let inner = InterpretedKernel::new(shipped("mala"), 10, &[]).unwrap();
                let mut k = Adapt::new(Box::new(inner), None, 1000).unwrap();
                assert_eq!(k.target_accept(), 0.574, "the tag's default");
                means.push(mean_accept(&mut k, &t, seed, chain));
            }
        }
        let m = means.iter().sum::<f64>() / means.len() as f64;
        assert!((m - 0.574).abs() < 0.15, "mean acceptance {m}");
    }

    #[test]
    fn the_sampler_can_override_the_target() {
        let inner = InterpretedKernel::new(shipped("mala"), 3, &[]).unwrap();
        let k = Adapt::new(Box::new(inner), Some(0.65), 1000).unwrap();
        assert_eq!(k.target_accept(), 0.65);
    }

    #[test]
    fn nothing_to_adapt_names_the_missing_tag() {
        let f = Arc::new(
            LapKernelFile::from_source(
                "fixed.lapkernel",
                "kernel fixed { tuning { real<lower=0> h = 0.1; } step { propose(q + h * std_normal_rng(dim), 0); } }"
                    .into(),
            )
            .unwrap(),
        );
        let inner = InterpretedKernel::new(f, 3, &[]).unwrap();
        let e = Adapt::new(Box::new(inner), None, 100).err().unwrap();
        assert!(
            e.to_string()
                .contains("tag its step size @adapt(step_size, target_accept = ...)"),
            "{e}"
        );
        let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(2));
        let e = Adapt::new(Box::new(Nuts::new(t, 10, 10)), None, 10)
            .err()
            .unwrap();
        assert!(
            e.to_string()
                .contains("adapts its own step size and metric"),
            "{e}"
        );
        let mix = Mix::new(&[1.0], vec![Box::new(Mala::new(0.1))]).unwrap();
        let e = Adapt::new(Box::new(mix), None, 10).err().unwrap();
        assert!(
            e.to_string().contains("mix exposes no step size or metric"),
            "{e}"
        );
    }

    /// Inside mix the kernel runs fewer warmup steps than its schedule
    /// expects; tuning still freezes exactly at the end of warmup.
    #[test]
    fn adapt_inside_mix_freezes_at_end_of_warmup() {
        let t = DiagGaussian::std_normal(4);
        let a = Adapt::new(Box::new(Mala::new(1.0)), None, 1000).unwrap();
        let mut k = Mix::new(&[1.0, 1.0], vec![Box::new(a), Box::new(Mala::new(0.3))]).unwrap();
        let mut ev = crate::state::Evaluator::new(&t);
        let mut rng = chain_rng(3, 1);
        let mut st = crate::runner::initial_state(&Init::Radius(2.0), &mut ev, &mut rng).unwrap();
        k.init(&st, &mut ev, &mut rng).unwrap();
        for _ in 0..1000 {
            k.step(&mut st, &mut ev, &mut rng).unwrap();
        }
        k.end_warmup().unwrap();
        let frozen = k.tunings();
        assert_ne!(frozen[0].1.step_size, Some(1.0), "adapted during warmup");
        for _ in 0..300 {
            k.step(&mut st, &mut ev, &mut rng).unwrap();
            assert_eq!(k.tunings(), frozen, "tuning changed after warmup");
        }
    }
}

/// E3: generalized adaptation targets.
#[cfg(test)]
mod objective_tests {
    use super::*;
    use crate::lapkernel::kernel::{InterpretedKernel, LapKernelFile};
    use crate::runner::{chain_rng, run_chain, Init};
    use crate::target::analytic::DiagGaussian;
    use std::sync::Arc;

    fn file(name: &str, src: &str) -> Arc<LapKernelFile> {
        Arc::new(LapKernelFile::from_source(name, src.into()).unwrap())
    }

    /// Every draw and the step size it used, for one adapted chain.
    fn trace(f: Arc<LapKernelFile>, seed: u64) -> anyhow::Result<Vec<(Vec<f64>, Option<f64>)>> {
        let t = DiagGaussian::std_normal(5);
        let inner = InterpretedKernel::new(f, 5, &[])?;
        let mut k = Adapt::new(Box::new(inner), None, 300)?;
        let mut out = vec![];
        run_chain(
            &t,
            &mut k,
            &Init::Radius(2.0),
            300,
            200,
            &mut chain_rng(seed, 1),
            |_| Ok(()),
            |s, _, tu| {
                out.push((s.q.clone(), tu.step_size));
                Ok(())
            },
        )?;
        Ok(out)
    }

    #[test]
    fn the_error_signal() {
        // Stan's path is update_error(target - accept), bit for bit.
        let (mut a, mut b) = (DualAveraging::new(0.8, 0.3), DualAveraging::new(0.8, 0.3));
        for x in [0.1, 0.95, 0.5, 1.7, f64::NAN, 0.81] {
            let c = if x.is_nan() {
                0.0
            } else {
                f64::clamp(x, 0.0, 1.0)
            };
            assert_eq!(a.update(x).to_bits(), b.update_error(0.8 - c).to_bits());
        }
        assert_eq!(a.final_step().to_bits(), b.final_step().to_bits());
        // Q23: clamp(ln(stat / target), -1, 1), signed by `increases`.
        assert_eq!(stat_error(2.0, 1.0, true), Ok(2f64.ln()));
        assert_eq!(stat_error(2.0, 1.0, false), Ok(-(2f64.ln())));
        assert_eq!(stat_error(1e3, 1.0, true), Ok(1.0));
        assert_eq!(stat_error(1e-3, 1.0, true), Ok(-1.0));
        assert_eq!(
            stat_error(0.0, 1.0, true),
            Ok(-1.0),
            "no error: step too small"
        );
        assert_eq!(
            stat_error(0.0, 1.0, false),
            Ok(1.0),
            "nothing accepted: too large"
        );
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(stat_error(bad, 1.0, true), Ok(1.0));
            assert_eq!(stat_error(bad, 1.0, false), Ok(1.0));
        }
        assert!(stat_error(-0.5, 1.0, true)
            .unwrap_err()
            .contains("must be >= 0"));
    }

    /// `target_accept = x` is shorthand for `stat = "accept", target = x`:
    /// the same draws and step sizes, bit for bit.
    #[test]
    fn target_accept_is_shorthand_for_the_accept_statistic() {
        let src = std::fs::read_to_string(format!(
            "{}/kernels/mala.lapkernel",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let long = src.replace(
            "target_accept = 0.574",
            "stat = \"accept\", target = 0.574, increases = false",
        );
        assert_ne!(src, long);
        for seed in [1, 2, 3] {
            let a = trace(file("short.lapkernel", &src), seed).unwrap();
            let b = trace(file("long.lapkernel", &long), seed).unwrap();
            assert_eq!(a, b, "seed {seed}");
        }
    }

    const STAT_ON_SOME_STEPS: &str = "kernel k {
  tuning { real<lower=0> h = 0.5 @adapt(step_size, stat = \"err\", target = 0.3, increases = true); }
  step {
    vector[dim] y = q + h * std_normal_rng(dim);
    if (uniform_rng(0, 1) < 0.9) { stat(\"err\", h); }
    propose(y, 0);
  }
}";

    /// The plan's check: a step that does not report the statistic during
    /// warmup stops the run with a message naming it and the iteration.
    #[test]
    fn a_missing_stat_during_warmup_is_a_clear_error() {
        let e = trace(file("k.lapkernel", STAT_ON_SOME_STEPS), 1).unwrap_err();
        let m = format!("{e:#}");
        assert!(m.contains("k: warmup iteration "), "{m}");
        assert!(
            m.contains(
                "the step did not report stat(\"err\", ...), which @adapt(step_size, stat = \"err\") \
                 needs on every warmup step"
            ),
            "{m}"
        );
        let neg = STAT_ON_SOME_STEPS
            .replace("uniform_rng(0, 1) < 0.9", "1")
            .replace("stat(\"err\", h)", "stat(\"err\", -h)");
        let m = format!("{:#}", trace(file("k.lapkernel", &neg), 1).unwrap_err());
        assert!(m.contains("warmup iteration 1: stat(\"err\") is -0.5: a statistic adapted on ln(stat / target) must be >= 0"), "{m}");
    }

    /// `--set target_accept` and `adapt(k, target_accept = ...)` do not
    /// apply to a kernel adapting toward another statistic.
    #[test]
    fn target_accept_does_not_override_another_statistic() {
        let src = STAT_ON_SOME_STEPS.replace("uniform_rng(0, 1) < 0.9", "1");
        let inner = InterpretedKernel::new(file("k.lapkernel", &src), 2, &[]).unwrap();
        let e = Adapt::new(Box::new(inner), Some(0.6), 10).err().unwrap();
        assert!(
            e.to_string().contains(
                "target_accept does not apply: k adapts its step size toward stat(\"err\")"
            ),
            "{e}"
        );
        let inner = InterpretedKernel::new(file("k.lapkernel", &src), 2, &[]).unwrap();
        let k = Adapt::new(Box::new(inner), None, 10).unwrap();
        assert_eq!(
            k.objective(),
            &Objective::Stat {
                name: "err".into(),
                target: 0.3,
                increases: true,
                gain: 0.25,
            }
        );
    }

    /// A move() kernel's `stat("accept", a)` is its acceptance: what
    /// `accept_stat__` shows and what target_accept adapts toward.
    #[test]
    fn a_move_kernel_reports_its_own_acceptance() {
        let src = "kernel k {
  tuning { real<lower=0> h = 0.5 @adapt(step_size, target_accept = 0.4); }
  step {
    vector[dim] y = q + h * std_normal_rng(dim);
    real a = fmin(1, exp(log_density(y) - lp));
    stat(\"accept\", a);
    if (uniform_rng(0, 1) < a) { move(y); } else { move(q); }
  }
}";
        let t = DiagGaussian::std_normal(5);
        let inner = InterpretedKernel::new(file("k.lapkernel", src), 5, &[]).unwrap();
        let mut k = Adapt::new(Box::new(inner), None, 500).unwrap();
        let mut acc = vec![];
        run_chain(
            &t,
            &mut k,
            &Init::Radius(2.0),
            500,
            1000,
            &mut chain_rng(9, 1),
            |_| Ok(()),
            |_, i, _| {
                assert_eq!(i.stats.len(), 1);
                assert_eq!(i.accept_prob, Some(i.stats[0].1));
                acc.push(i.accept_prob.unwrap());
                Ok(())
            },
        )
        .unwrap();
        let m = acc.iter().sum::<f64>() / acc.len() as f64;
        assert!((m - 0.4).abs() < 0.15, "mean acceptance {m}");
    }
}
