//! `init { optimize(...) }` (extensions E5): each chain starts at a mode
//! found by L-BFGS from its own random start.
//!
//! The objective is `-lp` on the unconstrained scale **with the Jacobian**:
//! exactly the `lp__` every kernel samples (`propto = true, jacobian =
//! true`). That is a mode of the density the chain will sample, not the
//! maximum-likelihood or `$optimize()` default (which drops the Jacobian, so
//! a bounded parameter's mode differs).
//!
//! L-BFGS is argmin's (Phase 0.3) with a More–Thuente line search and
//! Stan's defaults: history 5, gradient tolerance 1e-8, cost tolerance
//! 1e-12. It is deterministic: the only random numbers are the start's,
//! drawn from the chain's own stream exactly as a random init draws them.

use std::cell::RefCell;

use argmin::core::{CostFunction, Executor, Gradient, State, TerminationReason};
use argmin::solver::linesearch::MoreThuenteLineSearch;
use argmin::solver::quasinewton::LBFGS;

use crate::kernel::{ChainRng, Kernel};
use crate::runner::{initial_state, Init};
use crate::state::Evaluator;
use crate::target::Target;

pub use laplace_sampler_syntax::lapsampler::{
    InitMetric, OptimizeSettings, DEFAULT_OPTIMIZE_ITERATIONS, MAX_OPTIMIZE_RESTARTS,
};

/// `metric = hessian`: a condition number of `-H` above this is warned
/// about (the metric is then nearly singular).
pub const MAX_METRIC_CONDITION: f64 = 1e8;

/// L-BFGS history length (Stan's `history_size` default).
pub const HISTORY: usize = 5;
/// Converged when the gradient's norm falls below this (Stan's `tol_grad`).
pub const TOL_GRAD: f64 = 1e-8;
/// Converged when the objective changes by less than this (Stan's
/// `tol_obj`).
pub const TOL_COST: f64 = 1e-12;
/// A line search that can make no more progress counts as converged when
/// the gradient's largest entry is below this; otherwise the start fails.
pub const LINE_SEARCH_STOP_GRAD: f64 = 1e-3;

/// One chain's optimum.
#[derive(Clone, Debug, PartialEq)]
pub struct Optimum {
    /// The mode, unconstrained.
    pub q: Vec<f64>,
    /// `lp__` there.
    pub lp: f64,
    /// L-BFGS iterations of the start that succeeded.
    pub iterations: u64,
    /// Gradient evaluations, every start included.
    pub gradients: u64,
    /// Failed starts before this one (`on_failure = restart`).
    pub restarts: u64,
    /// Why each of them failed, in order.
    pub failures: Vec<String>,
    /// Why L-BFGS stopped: `converged` or `line search stopped`.
    pub stop: &'static str,
}

/// How many times a failed L-BFGS run is retried from its best point
/// (rough edge 53), each retry's first step 10 times shorter than the last.
pub const SHORTER_STEP_RETRIES: u32 = 4;

/// Part of the message of a line search that stopped away from a mode.
/// Such a run is retried like one that met `-inf`: from its best point,
/// with fresh L-BFGS history (a stale curvature estimate is the usual
/// cause: "Search direction must be a descent direction").
const AWAY_FROM_A_MODE: &str = "away from a mode";

/// The coordinates L-BFGS works in: `q = origin + scale * z`. The first
/// run uses `q` itself (`origin` empty, `scale` 1), so a search that works
/// is unchanged. A retry starts at `z = 0` with `scale` chosen so that the
/// first step, which argmin's L-BFGS takes along the raw gradient, has a
/// given length; later steps are scaled by L-BFGS itself.
#[derive(Clone)]
struct Frame {
    origin: Vec<f64>,
    scale: f64,
}

impl Frame {
    fn identity() -> Self {
        Frame {
            origin: vec![],
            scale: 1.0,
        }
    }

    fn q(&self, z: &[f64]) -> Vec<f64> {
        if self.origin.is_empty() {
            return z.to_vec();
        }
        self.origin
            .iter()
            .zip(z)
            .map(|(o, z)| o + self.scale * z)
            .collect()
    }
}

struct Problem<'e, 't> {
    ev: &'e RefCell<Evaluator<'t>>,
    frame: Frame,
    /// The best point evaluated so far (in `q`), with its cost: where a
    /// retry starts.
    best: &'e RefCell<Option<(Vec<f64>, f64)>>,
    /// Whether the run ended on a point with a non-finite density.
    hit_infinite: &'e std::cell::Cell<bool>,
}

impl CostFunction for Problem<'_, '_> {
    type Param = Vec<f64>;
    type Output = f64;
    fn cost(&self, z: &Vec<f64>) -> Result<f64, argmin::core::Error> {
        let q = self.frame.q(z);
        let (lp, _) = self.ev.borrow_mut().eval(&q)?;
        if !lp.is_finite() {
            self.hit_infinite.set(true);
            return Err(argmin::core::Error::msg(format!(
                "the log density is {lp} at a point L-BFGS tried"
            )));
        }
        let mut best = self.best.borrow_mut();
        if best.as_ref().is_none_or(|(_, c)| -lp < *c) {
            *best = Some((q, -lp));
        }
        Ok(-lp)
    }
}

impl Gradient for Problem<'_, '_> {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;
    fn gradient(&self, z: &Vec<f64>) -> Result<Vec<f64>, argmin::core::Error> {
        let (_, g) = self.ev.borrow_mut().eval(&self.frame.q(z))?;
        if let Some(j) = g.iter().position(|x| !x.is_finite()) {
            self.hit_infinite.set(true);
            return Err(argmin::core::Error::msg(format!(
                "the gradient is not finite (coordinate {}) at a point L-BFGS tried",
                j + 1
            )));
        }
        Ok(g.into_iter().map(|x| -x * self.frame.scale).collect())
    }
}

/// L-BFGS from `start` for at most `iterations` iterations: the mode, its
/// `lp__` and the iterations used, or why it failed.
///
/// A step that lands on a density of `-inf` (outside a support the start
/// was inside of), or a line search that stalls away from a mode, does not
/// end the search (rough edge 53): like Stan, which shortens a step that
/// fails, it goes back to the best point so far and starts again with
/// fresh history and a first step of length 1, then 0.1, 0.01, 0.001
/// (unconstrained units), up to [`SHORTER_STEP_RETRIES`] times.
pub fn lbfgs(
    ev: &RefCell<Evaluator>,
    start: Vec<f64>,
    iterations: u64,
) -> Result<(Vec<f64>, f64, u64, &'static str), String> {
    let best = RefCell::new(None);
    let hit_infinite = std::cell::Cell::new(false);
    let mut from = start;
    let mut frame = Frame::identity();
    let mut used = 0u64;
    let mut retries = 0;
    loop {
        hit_infinite.set(false);
        match lbfgs_run(
            ev,
            &best,
            &hit_infinite,
            frame.clone(),
            from,
            iterations - used,
        ) {
            Err((why, iters))
                if (hit_infinite.get() || why.contains(AWAY_FROM_A_MODE))
                    && retries < SHORTER_STEP_RETRIES
                    && iters < iterations - used =>
            {
                used += iters;
                let Some((q, _)) = best.borrow().clone() else {
                    return Err(why);
                };
                let (_, g) = ev.borrow_mut().eval(&q).map_err(|e| e.to_string())?;
                let norm = g.iter().map(|x| x * x).sum::<f64>().sqrt();
                if !(norm.is_finite() && norm > 0.0) {
                    return Err(why);
                }
                // First step = scale^2 |g|: make it 10^-retries long.
                let length = 10f64.powi(-(retries as i32));
                retries += 1;
                frame = Frame {
                    origin: q.clone(),
                    scale: (length / norm).sqrt(),
                };
                from = vec![0.0; q.len()];
            }
            Err((why, _)) => return Err(why),
            Ok((q, lp, iters, stop)) => return Ok((q, lp, used + iters, stop)),
        }
    }
}

/// A mode, its `lp__`, the iterations used and why L-BFGS stopped.
type Found = (Vec<f64>, f64, u64, &'static str);

/// One L-BFGS run in `frame`; on failure, why and the iterations it used.
fn lbfgs_run(
    ev: &RefCell<Evaluator>,
    best: &RefCell<Option<(Vec<f64>, f64)>>,
    hit_infinite: &std::cell::Cell<bool>,
    frame: Frame,
    start: Vec<f64>,
    iterations: u64,
) -> Result<Found, (String, u64)> {
    let fail = |e: argmin::core::Error| (e.to_string(), 0u64);
    let solver = LBFGS::new(MoreThuenteLineSearch::new(), HISTORY)
        .with_tolerance_grad(TOL_GRAD)
        .and_then(|s| s.with_tolerance_cost(TOL_COST))
        .map_err(fail)?;
    let n_grad_before = ev.borrow().n_grad();
    let res = Executor::new(
        Problem {
            ev,
            frame: frame.clone(),
            best,
            hit_infinite,
        },
        solver,
    )
    .configure(|s| s.param(start).max_iters(iterations))
    .ctrlc(false)
    .run()
    .map_err(|e| {
        // An error leaves no state behind; count the gradients as
        // iterations, which is an upper bound and keeps the budget finite.
        let spent = ev.borrow().n_grad().saturating_sub(n_grad_before).max(1);
        (e.to_string(), spent)
    })?;
    let state = res.state();
    let iters = state.get_iter();
    let z = state
        .get_best_param()
        .cloned()
        .ok_or(("L-BFGS returned no point".to_string(), iters))?;
    let q = frame.q(&z);
    let lp = -state.get_best_cost();
    let reason = state.get_termination_reason();
    let stop = match reason {
        Some(TerminationReason::SolverConverged) => "converged",
        Some(TerminationReason::MaxItersReached) => {
            return Err((
                format!("L-BFGS did not converge in {iterations} iterations; raise `iterations`"),
                iters,
            ))
        }
        Some(TerminationReason::SolverExit(why)) => {
            // More–Thuente cannot improve: fine at a mode, a failure elsewhere.
            let (_, g) = ev
                .borrow_mut()
                .eval(&q)
                .map_err(|e| (e.to_string(), iters))?;
            let worst = g.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            if worst < LINE_SEARCH_STOP_GRAD {
                "line search stopped"
            } else {
                return Err((
                    format!(
                        "L-BFGS stopped after {iters} iterations, {AWAY_FROM_A_MODE} (largest \
                         gradient entry {worst:.3e}): {why}"
                    ),
                    iters,
                ));
            }
        }
        other => return Err((format!("L-BFGS stopped: {other:?}"), iters)),
    };
    Ok((q, lp, iters, stop))
}

/// One chain's start: a random point from `init` (drawn from `rng` exactly
/// as without optimization), then L-BFGS to a mode. A failed start is an
/// error naming it, or with `restart` a new random point from the same
/// stream, up to [`MAX_OPTIMIZE_RESTARTS`] times.
pub fn optimize(
    target: &dyn Target,
    init: &Init,
    settings: &OptimizeSettings,
    rng: &mut ChainRng,
) -> anyhow::Result<Optimum> {
    let ev = RefCell::new(Evaluator::new(target));
    let mut failures: Vec<String> = vec![];
    loop {
        let start = initial_state(init, &mut ev.borrow_mut(), rng)?;
        match lbfgs(&ev, start.q, settings.iterations) {
            Ok((q, lp, iterations, stop)) => {
                return Ok(Optimum {
                    q,
                    lp,
                    iterations,
                    gradients: ev.borrow().n_grad(),
                    restarts: failures.len() as u64,
                    failures: failures.clone(),
                    stop,
                })
            }
            Err(why) => {
                failures.push(why);
                let n = failures.len() as u64;
                let fixed =
                    matches!(init, Init::Point(_)) || matches!(init, Init::Radius(r) if *r == 0.0);
                if !settings.restart || fixed || n > MAX_OPTIMIZE_RESTARTS {
                    let tried = if n == 1 {
                        "the start".to_string()
                    } else {
                        format!("all {n} starts (the last)")
                    };
                    let hint = if settings.restart || fixed {
                        ""
                    } else {
                        "; `optimize(on_failure = restart)`, the default, tries new random starts"
                    };
                    anyhow::bail!(
                        "optimize: {tried} failed: {}{hint}",
                        failures.last().unwrap()
                    );
                }
            }
        }
    }
}

/// Where a chain starts: `init` itself without optimization, else the
/// optimum found from it (what `sampler test` and SBC use; `laplace sample`
/// also keeps the [`Optimum`] for its header).
pub fn start(
    target: &dyn Target,
    init: Init,
    settings: Option<&OptimizeSettings>,
    rng: &mut ChainRng,
    kernel: &mut dyn Kernel,
) -> anyhow::Result<Init> {
    Ok(match settings {
        Some(s) => {
            let o = optimize(target, &init, s, rng)?;
            if let Some(kind) = s.metric {
                let (_, warnings) = apply_init_metric(target, &o.q, kind, kernel)?;
                for w in warnings {
                    eprintln!("warning: {w}");
                }
            }
            Init::Point(o.q)
        }
        None => init,
    })
}

/// `-H` at an optimum, for `metric = hessian` (B1).
pub struct HessianMetric {
    /// `-H^-1`; `None` when `-H` is not positive definite.
    pub metric: Option<nalgebra::DMatrix<f64>>,
    /// Largest over smallest eigenvalue of `-H` (infinite or negative when
    /// it is not positive definite).
    pub condition: f64,
    /// What a user should hear: not positive definite, or ill-conditioned.
    pub warnings: Vec<String>,
}

/// `metric = hessian` (B1): the inverse metric `-H^-1`, H the Hessian of
/// `lp__` at `q` (by the target's Hessian: the model's `--hessian` mode),
/// from the eigendecomposition of `-H`. No metric, and a warning, when `-H`
/// is not positive definite there (a flat or saddle direction: a degenerate
/// mode); a warning when its condition number exceeds
/// [`MAX_METRIC_CONDITION`].
pub fn hessian_metric(target: &dyn Target, q: &[f64]) -> anyhow::Result<HessianMetric> {
    let n = target.dim();
    let (mut g, mut h) = (vec![0.0; n], vec![0.0; n * n]);
    target.log_density_hessian(q, &mut g, &mut h)?;
    let neg = nalgebra::DMatrix::from_row_slice(n, n, &h).map(|x| -x);
    let neg = (&neg + neg.transpose()) * 0.5;
    let eig = nalgebra::SymmetricEigen::new(neg);
    let (lo, hi) = eig
        .eigenvalues
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &l| {
            (lo.min(l), hi.max(l))
        });
    let condition = hi / lo;
    if lo.is_nan() || lo <= 0.0 || !condition.is_finite() {
        return Ok(HessianMetric {
            metric: None,
            condition,
            warnings: vec![format!(
                "init {{ metric = hessian }}: the Hessian at the optimum is not negative definite \
                 (smallest eigenvalue of -H: {lo:.3e}): a flat or saddle direction, as at a \
                 degenerate mode of a hierarchical model; this chain keeps the kernel's default \
                 metric"
            )],
        });
    }
    let mut warnings = vec![];
    if condition > MAX_METRIC_CONDITION {
        warnings.push(format!(
            "init {{ metric = hessian }}: the condition number of -H at the optimum is \
             {condition:.2e} (over {MAX_METRIC_CONDITION:e}): the metric is nearly singular, and \
             the posterior is likely far from Gaussian there (a degenerate mode?)"
        ));
    }
    let inv = nalgebra::DVector::from_iterator(n, eig.eigenvalues.iter().map(|l| 1.0 / l));
    let m =
        &eig.eigenvectors * nalgebra::DMatrix::from_diagonal(&inv) * eig.eigenvectors.transpose();
    Ok(HessianMetric {
        // Symmetric to the last bit, as a metric must be.
        metric: Some((&m + m.transpose()) * 0.5),
        condition,
        warnings,
    })
}

/// `init { metric = ... }` for one chain at its optimum `q`: install the
/// Hessian metric (kept, or adapted for `hessian_adapt`). Returns the CSV
/// header lines (without `# `) and the warnings to print.
pub fn apply_init_metric(
    target: &dyn Target,
    q: &[f64],
    kind: InitMetric,
    kernel: &mut dyn Kernel,
) -> anyhow::Result<(Vec<String>, Vec<String>)> {
    let h = hessian_metric(target, q)?;
    let how = match kind {
        InitMetric::Hessian => "kept: warmup adapts the step size only",
        InitMetric::HessianAdapt => "then adapted in warmup",
    };
    let mut lines = vec![match &h.metric {
        Some(m) => {
            install_metric(kernel, m.clone(), kind == InitMetric::HessianAdapt)?;
            format!(
                "laplace_init_metric = {} (-H^-1 at the optimum, {how}; condition number {:.3e})",
                kind.word(),
                h.condition
            )
        }
        None => format!(
            "laplace_init_metric = none ({} asked; -H not positive definite at the optimum: the \
             kernel's default metric)",
            kind.word()
        ),
    }];
    lines.extend(
        h.warnings
            .iter()
            .map(|w| format!("laplace_init_metric_warning = {w}")),
    );
    Ok((lines, h.warnings))
}

/// Set the dense inverse metric of every kernel in the tree that has one
/// over the whole model; an error when none does.
/// `adapt`: let warmup go on adapting it (`hessian_adapt`); otherwise the
/// metric is kept and only the step size adapts.
pub fn install_metric(
    kernel: &mut dyn Kernel,
    m: nalgebra::DMatrix<f64>,
    adapt: bool,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        kernel.set_dense_metrics(&m, adapt)? > 0,
        "init {{ metric = hessian; }} sets a dense metric, and `{}` has none over the whole \
         model: it needs a kernel on the whole model (`rest : ...`) with a `matrix[dim, dim]` \
         @adapt(metric)",
        kernel.name()
    );
    Ok(())
}

/// What the summaries say about an optimization-started run (B1): one
/// line, the same in `laplace-sample sample`, `sampler test` and
/// cmdlaplacer.
pub const ENSEMBLE_NOTE: &str = "note: the chains started at modes found by L-BFGS (init { \
optimize }): they are an ensemble of local explorations, and cross-chain R-hat is not \
meaningful for them (a high R-hat can mean the chains sit in different modes, not that they \
have not converged)";

/// `0`, or the number of failed starts redrawn and why each failed.
fn restarts_text(o: &Optimum) -> String {
    if o.failures.is_empty() {
        return "0".to_string();
    }
    format!("{} ({})", o.failures.len(), o.failures.join("; "))
}

/// The CSV header lines for one chain's optimum (`# laplace_...`), every
/// value written in full precision so equal runs give equal bytes.
pub fn header_lines(settings: &OptimizeSettings, o: &Optimum) -> Vec<String> {
    let q: Vec<String> = o.q.iter().map(|x| format!("{x:?}")).collect();
    vec![
        format!("laplace_init = {}", settings.text()),
        "laplace_ensemble = optimize (chains start at modes found by L-BFGS: cross-chain R-hat \
         is not meaningful)"
            .to_string(),
        format!("laplace_optimum_lp = {:?}", o.lp),
        format!(
            "laplace_optimum_iterations = {} ({}; {} gradient evaluations, failed starts included)",
            o.iterations, o.stop, o.gradients
        ),
        format!("laplace_optimum_restarts = {}", restarts_text(o)),
        format!("laplace_optimum_unconstrained = {}", q.join(",")),
    ]
}

#[cfg(test)]
mod hessian_metric_tests {
    use super::*;
    use crate::target::analytic::Gaussian;

    /// B1.3's check, analytically: on a correlated Gaussian the metric
    /// from the Hessian is the covariance, P^-1.
    #[test]
    fn hessian_metric_is_the_covariance() {
        let p = vec![
            vec![2.0, 0.6, 0.0],
            vec![0.6, 1.0, 0.3],
            vec![0.0, 0.3, 0.5],
        ];
        let t = Gaussian {
            precision: p.clone(),
        };
        let m = hessian_metric(&t, &[0.0; 3]).unwrap().metric.unwrap();
        let sigma = nalgebra::DMatrix::from_fn(3, 3, |i, j| p[i][j])
            .try_inverse()
            .unwrap();
        assert!((&m - &sigma).abs().max() < 1e-12, "{m} vs {sigma}");
        // Not negative definite: no metric.
        let bad = Gaussian {
            precision: vec![vec![-1.0, 0.0], vec![0.0, 1.0]],
        };
        assert!(hessian_metric(&bad, &[0.0; 2]).unwrap().metric.is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::chain_rng;
    use crate::target::analytic::DiagGaussian;

    fn settings(restart: bool) -> OptimizeSettings {
        OptimizeSettings {
            starts: None,
            iterations: DEFAULT_OPTIMIZE_ITERATIONS,
            restart,
            metric: None,
        }
    }

    #[test]
    fn the_standard_normal_optimum_is_zero() {
        let t = DiagGaussian::std_normal(5);
        for chain in 1..=4 {
            let o = optimize(
                &t,
                &Init::Radius(2.0),
                &settings(false),
                &mut chain_rng(7, chain),
            )
            .unwrap();
            assert!(o.q.iter().all(|x| x.abs() < 1e-6), "{:?}", o.q);
            assert!(o.lp.abs() < 1e-10, "{}", o.lp);
            assert_eq!(o.restarts, 0);
        }
    }

    #[test]
    fn same_seed_same_optimum_and_header() {
        let t = DiagGaussian::std_normal(3);
        let run = |seed| {
            optimize(
                &t,
                &Init::Radius(2.0),
                &settings(false),
                &mut chain_rng(seed, 1),
            )
            .unwrap()
        };
        assert_eq!(run(3), run(3));
        assert_eq!(
            header_lines(&settings(false), &run(3)),
            header_lines(&settings(false), &run(3))
        );
    }

    /// The start draws from the chain's stream exactly as a random init
    /// does, and the optimizer draws nothing: the kernel's stream afterwards
    /// is the same as without optimization.
    #[test]
    fn the_stream_after_optimizing_is_the_stream_after_a_random_init() {
        use rand::RngExt;
        let t = DiagGaussian::std_normal(4);
        let mut a = chain_rng(9, 2);
        optimize(&t, &Init::Radius(2.0), &settings(false), &mut a).unwrap();
        let mut b = chain_rng(9, 2);
        initial_state(&Init::Radius(2.0), &mut Evaluator::new(&t), &mut b).unwrap();
        assert_eq!(a.random::<u64>(), b.random::<u64>());
    }

    /// The suite's mixture_2 in closed form: half N(-2, I), half N(+2, I).
    struct Mixture;
    impl Target for Mixture {
        fn dim(&self) -> usize {
            2
        }
        fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> anyhow::Result<f64> {
            let la = -0.5 * q.iter().map(|x| (x + 2.0).powi(2)).sum::<f64>();
            let lb = -0.5 * q.iter().map(|x| (x - 2.0).powi(2)).sum::<f64>();
            let m = la.max(lb);
            let (wa, wb) = ((la - m).exp(), (lb - m).exp());
            let (pa, pb) = (wa / (wa + wb), wb / (wa + wb));
            for (gi, x) in g.iter_mut().zip(q) {
                *gi = -pa * (x + 2.0) - pb * (x - 2.0);
            }
            Ok(m + (0.5 * wa + 0.5 * wb).ln())
        }
    }

    /// The B1 check: on a multimodal target, different starts find
    /// different modes; each optimum is a mode; the same seed gives the same
    /// optima.
    #[test]
    fn different_starts_find_different_modes() {
        let optima = |seed| -> Vec<Vec<f64>> {
            (1..=8)
                .map(|c| {
                    optimize(
                        &Mixture,
                        &Init::Radius(2.0),
                        &settings(false),
                        &mut chain_rng(seed, c),
                    )
                    .unwrap()
                    .q
                })
                .collect()
        };
        let os = optima(11);
        let side = |q: &[f64]| q[0] + q[1] > 0.0;
        assert!(
            os.iter().any(|q| side(q)) && os.iter().any(|q| !side(q)),
            "{os:?}"
        );
        for q in &os {
            // A mode of the mixture: the gradient vanishes there.
            let mut g = vec![0.0; 2];
            Mixture.log_density_gradient(q, &mut g).unwrap();
            assert!(g.iter().all(|x| x.abs() < 1e-6), "{q:?}: {g:?}");
            let s = if side(q) { 2.0 } else { -2.0 };
            assert!(q.iter().all(|x| (x - s).abs() < 1e-3), "{q:?}");
        }
        assert_eq!(os, optima(11));
    }

    /// B1 review: the header records redrawn starts, and why each failed.
    #[test]
    fn the_header_records_restarts() {
        let o = |failures: Vec<String>| Optimum {
            q: vec![0.0],
            lp: 0.0,
            iterations: 3,
            gradients: 9,
            restarts: failures.len() as u64,
            failures,
            stop: "converged",
        };
        let line = |o: &Optimum| {
            header_lines(&settings(true), o)
                .into_iter()
                .find(|l| l.starts_with("laplace_optimum_restarts = "))
                .unwrap()
        };
        assert_eq!(line(&o(vec![])), "laplace_optimum_restarts = 0");
        assert_eq!(
            line(&o(vec!["a".into(), "b".into()])),
            "laplace_optimum_restarts = 2 (a; b)"
        );
        assert_eq!(MAX_OPTIMIZE_RESTARTS, 3);
    }

    #[test]
    fn iteration_cap_fails_the_start_and_restart_is_bounded() {
        let t = DiagGaussian {
            mu: vec![0.0; 20],
            sd: (1..=20).map(|i| (i as f64).powi(3)).collect(),
        };
        let s = OptimizeSettings {
            iterations: 1,
            ..settings(false)
        };
        let e = optimize(&t, &Init::Radius(2.0), &s, &mut chain_rng(1, 1)).unwrap_err();
        let e = e.to_string();
        assert!(
            e.contains("the start failed") && e.contains("did not converge in 1 iterations"),
            "{e}"
        );
        assert!(e.contains("on_failure = restart"), "{e}");
        let s = OptimizeSettings { restart: true, ..s };
        let e = optimize(&t, &Init::Radius(2.0), &s, &mut chain_rng(1, 1)).unwrap_err();
        assert!(
            e.to_string().contains("all 4 starts (the last) failed"),
            "{e}"
        );
    }
}
