//! The `Kernel` trait: one MCMC transition, plus the hooks adaptation needs.

use rand::rngs::ChaCha8Rng;
use rand::RngExt;

use crate::state::{ChainState, Evaluator};

/// The per-chain random stream. Every random number a kernel uses comes from
/// here, in an order the kernel documents (Phase 2 equivalence tests replay
/// it draw for draw).
pub type ChainRng = ChaCha8Rng;

/// What one step reports. These are the kernel's *statistics*: every field
/// that does not apply to a kernel is `None` and is written to the CSV as
/// `NaN` (Q4: `0` would falsely claim "checked, none found").
///
/// The plan's "Stats type" is this struct rather than an associated type, so
/// that `Box<dyn Kernel>` works: Phase 3 composes kernels chosen at run time.
/// Kernel-specific numbers go in `extra`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepInfo {
    /// Acceptance probability of this step (`accept_stat__`).
    pub accept_prob: Option<f64>,
    /// Real gradient evaluations this step (`n_grad__`).
    pub n_grad: u64,
    /// Real density-only evaluations this step (`n_logp__`).
    pub n_logp: u64,
    /// Hessian and Hessian-vector evaluations this step (`n_hess__`, a
    /// column only for samplers that can make them).
    pub n_hess: u64,
    pub divergent: Option<bool>,
    /// Hamiltonian at the returned state (`energy__`).
    pub energy: Option<f64>,
    pub treedepth: Option<u64>,
    pub n_leapfrog: Option<u64>,
    pub extra: Vec<(&'static str, f64)>,
    /// `stat("name", v)` values a `.lapis` step reported (E3), in first-
    /// report order, one per name (the last value reported).
    pub stats: Vec<(String, f64)>,
    /// Per-block statistics of a composite step (Phase 3), in the order the
    /// blocks were updated; empty for a kernel on the whole model.
    pub blocks: Vec<BlockInfo>,
}

/// One block update inside a composite step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlockInfo {
    pub label: String,
    /// The block kernel's own statistics (its `blocks` is empty).
    pub info: StepInfo,
    /// The block kernel's step size when it ran.
    pub step_size: Option<f64>,
}

/// Which tuning values `adapt()` can drive.
#[derive(Clone, Debug, PartialEq)]
pub struct Adaptable {
    pub step_size: bool,
    pub metric: bool,
    /// The metric is dense (a `matrix[dim, dim]` @adapt(metric)): adapted
    /// to the warmup covariance rather than the per-coordinate variance.
    pub dense_metric: bool,
    /// `@adapt(trajectory_length, from = "ess", factor = x)` (E6): the
    /// factor. Set from the ESS of the last warmup draws.
    pub trajectory_length: Option<f64>,
    /// Why neither, for the error `adapt()` gives.
    pub missing: String,
}

impl Adaptable {
    pub fn both() -> Self {
        Self {
            step_size: true,
            metric: true,
            dense_metric: false,
            trajectory_length: None,
            missing: String::new(),
        }
    }
    pub fn none(why: &str) -> Self {
        Self {
            step_size: false,
            metric: false,
            dense_metric: false,
            trajectory_length: None,
            missing: why.to_string(),
        }
    }
}

/// The values adaptation may change. Named after the `@adapt` tags of the
/// Phase 2 kernel language (`step_size`, `metric`).
#[derive(Clone, Debug, PartialEq)]
pub struct Tuning {
    pub step_size: Option<f64>,
    /// The inverse metric: diagonal (per-coordinate variance scale) or
    /// dense (a covariance).
    pub inv_metric: Option<InvMetric>,
}

/// An inverse metric. The built-in Rust kernels take only [`InvMetric::Diag`];
/// a `.lapis` takes whichever its `@adapt(metric)` declares (E1).
#[derive(Clone, Debug, PartialEq)]
pub enum InvMetric {
    Diag(Vec<f64>),
    /// Symmetric positive definite, `dim` x `dim`.
    Dense(nalgebra::DMatrix<f64>),
}

impl InvMetric {
    /// The diagonal values, for a kernel that has only a diagonal metric;
    /// an error naming `kernel` for a dense one.
    pub fn diag(&self, kernel: &str) -> anyhow::Result<&[f64]> {
        match self {
            InvMetric::Diag(v) => Ok(v),
            InvMetric::Dense(_) => anyhow::bail!(
                "{kernel} has a diagonal metric only; a dense metric needs a .lapis \
                 that tags a matrix[dim, dim] @adapt(metric)"
            ),
        }
    }
}

/// A node of a kernel tree that the population runner (C2) needs to
/// reach: an `adapt()` wrapper (shared adaptation), or an interpreted
/// kernel (the population context).
pub enum Node<'a> {
    Adapt(&'a mut crate::adapt::Adapt),
    Interpreted(&'a mut crate::lapis::kernel::InterpretedKernel),
}

/// Not `Send`: a kernel is built and used inside its own chain's thread
/// (nuts-rs chains are `!Send`).
pub trait Kernel {
    /// Call `f` on every [`Node`] of this kernel tree, in tree order
    /// (combinators forward to their children in order). Default: a leaf
    /// that is neither.
    fn visit(&mut self, _f: &mut dyn FnMut(Node<'_>)) {}

    /// Name used on the command line and in the CSV provenance line.
    fn name(&self) -> &'static str;

    /// The kernel's own source text, hashed into the CSV provenance line
    /// ("no hidden behaviour": every kernel that ran is readable source).
    fn source(&self) -> std::borrow::Cow<'static, str>;

    /// The version recorded in the provenance line: the laplace-sample
    /// version for built-ins, `local` for a `.lapis` file.
    fn version(&self) -> String {
        crate::VERSION.to_string()
    }

    /// Called once, after the initial state is set and before the first step.
    fn init(
        &mut self,
        _state: &ChainState,
        _ev: &mut Evaluator,
        _rng: &mut ChainRng,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    /// One transition. Must leave `state` consistent (see [`ChainState`]).
    fn step(
        &mut self,
        state: &mut ChainState,
        ev: &mut Evaluator,
        rng: &mut ChainRng,
    ) -> anyhow::Result<StepInfo>;

    fn tuning(&self) -> Tuning;
    /// `tuning().step_size`, for the callers that ask before every step. A
    /// kernel with a metric implements it, so the metric is not copied.
    fn step_size(&self) -> Option<f64> {
        self.tuning().step_size
    }
    fn set_tuning(&mut self, tuning: &Tuning) -> anyhow::Result<()>;

    /// True when the kernel runs its own warmup adaptation (nuts-rs) and the
    /// runner must not wrap it in [`crate::adapt::Adapter`].
    fn adapts_itself(&self) -> bool {
        false
    }

    /// What `adapt()` may tune on this kernel. Default: nothing, with the
    /// reason `adapt()` reports.
    fn adaptable(&self) -> Adaptable {
        Adaptable::none(&format!(
            "{} exposes no step size or metric to adapt",
            self.name()
        ))
    }

    /// The acceptance rate `adapt()` aims for when the sampler gives none.
    fn default_target_accept(&self) -> Option<f64> {
        None
    }

    /// What `adapt()` steers the step size toward when the sampler gives
    /// no target (E3). Default: the acceptance rate, at
    /// [`Kernel::default_target_accept`].
    fn adapt_objective(&self) -> Option<crate::adapt::Objective> {
        self.default_target_accept()
            .map(crate::adapt::Objective::accept)
    }

    /// Called exactly once, after the last warmup step and before the first
    /// saved one. Adaptation freezes here; combinators pass it on.
    fn end_warmup(&mut self) -> anyhow::Result<()> {
        Ok(())
    }

    /// The trajectory length L (E6, a `.lapis`'s
    /// `@adapt(trajectory_length)` value); `None` for a kernel without one.
    fn trajectory_length(&self) -> Option<f64> {
        None
    }

    /// Set L. Only called on a kernel whose [`Kernel::adaptable`] says it
    /// has one.
    fn set_trajectory_length(&mut self, _l: f64) -> anyhow::Result<()> {
        anyhow::bail!("{} has no trajectory length to set", self.name())
    }

    /// B1 `metric = hessian`: set `m` as the inverse metric of every
    /// component whose metric is dense and `m`-sized (a kernel on the whole
    /// model); the number set. `adapt = false`: an [`crate::adapt::Adapt`]
    /// around such a component stops adapting its metric (the step size
    /// still adapts).
    fn set_dense_metrics(
        &mut self,
        m: &nalgebra::DMatrix<f64>,
        adapt: bool,
    ) -> anyhow::Result<usize> {
        let _ = adapt;
        match self.tuning().inv_metric {
            Some(InvMetric::Dense(old)) if old.nrows() == m.nrows() => {
                self.set_tuning(&Tuning {
                    step_size: None,
                    inv_metric: Some(InvMetric::Dense(m.clone())),
                })?;
                Ok(1)
            }
            _ => Ok(0),
        }
    }

    /// Every component's trajectory length, with its path in the kernel tree
    /// (as [`Kernel::tunings`]); empty when none has one.
    fn lengths(&self) -> Vec<(String, f64)> {
        self.trajectory_length()
            .map(|l| vec![(self.name().to_string(), l)])
            .unwrap_or_default()
    }

    /// Every component's tuning, each with its path in the kernel tree
    /// (`seq[1]/on(beta)/mala`). The "never re-tune after warmup" tests
    /// compare this at every saved iteration.
    fn tunings(&self) -> Vec<(String, Tuning)> {
        vec![(self.name().to_string(), self.tuning())]
    }
}

/// The Metropolis–Hastings accept step shared by every proposal kernel.
///
/// RNG: draws **exactly one** `f64` uniform on `[0, 1)` (`rng.random::<f64>()`),
/// always, even when `log_alpha >= 0`, so the stream position after a step
/// never depends on the outcome. Accept iff `ln(u) < log_alpha`. A NaN
/// `log_alpha` rejects.
///
/// Returns `(accepted, accept_prob)` with `accept_prob = min(1, exp(log_alpha))`
/// (0 for NaN).
pub fn mh_accept(log_alpha: f64, rng: &mut ChainRng) -> (bool, f64) {
    mh_decide(log_alpha, rng.random())
}

/// [`mh_accept`] with its uniform `u` given.
pub fn mh_decide(log_alpha: f64, u: f64) -> (bool, f64) {
    if log_alpha.is_nan() {
        return (false, 0.0);
    }
    (u.ln() < log_alpha, log_alpha.min(0.0).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn mh_accept_always_consumes_one_uniform() {
        for la in [f64::NAN, -1e300, -0.5, 0.0, 3.0, f64::INFINITY] {
            let mut a = ChainRng::seed_from_u64(1);
            let mut b = ChainRng::seed_from_u64(1);
            mh_accept(la, &mut a);
            let _: f64 = b.random();
            let x: f64 = a.random();
            let y: f64 = b.random();
            assert_eq!(x, y, "log_alpha = {la}");
        }
    }

    #[test]
    fn mh_accept_probability() {
        let mut r = ChainRng::seed_from_u64(1);
        assert_eq!(mh_accept(2.0, &mut r), (true, 1.0));
        assert_eq!(mh_accept(f64::NAN, &mut r), (false, 0.0));
        assert_eq!(mh_accept(f64::NEG_INFINITY, &mut r), (false, 0.0));
        let (_, p) = mh_accept((0.25f64).ln(), &mut r);
        assert!((p - 0.25).abs() < 1e-15);
    }
}

/// Evaluation counters at the start of a step; [`Cost::since`] turns them
/// into the step's `n_grad`/`n_logp`.
#[derive(Clone, Copy, Debug)]
pub struct Cost {
    n_grad: u64,
    n_logp: u64,
    n_hess: u64,
}

impl Cost {
    pub fn now(ev: &crate::state::Evaluator) -> Self {
        Self {
            n_grad: ev.n_grad(),
            n_logp: ev.n_logp(),
            n_hess: ev.n_hess(),
        }
    }

    /// A [`StepInfo`] holding the evaluations made since `self`.
    pub fn since(self, ev: &crate::state::Evaluator) -> StepInfo {
        StepInfo {
            n_grad: ev.n_grad() - self.n_grad,
            n_logp: ev.n_logp() - self.n_logp,
            n_hess: ev.n_hess() - self.n_hess,
            ..Default::default()
        }
    }
}
