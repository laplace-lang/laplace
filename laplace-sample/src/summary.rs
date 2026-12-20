//! What `laplace sample` says about a finished run (S14): one line of
//! numbers, and warnings at Stan's thresholds.
//!
//! - R-hat is the rank-normalised split R-hat, ESS the bulk and tail ESS
//!   ([`crate::diagnostics`], `posterior`'s definitions), over `lp__` and
//!   every saved variable. A constant quantity has neither and is left
//!   out; so is one with a value that is not finite, which is counted.
//! - A population run's chains are not independent: it gets nested R-hat
//!   and the population ESS instead, with their own threshold.
//! - Chains started at their own optima are an ensemble: R-hat and ESS are
//!   shown, but do not warn ([`crate::optimize::ENSEMBLE_NOTE`] says why).
//! - Divergences and tree-depth hits are counted in the saved draws, where
//!   the sampler reports them.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::diagnostics as diag;
use crate::output::Run;

/// ESS below this many per chain is a warning.
pub const MIN_ESS_PER_CHAIN: f64 = 100.0;
/// Fewer saved draws per chain than this say nothing about convergence.
pub const MIN_DRAWS: usize = 6;

/// What the numbers need to know besides the draws.
#[derive(Clone, Debug, Default)]
pub struct Context {
    /// Chains started at their own optima.
    pub ensemble: bool,
    /// NUTS's tree-depth limit, by the column that reports the depth.
    pub max_depth: Vec<(String, u64)>,
}

#[derive(Clone, Debug, PartialEq)]
struct Quantity {
    name: String,
    rhat: f64,
    /// Above this, `rhat` is a warning.
    rhat_max: f64,
    bulk: f64,
    /// `NaN` where it does not apply.
    tail: f64,
}

#[derive(Clone, Debug)]
pub struct Summary {
    quantities: Vec<Quantity>,
    /// Quantities left out: some draw is not finite.
    not_finite: usize,
    /// Independent units: chains, or populations.
    units: usize,
    population: bool,
    ensemble: bool,
    draws_per_chain: usize,
    total_draws: usize,
    divergent: Option<usize>,
    at_max_depth: Option<usize>,
}

impl Summary {
    pub fn of(run: &Run, context: &Context) -> Self {
        let chains = &run.chains;
        let first = &chains[0];
        let draws = first.draws();
        let lp = first.find("lp__");
        let columns: Vec<usize> = lp
            .into_iter()
            .chain(first.sampler_columns..first.columns.len())
            .collect();
        let enough = draws >= MIN_DRAWS && chains.iter().all(|c| c.draws() == draws);
        let results: Mutex<Vec<(usize, Option<Quantity>)>> = Mutex::default();
        let not_finite = AtomicUsize::new(0);
        let next = AtomicUsize::new(0);
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(columns.len());
        if enough {
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&at) = columns.get(i) else { break };
                        let x: Vec<Vec<f64>> =
                            chains.iter().map(|c| c.column(at).collect()).collect();
                        if x.iter().flatten().any(|v| !v.is_finite()) {
                            not_finite.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let q = quantity(&first.columns[at], x, run.populations);
                        results.lock().unwrap().push((i, q));
                    });
                }
            });
        }
        let mut results = results.into_inner().unwrap();
        results.sort_by_key(|(i, _)| *i);
        // Counts over the saved draws of every chain; `None` when no chain
        // reports the column.
        let count = |columns: &[(String, f64)]| -> Option<usize> {
            let mut reported = false;
            let mut n = 0;
            for c in chains {
                let at: Vec<(usize, f64)> = columns
                    .iter()
                    .filter_map(|(name, least)| Some((c.find(name)?, *least)))
                    .collect();
                for row in c.values.chunks(c.columns.len().max(1)) {
                    reported |= at.iter().any(|(k, _)| !row[*k].is_nan());
                    n += usize::from(at.iter().any(|(k, least)| row[*k] >= *least));
                }
            }
            reported.then_some(n)
        };
        let depths: Vec<(String, f64)> = context
            .max_depth
            .iter()
            .map(|(c, d)| (c.clone(), *d as f64))
            .collect();
        Summary {
            quantities: results.into_iter().filter_map(|(_, q)| q).collect(),
            not_finite: not_finite.into_inner(),
            units: run.populations.unwrap_or(chains.len()),
            population: run.populations.is_some(),
            ensemble: context.ensemble,
            draws_per_chain: draws,
            total_draws: chains.iter().map(|c| c.draws()).sum(),
            divergent: count(&[("divergent__".to_string(), 1.0)]),
            at_max_depth: count(&depths),
        }
    }

    /// The line of numbers.
    pub fn line(&self) -> String {
        let mut parts = vec![];
        if self.draws_per_chain < MIN_DRAWS {
            parts.push(format!(
                "R-hat and ESS need at least {MIN_DRAWS} saved draws per chain"
            ));
        } else {
            let (nested, of) = if self.population {
                ("nested ", "population ")
            } else {
                ("", "")
            };
            // The extreme of one number over the quantities that have it.
            let extreme = |f: fn(&Quantity) -> f64, largest: bool| {
                let beats = |a: f64, b: f64| if largest { a > b } else { a < b };
                self.quantities
                    .iter()
                    .filter(|q| !f(q).is_nan())
                    .reduce(|a, b| if beats(f(b), f(a)) { b } else { a })
                    .map(|q| (f(q), q.name.as_str()))
            };
            if let Some((r, name)) = extreme(|q| q.rhat, true) {
                parts.push(format!("max {nested}R-hat {r:.3} ({name})"));
            }
            if let Some((e, name)) = extreme(|q| q.bulk, false) {
                let mut ess = format!("min {of}ESS bulk {e:.0} ({name})");
                if let Some((t, name)) = extreme(|q| q.tail, false) {
                    ess += &format!(", tail {t:.0} ({name})");
                }
                parts.push(ess);
            }
        }
        if let Some(n) = self.divergent {
            parts.push(format!("{n} divergent"));
        }
        if let Some(n) = self.at_max_depth {
            parts.push(format!("{n} at max tree depth"));
        }
        if self.not_finite > 0 {
            parts.push(format!("{} left out (not finite)", self.not_finite));
        }
        if parts.is_empty() {
            parts.push("every saved quantity is constant".to_string());
        }
        format!("summary: {}", parts.join("; "))
    }

    pub fn warnings(&self) -> Vec<String> {
        let mut out = vec![];
        let (unit, nested) = if self.population {
            ("population", "nested ")
        } else {
            ("chain", "")
        };
        let total = self.quantities.len();
        if !self.ensemble {
            let high: Vec<&Quantity> = self
                .quantities
                .iter()
                .filter(|q| q.rhat > q.rhat_max)
                .collect();
            if let Some(worst) = high.iter().max_by(|a, b| a.rhat.total_cmp(&b.rhat)) {
                out.push(format!(
                    "{nested}R-hat is above {} for {} of {total} quantities (worst: {}, {:.3}): \
                     the {unit}s have not mixed, so do not use the draws yet. help: a longer \
                     warmup and more draws; if it stays high, look for separate modes or a \
                     parameterisation the sampler finds hard",
                    trimmed(worst.rhat_max),
                    high.len(),
                    worst.name,
                    worst.rhat,
                ));
            }
            let needed = MIN_ESS_PER_CHAIN * self.units as f64;
            let least = |q: &Quantity| if q.tail < q.bulk { q.tail } else { q.bulk };
            let low: Vec<&Quantity> = self
                .quantities
                .iter()
                .filter(|q| least(q) < needed)
                .collect();
            if let Some(worst) = low.iter().min_by(|a, b| least(a).total_cmp(&least(b))) {
                out.push(format!(
                    "ESS is below {MIN_ESS_PER_CHAIN} per {unit} ({needed}) for {} of {total} \
                     quantities (lowest: {}, {:.0}): their estimates are uncertain. help: more \
                     draws",
                    low.len(),
                    worst.name,
                    least(worst),
                ));
            }
        }
        if let Some(n) = self.divergent.filter(|n| *n > 0) {
            out.push(format!(
                "{n} of {} saved draws ended in a divergence: the sampler may have missed \
                 part of the posterior, and the estimates be biased. help: a higher target_accept \
                 (--set target_accept=0.95), or a non-centred parameterisation",
                self.total_draws
            ));
        }
        out
    }
}

/// `1.01`, `1.0049`: a threshold without trailing zeros.
fn trimmed(x: f64) -> String {
    format!("{x:.4}").trim_end_matches('0').to_string()
}

/// `None` for a constant.
fn quantity(name: &str, x: Vec<Vec<f64>>, populations: Option<usize>) -> Option<Quantity> {
    let one = x[0][0];
    if x.iter().flatten().all(|v| *v == one) {
        return None;
    }
    let name = name.to_string();
    let Some(k) = populations else {
        return Some(Quantity {
            name,
            rhat: diag::rhat(&x),
            rhat_max: diag::MAX_RHAT,
            bulk: diag::ess_bulk(&x),
            tail: diag::ess_tail(&x),
        });
    };
    let members = x.len() / k;
    let draws = x[0].len();
    let pops: Vec<Vec<Vec<f64>>> = x.chunks(members).map(<[_]>::to_vec).collect();
    Some(Quantity {
        name,
        rhat: diag::nested_rhat(&pops),
        rhat_max: diag::nested_rhat_threshold(
            members,
            draws,
            &diag::population_ess_each(&pops),
            diag::MIN_ESS_BULK,
        ),
        bulk: diag::population_ess(&pops),
        tail: f64::NAN,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::Chain;
    use rand::{Rng, RngExt, SeedableRng};

    /// `n` chains of 400 draws of `x ~ uniform`, chain c shifted by
    /// `shift * c`, plus a constant and a column that is NaN once.
    fn run(n: u64, shift: f64, divergent: &str) -> Run {
        let chains = (0..n)
            .map(|c| {
                let mut rng = rand::rngs::ChaCha8Rng::seed_from_u64(c);
                let mut text = String::from("lp__,divergent__,treedepth__,x,one,gap\n");
                for i in 0..400 {
                    let u: f64 = uniform(&mut rng);
                    let v: f64 = uniform(&mut rng);
                    text += &format!(
                        "{u},{divergent},{},{},1,{}\n",
                        3 + i % 8,
                        v + shift * c as f64,
                        if i == 7 { "NaN" } else { "0.5" }
                    );
                }
                Chain::from_csv(&format!("m-{c}.csv"), &text)
            })
            .collect();
        Run {
            files: vec![],
            chains,
            populations: None,
        }
    }

    fn uniform(rng: &mut impl Rng) -> f64 {
        rng.random::<f64>()
    }

    #[test]
    fn a_good_run_is_one_line_and_no_warning() {
        let context = Context {
            ensemble: false,
            max_depth: vec![("treedepth__".into(), 10)],
        };
        let s = Summary::of(&run(4, 0.0, "0"), &context);
        let line = s.line();
        assert!(line.starts_with("summary: max R-hat 1.0"), "{line}");
        assert!(line.contains("; min ESS bulk "), "{line}");
        assert!(line.contains(", tail "), "{line}");
        // Depths run 3..=10: one draw in eight is at the limit.
        assert!(
            line.ends_with("; 0 divergent; 200 at max tree depth; 1 left out (not finite)"),
            "{line}"
        );
        assert_eq!(s.warnings(), Vec::<String>::new());
    }

    #[test]
    fn chains_that_disagree_or_diverge_warn() {
        let s = Summary::of(&run(4, 3.0, "1"), &Context::default());
        let w = s.warnings();
        assert_eq!(w.len(), 3, "{w:?}");
        assert!(
            w[0].starts_with("R-hat is above 1.01 for 1 of 2 quantities (worst: x, "),
            "{}",
            w[0]
        );
        assert!(
            w[1].starts_with("ESS is below 100 per chain (400) for 1 of 2"),
            "{}",
            w[1]
        );
        assert!(w[2].starts_with("1600 of 1600 saved draws"), "{}", w[2]);
        // An ensemble of optima: only the divergences.
        let ensemble = Context {
            ensemble: true,
            ..Default::default()
        };
        assert_eq!(
            Summary::of(&run(4, 3.0, "1"), &ensemble).warnings().len(),
            1
        );
    }

    #[test]
    fn a_sampler_without_divergences_does_not_mention_them() {
        let line = Summary::of(&run(2, 0.0, "NaN"), &Context::default()).line();
        assert!(
            !line.contains("divergent") && !line.contains("depth"),
            "{line}"
        );
    }

    #[test]
    fn a_population_run_compares_populations() {
        let mut r = run(8, 0.0, "NaN");
        r.populations = Some(2);
        let line = Summary::of(&r, &Context::default()).line();
        assert!(line.contains("max nested R-hat "), "{line}");
        assert!(line.contains("min population ESS bulk "), "{line}");
        assert!(!line.contains("tail"), "{line}");
    }

    #[test]
    fn too_few_draws_say_so() {
        let r = Run {
            files: vec![],
            chains: vec![Chain::from_csv("m", "lp__,x\n1,2\n2,3\n")],
            populations: None,
        };
        let s = Summary::of(&r, &Context::default());
        assert!(s.line().contains("at least 6 saved draws"), "{}", s.line());
        assert!(s.warnings().is_empty());
    }
}
