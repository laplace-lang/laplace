//! Checks on a finished run's draws, for every backend and sampler.
//!
//! A sampler can go wrong in ways that leave a normal-looking file behind:
//! a chain that drifts to 1e154 (rough edge 60), or a chain or population
//! member that never moves (rough edge 57). Neither is visible without
//! reading the numbers, so `laplace sample` looks at the saved ones once
//! the files are written, and says so.
//!
//! - **Absurd values are an error.** A non-finite `lp__`, or any value
//!   beyond [`ABSURD`], means the draws describe no posterior. The files
//!   stay on disk for inspection, but the command fails.
//! - **A chain that (almost) never moved is a warning.** A kept draw "moved"
//!   when its `lp__` differs from the draw before it. Fewer than
//!   [`MIN_MOVED`] of the kept draws moving is reported, with the chains'
//!   numbers. It is a warning, not an error: such a chain is useless, but
//!   the others may be fine.

use crate::output::Chain;

/// Larger than any value a posterior can sensibly hold.
pub const ABSURD: f64 = 1e100;

/// The share of kept draws that must move for a chain to count as moving.
pub const MIN_MOVED: f64 = 0.01;

/// What one chain showed.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainHealth {
    /// For messages: the CSV's file name, or `chain 2`.
    pub label: String,
    /// Kept draws.
    pub draws: usize,
    /// Kept draws whose `lp__` differs from the previous kept draw.
    pub moved: usize,
    /// The first absurd value: (column, draw (1-based), value).
    pub absurd: Option<(String, usize, f64)>,
}

impl ChainHealth {
    pub fn frozen(&self) -> bool {
        self.draws >= 2 && (self.moved as f64) < MIN_MOVED * (self.draws - 1) as f64
    }
}

/// Look at one chain.
pub fn read(chain: &Chain) -> ChainHealth {
    let lp = chain.find("lp__");
    // The sampler's own columns are counts and statistics, not values of
    // the model; only `lp__` among them is checked.
    let checked: Vec<usize> = lp
        .into_iter()
        .chain(chain.sampler_columns..chain.columns.len())
        .collect();
    let mut absurd = None;
    for (draw, row) in chain.values.chunks(chain.columns.len().max(1)).enumerate() {
        for &k in &checked {
            let v = row[k];
            let bad = if Some(k) == lp {
                !v.is_finite() || v.abs() > ABSURD
            } else {
                v.is_finite() && v.abs() > ABSURD
            };
            if bad && absurd.is_none() {
                absurd = Some((chain.columns[k].clone(), draw + 1, v));
            }
        }
    }
    let lps: Vec<f64> = lp.map_or(vec![], |k| chain.column(k).collect());
    ChainHealth {
        label: chain.label.clone(),
        draws: chain.draws(),
        moved: lps.windows(2).filter(|w| w[0] != w[1]).count(),
        absurd,
    }
}

/// Check every chain. `Err` for absurd values; `Ok(warnings)` otherwise.
/// `population`: the chains are population members, so the help can name
/// the setting that usually frees a stuck member.
pub fn check(chains: &[Chain], population: bool) -> anyhow::Result<Vec<String>> {
    let healths: Vec<ChainHealth> = chains.iter().map(read).collect();
    evaluate(&healths, population)
}

/// [`check`] on already-read chains (pure; unit-tested).
pub fn evaluate(healths: &[ChainHealth], population: bool) -> anyhow::Result<Vec<String>> {
    let bad: Vec<String> = healths
        .iter()
        .filter_map(|h| {
            h.absurd
                .as_ref()
                .map(|(col, draw, v)| format!("{}: `{col}` = {v:e} at draw {draw}", h.label))
        })
        .collect();
    if !bad.is_empty() {
        anyhow::bail!(
            "the sampler diverged: {} of {} chain(s) hold values no posterior can have\n  {}\n\
             The draws are written, but they are not usable. help: a smaller step \
             size, a longer warmup, or a different kernel; for a stochastic-gradient kernel, a \
             smaller `noise`",
            bad.len(),
            healths.len(),
            bad.join("\n  ")
        );
    }
    let frozen: Vec<&ChainHealth> = healths.iter().filter(|h| h.frozen()).collect();
    let mut warnings = vec![];
    if !frozen.is_empty() {
        let what = if population { "member(s)" } else { "chain(s)" };
        let list = frozen
            .iter()
            .map(|h| format!("{} (moved in {} of {} draws)", h.label, h.moved, h.draws))
            .collect::<Vec<_>>()
            .join(", ");
        let help = if population {
            "these members' draws are not from the posterior, and they bias every summary that \
             pools them. help: with `population { adapt = shared; }` one step size serves every \
             member, which can be wrong for a member far from the rest; try `adapt = per_member`"
        } else {
            "these chains' draws are not from the posterior. help: a smaller step size or a \
             longer warmup; drop these chains before summarising"
        };
        warnings.push(format!(
            "{} of {} {what} (almost) never moved: {list}. {help}",
            frozen.len(),
            healths.len()
        ));
    }
    Ok(warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_healthy_chain_passes_silently() {
        let p = Chain::from_csv(
            "m-1.csv",
            "# comment\nlp__,accept_stat__,x\n-1.0,0.9,0.1\n-1.2,0.9,0.3\n-0.9,0.8,-0.2\n",
        );
        assert_eq!(check(&[p], false).unwrap(), Vec::<String>::new());
    }

    #[test]
    fn an_absurd_value_is_an_error_naming_chain_column_and_draw() {
        let ok = Chain::from_csv("m-1.csv", "lp__,x\n-1,0.1\n-2,0.2\n");
        let bad = Chain::from_csv("m-2.csv", "lp__,x\n-1,0.1\n-2,3e154\n");
        let err = check(&[ok, bad], false).unwrap_err().to_string();
        assert!(err.contains("1 of 2 chain(s)"), "{err}");
        assert!(err.contains("m-2.csv: `x` = 3e154 at draw 2"), "{err}");
    }

    #[test]
    fn a_non_finite_lp_is_an_error() {
        let p = Chain::from_csv("m-1.csv", "lp__,x\n-1,0.1\n-inf,0.2\n");
        assert!(check(&[p], false).is_err());
    }

    #[test]
    fn a_nan_in_a_sampler_column_or_a_generated_quantity_is_not_an_error() {
        // `accept_stat__` is NaN for kernels it does not apply to, and a
        // generated quantity may be -inf (a log of 0).
        let p = Chain::from_csv(
            "m-1.csv",
            "lp__,accept_stat__,ll\n-1,NaN,-inf\n-2,NaN,-inf\n",
        );
        assert_eq!(check(&[p], false).unwrap(), Vec::<String>::new());
    }

    #[test]
    fn a_chain_that_never_moves_is_a_warning() {
        let mut body = "lp__,x\n".to_string();
        for _ in 0..200 {
            body.push_str("-3.5,1.0\n");
        }
        let frozen = Chain::from_csv("m-2.csv", &body);
        let fine = Chain::from_csv("m-1.csv", "lp__,x\n-1,0.1\n-2,0.2\n-1.5,0.3\n");
        let w = check(&[fine.clone(), frozen.clone()], false).unwrap();
        assert_eq!(w.len(), 1);
        assert!(w[0].contains("1 of 2 chain(s)"), "{}", w[0]);
        assert!(
            w[0].contains("m-2.csv (moved in 0 of 200 draws)"),
            "{}",
            w[0]
        );
        let w = check(&[fine, frozen], true).unwrap();
        assert!(
            w[0].contains("member(s)") && w[0].contains("adapt = per_member"),
            "{}",
            w[0]
        );
    }
}
