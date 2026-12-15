//! Checks on a finished run's CSV files, for every backend and sampler.
//!
//! A sampler can go wrong in ways that leave a normal-looking CSV behind:
//! a chain that drifts to 1e154 (rough edge 60), or a chain or population
//! member that never moves (rough edge 57). Neither is visible without
//! reading the numbers, so `laplace sample` reads them once the files are
//! written, and says so.
//!
//! - **Absurd values are an error.** A non-finite `lp__`, or any value
//!   beyond [`ABSURD`], means the draws describe no posterior. The files
//!   stay on disk for inspection, but the command fails.
//! - **A chain that (almost) never moved is a warning.** A kept draw "moved"
//!   when its `lp__` differs from the draw before it. Fewer than
//!   [`MIN_MOVED`] of the kept draws moving is reported, with the chains'
//!   numbers. It is a warning, not an error: such a chain is useless, but
//!   the others may be fine.

use std::path::{Path, PathBuf};

/// Larger than any value a posterior can sensibly hold.
pub const ABSURD: f64 = 1e100;

/// The share of kept draws that must move for a chain to count as moving.
pub const MIN_MOVED: f64 = 0.01;

/// What one CSV file showed.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainHealth {
    pub path: PathBuf,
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

/// Read one CSV written by `laplace-sample`.
pub fn read(path: &Path) -> anyhow::Result<ChainHealth> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty());
    let Some(head) = lines.next() else {
        return Ok(ChainHealth {
            path: path.to_path_buf(),
            draws: 0,
            moved: 0,
            absurd: None,
        });
    };
    let head: Vec<&str> = head.split(',').collect();
    let lp = head.iter().position(|h| *h == "lp__");
    // The sampler's own columns are counts and statistics, not values of
    // the model; only `lp__` among them is checked.
    let checked: Vec<usize> = (0..head.len())
        .filter(|&k| Some(k) == lp || !head[k].ends_with("__"))
        .collect();
    let mut draws = 0;
    let mut moved = 0;
    let mut absurd = None;
    let mut previous_lp: Option<f64> = None;
    for line in lines {
        draws += 1;
        let values: Vec<&str> = line.split(',').collect();
        for &k in &checked {
            let Some(Ok(v)) = values.get(k).map(|s| s.parse::<f64>()) else {
                continue;
            };
            let bad = if Some(k) == lp {
                !v.is_finite() || v.abs() > ABSURD
            } else {
                v.is_finite() && v.abs() > ABSURD
            };
            if bad && absurd.is_none() {
                absurd = Some((head[k].to_string(), draws, v));
            }
        }
        if let Some(Ok(v)) = lp.and_then(|k| values.get(k)).map(|s| s.parse::<f64>()) {
            if previous_lp.is_some_and(|p| p != v) {
                moved += 1;
            }
            previous_lp = Some(v);
        }
    }
    Ok(ChainHealth {
        path: path.to_path_buf(),
        draws,
        moved,
        absurd,
    })
}

/// The chain's label in messages: the CSV's file name.
fn label(h: &ChainHealth) -> String {
    h.path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| h.path.display().to_string())
}

/// Check every file. `Err` for absurd values; `Ok(warnings)` otherwise.
/// `population`: the files are population members, so the help can name
/// the setting that usually frees a stuck member.
pub fn check(paths: &[PathBuf], population: bool) -> anyhow::Result<Vec<String>> {
    let healths = paths
        .iter()
        .map(|p| read(p))
        .collect::<anyhow::Result<Vec<_>>>()?;
    evaluate(&healths, population)
}

/// [`check`] on already-read files (pure; unit-tested).
pub fn evaluate(healths: &[ChainHealth], population: bool) -> anyhow::Result<Vec<String>> {
    let bad: Vec<String> = healths
        .iter()
        .filter_map(|h| {
            h.absurd
                .as_ref()
                .map(|(col, draw, v)| format!("{}: `{col}` = {v:e} at draw {draw}", label(h)))
        })
        .collect();
    if !bad.is_empty() {
        anyhow::bail!(
            "the sampler diverged: {} of {} chain(s) hold values no posterior can have\n  {}\n\
             The CSV files are written, but their draws are not usable. help: a smaller step \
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
            .map(|h| format!("{} (moved in {} of {} draws)", label(h), h.moved, h.draws))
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

    fn write(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        p
    }

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("laplace_health_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_healthy_chain_passes_silently() {
        let d = dir("healthy");
        let p = write(
            &d,
            "m-1.csv",
            "# comment\nlp__,accept_stat__,x\n-1.0,0.9,0.1\n-1.2,0.9,0.3\n-0.9,0.8,-0.2\n",
        );
        assert_eq!(check(&[p], false).unwrap(), Vec::<String>::new());
    }

    #[test]
    fn an_absurd_value_is_an_error_naming_chain_column_and_draw() {
        let d = dir("absurd");
        let ok = write(&d, "m-1.csv", "lp__,x\n-1,0.1\n-2,0.2\n");
        let bad = write(&d, "m-2.csv", "lp__,x\n-1,0.1\n-2,3e154\n");
        let err = check(&[ok, bad], false).unwrap_err().to_string();
        assert!(err.contains("1 of 2 chain(s)"), "{err}");
        assert!(err.contains("m-2.csv: `x` = 3e154 at draw 2"), "{err}");
    }

    #[test]
    fn a_non_finite_lp_is_an_error() {
        let d = dir("lp");
        let p = write(&d, "m-1.csv", "lp__,x\n-1,0.1\n-inf,0.2\n");
        assert!(check(&[p], false).is_err());
    }

    #[test]
    fn a_nan_in_a_sampler_column_or_a_generated_quantity_is_not_an_error() {
        // `accept_stat__` is NaN for kernels it does not apply to, and a
        // generated quantity may be -inf (a log of 0).
        let d = dir("nan");
        let p = write(
            &d,
            "m-1.csv",
            "lp__,accept_stat__,ll\n-1,NaN,-inf\n-2,NaN,-inf\n",
        );
        assert_eq!(check(&[p], false).unwrap(), Vec::<String>::new());
    }

    #[test]
    fn a_chain_that_never_moves_is_a_warning() {
        let d = dir("frozen");
        let mut body = "lp__,x\n".to_string();
        for _ in 0..200 {
            body.push_str("-3.5,1.0\n");
        }
        let frozen = write(&d, "m-2.csv", &body);
        let fine = write(&d, "m-1.csv", "lp__,x\n-1,0.1\n-2,0.2\n-1.5,0.3\n");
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
