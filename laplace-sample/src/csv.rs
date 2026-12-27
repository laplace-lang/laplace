//! CmdStan-shaped CSV output that `cmdstanr::as_cmdstan_fit()` reads.
//!
//! The header contract comes from Phase 0.4 (`docs/sampler/phase-0-report.md`)
//! and its review:
//! - the seven comment keys cmdstanr needs (`model`, `method`,
//!   `num_samples`, `save_warmup`, `thin`, `metric`, `id`), plus honest
//!   extras (`num_warmup`, `seed`);
//! - provenance: one `# laplace_sampler = <name> (sha256: …)` line, one
//!   `# laplace_kernel_<label> = <name> <version> <hash>` line per block, and
//!   `# laplace_settings = …`, the text the sampler hash covers;
//! - **always** the seven NUTS columns. A value that does not apply to the
//!   kernel is written as `NaN` (Q4), never `0`;
//! - no timestamps or timings anywhere, so the same seed gives a
//!   byte-identical file.

use std::io::Write;

use crate::kernel::{InvMetric, StepInfo, Tuning};
use crate::sha256_hex;

pub const SAMPLER_COLUMNS: [&str; 9] = [
    "lp__",
    "accept_stat__",
    "stepsize__",
    "treedepth__",
    "n_leapfrog__",
    "divergent__",
    "energy__",
    "n_grad__",
    "n_logp__",
];

/// Everything the header says about a run.
#[derive(Clone, Debug)]
pub struct Header {
    /// Stan's model name (`<stem>_model`).
    pub model: String,
    pub chain_id: u64,
    pub seed: u64,
    pub warmup: u64,
    pub draws: u64,
    pub thin: u64,
    /// `--sampler` name.
    pub sampler: String,
    /// `key:value ...` of every resolved setting.
    pub settings: String,
    /// One entry per block.
    pub kernels: Vec<KernelLine>,
    /// A dense `@adapt(metric)` (E1): `# metric = dense_e`, which cmdstanr
    /// reads to parse the adaptation block's rows; else `diag_e`.
    pub dense_metric: bool,
    /// `# laplace_hessian = ...` (E2), written only for a sampler that can
    /// evaluate a Hessian.
    pub hessian: Option<crate::model::HessianMode>,
    /// `laplace_init` and the chain's optimum (E5), without `# `; empty
    /// without `init { optimize(...) }`.
    pub init: Vec<String>,
    /// `# laplace_backend = ...`: the JAX backend says so, with the JAX
    /// version, device and precision. `None` (the CPU backend): no line, so
    /// its files are unchanged.
    pub backend: Option<String>,
    /// `# laplace_target = <function> (<where>, sha256: ...)`: a
    /// `.lapsampler`'s `target { }` (JAX step 5), the hash over its
    /// functions' files. `None`: no line.
    pub target: Option<String>,
    /// `# laplace_variables = mu,sigma`: the file holds only these
    /// (`--variables`). `None`: every variable, no line.
    pub variables: Option<String>,
    /// `# lp__ = ...`: what the `lp__` column is ([`LP_STAN`],
    /// [`LP_TARGET`], [`lp_batch`]). The same model's `lp__` differs by a
    /// constant between a Stan model and a `target { }`, and nothing else
    /// in the file says so.
    pub lp: String,
}

/// A Stan model's `lp__`: `~` drops the terms that do not depend on the
/// parameters.
pub const LP_STAN: &str = "stan (constants dropped by ~)";
/// A `target { }`'s: Lapis's `_lpdf` and `_lpmf` keep them.
pub const LP_TARGET: &str = "target (constants included)";
/// A `--target file.py:function`'s.
pub const LP_PYTHON: &str = "target (as the Python function returns it)";

/// A `uses batches` kernel's: noisy, from the step's own batch.
pub fn lp_batch(size: u64, of: u64) -> String {
    format!("batch estimate ({size} of {of})")
}

/// One block's kernel in the provenance header.
#[derive(Clone, Debug)]
pub struct KernelLine {
    pub label: String,
    pub name: String,
    /// The laplace-sample version for built-ins, `local` for a file.
    pub version: String,
    /// Hashed, never written out.
    pub source: String,
}

impl Header {
    /// The text the `laplace_sampler` hash covers: sampler, settings, and
    /// each block's label, kernel and kernel hash, one per line.
    pub fn sampler_text(&self) -> String {
        let mut s = format!("sampler {}\nsettings {}\n", self.sampler, self.settings);
        for k in &self.kernels {
            s += &format!(
                "block {} {} {} sha256:{}\n",
                k.label,
                k.name,
                k.version,
                sha256_hex(k.source.as_bytes())
            );
        }
        s
    }

    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![
            format!("# model = {}", self.model),
            "# method = sample".to_string(),
            // CmdStanPy requires both (rough edge 48). `hmc` is CmdStan's
            // name for every MCMC run that is not `fixed_param`; the kernel
            // itself is `laplace_sampler` below. `max_depth` is NUTS's
            // limit, which CmdStanPy counts `treedepth__` against.
            "# algorithm = hmc".to_string(),
            "# max_depth = 10".to_string(),
            format!("# num_samples = {}", self.draws),
            format!("# num_warmup = {}", self.warmup),
            "# save_warmup = false".to_string(),
            format!("# thin = {}", self.thin),
            format!(
                "# metric = {}",
                if self.dense_metric {
                    "dense_e"
                } else {
                    "diag_e"
                }
            ),
            format!("# id = {}", self.chain_id),
            format!("# seed = {}", self.seed),
            format!("# laplace_sample_version = {}", crate::VERSION),
            format!(
                "# laplace_sampler = {} (sha256: {})",
                self.sampler,
                sha256_hex(self.sampler_text().as_bytes())
            ),
        ];
        for k in &self.kernels {
            out.push(format!(
                "# laplace_kernel_{} = {} {} sha256:{}",
                k.label,
                k.name,
                k.version,
                sha256_hex(k.source.as_bytes())
            ));
        }
        out.push(format!("# laplace_settings = {}", self.settings));
        if let Some(h) = self.hessian {
            out.push(format!("# laplace_hessian = {}", h.header_value()));
        }
        out.extend(self.init.iter().map(|l| format!("# {l}")));
        if let Some(b) = &self.backend {
            out.push(format!("# laplace_backend = {b}"));
        }
        if let Some(t) = &self.target {
            out.push(format!("# laplace_target = {t}"));
        }
        if let Some(v) = &self.variables {
            out.push(format!("# laplace_variables = {v}"));
        }
        out.push(format!("# lp__ = {}", self.lp));
        out
    }
}

/// CmdStan's post-warmup adaptation block (after the column names). cmdstanr
/// reads the step size and the inverse metric from it: CmdStan writes a
/// diagonal metric as one line, a dense one (`metric=dense_e`) as one line
/// per row.
pub fn adaptation_lines(t: &Tuning) -> Vec<String> {
    let mut out = vec!["# Adaptation terminated".to_string()];
    if let Some(eps) = t.step_size {
        out.push(format!("# Step size = {}", num(eps)));
    }
    let row = |xs: &mut dyn Iterator<Item = f64>| {
        format!("# {}", xs.map(num).collect::<Vec<_>>().join(", "))
    };
    match &t.inv_metric {
        Some(InvMetric::Diag(m)) => {
            out.push("# Diagonal elements of inverse mass matrix:".to_string());
            out.push(row(&mut m.iter().copied()));
        }
        Some(InvMetric::Dense(m)) => {
            out.push("# Elements of inverse mass matrix:".to_string());
            for r in m.row_iter() {
                out.push(row(&mut r.iter().copied()));
            }
        }
        None => {}
    }
    out
}

/// Shortest round-trip decimal; `NaN`, `inf`, `-inf` as R reads them.
pub fn num(x: f64) -> String {
    if x.is_nan() {
        "NaN".to_string()
    } else if x == f64::INFINITY {
        "inf".to_string()
    } else if x == f64::NEG_INFINITY {
        "-inf".to_string()
    } else {
        format!("{x}")
    }
}

/// [`num`], appended to `out` without allocating: most of the time a run
/// with thousands of generated quantities takes is spent here. The bytes are
/// those of `num`: the fast formatter differs from Rust's in writing `1.0`
/// for `1` and an exponent for the very large and very small, and in ties.
fn push_num(out: &mut Vec<u8>, x: f64) {
    if !x.is_finite() {
        out.extend_from_slice(num(x).as_bytes());
        return;
    }
    let mut buffer = zmij::Buffer::new();
    let s = buffer.format_finite(x);
    // Two shortest decimals can be equally close to `x`, and the formatters
    // choose differently. That needs an `x` whose last binary digit is just
    // below the last decimal one, at most 23 places after the point here,
    // and not a whole number (their doubles are too far apart for it).
    let may_tie = x.fract() != 0.0 && (x * (1u64 << 23) as f64).fract() == 0.0;
    if may_tie || s.contains('e') {
        out.extend_from_slice(num(x).as_bytes());
    } else {
        out.extend_from_slice(s.strip_suffix(".0").unwrap_or(s).as_bytes());
    }
}

fn opt_f(x: Option<f64>) -> String {
    x.map(num).unwrap_or_else(|| "NaN".to_string())
}

fn opt_u(x: Option<u64>) -> String {
    x.map(|v| v.to_string())
        .unwrap_or_else(|| "NaN".to_string())
}

/// The per-block diagnostic columns of a composite sampler (Phase 3.6):
/// six per block, in block order, after [`SAMPLER_COLUMNS`].
pub const BLOCK_STATS: [&str; 6] = [
    "accept_stat",
    "stepsize",
    "divergent",
    "energy",
    "treedepth",
    "n_leapfrog",
];

/// `stat_<name>__` for each `stat("name", v)` a kernel reports.
pub fn stat_columns(names: &[String]) -> Vec<String> {
    names.iter().map(|n| format!("stat_{n}__")).collect()
}

/// This iteration's `stat()` values, NaN for a name not reported in it.
pub fn stat_values(info: &StepInfo, names: &[String]) -> Vec<String> {
    names
        .iter()
        .map(|n| opt_f(info.stats.iter().find(|(m, _)| m == n).map(|(_, v)| *v)))
        .collect()
}

pub fn block_columns(labels: &[String]) -> Vec<String> {
    labels
        .iter()
        .flat_map(|l| BLOCK_STATS.iter().map(move |s| format!("{s}_{l}__")))
        .collect()
}

/// One block's statistics this iteration: all its updates folded together
/// (gradients and leapfrog steps add, acceptance averages, a divergence
/// counts, tree depth is the largest, energy and step size the last).
fn block_stats(info: &StepInfo, label: &str) -> (StepInfo, Option<f64>) {
    let mine: Vec<&crate::kernel::BlockInfo> =
        info.blocks.iter().filter(|b| b.label == label).collect();
    let folded = crate::combinators::fold(&mine.iter().map(|b| b.info.clone()).collect::<Vec<_>>());
    (folded, mine.iter().rev().find_map(|b| b.step_size))
}

pub fn block_values(info: &StepInfo, labels: &[String]) -> Vec<String> {
    let mut out = vec![];
    for l in labels {
        let (s, eps) = block_stats(info, l);
        out.push(opt_f(s.accept_prob));
        out.push(opt_f(eps));
        out.push(opt_u(s.divergent.map(u64::from)));
        out.push(opt_f(s.energy));
        out.push(opt_u(s.treedepth));
        out.push(opt_u(s.n_leapfrog));
    }
    out
}

/// The standard columns of a composite row: NaN where a single value
/// cannot describe several kernels, except `divergent__` (a divergence in
/// any block, so cmdstanr's count stays meaningful) and `n_grad__` (total).
pub fn composite_values(lp: f64, info: &StepInfo) -> Vec<String> {
    let divergent = info
        .blocks
        .iter()
        .filter_map(|b| b.info.divergent)
        .reduce(|a, b| a || b);
    vec![
        num(lp),
        "NaN".into(),
        "NaN".into(),
        "NaN".into(),
        "NaN".into(),
        opt_u(divergent.map(u64::from)),
        "NaN".into(),
        info.n_grad.to_string(),
        info.n_logp.to_string(),
    ]
}

/// A single block covering the whole model writes its own statistics in
/// the standard columns, unsuffixed, so `diagnostic_summary()` works.
pub fn single_block_values(lp: f64, info: &StepInfo) -> Vec<String> {
    let (s, eps) = match info.blocks.first() {
        Some(b) => (b.info.clone(), b.step_size),
        None => (info.clone(), None),
    };
    vec![
        num(lp),
        opt_f(s.accept_prob),
        opt_f(eps),
        opt_u(s.treedepth),
        opt_u(s.n_leapfrog),
        opt_u(s.divergent.map(u64::from)),
        opt_f(s.energy),
        info.n_grad.to_string(),
        info.n_logp.to_string(),
    ]
}

/// The sampler columns of one row, in [`SAMPLER_COLUMNS`] order.
pub fn sampler_values(lp: f64, info: &StepInfo, tuning: &Tuning) -> Vec<String> {
    vec![
        num(lp),
        opt_f(info.accept_prob),
        opt_f(tuning.step_size),
        opt_u(info.treedepth),
        opt_u(info.n_leapfrog),
        opt_u(info.divergent.map(u64::from)),
        opt_f(info.energy),
        info.n_grad.to_string(),
        info.n_logp.to_string(),
    ]
}

pub struct Writer<W: Write> {
    out: W,
    /// The row being built, kept for its capacity.
    line: Vec<u8>,
}

impl<W: Write> Writer<W> {
    pub fn new(out: W, header: &Header, param_names: &[String]) -> std::io::Result<Self> {
        Self::with_block_columns(out, header, &[], param_names)
    }

    /// Standard columns, then `block_cols` (per-block diagnostics), then the
    /// model's quantities.
    pub fn with_block_columns(
        mut out: W,
        header: &Header,
        block_cols: &[String],
        param_names: &[String],
    ) -> std::io::Result<Self> {
        for l in header.lines() {
            writeln!(out, "{l}")?;
        }
        let mut cols: Vec<String> = SAMPLER_COLUMNS.iter().map(|s| s.to_string()).collect();
        cols.extend(block_cols.iter().cloned());
        cols.extend(param_names.iter().cloned());
        writeln!(out, "{}", cols.join(","))?;
        Ok(Self { out, line: vec![] })
    }

    pub fn comment_lines(&mut self, lines: &[String]) -> std::io::Result<()> {
        for l in lines {
            writeln!(self.out, "{l}")?;
        }
        Ok(())
    }

    pub fn row(&mut self, sampler: &[String], params: &[f64]) -> std::io::Result<()> {
        self.line.clear();
        for (i, v) in sampler.iter().enumerate() {
            if i > 0 {
                self.line.push(b',');
            }
            self.line.extend_from_slice(v.as_bytes());
        }
        for p in params {
            self.line.push(b',');
            push_num(&mut self.line, *p);
        }
        self.line.push(b'\n');
        self.out.write_all(&self.line)
    }

    /// CmdStan's timing block closes the file. CmdStanPy counts the draws
    /// up to it and refuses a file without it (rough edge 48). Real times
    /// would break "same seed, same bytes", so they are written as 0;
    /// `laplace-sample` prints the real ones on stderr.
    pub fn finish(mut self) -> std::io::Result<W> {
        for l in TIMING_LINES {
            writeln!(self.out, "{l}")?;
        }
        self.out.flush()?;
        Ok(self.out)
    }
}

/// See [`Writer::finish`].
pub const TIMING_LINES: [&str; 5] = [
    "# ",
    "#  Elapsed Time: 0 seconds (Warm-up)",
    "#                0 seconds (Sampling)",
    "#                0 seconds (Total)",
    "# ",
];

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// E1: CmdStan's layouts. Diagonal: one line. Dense (`metric=dense_e`):
    /// `# Elements of inverse mass matrix:` and one line per row.
    #[test]
    fn the_fast_formatter_writes_the_same_bytes() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let special = [
            0.0,
            -0.0,
            1.0,
            -3.0,
            0.1,
            1e15,
            1e16,
            1e17,
            1e21,
            1e-4,
            1e-5,
            1e-7,
            1e300,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            9007199254740993.0,
        ];
        let random = (0..600_000).map(|i| match i % 4 {
            // Whole numbers and multiples of a small power of two: the ties.
            3 => {
                let bits: u32 = rng.random_range(1..=53);
                (rng.random::<u64>() >> (64 - bits)) as f64
                    / (1u64 << rng.random_range(0..40)) as f64
            }
            0 => f64::from_bits(rng.random()),
            1 => rng.random::<f64>() * 20.0 - 10.0,
            _ => (rng.random::<f64>() * 1e6).round() / 1e3,
        });
        let mut out = vec![];
        let mut ties = 0;
        for x in special.into_iter().chain(random) {
            out.clear();
            push_num(&mut out, x);
            if x.is_finite() {
                let fast = zmij::Buffer::new().format_finite(x).to_string();
                ties += usize::from(!fast.contains('e') && fast.trim_end_matches(".0") != num(x));
            }
            assert_eq!(
                std::str::from_utf8(&out).unwrap(),
                num(x),
                "{:?}",
                x.to_bits()
            );
        }
        assert!(ties > 10, "the ties are covered: {ties}");
    }

    #[test]
    fn adaptation_block_for_both_metrics() {
        let diag = Tuning {
            step_size: Some(0.5),
            inv_metric: Some(InvMetric::Diag(vec![1.0, 2.5])),
        };
        assert_eq!(
            adaptation_lines(&diag),
            [
                "# Adaptation terminated",
                "# Step size = 0.5",
                "# Diagonal elements of inverse mass matrix:",
                "# 1, 2.5"
            ]
        );
        let dense = Tuning {
            step_size: Some(0.5),
            inv_metric: Some(InvMetric::Dense(nalgebra::DMatrix::from_row_slice(
                2,
                2,
                &[1.0, 0.25, 0.25, 2.5],
            ))),
        };
        assert_eq!(
            adaptation_lines(&dense),
            [
                "# Adaptation terminated",
                "# Step size = 0.5",
                "# Elements of inverse mass matrix:",
                "# 1, 0.25",
                "# 0.25, 2.5"
            ]
        );
    }

    pub(crate) fn header() -> Header {
        Header {
            model: "m_model".into(),
            chain_id: 2,
            seed: 11,
            warmup: 100,
            draws: 50,
            thin: 1,
            sampler: "mala".into(),
            settings: "adapt:true step_size:1 target_accept:0.574".into(),
            kernels: vec![KernelLine {
                label: "rest".into(),
                name: "mala".into(),
                version: crate::VERSION.into(),
                source: "fn step() {}".into(),
            }],
            dense_metric: false,
            hessian: None,
            init: vec![],
            backend: None,
            target: None,
            variables: None,
            lp: LP_STAN.into(),
        }
    }

    /// E1 review fix and E2 (A2 review item 3): the metric line follows
    /// the metric, and the Hessian mode is recorded for Hessian samplers.
    #[test]
    fn header_records_a_dense_metric_and_the_hessian_mode() {
        let plain = header().lines();
        assert!(!plain.iter().any(|l| l.starts_with("# laplace_hessian")));
        let h = Header {
            dense_metric: true,
            hessian: Some(crate::model::HessianMode::FiniteDiff),
            ..header()
        };
        let l = h.lines();
        assert!(l.iter().any(|x| x == "# metric = dense_e"));
        assert!(!l.iter().any(|x| x == "# metric = diag_e"));
        assert!(l
            .iter()
            .any(|x| x == "# laplace_hessian = finite_difference"));
        let h = Header {
            hessian: Some(crate::model::HessianMode::Autodiff),
            ..header()
        };
        assert!(h
            .lines()
            .iter()
            .any(|x| x == "# laplace_hessian = autodiff"));
    }

    /// S12, S14: the variables a cut-down file holds, and what `lp__` is.
    #[test]
    fn header_says_what_lp_is_and_which_variables_were_kept() {
        let l = header().lines();
        assert_eq!(l.last().unwrap(), "# lp__ = stan (constants dropped by ~)");
        assert!(!l.iter().any(|x| x.starts_with("# laplace_variables")));
        let h = Header {
            variables: Some("mu,sigma".into()),
            lp: lp_batch(64, 2000),
            ..header()
        };
        let l = h.lines();
        assert_eq!(
            l[l.len() - 2..],
            [
                "# laplace_variables = mu,sigma",
                "# lp__ = batch estimate (64 of 2000)"
            ]
        );
    }

    #[test]
    fn header_has_the_cmdstanr_keys_and_provenance() {
        let l = header().lines();
        for key in [
            "# model = m_model",
            "# method = sample",
            "# num_samples = 50",
            "# save_warmup = false",
            "# thin = 1",
            "# metric = diag_e",
            "# id = 2",
        ] {
            assert!(l.iter().any(|x| x == key), "missing {key}");
        }
        assert!(l
            .iter()
            .any(|x| x.starts_with("# laplace_sampler = mala (sha256: ")));
        let k = l
            .iter()
            .find(|x| x.starts_with("# laplace_kernel_rest = "))
            .unwrap();
        assert_eq!(
            k,
            &format!(
                "# laplace_kernel_rest = mala {} sha256:{}",
                crate::VERSION,
                sha256_hex(b"fn step() {}")
            )
        );
    }

    #[test]
    fn sampler_hash_changes_with_settings() {
        let a = header();
        let mut b = header();
        b.settings = "adapt:true step_size:0.5 target_accept:0.574".into();
        assert_ne!(a.lines(), b.lines());
    }

    #[test]
    fn inapplicable_columns_are_nan_never_zero() {
        let info = StepInfo {
            accept_prob: Some(0.5),
            n_grad: 1,
            n_logp: 2,
            ..Default::default()
        };
        let t = Tuning {
            step_size: Some(0.25),
            inv_metric: None,
        };
        assert_eq!(
            sampler_values(-1.5, &info, &t),
            vec!["-1.5", "0.5", "0.25", "NaN", "NaN", "NaN", "NaN", "1", "2"]
        );
    }

    fn block(
        label: &str,
        accept: f64,
        div: Option<bool>,
        n_grad: u64,
        eps: f64,
    ) -> crate::kernel::BlockInfo {
        crate::kernel::BlockInfo {
            label: label.into(),
            info: StepInfo {
                accept_prob: Some(accept),
                divergent: div,
                n_grad,
                n_leapfrog: div.map(|_| 7),
                treedepth: div.map(|_| 3),
                energy: div.map(|_| 1.5),
                ..Default::default()
            },
            step_size: Some(eps),
        }
    }

    #[test]
    fn per_block_columns_and_values() {
        let labels: Vec<String> = vec!["beta".into(), "sc".into()];
        assert_eq!(
            block_columns(&labels)[..6],
            [
                "accept_stat_beta__",
                "stepsize_beta__",
                "divergent_beta__",
                "energy_beta__",
                "treedepth_beta__",
                "n_leapfrog_beta__"
            ]
        );
        assert_eq!(block_columns(&labels).len(), 12);
        // beta: nuts (divergence applies); sc: mala, updated twice (repeat).
        let info = StepInfo {
            n_grad: 12,
            n_logp: 3,
            blocks: vec![
                block("beta", 0.9, Some(true), 8, 0.4),
                block("sc", 0.2, None, 2, 1.1),
                block("sc", 0.6, None, 2, 1.1),
            ],
            ..Default::default()
        };
        let v = block_values(&info, &labels);
        assert_eq!(v[..6], ["0.9", "0.4", "1", "1.5", "3", "7"]);
        assert_eq!(
            v[6..],
            ["0.4", "1.1", "NaN", "NaN", "NaN", "NaN"],
            "mean acceptance; NaN where n/a"
        );
        assert_eq!(
            composite_values(-2.0, &info),
            vec!["-2", "NaN", "NaN", "NaN", "NaN", "1", "NaN", "12", "3"],
            "divergent__ = any block; n_grad__ and n_logp__ = totals"
        );
    }

    #[test]
    fn a_single_block_writes_unsuffixed_columns() {
        let info = StepInfo {
            n_grad: 8,
            blocks: vec![block("rest", 0.8, Some(false), 8, 0.3)],
            ..Default::default()
        };
        assert_eq!(
            single_block_values(-1.0, &info),
            vec!["-1", "0.8", "0.3", "3", "7", "0", "1.5", "8", "0"]
        );
    }

    /// Rough edge 56: one column per stat() name, NaN when a step did not
    /// report it.
    #[test]
    fn stat_columns_and_values() {
        let names = vec!["jump".to_string(), "accept".to_string()];
        assert_eq!(stat_columns(&names), ["stat_jump__", "stat_accept__"]);
        let info = StepInfo {
            stats: vec![("jump".into(), 1.5)],
            ..Default::default()
        };
        assert_eq!(stat_values(&info, &names), ["1.5", "NaN"]);
    }

    #[test]
    fn rows_are_plain_csv() {
        let mut buf = vec![];
        let mut w = Writer::new(&mut buf, &header(), &["x.1".into(), "x.2".into()]).unwrap();
        w.row(&["1".into(), "2".into()], &[0.5, f64::NAN]).unwrap();
        w.finish().unwrap();
        let s = String::from_utf8(buf).unwrap();
        assert!(s.contains(
            "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,divergent__,energy__,n_grad__,n_logp__,x.1,x.2\n"
        ));
        assert!(s.ends_with(&format!("1,2,0.5,NaN\n{}\n", TIMING_LINES.join("\n"))));
        // CmdStanPy's keys (rough edge 48).
        assert!(s.contains("# algorithm = hmc\n# max_depth = 10\n"));
    }
}
