//! Extensions B1.3: `init { optimize(...); metric = hessian; }`.
//!
//! - The check: on the correlated Gaussian (`corr_gauss_10`), the metric a
//!   chain starts warmup with equals Sigma.
//! - Measurement for the B1 report (no assertion): does it shorten dense
//!   AM's warmup? A1 needed warmup 10000 for dense AM to beat diagonal AM.
//!
//! - B1 review: `metric = hessian` keeps the metric (only the step size
//!   adapts); `hessian_adapt` lets warmup replace it. Analytic, not ignored.
//!
//! The BridgeStan tests compile Stan models, so they are ignored:
//!   cargo test -p laplace-sample --release --test hessian_metric -- --ignored --nocapture

use std::ffi::CString;
use std::sync::Arc;

use bridgestan::Model;
use laplace_sample::adapt::Adapt;
use laplace_sample::kernel::{InvMetric, Kernel};
use laplace_sample::lapkernel::kernel::{InterpretedKernel, LapKernelFile};
use laplace_sample::runner::{chain_rng, run_chain, Init, Sampler};
use laplace_sample::suite::{self, Counts};
use laplace_sample::target::analytic::Gaussian;
use laplace_sample::target::{BridgeStanTarget, Target};
use nalgebra::DMatrix;

fn path(rel: &str) -> String {
    format!("{}/tests/{rel}", env!("CARGO_MANIFEST_DIR"))
}

fn sigma() -> DMatrix<f64> {
    let j: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path("targets/corr_gauss_10.json")).unwrap())
            .unwrap();
    let rows = j["Sigma"].as_array().unwrap();
    DMatrix::from_fn(10, 10, |i, k| rows[i][k].as_f64().unwrap())
}

#[test]
#[ignore]
fn the_initial_metric_is_sigma() {
    let t = suite::targets()
        .into_iter()
        .find(|t| t.name == "corr_gauss_10")
        .unwrap();
    let m = suite::compile(&t).unwrap();
    let data = m
        .data
        .as_ref()
        .map(|p| CString::new(p.to_string_lossy().as_bytes()).unwrap());
    let model = Model::new(m.lib.clone(), data, 1).unwrap();
    let params = laplace_sample::sample::model_params(&model).unwrap();
    let target = Arc::new(BridgeStanTarget { model });
    let s = Sampler::from_arg(&path("fixtures/optimize/hessian_metric.lapsampler"), &[]).unwrap();
    let dyn_t: Arc<dyn Target> = target.clone();
    let mut built = s.build_chain(dyn_t, &params, 1000, 100).unwrap();
    let mut rng = chain_rng(7, 1);
    let init = laplace_sample::optimize::start(
        target.as_ref(),
        Init::Radius(2.0),
        s.optimize().as_ref(),
        &mut rng,
        built.kernel.as_mut(),
    )
    .unwrap();
    let Init::Point(q) = init else {
        panic!("optimize gives a point")
    };
    assert!(q.iter().all(|x| x.abs() < 1e-5), "the mode is 0: {q:?}");
    let tunings = built.kernel.tunings();
    let dense: Vec<_> = tunings
        .iter()
        .filter_map(|(p, t)| match &t.inv_metric {
            Some(InvMetric::Dense(m)) => Some((p.clone(), m.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(dense.len(), 1, "{tunings:?}");
    let got = dense[0].1.clone();
    let want = sigma();
    let rel = (&got - &want).abs().max() / want.abs().max();
    println!("max |metric - Sigma| / max |Sigma| = {rel:.2e}");
    assert!(rel < 1e-6, "{rel}");
}

/// Minimum bulk ESS per second of sampling, min ESS, and largest |z|.
fn measure(sampler: &str, warmup: u64, seed: u64) -> (f64, f64, f64) {
    let t = suite::targets()
        .into_iter()
        .find(|t| t.name == "corr_gauss_10")
        .unwrap();
    let m = suite::compile(&t).unwrap();
    let s = Sampler::from_arg(&path(sampler), &[]).unwrap();
    let n = Counts {
        chains: 4,
        warmup,
        draws: 5000,
        thin: 1,
        population: None,
    };
    let d = suite::run(&m, &s, n, seed).unwrap();
    let rows = suite::moments(&t, &d).unwrap();
    let ess = rows
        .iter()
        .map(|r| r.ess_bulk)
        .fold(f64::INFINITY, f64::min);
    let z = rows.iter().map(|r| r.z.abs()).fold(0.0, f64::max);
    (ess / d.cost.secs, ess, z)
}

#[test]
#[ignore]
fn measure_hessian_metric_warmup() {
    for warmup in [200, 1000, 2000, 10000] {
        for seed in [101, 202, 303] {
            let mut line = format!("warmup {warmup:5} seed {seed}:");
            for (label, s) in [
                ("am_diag", "fixtures/am_diag.lapkernel"),
                ("am_dense", "fixtures/am_dense.lapkernel"),
                (
                    "hessian_adapt",
                    "fixtures/optimize/hessian_metric_adapt.lapsampler",
                ),
                (
                    "hessian kept",
                    "fixtures/optimize/hessian_metric.lapsampler",
                ),
                (
                    "hessian fixed",
                    "fixtures/optimize/hessian_metric_fixed.lapsampler",
                ),
            ] {
                let (r, e, z) = measure(s, warmup, seed);
                line += &format!("  {label} {r:8.1} (ESS {e:5.0}, |z| {z:4.2})");
            }
            println!("{line}");
        }
    }
}

/// Dense AM adapted around a Hessian metric on a 2-d correlated Gaussian:
/// the step size and metric after warmup.
fn after_warmup(adapt_metric: bool) -> (f64, DMatrix<f64>, DMatrix<f64>) {
    let p = vec![vec![2.0, -0.9], vec![-0.9, 0.5]];
    let t = Gaussian { precision: p };
    let file = Arc::new(
        LapKernelFile::load(std::path::Path::new(&path("fixtures/am_dense.lapkernel"))).unwrap(),
    );
    let mut k = Adapt::new(
        Box::new(InterpretedKernel::new(file, 2, &[]).unwrap()),
        None,
        600,
    )
    .unwrap();
    let h = laplace_sample::optimize::hessian_metric(&t, &[0.0, 0.0]).unwrap();
    let sigma = h.metric.unwrap();
    laplace_sample::optimize::install_metric(&mut k, sigma.clone(), adapt_metric).unwrap();
    run_chain(
        &t,
        &mut k,
        &Init::Radius(2.0),
        600,
        10,
        &mut chain_rng(3, 1),
        |_| Ok(()),
        |_, _, _| Ok(()),
    )
    .unwrap();
    let tun = k.tuning();
    let Some(InvMetric::Dense(m)) = tun.inv_metric else {
        panic!("dense")
    };
    (tun.step_size.unwrap(), m, sigma)
}

#[test]
fn metric_hessian_is_kept_and_hessian_adapt_is_adapted() {
    let (eps, m, sigma) = after_warmup(false);
    assert_eq!(m, sigma, "kept exactly");
    assert!(eps != 0.75, "the step size still adapts: {eps}");
    let (eps, m, sigma) = after_warmup(true);
    assert!(m != sigma, "adapted by the windows");
    assert!(eps != 0.75);
}

#[test]
fn degenerate_and_ill_conditioned_hessians_warn() {
    let bad = Gaussian {
        precision: vec![vec![-1.0, 0.0], vec![0.0, 1.0]],
    };
    let h = laplace_sample::optimize::hessian_metric(&bad, &[0.0; 2]).unwrap();
    assert!(h.metric.is_none());
    assert!(
        h.warnings[0].contains("not negative definite"),
        "{:?}",
        h.warnings
    );
    let stiff = Gaussian {
        precision: vec![vec![1e9, 0.0], vec![0.0, 1e-1]],
    };
    let h = laplace_sample::optimize::hessian_metric(&stiff, &[0.0; 2]).unwrap();
    assert!(h.metric.is_some() && (h.condition / 1e10 - 1.0).abs() < 1e-9);
    assert!(
        h.warnings[0].contains("condition number"),
        "{:?}",
        h.warnings
    );
    let fine = Gaussian {
        precision: vec![vec![2.0, 0.3], vec![0.3, 1.0]],
    };
    assert!(laplace_sample::optimize::hessian_metric(&fine, &[0.0; 2])
        .unwrap()
        .warnings
        .is_empty());
    // A degenerate chain keeps the kernel's default metric, and says so.
    let file = Arc::new(
        LapKernelFile::load(std::path::Path::new(&path("fixtures/am_dense.lapkernel"))).unwrap(),
    );
    let mut k = Adapt::new(
        Box::new(InterpretedKernel::new(file, 2, &[]).unwrap()),
        None,
        100,
    )
    .unwrap();
    let (lines, warnings) = laplace_sample::optimize::apply_init_metric(
        &bad,
        &[0.0; 2],
        laplace_sample::optimize::InitMetric::Hessian,
        &mut k,
    )
    .unwrap();
    assert_eq!(warnings.len(), 1);
    assert!(
        lines[0].starts_with("laplace_init_metric = none"),
        "{lines:?}"
    );
    assert!(lines[1].starts_with("laplace_init_metric_warning = "));
    assert_eq!(
        k.tuning().inv_metric,
        Some(InvMetric::Dense(DMatrix::identity(2, 2)))
    );
}
