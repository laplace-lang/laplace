//! Extensions B1.3: `init { optimize(...); metric = hessian; }`.
//!
//! - The check: on the correlated Gaussian (`corr_gauss_10`), the metric a
//!   chain starts warmup with equals Sigma.
//! - Measurement for the B1 report (no assertion): does it shorten dense
//!   AM's warmup? A1 needed warmup 10000 for dense AM to beat diagonal AM.
//!
//! Compiles Stan models (BridgeStan), so ignored:
//!   cargo test -p laplace-sample --release --test hessian_metric -- --ignored --nocapture

use std::ffi::CString;
use std::sync::Arc;

use bridgestan::Model;
use laplace_sample::kernel::InvMetric;
use laplace_sample::runner::{chain_rng, Init, Sampler};
use laplace_sample::suite::{self, Counts};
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
                    "hessian+adapt",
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
