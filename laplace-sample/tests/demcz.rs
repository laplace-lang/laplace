//! Extensions Phase A4.2: the reference kernel for warmup-only state,
//! single-chain DE-MC-Z with an archive built in warmup and frozen after
//! it (`tests/fixtures/demcz.lapkernel`).
//!
//! The analytic check runs by default. The must-pass suite and SBC need
//! BridgeStan and are ignored:
//!
//!   cargo test -p laplace-sample --release --test demcz -- --ignored --nocapture

use std::sync::Arc;

use laplace_sample::model::HessianMode;
use laplace_sample::runner::{chain_rng, run_chain, Init, Sampler};
use laplace_sample::suite;
use laplace_sample::target::analytic::DiagGaussian;
use laplace_sample::target::Target;

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// The frozen archive gives the right moments on a 5-dimensional standard
/// normal: 4 chains of 2000 + 20000, every coordinate's mean within 0.1
/// and variance within 0.15 of the truth. The draws after warmup read the
/// archive on every step, so a write there would have stopped the run.
#[test]
fn demcz_recovers_the_standard_normal() {
    let dim = 5;
    let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(dim));
    let sampler = Sampler::from_arg(&fixture("demcz.lapkernel"), &[]).unwrap();
    let (warmup, draws) = (2000, 20000);
    let mut xs: Vec<Vec<f64>> = vec![vec![]; dim];
    for chain in 1..=4 {
        let mut k = sampler.build(t.clone(), warmup, draws).unwrap();
        run_chain(
            t.as_ref(),
            k.as_mut(),
            &Init::Radius(2.0),
            warmup,
            draws,
            &mut chain_rng(4, chain),
            |_| Ok(()),
            |s, _, _| {
                for (x, q) in xs.iter_mut().zip(&s.q) {
                    x.push(*q);
                }
                Ok(())
            },
        )
        .unwrap();
    }
    for (i, x) in xs.iter().enumerate() {
        let n = x.len() as f64;
        let m = x.iter().sum::<f64>() / n;
        let v = x.iter().map(|y| (y - m).powi(2)).sum::<f64>() / (n - 1.0);
        println!("q[{}]: mean {m:.3}, variance {v:.3}", i + 1);
        assert!(m.abs() < 0.1, "q[{}] mean {m}", i + 1);
        assert!((v - 1.0).abs() < 0.15, "q[{}] variance {v}", i + 1);
    }
}

/// A4.2 check: the must-pass suite, with its test config.
#[test]
#[ignore]
fn demcz_passes_the_must_pass_suite() {
    let path = fixture("demcz.lapkernel");
    let config_path = fixture("demcz.test.toml");
    let config = suite::TestConfig::parse(
        &config_path,
        &std::fs::read_to_string(&config_path).unwrap(),
    )
    .unwrap();
    let sampler = Sampler::from_arg(&path, &[]).unwrap();
    let req = suite::Request {
        sampler: &sampler,
        config: &config,
        tier: Some(suite::Tier::MustPass),
        seed: 20261123,
        compare: false,
        hessian: HessianMode::FiniteDiff,
    };
    let rows = suite::run_suite(&req, |_| {}).unwrap();
    println!("{}", suite::render(&path, &rows));
    assert!(suite::passed(&rows));
}

/// A4.2 check: and SBC. A random walk, so thinned like the others.
#[test]
#[ignore]
fn sbc_passes_demcz() {
    use laplace_sample::sbc::{render, run_sbc, SbcSettings};
    let path = fixture("demcz.lapkernel");
    let sampler = Sampler::from_arg(&path, &[]).unwrap();
    let s = SbcSettings {
        warmup: 1000,
        thin: 40,
        ..SbcSettings::default()
    };
    let r = run_sbc(&sampler, s, |_| {}).unwrap();
    println!("{}", render(&path, &r));
    assert!(r.pass());
}
