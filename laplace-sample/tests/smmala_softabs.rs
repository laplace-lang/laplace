//! Extensions Phase A2.2: the reference Hessian kernel, simplified manifold
//! MALA with the SoftAbs metric (`tests/fixtures/smmala_softabs.lapkernel`),
//! passes the must-pass suite and SBC. Both need BridgeStan, so both are
//! ignored:
//!
//!   cargo test -p laplace-sample --release --test smmala_softabs -- --ignored --nocapture

use laplace_sample::model::HessianMode;
use laplace_sample::runner::Sampler;
use laplace_sample::suite;

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// A2.2 check: the reference kernel (simplified manifold MALA, SoftAbs
/// metric) passes the must-pass suite with its test config.
#[test]
#[ignore]
fn smmala_softabs_passes_the_must_pass_suite() {
    let path = fixture("smmala_softabs.lapkernel");
    let config_path = fixture("smmala_softabs.test.toml");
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

/// A2.2 check: and SBC. Like the random walks, it needs thinning: at
/// 500 warmup and 1:4 every quantity fails with too many extreme ranks
/// (autocorrelation); at 1000 and 1:40 it passes.
#[test]
#[ignore]
fn sbc_passes_smmala_softabs() {
    use laplace_sample::sbc::{render, run_sbc, SbcSettings};
    let path = fixture("smmala_softabs.lapkernel");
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

/// A3 review item 2: where SoftAbs SMMALA's wall time goes on eight
/// schools. Needs the `profile` feature (timers in the interpreter):
///
///   cargo test -p laplace-sample --release --features profile \
///     --test smmala_softabs -- --ignored --nocapture profile_
///
/// Without the feature it prints only the wall time: the timers' own
/// overhead is the difference.
#[test]
#[ignore]
fn profile_smmala_on_eight_schools() {
    use laplace_sample::runner::{chain_rng, run_chain, Init};
    use laplace_sample::target::{BridgeStanTarget, Target};
    use std::ffi::CString;
    use std::sync::Arc;
    use std::time::Instant;

    let t = suite::targets()
        .into_iter()
        .find(|t| t.name == "eight_schools_nc")
        .unwrap();
    let m = suite::compile_for(&t, HessianMode::FiniteDiff).unwrap();
    let data = m
        .data
        .as_ref()
        .map(|p| CString::new(p.to_string_lossy().as_bytes()).unwrap());
    let target: Arc<dyn Target> = Arc::new(BridgeStanTarget {
        model: bridgestan::Model::new(m.lib.clone(), data, 1).unwrap(),
    });
    let sampler = Sampler::from_arg(&fixture("smmala_softabs.lapkernel"), &[]).unwrap();
    let (warmup, draws) = (1000, 10000);
    let mut k = sampler.build(target.clone(), warmup, draws).unwrap();
    #[cfg(feature = "profile")]
    let _ = laplace_sample::profile::take();
    let t0 = Instant::now();
    run_chain(
        target.as_ref(),
        k.as_mut(),
        &Init::Radius(2.0),
        warmup,
        draws,
        &mut chain_rng(20261129, 1),
        |_| Ok(()),
        |_, _, _| Ok(()),
    )
    .unwrap();
    let wall = t0.elapsed();
    println!(
        "eight_schools_nc, 1 chain, {warmup} warmup + {draws} draws: wall {:.3} s",
        wall.as_secs_f64()
    );
    #[cfg(feature = "profile")]
    print_counters(wall);
}

#[cfg(feature = "profile")]
fn print_counters(wall: std::time::Duration) {
    use std::time::Duration;
    let mut rows = laplace_sample::profile::take();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    let pct = |d: Duration| 100.0 * d.as_secs_f64() / wall.as_secs_f64();
    println!(
        "{:<44} {:>10} {:>7} {:>10} {:>9}",
        "counter", "s", "%wall", "calls", "us/call"
    );
    for (label, d, n) in &rows {
        println!(
            "{label:<44} {:>10.3} {:>6.1}% {n:>10} {:>9.2}",
            d.as_secs_f64(),
            pct(*d),
            1e6 * d.as_secs_f64() / *n as f64
        );
    }
}
