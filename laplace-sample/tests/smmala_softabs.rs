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
