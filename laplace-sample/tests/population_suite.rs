//! Extensions C3: the population reference kernels (DE-MC, DE-MC-Z with
//! the shared archive, the stretch move) and the mixed DE-MC + NUTS sampler
//! pass the must-pass suite, judged by nested R-hat and the population ESS;
//! and the three kernels pass simulation-based calibration.
//!
//! Long (minutes each; the nested R-hat threshold needs a large ESS per
//! population) and they compile models, so ignored by default:
//!   cargo test -p laplace-sample --release --test population_suite -- --ignored --nocapture

use std::path::PathBuf;

use laplace_sample::libraries::Project;
use laplace_sample::runner::Sampler;
use laplace_sample::sbc::{render, run_sbc, SbcSettings};
use laplace_sample::suite::{self, Request, Tier};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/population")
        .join(name)
}

/// Must-pass suite with the sampler's own `<stem>.test.toml`.
fn must_pass(name: &str) -> bool {
    let spec = fixture(name).display().to_string();
    let p = suite::prepare(&spec, &[], None, &Project::current()).unwrap();
    assert!(
        p.config_source.ends_with(".test.toml"),
        "{}",
        p.config_source
    );
    let rows = suite::run_suite(
        &Request {
            sampler: &p.sampler,
            config: &p.config,
            tier: Some(Tier::MustPass),
            seed: 20261123,
            compare: false,
            hessian: None,
        },
        |_| {},
    )
    .unwrap();
    println!("{}", suite::render(name, &rows));
    // Judged as a population run: nested R-hat, with the paper's limit.
    for r in &rows {
        if let Ok(o) = &r.outcome {
            assert_eq!(o.nested_limit, Some(1.0005f64.sqrt()), "{}", r.target);
        }
    }
    suite::passed(&rows)
}

#[test]
#[ignore]
fn demc_passes_the_must_pass_suite() {
    assert!(must_pass("demc_suite.lapsampler"));
}

#[test]
#[ignore]
fn demcz_with_the_shared_archive_passes_the_must_pass_suite() {
    assert!(must_pass("demcz_suite.lapsampler"));
}

#[test]
#[ignore]
fn the_stretch_move_passes_the_must_pass_suite() {
    assert!(must_pass("stretch_suite.lapsampler"));
}

/// Plan item 2: a population block next to a NUTS block passes the
/// eight-schools reference (the other targets lack its parameters).
#[test]
#[ignore]
fn mixed_demc_and_nuts_passes_eight_schools() {
    assert!(must_pass("mixed_eight_schools.lapsampler"));
}

/// SBC for a population sampler: one population per replicate, ranked
/// draws rotating over the members (`sbc.rs`). Warmup 2000: population
/// moves from scattered starts need a longer burn-in than one NUTS chain.
fn sbc(name: &str) -> bool {
    let sampler = Sampler::from_arg(&fixture(name).display().to_string(), &[]).unwrap();
    let s = SbcSettings {
        warmup: 2000,
        thin: 10,
        ..SbcSettings::default()
    };
    let r = run_sbc(&sampler, s, |_| {}).unwrap();
    println!("{}", render(name, &r));
    r.pass()
}

#[test]
#[ignore]
fn sbc_passes_demc() {
    assert!(sbc("demc_suite.lapsampler"));
}

#[test]
#[ignore]
fn sbc_passes_demcz_with_the_shared_archive() {
    assert!(sbc("demcz_suite.lapsampler"));
}

#[test]
#[ignore]
fn sbc_passes_the_stretch_move() {
    assert!(sbc("stretch_suite.lapsampler"));
}
