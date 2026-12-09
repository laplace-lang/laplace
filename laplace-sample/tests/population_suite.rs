//! Extensions C3: the population reference kernels (DE-MC, DE-MC-Z with
//! the shared archive, the stretch move) and the mixed DE-MC + NUTS sampler
//! pass the must-pass suite, judged by nested R-hat and the population ESS;
//! and the three kernels pass simulation-based calibration.
//!
//!
//! C4 (Q39): a population kernel in a kernel package runs through its test
//! sampler `tests/<kernel>.lapsampler`, which is what `laplace release`'s
//! gate (`laplace sampler test kernels/<kernel>.lapkernel --tier
//! must-pass`) now does: a correct kernel passes, a broken one fails.
//!
//! Long (minutes each; the nested R-hat threshold needs a large ESS per
//! population) and they compile models, so ignored by default:
//!   cargo test -p laplace-sample --release --test population_suite -- --ignored --nocapture
//! The refusals at the end are fast and run by default.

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

fn package(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/population_package")
        .join(rel)
}

/// Must-pass suite with the sampler's own `<stem>.test.toml`.
fn must_pass(name: &str) -> bool {
    must_pass_spec(&fixture(name))
}

/// Must-pass suite for a sampler or kernel file, as `laplace sampler test
/// <file> --tier must-pass` runs it.
fn must_pass_spec(file: &std::path::Path) -> bool {
    let name = file.file_name().unwrap().to_string_lossy().into_owned();
    let spec = file.display().to_string();
    let p = suite::prepare(&spec, &[], None, &Project::current()).unwrap();
    // The test file was found (for a population kernel, followed by
    // "; sampler tests/<kernel>.lapsampler").
    assert!(
        p.config_source.contains(".test.toml") && !p.config_source.starts_with("defaults"),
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
            jax: None,
        },
        |_| {},
    )
    .unwrap();
    println!("{}", suite::render(&name, &rows));
    // Judged as a population run: nested R-hat, with the paper's limit.
    for r in &rows {
        if let Ok(o) = &r.outcome {
            // C4: each quantity's limit is between the conservative
            // sqrt(1 + tau) and ordinary R-hat's 1.01.
            let (lo, hi) = o.nested_limit.expect("a population run");
            assert!(
                lo > 1.0005f64.sqrt() && hi <= 1.01,
                "{}: {lo} {hi}",
                r.target
            );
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

// ---- C4 (Q39): population kernels in a kernel package ------------------------------------

#[test]
#[ignore]
fn the_release_gate_passes_a_correct_population_kernel_and_fails_a_broken_one() {
    // DE-MC through tests/demc.lapsampler: passes.
    assert!(must_pass_spec(&package("kernels/demc.lapkernel")));
    // The stretch move without its (d - 1) log z correction: fails.
    assert!(!must_pass_spec(&package(
        "kernels/stretch_uncorrected.lapkernel"
    )));
}

/// `prepare` on a kernel of a scratch package with `tests` contents given.
fn prepare_in_scratch(test_sampler: Option<&str>) -> anyhow::Result<suite::Prepared> {
    let dir = std::env::temp_dir().join(format!(
        "laplace-pop-gate-{}-{}",
        std::process::id(),
        test_sampler.is_some()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::create_dir_all(dir.join("tests")).unwrap();
    std::fs::copy(fixture("demc.lapkernel"), dir.join("kernels/k.lapkernel")).unwrap();
    std::fs::copy(
        fixture("demc.lapkernel"),
        dir.join("kernels/other.lapkernel"),
    )
    .unwrap();
    if let Some(text) = test_sampler {
        std::fs::write(dir.join("tests/k.lapsampler"), text).unwrap();
    }
    let spec = dir.join("kernels/k.lapkernel").display().to_string();
    suite::prepare(&spec, &[], None, &Project::current())
}

#[test]
fn a_population_kernel_without_a_test_sampler_is_refused_with_the_fix() {
    let err = prepare_in_scratch(None).err().unwrap().to_string();
    assert!(err.contains("is a population kernel"), "{err}");
    assert!(
        err.contains("tests/k.lapsampler, which does not exist"),
        "{err}"
    );
    assert!(err.contains("population { size = 20; }"), "{err}");
}

#[test]
fn a_population_kernels_test_sampler_runs_a_population() {
    let p = prepare_in_scratch(Some(
        "sampler k_test {\n  kernel { rest : adapt(../kernels/k.lapkernel) }\n  \
         population { size = 12; }\n}\n",
    ))
    .unwrap();
    assert_eq!(p.sampler.population().map(|s| s.size), Some(12));
    assert!(
        p.config_source.contains("k.lapsampler"),
        "{}",
        p.config_source
    );
    // A test sampler that runs another kernel of the package would test
    // that one instead: refused.
    let err = prepare_in_scratch(Some(
        "sampler k_test {\n  kernel { rest : adapt(../kernels/other.lapkernel) }\n  \
         population { size = 12; }\n}\n",
    ))
    .err()
    .unwrap()
    .to_string();
    assert!(err.contains("does not run that kernel"), "{err}");
}
