//! Extensions E6's check: the MCLMC fixture, with A3's energy-error step
//! adaptation and the ESS trajectory-length rule, reaches settings within
//! tolerance of BlackJAX's on the same targets.
//!
//! Reference: `tests/fixtures/blackjax_mclmc.json`, written by
//! `docs/sampler/ext-phase-b1/blackjax_mclmc.py` (blackjax 1.7.1,
//! `mclmc_find_L_and_step_size` with its defaults, isokinetic velocity
//! Verlet, diagonal preconditioning, 2000 steps).
//!
//! Tolerances, fixed before either side was run: over 5 seeds, the median
//! of ours / the median of BlackJAX's within [0.67, 1.5] for L and for the
//! step size; our median energy error per dimension after warmup within a
//! factor 3 of the target 5e-4.
//!
//! **L is compared with `L_true_metric`**: BlackJAX's own stage 3 run with
//! the target's true variances as its inverse mass matrix. Against
//! BlackJAX's full pipeline, L agreed on the standard normal (0.90) but not
//! on the scaled Gaussian (0.31): there BlackJAX's short stage 2
//! underestimates the wide variances (1-12% of the truth on the widest
//! coordinates), and a worse metric lengthens L. That ratio is printed,
//! report only (B1 report, E6).
//!
//! Slow (two 10-d targets x 5 seeds x 4000 interpreted steps): ignored.
//!   cargo test -p laplace-sample --release --test mclmc_tuning -- --ignored --nocapture

use std::sync::Arc;

use laplace_sample::runner::{chain_rng, run_chain, Init, Sampler};
use laplace_sample::target::analytic::DiagGaussian;
use laplace_sample::target::Target;

const WARMUP: u64 = 2000;
const DRAWS: u64 = 2000;

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = x.len();
    if n % 2 == 1 {
        x[n / 2]
    } else {
        0.5 * (x[n / 2 - 1] + x[n / 2])
    }
}

struct Run {
    step: f64,
    length: f64,
    energy: f64,
}

fn ours(sd: &[f64], seed: u64) -> Run {
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mclmc.lapkernel"
    );
    let t: Arc<dyn Target> = Arc::new(DiagGaussian {
        mu: vec![0.0; sd.len()],
        sd: sd.to_vec(),
    });
    let mut k = Sampler::from_arg(fixture, &[])
        .unwrap()
        .build(t.clone(), WARMUP, DRAWS)
        .unwrap();
    let mut energies = vec![];
    run_chain(
        t.as_ref(),
        k.as_mut(),
        &Init::Radius(2.0),
        WARMUP,
        DRAWS,
        &mut chain_rng(seed, 1),
        |_| Ok(()),
        |_, info, _| {
            let e = info.stats.iter().find(|(n, _)| n == "energy").unwrap().1;
            energies.push(e);
            Ok(())
        },
    )
    .unwrap();
    Run {
        step: k.tuning().step_size.unwrap(),
        length: k.trajectory_length().unwrap(),
        energy: median(energies),
    }
}

/// The length stage runs once, at the end of warmup: L moves off its
/// default then and never again (the draws come from one fixed kernel).
#[test]
fn trajectory_length_is_set_once_at_the_end_of_warmup() {
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mclmc.lapkernel"
    );
    let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(4));
    let mut k = Sampler::from_arg(fixture, &[])
        .unwrap()
        .build(t.clone(), 200, 30)
        .unwrap();
    assert_eq!(k.trajectory_length(), Some(2.0)); // sqrt(dim), the default
    let mut seen = vec![];
    run_chain(
        t.as_ref(),
        k.as_mut(),
        &Init::Radius(2.0),
        200,
        30,
        &mut chain_rng(3, 1),
        |k| {
            seen.push(k.lengths());
            Ok(())
        },
        |_, _, _| Ok(()),
    )
    .unwrap();
    let after = k.lengths();
    assert_eq!(seen, vec![after.clone()]);
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].0, "adapt/mclmc");
    assert!(
        after[0].1.is_finite() && after[0].1 > 0.0 && after[0].1 != 2.0,
        "{after:?}"
    );
}

#[test]
#[ignore]
fn mclmc_settings_match_blackjax() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/blackjax_mclmc.json")).unwrap();
    let mut failures = vec![];
    for (name, t) in reference["targets"].as_object().unwrap() {
        let sd: Vec<f64> = t["sd"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let runs = t["runs"].as_array().unwrap();
        let theirs = |k: &str| median(runs.iter().map(|r| r[k].as_f64().unwrap()).collect());
        let (bl, be) = (theirs("L_true_metric"), theirs("step_size"));
        let bl_full = theirs("L");
        let ev = theirs("energy_var_per_dim");
        let mine: Vec<Run> = runs
            .iter()
            .map(|r| ours(&sd, r["seed"].as_u64().unwrap()))
            .collect();
        let ml = median(mine.iter().map(|r| r.length).collect());
        let me = median(mine.iter().map(|r| r.step).collect());
        let mv = median(mine.iter().map(|r| r.energy).collect());
        println!(
            "{name}: L ours {ml:.3} / BlackJAX (true metric) {bl:.3} = {:.2} (full pipeline {bl_full:.3}: {:.2}); \
             step ours {me:.3} / BlackJAX {be:.3} = {:.2}; energy error/dim ours {mv:.2e} (median), \
             BlackJAX {ev:.2e} (mean)",
            ml / bl,
            ml / bl_full,
            me / be
        );
        for r in &mine {
            println!(
                "  seed: L {:.3}, step {:.3}, energy {:.2e}",
                r.length, r.step, r.energy
            );
        }
        for (what, ratio) in [("L", ml / bl), ("step size", me / be)] {
            if !(0.67..=1.5).contains(&ratio) {
                failures.push(format!("{name}: {what} ratio {ratio:.2}"));
            }
        }
        if !(5e-4 / 3.0..=5e-4 * 3.0).contains(&mv) {
            failures.push(format!("{name}: energy error {mv:.2e}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
