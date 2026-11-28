//! Extensions Phase A3: generalized adaptation targets (E3) on real kernels.
//!
//! - A3.2: generalized HMC ends in `move()` and adapts through
//!   `stat("accept", a)` (`tests/fixtures/ghmc.lapkernel`).
//! - A3.3: static HMC adapts toward an energy-error statistic that grows
//!   with the step size (`tests/fixtures/hmc_energy.lapkernel`).
//!
//! The adaptation checks use the analytic standard normal and run by
//! default. The SBC checks need BridgeStan and are ignored:
//!
//!   cargo test -p laplace-sample --release --test adapt_stat -- --ignored --nocapture

use std::sync::Arc;

use laplace_sample::kernel::StepInfo;
use laplace_sample::runner::{chain_rng, run_chain, Init, Sampler};
use laplace_sample::target::analytic::DiagGaussian;
use laplace_sample::target::Target;

fn fixture(name: &str) -> String {
    format!(
        "{}/tests/fixtures/{name}.lapkernel",
        env!("CARGO_MANIFEST_DIR")
    )
}

const SEEDS: [u64; 5] = [11, 22, 33, 44, 55];
const CHAINS: u64 = 4;
const WARMUP: u64 = 1000;
const DRAWS: u64 = 1000;

/// Every saved draw's statistics, for one adapted chain on the standard
/// normal in 10 dimensions, run the way `laplace sample` runs a kernel.
fn draws(name: &str, seed: u64, chain: u64) -> Vec<StepInfo> {
    let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(10));
    let sampler = Sampler::from_arg(&fixture(name), &[]).unwrap();
    let mut k = sampler.build(t.clone(), WARMUP, DRAWS).unwrap();
    let mut out = vec![];
    run_chain(
        t.as_ref(),
        k.as_mut(),
        &Init::Radius(2.0),
        WARMUP,
        DRAWS,
        &mut chain_rng(seed, chain),
        |_| Ok(()),
        |_, i, _| {
            out.push(i.clone());
            Ok(())
        },
    )
    .unwrap();
    out
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// A3.2 check: generalized HMC, which ends in `move()`, adapts its step
/// size to its target acceptance: the mean over 5 seeds x 4 chains after
/// warmup is within the Phase 1 band, +-0.15 of the tag's 0.65. Its
/// `accept_stat__` is the acceptance it reported.
#[test]
fn ghmc_adapts_to_its_target_acceptance() {
    let mut per_seed = vec![];
    for seed in SEEDS {
        let mut acc = vec![];
        for chain in 1..=CHAINS {
            for i in draws("ghmc", seed, chain) {
                assert_eq!(i.stats.len(), 1);
                assert_eq!(i.accept_prob, Some(i.stats[0].1));
                acc.push(i.accept_prob.unwrap());
            }
        }
        per_seed.push(mean(&acc));
    }
    let m = mean(&per_seed);
    println!("ghmc mean acceptance per seed {per_seed:.3?}, overall {m:.4} (target 0.65)");
    assert!((m - 0.65).abs() < 0.15, "mean acceptance {m}");
}

/// A3.3 check: static HMC adapting toward the worst squared energy error
/// per dimension, `stat("max_energy_sq", ...)` with target 5e-4, converges
/// to it on the standard normal: from the default step, where the
/// statistic is about 0.13x its target (dual-averaging error -0.87), to
/// within a factor of 4 of it after warmup.
///
/// Not within +-0.15 on the error scale, the band acceptance targets meet.
/// Q23's error, clamp(ln(stat / target), -1, 1), moves about 4 per unit of
/// ln(eps) here and is nearly a sign under the step-to-step noise, so it is
/// noisier than an acceptance error. Stan's gains, sized for acceptance,
/// then leave the averaged step about 1.3x too large after the 50-iteration
/// terminal buffer (mean error 0.45; simulated and measured in the A3
/// report, Q31). The bound below is what Q23 as agreed achieves.
#[test]
fn hmc_energy_converges_to_its_target() {
    let target = 5e-4;
    let mut per_seed = vec![];
    let mut ratios = vec![];
    for seed in SEEDS {
        let mut err = vec![];
        for chain in 1..=CHAINS {
            for i in draws("hmc_energy", seed, chain) {
                let (name, s) = &i.stats[0];
                assert_eq!(name, "max_energy_sq");
                err.push((s / target).ln().clamp(-1.0, 1.0));
                ratios.push(s / target);
            }
        }
        per_seed.push(mean(&err));
    }
    let m = mean(&per_seed);
    ratios.sort_by(f64::total_cmp);
    let median = ratios[ratios.len() / 2];
    println!(
        "hmc_energy mean clamped log-ratio per seed {per_seed:.3?}, overall {m:.4}; \
         median stat / target {median:.3}"
    );
    assert!(m.abs() < 0.6, "mean clamped log-ratio {m}");
    assert!(
        (0.25..4.0).contains(&median),
        "median stat / target {median}"
    );
}

/// The A3.3 measurement behind the bound above (saved in
/// docs/sampler/ext-phase-a3/energy-adaptation.txt): the adapted step size
/// per seed, and the statistic at fixed step sizes, which locates the step
/// that meets the target.
#[test]
#[ignore]
fn measure_energy_adaptation() {
    use laplace_sample::kernel::Kernel;
    let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(10));
    let target = 5e-4;
    for name in ["hmc_diag_jitter", "ghmc", "hmc_energy"] {
        let mut eps = vec![];
        for seed in SEEDS {
            let sampler = Sampler::from_arg(&fixture(name), &[]).unwrap();
            let mut k = sampler.build(t.clone(), WARMUP, 1).unwrap();
            let mut e = 0.0;
            run_chain(
                t.as_ref(),
                k.as_mut(),
                &Init::Radius(2.0),
                WARMUP,
                1,
                &mut chain_rng(seed, 1),
                |k: &dyn Kernel| {
                    e = k.tuning().step_size.unwrap();
                    Ok(())
                },
                |_, _, _| Ok(()),
            )
            .unwrap();
            eps.push(e);
        }
        println!("{name:16} adapted step size, seeds {SEEDS:?}: {eps:.3?}");
    }
    println!("hmc_energy at a fixed step (unit metric, 4000 draws):");
    for eps in [0.2, 0.25, 0.3, 0.32, 0.35, 0.4, 0.5] {
        let sets = [format!("eps={eps}"), "adapt=false".into()];
        let sampler = Sampler::from_arg(&fixture("hmc_energy"), &sets).unwrap();
        let mut k = sampler.build(t.clone(), 0, 4000).unwrap();
        let (mut err, mut r) = (vec![], vec![]);
        run_chain(
            t.as_ref(),
            k.as_mut(),
            &Init::Radius(0.5),
            200,
            4000,
            &mut chain_rng(1, 1),
            |_| Ok(()),
            |_, i, _| {
                let s = i.stats[0].1;
                err.push((s / target).ln().clamp(-1.0, 1.0));
                r.push(s / target);
                Ok(())
            },
        )
        .unwrap();
        r.sort_by(f64::total_cmp);
        println!(
            "  eps {eps:<5} mean clamped log-ratio {:+.3}, median stat / target {:.3}",
            mean(&err),
            r[r.len() / 2]
        );
    }
}

/// SBC for each new adaptation mode (the plan's SBC rule): an acceptance
/// reported by a `move()` kernel, and an increasing statistic.
#[test]
#[ignore]
fn sbc_passes_ghmc() {
    sbc("ghmc");
}

#[test]
#[ignore]
fn sbc_passes_hmc_energy() {
    sbc("hmc_energy");
}

fn sbc(name: &str) {
    use laplace_sample::sbc::{render, run_sbc, SbcSettings};
    let path = fixture(name);
    let sampler = Sampler::from_arg(&path, &[]).unwrap();
    let r = run_sbc(&sampler, SbcSettings::default(), |_| {}).unwrap();
    println!("{}", render(&path, &r));
    assert!(r.pass());
}
