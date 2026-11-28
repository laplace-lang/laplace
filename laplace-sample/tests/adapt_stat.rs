//! Extensions Phase A3: generalized adaptation targets (E3) on real kernels.
//!
//! - A3.2: generalized HMC ends in `move()` and adapts through
//!   `stat("accept", a)` (`tests/fixtures/ghmc.lapkernel`).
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

/// SBC for each new adaptation mode (the plan's SBC rule): an acceptance
/// reported by a `move()` kernel.
#[test]
#[ignore]
fn sbc_passes_ghmc() {
    sbc("ghmc");
}

fn sbc(name: &str) {
    use laplace_sample::sbc::{render, run_sbc, SbcSettings};
    let path = fixture(name);
    let sampler = Sampler::from_arg(&path, &[]).unwrap();
    let r = run_sbc(&sampler, SbcSettings::default(), |_| {}).unwrap();
    println!("{}", render(&path, &r));
    assert!(r.pass());
}
