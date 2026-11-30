//! Extensions Phase A1 (E1): the dense metric.
//!
//! - Equivalence: a dense metric holding a diagonal matrix gives exactly the
//!   diagonal kernel's draws, on a fixed seed, for a random-walk kernel
//!   (Cholesky-scaled proposal) and for HMC (`leapfrog` with a matrix). The
//!   metric is fixed and adaptation off; its entries are powers of 4 so that
//!   `sqrt`, `inverse` and the Cholesky factor are exact, and the two
//!   kernels then do the same arithmetic term for term (report C-E1).
//! - Dense adaptation recovers a correlated target's covariance.
//! - Ignored (BridgeStan): dense Adaptive Metropolis beats the diagonal one
//!   on ESS per second on the correlated Gaussian, and passes SBC.
//!
//!   cargo test -p laplace-sample --release --test dense_metric -- --ignored --nocapture

use std::sync::Arc;

use laplace_sample::adapt::Adapt;
use laplace_sample::kernel::{InvMetric, Kernel, Tuning};
use laplace_sample::lapkernel::kernel::{InterpretedKernel, LapKernelFile};
use laplace_sample::runner::{chain_rng, run_chain, Init};
use laplace_sample::state::ChainState;
use laplace_sample::target::analytic::{DiagGaussian, Gaussian};
use laplace_sample::target::Target;
use nalgebra::DMatrix;

fn fixture(name: &str) -> Arc<LapKernelFile> {
    let p = format!(
        "{}/tests/fixtures/{name}.lapkernel",
        env!("CARGO_MANIFEST_DIR")
    );
    Arc::new(LapKernelFile::load(std::path::Path::new(&p)).unwrap())
}

/// Every saved state, plus every step's acceptance probability.
fn trace(
    k: &mut dyn Kernel,
    t: &dyn Target,
    warmup: u64,
    draws: u64,
    seed: u64,
) -> Vec<(ChainState, Option<f64>)> {
    let mut out = vec![];
    run_chain(
        t,
        k,
        &Init::Radius(2.0),
        warmup,
        draws,
        &mut chain_rng(seed, 1),
        |_| Ok(()),
        |s, i, _| {
            out.push((s.clone(), i.accept_prob));
            Ok(())
        },
    )
    .unwrap();
    out
}

/// Powers of 4: sqrt, 1/x and their Cholesky factors are exact.
const DIAG: [f64; 4] = [1.0, 4.0, 0.25, 16.0];

fn fixed(name: &str, metric: InvMetric, dim: usize) -> InterpretedKernel {
    let mut k = InterpretedKernel::new(fixture(name), dim, &[]).unwrap();
    k.set_tuning(&Tuning {
        step_size: None,
        inv_metric: Some(metric),
    })
    .unwrap();
    k
}

fn assert_twins(diag: &str, dense: &str, t: &dyn Target) {
    let d = t.dim();
    let mut a = fixed(diag, InvMetric::Diag(DIAG.to_vec()), d);
    let mut b = fixed(
        dense,
        InvMetric::Dense(DMatrix::from_diagonal(
            &nalgebra::DVector::from_column_slice(&DIAG),
        )),
        d,
    );
    for seed in [1, 2, 3] {
        let x = trace(&mut a, t, 0, 500, seed);
        let y = trace(&mut b, t, 0, 500, seed);
        assert_eq!(x.len(), 500);
        // Bit for bit, which is stricter than the plan's 1e-10 rule.
        assert_eq!(x, y, "{diag} vs {dense}, seed {seed}");
        let moved = x.windows(2).filter(|w| w[0].0.q != w[1].0.q).count();
        assert!(moved > 100, "{diag}: only {moved} moves");
    }
}

#[test]
fn dense_diagonal_metric_equals_the_diagonal_random_walk() {
    let t = DiagGaussian {
        mu: vec![0.5, -1.0, 2.0, 0.0],
        sd: vec![1.0, 2.0, 0.5, 4.0],
    };
    assert_twins("am_diag", "am_dense", &t);
}

#[test]
fn dense_diagonal_metric_equals_the_diagonal_leapfrog() {
    // Correlated, so the gradient mixes coordinates.
    let t = Gaussian {
        precision: vec![
            vec![2.0, 0.5, 0.0, 0.0],
            vec![0.5, 1.0, 0.2, 0.0],
            vec![0.0, 0.2, 3.0, 0.1],
            vec![0.0, 0.0, 0.1, 0.5],
        ],
    };
    assert_twins("hmc_diag", "hmc_dense", &t);
}

/// Inverse of a 2x2 [[a, b], [b, c]].
fn inv2(s: [[f64; 2]; 2]) -> Vec<Vec<f64>> {
    let det = s[0][0] * s[1][1] - s[0][1] * s[1][0];
    vec![
        vec![s[1][1] / det, -s[0][1] / det],
        vec![-s[1][0] / det, s[0][0] / det],
    ]
}

/// Stan's windowed scheme with a dense estimate: after warmup the metric is
/// close to the target's covariance, symmetric, and frozen; the diagonal
/// kernel on the same target learns only the variances.
#[test]
fn dense_adaptation_recovers_the_covariance() {
    let sigma = [[1.0, 1.8], [1.8, 4.0]]; // correlation 0.9
    let t = Gaussian {
        precision: inv2(sigma),
    };
    let warmup = 3000;
    let mut means = DMatrix::zeros(2, 2);
    let seeds = [11, 12, 13, 14];
    for seed in seeds {
        let inner = InterpretedKernel::new(fixture("am_dense"), 2, &[]).unwrap();
        let mut k = Adapt::new(Box::new(inner), None, warmup).unwrap();
        let out = trace(&mut k, &t, warmup, 200, seed);
        let Some(InvMetric::Dense(m)) = k.tuning().inv_metric else {
            panic!("no dense metric")
        };
        assert_eq!(m, m.transpose(), "symmetric");
        assert!(out
            .iter()
            .all(|_| k.tuning().inv_metric == Some(InvMetric::Dense(m.clone()))));
        means += m;
    }
    let means = means / seeds.len() as f64;
    let want = DMatrix::from_row_slice(2, 2, &[1.0, 1.8, 1.8, 4.0]);
    // The last window holds ~1400 draws; four chains averaged.
    let rel = (&means - &want).norm() / want.norm();
    assert!(
        rel < 0.15,
        "mean adapted metric {means} vs {want}: rel. error {rel:.3}"
    );

    let inner = InterpretedKernel::new(fixture("am_diag"), 2, &[]).unwrap();
    let mut k = Adapt::new(Box::new(inner), None, warmup).unwrap();
    trace(&mut k, &t, warmup, 10, 11);
    let Some(InvMetric::Diag(v)) = k.tuning().inv_metric else {
        panic!("no diagonal metric")
    };
    assert!(
        (v[0] - 1.0).abs() < 0.3 && (v[1] - 4.0).abs() < 1.2,
        "{v:?}"
    );
}

/// A Rust built-in has a diagonal metric only, and says so.
#[test]
fn built_in_kernels_refuse_a_dense_metric() {
    let mut k = laplace_sample::kernels::mala::Mala::new(0.1);
    let e = k
        .set_tuning(&Tuning {
            step_size: None,
            inv_metric: Some(InvMetric::Dense(DMatrix::identity(2, 2))),
        })
        .unwrap_err();
    assert!(
        e.to_string().contains("mala has a diagonal metric only"),
        "{e}"
    );
    // ...and an interpreted kernel refuses the other shape.
    let mut k = InterpretedKernel::new(fixture("am_dense"), 2, &[]).unwrap();
    let e = k
        .set_tuning(&Tuning {
            step_size: None,
            inv_metric: Some(InvMetric::Diag(vec![1.0, 1.0])),
        })
        .unwrap_err();
    assert!(
        e.to_string()
            .contains("is a matrix[dim, dim]; got a diagonal metric"),
        "{e}"
    );
}

// ---- statistical (BridgeStan) -----------------------------------------------

mod bridgestan {
    use laplace_sample::runner::Sampler;
    use laplace_sample::suite::{self, Counts};

    fn fixture_path(name: &str) -> String {
        format!(
            "{}/tests/fixtures/{name}.lapkernel",
            env!("CARGO_MANIFEST_DIR")
        )
    }

    /// Minimum bulk ESS per second of sampling, the largest |z|, and the
    /// minimum ESS, over the suite's checked quantities.
    fn ess_per_s(name: &str, target: &str, n: Counts, seed: u64) -> (f64, f64, f64) {
        let t = suite::targets()
            .into_iter()
            .find(|t| t.name == target)
            .unwrap();
        let m = suite::compile(&t).unwrap();
        let s = Sampler::from_arg(&fixture_path(name), &[]).unwrap();
        let d = suite::run(&m, &s, n, seed).unwrap();
        let rows = suite::moments(&t, &d).unwrap();
        let ess = rows
            .iter()
            .map(|r| r.ess_bulk)
            .fold(f64::INFINITY, f64::min);
        let z = rows.iter().map(|r| r.z.abs()).fold(0.0, f64::max);
        (ess / d.cost.secs, z, ess)
    }

    /// Measurement for the report (no assertion): ESS per second of each
    /// diagonal/dense twin on the correlated Gaussian at several warmup
    /// lengths, 4 chains x 5000 draws, 3 seeds.
    #[test]
    #[ignore]
    fn measure_dense_vs_diagonal() {
        measure(
            &[("am_diag", "am_dense"), ("hmc_diag", "hmc_dense")],
            &[2000, 5000, 10000, 20000],
        );
    }

    /// Measurement for the A1 review (no assertion): does a jittered path
    /// length rescue dense HMC? If static dense HMC loses because a good
    /// metric makes the target near-isotropic, so that a fixed path of
    /// `steps * eps` lands at the same phase in every direction, jitter
    /// should remove the loss.
    #[test]
    #[ignore]
    fn measure_jittered_hmc() {
        measure(
            &[("hmc_diag_jitter", "hmc_dense_jitter")],
            &[2000, 10000, 20000],
        );
    }

    fn measure(pairs: &[(&str, &str)], warmups: &[u64]) {
        for &(diag, dense) in pairs {
            for &warmup in warmups {
                let n = Counts {
                    chains: 4,
                    warmup,
                    draws: 5000,
                    thin: 1,
                    population: None,
                };
                for seed in [101, 202, 303] {
                    let (a, za, ea) = ess_per_s(diag, "corr_gauss_10", n, seed);
                    let (b, zb, eb) = ess_per_s(dense, "corr_gauss_10", n, seed);
                    println!(
                        "{dense:9} warmup {warmup:5} seed {seed}: ESS/s diag {a:8.1} (ESS {ea:5.0}, |z| {za:4.2}) \
                         dense {b:8.1} (ESS {eb:5.0}, |z| {zb:4.2}) ratio {:6.2}",
                        b / a
                    );
                }
            }
        }
    }

    /// A1.2 check: full Adaptive Metropolis with a dense metric reaches
    /// higher ESS per second than the diagonal version on the correlated
    /// Gaussian (condition number 100). Over 3 seeds, every seed.
    ///
    /// Warmup 10000: a random walk mixes too slowly for Stan's windows to
    /// estimate a 10 x 10 covariance in 2000 or 5000 iterations, and there
    /// the dense kernel loses (0.23-1.04x; `measure_dense_vs_diagonal`,
    /// extensions A1 report). From 10000 on it wins on every seed.
    #[test]
    #[ignore]
    fn dense_am_beats_diagonal_am_on_the_correlated_gaussian() {
        let n = Counts {
            chains: 4,
            warmup: 10000,
            draws: 5000,
            thin: 1,
            population: None,
        };
        for seed in [101, 202, 303] {
            let (diag, zd, ed) = ess_per_s("am_diag", "corr_gauss_10", n, seed);
            let (dense, zs, es) = ess_per_s("am_dense", "corr_gauss_10", n, seed);
            println!(
                "seed {seed}: ESS/s diag {diag:.1} (min ESS {ed:.0}, max|z| {zd:.2}), \
                 dense {dense:.1} (min ESS {es:.0}, max|z| {zs:.2}), ratio {:.2}",
                dense / diag
            );
            assert!(zs < 4.0, "dense AM is off target: max|z| {zs}");
            assert!(
                dense > diag,
                "seed {seed}: dense {dense} <= diagonal {diag}"
            );
        }
    }

    /// A2 review fix: a dense run's header says `metric = dense_e`, which is
    /// what tells cmdstanr to read the adaptation block's rows as a matrix
    /// (A1 wrote `diag_e` regardless).
    #[test]
    #[ignore]
    fn a_dense_run_says_dense_e() {
        use laplace_sample::sample::{sample, SampleArgs};
        let tmp = tempfile::tempdir().unwrap();
        let run = |sampler: String| {
            let args = SampleArgs {
                model: format!(
                    "{}/tests/targets/std_normal_10.stan",
                    env!("CARGO_MANIFEST_DIR")
                )
                .into(),
                data: None,
                sampler,
                chains: Some(1),
                parallel_chains: None,
                warmup: Some(200),
                draws: Some(10),
                thin: None,
                seed: Some(1),
                init: vec![],
                set: vec![],
                output_dir: tmp.path().to_path_buf(),
                hessian: None,
            };
            std::fs::read_to_string(&sample(&args).unwrap()[0]).unwrap()
        };
        let dense = run(fixture_path("am_dense"));
        assert!(dense.lines().any(|l| l == "# metric = dense_e"));
        assert!(dense
            .lines()
            .any(|l| l == "# Elements of inverse mass matrix:"));
        let diag = run(fixture_path("am_diag"));
        assert!(diag.lines().any(|l| l == "# metric = diag_e"));
        assert!(diag
            .lines()
            .any(|l| l == "# Diagonal elements of inverse mass matrix:"));
    }

    /// The plan's SBC rule: every adaptation mode on at least one kernel.
    /// Dense metric adaptation, on dense Adaptive Metropolis.
    #[test]
    #[ignore]
    fn sbc_passes_dense_adaptive_metropolis() {
        use laplace_sample::sbc::{render, run_sbc, SbcSettings};
        let spec = fixture_path("am_dense");
        let sampler = Sampler::from_arg(&spec, &[]).unwrap();
        // After warmup the kernel is a fixed MH kernel, exact for any
        // positive-definite metric, so this is about mixing, not bias: at
        // warmup 1000 the poorly estimated metric makes the chain mix
        // slowly; it fails at 1:20 (tau p 7e-22) and 1:100 (4e-8) and passes
        // at 1:200 (1.2e-4). Warmup 5000 gives a better metric and passes
        // at 1:40, which keeps this test short (A1 report, review item 2).
        let settings = SbcSettings {
            warmup: 5000,
            thin: 40,
            ..SbcSettings::default()
        };
        let r = run_sbc(&sampler, settings, |_| {}).unwrap();
        println!("{}", render(&spec, &r));
        assert!(r.pass());
    }
}
