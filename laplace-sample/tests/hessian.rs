//! Extensions Phase A2 (E2): the Hessian in the kernel context.
//!
//! - The default `Target` Hessian (finite differences of the gradient)
//!   against closed forms; block views and block targets give the block's
//!   sub-matrix; `n_hess` reaches the step statistics.
//! - Ignored (BridgeStan): on every reference target, BridgeStan's Hessian
//!   (both builds) matches central differences of its gradient and the
//!   Hessian-vector product matches `H v`; `--hessian autodiff` builds its
//!   own cache entry; the CSV has `n_hess__` exactly when the sampler can
//!   evaluate a Hessian.
//! - The reference kernel's suite and SBC checks are in
//!   `tests/smmala_softabs.rs`.
//!
//!   cargo test -p laplace-sample --release --test hessian -- --ignored --nocapture

use std::sync::Arc;

use laplace_sample::lapis::kernel::{InterpretedKernel, LapisFile};
use laplace_sample::runner::{chain_rng, run_chain, Init};
use laplace_sample::state::{Evaluator, View};
use laplace_sample::target::analytic::{DiagGaussian, Gaussian};
use laplace_sample::target::{BlockTarget, Target};

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// Three correlated coordinates: `H = -P`.
fn gaussian() -> Gaussian {
    Gaussian {
        precision: vec![
            vec![2.0, 0.5, 0.1],
            vec![0.5, 1.0, -0.3],
            vec![0.1, -0.3, 3.0],
        ],
    }
}

/// A target with a gradient only, so it gets the trait's default Hessian.
struct GradOnly<T: Target>(T);

impl<T: Target> Target for GradOnly<T> {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn log_density_gradient(&self, q: &[f64], grad: &mut [f64]) -> anyhow::Result<f64> {
        self.0.log_density_gradient(q, grad)
    }
}

/// A non-quadratic target, so finite differences have something to miss:
/// `lp = -sum(x^4)/4 - x0 x1`, `H = -diag(3 x^2)` with -1 off (0, 1).
struct Quartic;

impl Target for Quartic {
    fn dim(&self) -> usize {
        3
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> anyhow::Result<f64> {
        for i in 0..3 {
            g[i] = -q[i].powi(3);
        }
        g[0] -= q[1];
        g[1] -= q[0];
        Ok(-q.iter().map(|x| x.powi(4)).sum::<f64>() / 4.0 - q[0] * q[1])
    }
}

#[test]
fn default_hessian_is_finite_differences_of_the_gradient() {
    let q = [0.7, -1.3, 2.1];
    let (mut g, mut h) = ([0.0; 3], [0.0; 9]);
    let lp = Quartic.log_density_hessian(&q, &mut g, &mut h).unwrap();
    let mut want = [0.0; 9];
    for i in 0..3 {
        want[i * 3 + i] = -3.0 * q[i] * q[i];
    }
    want[1] = -1.0;
    want[3] = -1.0;
    for k in 0..9 {
        assert!(
            (h[k] - want[k]).abs() < 1e-8 * want[k].abs().max(1.0),
            "{k}: {h:?}"
        );
    }
    assert_eq!(h[1], h[3], "symmetrised");
    let mut g2 = [0.0; 3];
    assert_eq!(lp, Quartic.log_density_gradient(&q, &mut g2).unwrap());
    assert_eq!(g, g2);
    // and the default HVP is H v
    let v = [1.0, 2.0, -0.5];
    let mut hv = [0.0; 3];
    Quartic.hessian_vector(&q, &v, &mut hv).unwrap();
    for i in 0..3 {
        let w: f64 = (0..3).map(|j| h[i * 3 + j] * v[j]).sum();
        assert!((hv[i] - w).abs() < 1e-12);
    }
    // the closed form and the default agree on a Gaussian
    let (t, d) = (gaussian(), GradOnly(gaussian()));
    let (mut ht, mut hd) = ([0.0; 9], [0.0; 9]);
    t.log_density_hessian(&q, &mut g, &mut ht).unwrap();
    d.log_density_hessian(&q, &mut g, &mut hd).unwrap();
    for k in 0..9 {
        assert!((ht[k] - hd[k]).abs() < 1e-9, "{k}");
    }
}

#[test]
fn a_block_view_sees_the_blocks_sub_matrix_and_counts_every_call() {
    let t = gaussian();
    let mut ev = Evaluator::new(&t);
    ev.set_view(Some(View {
        indices: vec![0, 2],
        base: vec![0.0, 0.4, 0.0],
    }));
    let (lp, g, h) = ev.eval_hessian(&[0.5, -0.2]).unwrap();
    assert_eq!(h, vec![-2.0, -0.1, -0.1, -3.0]);
    let (lp2, g2) = ev.eval(&[0.5, -0.2]).unwrap();
    assert_eq!((lp, g), (lp2, g2));
    let (lp3, hv) = ev.eval_hessian_vector(&[0.5, -0.2], &[1.0, 10.0]).unwrap();
    assert_eq!(lp3, lp);
    assert_eq!(hv, vec![-2.0 - 1.0, -0.1 - 30.0]);
    assert_eq!(ev.n_hess(), 2);
    assert_eq!(
        ev.n_grad(),
        1,
        "only the eval(): Hessian calls are not gradients"
    );
    let e = ev.eval_hessian_vector(&[0.5, -0.2], &[1.0]).unwrap_err();
    assert!(e.to_string().contains("v has 1 values"), "{e}");

    let b = BlockTarget::new(Arc::new(gaussian()), vec![2, 1], vec![0.3, 0.0, 0.0]);
    let (mut g, mut h) = ([0.0; 2], [0.0; 4]);
    b.log_density_hessian(&[1.0, 2.0], &mut g, &mut h).unwrap();
    assert_eq!(h, [-3.0, 0.3, 0.3, -1.0]);
}

/// Q30: the Hessian cache holds the current position and the last
/// proposal, so a step evaluating both pays one new Hessian on either
/// path; keyed by the full position; cleared by `invalidate`.
#[test]
fn the_hessian_cache_keeps_the_current_point_and_the_last_proposal() {
    let t = gaussian();
    let mut ev = Evaluator::new(&t);
    let (a, b, c, d) = ([0.1; 3], [0.2; 3], [0.3; 3], [0.4; 3]);
    let first = ev.eval_hessian(&a).unwrap();
    ev.eval_hessian(&b).unwrap();
    assert_eq!(ev.n_hess(), 2);
    // reject b: the next step starts at a again (a hit) and proposes c
    assert_eq!(ev.eval_hessian(&a).unwrap(), first);
    ev.eval_hessian(&c).unwrap();
    assert_eq!(ev.n_hess(), 3);
    // accept c: the next step starts at c (a hit) and proposes d
    ev.eval_hessian(&c).unwrap();
    ev.eval_hessian(&d).unwrap();
    assert_eq!(ev.n_hess(), 4);
    // two entries only: a is gone
    ev.eval_hessian(&a).unwrap();
    assert_eq!(ev.n_hess(), 5);
    ev.invalidate();
    ev.eval_hessian(&a).unwrap();
    assert_eq!(ev.n_hess(), 6, "invalidate clears the Hessian cache");
    // under a view the key is the full position: another block moving
    // makes the same block point a miss
    let mut ev = Evaluator::new(&t);
    let view = |x1: f64| View {
        indices: vec![0, 2],
        base: vec![0.0, x1, 0.0],
    };
    ev.set_view(Some(view(0.4)));
    ev.eval_hessian(&[0.5, -0.2]).unwrap();
    ev.eval_hessian(&[0.5, -0.2]).unwrap();
    assert_eq!(ev.n_hess(), 1);
    ev.set_view(Some(view(0.9)));
    ev.eval_hessian(&[0.5, -0.2]).unwrap();
    assert_eq!(ev.n_hess(), 2);
}

/// Q30, through a real kernel: after the first step, simplified MMALA
/// pays exactly one new Hessian per step, on accepted and rejected steps
/// alike (the next step's start is the proposal or the old point, and
/// both are cached).
#[test]
fn smmala_pays_one_hessian_per_step_on_both_paths() {
    let file =
        Arc::new(LapisFile::load(std::path::Path::new(&fixture("smmala_softabs.lapis"))).unwrap());
    // a large step so that both paths occur
    let mut k = InterpretedKernel::new(file, 3, &[("eps".into(), 1.5)]).unwrap();
    let t = DiagGaussian {
        mu: vec![0.0, 1.0, -1.0],
        sd: vec![1.0, 0.5, 2.0],
    };
    let mut steps = vec![];
    let mut last: Option<Vec<f64>> = None;
    run_chain(
        &t,
        &mut k,
        &Init::Radius(2.0),
        0,
        200,
        &mut chain_rng(3, 1),
        |_| Ok(()),
        |s, i, _| {
            let moved = last.as_ref() != Some(&s.q);
            steps.push((moved, i.n_hess));
            last = Some(s.q.clone());
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(steps[0].1, 2, "the first step evaluates both points");
    let rest = &steps[1..];
    assert!(rest.iter().all(|&(_, h)| h == 1), "{rest:?}");
    let accepted = rest.iter().filter(|s| s.0).count();
    assert!(
        accepted > 20 && accepted < rest.len() - 20,
        "both paths: {accepted} accepted"
    );
}

/// The probe kernel makes two Hessian calls per step (one of each kind),
/// and the runner sees them in `StepInfo::n_hess`.
#[test]
fn hessian_calls_reach_the_step_statistics() {
    let file =
        Arc::new(LapisFile::load(std::path::Path::new(&fixture("hessian_probe.lapis"))).unwrap());
    assert!(file.uses_hessian());
    let t = DiagGaussian {
        mu: vec![0.0, 1.0, -1.0],
        sd: vec![1.0, 0.5, 2.0],
    };
    let mut k = InterpretedKernel::new(file, 3, &[]).unwrap();
    let mut seen = vec![];
    let s = run_chain(
        &t,
        &mut k,
        &Init::Radius(2.0),
        10,
        50,
        &mut chain_rng(1, 1),
        |_| Ok(()),
        |_, i, _| {
            seen.push((i.n_hess, i.n_grad));
            Ok(())
        },
    )
    .unwrap();
    assert!(seen.iter().all(|&(h, g)| h == 2 && g == 0), "{seen:?}");
    assert_eq!((s.warmup_hess, s.draw_hess), (20, 100));
}

// ---- BridgeStan -------------------------------------------------------------

mod bridgestan_tests {
    use std::ffi::CString;
    use std::sync::Arc;

    use bridgestan::Model;
    use laplace_sample::model::{self, HessianMode};
    use laplace_sample::suite;
    use laplace_sample::target::{BridgeStanTarget, Target};
    use rand::{RngExt, SeedableRng};

    fn target(m: &suite::Compiled) -> BridgeStanTarget {
        let data = m
            .data
            .as_ref()
            .map(|p| CString::new(p.to_string_lossy().as_bytes()).unwrap());
        BridgeStanTarget {
            model: Model::new(m.lib.clone(), data, 1).unwrap(),
        }
    }

    /// Central differences of the gradient, with a step for accuracy, not
    /// the step BridgeStan uses (so the two are independent).
    fn fd_hessian(t: &dyn Target, q: &[f64]) -> Vec<f64> {
        let n = q.len();
        let mut h = vec![0.0; n * n];
        let (mut x, mut gp, mut gm) = (q.to_vec(), vec![0.0; n], vec![0.0; n]);
        for j in 0..n {
            let e = 1e-5 * q[j].abs().max(1.0);
            x[j] = q[j] + e;
            t.log_density_gradient(&x, &mut gp).unwrap();
            x[j] = q[j] - e;
            t.log_density_gradient(&x, &mut gm).unwrap();
            x[j] = q[j];
            for i in 0..n {
                h[i * n + j] = (gp[i] - gm[i]) / (2.0 * e);
            }
        }
        h
    }

    /// Largest |a - b| / max(1, |b|).
    fn rel(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
            .fold(0.0, f64::max)
    }

    /// A2.1 check, on every reference target and both builds: the Hessian
    /// matches finite differences of the gradient, is symmetric, and its
    /// gradient and lp are the gradient call's; the Hessian-vector product
    /// matches `H v`; the two builds agree.
    #[test]
    #[ignore]
    fn hessian_matches_finite_differences_on_the_reference_targets() {
        let mut rng = rand::rngs::ChaCha8Rng::seed_from_u64(7);
        for t in suite::targets() {
            let fd = target(&suite::compile_for(&t, HessianMode::FiniteDiff).unwrap());
            let ad = target(&suite::compile_for(&t, HessianMode::Autodiff).unwrap());
            assert!(ad
                .model
                .info()
                .to_string_lossy()
                .contains("BRIDGESTAN_AD_HESSIAN=true"));
            let n = fd.dim();
            let (mut worst_h, mut worst_hv, mut worst_ad) = (0.0f64, 0.0f64, 0.0f64);
            for _ in 0..5 {
                let q: Vec<f64> = (0..n).map(|_| rng.random_range(-1.5..1.5)).collect();
                let want = fd_hessian(&fd, &q);
                let v: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
                for (build, which) in [(&fd, "finite-diff"), (&ad, "autodiff")] {
                    let (mut g, mut h) = (vec![0.0; n], vec![0.0; n * n]);
                    let lp = build.log_density_hessian(&q, &mut g, &mut h).unwrap();
                    let mut g0 = vec![0.0; n];
                    let lp0 = build.log_density_gradient(&q, &mut g0).unwrap();
                    assert!(
                        (lp - lp0).abs() < 1e-12 * lp0.abs().max(1.0),
                        "{}: lp",
                        t.name
                    );
                    assert!(rel(&g, &g0) < 1e-12, "{}: grad", t.name);
                    for i in 0..n {
                        for j in 0..i {
                            assert!(
                                (h[i * n + j] - h[j * n + i]).abs()
                                    < 1e-8 * h[i * n + j].abs().max(1.0),
                                "{} {which}: not symmetric",
                                t.name
                            );
                        }
                    }
                    worst_h = worst_h.max(rel(&h, &want));
                    let mut hv = vec![0.0; n];
                    build.hessian_vector(&q, &v, &mut hv).unwrap();
                    let hv_want: Vec<f64> = (0..n)
                        .map(|i| (0..n).map(|j| h[i * n + j] * v[j]).sum())
                        .collect();
                    worst_hv = worst_hv.max(rel(&hv, &hv_want));
                    if which == "autodiff" {
                        let mut hfd = vec![0.0; n * n];
                        fd.log_density_hessian(&q, &mut g, &mut hfd).unwrap();
                        worst_ad = worst_ad.max(rel(&h, &hfd));
                    }
                }
            }
            println!(
                "{:<17} dim {n:>2}: Hessian vs FD of gradient {worst_h:.1e}, HVP vs H v {worst_hv:.1e}, \
                 autodiff vs finite-diff {worst_ad:.1e}",
                t.name
            );
            assert!(worst_h < 1e-6, "{}: Hessian off by {worst_h}", t.name);
            assert!(worst_hv < 1e-6, "{}: HVP off by {worst_hv}", t.name);
            assert!(worst_ad < 1e-6, "{}: builds disagree by {worst_ad}", t.name);
        }
    }

    /// A2 review item 1, without circularity: both builds against the
    /// *exact* Hessians, `-I` for the standard normal and `-Sigma^-1` for
    /// the correlated Gaussian (Sigma from its data file); and, where there
    /// is no closed form, the two builds against each other on eight
    /// schools.
    #[test]
    #[ignore]
    fn both_builds_match_the_exact_gaussian_hessians() {
        let mut rng = rand::rngs::ChaCha8Rng::seed_from_u64(11);
        let by_name = |n: &str| suite::targets().into_iter().find(|t| t.name == n).unwrap();
        let exact = |name: &str| -> nalgebra::DMatrix<f64> {
            match name {
                "std_normal_10" => -nalgebra::DMatrix::<f64>::identity(10, 10),
                "corr_gauss_10" => {
                    let d: serde_json::Value =
                        serde_json::from_str(by_name(name).data.unwrap()).unwrap();
                    let rows: Vec<Vec<f64>> = serde_json::from_value(d["Sigma"].clone()).unwrap();
                    let sigma = nalgebra::DMatrix::from_fn(10, 10, |i, j| rows[i][j]);
                    -sigma.try_inverse().unwrap()
                }
                _ => unreachable!(),
            }
        };
        let points = |n: usize, rng: &mut rand::rngs::ChaCha8Rng| -> Vec<Vec<f64>> {
            (0..20)
                .map(|_| (0..n).map(|_| rng.random_range(-3.0..3.0)).collect())
                .collect()
        };
        let hess = |t: &BridgeStanTarget, q: &[f64]| {
            let n = q.len();
            let (mut g, mut h) = (vec![0.0; n], vec![0.0; n * n]);
            t.log_density_hessian(q, &mut g, &mut h).unwrap();
            h
        };
        for name in ["std_normal_10", "corr_gauss_10"] {
            let t = by_name(name);
            let want: Vec<f64> = exact(name).transpose().iter().copied().collect(); // row-major
            for mode in [HessianMode::FiniteDiff, HessianMode::Autodiff] {
                let b = target(&suite::compile_for(&t, mode).unwrap());
                let (mut abs, mut rel_err) = (0.0f64, 0.0f64);
                for q in points(10, &mut rng) {
                    let h = hess(&b, &q);
                    for (x, y) in h.iter().zip(&want) {
                        abs = abs.max((x - y).abs());
                    }
                    rel_err = rel_err.max(rel(&h, &want));
                }
                println!(
                    "{name:<14} {mode:?}: max |H - H_exact| {abs:.1e} (relative {rel_err:.1e})"
                );
                let bound = if mode == HessianMode::Autodiff {
                    1e-12
                } else {
                    1e-8
                };
                assert!(rel_err < bound, "{name} {mode:?}: {rel_err}");
            }
        }
        let t = by_name("eight_schools_nc");
        let fd = target(&suite::compile_for(&t, HessianMode::FiniteDiff).unwrap());
        let ad = target(&suite::compile_for(&t, HessianMode::Autodiff).unwrap());
        let (mut abs, mut rel_err) = (0.0f64, 0.0f64);
        for q in points(10, &mut rng) {
            let (hf, ha) = (hess(&fd, &q), hess(&ad, &q));
            for (x, y) in hf.iter().zip(&ha) {
                abs = abs.max((x - y).abs());
            }
            rel_err = rel_err.max(rel(&hf, &ha));
        }
        println!(
            "eight_schools_nc finite-diff vs autodiff: max abs {abs:.1e} (relative {rel_err:.1e})"
        );
        assert!(rel_err < 1e-8);
    }

    /// A2.1 check: a model built without the flag is rebuilt, once, the
    /// first time an autodiff-Hessian run asks for it; the ordinary build
    /// stays. A fresh cache, so both builds really happen.
    #[test]
    #[ignore]
    fn autodiff_build_is_made_on_first_use_and_cached() {
        let tmp = tempfile::tempdir().unwrap();
        let stan = tmp.path().join("std_normal_10.stan");
        let t = suite::targets()
            .into_iter()
            .find(|t| t.name == "std_normal_10")
            .unwrap();
        std::fs::write(&stan, t.stan).unwrap();
        let cache = tmp.path().join("cache");
        let info = |p: &model::Prepared| {
            let lib = Arc::new(bridgestan::open_library(&p.library).unwrap());
            let m: Model<Arc<bridgestan::StanLibrary>> =
                Model::new(lib, None::<CString>, 1).unwrap();
            m.info().to_string_lossy().into_owned()
        };
        let fd = model::prepare_in(&stan, &cache, HessianMode::FiniteDiff).unwrap();
        assert!(!fd.cache_hit);
        assert!(info(&fd).contains("BRIDGESTAN_AD_HESSIAN=false"));
        let ad = model::prepare_in(&stan, &cache, HessianMode::Autodiff).unwrap();
        assert!(!ad.cache_hit, "rebuilt for autodiff");
        assert_ne!(ad.cache_key, fd.cache_key);
        assert!(info(&ad).contains("BRIDGESTAN_AD_HESSIAN=true"));
        assert!(
            model::prepare_in(&stan, &cache, HessianMode::Autodiff)
                .unwrap()
                .cache_hit
        );
        assert!(
            model::prepare_in(&stan, &cache, HessianMode::FiniteDiff)
                .unwrap()
                .cache_hit
        );
    }

    /// A2 review item 3: an ODE model cannot be built with the autodiff
    /// Hessian, and the error says why and what to do; the same model
    /// builds with finite differences.
    #[test]
    #[ignore]
    fn autodiff_build_of_an_ode_model_fails_with_advice() {
        let tmp = tempfile::tempdir().unwrap();
        let stan = tmp.path().join("decay.stan");
        std::fs::write(
            &stan,
            "functions {
  vector rhs(real t, vector y, real k) { return -k * y; }
}
parameters { real<lower=0> k; }
model {
  array[1] vector[1] y = ode_rk45(rhs, [1.0]', 0.0, {1.0}, k);
  k ~ lognormal(0, 1);
  0.5 ~ normal(y[1][1], 0.1);
}
",
        )
        .unwrap();
        let cache = tmp.path().join("cache");
        let e = model::prepare_in(&stan, &cache, HessianMode::Autodiff).unwrap_err();
        let msg = format!("{e:#}");
        assert!(msg.contains(model::AUTODIFF_BUILD_FAILED), "{msg}");
        assert!(msg.contains("Drop --hessian autodiff"));
        assert!(model::prepare_in(&stan, &cache, HessianMode::FiniteDiff).is_ok());
    }

    /// `n_hess__` follows `n_logp__` for a Hessian sampler, counts every
    /// call, and is absent otherwise; `--hessian autodiff` without a
    /// Hessian sampler is an error.
    #[test]
    #[ignore]
    fn csv_has_n_hess_exactly_for_hessian_samplers() {
        use laplace_sample::sample::{sample, SampleArgs};
        let tmp = tempfile::tempdir().unwrap();
        let args = |sampler: &str, hessian| SampleArgs {
            model: format!(
                "{}/tests/targets/std_normal_10.stan",
                env!("CARGO_MANIFEST_DIR")
            )
            .into(),
            data: None,
            sampler: sampler.into(),
            chains: Some(1),
            parallel_chains: None,
            warmup: Some(20),
            draws: Some(30),
            thin: Some(3),
            seed: Some(1),
            init: vec![],
            set: vec![],
            output_dir: tmp.path().to_path_buf(),
            output: Default::default(),
            hessian: Some(hessian),
        };
        let header = |p: &std::path::Path| -> (Vec<String>, Vec<Vec<String>>) {
            let text = std::fs::read_to_string(p).unwrap();
            let mut body = text.lines().filter(|l| !l.starts_with('#'));
            let h = body.next().unwrap().split(',').map(String::from).collect();
            (
                h,
                body.map(|l| l.split(',').map(String::from).collect())
                    .collect(),
            )
        };
        let k = super::fixture("hessian_probe.lapis");
        let p = &sample(&args(&k, HessianMode::FiniteDiff)).unwrap().files[0];
        let (h, rows) = header(p);
        assert_eq!(&h[7..10], ["n_grad__", "n_logp__", "n_hess__"]);
        let text = std::fs::read_to_string(p).unwrap();
        assert!(text
            .lines()
            .any(|l| l == "# laplace_hessian = finite_difference"));
        assert_eq!(rows.len(), 10);
        // two calls per step; a thinned row carries the steps since the last
        assert_eq!(rows[0][9], "2");
        assert!(rows[1..].iter().all(|r| r[9] == "6"), "{rows:?}");
        let p = &sample(&args("mala", HessianMode::FiniteDiff))
            .unwrap()
            .files[0];
        assert!(!header(p).0.contains(&"n_hess__".to_string()));
        assert!(!std::fs::read_to_string(p)
            .unwrap()
            .contains("laplace_hessian"));
        let e = sample(&args("mala", HessianMode::Autodiff)).unwrap_err();
        assert!(
            e.to_string().contains("never calls log_density_hessian"),
            "{e}"
        );
    }
}
