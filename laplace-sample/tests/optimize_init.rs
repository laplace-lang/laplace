//! Extensions E5 end to end: `init { optimize(...) }` in a `.lapsampler`,
//! through `laplace-sample sample`.
//!
//! Compiles a Stan model (BridgeStan), so ignored by default:
//!   cargo test -p laplace-sample --test optimize_init -- --ignored

use std::path::{Path, PathBuf};
use std::process::Command;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/optimize")
}

fn sample(out: &Path, extra: &[&str]) -> std::process::Output {
    let f = fixtures();
    Command::new(env!("CARGO_BIN_EXE_laplace-sample"))
        .arg("sample")
        .arg(f.join("mixture_2.stan"))
        .arg("--sampler")
        .arg(f.join("modes.lapsampler"))
        .args(["--seed", "5", "--output-dir"])
        .arg(out)
        .args(extra)
        .output()
        .unwrap()
}

fn header(path: &Path, key: &str) -> String {
    let text = std::fs::read_to_string(path).unwrap();
    let prefix = format!("# {key} = ");
    text.lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("{key} missing in {}", path.display()))
        .to_string()
}

#[test]
#[ignore]
fn chains_start_at_modes_recorded_in_the_header() {
    let tmp = std::env::temp_dir().join(format!("laplace-optimize-{}", std::process::id()));
    let (a, b) = (tmp.join("a"), tmp.join("b"));
    // `starts` sets the number of chains.
    let run = sample(&a, &[]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    // B1.5: the run's summary says what the ensemble is.
    assert!(String::from_utf8_lossy(&run.stderr)
        .contains("cross-chain R-hat is not meaningful for them"));
    let csvs: Vec<PathBuf> = (1..=6)
        .map(|c| a.join(format!("mixture_2-{c}.csv")))
        .collect();
    assert!(csvs.iter().all(|p| p.is_file()));
    assert!(!a.join("mixture_2-7.csv").exists());
    let mut sides = vec![];
    for p in &csvs {
        assert_eq!(
            header(p, "laplace_init"),
            "optimize(method = lbfgs, starts = 6, iterations = 200, on_failure = restart)"
        );
        assert_eq!(header(p, "laplace_optimum_restarts"), "0");
        assert!(header(p, "laplace_ensemble").contains("cross-chain R-hat is not meaningful"));
        let q: Vec<f64> = header(p, "laplace_optimum_unconstrained")
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        // A mode of the mixture: both coordinates near +2 or both near -2.
        assert!(
            q.iter().all(|x| (x.abs() - 2.0).abs() < 1e-3) && q[0] * q[1] > 0.0,
            "{q:?}"
        );
        sides.push(q[0] > 0.0);
        assert!(header(p, "laplace_optimum_iterations").contains("converged"));
    }
    // Different starts found different modes.
    assert!(sides.contains(&true) && sides.contains(&false), "{sides:?}");
    // The same seed gives the same optima and the same CSVs.
    let run = sample(&b, &[]);
    assert!(run.status.success());
    for c in 1..=6 {
        let name = format!("mixture_2-{c}.csv");
        assert_eq!(
            std::fs::read(a.join(&name)).unwrap(),
            std::fs::read(b.join(&name)).unwrap()
        );
    }
    // --chains must agree with starts.
    let run = sample(&tmp.join("c"), &["--chains", "4"]);
    assert!(!run.status.success());
    let err = String::from_utf8_lossy(&run.stderr);
    assert!(
        err.contains("--chains 4 disagrees with the sampler's `optimize(starts = 6)`"),
        "{err}"
    );
    let run = sample(&tmp.join("d"), &["--chains", "6"]);
    assert!(run.status.success());
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Rough edge 52: L-BFGS finds `x ~ normal(1000, 1)`'s peak exactly, where
/// the gradient is 0 and nuts-rs refused to start ("bad initial gradient").
/// It now starts a tiny fixed distance away, so the run still depends only
/// on the seed.
#[test]
#[ignore]
fn nuts_starts_at_an_exact_peak() {
    let f = fixtures();
    let tmp = std::env::temp_dir().join(format!("laplace-optimize-peak-{}", std::process::id()));
    let run = |dir: &Path| {
        Command::new(env!("CARGO_BIN_EXE_laplace-sample"))
            .arg("sample")
            .arg(f.join("far_peak.stan"))
            .arg("--sampler")
            .arg(f.join("nuts_from_modes.lapsampler"))
            .args(["--seed", "1", "--output-dir"])
            .arg(dir)
            .output()
            .unwrap()
    };
    let out = run(&tmp.join("a"));
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(tmp.join("a/far_peak-1.csv")).unwrap();
    let mut rows = text.lines().filter(|l| !l.starts_with('#'));
    let head: Vec<&str> = rows.next().unwrap().split(',').collect();
    let x = head.iter().position(|h| *h == "x").unwrap();
    let xs: Vec<f64> = rows
        .map(|l| l.split(',').nth(x).unwrap().parse().unwrap())
        .collect();
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    assert!((mean - 1000.0).abs() < 0.3, "{mean}");
    // Deterministic.
    assert!(run(&tmp.join("b")).status.success());
    assert_eq!(
        std::fs::read(tmp.join("a/far_peak-1.csv")).unwrap(),
        std::fs::read(tmp.join("b/far_peak-1.csv")).unwrap()
    );
}

/// Rough edge 53: on the bean model, a first L-BFGS step from a random
/// start can land where the density is 0 (-inf), which used to end the
/// start; several seeds lost all four. Each now retries from its best
/// point with a shorter first step.
#[test]
#[ignore]
fn optimize_survives_a_step_onto_a_zero_density() {
    let f = fixtures();
    for seed in ["1", "2", "3", "4", "5", "6"] {
        let tmp = std::env::temp_dir().join(format!(
            "laplace-optimize-beans-{}-{seed}",
            std::process::id()
        ));
        let out = Command::new(env!("CARGO_BIN_EXE_laplace-sample"))
            .arg("sample")
            .arg(f.join("beans.stan"))
            .arg("--data")
            .arg(f.join("beans.json"))
            .arg("--sampler")
            .arg(f.join("nuts_from_modes.lapsampler"))
            .args(["--seed", seed, "--output-dir"])
            .arg(&tmp)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "seed {seed}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
