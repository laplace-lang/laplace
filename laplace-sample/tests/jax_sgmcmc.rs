//! JAX step 9: batched targets and the stochastic-gradient kernels
//! `sgld` and `sghmc`.
//!
//! The model is a conjugate linear regression, so the posterior is known
//! exactly: `y ~ normal(X beta, 1)`, `beta ~ normal(0, 10)`. With
//! N = 2000 observations in batches of 50, both kernels must recover the
//! posterior means and sds. Their `noise = 0.1` widens the variance by
//! up to about 10% (the sds by up to 5%), which the tolerances allow for;
//! `mala` on the same target reads the whole data each step and must be
//! exact. The posterior correlations reach -0.7 and the kernels'
//! preconditioner is diagonal, so they need many steps: 200,000 per
//! chain (about 6 s on a CPU for both).

use std::path::{Path, PathBuf};
use std::process::Command;

use nalgebra::{DMatrix, DVector};
use serde_json::json;

const N: usize = 2000;
const D: usize = 3;

const FUNCTIONS: &str = "functions {
  real prior(vector beta) { return normal_lpdf(beta | 0, 10); }
  real lik(matrix X, vector y, vector beta) { return normal_lpdf(y | X * beta, 1); }
}
";

fn sampler(kernel: &str) -> String {
    format!(
        "sampler lr {{\n  target {{\n    data {{\n      int<lower=1> N;\n      int<lower=1> D;\n      \
         batch(50) {{ matrix[N, D] X; vector[N] y; }}\n    }}\n    parameters {{ vector[D] beta; }}\n    \
         log_prior = ./model.lapis::prior(beta);\n    \
         log_likelihood = ./model.lapis::lik(X, y, beta);\n  }}\n  kernel {{ rest : {kernel}; }}\n}}\n"
    )
}

/// Deterministic data: correlated columns, so the posterior is not
/// axis-aligned, and noise from a hash of the row.
fn data() -> (DMatrix<f64>, DVector<f64>) {
    let u = |i: usize, j: usize| {
        ((i * 7919 + j * 104_729) as f64 * 0.618_033_988_7).fract() * 2.0 - 1.0
    };
    let x = DMatrix::from_fn(N, D, |i, j| {
        let common = u(i, 99);
        1.7 * u(i, j) + 0.6 * common + j as f64 * 0.3
    });
    let beta = DVector::from_vec(vec![0.8, -1.5, 0.3]);
    // Sum of uniforms: near-normal noise with sd 1.
    let noise = DVector::from_fn(N, |i, _| (0..12).map(|k| u(i, 200 + k)).sum::<f64>() / 2.0);
    let y = &x * beta + noise;
    (x, y)
}

/// The exact posterior's mean and sd.
fn truth(x: &DMatrix<f64>, y: &DVector<f64>) -> (Vec<f64>, Vec<f64>) {
    let prec = x.transpose() * x + DMatrix::identity(D, D) / 100.0;
    let cov = prec.try_inverse().unwrap();
    let mean = &cov * (x.transpose() * y);
    (
        mean.iter().copied().collect(),
        (0..D).map(|j| cov[(j, j)].sqrt()).collect(),
    )
}

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("jax_sgmcmc_{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("model.lapis"), FUNCTIONS).unwrap();
    let (x, y) = data();
    let rows: Vec<Vec<f64>> = (0..N).map(|i| x.row(i).iter().copied().collect()).collect();
    let json = json!({"N": N, "D": D, "X": rows, "y": y.iter().collect::<Vec<_>>()});
    std::fs::write(d.join("lr.json"), json.to_string()).unwrap();
    for (file, kernel) in [("sgld", "sgld()"), ("sghmc", "sghmc()"), ("mala", "mala()")] {
        std::fs::write(d.join(format!("{file}.lapsampler")), sampler(kernel)).unwrap();
    }
    std::fs::write(
        d.join("m.stan"),
        "parameters { real x; } model { x ~ normal(0, 1); }",
    )
    .unwrap();
    d
}

/// `(succeeded, stdout, stderr)` of `laplace-sample` in `dir`.
fn cli(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut c = Command::new(env!("CARGO_BIN_EXE_laplace-sample"));
    c.current_dir(dir)
        .args(args)
        .env("LAPLACE_JAX_CACHE", dir.join("cache"))
        .env("PYTHONPATH", repo.join("laplace-jax/src"));
    if let Ok(p) = std::env::var("LAPLACE_PYTHON") {
        c.env("LAPLACE_PYTHON", p);
    }
    let out = c.output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The draws of `beta`, every chain pooled.
fn draws(dir: &Path, stdout: &str) -> Vec<Vec<f64>> {
    let mut out = vec![vec![]; D];
    for p in stdout.lines() {
        let text = std::fs::read_to_string(dir.join(p)).unwrap();
        let mut lines = text.lines().filter(|l| !l.starts_with('#'));
        let head: Vec<&str> = lines.next().unwrap().split(',').collect();
        let at: Vec<usize> = (1..=D)
            .map(|j| head.iter().position(|h| *h == format!("beta.{j}")).unwrap())
            .collect();
        for l in lines {
            let row: Vec<f64> = l.split(',').map(|v| v.parse().unwrap()).collect();
            for (j, a) in at.iter().enumerate() {
                out[j].push(row[*a]);
            }
        }
    }
    out
}

/// Nothing about a stochastic-gradient kernel in the wrong place reaches
/// Python.
#[test]
fn sg_kernels_are_refused_where_they_cannot_run() {
    let d = dir("refused");
    for (args, want) in [
        (
            vec!["sample", "m.stan", "--sampler", "sgld"],
            "`sgld` is a stochastic-gradient kernel: it runs on the JAX backend",
        ),
        (
            vec!["sample", "m.stan", "--sampler", "sgld", "--backend", "jax"],
            "a Stan model has none",
        ),
        (
            vec![
                "sample",
                "--backend",
                "jax",
                "--sampler",
                "sgld.lapsampler",
                "--data",
                "lr.json",
                "--set",
                "batch_size=5000",
            ],
            "the batch size 5000 is larger than the data (2000 observations)",
        ),
    ] {
        let (ok, _, err) = cli(&d, &args);
        assert!(!ok && err.contains(want), "{args:?}: {err}");
        assert!(!err.contains("Traceback"), "{args:?}: {err}");
    }
}

#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn sgld_and_sghmc_recover_a_linear_regression() {
    let d = dir("lr");
    let (x, y) = data();
    let (mean, sd) = truth(&x, &y);
    for (kernel, steps) in [
        ("mala", ["1000", "2000", "1"]),
        ("sgld", ["2000", "200000", "50"]),
        ("sghmc", ["2000", "200000", "50"]),
    ] {
        let out = d.join(kernel);
        let (ok, stdout, err) = cli(
            &d,
            &[
                "sample",
                "--backend",
                "jax",
                "--sampler",
                &format!("{kernel}.lapsampler"),
                "--data",
                "lr.json",
                "--chains",
                "8",
                "--seed",
                "11",
                "--warmup",
                steps[0],
                "--draws",
                steps[1],
                "--thin",
                steps[2],
                "--output-dir",
                out.to_str().unwrap(),
            ],
        );
        assert!(ok, "{kernel}: {err}");
        // The header names both halves and the batch size, so the run can
        // be repeated from its files.
        let first = std::fs::read_to_string(d.join(stdout.lines().next().unwrap())).unwrap();
        assert!(
            first.contains(
                "\n# laplace_target = prior + lik, batches of 50 (./model.lapis, sha256: "
            ),
            "{first}"
        );
        let beta = draws(&d, &stdout);
        for j in 0..D {
            let n = beta[j].len() as f64;
            let m = beta[j].iter().sum::<f64>() / n;
            let s = (beta[j].iter().map(|v| (v - m).powi(2)).sum::<f64>() / n).sqrt();
            let z = (m - mean[j]) / sd[j];
            let ratio = s / sd[j];
            eprintln!(
                "{kernel} beta.{}: mean err {z:+.3} sd, sd ratio {ratio:.3}",
                j + 1
            );
            assert!(
                z.abs() < 0.25,
                "{kernel} beta.{}: mean {m} vs {}",
                j + 1,
                mean[j]
            );
            let (lo, hi) = if kernel == "mala" {
                (0.93, 1.07)
            } else {
                (0.95, 1.15)
            };
            assert!(
                (lo..hi).contains(&ratio),
                "{kernel} beta.{}: sd {s} vs {} (ratio {ratio})",
                j + 1,
                sd[j]
            );
        }
    }
}

/// S12 and S14: the data as a directory of `.npy` files gives the JSON
/// run's draws exactly, the `.npz` holds them, and each file says what its
/// `lp__` is.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn data_and_draws_as_arrays() {
    use laplace::arrays::{Arrays, Values};
    let d = dir("arrays");
    let (x, y) = data();
    std::fs::create_dir(d.join("lr")).unwrap();
    let npy = |name: &str, descr: &str, shape: String, bytes: Vec<u8>| {
        let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}\n");
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((dict.len() as u16).to_le_bytes());
        out.extend(dict.as_bytes());
        out.extend(bytes);
        std::fs::write(d.join("lr").join(format!("{name}.npy")), out).unwrap();
    };
    npy("N", "<i8", "()".into(), N.to_le_bytes().to_vec());
    npy("D", "<i8", "()".into(), D.to_le_bytes().to_vec());
    let rows = (0..N).flat_map(|i| (0..D).map(move |j| (i, j)));
    let x = rows.flat_map(|ij| x[ij].to_le_bytes()).collect();
    npy("X", "<f8", format!("({N}, {D})"), x);
    let y = y.iter().flat_map(|v| v.to_le_bytes()).collect();
    npy("y", "<f8", format!("({N},)"), y);

    let run = |sampler: &str, data: &str, out: &str, extra: &[&str]| {
        let mut args = vec![
            "sample",
            "--backend",
            "jax",
            "--sampler",
            sampler,
            "--data",
            data,
            "--chains",
            "2",
            "--seed",
            "4",
            "--warmup",
            "100",
            "--draws",
            "200",
            "--output-dir",
            out,
        ];
        args.extend(extra);
        let (ok, stdout, err) = cli(&d, &args);
        assert!(ok, "{err}");
        assert!(err.contains("summary: max R-hat"), "{err}");
        stdout
    };
    for (kernel, lp) in [
        ("mala", "target (constants included)"),
        ("sgld", "batch estimate (50 of 2000)"),
    ] {
        let sampler = format!("{kernel}.lapsampler");
        run(&sampler, "lr.json", "json", &[]);
        let files = run(&sampler, "lr", "npy", &[]);
        for c in 1..=2 {
            let read =
                |o: &str| std::fs::read_to_string(d.join(o).join(format!("{kernel}-{c}.csv")));
            let text = read("npy").unwrap();
            assert_eq!(read("json").unwrap(), text);
            assert!(text.contains(&format!("\n# lp__ = {lp}\n")), "{text}");
        }
        let npz = run(&sampler, "lr", "npz", &["--output-format", "npz"]);
        assert_eq!(npz, format!("npz/{kernel}.npz\n"));
        let a = Arrays::open(&d.join(npz.trim())).unwrap();
        let (info, beta) = a.read("beta").unwrap().unwrap();
        assert_eq!(info.shape, [2, 200, D]);
        let Values::Real(beta) = beta else { panic!() };
        let pooled = draws(&d, &files);
        for (i, b) in beta.iter().enumerate() {
            assert_eq!(*b, pooled[i % D][i / D]);
        }
    }

    // A bound is checked where the array is read.
    let text = std::fs::read_to_string(d.join("mala.lapsampler")).unwrap();
    let bounded = text.replace("vector[N] y;", "vector<lower=0>[N] y;");
    std::fs::write(d.join("bounded.lapsampler"), bounded).unwrap();
    let args = [
        "sample",
        "--backend",
        "jax",
        "--sampler",
        "bounded.lapsampler",
        "--data",
        "lr",
    ];
    let (ok, _, err) = cli(&d, &args);
    assert!(!ok && err.contains("below its lower bound 0"), "{err}");
    assert!(!err.contains("Traceback"), "{err}");
}

/// S10 and S11 together: a stack of matrices split into batches, whose
/// functions size arrays by `size(A)` (the batch's length, not N), read by
/// a kernel that starts on a batch, reads it in `init { }` and keeps an
/// `array[N]` in its state.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn a_stack_of_matrices_runs_in_batches() {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_sgmcmc_stacks");
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(
        d.join("model.lapis"),
        "functions {
  real prior(vector b) { return normal_lpdf(b | 0, 1); }
  real lik(array[] matrix A, array[] vector y, vector b) {
    array[size(A)] matrix[rows(A[1]), 1] mu = batch_multiply(A, to_matrix(b));
    real total = 0;
    for (i in 1:size(A)) {
      total += normal_lpdf(y[i] | mu[i][:, 1], 1);
    }
    return total;
  }
}
",
    )
    .unwrap();
    std::fs::write(
        d.join("walk.lapis"),
        "kernel walk : jax uses batches {
  state {
    real start;
    array[2] vector[dim] hist;
  }
  init {
    (real l, vector[dim] g) = log_density_grad_batch(q);
    start = l - lp;
    hist[1] = q;
    hist[2] = q;
  }
  step {
    for (i in 1:size(hist)) {
      hist[i] = 0.5 * (hist[i] + q);
    }
    stat(\"start\", start);
    vector[dim] x = q + 1e-4 * grad + 0.01 * std_normal_rng(dim) + 0 * hist[2];
    (real l, vector[dim] g) = log_density_grad_batch(x);
    move(x);
  }
}
",
    )
    .unwrap();
    std::fs::write(
        d.join("s.lapsampler"),
        "sampler s {
  target {
    data { int<lower=1> N; batch(5) { array[N] matrix[2, 3] A; array[N] vector[2] y; } }
    parameters { vector[3] b; }
    log_prior = ./model.lapis::prior(b);
    log_likelihood = ./model.lapis::lik(A, y, b);
  }
  kernel { rest : ./walk.lapis(); }
}
",
    )
    .unwrap();
    // y = A b exactly, b = (1, -1, 0.5).
    let (n, b) = (40, [1.0, -1.0, 0.5]);
    let a: Vec<Vec<Vec<f64>>> = (0..n)
        .map(|i| {
            (0..2)
                .map(|r| {
                    (0..3)
                        .map(|c| ((i * 7 + r * 3 + c * 5) % 11) as f64 / 5.0 - 1.0)
                        .collect()
                })
                .collect()
        })
        .collect();
    let y: Vec<Vec<f64>> = a
        .iter()
        .map(|m| {
            m.iter()
                .map(|r| r.iter().zip(b).map(|(x, b)| x * b).sum())
                .collect()
        })
        .collect();
    std::fs::write(
        d.join("d.json"),
        json!({"N": n, "A": a, "y": y}).to_string(),
    )
    .unwrap();
    let run = |chains: &str, out: &str| {
        cli(
            &d,
            &[
                "sample",
                "--backend",
                "jax",
                "--sampler",
                "s.lapsampler",
                "--data",
                "d.json",
                "--chains",
                chains,
                "--seed",
                "2",
                "--warmup",
                "20",
                "--draws",
                "4000",
                "--output-dir",
                out,
            ],
        )
    };
    let (ok, stdout, err) = run("2", "out");
    assert!(ok, "{err}");
    // It climbs to b from a random start.
    let mut last = vec![];
    for p in stdout.lines() {
        let text = std::fs::read_to_string(d.join(p)).unwrap();
        let mut lines = text.lines().filter(|l| !l.starts_with('#'));
        let head: Vec<String> = lines.next().unwrap().split(',').map(String::from).collect();
        let rows: Vec<Vec<f64>> = lines
            .map(|l| l.split(',').map(|v| v.parse().unwrap()).collect())
            .collect();
        for (j, want) in b.iter().enumerate() {
            let at = head
                .iter()
                .position(|h| *h == format!("b.{}", j + 1))
                .unwrap();
            let tail = &rows[rows.len() / 2..];
            let m = tail.iter().map(|r| r[at]).sum::<f64>() / tail.len() as f64;
            last.push((m, *want));
        }
    }
    for (m, want) in &last {
        assert!((m - want).abs() < 0.2, "{last:?}");
    }
}

/// Rough edge 60: on a neural network the curvature changes sign along
/// the chain's path, and the warmup's preconditioner used to average it
/// to almost 0 -- weights of 1e154, with no error and a normal-looking
/// CSV. The preconditioner now averages the curvature's square, which
/// cannot cancel. One hidden layer of 8 tanh units, 24 weights, 1000
/// observations with a gap in the middle, batches of 100.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn sgld_and_sghmc_stay_bounded_on_a_neural_network() {
    const NET: &str = "functions {
  real prior(matrix W, vector v) {
    return normal_lpdf(to_vector(W) | 0, 2) + normal_lpdf(v | 0, 1);
  }
  real likelihood(matrix X, vector y, matrix W, vector v) {
    vector[rows(X)] f = tanh(X * W) * v;
    return normal_lpdf(y | f, 0.3);
  }
}
";
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_sgmcmc_network");
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("network.lapis"), NET).unwrap();
    let n = 1000;
    let xs: Vec<f64> = (0..n)
        .map(|i| {
            // Evenly over [-2, -0.6] and [0.6, 2]: nothing in the gap.
            let u = i as f64 / (n - 1) as f64;
            if u < 0.5 {
                -2.0 + 2.8 * u
            } else {
                0.6 + 2.8 * (u - 0.5)
            }
        })
        .collect();
    let ys: Vec<f64> = xs
        .iter()
        .enumerate()
        .map(|(i, x)| x.sin() * 1.5 + 0.3 * (((i * 7919) as f64 * 0.618_033_988_7).fract() - 0.5))
        .collect();
    let rows: Vec<Vec<f64>> = xs.iter().map(|x| vec![1.0, *x]).collect();
    std::fs::write(
        d.join("net.json"),
        json!({"N": n, "H": 8, "X": rows, "y": ys}).to_string(),
    )
    .unwrap();
    for kernel in ["sgld", "sghmc"] {
        std::fs::write(
            d.join(format!("{kernel}.lapsampler")),
            format!(
                "sampler network {{\n  target {{\n    data {{\n      int<lower=1> N;\n      \
                 int<lower=1> H;\n      batch(100) {{ matrix[N, 2] X; vector[N] y; }}\n    }}\n    \
                 parameters {{ matrix[2, H] W; vector[H] v; }}\n    \
                 log_prior = ./network.lapis::prior(W, v);\n    \
                 log_likelihood = ./network.lapis::likelihood(X, y, W, v);\n  }}\n  \
                 kernel {{ rest : {kernel}(); }}\n}}\n"
            ),
        )
        .unwrap();
        let out = d.join(kernel);
        let (ok, stdout, err) = cli(
            &d,
            &[
                "sample",
                "--backend",
                "jax",
                "--sampler",
                &format!("{kernel}.lapsampler"),
                "--data",
                "net.json",
                "--chains",
                "8",
                "--seed",
                "3",
                "--warmup",
                "2000",
                "--draws",
                "20000",
                "--thin",
                "20",
                "--output-dir",
                out.to_str().unwrap(),
            ],
        );
        assert!(ok, "{kernel}: {err}");
        let mut largest = 0f64;
        for p in stdout.lines() {
            let text = std::fs::read_to_string(d.join(p)).unwrap();
            let mut lines = text.lines().filter(|l| !l.starts_with('#'));
            let head: Vec<&str> = lines.next().unwrap().split(',').collect();
            let at: Vec<usize> = (0..head.len())
                .filter(|&k| head[k].starts_with("W.") || head[k].starts_with("v."))
                .collect();
            assert_eq!(at.len(), 24, "{head:?}");
            for l in lines {
                let row: Vec<f64> = l.split(',').map(|v| v.parse().unwrap()).collect();
                for &k in &at {
                    assert!(row[k].is_finite(), "{kernel}: {}", row[k]);
                    largest = largest.max(row[k].abs());
                }
            }
        }
        eprintln!("{kernel}: largest |weight| {largest:.3}");
        assert!(largest < 50.0, "{kernel}: a weight reached {largest}");
    }
}
