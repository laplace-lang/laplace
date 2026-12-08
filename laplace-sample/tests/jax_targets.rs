//! JAX step 5: a `.lapsampler`'s `target { }` against the same model
//! written in Stan (the JAX backend spec, section 10.4).
//!
//! For each model, at random points on the unconstrained scale, the JAX
//! target's log density *differences* and gradient must equal BridgeStan's
//! (never raw values: `~` drops constants). That checks the transforms and
//! their Jacobians, the layout of the unconstrained vector (a matrix
//! column by column), the data's conversion, and the compiled functions,
//! together. This side's constraining (the CSV values) and column names
//! are checked against Stan's `param_constrain` and `param_names`.
//!
//! The end-to-end runs (`laplace sample --backend jax` on a `target { }`)
//! are in `jax_backend.rs`.
//!
//! Ignored by default (it needs Python with jax, and BridgeStan):
//!
//!   LAPLACE_PYTHON=laplace-jax/.venv/bin/python \
//!     cargo test -p laplace-sample --test jax_targets -- --ignored

use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use laplace_sample::jax_target;
use laplace_sample::lapsampler::SamplerFile;
use serde_json::json;

struct Case {
    name: &'static str,
    stan: &'static str,
    functions: &'static str,
    target: &'static str,
    data: serde_json::Value,
}

fn cases() -> Vec<Case> {
    vec![
        // Lower bounds, a vectorized density.
        Case {
            name: "normal",
            stan: "data { int<lower=0> N; vector[N] y; }
parameters { real mu; real<lower=0> sigma; }
model {
  y ~ normal(mu, sigma);
  mu ~ normal(0, 10);
  sigma ~ exponential(1);
}
",
            functions: "functions {
  real normal_model(vector y, real mu, real sigma) {
    return normal_lpdf(y | mu, sigma) + normal_lpdf(mu | 0, 10)
           + exponential_lpdf(sigma | 1);
  }
}
",
            target: "data { int<lower=0> N; vector[N] y; }
    parameters { real mu; real<lower=0> sigma; }
    log_density = ./normal.lapkernel::normal_model(y, mu, sigma);",
            data: json!({"N": 4, "y": [0.3, -1.2, 2.5, 0.9]}),
        },
        // Every kind of bound, bounds from the data, vector parameters.
        Case {
            name: "bounds",
            stan: "data { real lo; real<lower=lo> hi; }
parameters {
  real<lower=-1, upper=2> a;
  real<upper=3> b;
  vector<lower=0.5>[3] v;
  real<lower=lo, upper=hi> c;
  vector<lower=-2, upper=lo>[2] w;
}
model {
  target += normal_lpdf(a | 0.5, 1) + normal_lpdf(b | 1, 2);
  target += gamma_lpdf(v | 2, 1.5) + beta_lpdf((c - lo) / (hi - lo) | 2, 3);
  target += normal_lpdf(w | -1, 0.7);
}
",
            functions: "functions {
  real bounded(real lo, real hi, real a, real b, vector v, real c, vector w) {
    return normal_lpdf(a | 0.5, 1) + normal_lpdf(b | 1, 2) + gamma_lpdf(v | 2, 1.5)
           + beta_lpdf((c - lo) / (hi - lo) | 2, 3) + normal_lpdf(w | -1, 0.7);
  }
}
",
            target: "data { real lo; real<lower=lo> hi; }
    parameters {
      real<lower=-1, upper=2> a;
      real<upper=3> b;
      vector<lower=0.5>[3] v;
      real<lower=lo, upper=hi> c;
      vector<lower=-2, upper=lo>[2] w;
    }
    log_density = ./bounds.lapkernel::bounded(lo, hi, a, b, v, c, w);",
            data: json!({"lo": 0.25, "hi": 4.0}),
        },
        // A matrix parameter (its layout), sizes from the data, an int
        // array indexing a vector, a loop, a helper function.
        Case {
            name: "grouped",
            stan: "data {
  int<lower=1> K;
  int<lower=1> J;
  matrix[K, 2] X;
  vector[K] y;
  array[K] int<lower=1, upper=J> g;
}
parameters { matrix[J, 2] B; vector<lower=0>[J] tau; real<lower=0, upper=1> rho; }
model {
  target += normal_lpdf(to_vector(B) | 0, 1) + lognormal_lpdf(tau | 0, 1);
  for (k in 1:K) {
    target += normal_lpdf(y[k] | dot_product(X[k], B[g[k]]) + rho * B[g[k], 2], tau[g[k]]);
  }
}
",
            functions: "functions {
  real one(matrix X, vector y, matrix B, vector tau, real rho, int k, int j) {
    return normal_lpdf(y[k] | dot_product(row(X, k), row(B, j)) + rho * B[j, 2], tau[j]);
  }
  real grouped(matrix X, vector y, array[] int g, matrix B, vector tau, real rho) {
    real total = normal_lpdf(to_vector(B) | 0, 1) + lognormal_lpdf(tau | 0, 1);
    for (k in 1:rows(X)) {
      total += one(X, y, B, tau, rho, k, g[k]);
    }
    return total;
  }
}
",
            target: "data {
      int<lower=1> K;
      int<lower=1> J;
      matrix[K, 2] X;
      vector[K] y;
      array[] int<lower=1, upper=J> g;
    }
    parameters { matrix[J, 2] B; vector<lower=0>[J] tau; real<lower=0, upper=1> rho; }
    log_density = ./grouped.lapkernel::grouped(X, y, g, B, tau, rho);",
            data: json!({
                "K": 5, "J": 3,
                "X": [[1.0, 0.5], [0.2, -1.0], [1.5, 0.3], [-0.7, 0.8], [0.4, 0.4]],
                "y": [0.6, -0.9, 1.8, 0.1, 0.7],
                "g": [1, 3, 2, 3, 1],
            }),
        },
    ]
}

/// Evaluates each case's target at its points: value and gradient.
const EVAL: &str = r#"
import json, sys
import laplace_jax
laplace_jax.use_precision("float64")
import jax, jax.numpy as jnp
from laplace_jax.target import build
out = []
for c in json.load(open(sys.argv[1])):
    fn, names = build(c["config"])
    vg = jax.jit(jax.value_and_grad(fn))
    lps, grads = [], []
    for x in c["points"]:
        lp, g = vg(jnp.asarray(x, dtype=float))
        lps.append(float(lp))
        grads.append([float(v) for v in g])
    out.append({"names": names, "lp": lps, "grad": grads})
print(json.dumps(out))
"#;

/// Deterministic points in [-1.5, 1.5]^dim.
fn points(dim: usize, n: usize) -> Vec<Vec<f64>> {
    let mut s: u64 = 0x5eed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 3.0 - 1.5
    };
    (0..n).map(|_| (0..dim).map(|_| next()).collect()).collect()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

#[test]
#[ignore = "needs LAPLACE_PYTHON with jax, and BridgeStan"]
fn targets_agree_with_the_same_model_in_stan() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_targets");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut inputs = vec![];
    let mut stan_side = vec![];
    for c in cases() {
        std::fs::write(dir.join(format!("{}.stan", c.name)), c.stan).unwrap();
        std::fs::write(dir.join(format!("{}.lapkernel", c.name)), c.functions).unwrap();
        let data = dir.join(format!("{}.json", c.name));
        std::fs::write(&data, c.data.to_string()).unwrap();
        let sampler = dir.join(format!("{}.lapsampler", c.name));
        std::fs::write(
            &sampler,
            format!(
                "sampler {} {{\n  target {{\n    {}\n  }}\n  kernel {{ rest : mala(); }}\n}}\n",
                c.name, c.target
            ),
        )
        .unwrap();
        let f = SamplerFile::load(&sampler).unwrap_or_else(|es| {
            panic!(
                "{}",
                es.iter()
                    .map(|e| e.to_string())
                    .collect::<Vec<_>>()
                    .join("\n")
            )
        });
        let spec = f.target.as_ref().expect("a target");
        let prepared = jax_target::prepare(spec, Some(&data)).unwrap();

        let stan = laplace_sample::model::prepare(&dir.join(format!("{}.stan", c.name))).unwrap();
        let lib = Arc::new(bridgestan::open_library(&stan.library).unwrap());
        let model = bridgestan::Model::new(
            lib,
            Some(std::ffi::CString::new(data.to_str().unwrap()).unwrap()),
            1,
        )
        .unwrap();
        let dim = model.param_unc_num();
        let layout = &prepared.layout;
        assert_eq!(layout.dim(), dim, "{}", c.name);
        let stan_names: Vec<String> = model
            .param_names(false, false)
            .split(',')
            .map(String::from)
            .collect();
        assert_eq!(layout.columns(), stan_names, "{}: column names", c.name);

        let pts = points(dim, 12);
        let mut lps = vec![];
        let mut grads = vec![];
        let mut out = vec![0.0; dim];
        let mut mine = vec![];
        for x in &pts {
            let mut g = vec![0.0; dim];
            lps.push(model.log_density_gradient(x, true, true, &mut g).unwrap());
            grads.push(g);
            // This side's constraining is Stan's.
            model
                .param_constrain(
                    x,
                    false,
                    false,
                    &mut out,
                    None::<&mut bridgestan::Rng<Arc<bridgestan::StanLibrary>>>,
                )
                .unwrap();
            layout.constrain(x, &mut mine);
            for (a, b) in mine.iter().zip(&out) {
                assert!(
                    close(*a, *b, 1e-13),
                    "{}: constrained {mine:?} vs Stan {out:?}",
                    c.name
                );
            }
        }
        inputs.push(json!({"config": prepared.config, "points": pts}));
        stan_side.push((c.name, lps, grads));
    }

    let file = dir.join("cases.json");
    std::fs::write(&file, serde_json::Value::Array(inputs).to_string()).unwrap();
    let python = std::env::var("LAPLACE_PYTHON").unwrap_or_else(|_| "python3".into());
    let out = Command::new(python)
        .args(["-c", EVAL, file.to_str().unwrap()])
        .env("PYTHONPATH", repo().join("laplace-jax/src"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let got: Vec<serde_json::Value> = serde_json::from_slice(&out.stdout).unwrap();
    for ((name, lps, grads), g) in stan_side.iter().zip(&got) {
        let jlp: Vec<f64> = serde_json::from_value(g["lp"].clone()).unwrap();
        let jg: Vec<Vec<f64>> = serde_json::from_value(g["grad"].clone()).unwrap();
        for i in 0..lps.len() {
            let (d_stan, d_jax) = (lps[i] - lps[0], jlp[i] - jlp[0]);
            assert!(
                close(d_stan, d_jax, 1e-10),
                "{name}: point {i}: log density difference {d_jax} vs Stan's {d_stan}"
            );
            for (k, (a, b)) in jg[i].iter().zip(&grads[i]).enumerate() {
                assert!(
                    close(*a, *b, 1e-10),
                    "{name}: point {i}: gradient[{k}] {a} vs Stan's {b}"
                );
            }
        }
    }
}

// ---- laplace-sample sample --backend jax on a target { } ------------------------------

fn repo() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

const NORMAL_FUNCTIONS: &str = "functions {
  real normal_model(vector y, real mu, real sigma) {
    return normal_lpdf(y | mu, sigma) + normal_lpdf(mu | 0, 10) + exponential_lpdf(sigma | 1);
  }
  real drawing(vector y, real mu, real sigma) {
    return normal_lpdf(y | mu, sigma) + normal_rng(0, 1);
  }
}
";

/// The sampler file around a target body and a kernel line.
fn sampler(target: &str, kernel: &str) -> String {
    format!(
        "sampler fit {{\n  target {{\n    data {{ int<lower=0> N; vector[N] y; }}\n    \
         parameters {{ real mu; real<lower=0> sigma; }}\n    {target}\n  }}\n  \
         kernel {{ {kernel} }}\n  warmup {{ iterations = 500; }}\n}}\n"
    )
}

const DENSITY: &str = "log_density = ./model.lapkernel::normal_model(y, mu, sigma);";

/// 40 observations, mean about 3.2, sd about 1.8.
fn normal_data() -> serde_json::Value {
    let y: Vec<f64> = (0..40)
        .map(|i| 3.2 + 1.8 * ((i as f64 * 0.37).sin() * 1.41))
        .collect();
    json!({"N": 40, "y": y})
}

fn target_dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("jax_target_{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("model.lapkernel"), NORMAL_FUNCTIONS).unwrap();
    std::fs::write(d.join("fit.lapsampler"), sampler(DENSITY, "rest : mala();")).unwrap();
    std::fs::write(d.join("d.json"), normal_data().to_string()).unwrap();
    std::fs::write(
        d.join("gauss.py"),
        "import jax.numpy as jnp\nDIM = 2\ndef logdensity(x):\n    return -0.5 * jnp.sum(x ** 2)\n",
    )
    .unwrap();
    d
}

/// `(succeeded, stdout, stderr)` of `laplace-sample` in `dir`.
fn cli(dir: &std::path::Path, args: &[&str]) -> (bool, String, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_laplace-sample"));
    c.current_dir(dir)
        .args(args)
        .env("LAPLACE_JAX_CACHE", dir.join("cache"))
        .env("PYTHONPATH", repo().join("laplace-jax/src"));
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

/// Everything wrong with a target, its data or its run is said before any
/// Python runs.
#[test]
fn a_target_and_its_data_are_checked_first() {
    let d = target_dir("refuse");
    let write = |name: &str, text: &str| std::fs::write(d.join(name), text).unwrap();
    write(
        "two.lapsampler",
        &sampler(DENSITY, "block(mu) : mala(); rest : rwm();"),
    );
    write(
        "drawing.lapsampler",
        &sampler(
            "log_density = ./model.lapkernel::drawing(y, mu, sigma);",
            "rest : mala();",
        ),
    );
    write(
        "nofile.lapsampler",
        &sampler(
            "log_density = normal_model(y, mu, sigma);",
            "rest : mala();",
        ),
    );
    write(
        "notarget.lapsampler",
        "sampler s {\n  kernel { rest : mala(); }\n}\n",
    );
    write("short.json", r#"{"N": 4, "y": [1, 2, 3]}"#);
    write("neg.json", r#"{"N": -1, "y": []}"#);
    write("real_n.json", r#"{"N": 2.5, "y": [1, 2]}"#);
    write("no_y.json", r#"{"N": 2}"#);
    let jax = |extra: &[&'static str]| {
        let mut v = vec!["sample", "--sampler", "fit.lapsampler", "--backend", "jax"];
        v.extend_from_slice(extra);
        v
    };
    for (args, want) in [
        (
            vec!["sample", "--sampler", "fit.lapsampler", "--data", "d.json"],
            "runs on the JAX backend only in this release",
        ),
        (
            {
                let mut v = jax(&["--data", "d.json"]);
                v.insert(1, "m.stan");
                v
            },
            "not both",
        ),
        (jax(&["--target", "gauss.py:logdensity"]), "not both"),
        (jax(&[]), "give it with --data file.json"),
        (jax(&["--data", "no_y.json"]), "--data has no `y`"),
        (
            jax(&["--data", "short.json"]),
            "`y` has 3 elements; it is declared with 4",
        ),
        (
            jax(&["--data", "neg.json"]),
            "`N` is -1, below its lower bound 0",
        ),
        (jax(&["--data", "real_n.json"]), "`N` should be an int"),
        (
            jax(&["--data", "d.json", "--hessian", "autodiff"]),
            "--hessian does not apply to a target",
        ),
        (
            vec![
                "sample",
                "--sampler",
                "two.lapsampler",
                "--backend",
                "jax",
                "--data",
                "d.json",
            ],
            "has one kernel line",
        ),
        (
            vec![
                "sample",
                "--sampler",
                "drawing.lapsampler",
                "--backend",
                "jax",
            ],
            "`normal_rng()` draws random numbers, which is not allowed in a target",
        ),
        (
            vec![
                "sample",
                "--sampler",
                "nofile.lapsampler",
                "--backend",
                "jax",
            ],
            "say where `normal_model` is defined",
        ),
        (
            vec![
                "sample",
                "--sampler",
                "notarget.lapsampler",
                "--backend",
                "jax",
            ],
            "has no `target { }`",
        ),
    ] {
        let (ok, _, err) = cli(&d, &args);
        assert!(!ok && err.contains(want), "{args:?}: {err}");
    }
}

fn csv_columns(path: &std::path::Path) -> (Vec<String>, Vec<Vec<f64>>, String) {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let head: Vec<String> = lines
        .next()
        .unwrap()
        .split(',')
        .map(str::to_owned)
        .collect();
    let rows = lines
        .map(|l| l.split(',').map(|v| v.parse().unwrap()).collect())
        .collect();
    (head, rows, text)
}

/// A target samples: Stan's columns, constrained draws, the posterior's
/// mean, and a provenance line for the functions. With the built-in mala
/// and with a `.lapkernel` inside `adapt(...)`.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn a_target_samples_on_the_jax_backend() {
    let d = target_dir("sample");
    let mala = repo().join("laplace-sample/kernels/mala.lapkernel");
    std::fs::write(
        d.join("own.lapsampler"),
        sampler(
            DENSITY,
            &format!("rest : adapt({}, target_accept = 0.6);", mala.display()),
        ),
    )
    .unwrap();
    let data = normal_data();
    let y: Vec<f64> = serde_json::from_value(data["y"].clone()).unwrap();
    let ybar = y.iter().sum::<f64>() / y.len() as f64;
    let sd = (y.iter().map(|v| (v - ybar).powi(2)).sum::<f64>() / (y.len() - 1) as f64).sqrt();
    for file in ["fit.lapsampler", "own.lapsampler"] {
        let out = d.join(file.trim_end_matches(".lapsampler"));
        let (ok, stdout, err) = cli(
            &d,
            &[
                "sample",
                "--sampler",
                file,
                "--backend",
                "jax",
                "--data",
                "d.json",
                "--seed",
                "4",
                "--output-dir",
                out.to_str().unwrap(),
            ],
        );
        assert!(ok, "{file}: {err}");
        let paths: Vec<&str> = stdout.lines().collect();
        assert_eq!(paths.len(), 4, "{stdout}");
        let (mut mu, mut sigma) = (vec![], vec![]);
        for p in &paths {
            let (head, rows, text) = csv_columns(&d.join(p));
            assert_eq!(&head[head.len() - 2..], ["mu", "sigma"], "{file}");
            assert!(text.starts_with("# model = fit\n"), "{text}");
            assert!(
                text.contains("\n# laplace_target = normal_model (./model.lapkernel, sha256: "),
                "{text}"
            );
            assert_eq!(rows.len(), 1000);
            for r in rows {
                mu.push(r[head.len() - 2]);
                sigma.push(r[head.len() - 1]);
            }
        }
        assert!(sigma.iter().all(|s| *s > 0.0), "{file}: sigma > 0");
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        // The posterior mean of mu is about ybar (se ~ 0.28); of sigma, about sd.
        assert!(
            (mean(&mu) - ybar).abs() < 0.12,
            "{file}: mu {} vs {ybar}",
            mean(&mu)
        );
        assert!(
            (mean(&sigma) / sd - 1.0).abs() < 0.1,
            "{file}: sigma {} vs {sd}",
            mean(&sigma)
        );
    }
}

/// A `.lapsampler` without a target gives the kernel to a Python target.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn a_lapsampler_kernel_runs_on_a_python_target() {
    let d = target_dir("python");
    std::fs::write(
        d.join("k.lapsampler"),
        "sampler k {\n  kernel { rest : rwm(step_size = 0.5); }\n  draws { iterations = 300; }\n}\n",
    )
    .unwrap();
    let (ok, stdout, err) = cli(
        &d,
        &[
            "sample",
            "--sampler",
            "k.lapsampler",
            "--backend",
            "jax",
            "--target",
            "gauss.py:logdensity",
            "--seed",
            "2",
        ],
    );
    assert!(ok, "{err}");
    let first = stdout.lines().next().unwrap();
    let (head, rows, text) = csv_columns(&d.join(first));
    assert_eq!(&head[head.len() - 2..], ["q.1", "q.2"]);
    assert_eq!(rows.len(), 300);
    assert!(text.contains("# laplace_kernel_rest = rwm "), "{text}");
    assert!(!text.contains("laplace_target"));
}
