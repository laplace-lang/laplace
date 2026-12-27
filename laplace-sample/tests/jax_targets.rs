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
        // S6-S9 (0.7): the new operators, slices and `array[N]` data,
        // against the same Stan (which has all of them but the
        // two-argument crossprod and tcrossprod, written out there).
        Case {
            name: "operators",
            stan: "data { int<lower=2> N; array[N] real y; matrix[N, 2] X; }
parameters { vector[2] beta; real<lower=0> sigma; }
model {
  int h = N %/% 2;
  vector[N] yv = to_vector(y);
  vector[N] mu = X * beta;
  vector[2] b_ls = (X' * X) \\ (X' * yv);
  array[h] real head = y[1:h];
  matrix[2, 2] G = (X' * X) / add_diag(X' * X, 1);
  target += normal_lpdf(to_vector(head) | mu[1:h], sigma);
  target += normal_lpdf(yv[h + 1:] | mu[h + 1:], 2 * sigma);
  target += normal_lpdf(beta | b_ls, 1) - 0.5 * sum(beta .^ 2) - 0.01 * (G[1, 1] + G[2, 2]);
  target += sigma > 1 ? -sigma : -1;
  target += exponential_lpdf(sigma | 1);
}
",
            functions: "functions {
  real ops_model(array[] real y, matrix X, vector beta, real sigma) {
    int n = rows(X);
    int h = n %/% 2;
    vector[n] yv;
    for (i in 1:n) {
      yv[i] = y[i];
    }
    array[h] real head = y[1:h];
    vector[h] hv;
    for (i in 1:h) {
      hv[i] = head[i];
    }
    vector[n] mu = X * beta;
    vector[2] b_ls = (X' * X) \\ (X' * yv);
    matrix[2, 2] G = crossprod(X, X) / add_diag(tcrossprod(X', X'), 1);
    real total = normal_lpdf(hv | mu[1:h], sigma) + normal_lpdf(yv[h + 1:] | mu[h + 1:], 2 * sigma);
    total += normal_lpdf(beta | b_ls, 1) - 0.5 * sum(beta .^ 2) - 0.01 * (G[1, 1] + G[2, 2]);
    total += sigma > 1 ? -sigma : -1;
    return total + exponential_lpdf(sigma | 1);
  }
}
",
            target: "data { int<lower=2> N; array[N] real y; matrix[N, 2] X; }
    parameters { vector[2] beta; real<lower=0> sigma; }
    log_density = ./operators.lapis::ops_model(y, X, beta, sigma);",
            data: json!({
                "N": 6,
                "y": [0.3, -1.2, 2.5, 0.9, 1.4, -0.2],
                "X": [[1.0, 0.1], [1.0, -0.4], [1.0, 1.3], [1.0, 0.2], [1.0, 0.8], [1.0, -1.1]],
            }),
        },
        // S10 (0.7): batched products over `array[N] matrix` data, against
        // the loop Stan writes.
        Case {
            name: "stacks",
            stan: "data { int<lower=1> N; array[N] matrix[2, 3] A; array[N] vector[2] y; }
parameters { matrix[3, 2] W; vector[2] v; }
model {
  for (i in 1:N) {
    y[i] ~ normal(A[i] * W * v, 1);
    target += -0.1 * sum(crossprod(A[i] * W)) + 0.05 * dot_product(A[i]' * y[i], W[, 1]);
  }
  to_vector(W) ~ normal(0, 1);
  v ~ normal(0, 1);
}
",
            functions: "functions {
  real pull(array[] matrix T, array[] vector y, matrix W) {
    array[size(T)] vector[rows(W)] z = batch_multiply(T, y);
    real total = 0;
    for (i in 1:size(z)) {
      total += 0.05 * dot_product(z[i], W[:, 1]);
    }
    return total;
  }
  real stacks_model(array[] matrix A, array[] vector y, matrix W, vector v) {
    array[size(A)] matrix[2, 2] H = batch_multiply(A, W);
    array[size(A)] matrix[2, 2] G = batch_crossprod(H, H);
    array[size(A)] matrix[3, 2] T = batch_transpose(A);
    real total = normal_lpdf(to_vector(W) | 0, 1) + normal_lpdf(v | 0, 1) + pull(T, y, W);
    for (i in 1:size(A)) {
      total += normal_lpdf(y[i] | H[i] * v, 1) - 0.1 * sum(G[i]);
    }
    return total;
  }
}
",
            target: "data { int<lower=1> N; array[N] matrix[2, 3] A; array[N] vector[2] y; }
    parameters { matrix[3, 2] W; vector[2] v; }
    log_density = ./stacks.lapis::stacks_model(A, y, W, v);",
            data: json!({
                "N": 3,
                "A": [
                    [[1.0, 0.2, -0.5], [0.3, -1.1, 0.8]],
                    [[0.4, 0.9, 1.2], [-0.7, 0.1, 0.6]],
                    [[-1.3, 0.5, 0.2], [0.8, 0.7, -0.4]],
                ],
                "y": [[0.3, -1.2], [0.9, 0.4], [-0.2, 1.1]],
            }),
        },
        // S13 (0.7): offset and multiplier, from parameters, data and
        // expressions of both.
        Case {
            name: "noncentered",
            stan: "data { int<lower=0> J; vector[J] y; vector<lower=0>[J] sigma; real m0; }
parameters {
  real<offset=m0> mu;
  real<lower=0> tau;
  vector<offset=mu, multiplier=tau>[J] theta;
  matrix<multiplier=tau / 2 + 1>[2, 3] W;
  real<offset=-mu * 2, multiplier=3> z;
}
model {
  y ~ normal(theta, sigma);
  theta ~ normal(mu, tau);
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  to_vector(W) ~ normal(1, tau);
  z ~ normal(W[2, 1], 2);
}
",
            functions: "functions {
  real schools(vector y, vector sigma, real mu, real tau, vector theta, matrix W, real z) {
    return normal_lpdf(y | theta, sigma) + normal_lpdf(theta | mu, tau) + normal_lpdf(mu | 0, 5)
           + normal_lpdf(tau | 0, 5) + normal_lpdf(to_vector(W) | 1, tau)
           + normal_lpdf(z | W[2, 1], 2);
  }
}
",
            target: "data { int<lower=0> J; vector[J] y; vector<lower=0>[J] sigma; real m0; }
    parameters {
      real<offset=m0> mu;
      real<lower=0> tau;
      vector<offset=mu, multiplier=tau>[J] theta;
      matrix<multiplier=tau / 2 + 1>[2, 3] W;
      real<offset=-mu * 2, multiplier=3> z;
    }
    log_density = ./noncentered.lapis::schools(y, sigma, mu, tau, theta, W, z);",
            data: json!({"J": 3, "y": [28, 8, -3], "sigma": [15, 10, 16], "m0": 1.5}),
        },
        // S13: the constrained types, size 1 and a later parameter too
        // (every type but `ordered` and `positive_ordered` has fewer free
        // elements than values).
        Case {
            name: "constrained",
            stan: "data { int<lower=1> K; vector<lower=0>[K] a; }
parameters {
  simplex[K] s;
  simplex[1] unit;
  ordered[K] c;
  positive_ordered[2] p;
  cholesky_factor_corr[K] L;
  cholesky_factor_corr[1] L1;
  real<lower=0> t;
}
model {
  s ~ dirichlet(a);
  c ~ normal(0, 2);
  p ~ exponential(0.7);
  L ~ lkj_corr_cholesky(2.5);
  t ~ normal(L[K, 1] + c[1] + unit[1] + L1[1, 1], 1);
}
",
            functions: "functions {
  real constrained(vector a, vector s, vector unit, vector c, vector p, matrix L, matrix L1, real t) {
    return dirichlet_lpdf(s | a) + normal_lpdf(c | 0, 2) + exponential_lpdf(p | 0.7)
           + lkj_corr_cholesky_lpdf(L | 2.5) + normal_lpdf(t | L[rows(L), 1] + c[1] + unit[1] + L1[1, 1], 1);
  }
}
",
            target: "data { int<lower=1> K; vector<lower=0>[K] a; }
    parameters {
      simplex[K] s;
      simplex[1] unit;
      ordered[K] c;
      positive_ordered[2] p;
      cholesky_factor_corr[K] L;
      cholesky_factor_corr[1] L1;
      real<lower=0> t;
    }
    log_density = ./constrained.lapis::constrained(a, s, unit, c, p, L, L1, t);",
            data: json!({"K": 4, "a": [0.8, 2.0, 3.5, 1.2]}),
        },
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
    log_density = ./normal.lapis::normal_model(y, mu, sigma);",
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
    log_density = ./bounds.lapis::bounded(lo, hi, a, b, v, c, w);",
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
    log_density = ./grouped.lapis::grouped(X, y, g, B, tau, rho);",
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
laplace_jax.use_precision(sys.argv[2] if len(sys.argv) > 2 else "float64")
import jax, jax.numpy as jnp
from laplace_jax.target import build
out = []
for c in json.load(open(sys.argv[1])):
    fn, names = build(c["config"], bytes(c["data"]))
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
        std::fs::write(dir.join(format!("{}.lapis", c.name)), c.functions).unwrap();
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
        let free = model.param_unc_names();
        let free: Vec<String> = free.split(',').map(String::from).collect();
        assert_eq!(layout.free_names(), free, "{}: free names", c.name);

        let pts = points(dim, 12);
        let mut lps = vec![];
        let mut grads = vec![];
        let mut out = vec![0.0; stan_names.len()];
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
            assert_eq!(mine.len(), out.len());
            for (a, b) in mine.iter().zip(&out) {
                assert!(
                    close(*a, *b, 1e-13),
                    "{}: constrained {mine:?} vs Stan {out:?}",
                    c.name
                );
            }
        }
        inputs.push(json!({"config": prepared.config, "data": prepared.data, "points": pts}));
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

const DENSITY: &str = "log_density = ./model.lapis::normal_model(y, mu, sigma);";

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
    std::fs::write(d.join("model.lapis"), NORMAL_FUNCTIONS).unwrap();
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
            "log_density = ./model.lapis::drawing(y, mu, sigma);",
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
        (jax(&[]), "give it with --data (a .json or .npz file"),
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

/// S13 end to end: a Dirichlet's and an LKJ's known moments, and the
/// constraints in every saved draw.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn constrained_parameters_sample() {
    let d = target_dir("constrained");
    std::fs::write(
        d.join("c.lapis"),
        "functions {
  real f(vector a, vector s, matrix L, real mu, real z) {
    return dot_product(a - 1, log(s)) + 2 * log(L[2, 2]) + normal_lpdf(mu | 3, 1)
           + normal_lpdf(z | mu, 0.01);
  }
}
",
    )
    .unwrap();
    std::fs::write(
        d.join("c.lapsampler"),
        "sampler c {
  target {
    data { vector[3] a; }
    parameters {
      simplex[3] s;
      cholesky_factor_corr[2] L;
      real mu;
      real<offset=mu, multiplier=0.01> z;
    }
    log_density = ./c.lapis::f(a, s, L, mu, z);
  }
  kernel { rest : mala(); }
}
",
    )
    .unwrap();
    std::fs::write(d.join("a.json"), r#"{"a": [2, 3, 5]}"#).unwrap();
    let (ok, stdout, err) = cli(
        &d,
        &[
            "sample",
            "--sampler",
            "c.lapsampler",
            "--backend",
            "jax",
            "--data",
            "a.json",
            "--chains",
            "4",
            "--draws",
            "4000",
            "--seed",
            "8",
        ],
    );
    assert!(ok, "{err}");
    let mut sums = vec![];
    let mut n = 0.0;
    for p in stdout.lines() {
        let (head, rows, _) = csv_columns(&d.join(p));
        let at = head.iter().position(|h| h == "s.1").unwrap();
        assert_eq!(
            head[at..],
            ["s.1", "s.2", "s.3", "L.1.1", "L.2.1", "L.1.2", "L.2.2", "mu", "z"]
        );
        sums.resize(6, 0.0);
        for r in rows {
            let v = &r[at..];
            assert!((v[0] + v[1] + v[2] - 1.0).abs() < 1e-12);
            assert_eq!((v[3], v[5]), (1.0, 0.0));
            assert!((v[4] * v[4] + v[6] * v[6] - 1.0).abs() < 1e-12);
            // Correlation r ~ LKJ(2): r^2 has mean 1/5.
            for (s, x) in sums
                .iter_mut()
                .zip([v[0], v[1], v[2], v[4] * v[4], v[7], v[8]])
            {
                *s += x;
            }
            n += 1.0;
        }
    }
    for (s, (want, tol)) in sums.iter().zip([
        (0.2, 0.01),
        (0.3, 0.01),
        (0.5, 0.01),
        (0.2, 0.02),
        (3.0, 0.08),
        (3.0, 0.08),
    ]) {
        assert!((s / n - want).abs() < tol, "{} vs {want}", s / n);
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
/// and with a `.lapis` inside `adapt(...)`.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn a_target_samples_on_the_jax_backend() {
    let d = target_dir("sample");
    let mala = repo().join("laplace-sample/kernels/mala.lapis");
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
                text.contains("\n# laplace_target = normal_model (./model.lapis, sha256: "),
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

// ---- JAX step 6: the target built-ins against Stan's own --------------------------

/// Each term is one expression, written the same in Stan and in a
/// Lapis target; `k` in the data picks it. The matrix-valued built-ins
/// are summed against fixed weights (`.* W`), so a transposed or permuted
/// result is caught.
const TERMS: &[&str] = &[
    "bernoulli_lpmf(b | inv_logit(head(theta, 3)))",
    "bernoulli_logit_lpmf(b | head(theta, 3))",
    "poisson_lpmf(n | exp(head(theta, 3)))",
    "poisson_log_lpmf(n | head(theta, 3))",
    "binomial_lpmf(n | T, inv_logit(head(theta, 3)))",
    "binomial_logit_lpmf(n | T, head(theta, 3))",
    "beta_binomial_lpmf(n | T, exp(theta[1]), exp(head(theta, 3)))",
    "neg_binomial_2_lpmf(n | exp(head(theta, 3)), exp(theta[4]))",
    "neg_binomial_2_log_lpmf(n | head(theta, 3), 1000 * exp(theta[4]))",
    "categorical_lpmf(c | softmax(head(theta, 3)))",
    "categorical_logit_lpmf(c | head(theta, 3))",
    "ordered_logistic_lpmf(c | head(theta, 3), cumulative_sum(exp(tail(theta, 2))))",
    "ordered_logistic_lpmf(2 | theta[1], cumulative_sum(exp(tail(theta, 3))))",
    "dirichlet_lpdf(softmax(head(theta, 3)) | exp(tail(theta, 3)))",
    "lkj_corr_cholesky_lpdf(cholesky_decompose(quad_form_diag(S, inv_sqrt(diagonal(S)))) | exp(theta[1]))",
    "lkj_corr_cholesky_lpdf(cholesky_decompose(add_diag(S, exp(theta[1]))) | 1)",
    "inv_gamma_lpdf(y | exp(theta[1]), exp(theta[2]))",
    "weibull_lpdf(y | exp(theta[1]), exp(theta[2]))",
    "chi_square_lpdf(y | exp(theta[1]))",
    "inv_chi_square_lpdf(y | exp(theta[1]))",
    "scaled_inv_chi_square_lpdf(y | exp(theta[1]), exp(theta[2]))",
    "gumbel_lpdf(y | theta[1], exp(theta[2]))",
    "pareto_lpdf(y | 0.3, exp(theta[1]))",
    "skew_normal_lpdf(y | theta[1], exp(theta[2]), theta[3])",
    "sum(gp_exp_quad_cov(x, exp(theta[1]), exp(theta[2])) .* W44)",
    "sum(gp_exp_quad_cov(p, exp(theta[1]), exp(theta[2])) .* W33)",
    "sum(gp_exp_quad_cov(x, x2, exp(theta[1]), exp(theta[2])) .* W42)",
    "sum(gp_exp_quad_cov(p, p2, exp(theta[1]), exp(theta[2])) .* W32)",
    "sum(gp_matern32_cov(x, exp(theta[1]), exp(theta[2])) .* W44)",
    "sum(gp_matern32_cov(p, p2, exp(theta[1]), exp(theta[2])) .* W32)",
    "sum(gp_matern52_cov(x, exp(theta[1]), exp(theta[2])) .* W44)",
    "sum(gp_matern52_cov(p, exp(theta[1]), exp(theta[2])) .* W33)",
    "sum(gp_exponential_cov(x, x2, exp(theta[1]), exp(theta[2])) .* W42)",
    "sum(gp_exponential_cov(p, exp(theta[1]), exp(theta[2])) .* W33)",
    "sum(gp_periodic_cov(x, exp(theta[1]), exp(theta[2]), exp(theta[3])) .* W44)",
    "sum(gp_periodic_cov(p, p2, exp(theta[1]), exp(theta[2]), exp(theta[3])) .* W32)",
    "sum(gp_dot_prod_cov(x, exp(theta[1])) .* W44)",
    "sum(gp_dot_prod_cov(p, p2, exp(theta[1])) .* W32)",
    "sum(add_diag(S, exp(theta[1])) .* W33)",
    "sum(add_diag(S, exp(head(theta, 3))) .* W33)",
    "sum(diag_pre_multiply(head(theta, 2), B) .* W23)",
    "sum(diag_post_multiply(B, head(theta, 3)) .* W23)",
    "sum(quad_form_diag(S, head(theta, 3)) .* W33)",
    "quad_form_sym(S, head(theta, 3))",
    "trace_quad_form(add_diag(S, exp(theta[1])), W32)",
    "sum(mdivide_right(B, add_diag(S, exp(theta[1]))) .* W23)",
    "sum(mdivide_right_tri_low(B, add_diag(L, exp(theta[1]))) .* W23)",
    "sum(mdivide_right_spd(B, add_diag(S, exp(theta[1]))) .* W23)",
    "log_determinant_spd(add_diag(S, exp(theta[1])))",
    "sum(inverse_spd(add_diag(S, exp(theta[1]))) .* W33)",
    "sum(chol2inv(add_diag(L, exp(theta[1]))) .* W33)",
    "dot_product(rows_dot_product(B, diag_post_multiply(B, head(theta, 3))), head(theta, 2))",
    "sum(rows_dot_self(diag_post_multiply(B, head(theta, 3))))",
    "sum(symmetrize_from_lower_tri(add_diag(L, theta[1])) .* W33)",
];

fn builtin_files() -> (String, String, String) {
    let mut stan = String::from(
        "data {
  int k;
  array[3] int n; array[3] int T; array[3] int b; array[3] int c;
  vector[3] y;
  array[4] real x; array[2] real x2;
  array[3] vector[2] p; array[2] vector[2] p2;
  matrix[3, 3] S; matrix[3, 3] L; matrix[2, 3] B;
  matrix[4, 4] W44; matrix[3, 3] W33; matrix[4, 2] W42; matrix[3, 2] W32; matrix[2, 3] W23;
}
parameters { vector[4] theta; }
model {
",
    );
    let mut lap = String::from(
        "functions {
  real terms(int k, vector theta, array[] int n, array[] int T, array[] int b,
             array[] int c, vector y, array[] real x, array[] real x2,
             array[] vector p, array[] vector p2, matrix S, matrix L, matrix B,
             matrix W44, matrix W33, matrix W42, matrix W32, matrix W23) {
    real total = 0;
",
    );
    for (i, t) in TERMS.iter().enumerate() {
        stan.push_str(&format!("  if (k == {}) target += {t};\n", i + 1));
        lap.push_str(&format!("    if (k == {}) total = {t};\n", i + 1));
    }
    stan.push_str("}\n");
    lap.push_str("    return total;\n  }\n}\n");
    let target = "data {
      int k;
      array[] int n; array[] int T; array[] int b; array[] int c;
      vector[3] y;
      array[] real x; array[] real x2;
      array[] vector[2] p; array[] vector[2] p2;
      matrix[3, 3] S; matrix[3, 3] L; matrix[2, 3] B;
      matrix[4, 4] W44; matrix[3, 3] W33; matrix[4, 2] W42; matrix[3, 2] W32; matrix[2, 3] W23;
    }
    parameters { vector[4] theta; }
    log_density = ./builtins.lapis::terms(k, theta, n, T, b, c, y, x, x2, p, p2, S, L, B,
                                              W44, W33, W42, W32, W23);"
        .to_string();
    (stan, lap, target)
}

fn builtin_data(k: usize) -> serde_json::Value {
    json!({
        "k": k,
        "n": [0, 3, 7], "T": [5, 6, 10], "b": [1, 0, 1], "c": [1, 3, 2],
        "y": [0.4, 1.3, 2.7],
        "x": [0.0, 0.4, 1.3, 2.0], "x2": [-0.5, 1.0],
        "p": [[0.0, 1.0], [0.5, -0.2], [1.5, 0.3]], "p2": [[1.0, 1.0], [-0.4, 0.2]],
        "S": [[2.0, 0.5, 0.1], [0.5, 1.5, 0.3], [0.1, 0.3, 1.0]],
        "L": [[1.5, 0.0, 0.0], [0.3, 0.8, 0.0], [-0.2, 0.4, 1.1]],
        "B": [[1.0, -2.0, 0.5], [0.3, 0.7, -1.2]],
        "W44": [[0.3, -1.1, 0.7, 0.2], [1.4, 0.5, -0.6, 0.9], [-0.8, 0.1, 1.2, -0.3], [0.6, -0.4, 0.8, 1.5]],
        "W33": [[0.3, -1.1, 0.7], [1.4, 0.5, -0.6], [-0.8, 0.1, 1.2]],
        "W42": [[0.3, -1.1], [1.4, 0.5], [-0.8, 0.1], [0.6, -0.4]],
        "W32": [[0.3, -1.1], [1.4, 0.5], [-0.8, 0.1]],
        "W23": [[0.3, -1.1, 0.7], [1.4, 0.5, -0.6]],
    })
}

/// Every built-in added for targets (JAX step 6), through a Lapis
/// target on the JAX backend, against the same expression in Stan:
/// values (with constants: `target +=` keeps them) and gradients.
/// The Stan side's values and gradients per term, and the JAX side's
/// output, at `precision`.
#[allow(clippy::type_complexity)]
fn builtin_runs(precision: &str) -> (Vec<(Vec<f64>, Vec<Vec<f64>>)>, Vec<serde_json::Value>) {
    let dir =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("jax_target_builtins_{precision}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (stan, lap, target) = builtin_files();
    std::fs::write(dir.join("builtins.stan"), stan).unwrap();
    std::fs::write(dir.join("builtins.lapis"), lap).unwrap();
    let sampler = dir.join("builtins.lapsampler");
    std::fs::write(
        &sampler,
        format!("sampler builtins {{\n  target {{\n    {target}\n  }}\n  kernel {{ rest : mala(); }}\n}}\n"),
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
    let built = laplace_sample::model::prepare(&dir.join("builtins.stan")).unwrap();
    let lib = Arc::new(bridgestan::open_library(&built.library).unwrap());

    let pts = points(4, 3);
    let mut inputs = vec![];
    let mut stan_side = vec![];
    for k in 1..=TERMS.len() {
        let data = dir.join(format!("data{k}.json"));
        std::fs::write(&data, builtin_data(k).to_string()).unwrap();
        let prepared = jax_target::prepare(spec, Some(&data)).unwrap();
        let model = bridgestan::Model::new(
            lib.clone(),
            Some(std::ffi::CString::new(data.to_str().unwrap()).unwrap()),
            1,
        )
        .unwrap();
        let mut lps = vec![];
        let mut grads = vec![];
        for x in &pts {
            let mut g = vec![0.0; 4];
            lps.push(model.log_density_gradient(x, false, true, &mut g).unwrap());
            grads.push(g);
        }
        inputs.push(json!({"config": prepared.config, "data": prepared.data, "points": pts}));
        stan_side.push((lps, grads));
    }
    let file = dir.join("cases.json");
    std::fs::write(&file, serde_json::Value::Array(inputs).to_string()).unwrap();
    let python = std::env::var("LAPLACE_PYTHON").unwrap_or_else(|_| "python3".into());
    let out = Command::new(python)
        .args(["-c", EVAL, file.to_str().unwrap(), precision])
        .env("PYTHONPATH", repo().join("laplace-jax/src"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let got: Vec<serde_json::Value> = serde_json::from_slice(&out.stdout).unwrap();
    (stan_side, got)
}

#[test]
#[ignore = "needs LAPLACE_PYTHON with jax, and BridgeStan"]
fn target_builtins_agree_with_stan() {
    let (stan_side, got) = builtin_runs("float64");
    let mut wrong = vec![];
    let mut worst: f64 = 0.0;
    for ((term, (lps, grads)), g) in TERMS.iter().zip(&stan_side).zip(&got) {
        let jlp: Vec<f64> = serde_json::from_value(g["lp"].clone()).unwrap();
        let jg: Vec<Vec<f64>> = serde_json::from_value(g["grad"].clone()).unwrap();
        for i in 0..lps.len() {
            let mut check = |what: String, a: f64, b: f64| {
                worst = worst.max((a - b).abs() / (1.0 + a.abs().max(b.abs())));
                if !close(a, b, 1e-10) {
                    wrong.push(format!("{term}: point {i}: {what} {a} vs Stan's {b}"));
                }
            };
            check("value".into(), jlp[i], lps[i]);
            for (j, (a, b)) in jg[i].iter().zip(&grads[i]).enumerate() {
                check(format!("gradient[{}]", j + 1), *a, *b);
            }
        }
    }
    eprintln!("{} terms; worst relative difference {worst:e}", TERMS.len());
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// JAX step 8: the same terms with the target in float32, against Stan in
/// float64. Prints each term's worst relative difference (value and
/// gradient, relative to 1 + |value|), so the docs can say which built-ins
/// keep how many digits. Every term must keep float32's precision to
/// `FLOAT32_TOLERANCE` (float32 rounding is 6e-8), except those listed in
/// `LOOSER`, each with its reason.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax, and BridgeStan"]
fn target_builtins_in_float32() {
    const FLOAT32_TOLERANCE: f64 = 1e-5;
    // The derivative with respect to a large phi is a difference of terms
    // of size n that cancel to about n * mu / phi (the likelihood is nearly
    // flat in phi: the Poisson limit), so float32 keeps only an absolute
    // ~1e-4 of it. The value itself keeps float32's precision.
    const LOOSER: &[(&str, f64)] = &[(
        "neg_binomial_2_log_lpmf(n | head(theta, 3), 1000 * exp(theta[4]))",
        5e-4,
    )];
    let (stan_side, got) = builtin_runs("float32");
    let mut wrong = vec![];
    let mut report = vec![];
    for ((term, (lps, grads)), g) in TERMS.iter().zip(&stan_side).zip(&got) {
        let jlp: Vec<f64> = serde_json::from_value(g["lp"].clone()).unwrap();
        let jg: Vec<Vec<f64>> = serde_json::from_value(g["grad"].clone()).unwrap();
        let mut worst: f64 = 0.0;
        for i in 0..lps.len() {
            let mut d = |a: f64, b: f64| {
                let e = (a - b).abs() / (1.0 + a.abs().max(b.abs()));
                worst = worst.max(if e.is_nan() { f64::INFINITY } else { e });
            };
            d(jlp[i], lps[i]);
            for (a, b) in jg[i].iter().zip(&grads[i]) {
                d(*a, *b);
            }
        }
        report.push(format!("{worst:9.1e}  {term}"));
        let tol = LOOSER
            .iter()
            .find(|(t, _)| t == term)
            .map_or(FLOAT32_TOLERANCE, |(_, tol)| *tol);
        if worst > tol {
            wrong.push(format!("{term}: {worst:e}"));
        }
    }
    eprintln!(
        "float32 vs Stan (float64), worst relative difference per term:\n{}",
        report.join("\n")
    );
    assert!(
        wrong.is_empty(),
        "past {FLOAT32_TOLERANCE:e}:\n{}",
        wrong.join("\n")
    );
}

/// An index in the data that no parameter has: the run stops and names the
/// line of the model, and what it had written is not taken for a result.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn a_wrong_index_in_a_target_stops_the_run() {
    let d = target_dir("index");
    std::fs::write(
        d.join("g.lapis"),
        "functions {\n  real one(vector b, int g) {\n    return b[g];\n  }\n  \
         real m(array[] int g, vector b) {\n    real s = 0;\n    \
         for (n in 1:size(g)) s += normal_lpdf(one(b, g[n]) | 0, 1);\n    return s;\n  }\n}\n",
    )
    .unwrap();
    std::fs::write(
        d.join("g.lapsampler"),
        "sampler fit {\n  target {\n    data { int N; int K; array[N] int g; }\n    \
         parameters { vector[K] b; }\n    log_density = ./g.lapis::m(g, b);\n  }\n  \
         kernel { rest : mala(); }\n}\n",
    )
    .unwrap();
    for (name, g, ok) in [("good", "[1, 2, 2]", true), ("bad", "[1, 3, 2]", false)] {
        let data = format!("{name}.json");
        let json = format!("{{\"N\": 3, \"K\": 2, \"g\": {g}}}");
        std::fs::write(d.join(&data), json).unwrap();
        let (done, _, err) = cli(
            &d,
            &[
                "sample",
                "--sampler",
                "g.lapsampler",
                "--backend",
                "jax",
                "--data",
                &data,
                "--chains",
                "2",
                "--warmup",
                "20",
                "--draws",
                "20",
                "--seed",
                "1",
                "--output-dir",
                name,
            ],
        );
        assert_eq!(done, ok, "{name}: {err}");
        let mut files: Vec<String> = std::fs::read_dir(d.join(name))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        files.sort();
        if ok {
            assert_eq!(files, ["g-1.csv", "g-2.csv"]);
        } else {
            assert_eq!(files, ["g-1.csv.partial", "g-2.csv.partial"]);
            assert!(
                err.contains("the target, chain 1: g.lapis:3:12: `b`: index out of range"),
                "{err}"
            );
        }
    }
}
