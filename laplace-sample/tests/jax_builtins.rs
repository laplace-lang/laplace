//! JAX step 3: every distribution built-in in laplace-jax against its Rust
//! native (the JAX backend spec, section 10.1).
//!
//! - Densities: fixed inputs, through the Rust native and the JAX built-in,
//!   agreeing to 1e-12 (relative). Where the native is an error (an invalid
//!   parameter), the JAX built-in gives NaN: the JAX backend's documented
//!   known difference.
//! - Random numbers: 20,000 draws on each side. The two empirical CDFs are
//!   compared at the Rust draws' deciles, within 5 standard errors; that
//!   works the same for continuous and discrete distributions and needs
//!   no reference formula.
//!
//! Ignored by default, like the other tests that run Python:
//!
//!   LAPLACE_PYTHON=laplace-jax/.venv/bin/python \
//!     cargo test -p laplace-sample --test jax_builtins -- --ignored

use std::path::{Path, PathBuf};
use std::process::Command;

use laplace_sample::lapkernel::natives::{Ctx, Native, Natives};
use laplace_sample::runner::chain_rng;
use laplace_sampler_syntax::lapkernel::types::Value;
use nalgebra::{DMatrix, DVector};
use serde_json::{json, Value as Json};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn run_python(script: &str, args: &[&str]) -> String {
    let python = std::env::var("LAPLACE_PYTHON").unwrap_or_else(|_| "python3".into());
    let out = Command::new(python)
        .arg("-c")
        .arg(script)
        .args(args)
        .env("PYTHONPATH", repo().join("laplace-jax/src"))
        .output()
        .unwrap();
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    );
    assert!(out.status.success(), "python failed:\n{stderr}\n{stdout}");
    stdout
}

fn r(x: f64) -> Value {
    Value::Real(x)
}
fn i(x: i64) -> Value {
    Value::Int(x)
}
fn v(xs: &[f64]) -> Value {
    Value::Vector(DVector::from_column_slice(xs))
}
fn m(rows: &[&[f64]]) -> Value {
    let n = rows[0].len();
    Value::Matrix(DMatrix::from_row_slice(rows.len(), n, &rows.concat()))
}

/// A real as JSON: a number, or "inf" / "-inf" / "nan" (JSON has none).
fn num(x: f64) -> Json {
    if x.is_finite() {
        json!(x)
    } else {
        json!(x.to_string().to_lowercase())
    }
}

fn arg(a: &Value) -> Json {
    match a {
        Value::Int(n) => json!({ "i": n }),
        Value::Real(x) => json!({ "r": num(*x) }),
        Value::Vector(x) => json!({ "v": x.iter().map(|x| num(*x)).collect::<Vec<_>>() }),
        Value::Matrix(x) => json!({
            "m": (0..x.nrows())
                .map(|i| (0..x.ncols()).map(|j| num(x[(i, j)])).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        }),
        other => panic!("{other:?}"),
    }
}

fn native(name: &str) -> laplace_sample::lapkernel::natives::CallFn {
    match Natives::standard().get(name) {
        Some(Native::Function(f)) => f,
        _ => panic!("{name} is not a native function"),
    }
}

fn ctx<'a>(rng: Option<&'a mut laplace_sample::kernel::ChainRng>) -> Ctx<'a, 'static> {
    Ctx {
        dim: 1,
        state: None,
        ev: None,
        rng,
        metric: None,
        phase: Default::default(),
        population: None,
    }
}

/// Python: decodes the arguments, calls `laplace_jax.builtins`.
const DECODE: &str = r#"
import json, sys
import jax, jax.numpy as jnp
import laplace_jax
import laplace_jax.builtins as b
def num(x):
    return float(x)
def arg(a):
    if "i" in a: return jnp.asarray(a["i"], int)
    if "r" in a: return jnp.asarray(num(a["r"]), float)
    if "v" in a: return jnp.asarray([num(x) for x in a["v"]], float)
    return jnp.asarray([[num(x) for x in row] for row in a["m"]], float)
"#;

/// The densities: the Rust native's value (or `None`: an error) on fixed
/// inputs, the boundaries of each support included.
fn density_cases() -> Vec<(&'static str, Vec<Value>)> {
    let ninf = f64::NEG_INFINITY;
    let sigma = m(&[&[2.0, 0.5], &[0.5, 1.0]]);
    let chol = m(&[&[1.5, 9.0], &[0.3, 0.8]]); // the 9 must be ignored
    vec![
        ("exponential_lpdf", vec![r(0.5), r(2.0)]),
        ("exponential_lpdf", vec![r(0.0), r(2.0)]),
        ("exponential_lpdf", vec![r(-1.0), r(2.0)]),
        ("exponential_lpdf", vec![v(&[0.1, 1.0, 3.0]), r(0.7)]),
        ("exponential_lpdf", vec![v(&[0.1, 2.0]), v(&[1.0, 3.0])]),
        ("exponential_lpdf", vec![r(1.0), r(0.0)]),
        ("gamma_lpdf", vec![r(2.0), r(3.0), r(0.5)]),
        ("gamma_lpdf", vec![r(0.0), r(1.0), r(2.0)]),
        ("gamma_lpdf", vec![r(0.0), r(2.0), r(1.0)]),
        ("gamma_lpdf", vec![r(0.0), r(0.5), r(1.0)]),
        ("gamma_lpdf", vec![r(-1.0), r(2.0), r(1.0)]),
        ("gamma_lpdf", vec![v(&[0.5, 1.5]), v(&[2.0, 3.0]), r(1.5)]),
        ("gamma_lpdf", vec![r(1.0), r(0.0), r(1.0)]),
        ("beta_lpdf", vec![r(0.3), r(2.0), r(5.0)]),
        ("beta_lpdf", vec![r(0.0), r(1.0), r(3.0)]),
        ("beta_lpdf", vec![r(1.0), r(2.0), r(1.0)]),
        ("beta_lpdf", vec![r(1.2), r(2.0), r(2.0)]),
        ("beta_lpdf", vec![v(&[0.2, 0.9]), r(2.0), v(&[1.0, 4.0])]),
        ("beta_lpdf", vec![r(0.5), r(-1.0), r(2.0)]),
        ("lognormal_lpdf", vec![r(2.0), r(0.3), r(1.2)]),
        ("lognormal_lpdf", vec![r(0.0), r(0.3), r(1.2)]),
        (
            "lognormal_lpdf",
            vec![v(&[0.5, 4.0]), r(0.0), v(&[1.0, 0.5])],
        ),
        ("lognormal_lpdf", vec![r(1.0), r(0.0), r(0.0)]),
        ("cauchy_lpdf", vec![r(3.0), r(1.0), r(2.0)]),
        ("cauchy_lpdf", vec![v(&[-100.0, 0.0, 1e8]), r(0.0), r(1.0)]),
        ("cauchy_lpdf", vec![r(1.0), r(0.0), r(-1.0)]),
        ("double_exponential_lpdf", vec![r(-2.0), r(1.0), r(0.5)]),
        (
            "double_exponential_lpdf",
            vec![v(&[1.0, 2.0]), v(&[0.0, 3.0]), r(2.0)],
        ),
        ("double_exponential_lpdf", vec![r(1.0), r(0.0), r(0.0)]),
        ("student_t_lpdf", vec![r(1.5), r(3.0), r(1.0), r(2.0)]),
        (
            "student_t_lpdf",
            vec![v(&[-3.0, 0.0, 50.0]), r(0.5), r(0.0), r(1.0)],
        ),
        ("student_t_lpdf", vec![r(1.0), r(1e6), r(0.0), r(1.0)]),
        ("student_t_lpdf", vec![r(1.0), r(0.0), r(0.0), r(1.0)]),
        ("uniform_lpdf", vec![r(0.5), r(0.0), r(1.0)]),
        ("uniform_lpdf", vec![r(1.0), r(0.0), r(1.0)]),
        ("uniform_lpdf", vec![r(2.0), r(0.0), r(1.0)]),
        ("uniform_lpdf", vec![v(&[0.5, 1.5]), r(0.0), v(&[1.0, 2.0])]),
        ("uniform_lpdf", vec![r(0.5), r(1.0), r(1.0)]),
        ("uniform_lpdf", vec![r(0.5), r(0.0), r(f64::INFINITY)]),
        ("logistic_lpdf", vec![r(1.0), r(0.5), r(2.0)]),
        (
            "logistic_lpdf",
            vec![v(&[800.0, -800.0, 0.0]), r(0.0), r(1.0)],
        ),
        ("logistic_lpdf", vec![r(1.0), r(0.0), r(0.0)]),
        (
            "multi_normal_lpdf",
            vec![v(&[1.0, 2.0]), v(&[0.0, 1.0]), sigma.clone()],
        ),
        (
            "multi_normal_lpdf",
            vec![
                v(&[1.0, 2.0]),
                v(&[0.0, 1.0]),
                m(&[&[1.0, 2.0], &[2.0, 1.0]]),
            ],
        ),
        (
            "multi_normal_cholesky_lpdf",
            vec![v(&[1.0, 2.0]), v(&[0.0, 1.0]), chol.clone()],
        ),
        (
            "multi_normal_cholesky_lpdf",
            vec![
                v(&[1.0, 2.0]),
                v(&[0.0, 1.0]),
                m(&[&[1.0, 0.0], &[0.3, -0.8]]),
            ],
        ),
        ("normal_lcdf", vec![r(0.0), r(0.0), r(1.0)]),
        (
            "normal_lcdf",
            vec![v(&[-40.0, -10.0, 3.0, 10.0, 50.0]), r(0.0), r(1.0)],
        ),
        ("normal_lcdf", vec![r(1.0), r(2.0), v(&[0.5, 3.0])]),
        ("normal_lcdf", vec![r(1.0), r(0.0), r(0.0)]),
        (
            "normal_lccdf",
            vec![v(&[-50.0, -3.0, 0.0, 10.0, 40.0]), r(0.0), r(1.0)],
        ),
        ("normal_lccdf", vec![r(1.0), r(0.0), r(-2.0)]),
        (
            "std_normal_lcdf",
            vec![v(&[-50.0, -37.5, -37.4, -5.0, 0.0, 0.1, 3.0, 9.0])],
        ),
        ("std_normal_lcdf", vec![r(ninf)]),
        ("std_normal_lcdf", vec![r(f64::INFINITY)]),
        ("std_normal_lccdf", vec![v(&[-9.0, 0.0, 5.0, 37.5, 60.0])]),
        ("bernoulli_lpmf", vec![i(1), r(0.3)]),
        ("bernoulli_lpmf", vec![i(0), r(0.3)]),
        ("bernoulli_lpmf", vec![i(2), r(0.3)]),
        ("bernoulli_lpmf", vec![i(1), r(0.0)]),
        ("bernoulli_lpmf", vec![i(0), r(1.0)]),
        ("bernoulli_lpmf", vec![i(1), r(1.5)]),
        ("bernoulli_logit_lpmf", vec![i(1), r(2.0)]),
        ("bernoulli_logit_lpmf", vec![i(0), r(-800.0)]),
        ("bernoulli_logit_lpmf", vec![i(1), r(800.0)]),
        ("bernoulli_logit_lpmf", vec![i(1), r(-800.0)]),
        ("bernoulli_logit_lpmf", vec![i(3), r(0.0)]),
        ("poisson_lpmf", vec![i(3), r(2.5)]),
        ("poisson_lpmf", vec![i(0), r(0.0)]),
        ("poisson_lpmf", vec![i(2), r(0.0)]),
        ("poisson_lpmf", vec![i(-1), r(1.0)]),
        ("poisson_lpmf", vec![i(1000), r(900.0)]),
        ("poisson_lpmf", vec![i(1), r(-1.0)]),
        ("poisson_log_lpmf", vec![i(3), r(0.5)]),
        ("poisson_log_lpmf", vec![i(0), r(ninf)]),
        ("poisson_log_lpmf", vec![i(2), r(ninf)]),
        ("poisson_log_lpmf", vec![i(-1), r(0.0)]),
        ("binomial_lpmf", vec![i(3), i(10), r(0.4)]),
        ("binomial_lpmf", vec![i(0), i(5), r(0.0)]),
        ("binomial_lpmf", vec![i(5), i(5), r(1.0)]),
        ("binomial_lpmf", vec![i(2), i(5), r(1.0)]),
        ("binomial_lpmf", vec![i(6), i(5), r(0.5)]),
        ("binomial_lpmf", vec![i(-1), i(5), r(0.5)]),
        ("binomial_lpmf", vec![i(0), i(-1), r(0.5)]),
        ("binomial_lpmf", vec![i(1), i(3), r(2.0)]),
        ("categorical_lpmf", vec![i(2), v(&[0.2, 0.5, 0.3])]),
        ("categorical_lpmf", vec![i(4), v(&[0.2, 0.5, 0.3])]),
        ("categorical_lpmf", vec![i(0), v(&[0.2, 0.5, 0.3])]),
        ("categorical_lpmf", vec![i(1), v(&[0.0, 1.0])]),
        ("categorical_lpmf", vec![i(1), v(&[0.2, 0.7])]),
        ("categorical_logit_lpmf", vec![i(1), v(&[1.0, 2.0, -1.0])]),
        ("categorical_logit_lpmf", vec![i(3), v(&[700.0, 2.0, -1.0])]),
        ("categorical_logit_lpmf", vec![i(4), v(&[1.0, 2.0, -1.0])]),
    ]
}

#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn densities_match_the_rust_natives() {
    let cases = density_cases();
    let mut rows = vec![];
    for (name, args) in &cases {
        let want = match native(name)(&mut ctx(None), args) {
            Ok(Value::Real(x)) => Some(x),
            Ok(other) => panic!("{name}: {other:?}"),
            Err(_) => None,
        };
        rows.push(json!({
            "name": name,
            "args": args.iter().map(arg).collect::<Vec<_>>(),
            "want": want.map(num),
        }));
    }
    let script = format!(
        "{DECODE}
cases = json.loads(sys.stdin.read() if len(sys.argv) < 2 else open(sys.argv[1]).read())
for c in cases:
    got = float(getattr(b, c['name'])(*[arg(a) for a in c['args']]))
    print(repr(got))
"
    );
    let file = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_densities.json");
    std::fs::write(&file, Json::Array(rows).to_string()).unwrap();
    let out = run_python(&script, &[file.to_str().unwrap()]);
    let got: Vec<f64> = out.lines().map(|l| l.parse().unwrap()).collect();
    assert_eq!(got.len(), cases.len());
    let mut worst: f64 = 0.0;
    let mut wrong = vec![];
    for ((name, args), got) in cases.iter().zip(got) {
        let want = match native(name)(&mut ctx(None), args) {
            Ok(Value::Real(x)) => Some(x),
            _ => None,
        };
        let ok = match want {
            None => got.is_nan(),
            Some(w) if w.is_infinite() || w.is_nan() => got == w || (got.is_nan() && w.is_nan()),
            Some(w) => {
                worst = worst.max((got - w).abs() / w.abs().max(1.0));
                (got - w).abs() <= 1e-12 * w.abs().max(1.0)
            }
        };
        if !ok {
            wrong.push(format!("{name}{args:?}: jax {got:e}, rust {want:?}"));
        }
    }
    let errors = cases
        .iter()
        .filter(|(n, a)| native(n)(&mut ctx(None), a).is_err())
        .count();
    eprintln!(
        "{} density cases ({errors} errors on the CPU backend, NaN here); worst relative \
         difference {worst:e}",
        cases.len()
    );
    assert!(
        wrong.is_empty(),
        "{} of {} differ:\n{}",
        wrong.len(),
        cases.len(),
        wrong.join("\n")
    );
}

/// The random numbers, each with arguments that exercise it.
fn rng_cases() -> Vec<(&'static str, Vec<Value>)> {
    vec![
        ("exponential_rng", vec![r(1.5)]),
        ("exponential_rng", vec![v(&[0.5, 2.0])]),
        ("gamma_rng", vec![r(2.5), r(1.5)]),
        ("gamma_rng", vec![r(0.3), r(2.0)]),
        ("gamma_rng", vec![v(&[1.0, 4.0]), v(&[2.0, 0.5])]),
        ("beta_rng", vec![r(2.0), r(5.0)]),
        ("beta_rng", vec![r(0.5), r(0.5)]),
        ("lognormal_rng", vec![r(0.5), r(0.8)]),
        ("cauchy_rng", vec![r(1.0), r(2.0)]),
        ("double_exponential_rng", vec![r(-1.0), r(0.5)]),
        ("student_t_rng", vec![r(3.0), r(1.0), r(2.0)]),
        (
            "student_t_rng",
            vec![v(&[1.0, 30.0]), v(&[0.0, 0.0]), v(&[1.0, 1.0])],
        ),
        ("chi_square_rng", vec![r(3.0)]),
        ("chi_square_rng", vec![v(&[1.0, 10.0])]),
        ("bernoulli_rng", vec![r(0.3)]),
        ("bernoulli_logit_rng", vec![r(-0.5)]),
        ("binomial_rng", vec![i(10), r(0.3)]),
        ("binomial_rng", vec![i(200), r(0.9)]),
        ("binomial_rng", vec![i(0), r(0.5)]),
        ("poisson_rng", vec![r(3.5)]),
        ("poisson_rng", vec![r(0.0)]),
        ("poisson_rng", vec![r(50.0)]),
        ("poisson_log_rng", vec![r(1.0)]),
        ("categorical_rng", vec![v(&[0.2, 0.5, 0.3])]),
        ("categorical_rng", vec![v(&[0.0, 1.0, 0.0])]),
        ("categorical_logit_rng", vec![v(&[1.0, 0.0, -1.0])]),
        (
            "multi_normal_rng",
            vec![v(&[1.0, -1.0]), m(&[&[2.0, 0.5], &[0.5, 1.0]])],
        ),
        (
            "multi_normal_cholesky_rng",
            vec![v(&[0.0, 1.0]), m(&[&[1.5, 9.0], &[0.3, 0.8]])],
        ),
        ("dirichlet_rng", vec![v(&[1.0, 2.0, 3.0])]),
    ]
}

fn components(x: &Value) -> Vec<f64> {
    match x {
        Value::Int(n) => vec![*n as f64],
        Value::Real(x) => vec![*x],
        Value::Vector(x) => x.iter().copied().collect(),
        other => panic!("{other:?}"),
    }
}

#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn random_numbers_match_the_rust_natives_in_distribution() {
    const N: usize = 20_000;
    let cases = rng_cases();
    let mut rows = vec![];
    for (c, (name, args)) in cases.iter().enumerate() {
        let mut rng = chain_rng(42, c as u64 + 1);
        let mut ctx = ctx(Some(&mut rng));
        let draws: Vec<Vec<f64>> = (0..N)
            .map(|_| components(&native(name)(&mut ctx, args).unwrap()))
            .collect();
        // Per component: the deciles of the Rust draws and the Rust CDF there.
        let k = draws[0].len();
        let mut points = vec![];
        for j in 0..k {
            let mut col: Vec<f64> = draws.iter().map(|d| d[j]).collect();
            col.sort_by(|a, b| a.total_cmp(b));
            let mut ps = vec![];
            for q in 1..10 {
                let x = col[q * N / 10];
                let f = col.partition_point(|y| *y <= x) as f64 / N as f64;
                ps.push(json!([x, f]));
            }
            points.push(ps);
        }
        rows.push(json!({
            "name": name,
            "args": args.iter().map(arg).collect::<Vec<_>>(),
            "points": points,
        }));
    }
    let script = format!(
        "{DECODE}
import numpy as np
N = {N}
cases = json.loads(open(sys.argv[1]).read())
for c, case in enumerate(cases):
    args = [arg(a) for a in case['args']]
    f = getattr(b, case['name'])
    keys = jax.random.split(jax.random.key(1000 + c), N)
    x = np.asarray(jax.jit(jax.vmap(lambda k: f(k, *args)))(keys), dtype=float).reshape(N, -1)
    worst = 0.0
    for j, ps in enumerate(case['points']):
        for xq, fr in ps:
            fj = float(np.mean(x[:, j] <= xq))
            p = min(max((fj + fr) / 2, 1.0 / N), 1 - 1.0 / N)
            se = (2 * p * (1 - p) / N) ** 0.5
            worst = max(worst, abs(fj - fr) / se)
    print(case['name'], worst)
"
    );
    let file = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_rngs.json");
    std::fs::write(&file, Json::Array(rows).to_string()).unwrap();
    let out = run_python(&script, &[file.to_str().unwrap()]);
    assert_eq!(out.lines().count(), cases.len(), "{out}");
    eprintln!("{out}");
    let mut wrong = vec![];
    for (line, (name, args)) in out.lines().zip(&cases) {
        let z: f64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
        // 29 cases x up to 27 points: 5 standard errors, not 3.
        if z.is_nan() || z > 5.0 {
            wrong.push(format!(
                "{name}{args:?}: CDFs differ by {z:.1} standard errors"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The CDF test can fail: a wrong distribution (a rate read as a scale) is
/// caught, so a pass means something.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_rng_comparison_catches_a_wrong_distribution() {
    let mut rng = chain_rng(1, 1);
    let mut c = ctx(Some(&mut rng));
    // Rust: gamma(2, rate 4); JAX, deliberately: gamma(2, rate 1/4).
    let f = native("gamma_rng");
    let mut col: Vec<f64> = (0..20_000)
        .map(|_| components(&f(&mut c, &[r(2.0), r(4.0)]).unwrap())[0])
        .collect();
    col.sort_by(|a, b| a.total_cmp(b));
    let median = col[10_000];
    let script = format!(
        "{DECODE}
import numpy as np
keys = jax.random.split(jax.random.key(0), 20000)
x = np.asarray(jax.vmap(lambda k: b.gamma_rng(k, 2.0, 0.25))(keys))
print(float(np.mean(x <= {median})))
"
    );
    let f: f64 = run_python(&script, &[]).trim().parse().unwrap();
    assert!((f - 0.5).abs() > 0.3, "{f}");
}
