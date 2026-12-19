//! JAX step 7: a model package's tests (`laplace new model`, then
//! `laplace sampler test-models`, which `laplace test` forwards to), on
//! the JAX backend. Each failure a test file can describe is shown to be
//! caught: a wrong value, a gradient that is not finite, an uncovered
//! function, a kernel in a model package, an argument of the wrong shape.
//!
//! Ignored by default (it needs Python with jax):
//!
//!   LAPLACE_PYTHON=laplace-jax/.venv/bin/python \
//!     cargo test -p laplace-sample --test jax_models -- --ignored

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// `(succeeded, stdout, stderr)` of `laplace-sample` in `dir`.
fn cli(dir: &Path, args: &[&str]) -> (bool, String, String) {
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

fn append(path: &Path, text: &str) {
    let mut s = std::fs::read_to_string(path).unwrap();
    s.push_str(text);
    std::fs::write(path, s).unwrap();
}

/// A fresh package from `laplace new model normal --package stats`.
fn scaffold(tmp: &Path) -> PathBuf {
    let (ok, out, err) = cli(tmp, &["new", "model", "normal", "--package", "stats"]);
    assert!(ok, "{out}{err}");
    tmp.join("stats")
}

fn test(pkg: &Path, extra: &[&str]) -> (bool, String, String) {
    let mut args = vec!["sampler", "test-models", "."];
    args.extend(extra);
    cli(pkg, &args)
}

/// S2 (0.7): a model package imports another model package. Its tests
/// take the dependency from the package's own laplace.lock, the JAX
/// lowering calls it as `core__prior`, and coverage counts only the
/// package's own functions.
#[test]
#[ignore = "needs Python with jax (LAPLACE_PYTHON)"]
fn a_model_package_calls_the_model_package_it_imports() {
    use laplace::manifest::PackageKind;
    use laplace::resolve::lockfile::{write_lockfile, LockedPackage, Lockfile};
    let tmp = tempfile::tempdir().unwrap();
    let pkg = scaffold(tmp.path());
    let core = tmp.path().join("core");
    std::fs::create_dir_all(core.join("models")).unwrap();
    std::fs::write(
        core.join("laplace.toml"),
        "name = \"core\"\nversion = \"0.1.0\"\nkind = \"models\"\nlaplace = \">=0.5\"\n",
    )
    .unwrap();
    std::fs::write(
        core.join("models/core.lapis"),
        "functions {\n  pub real prior(real mu) { return normal_lpdf(mu | 0, 10); }\n}\n",
    )
    .unwrap();
    write_lockfile(
        &pkg.join("laplace.lock"),
        &Lockfile {
            root: vec!["core".into()],
            packages: vec![LockedPackage {
                kind: PackageKind::Models,
                ..LockedPackage::leaf("core", "0.1.0", "sha256:0", "path+../core")
            }],
        },
    )
    .unwrap();
    let model = pkg.join("models/normal.lapis");
    let src = std::fs::read_to_string(&model).unwrap();
    assert!(src.contains("+ normal_lpdf(mu | 0, 10)"), "{src}");
    std::fs::write(
        &model,
        format!(
            "library {{\n  import core\n}}\n\n{}",
            src.replace("+ normal_lpdf(mu | 0, 10)", "+ core::prior(mu)")
        ),
    )
    .unwrap();
    let mut c = Command::new(env!("CARGO_BIN_EXE_laplace-sample"));
    let out = c
        .current_dir(&pkg)
        .args(["sampler", "test-models", ".", "--require-coverage"])
        .env("HOME", tmp.path())
        .env("LAPLACE_JAX_CACHE", tmp.path().join("cache"))
        .env("PYTHONPATH", repo().join("laplace-jax/src"))
        .envs(std::env::var("LAPLACE_PYTHON").map(|p| ("LAPLACE_PYTHON", p)))
        .output()
        .unwrap();
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(out.status.success(), "{stdout}{stderr}");
    // The same expected values as without the import: the same density.
    assert!(stdout.contains("2 passed, 0 failed"), "{stdout}");
    assert!(
        stdout.contains("every function of `stats` is reached by a case (1)"),
        "{stdout}"
    );
}

#[test]
#[ignore = "needs Python with jax (LAPLACE_PYTHON)"]
fn a_new_model_package_passes_its_own_tests() {
    let tmp = tempfile::tempdir().unwrap();
    let pkg = scaffold(tmp.path());
    let (ok, out, err) = test(&pkg, &["--require-coverage"]);
    assert!(ok, "{out}{err}");
    assert!(
        out.contains("2 cases from 1 file on the JAX backend"),
        "{out}"
    );
    assert!(
        out.contains("ok    tests/normal.test.toml: normal: matches scipy -- value off by"),
        "{out}"
    );
    assert!(
        out.contains("gradient agrees with finite differences"),
        "{out}"
    );
    assert!(out.contains("-inf, as expected"), "{out}");
    assert!(
        out.contains("every function of `stats` is reached by a case (1)"),
        "{out}"
    );
    assert!(out.contains("2 passed, 0 failed"), "{out}");
}

#[test]
#[ignore = "needs Python with jax (LAPLACE_PYTHON)"]
fn every_kind_of_argument_reaches_the_function() {
    let tmp = tempfile::tempdir().unwrap();
    let pkg = scaffold(tmp.path());
    std::fs::write(
        pkg.join("models/logistic.lapis"),
        "functions {\n  real logistic(matrix X, vector beta, array[] int y, int k) {\n    \
         return bernoulli_logit_lpmf(y | X * beta) + k * normal_lpdf(beta | 0, 1);\n  }\n}\n",
    )
    .unwrap();
    // From scipy.stats: bernoulli(p).logpmf(y).sum() + 2 * norm.logpdf(b).sum().
    std::fs::write(
        pkg.join("tests/logistic.test.toml"),
        "[[case]]\nname = \"logistic: matches scipy\"\nfunction = \"logistic\"\n\
         expected = -6.6438772143504075\n\
         args = { X = [[1, 0.5], [1, -1.0], [1, 2.0]], beta = [0.2, -0.4], y = [1, 0, 1], k = 2 }\n",
    )
    .unwrap();
    let (ok, out, err) = test(&pkg, &["--filter", "logistic"]);
    assert!(ok, "{out}{err}");
    assert!(out.contains("1 passed, 0 failed"), "{out}");

    // A matrix given as a flat list is refused before anything runs.
    append(
        &pkg.join("tests/logistic.test.toml"),
        "\n[[case]]\nname = \"flat\"\nfunction = \"logistic\"\nexpected = 0\n\
         args = { X = [1, 0.5], beta = [0.2, -0.4], y = [1], k = 2 }\n",
    );
    let (ok, out, err) = test(&pkg, &[]);
    assert!(!ok, "{out}{err}");
    assert!(
        err.contains(
            "tests/logistic.test.toml:8: case `flat`: `X` is a matrix: give an array of rows"
        ),
        "{err}"
    );
}

#[test]
#[ignore = "needs Python with jax (LAPLACE_PYTHON)"]
fn wrong_values_and_broken_gradients_fail() {
    let tmp = tempfile::tempdir().unwrap();
    let pkg = scaffold(tmp.path());
    append(
        &pkg.join("models/normal.lapis"),
        "functions {\n  real kinked(real a) { return -sqrt(square(a - 0.9)); }\n}\n",
    );
    append(
        &pkg.join("tests/normal.test.toml"),
        "\n[[case]]\nname = \"off in the fourth digit\"\nfunction = \"normal\"\n\
         expected = -9.8463\nargs = { y = [0.5, -1.2, 2.0], mu = 0.3, sigma = 1.5 }\n\
         \n[[case]]\nname = \"a kink\"\nfunction = \"kinked\"\nexpected = 0\nargs = { a = 0.9 }\n",
    );
    let (ok, out, err) = test(&pkg, &[]);
    assert!(!ok, "{out}{err}");
    assert!(
        out.contains("FAIL  tests/normal.test.toml: off in the fourth digit -- -9.846295661248")
            && out.contains("expected -9.8463 (off by"),
        "{out}"
    );
    assert!(
        out.contains("FAIL  tests/normal.test.toml: a kink -- the gradient is not finite"),
        "{out}"
    );
    assert!(out.contains("2 passed, 2 failed"), "{out}");
    // `gradient = false` takes the kink out of the gradient check.
    let path = pkg.join("tests/normal.test.toml");
    let text = std::fs::read_to_string(&path)
        .unwrap()
        .replace("args = { a = 0.9 }", "args = { a = 0.9 }\ngradient = false");
    std::fs::write(&path, text).unwrap();
    let (_, out, _) = test(&pkg, &[]);
    assert!(
        out.contains("ok    tests/normal.test.toml: a kink"),
        "{out}"
    );
}

#[test]
#[ignore = "needs Python with jax (LAPLACE_PYTHON)"]
fn coverage_and_package_shape_are_enforced() {
    let tmp = tempfile::tempdir().unwrap();
    let pkg = scaffold(tmp.path());
    append(
        &pkg.join("models/normal.lapis"),
        "functions {\n  real unused(real a) { return a; }\n}\n",
    );
    let (ok, out, err) = test(&pkg, &[]);
    assert!(ok, "a warning only without --require-coverage: {out}{err}");
    assert!(
        out.contains("warning: 1 of 2 functions of `stats` is not reached by any case: unused"),
        "{out}"
    );
    let (ok, out, _) = test(&pkg, &["--require-coverage"]);
    assert!(!ok);
    assert!(out.contains("error: 1 of 2 functions"), "{out}");

    // A kernel has no place in a model package.
    std::fs::write(
        pkg.join("models/walk.lapis"),
        "kernel walk {\n  step {\n    move(q);\n  }\n}\n",
    )
    .unwrap();
    let (ok, out, err) = test(&pkg, &[]);
    assert!(!ok, "{out}{err}");
    assert!(
        err.contains("models/walk.lapis: holds a kernel; a model package holds functions only"),
        "{err}"
    );
}
