//! `laplace test` end to end, through the real binary.
//!
//! CmdStan is faked: a directory whose `makefile` "builds" the test program
//! by copying a shell script that prints whatever protocol lines the test
//! wants. That exercises staging, `make`, running and reporting without a
//! C++ toolchain. One acceptance test runs the real thing when
//! `LAPLACE_TEST_CMDSTAN` names a CmdStan installation.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Lib {
    _tmp: tempfile::TempDir,
    dir: PathBuf,
    home: PathBuf,
    env: Vec<(String, String)>,
}

const LIB: &str = "\
pub real twice(real x) {
  return 2 * x;
}

pub real thrice(real x) {
  return 3 * x;
}
";

const TESTS: &str = r#"test "twice doubles" {
  expect_near(stats::twice(1.5), 3, 1e-12);
}

test "twice of zero" {
  expect_eq(1, 1);
  expect_true(stats::twice(0) == 0);
}
"#;

fn lib(tests: Option<&str>) -> Lib {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("stats");
    let home = tmp.path().join("home");
    fs::create_dir_all(&dir).unwrap();
    fs::create_dir_all(&home).unwrap();
    fs::write(
        dir.join("laplace.toml"),
        "name = \"stats\"\nversion = \"1.0.0\"\n",
    )
    .unwrap();
    fs::write(dir.join("stats.laplacelib"), LIB).unwrap();
    if let Some(tests) = tests {
        fs::create_dir_all(dir.join("tests")).unwrap();
        fs::write(dir.join("tests/basic.laplacetest"), tests).unwrap();
    }
    Lib {
        _tmp: tmp,
        dir,
        home,
        env: Vec::new(),
    }
}

fn executable(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    let mut perms = fs::metadata(path).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
    fs::set_permissions(path, perms).unwrap();
}

impl Lib {
    /// A fake CmdStan whose built "program" prints `stdout` and `stderr`.
    /// `build_error`, when set, makes the build fail with that message.
    fn fake_cmdstan(&mut self, stdout: &str, stderr: &str, build_error: Option<&str>) -> PathBuf {
        let root = self.home.join("fake-cmdstan");
        fs::create_dir_all(&root).unwrap();
        executable(
            &root.join("fake-model"),
            &format!(
                "#!/bin/sh\necho \"$@\" > args.txt\ncat <<'EOF'\n{stdout}\nEOF\ncat <<'EOF' 1>&2\n\
                 {stderr}\nEOF\nexit 0\n"
            ),
        );
        let recipe = match build_error {
            Some(message) => format!("\t@echo '{message}' 1>&2; exit 2"),
            None => "\tcp $(CURDIR)/fake-model $@".to_string(),
        };
        fs::write(root.join("makefile"), format!("%: %.stan\n{recipe}\n")).unwrap();
        self.env
            .push(("CMDSTAN".into(), root.to_string_lossy().into_owned()));
        root
    }

    fn run(&self, args: &[&str]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_laplace"));
        cmd.arg("test")
            .args(args)
            .current_dir(&self.dir)
            .env("HOME", &self.home)
            .env_remove("CMDSTAN")
            .env_remove("LAPLACE_STANC");
        for (k, v) in &self.env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    }
}

fn text(out: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn passing_tests_report_ok_and_leave_the_program_in_build_tests() {
    let mut lib = lib(Some(TESTS));
    lib.fake_cmdstan(
        "LAPLACE_TEST BEGIN 1\nLAPLACE_TEST END 1\nLAPLACE_TEST BEGIN 2\nLAPLACE_TEST END 2",
        "",
        None,
    );
    let out = lib.run(&[]);
    let (stdout, stderr) = text(&out);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(
        stdout.contains("running 2 tests of stats 1.0.0\n"),
        "{stdout}"
    );
    assert!(stdout.contains("test \"twice doubles\" ... ok\n"));
    assert!(
        stdout.ends_with("test result: ok. 2 passed; 0 failed\n"),
        "{stdout}"
    );
    // thrice is public and no test calls it.
    assert!(
        stderr.contains(
            "warning: 1 of 2 public functions of `stats` is not called by any test: thrice"
        ),
        "{stderr}"
    );

    let program = fs::read_to_string(lib.dir.join("build/tests/stats.stan")).unwrap();
    assert!(program.contains("expect_near(stats__twice(1.5), 3, 1e-12, 1);"));
    // CmdStan works in the cache, never in the package.
    let cache = lib.home.join(".laplace/cache/tests");
    let work = fs::read_dir(&cache)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    assert!(work
        .file_name()
        .unwrap()
        .to_string_lossy()
        .starts_with("stats-"));
    let args = fs::read_to_string(work.join("args.txt")).unwrap();
    assert!(
        args.starts_with(
            "sample algorithm=fixed_param num_samples=1 num_warmup=0 random seed=1 output file="
        ),
        "{args}"
    );
    assert!(!lib.dir.join("build/tests/stats").exists());
}

#[test]
fn a_failing_assertion_fails_the_run_with_its_location() {
    let mut lib = lib(Some(TESTS));
    lib.fake_cmdstan(
        "LAPLACE_TEST BEGIN 1\nLAPLACE_TEST FAIL 1 value 2.9 3 0.1 1e-12\nLAPLACE_TEST END 1\n\
         LAPLACE_TEST BEGIN 2\nLAPLACE_TEST END 2",
        "",
        None,
    );
    let out = lib.run(&["--filter", "twice"]);
    let (stdout, stderr) = text(&out);
    assert!(!out.status.success());
    assert!(
        stdout.contains("test \"twice doubles\" ... FAILED\n"),
        "{stdout}"
    );
    assert!(
        stdout.contains(
            "  tests/basic.laplacetest:2:3: expect_near: got 2.9, expected 3 (|difference| 0.1 > \
             tolerance 1e-12)\n"
        ),
        "{stdout}"
    );
    assert!(
        stdout.contains("test result: FAILED. 1 passed; 1 failed\n"),
        "{stdout}"
    );
    assert!(
        stderr.contains("error: the tests of `stats` failed"),
        "{stderr}"
    );
}

#[test]
fn a_test_that_throws_is_an_error_and_later_tests_did_not_run() {
    let mut lib = lib(Some(TESTS));
    lib.fake_cmdstan(
        "LAPLACE_TEST BEGIN 1",
        "Exception: nope (in '/w/stats.stan', line 999, column 2)",
        None,
    );
    let out = lib.run(&[]);
    let (stdout, _) = text(&out);
    assert!(!out.status.success());
    assert!(
        stdout.contains("test \"twice doubles\" ... ERROR\n"),
        "{stdout}"
    );
    assert!(stdout.contains("test \"twice of zero\" ... not run\n"));
    assert!(
        stdout.contains("  build/tests/stats.stan:999: the test stopped with an exception: nope\n")
    );
    assert!(stdout.contains("1 later test did not run"), "{stdout}");
}

#[test]
fn a_program_that_does_not_build_is_an_error() {
    let mut lib = lib(Some(TESTS));
    lib.fake_cmdstan("", "", Some("Semantic error: bad things"));
    let out = lib.run(&[]);
    let (_, stderr) = text(&out);
    assert!(!out.status.success());
    assert!(
        stderr.contains("the test program does not compile with CmdStan:"),
        "{stderr}"
    );
    assert!(stderr.contains("Semantic error: bad things"), "{stderr}");
}

#[test]
fn without_cmdstan_the_error_says_how_to_get_it() {
    let lib = lib(Some(TESTS));
    let out = lib.run(&[]);
    let (_, stderr) = text(&out);
    assert!(!out.status.success());
    assert!(
        stderr.contains("runs the tests with CmdStan, which was not found"),
        "{stderr}"
    );
    assert!(stderr.contains("--cmdstan <dir>"));
}

#[test]
fn no_run_only_type_checks() {
    let mut lib = lib(Some(TESTS));
    let stanc = lib.home.join("stanc.sh");
    executable(&stanc, "#!/bin/sh\nexit 0\n");
    lib.env
        .push(("LAPLACE_STANC".into(), stanc.to_string_lossy().into_owned()));
    let out = Command::new(env!("CARGO_BIN_EXE_laplace"))
        .args(["test", "--no-run"])
        .current_dir(&lib.dir)
        .env("HOME", &lib.home)
        .env_remove("CMDSTAN")
        .envs(lib.env.iter().map(|(k, v)| (k, v)))
        .output()
        .unwrap();
    let (stdout, stderr) = text(&out);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(
        stdout.contains("stanc: OK (2 tests compile; not run)"),
        "{stdout}"
    );
    assert!(!lib.home.join(".laplace/cache/tests").exists());
}

#[test]
fn require_coverage_fails_when_a_public_function_is_untested() {
    let mut lib = lib(Some(TESTS));
    lib.fake_cmdstan(
        "LAPLACE_TEST BEGIN 1\nLAPLACE_TEST END 1\nLAPLACE_TEST BEGIN 2\nLAPLACE_TEST END 2",
        "",
        None,
    );
    let out = lib.run(&["--require-coverage"]);
    let (stdout, stderr) = text(&out);
    assert!(!out.status.success());
    assert!(stdout.contains("test result: ok."), "{stdout}");
    assert!(
        stderr.contains(
            "error: 1 of 2 public functions of `stats` is not called by any test: thrice"
        ),
        "{stderr}"
    );
    assert!(stderr.contains("--require-coverage"), "{stderr}");
}

#[test]
fn a_package_without_tests_says_so() {
    let lib = lib(None);
    let out = lib.run(&[]);
    let (stdout, stderr) = text(&out);
    assert!(out.status.success(), "{stderr}");
    assert!(stdout.contains("has no .laplacetest files"), "{stdout}");
    assert!(stderr.contains("2 public functions"), "{stderr}");
    assert!(!lib.run(&["--require-coverage"]).status.success());
}

#[test]
fn errors_in_test_files_point_at_them() {
    let lib = lib(Some("test \"x\" {\n  real y = stats::missing(1);\n}\n"));
    let out = lib.run(&[]);
    let (_, stderr) = text(&out);
    assert!(!out.status.success());
    assert!(
        stderr.contains(
            "error: `stats` has no function `missing`\n  --> tests/basic.laplacetest:2:12"
        ),
        "{stderr}"
    );
}

/// The real thing: `LAPLACE_TEST_CMDSTAN=~/.cmdstan/cmdstan-2.39.0 cargo
/// test --test laplace_test real_cmdstan`. Skipped (passes) when unset.
#[test]
fn real_cmdstan_runs_passing_failing_and_throwing_tests() {
    let Some(root) = std::env::var_os("LAPLACE_TEST_CMDSTAN") else {
        eprintln!("skipped: set LAPLACE_TEST_CMDSTAN to a CmdStan installation to run");
        return;
    };
    let mut lib = lib(Some(
        r#"test "passes" {
  expect_near(stats::twice(1.5), 3, 1e-12);
  expect_rel_near(stats::thrice(1e10), 3e10, 1e-15);
  expect_near(positive_infinity(), positive_infinity(), 0);
  expect_near([1, 2]', [1, 2]', 0);
  expect_near([[1, 2], [3, 4]], [[1, 2], [3, 4]], 0);
  expect_near({1.0, 2.0}, {1.0, 2.0}, 0);
}

test "fails" {
  expect_near(stats::twice(1), 2.5, 1e-12);
  expect_near(not_a_number(), not_a_number(), 1);
  expect_near([[1, 2]], [[1], [2]], 0);
  expect_eq(1, 2);
}

test "throws" {
  real x = stats::twice(1);
  reject("on purpose");
}

test "never runs" { expect_true(1); }
"#,
    ));
    lib.env.push((
        "CMDSTAN".into(),
        PathBuf::from(root).to_string_lossy().into_owned(),
    ));
    let out = lib.run(&[]);
    let (stdout, stderr) = text(&out);
    assert!(!out.status.success(), "{stdout}\n{stderr}");
    assert!(
        stdout.contains("test \"passes\" ... ok\n"),
        "{stdout}\n{stderr}"
    );
    assert!(stdout.contains("test \"fails\" ... FAILED\n"), "{stdout}");
    assert!(stdout.contains("tests/basic.laplacetest:11:3: expect_near: got 2, expected 2.5"));
    assert!(stdout.contains("tests/basic.laplacetest:12:3: expect_near: got nan, expected nan"));
    assert!(stdout.contains(
        "tests/basic.laplacetest:13:3: expect_near: shape mismatch: got 1 x 2, expected 2 x 1"
    ));
    assert!(stdout.contains("tests/basic.laplacetest:14:3: expect_eq: got 1, expected 2"));
    assert!(
        stdout
            .contains("tests/basic.laplacetest:19: the test stopped with an exception: on purpose"),
        "{stdout}"
    );
    assert!(stdout.contains("test \"never runs\" ... not run\n"));
    assert!(stdout.contains("test result: FAILED. 1 passed; 1 failed; 1 errored; 1 not run"));
}

/// A whole-posterior method is a plain function over draws, tested like
/// any other. `LAPLACE_TEST_CMDSTAN=... cargo test --test laplace_test
/// whole_posterior`. Skipped (passes) when unset.
#[test]
fn a_whole_posterior_function_is_tested_like_any_function() {
    let Some(root) = std::env::var_os("LAPLACE_TEST_CMDSTAN") else {
        eprintln!("skipped: set LAPLACE_TEST_CMDSTAN to a CmdStan installation to run");
        return;
    };
    let mut lib = lib(Some(
        r#"test "share of positive draws" {
  expect_near(stats::prob_positive({1.0, -1.0, 2.0, 3.0}), 0.75, 1e-12);
  expect_near(stats::prob_positive({-1.0}), 0, 0);
}

test "newsvendor quantity" {
  // Demand 10 or 20, equally likely; selling at 5 what costs 1 to order.
  vector[3] q = [5, 10, 20]';
  expect_near(stats::argmin_expected_loss(q, {10.0, 20.0}, 5, 1), 20, 0);
}
"#,
    ));
    fs::write(
        lib.dir.join("stats.laplacelib"),
        r#"// @laplace
// @brief Share of draws above zero.
pub real prob_positive(array[] real draws) {
  real n = 0;
  for (s in 1:size(draws)) {
    n += draws[s] > 0;
  }
  return n / size(draws);
}

// @laplace
// @brief Order quantity on `q_grid` with the least expected newsvendor loss.
pub real argmin_expected_loss(vector q_grid, array[] real demand, real price, real cost) {
  real best = q_grid[1];
  real best_loss = positive_infinity();
  for (i in 1:rows(q_grid)) {
    real loss = 0;
    for (s in 1:size(demand)) {
      loss += cost * q_grid[i] - price * fmin(q_grid[i], demand[s]);
    }
    if (loss < best_loss) {
      best_loss = loss;
      best = q_grid[i];
    }
  }
  return best;
}

pub @template summary($name: ident, $x: ident) {
  posterior quantities {
    real ${name}_p = prob_positive($x);
  }
}
"#,
    )
    .unwrap();
    lib.env.push((
        "CMDSTAN".into(),
        PathBuf::from(root).to_string_lossy().into_owned(),
    ));
    let out = lib.run(&["--require-coverage"]);
    let (stdout, stderr) = text(&out);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(
        stdout.contains("test result: ok. 2 passed"),
        "{stdout}\n{stderr}"
    );
}
