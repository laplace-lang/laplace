//! End-to-end tests for the package-author and compiler-maintenance
//! workflow: `--version`, the `laplace` manifest key, `init --update`, cache
//! refresh, path dependencies, `release` and `self-update`.
//!
//! Like `tests/cli.rs`, every test runs the real binary against temp
//! directories with `HOME` pointed at a fake home. Git remotes are local bare
//! repositories; nothing here touches the network.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Env {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    home: PathBuf,
    extra_env: Vec<(String, String)>,
}

fn setup() -> Env {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().to_path_buf();
    let home = root.join("home");
    fs::create_dir_all(home.join(".laplace").join("registry")).unwrap();
    Env {
        _tmp: tmp,
        root,
        home,
        extra_env: Vec::new(),
    }
}

impl Env {
    /// A fresh directory under the test root.
    fn dir(&self, name: &str) -> PathBuf {
        let dir = self.root.join(name);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn registry(&self) -> PathBuf {
        self.home.join(".laplace").join("registry")
    }

    fn cache(&self) -> PathBuf {
        self.home.join(".laplace").join("packages")
    }

    fn run_in(&self, cwd: &Path, args: &[&str]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_laplace"));
        cmd.args(args)
            .current_dir(cwd)
            .env("HOME", &self.home)
            .env("LAPLACE_REGISTRY", self.registry())
            .env_remove("LAPLACE_INDEX")
            .env_remove("LAPLACE_RELEASES_URL")
            .env_remove("CMDSTAN")
            // Keep git from reading the developer's own config (signing,
            // hooks, default branch) inside `laplace release` tests.
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com");
        for (key, value) in &self.extra_env {
            cmd.env(key, value);
        }
        // A test that sets up a package index resolves against it, not
        // against the local registry.
        if self.extra_env.iter().any(|(k, _)| k == "LAPLACE_INDEX") {
            cmd.env_remove("LAPLACE_REGISTRY");
        }
        cmd.output().expect("failed to run laplace binary")
    }
}

fn write(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, contents).unwrap();
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).to_string()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).to_string()
}

/// Both streams, for assertions that should not care which one a note went to.
fn all_output(output: &Output) -> String {
    format!("{}{}", stdout(output), stderr(output))
}

// -- Phase 1: compiler versioning -------------------------------------------

#[test]
fn version_flag_prints_the_cargo_version() {
    let env = setup();
    let out = env.run_in(&env.root, &["--version"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.starts_with(&format!("laplace {}", env!("CARGO_PKG_VERSION"))),
        "{text}"
    );
}

#[test]
fn version_verbose_names_commit_target_and_directories() {
    let env = setup();
    let out = env.run_in(&env.root, &["version", "--verbose"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    for key in [
        "version:",
        "commit:",
        "built:",
        "target:",
        "cache:",
        "registry:",
    ] {
        assert!(text.contains(key), "missing {key}: {text}");
    }
    // The directories reported are the ones actually in use.
    assert!(text.contains(&env.cache().display().to_string()), "{text}");
    assert!(
        text.contains(&env.registry().display().to_string()),
        "{text}"
    );
}

// -- Phase 2: minimum compiler version in manifests -------------------------

const RBF_STAN: &str = "// @laplace\n// @brief RBF covariance.\nmatrix rbf_cov(vector x, real alpha, real rho) {\n  return gp_exp_quad_cov(x, alpha, rho);\n}\n";

const MODEL: &str = "library {\n  import gps\n}\n\ndata {\n  int N;\n  vector[N] x;\n}\nmodel {\n  matrix[N, N] K = gps::rbf_cov(x, 1.0, 1.0);\n}\n";

/// A registry package `gps@<version>` exporting `rbf_cov`, with optional
/// extra manifest lines (e.g. a `laplace = ...` requirement).
fn registry_gps(env: &Env, version: &str, extra_manifest: &str) -> PathBuf {
    let dir = env.registry().join("gps").join(version);
    write(
        &dir.join("laplace.toml"),
        &format!(
            "name = \"gps\"\nversion = \"{version}\"\n{extra_manifest}exports = [\"rbf_cov\"]\n"
        ),
    );
    write(&dir.join("gps.stan"), RBF_STAN);
    dir
}

#[test]
fn a_package_requiring_a_newer_compiler_is_refused_with_the_update_hint() {
    let env = setup();
    registry_gps(&env, "1.0.0", "laplace = \">=99.0\"\n");
    let project = env.dir("project");

    let out = env.run_in(&project, &["add", "gps"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("requires laplace >=99.0"), "{err}");
    assert!(
        err.contains(&format!("this is laplace {}", env!("CARGO_PKG_VERSION"))),
        "{err}"
    );
    assert!(err.contains("laplace self-update"), "{err}");
}

#[test]
fn a_satisfied_package_requirement_builds() {
    let env = setup();
    registry_gps(&env, "1.0.0", "laplace = \">=0.2\"\n");
    let project = env.dir("project");
    write(&project.join("model.laplace"), MODEL);

    let out = env.run_in(&project, &["add", "gps"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let out = env.run_in(&project, &["doc", "gps::rbf_cov"]);
    assert!(out.status.success(), "{}", stderr(&out));
}

#[test]
fn a_project_requiring_a_newer_compiler_refuses_build_install_and_doc() {
    let env = setup();
    registry_gps(&env, "1.0.0", "");
    let project = env.dir("project");
    write(&project.join("model.laplace"), MODEL);
    assert!(env.run_in(&project, &["add", "gps"]).status.success());

    // Raise the bar after the fact: the gate applies to every command,
    // including the lock-only ones.
    let manifest = read(&project.join("laplace.toml"));
    write(
        &project.join("laplace.toml"),
        &format!("laplace = \">=99\"\n{manifest}"),
    );
    for args in [
        &["build", "model.laplace"][..],
        &["install"][..],
        &["doc", "gps::rbf_cov"][..],
        &["add", "gps"][..],
    ] {
        let out = env.run_in(&project, args);
        assert!(!out.status.success(), "{args:?} should fail");
        assert!(
            stderr(&out).contains("requires laplace >=99"),
            "{args:?}: {}",
            stderr(&out)
        );
    }
}

#[test]
fn a_manifest_without_the_laplace_key_imposes_nothing() {
    let env = setup();
    registry_gps(&env, "1.0.0", "");
    let project = env.dir("project");
    write(&project.join("model.laplace"), MODEL);
    assert!(env.run_in(&project, &["add", "gps"]).status.success());
    assert!(!read(&project.join("laplace.toml")).contains("laplace ="));
    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(out.status.success(), "{}", stderr(&out));
}

// -- Phase 3: `laplace init` fixes -------------------------------------------

#[test]
fn init_on_a_laplacelib_only_package_has_no_misleading_doc_warning() {
    let env = setup();
    let pkg = env.dir("splines");
    write(
        &pkg.join("splines.laplacelib"),
        "// @laplace\n// @brief Knots.\npub vector knots(int k) {\n  return rep_vector(0, k);\n}\n\nreal helper() {\n  return 1;\n}\n",
    );
    let out = env.run_in(&pkg, &["init"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = all_output(&out);
    assert!(!text.contains("doc comment -- exports is empty"), "{text}");
    assert!(!text.contains("none of the"), "{text}");
    assert!(text.contains("public (`pub`, documented): knots"), "{text}");
    assert!(text.contains("private (no `pub`"), "{text}");
    assert!(text.contains("helper"), "{text}");
    assert!(!read(&pkg.join("laplace.toml")).contains("exports"));
}

#[test]
fn init_still_warns_when_stan_sources_lack_doc_comments() {
    let env = setup();
    let pkg = env.dir("gps");
    write(
        &pkg.join("gps.stan"),
        "real jitter(real e) {\n  return e;\n}\n",
    );
    let out = env.run_in(&pkg, &["init"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("has a `// @laplace` doc comment"),
        "{}",
        stdout(&out)
    );
}

#[test]
fn init_on_an_existing_manifest_points_at_update() {
    let env = setup();
    let pkg = env.dir("gps");
    write(
        &pkg.join("laplace.toml"),
        "name = \"gps\"\nversion = \"9.9.9\"\n",
    );
    let out = env.run_in(&pkg, &["init"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("already exists -- run `laplace init --update` to sync it"),
        "{}",
        stderr(&out)
    );
    assert!(read(&pkg.join("laplace.toml")).contains("9.9.9"));
}

#[test]
fn init_update_adds_new_exports_once_and_warns_about_stale_ones() {
    let env = setup();
    let pkg = env.dir("gps");
    write(&pkg.join("gps.stan"), RBF_STAN);
    write(
        &pkg.join("laplace.toml"),
        "name = \"gps_custom\"\nversion = \"2.0.0\"\nexports = [\"removed_fn\"]\n",
    );

    let out = env.run_in(&pkg, &["init", "--update"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("rbf_cov"), "{}", stdout(&out));
    assert!(stderr(&out).contains("`removed_fn`"), "{}", stderr(&out));
    assert!(stderr(&out).contains("--prune"), "{}", stderr(&out));
    let manifest = read(&pkg.join("laplace.toml"));
    assert!(
        manifest.contains("gps_custom") && manifest.contains("2.0.0"),
        "{manifest}"
    );

    let again = env.run_in(&pkg, &["init", "--update"]);
    assert!(stdout(&again).contains("up to date"), "{}", stdout(&again));
    assert_eq!(read(&pkg.join("laplace.toml")), manifest);

    let pruned = env.run_in(&pkg, &["init", "--update", "--prune"]);
    assert!(pruned.status.success(), "{}", stderr(&pruned));
    assert!(!read(&pkg.join("laplace.toml")).contains("removed_fn"));
}

// -- git fixtures -------------------------------------------------------------

/// Run git with a clean, deterministic identity and no user config.
fn git(cwd: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_AUTHOR_NAME", "Test")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "Test")
        .env("GIT_COMMITTER_EMAIL", "test@example.com")
        .output()
        .expect("failed to spawn git");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// A working clone at `<root>/<name>-work` pushing to a bare repository at
/// `<root>/<name>.git`, with one commit on `main` holding `files`.
/// Returns `(work, bare)`.
fn git_repo(env: &Env, name: &str, files: &[(&str, &str)]) -> (PathBuf, PathBuf) {
    let bare = env.root.join(format!("{name}.git"));
    let work = env.root.join(format!("{name}-work"));
    git(
        &env.root,
        &[
            "init",
            "--quiet",
            "--bare",
            "-b",
            "main",
            bare.to_str().unwrap(),
        ],
    );
    git(
        &env.root,
        &["init", "--quiet", "-b", "main", work.to_str().unwrap()],
    );
    for (path, contents) in files {
        write(&work.join(path), contents);
    }
    git(&work, &["add", "."]);
    git(&work, &["commit", "--quiet", "-m", "init"]);
    git(&work, &["remote", "add", "origin", bare.to_str().unwrap()]);
    git(&work, &["push", "--quiet", "-u", "origin", "main"]);
    (work, bare)
}

fn gps_manifest(version: &str) -> String {
    format!("name = \"gps\"\nversion = \"{version}\"\nexports = [\"rbf_cov\"]\n")
}

// -- Phase 4: stale cache and better errors ---------------------------------

#[test]
fn update_refreshes_a_cache_whose_source_changed_without_a_version_bump() {
    let env = setup();
    let pkg = registry_gps(&env, "1.0.0", "");
    let project = env.dir("project");
    assert!(env.run_in(&project, &["add", "gps"]).status.success());
    let cached = env.cache().join("gps").join("1.0.0");
    assert!(read(&cached.join("docs.json")).contains("RBF covariance."));

    // The author edits the package in place, same version.
    write(
        &pkg.join("gps.stan"),
        &RBF_STAN.replace("RBF covariance.", "Squared exponential kernel."),
    );

    // Re-running without changes says nothing about refreshing...
    let out = env.run_in(&project, &["update", "gps"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("refreshed gps@1.0.0 (source changed)"),
        "{}",
        stdout(&out)
    );
    assert!(read(&cached.join("gps.stan")).contains("Squared exponential kernel."));
    assert!(read(&cached.join("docs.json")).contains("Squared exponential kernel."));

    // ...and a second update has nothing left to refresh.
    let again = env.run_in(&project, &["update", "gps"]);
    assert!(!stdout(&again).contains("refreshed"), "{}", stdout(&again));

    // The lock now records the new contents, so install agrees with it.
    let out = env.run_in(&project, &["install"]);
    assert!(out.status.success(), "{}", stderr(&out));
}

#[test]
fn install_refuses_a_source_that_no_longer_matches_the_lock() {
    let env = setup();
    let pkg = registry_gps(&env, "1.0.0", "");
    let project = env.dir("project");
    assert!(env.run_in(&project, &["add", "gps"]).status.success());
    let lock_before = read(&project.join("laplace.lock"));
    let cached = env.cache().join("gps").join("1.0.0").join("gps.stan");
    let cached_before = read(&cached);

    write(&pkg.join("gps.stan"), &RBF_STAN.replace("RBF", "Changed"));

    let out = env.run_in(&project, &["install"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("checksum mismatch for `gps@1.0.0`"), "{err}");
    assert!(err.contains("without a version bump"), "{err}");
    assert!(err.contains("laplace update gps"), "{err}");
    // Neither copy was used: the cache and the lock are untouched.
    assert_eq!(read(&cached), cached_before);
    assert_eq!(read(&project.join("laplace.lock")), lock_before);
}

#[test]
fn a_missing_tag_lists_the_available_tags_and_suggests_the_newest() {
    let env = setup();
    let (work, bare) = git_repo(
        &env,
        "gps",
        &[
            ("laplace.toml", &gps_manifest("0.1.0")),
            ("gps.stan", RBF_STAN),
        ],
    );
    for tag in ["0.1.0", "0.2.0", "0.10.0"] {
        git(&work, &["tag", tag]);
    }
    git(&work, &["push", "--quiet", "origin", "--tags"]);
    let project = env.dir("project");

    let out = env.run_in(
        &project,
        &[
            "add",
            "gps",
            "--git",
            bare.to_str().unwrap(),
            "--tag",
            "0.3.0",
        ],
    );
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("`0.3.0` does not exist"), "{err}");
    assert!(
        err.contains("available tags: 0.1.0, 0.10.0, 0.2.0"),
        "{err}"
    );
    assert!(err.contains("did you mean `--tag 0.10.0`?"), "{err}");
    assert!(!err.contains("Remote branch"), "{err}");
}

#[test]
fn a_tag_naming_a_different_version_than_the_manifest_warns() {
    let env = setup();
    let (work, bare) = git_repo(
        &env,
        "gps",
        &[
            ("laplace.toml", &gps_manifest("0.1.1")),
            ("gps.stan", RBF_STAN),
        ],
    );
    git(&work, &["tag", "0.1.2"]);
    git(&work, &["push", "--quiet", "origin", "0.1.2"]);
    let project = env.dir("project");

    let out = env.run_in(
        &project,
        &[
            "add",
            "gps",
            "--git",
            bare.to_str().unwrap(),
            "--tag",
            "0.1.2",
        ],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("warning: tag 0.1.2 of `gps` contains version 0.1.1 in laplace.toml"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn doc_on_a_private_item_names_the_installed_version_and_what_to_check() {
    let env = setup();
    let dir = env.registry().join("stats").join("1.0.0");
    write(
        &dir.join("laplace.toml"),
        "name = \"stats\"\nversion = \"1.0.0\"\n",
    );
    write(
        &dir.join("stats.laplacelib"),
        "// @laplace\n// @brief Mean.\nreal mean_(vector x) {\n  return mean(x);\n}\n",
    );
    let project = env.dir("project");
    assert!(env.run_in(&project, &["add", "stats"]).status.success());

    let out = env.run_in(&project, &["doc", "stats::mean_"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("installed `stats@1.0.0` defines `mean_` without `pub`"),
        "{err}"
    );
    assert!(err.contains("laplace update stats"), "{err}");
}

// -- Phase 5: path dependencies ---------------------------------------------

/// A local `gps` package at `<root>/<dir>` exporting `rbf_cov`.
fn local_gps(env: &Env, dir: &str) -> PathBuf {
    let pkg = env.dir(dir);
    write(&pkg.join("laplace.toml"), &gps_manifest("0.1.0"));
    write(&pkg.join("gps.stan"), RBF_STAN);
    pkg
}

#[test]
fn a_path_dependency_is_locked_relative_to_the_project_and_builds() {
    let env = setup();
    local_gps(&env, "gps-lib");
    let project = env.dir("project");
    write(&project.join("model.laplace"), MODEL);

    let out = env.run_in(&project, &["add", "gps", "--path", "../gps-lib"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("added gps@0.1.0 (path+../gps-lib)"),
        "{}",
        stdout(&out)
    );

    let manifest = read(&project.join("laplace.toml"));
    assert!(manifest.contains("path = \"../gps-lib\""), "{manifest}");
    let lock = read(&project.join("laplace.lock"));
    assert!(lock.contains("source = \"path+../gps-lib\""), "{lock}");
    assert!(
        !lock.contains(&env.root.display().to_string()),
        "absolute path in lock: {lock}"
    );

    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(read(&project.join("build/model.stan")).contains("gps__rbf_cov"));

    // A path package never lands in the shared versioned cache, where it
    // could shadow a real gps@0.1.0 for other projects.
    assert!(!env.cache().join("gps").join("0.1.0").exists());
}

#[test]
fn mistakes_in_a_path_package_are_reported_in_its_own_folder() {
    // Rough edge 67: they used to point at the cached copy under
    // ~/.laplace/path-packages/, where an edit is lost on the next sync.
    let env = setup();
    let lib = env.dir("lib2");
    write(
        &lib.join("laplace.toml"),
        "name = \"lib2\"\nversion = \"0.1.0\"\n",
    );
    write(
        &lib.join("lib2.laplacelib"),
        "pub real f(real x) {\n  return x;\n}\n",
    );
    let project = env.dir("project");
    write(
        &project.join("model.laplace"),
        "library {\n  import lib2\n}\nparameters {\n  real x;\n}\nmodel {\n  x ~ normal(lib2::f(0), 1);\n}\n",
    );
    let out = env.run_in(&project, &["add", "lib2", "--path", "../lib2"]);
    assert!(out.status.success(), "{}", stderr(&out));

    let broken = "pub @template t($n: ident) {\n  parameters { real scale; }\n}\npub real f(real x) {\n  return x;\n}\n";
    write(&lib.join("lib2.laplacelib"), broken);
    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("--> ../lib2/lib2.laplacelib:2:21"), "{err}");
    assert!(!err.contains("path-packages"), "{err}");

    // `add` reads the sources too, and says the same.
    let out = env.run_in(&project, &["update", "lib2"]);
    let err = stderr(&out);
    assert!(err.contains("--> ../lib2/lib2.laplacelib:2:21"), "{err}");
    assert!(!err.contains("path-packages"), "{err}");
}

#[test]
fn edits_to_a_path_package_show_up_in_the_next_build_and_doc() {
    let env = setup();
    let pkg = local_gps(&env, "gps-lib");
    let project = env.dir("project");
    write(&project.join("model.laplace"), MODEL);
    assert!(env
        .run_in(&project, &["add", "gps", "--path", "../gps-lib"])
        .status
        .success());
    assert!(env
        .run_in(&project, &["build", "model.laplace"])
        .status
        .success());

    // Edit in place: no version bump, no tag, no `laplace update`.
    write(
        &pkg.join("gps.stan"),
        &RBF_STAN
            .replace("RBF covariance.", "Edited brief.")
            .replace(
                "gp_exp_quad_cov(x, alpha, rho)",
                "gp_exp_quad_cov(x, alpha, 2 * rho)",
            ),
    );

    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("refreshed gps@0.1.0"),
        "{}",
        stdout(&out)
    );
    assert!(read(&project.join("build/model.stan")).contains("2 * rho"));

    let out = env.run_in(&project, &["doc", "gps::rbf_cov"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("Edited brief."), "{}", stdout(&out));

    // Unchanged since the last sync: nothing to refresh.
    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(!stdout(&out).contains("refreshed"), "{}", stdout(&out));
}

#[test]
fn a_path_dependency_accepts_a_subdir() {
    let env = setup();
    let repo = env.dir("monorepo");
    write(&repo.join("README.md"), "# not the package\n");
    write(&repo.join("pkgs/gps/laplace.toml"), &gps_manifest("0.1.0"));
    write(&repo.join("pkgs/gps/gps.stan"), RBF_STAN);
    let project = env.dir("project");

    let out = env.run_in(
        &project,
        &[
            "add",
            "gps",
            "--path",
            "../monorepo",
            "--subdir",
            "pkgs/gps",
        ],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    let manifest = read(&project.join("laplace.toml"));
    assert!(manifest.contains("subdir = \"pkgs/gps\""), "{manifest}");
    assert!(read(&project.join("laplace.lock")).contains("source = \"path+../monorepo/pkgs/gps\""));
}

#[test]
fn install_warns_about_path_dependencies_and_locked_refuses_them() {
    let env = setup();
    local_gps(&env, "gps-lib");
    let project = env.dir("project");
    assert!(env
        .run_in(&project, &["add", "gps", "--path", "../gps-lib"])
        .status
        .success());

    let out = env.run_in(&project, &["install"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let err = stderr(&out);
    assert!(err.contains("warning: `gps` is a path dependency"), "{err}");
    assert!(err.contains("another machine will not have it"), "{err}");

    let out = env.run_in(&project, &["install", "--locked"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("path dependency: gps (path+../gps-lib)"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn a_path_package_can_path_depend_on_a_sibling_relative_to_itself() {
    let env = setup();
    let stats = env.dir("libs/stats");
    write(
        &stats.join("laplace.toml"),
        "name = \"stats\"\nversion = \"0.1.0\"\n",
    );
    write(
        &stats.join("stats.laplacelib"),
        "pub real twice(real x) {\n  return 2 * x;\n}\n",
    );
    let reg = env.dir("libs/reg");
    write(
        &reg.join("laplace.toml"),
        "name = \"reg\"\nversion = \"0.1.0\"\n\n[dependencies]\nstats = { path = \"../stats\" }\n",
    );
    write(
        &reg.join("reg.laplacelib"),
        "library {\n  import stats\n}\n\npub real fit(real x) {\n  return stats::twice(x);\n}\n",
    );
    let project = env.dir("project");
    write(
        &project.join("model.laplace"),
        "library {\n  import reg\n}\n\nparameters {\n  real y;\n}\nmodel {\n  target += reg::fit(y);\n}\n",
    );

    let out = env.run_in(&project, &["add", "reg", "--path", "../libs/reg"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let lock = read(&project.join("laplace.lock"));
    assert!(lock.contains("source = \"path+../libs/stats\""), "{lock}");
    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(read(&project.join("build/model.stan")).contains("stats__twice"));
}

#[test]
fn a_registry_package_may_not_declare_a_path_dependency() {
    let env = setup();
    let dir = env.registry().join("reg").join("1.0.0");
    write(
        &dir.join("laplace.toml"),
        "name = \"reg\"\nversion = \"1.0.0\"\n\n[dependencies]\nstats = { path = \"../stats\" }\n",
    );
    write(
        &dir.join("reg.laplacelib"),
        "pub real f() {\n  return 1;\n}\n",
    );
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "reg"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out)
            .contains("only the project, or another path package, may use a path dependency"),
        "{}",
        stderr(&out)
    );
}

// -- Phase 6: `laplace release` -----------------------------------------------

const GPS_LAPLACELIB: &str =
    "// @laplace\n// @brief RBF.\npub real rbf(real x) {\n  return x;\n}\n";

fn release_repo(env: &Env) -> (PathBuf, PathBuf) {
    git_repo(
        env,
        "gps",
        &[
            ("laplace.toml", "name = \"gps\"\nversion = \"0.1.0\"\n"),
            ("gps.laplacelib", GPS_LAPLACELIB),
        ],
    )
}

fn remote_tags(bare: &Path) -> String {
    git(bare, &["tag", "--list"])
}

#[test]
fn release_dry_run_changes_nothing() {
    let env = setup();
    let (work, bare) = release_repo(&env);
    let head = git(&work, &["rev-parse", "HEAD"]);

    let out = env.run_in(&work, &["release", "minor", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("releasing gps 0.1.0 -> 0.2.0 (tag `0.2.0`"),
        "{text}"
    );
    assert!(text.contains("would set version = \"0.2.0\""), "{text}");
    assert!(
        text.contains("would push tag `0.2.0` to `origin`"),
        "{text}"
    );
    assert!(text.contains("nothing was changed"), "{text}");
    // No license or authors: warned about, not refused.
    let err = stderr(&out);
    assert!(
        err.contains("warning: laplace.toml has no `license`"),
        "{err}"
    );
    assert!(
        err.contains("warning: laplace.toml has no `authors`"),
        "{err}"
    );

    assert!(read(&work.join("laplace.toml")).contains("version = \"0.1.0\""));
    assert_eq!(git(&work, &["rev-parse", "HEAD"]), head);
    assert_eq!(git(&work, &["tag", "--list"]), "");
    assert_eq!(remote_tags(&bare), "");
}

#[test]
fn release_bumps_commits_tags_and_pushes() {
    let env = setup();
    let (work, bare) = release_repo(&env);

    let out = env.run_in(&work, &["release", "patch"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("released gps 0.1.1"),
        "{}",
        stdout(&out)
    );

    assert!(read(&work.join("laplace.toml")).contains("version = \"0.1.1\""));
    assert_eq!(git(&work, &["log", "-1", "--format=%s"]), "release 0.1.1");
    assert_eq!(git(&work, &["status", "--porcelain"]), "");
    assert_eq!(remote_tags(&bare), "0.1.1");
    assert_eq!(
        git(&bare, &["rev-parse", "main"]),
        git(&work, &["rev-parse", "HEAD"])
    );
    // The tag points at the release commit.
    assert_eq!(
        git(&bare, &["rev-parse", "0.1.1^{commit}"]),
        git(&work, &["rev-parse", "HEAD"])
    );

    // And the result is installable as a git dependency at that tag.
    let project = env.dir("project");
    let out = env.run_in(
        &project,
        &[
            "add",
            "gps",
            "--git",
            bare.to_str().unwrap(),
            "--tag",
            "0.1.1",
        ],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(!stderr(&out).contains("warning"), "{}", stderr(&out));
}

const POSTERIOR_LAPLACELIB: &str = "// @laplace\n// @brief Mean over the draws.\n\
pub real draws_mean(array[] real x) {\n  return mean(x);\n}\n\n\
pub @template summary($name: ident, $x: ident) {\n  posterior quantities {\n    \
real ${name}_mean = draws_mean($x);\n  }\n}\n";

#[test]
fn release_raises_the_compiler_requirement_for_posterior_quantities() {
    let env = setup();
    let (work, _bare) = git_repo(
        &env,
        "summ",
        &[
            (
                "laplace.toml",
                "name = \"summ\"\nversion = \"0.1.0\"\nlaplace = \">=0.4\"\n",
            ),
            ("summ.laplacelib", POSTERIOR_LAPLACELIB),
        ],
    );
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("and laplace = \">=0.4, >=0.6\""),
        "{}",
        stdout(&out)
    );

    let out = env.run_in(&work, &["release", "patch"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let manifest = read(&work.join("laplace.toml"));
    assert!(manifest.contains("version = \"0.1.1\""), "{manifest}");
    assert!(
        manifest.contains("laplace = \">=0.4, >=0.6\""),
        "{manifest}"
    );
    assert_eq!(git(&work, &["status", "--porcelain"]), "");

    // Already enough: nothing more is written.
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(!stdout(&out).contains("and laplace ="), "{}", stdout(&out));
}

#[test]
fn a_first_release_of_the_current_version_cannot_raise_the_requirement() {
    let env = setup();
    let (work, _bare) = git_repo(
        &env,
        "summ",
        &[
            ("laplace.toml", "name = \"summ\"\nversion = \"0.1.0\"\n"),
            ("summ.laplacelib", POSTERIOR_LAPLACELIB),
        ],
    );
    let out = env.run_in(&work, &["release", "0.1.0"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("set `laplace = \">=0.6\"` and commit it"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn release_refuses_a_dirty_tree() {
    let env = setup();
    let (work, bare) = release_repo(&env);
    write(
        &work.join("gps.laplacelib"),
        &format!("{GPS_LAPLACELIB}\n// wip\n"),
    );

    let out = env.run_in(&work, &["release", "patch"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("uncommitted changes"),
        "{}",
        stderr(&out)
    );
    assert!(stderr(&out).contains("gps.laplacelib"), "{}", stderr(&out));
    assert_eq!(remote_tags(&bare), "");
}

#[test]
fn release_refuses_an_existing_tag_locally_or_on_the_remote() {
    let env = setup();
    let (work, bare) = release_repo(&env);
    git(&work, &["tag", "0.2.0"]);
    let out = env.run_in(&work, &["release", "0.2.0"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("tag `0.2.0` already exists locally"),
        "{}",
        stderr(&out)
    );

    // Someone else pushed 0.3.0 from another clone.
    let other = env.root.join("other");
    git(
        &env.root,
        &[
            "clone",
            "--quiet",
            bare.to_str().unwrap(),
            other.to_str().unwrap(),
        ],
    );
    git(&other, &["tag", "0.3.0"]);
    git(&other, &["push", "--quiet", "origin", "0.3.0"]);
    // `release` fetches tags first, so this is caught as a local tag after
    // the fetch; either way it is refused.
    let out = env.run_in(&work, &["release", "0.3.0"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("tag `0.3.0` already exists"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn release_refuses_a_branch_behind_its_remote() {
    let env = setup();
    let (work, bare) = release_repo(&env);
    let other = env.root.join("other");
    git(
        &env.root,
        &[
            "clone",
            "--quiet",
            bare.to_str().unwrap(),
            other.to_str().unwrap(),
        ],
    );
    write(&other.join("NOTES.md"), "newer\n");
    git(&other, &["add", "."]);
    git(&other, &["commit", "--quiet", "-m", "newer"]);
    git(&other, &["push", "--quiet", "origin", "main"]);

    let out = env.run_in(&work, &["release", "patch"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("behind"), "{}", stderr(&out));
}

#[test]
fn release_works_for_a_package_in_a_subdirectory_and_matches_a_v_prefix() {
    let env = setup();
    let (work, bare) = git_repo(
        &env,
        "mono",
        &[
            ("README.md", "# repo\n"),
            (
                "laplace/laplace.toml",
                "name = \"gps\"\nversion = \"1.0.0\"\n",
            ),
            ("laplace/gps.laplacelib", GPS_LAPLACELIB),
        ],
    );
    git(&work, &["tag", "v1.0.0"]);
    git(&work, &["push", "--quiet", "origin", "v1.0.0"]);

    // Run from the repository root: the package directory is found below it.
    let out = env.run_in(&work, &["release", "minor"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("tag `v1.1.0`: existing tags use the `v` prefix"),
        "{text}"
    );
    assert!(text.contains("laplace/laplace.toml"), "{text}");
    assert!(read(&work.join("laplace/laplace.toml")).contains("version = \"1.1.0\""));
    assert!(remote_tags(&bare).contains("v1.1.0"));
}

#[test]
fn release_refuses_a_package_that_is_not_ready() {
    let env = setup();
    let (work, bare) = git_repo(
        &env,
        "gps",
        &[
            (
                "laplace.toml",
                "name = \"gps\"\nversion = \"0.1.0\"\n\n[dependencies]\nstats = { path = \"../stats\" }\n",
            ),
            (
                "gps.laplacelib",
                "// @laplace\n// @brief Orphaned.\n\nreal helper() {\n  return 1;\n}\n",
            ),
        ],
    );
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("no `.laplacelib` item is marked `pub`"),
        "{err}"
    );
    assert!(
        err.contains("gps.laplacelib:1: this `// @laplace` block"),
        "{err}"
    );
    assert!(err.contains("`stats` is a path dependency"), "{err}");
    assert_eq!(remote_tags(&bare), "");
}

#[test]
fn release_refuses_a_malformed_license_and_accepts_complete_metadata() {
    let env = setup();
    let (work, bare) = git_repo(
        &env,
        "gps",
        &[
            (
                "laplace.toml",
                "name = \"gps\"\nversion = \"0.1.0\"\nauthors = [\"A. Person\"]\n\
                 license = \"MIT/Apache-2.0\"\n",
            ),
            ("gps.laplacelib", GPS_LAPLACELIB),
        ],
    );
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("`license = \"MIT/Apache-2.0\"` is not an SPDX license expression"),
        "{err}"
    );
    assert!(err.contains("write `MIT OR Apache-2.0`"), "{err}");
    assert_eq!(remote_tags(&bare), "");

    // Fixed: no metadata warning at all.
    std::fs::write(
        work.join("laplace.toml"),
        "name = \"gps\"\nversion = \"0.1.0\"\nauthors = [\"A. Person\"]\n\
         license = \"MIT OR Apache-2.0\"\n",
    )
    .unwrap();
    git(&work, &["commit", "-qam", "fix the license"]);
    git(&work, &["push", "-q"]);
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        !stderr(&out).contains("warning: laplace.toml"),
        "{}",
        stderr(&out)
    );
}

// -- registry phase 2: the release runs the library's tests ------------------

const GPS_TESTS: &str = "test \"one\" {\n  expect_true(1);\n}\n";

/// A fake CmdStan whose "built" test program prints `stdout`.
fn fake_cmdstan(env: &mut Env, stdout: &str) {
    let root = env.dir("fake-cmdstan");
    let model = root.join("fake-model");
    write(&model, &format!("#!/bin/sh\ncat <<'EOF'\n{stdout}\nEOF\n"));
    let mut perms = fs::metadata(&model).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
    fs::set_permissions(&model, perms).unwrap();
    write(
        &root.join("makefile"),
        "%: %.stan\n\tcp $(CURDIR)/fake-model $@\n",
    );
    env.extra_env
        .push(("CMDSTAN".into(), root.to_string_lossy().into_owned()));
}

fn tested_gps_repo(env: &Env) -> (PathBuf, PathBuf) {
    git_repo(
        env,
        "gps",
        &[
            ("laplace.toml", "name = \"gps\"\nversion = \"0.1.0\"\n"),
            ("gps.laplacelib", GPS_LAPLACELIB),
            ("tests/basic.laplacetest", GPS_TESTS),
        ],
    )
}

#[test]
fn release_refuses_when_the_tests_fail_unless_skipped() {
    let mut env = setup();
    let (work, bare) = tested_gps_repo(&env);
    fake_cmdstan(
        &mut env,
        "LAPLACE_TEST BEGIN 1\nLAPLACE_TEST FAIL 1 false\nLAPLACE_TEST END 1",
    );

    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(!out.status.success());
    assert!(
        stdout(&out).contains("release gate: laplace test"),
        "{}",
        stdout(&out)
    );
    assert!(
        stdout(&out).contains("tests/basic.laplacetest:2:3: expect_true: condition is false"),
        "{}",
        stdout(&out)
    );
    let err = stderr(&out);
    assert!(
        err.contains("not released: the tests of `gps` failed"),
        "{err}"
    );
    assert!(err.contains("--skip-tests"), "{err}");
    // The gate never writes into the package.
    assert!(!work.join("build").exists());

    let out = env.run_in(&work, &["release", "patch", "--dry-run", "--skip-tests"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("warning: --skip-tests"),
        "{}",
        stderr(&out)
    );
    assert_eq!(remote_tags(&bare), "");
}

#[test]
fn release_runs_passing_tests_and_goes_ahead() {
    let mut env = setup();
    let (work, bare) = tested_gps_repo(&env);
    fake_cmdstan(&mut env, "LAPLACE_TEST BEGIN 1\nLAPLACE_TEST END 1");
    let out = env.run_in(&work, &["release", "patch"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("test result: ok. 1 passed; 0 failed"));
    assert_eq!(remote_tags(&bare), "0.1.1");
    assert_eq!(git(&work, &["status", "--porcelain"]), "");
}

#[test]
fn release_warns_when_tests_cannot_run_or_do_not_exist() {
    let env = setup();
    let (work, _) = tested_gps_repo(&env);
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("warning: the tests of `gps` were not run: CmdStan was not found"),
        "{}",
        stderr(&out)
    );

    let env = setup();
    let (work, _) = release_repo(&env);
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("warning: `gps` has no tests/ directory"),
        "{}",
        stderr(&out)
    );
}

// -- registry phase 4: resolving from the package index -------------------------

use laplace::registry::index::{IndexEntry, IndexVersion, Registration};

/// A package repository with one commit (and tag `v<version>`) per entry of
/// `versions`, each `(version, [(dependency, range)])`. Returns the bare
/// repository's path, used as its URL, and the index records of every
/// version: commit and checksum computed exactly as the index would.
fn package_repo(
    env: &Env,
    name: &str,
    versions: &[(&str, &[(&str, &str)])],
) -> (String, Vec<IndexVersion>) {
    let bare = env.root.join(format!("{name}-pkg.git"));
    let work = env.root.join(format!("{name}-pkg"));
    git(
        &env.root,
        &[
            "init",
            "--quiet",
            "--bare",
            "-b",
            "main",
            bare.to_str().unwrap(),
        ],
    );
    git(
        &env.root,
        &["init", "--quiet", "-b", "main", work.to_str().unwrap()],
    );
    git(&work, &["remote", "add", "origin", bare.to_str().unwrap()]);
    let mut records = Vec::new();
    for (version, deps) in versions {
        let mut manifest = format!("name = \"{name}\"\nversion = \"{version}\"\n");
        let mut imports = String::new();
        if !deps.is_empty() {
            manifest.push_str("\n[dependencies]\n");
            imports.push_str("library {\n");
            for (dep, range) in *deps {
                manifest.push_str(&format!("{dep} = \"{range}\"\n"));
                imports.push_str(&format!("  import {dep}\n"));
            }
            imports.push_str("}\n");
        }
        let source = format!("{imports}pub real {name}_f(real x) {{\n  return x;\n}}\n");
        // The same files in a plain directory, for the checksum (a clone
        // that `laplace` fetches has no .git either).
        let plain = env.dir(&format!("{name}-{version}-plain"));
        for dir in [&work, &plain] {
            write(&dir.join("laplace.toml"), &manifest);
            write(&dir.join(format!("{name}.laplacelib")), &source);
        }
        git(&work, &["add", "."]);
        git(&work, &["commit", "--quiet", "-m", version]);
        git(&work, &["tag", &format!("v{version}")]);
        records.push(IndexVersion {
            version: version.parse().unwrap(),
            tag: format!("v{version}"),
            commit: git(&work, &["rev-parse", "HEAD"]),
            checksum: laplace::resolve::checksum_dir(&plain).unwrap(),
            laplace: None,
            kind: Default::default(),
            yanked: false,
            dependencies: deps
                .iter()
                .map(|(d, r)| (d.to_string(), r.to_string()))
                .collect(),
        });
    }
    git(
        &work,
        &["push", "--quiet", "--tags", "-u", "origin", "main"],
    );
    (bare.to_string_lossy().into_owned(), records)
}

fn index_entry(name: &str, repo: &str, versions: Vec<IndexVersion>) -> IndexEntry {
    let mut entry = IndexEntry::new(
        name,
        repo,
        vec!["someone".into()],
        Registration {
            issue: 1,
            date: "2027-01-15".into(),
        },
    );
    for v in versions {
        entry.add_version(v).unwrap();
    }
    entry
}

/// The index repository, as a bare repo plus a work tree to change it
/// from. `LAPLACE_INDEX` points at it for every later command.
struct TestIndex {
    work: PathBuf,
}

impl TestIndex {
    fn new(env: &mut Env, entries: &[IndexEntry]) -> TestIndex {
        let files: Vec<(String, String)> = entries
            .iter()
            .map(|e| (format!("packages/{}.toml", e.name), e.to_toml()))
            .collect();
        let refs: Vec<(&str, &str)> = files
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        let (work, bare) = git_repo(env, "index", &refs);
        env.extra_env
            .push(("LAPLACE_INDEX".into(), bare.to_string_lossy().into_owned()));
        TestIndex { work }
    }

    fn url(&self, env: &Env) -> String {
        env.extra_env
            .iter()
            .find(|(k, _)| k == "LAPLACE_INDEX")
            .unwrap()
            .1
            .clone()
    }

    fn publish(&self, entry: &IndexEntry) {
        write(
            &self.work.join(format!("packages/{}.toml", entry.name)),
            &entry.to_toml(),
        );
        git(&self.work, &["add", "."]);
        git(&self.work, &["commit", "--quiet", "-m", "update"]);
        git(&self.work, &["push", "--quiet"]);
    }
}

/// `stats` 1.0.0 and 1.1.0 (which depends on `dist ^1`), `dist` 1.0.0.
fn stats_and_dist(env: &mut Env) -> (TestIndex, IndexEntry, IndexEntry) {
    let (stats_repo, stats_versions) = package_repo(
        env,
        "stats",
        &[("1.0.0", &[]), ("1.1.0", &[("dist", "^1")])],
    );
    let (dist_repo, dist_versions) = package_repo(env, "dist", &[("1.0.0", &[])]);
    let stats = index_entry("stats", &stats_repo, stats_versions);
    let dist = index_entry("dist", &dist_repo, dist_versions);
    let index = TestIndex::new(env, &[stats.clone(), dist.clone()]);
    (index, stats, dist)
}

#[test]
fn add_resolves_from_the_index_and_locks_identity_and_location() {
    let mut env = setup();
    let (index, stats, dist) = stats_and_dist(&mut env);
    let project = env.dir("project");

    let out = env.run_in(&project, &["add", "stats"]);
    assert!(out.status.success(), "{}", all_output(&out));
    let text = stdout(&out);
    assert!(text.contains("added stats@1.1.0"), "{text}");
    assert!(
        text.contains("laplace.toml now requires `laplace = \">=0.4\"`"),
        "{text}"
    );

    let lock = read(&project.join("laplace.lock"));
    let url = index.url(&env);
    let v = stats.get(&"1.1.0".parse().unwrap()).unwrap();
    assert!(
        lock.contains(&format!(
            "name = \"stats\"\nversion = \"1.1.0\"\nchecksum = \"{}\"\nsource = \"registry+{url}\"\n\
             fetch = \"git+{}@{}\"\ndependencies = [\"dist\"]\n",
            v.checksum, stats.repo, v.commit
        )),
        "{lock}"
    );
    // The transitive dependency came from the index's metadata too.
    let d = dist.latest(false).unwrap();
    assert!(
        lock.contains(&format!("fetch = \"git+{}@{}\"", dist.repo, d.commit)),
        "{lock}"
    );

    let manifest = read(&project.join("laplace.toml"));
    assert!(manifest.contains("laplace = \">=0.4\""), "{manifest}");
    assert!(manifest.contains("stats = \"^1.1.0\""), "{manifest}");
    assert!(env.cache().join("stats/1.1.0/stats.laplacelib").is_file());

    write(
        &project.join("model.laplace"),
        "library {\n  import stats\n}\nmodel {\n  real y = stats::stats_f(1);\n}\n",
    );
    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(read(&project.join("build/model.stan")).contains("stats__stats_f(1)"));
}

#[test]
fn install_reads_only_the_lock_and_never_the_index() {
    let mut env = setup();
    stats_and_dist(&mut env);
    let project = env.dir("project");
    assert!(env.run_in(&project, &["add", "stats"]).status.success());
    let lock_before = read(&project.join("laplace.lock"));

    // A fresh machine: no cache, no index clone, and the index unreachable.
    fs::remove_dir_all(env.cache()).unwrap();
    fs::remove_dir_all(env.home.join(".laplace/index")).unwrap();
    env.extra_env.retain(|(k, _)| k != "LAPLACE_INDEX");
    env.extra_env.push((
        "LAPLACE_INDEX".into(),
        env.root.join("gone.git").to_string_lossy().into_owned(),
    ));
    let out = env.run_in(&project, &["install"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(env.cache().join("stats/1.1.0/stats.laplacelib").is_file());
    assert!(env.cache().join("dist/1.0.0/dist.laplacelib").is_file());
    assert!(!env.home.join(".laplace/index").exists());
    assert_eq!(read(&project.join("laplace.lock")), lock_before);
}

#[test]
fn yanked_versions_are_skipped_but_an_existing_pin_survives_a_yank() {
    let mut env = setup();
    let (index, mut stats, _) = stats_and_dist(&mut env);
    let project = env.dir("project");
    assert!(env.run_in(&project, &["add", "stats"]).status.success());

    // 1.1.0 is yanked after the project locked it.
    stats.get_mut(&"1.1.0".parse().unwrap()).unwrap().yanked = true;
    index.publish(&stats);
    // Re-resolving the graph keeps the pin...
    let out = env.run_in(&project, &["add", "dist"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(read(&project.join("laplace.lock")).contains("version = \"1.1.0\""));

    // ...a new project does not get it...
    let fresh = env.dir("fresh");
    let out = env.run_in(&fresh, &["add", "stats"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(
        stdout(&out).contains("added stats@1.0.0"),
        "{}",
        stdout(&out)
    );

    // ...and asking for it by version says why not.
    let other = env.dir("other");
    let out = env.run_in(&other, &["add", "stats@1.1.0"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("`stats@1.1.0` is yanked in the package index"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn a_source_that_does_not_match_the_index_checksum_is_refused_before_caching() {
    let mut env = setup();
    let (repo, mut versions) = package_repo(&env, "stats", &[("1.0.0", &[])]);
    versions[0].checksum = format!("sha256:{}", "0".repeat(64));
    TestIndex::new(&mut env, &[index_entry("stats", &repo, versions)]);
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "stats"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("`stats@1.0.0` from the package index"),
        "{err}"
    );
    assert!(
        err.contains(&format!("checksum sha256:{}", "0".repeat(64))),
        "{err}"
    );
    assert!(!env.cache().join("stats").exists());
    assert!(!project.join("laplace.lock").exists());
}

#[test]
fn unknown_names_and_offline_without_a_copy_are_clear_errors() {
    let mut env = setup();
    stats_and_dist(&mut env);
    let project = env.dir("project");

    let out = env.run_in(&project, &["add", "stats", "--offline"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("--offline: there is no local copy of the package index"),
        "{}",
        stderr(&out)
    );

    let out = env.run_in(&project, &["add", "nope"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("package `nope` is not in the package index"),
        "{}",
        stderr(&out)
    );

    // The previous command left a copy: offline works now.
    let out = env.run_in(&project, &["add", "stats", "--offline"]);
    assert!(out.status.success(), "{}", all_output(&out));
}

#[test]
fn the_compiler_gate_keeps_an_existing_upper_bound() {
    let mut env = setup();
    stats_and_dist(&mut env);
    let project = env.dir("project");
    write(
        &project.join("laplace.toml"),
        "laplace = \">=0.2, <99.0\"\n",
    );
    let out = env.run_in(&project, &["add", "stats"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(
        stdout(&out).contains("(was \">=0.2, <99.0\")"),
        "{}",
        stdout(&out)
    );
    assert!(read(&project.join("laplace.toml")).contains("laplace = \">=0.2, <99.0, >=0.4\""));
    // Already high enough: left alone.
    let out = env.run_in(&project, &["update", "stats"]);
    assert!(!stdout(&out).contains("now requires"), "{}", stdout(&out));
}

#[test]
fn a_git_dependency_does_not_need_the_index() {
    let mut env = setup();
    let (repo, _) = package_repo(&env, "solo", &[("1.0.0", &[])]);
    env.extra_env.push((
        "LAPLACE_INDEX".into(),
        env.root
            .join("unreachable.git")
            .to_string_lossy()
            .into_owned(),
    ));
    let project = env.dir("project");
    // The index is unreachable. Looking the name up for the
    // registered-name warning is best effort, so the add still works.
    let out = env.run_in(
        &project,
        &["add", "solo", "--git", &repo, "--tag", "v1.0.0"],
    );
    assert!(out.status.success(), "{}", all_output(&out));
    let clones = env.home.join(".laplace/index");
    assert!(!clones.exists() || fs::read_dir(&clones).unwrap().next().is_none());
    assert!(!read(&project.join("laplace.toml")).contains("laplace ="));
}

// -- registry phase 5: registered names vs git and path packages ---------------

/// A fork of `dist`: a different repository whose package uses the name.
fn dist_fork(env: &Env) -> String {
    let (_, bare) = git_repo(
        env,
        "dist-fork",
        &[
            ("laplace.toml", "name = \"dist\"\nversion = \"1.0.0\"\n"),
            (
                "dist.laplacelib",
                "pub real dist_f(real x) {\n  return 2 * x;\n}\n",
            ),
        ],
    );
    git(&env.root.join("dist-fork-work"), &["tag", "v1.0.0"]);
    git(
        &env.root.join("dist-fork-work"),
        &["push", "--quiet", "--tags"],
    );
    bare.to_string_lossy().into_owned()
}

#[test]
fn a_fork_with_a_registered_name_alone_is_allowed_with_a_warning() {
    let mut env = setup();
    let (_, _, dist) = stats_and_dist(&mut env);
    let fork = dist_fork(&env);
    let project = env.dir("project");
    let out = env.run_in(
        &project,
        &["add", "dist", "--git", &fork, "--tag", "v1.0.0"],
    );
    assert!(out.status.success(), "{}", all_output(&out));
    let err = stderr(&out);
    assert!(
        err.contains(&format!(
            "warning: `dist` is a registered package ({}); this git dependency comes from \
             {fork}, which is a different package that uses the same name\n  help: if you meant \
             the registered one, `laplace add dist@1.0.0`",
            dist.repo
        )),
        "{err}"
    );
}

#[test]
fn a_fork_cannot_stand_in_for_a_registered_package_something_asks_for() {
    let mut env = setup();
    let (_, _, dist) = stats_and_dist(&mut env);
    let fork = dist_fork(&env);
    let project = env.dir("project");
    assert!(env
        .run_in(
            &project,
            &["add", "dist", "--git", &fork, "--tag", "v1.0.0"]
        )
        .status
        .success());
    let lock_before = read(&project.join("laplace.lock"));

    // stats 1.1.0 depends on the registered `dist ^1`, which the fork's
    // 1.0.0 would satisfy by version alone.
    let out = env.run_in(&project, &["add", "stats"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains(&format!(
            "`dist` is a registered package ({}), but this build also takes a different package \
             with the same name from git+{fork}@v1.0.0",
            dist.repo
        )),
        "{err}"
    );
    assert!(err.contains("`stats@1.1.0` requires `^1`"), "{err}");
    assert!(
        err.contains("help: depend on the registered package"),
        "{err}"
    );
    assert_eq!(read(&project.join("laplace.lock")), lock_before);

    // Switching to the registered package, as the warning said, fixes it.
    assert!(env
        .run_in(&project, &["add", "dist@1.0.0"])
        .status
        .success());
    let out = env.run_in(&project, &["add", "stats"]);
    assert!(out.status.success(), "{}", all_output(&out));
}

#[test]
fn a_git_pin_of_the_registered_repo_is_the_registered_package() {
    let mut env = setup();
    let (_, _, dist) = stats_and_dist(&mut env);
    let project = env.dir("project");
    let out = env.run_in(
        &project,
        &[
            "add",
            "dist",
            "--git",
            &format!("{}/", dist.repo),
            "--tag",
            "v1.0.0",
        ],
    );
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(
        !stderr(&out).contains("registered package"),
        "{}",
        stderr(&out)
    );
    let out = env.run_in(&project, &["add", "stats"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(read(&project.join("laplace.lock")).contains("source = \"git+"));
}

#[test]
fn a_path_package_stands_in_for_a_registered_name_with_a_warning() {
    let mut env = setup();
    stats_and_dist(&mut env);
    let local = env.dir("dist-local");
    write(
        &local.join("laplace.toml"),
        "name = \"dist\"\nversion = \"1.0.0\"\n",
    );
    write(
        &local.join("dist.laplacelib"),
        "pub real dist_f(real x) {\n  return x;\n}\n",
    );
    let project = env.dir("project");
    assert!(env
        .run_in(&project, &["add", "dist", "--path", "../dist-local"])
        .status
        .success());
    let out = env.run_in(&project, &["add", "stats"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(
        stderr(&out).contains("the path dependency (path+../dist-local) stands in for it"),
        "{}",
        stderr(&out)
    );
}

// -- registry phase 6: CLI for consumers ----------------------------------------

#[test]
fn search_matches_names_and_descriptions_sorted_by_name() {
    let mut env = setup();
    let (index, mut stats, mut dist) = stats_and_dist(&mut env);
    stats.description = Some("Statistical helpers".into());
    stats.license = Some("MIT".into());
    dist.description = Some("Distributions built on STATISTICAL ideas".into());
    index.publish(&stats);
    index.publish(&dist);
    let project = env.dir("project");

    let out = env.run_in(&project, &["search", "statistical"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert_eq!(
        stdout(&out),
        "dist   1.0.0  Distributions built on STATISTICAL ideas\n\
         stats  1.1.0  Statistical helpers  (MIT)\n"
    );

    let out = env.run_in(&project, &["search", "nothing-like-it"]);
    assert!(out.status.success());
    assert_eq!(stdout(&out), "");
    assert!(
        stderr(&out).contains("no registered package matches"),
        "{}",
        stderr(&out)
    );
    assert!(stderr(&out).contains("--git <url>"), "{}", stderr(&out));
}

#[test]
fn info_shows_the_index_record_and_unknown_names_fail() {
    let mut env = setup();
    let (index, mut stats, _) = stats_and_dist(&mut env);
    stats.get_mut(&"1.0.0".parse().unwrap()).unwrap().yanked = true;
    index.publish(&stats);
    let project = env.dir("project");

    let out = env.run_in(&project, &["info", "stats"]);
    assert!(out.status.success(), "{}", all_output(&out));
    let text = stdout(&out);
    assert!(text.starts_with("stats\n"), "{text}");
    assert!(
        text.contains(&format!("  repository  {}\n", stats.repo)),
        "{text}"
    );
    assert!(text.contains("  owners      someone\n"), "{text}");
    assert!(
        text.contains("  registered  2027-01-15, issue #1\n"),
        "{text}"
    );
    assert!(
        text.contains("    1.1.0  tag v1.1.0\n    1.0.0  tag v1.0.0  YANKED\n"),
        "{text}"
    );

    let out = env.run_in(&project, &["info", "nope"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("`laplace search nope`"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn add_with_a_partial_version_writes_a_range_and_takes_its_newest_match() {
    let mut env = setup();
    stats_and_dist(&mut env);
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "stats@1.0"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(read(&project.join("laplace.toml")).contains("stats = \"^1.0\""));
    // ^1.0 accepts 1.1.0, the newest.
    assert!(
        stdout(&out).contains("added stats@1.1.0"),
        "{}",
        stdout(&out)
    );
}

#[test]
fn an_unregistered_name_points_at_search_and_at_git() {
    let mut env = setup();
    stats_and_dist(&mut env);
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "statz"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("package `statz` is not in the package index"),
        "{err}"
    );
    assert!(err.contains("`laplace search statz`"), "{err}");
    assert!(
        err.contains("`laplace add statz --git <url> --tag <tag>`"),
        "{err}"
    );
}

#[test]
fn version_verbose_names_the_index_and_its_local_copy() {
    let mut env = setup();
    let index = stats_and_dist(&mut env).0;
    let project = env.dir("project");
    let out = env.run_in(&project, &["version", "--verbose"]);
    let text = stdout(&out);
    let url = index.url(&env);
    assert!(
        text.contains(&format!("index:      {url} (from LAPLACE_INDEX)\n")),
        "{text}"
    );
    assert!(text.contains("index copy: "), "{text}");
    assert!(text.contains("(not downloaded yet)"), "{text}");
    assert!(env.run_in(&project, &["search"]).status.success());
    let text = stdout(&env.run_in(&project, &["version", "--verbose"]));
    assert!(!text.contains("(not downloaded yet)"), "{text}");
    assert!(
        text.contains(&env.home.join(".laplace/index").display().to_string()),
        "{text}"
    );
}

// -- registry phase 7: `laplace publish` and `laplace yank` --------------------

/// A library ready to publish: `stats` with license, authors and a test
/// covering its one public function, tagged `v<version>` and pushed.
/// Returns its work tree.
fn publishable(env: &Env, version: &str, extra_manifest: &str) -> PathBuf {
    let (work, _) = git_repo(
        env,
        "stats",
        &[
            (
                "laplace.toml",
                &format!(
                    "name = \"stats\"\nversion = \"{version}\"\nlicense = \"MIT\"\n\
                     authors = [\"A. Person\"]\ndescription = \"Stats helpers\"\n{extra_manifest}"
                ),
            ),
            (
                "stats.laplacelib",
                "pub real twice(real x) {\n  return 2 * x;\n}\n",
            ),
            (
                "tests/basic.laplacetest",
                "test \"twice\" {\n  expect_near(stats::twice(1), 2, 1e-12);\n}\n",
            ),
        ],
    );
    git(&work, &["tag", &format!("v{version}")]);
    git(
        &work,
        &["push", "--quiet", "origin", &format!("v{version}")],
    );
    work
}

/// PATH with git and, when `gh` is true, a fake `gh` that logs every
/// argument (one per line, calls separated by `--`) and answers `pr create`
/// with a URL. Returns the log's path.
fn fake_gh(env: &mut Env, gh: bool) -> PathBuf {
    let bin = env.dir("bin");
    let log = env.root.join("gh.log");
    if gh {
        let script = bin.join("gh");
        write(
            &script,
            &format!(
                "#!/bin/sh\nfor a in \"$@\"; do printf '%s\\n' \"$a\" >> {log}; done\n\
                 echo -- >> {log}\n\
                 if [ \"$1\" = pr ]; then echo https://example.com/index/pull/7; fi\n",
                log = log.display()
            ),
        );
        let mut perms = fs::metadata(&script).unwrap().permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
        fs::set_permissions(&script, perms).unwrap();
    }
    let git_dir = git(&env.root, &["--exec-path"]);
    env.extra_env
        .push(("PATH".into(), format!("{}:{git_dir}", bin.display())));
    log
}

/// An index where `stats` is registered from `repo`, with no versions yet.
fn index_with_stats(env: &mut Env, repo: &str) -> TestIndex {
    let repo = env.root.join(repo);
    let (dist_repo, dist_versions) = package_repo(env, "dist", &[("1.0.0", &[])]);
    TestIndex::new(
        env,
        &[
            index_entry("stats", &repo.to_string_lossy(), vec![]),
            index_entry("dist", &dist_repo, dist_versions),
        ],
    )
}

#[test]
fn publish_opens_a_pull_request_with_the_new_version() {
    let mut env = setup();
    let work = publishable(&env, "1.0.0", "");
    let index = index_with_stats(&mut env, "stats.git");
    let log = fake_gh(&mut env, true);

    let out = env.run_in(&work, &["publish", "--skip-tests"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(
        stdout(&out).contains(
            "opened pull request `publish stats 1.0.0`: https://example.com/index/pull/7"
        ),
        "{}",
        stdout(&out)
    );

    // The branch on the index holds exactly one new [[version]], with the
    // checksum `install` will verify.
    let commit = git(&work, &["rev-parse", "HEAD"]);
    let shown = git(
        &env.root,
        &[
            "--git-dir",
            &index.url(&env),
            "show",
            "publish-stats-1.0.0:packages/stats.toml",
        ],
    );
    let entry = laplace::registry::index::parse(Path::new("packages/stats.toml"), &shown).unwrap();
    let v = entry.get(&"1.0.0".parse().unwrap()).unwrap();
    assert_eq!(v.commit, commit);
    assert_eq!(v.tag, "v1.0.0");
    let plain = env.dir("stats-plain");
    for f in [
        "laplace.toml",
        "stats.laplacelib",
        "tests/basic.laplacetest",
    ] {
        write(&plain.join(f), &read(&work.join(f)));
    }
    assert_eq!(v.checksum, laplace::resolve::checksum_dir(&plain).unwrap());

    let calls = read(&log);
    assert!(calls.starts_with("pr\ncreate\n--repo\n"), "{calls}");
    assert!(calls.contains("--head\npublish-stats-1.0.0\n--title\npublish stats 1.0.0\n--body\nPublish `stats` 1.0.0."), "{calls}");
    assert!(calls.contains(&format!("- commit: `{commit}`")), "{calls}");
    assert!(
        calls.contains("Tests: not run locally (--skip-tests)"),
        "{calls}"
    );

    // And a consumer can now add it from that branch's index.
    git(
        &env.root,
        &[
            "--git-dir",
            &index.url(&env),
            "update-ref",
            "refs/heads/main",
            "publish-stats-1.0.0",
        ],
    );
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "stats"]);
    assert!(out.status.success(), "{}", all_output(&out));
}

#[test]
fn publish_dry_run_checks_and_prints_the_entry_without_a_pull_request() {
    let mut env = setup();
    let work = publishable(&env, "1.0.0", "\n[dependencies]\ndist = \"^1\"\n");
    index_with_stats(&mut env, "stats.git");
    let log = fake_gh(&mut env, true);
    let out = env.run_in(&work, &["publish", "--dry-run", "--skip-tests"]);
    assert!(out.status.success(), "{}", all_output(&out));
    let text = stdout(&out);
    assert!(
        text.contains("[[version]]\nversion = \"1.0.0\"\ntag = \"v1.0.0\""),
        "{text}"
    );
    assert!(text.contains("dist = \"^1\""), "{text}");
    assert!(text.contains("dry run: every check passed"), "{text}");
    assert!(!log.exists());
}

#[test]
fn publish_refuses_an_unpushed_or_missing_tag() {
    let mut env = setup();
    let (work, _) = git_repo(
        &env,
        "stats",
        &[("laplace.toml", "name = \"stats\"\nversion = \"1.0.0\"\n")],
    );
    index_with_stats(&mut env, "stats.git");
    fake_gh(&mut env, true);
    let out = env.run_in(&work, &["publish"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("no tag for stats 1.0.0"),
        "{}",
        stderr(&out)
    );
    assert!(
        stderr(&out).contains("`laplace release`"),
        "{}",
        stderr(&out)
    );

    git(&work, &["tag", "v1.0.0"]);
    let out = env.run_in(&work, &["publish"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("tag `v1.0.0` exists here but not on `origin`"),
        "{}",
        stderr(&out)
    );
    assert!(
        stderr(&out).contains("help: git push origin v1.0.0"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn publish_of_an_unregistered_name_points_at_registration() {
    let mut env = setup();
    let work = publishable(&env, "1.0.0", "");
    let (dist_repo, dist_versions) = package_repo(&env, "dist", &[("1.0.0", &[])]);
    TestIndex::new(&mut env, &[index_entry("dist", &dist_repo, dist_versions)]);
    let log = fake_gh(&mut env, true);
    let out = env.run_in(&work, &["publish"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("`stats` is not registered in the package index"),
        "{err}"
    );
    assert!(
        err.contains("registering a name is a reviewed issue"),
        "{err}"
    );
    assert!(err.contains("    license: MIT"), "{err}");
    assert!(!log.exists(), "publish never opens the issue itself");
}

#[test]
fn publish_lists_every_problem_at_once() {
    let mut env = setup();
    let (work, _) = git_repo(
        &env,
        "stats",
        &[
            (
                "laplace.toml",
                "name = \"stats\"\nversion = \"1.0.0\"\n\n[dependencies]\nnope = \"^1\"\n\
                 dist = \"^2\"\nlocal = { path = \"../x\" }\n",
            ),
            (
                "stats.laplacelib",
                "pub real twice(real x) {\n  return 2 * x;\n}\n",
            ),
        ],
    );
    git(&work, &["tag", "v1.0.0"]);
    git(&work, &["push", "--quiet", "origin", "v1.0.0"]);
    // Registered from a different repository.
    index_with_stats(&mut env, "elsewhere.git");
    fake_gh(&mut env, true);
    let out = env.run_in(&work, &["publish"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    for expected in [
        "stats 1.0.0 is not ready to publish:",
        "is not the one `stats` is registered with",
        "dependency `dist = \"^2\"`: no published version of `dist` matches it",
        "dependency `local` is a path dependency",
        "dependency `nope` is not registered",
        "has no `license`",
        "has no `authors`",
    ] {
        assert!(err.contains(expected), "missing {expected:?} in\n{err}");
    }
}

#[test]
fn publish_refuses_a_version_already_in_the_index_and_uncovered_functions() {
    let mut env = setup();
    let work = publishable(&env, "1.0.0", "");
    let index = index_with_stats(&mut env, "stats.git");
    fake_gh(&mut env, true);
    let mut stats = index_entry(
        "stats",
        &env.root.join("stats.git").to_string_lossy(),
        vec![],
    );
    let mut v = package_repo(&env, "other", &[("1.0.0", &[])]).1.remove(0);
    v.yanked = true;
    stats.add_version(v).unwrap();
    index.publish(&stats);
    let out = env.run_in(&work, &["publish", "--skip-tests"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains(
            "stats 1.0.0 is already in the index (yanked) -- a published version is never replaced"
        ),
        "{}",
        stderr(&out)
    );

    // A new version adding a public function no test calls.
    write(
        &work.join("laplace.toml"),
        &read(&work.join("laplace.toml")).replace("1.0.0", "1.1.0"),
    );
    write(
        &work.join("more.laplacelib"),
        "pub real thrice(real x) {\n  return 3 * x;\n}\n",
    );
    git(&work, &["add", "."]);
    git(&work, &["commit", "--quiet", "-m", "1.1.0"]);
    git(&work, &["tag", "v1.1.0"]);
    git(&work, &["push", "--quiet", "origin", "main", "v1.1.0"]);
    let out = env.run_in(&work, &["publish", "--skip-tests"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("not every public function is called by a test"),
        "{}",
        stderr(&out)
    );
    assert!(stderr(&out).contains("thrice"), "{}", stderr(&out));
}

#[test]
fn without_gh_publish_prints_the_entry_and_the_steps() {
    let mut env = setup();
    let work = publishable(&env, "1.0.0", "");
    let index = index_with_stats(&mut env, "stats.git");
    fake_gh(&mut env, false);
    let out = env.run_in(&work, &["publish", "--skip-tests"]);
    assert!(out.status.success(), "{}", all_output(&out));
    let text = stdout(&out);
    assert!(
        text.contains("`gh` (the GitHub CLI) is not on PATH"),
        "{text}"
    );
    assert!(
        text.contains("append this to packages/stats.toml"),
        "{text}"
    );
    assert!(text.contains("[[version]]\nversion = \"1.0.0\""), "{text}");
    assert!(text.contains("title: publish stats 1.0.0"), "{text}");
    // Nothing was pushed.
    let branches = git(
        &env.root,
        &["--git-dir", &index.url(&env), "branch", "--list"],
    );
    assert!(!branches.contains("publish-"), "{branches}");
}

#[test]
fn yank_and_undo_open_pull_requests_flipping_the_flag() {
    let mut env = setup();
    let index = stats_and_dist(&mut env).0;
    let project = env.dir("project");
    let log = fake_gh(&mut env, true);

    let out = env.run_in(&project, &["yank", "stats@1.0.0"]);
    assert!(out.status.success(), "{}", all_output(&out));
    assert!(
        stdout(&out).contains("opened pull request `yank stats 1.0.0`"),
        "{}",
        stdout(&out)
    );
    let shown = git(
        &env.root,
        &[
            "--git-dir",
            &index.url(&env),
            "show",
            "yank-stats-1.0.0:packages/stats.toml",
        ],
    );
    let entry = laplace::registry::index::parse(Path::new("packages/stats.toml"), &shown).unwrap();
    assert!(entry.get(&"1.0.0".parse().unwrap()).unwrap().yanked);
    assert!(!entry.get(&"1.1.0".parse().unwrap()).unwrap().yanked);
    assert!(read(&log).contains("Projects whose lock already pins it keep it"));

    let out = env.run_in(&project, &["yank", "--undo", "stats@1.0.0"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("stats 1.0.0 is not yanked"),
        "{}",
        stderr(&out)
    );
    let out = env.run_in(&project, &["yank", "stats@9.0.0"]);
    assert!(
        stderr(&out).contains("stats 9.0.0 is not in the package index"),
        "{}",
        stderr(&out)
    );
    let out = env.run_in(&project, &["yank", "stats"]);
    assert!(
        stderr(&out).contains("name the exact version"),
        "{}",
        stderr(&out)
    );
}

// -- registry phase 8: `laplace registry check` and `new-entry` --------------

/// The index's own list files, committed and pushed.
fn add_policy_files(index: &TestIndex) {
    write(&index.work.join("spdx-ids.txt"), "MIT\nApache-2.0\n");
    write(&index.work.join("reserved-names.txt"), "laplace\nstan\n");
    git(&index.work, &["add", "."]);
    git(&index.work, &["commit", "--quiet", "-m", "policy files"]);
    git(&index.work, &["push", "--quiet"]);
}

#[test]
fn registry_check_runs_every_check_on_a_published_version() {
    let mut env = setup();
    let work = publishable(&env, "1.0.0", "");
    let index = index_with_stats(&mut env, "stats.git");
    add_policy_files(&index);
    fake_gh(&mut env, true);
    let out = env.run_in(&work, &["publish", "--skip-tests"]);
    assert!(out.status.success(), "{}", all_output(&out));
    git(&index.work, &["fetch", "--quiet", "origin"]);

    let report = env.root.join("report.md");
    let args = [
        "registry",
        "check",
        "--base",
        "main",
        "--head",
        "origin/publish-stats-1.0.0",
        "--report",
        report.to_str().unwrap(),
    ];
    // By an owner. Everything passes but the tests, which need CmdStan
    // (index CI installs it).
    let mut owner = args.to_vec();
    owner.extend(["--actor", "someone"]);
    let out = env.run_in(&index.work, &owner);
    assert_eq!(out.status.code(), Some(1), "{}", all_output(&out));
    let text = read(&report);
    assert!(
        text.starts_with("### laplace registry check: version of `stats`\n\n**rejected**\n"),
        "{text}"
    );
    for passed in [
        "- ✓ `someone` is an owner of `stats`",
        "- ✓ tag `v1.0.0` points at",
        "- ✓ checksum matches",
        "- ✓ the package's laplace.toml agrees with the index",
        "- ✓ license `MIT` is accepted",
    ] {
        assert!(text.contains(passed), "missing {passed:?} in\n{text}");
    }
    let problems: Vec<&str> = text.lines().filter(|l| l.starts_with("- ✗")).collect();
    assert_eq!(problems.len(), 1, "{text}");
    assert!(problems[0].contains("CmdStan"), "{text}");

    // By someone else.
    let mut other = args.to_vec();
    other.extend(["--actor", "mallory"]);
    let out = env.run_in(&index.work, &other);
    assert_eq!(out.status.code(), Some(1));
    assert!(read(&report).contains("`mallory` is not an owner of `stats`"));
}

#[test]
fn registry_check_sends_policy_changes_to_a_maintainer() {
    let mut env = setup();
    let index = index_with_stats(&mut env, "stats.git");
    add_policy_files(&index);
    git(&index.work, &["checkout", "--quiet", "-b", "policy"]);
    write(
        &index.work.join("reserved-names.txt"),
        "laplace\nstan\nnumpy\n",
    );
    git(&index.work, &["commit", "--quiet", "-am", "reserve numpy"]);
    let out = env.run_in(
        &index.work,
        &[
            "registry", "check", "--base", "main", "--head", "policy", "--actor", "anyone",
        ],
    );
    assert_eq!(out.status.code(), Some(3), "{}", all_output(&out));
    assert!(
        stdout(&out).contains("**passed; requires maintainer approval**"),
        "{}",
        stdout(&out)
    );

    // Deleting a package is never allowed.
    git(
        &index.work,
        &["checkout", "--quiet", "-b", "delete", "main"],
    );
    git(&index.work, &["rm", "--quiet", "packages/dist.toml"]);
    git(&index.work, &["commit", "--quiet", "-m", "delete"]);
    let out = env.run_in(
        &index.work,
        &[
            "registry", "check", "--base", "main", "--head", "delete", "--actor", "someone",
        ],
    );
    assert_eq!(out.status.code(), Some(1));
    assert!(
        stdout(&out).contains("deletes `packages/dist.toml`"),
        "{}",
        stdout(&out)
    );
}

#[test]
fn registry_new_entry_writes_what_check_accepts_as_canonical() {
    let mut env = setup();
    let index = index_with_stats(&mut env, "stats.git");
    add_policy_files(&index);
    let out = env.run_in(
        &index.work,
        &[
            "registry",
            "new-entry",
            "--name",
            "gaussian",
            "--repo",
            "https://github.com/someone/gaussian",
            "--owner",
            "someone",
            "--issue",
            "4",
            "--date",
            "2027-02-01",
            "--license",
            "MIT",
            "--author",
            "A. Person",
            "--description",
            "Gaussian helpers",
        ],
    );
    assert!(out.status.success(), "{}", all_output(&out));
    let text = read(&index.work.join("packages/gaussian.toml"));
    let entry =
        laplace::registry::index::parse(Path::new("packages/gaussian.toml"), &text).unwrap();
    assert_eq!(entry.to_toml(), text);
    assert_eq!(entry.owners, ["someone"]);

    let out = env.run_in(
        &index.work,
        &[
            "registry",
            "new-entry",
            "--name",
            "stan",
            "--repo",
            "https://x/y",
            "--owner",
            "a",
            "--issue",
            "5",
            "--date",
            "2027-02-01",
        ],
    );
    assert!(!out.status.success());
    assert!(stderr(&out).contains("reserved"), "{}", stderr(&out));
}

// -- Phase 7: `laplace self-update` -------------------------------------------

/// A tiny HTTP/1.1 server on 127.0.0.1 serving fixed bodies by path, so
/// `self-update` is tested without the network. `routes` receives the
/// server's own base URL, since release metadata links back to it. Lives
/// until the test process exits.
fn fake_server(routes: impl FnOnce(&str) -> Vec<(String, Vec<u8>)>) -> String {
    use std::io::{BufRead, BufReader, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let routes = routes(&base);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request_line = String::new();
            if reader.read_line(&mut request_line).is_err() {
                continue;
            }
            // Drain the request headers.
            let mut line = String::new();
            while reader.read_line(&mut line).is_ok() && !line.trim().is_empty() {
                line.clear();
            }
            let path = request_line.split_whitespace().nth(1).unwrap_or("/");
            let (status, body): (&str, &[u8]) = match routes.iter().find(|(p, _)| p == path) {
                Some((_, body)) => ("200 OK", body),
                None => ("404 Not Found", b""),
            };
            let head = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(body);
        }
    });
    base
}

fn running_target(env: &Env) -> String {
    let out = env.run_in(&env.root, &["version", "--verbose"]);
    stdout(&out)
        .lines()
        .find_map(|l| l.strip_prefix("target:"))
        .expect("version --verbose prints the target")
        .trim()
        .to_string()
}

/// Serve a release `tag` (latest, and by tag) whose archive holds a fake
/// `laplace` script printing `laplace <version>`. With `corrupt_checksum`
/// the published `.sha256` is wrong. Returns the base URL.
fn serve_release(env: &Env, tag: &str, corrupt_checksum: bool) -> String {
    use sha2::Digest;
    let target = running_target(env);
    let version = tag.trim_start_matches('v');
    let staging = env.dir(&format!("staging-{tag}"));
    let inner = format!("laplace-{target}");
    let script = staging.join(&inner).join("laplace");
    write(&script, &format!("#!/bin/sh\necho \"laplace {version}\"\n"));
    let mut perms = fs::metadata(&script).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
    fs::set_permissions(&script, perms).unwrap();

    let archive_name = format!("laplace-{target}.tar.gz");
    let archive = staging.join(&archive_name);
    let out = Command::new("tar")
        .arg("-czf")
        .arg(&archive)
        .arg("-C")
        .arg(&staging)
        .arg(&inner)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = fs::read(&archive).unwrap();
    let checksum = if corrupt_checksum {
        "0".repeat(64)
    } else {
        format!("{:x}", sha2::Sha256::digest(&bytes))
    };

    fake_server(|base| {
        let metadata = format!(
            r#"{{"tag_name":"{tag}","body":"- faster builds\n- new `laplace release`","assets":[
                {{"name":"{archive_name}","browser_download_url":"{base}/dl/{archive_name}"}},
                {{"name":"{archive_name}.sha256","browser_download_url":"{base}/dl/{archive_name}.sha256"}},
                {{"name":"laplace-other-target.tar.gz","browser_download_url":"{base}/dl/nope"}}
            ]}}"#
        );
        vec![
            (
                "/releases/latest".to_string(),
                metadata.clone().into_bytes(),
            ),
            (format!("/releases/tags/{tag}"), metadata.into_bytes()),
            (format!("/dl/{archive_name}"), bytes),
            (
                format!("/dl/{archive_name}.sha256"),
                format!("{checksum}  {archive_name}\n").into_bytes(),
            ),
        ]
    })
}

/// A scratch "installed laplace" to be replaced, outside any package
/// manager or cargo directory.
fn scratch_exe(env: &Env) -> PathBuf {
    let exe = env.dir("bin").join("laplace");
    write(&exe, "#!/bin/sh\necho \"laplace 0.0.0-old\"\n");
    exe
}

fn self_update_env(env: &mut Env, base: &str, exe: &Path) {
    env.extra_env
        .push(("LAPLACE_RELEASES_URL".to_string(), base.to_string()));
    env.extra_env.push((
        "LAPLACE_SELF_UPDATE_EXE".to_string(),
        exe.display().to_string(),
    ));
}

#[test]
fn self_update_reports_up_to_date_against_an_older_release() {
    let mut env = setup();
    let base = serve_release(&env, "v0.0.1", false);
    let exe = scratch_exe(&env);
    self_update_env(&mut env, &base, &exe);

    for args in [&["self-update", "--check"][..], &["self-update"][..]] {
        let out = env.run_in(&env.root, args);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {}", stderr(&out));
        assert!(stdout(&out).contains("is up to date"), "{}", stdout(&out));
    }
    assert!(read(&exe).contains("0.0.0-old"));
}

#[test]
fn self_update_check_exits_10_and_shows_what_changed() {
    let mut env = setup();
    let base = serve_release(&env, "v99.0.0", false);
    let exe = scratch_exe(&env);
    self_update_env(&mut env, &base, &exe);

    let out = env.run_in(&env.root, &["self-update", "--check"]);
    assert_eq!(out.status.code(), Some(10), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("-> 99.0.0"), "{text}");
    assert!(text.contains("faster builds"), "{text}");
    assert!(read(&exe).contains("0.0.0-old"), "--check must not install");
}

#[test]
fn self_update_replaces_a_standalone_binary() {
    let mut env = setup();
    let base = serve_release(&env, "v99.0.0", false);
    let exe = scratch_exe(&env);
    self_update_env(&mut env, &base, &exe);

    let out = env.run_in(&env.root, &["self-update"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("to laplace 99.0.0"),
        "{}",
        stdout(&out)
    );
    assert!(read(&exe).contains("laplace 99.0.0"));
    // Nothing staged is left behind beside it.
    let leftovers: Vec<_> = fs::read_dir(exe.parent().unwrap())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name() != "laplace")
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
fn self_update_with_an_explicit_version_fetches_that_tag() {
    let mut env = setup();
    let base = serve_release(&env, "v0.0.1", false);
    let exe = scratch_exe(&env);
    self_update_env(&mut env, &base, &exe);

    // A downgrade is allowed when asked for explicitly.
    let out = env.run_in(&env.root, &["self-update", "--version", "0.0.1"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(read(&exe).contains("laplace 0.0.1"));
}

#[test]
fn self_update_aborts_on_a_checksum_mismatch_leaving_the_binary_alone() {
    let mut env = setup();
    let base = serve_release(&env, "v99.0.0", true);
    let exe = scratch_exe(&env);
    let before = read(&exe);
    self_update_env(&mut env, &base, &exe);

    let out = env.run_in(&env.root, &["self-update"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("checksum mismatch"),
        "{}",
        stderr(&out)
    );
    assert!(
        stderr(&out).contains("nothing was changed"),
        "{}",
        stderr(&out)
    );
    assert_eq!(read(&exe), before);
    assert_eq!(fs::read_dir(exe.parent().unwrap()).unwrap().count(), 1);
}

#[test]
fn self_update_refuses_to_overwrite_a_package_managed_binary() {
    let mut env = setup();
    let base = serve_release(&env, "v99.0.0", false);
    // Never written to: the classification alone must stop it.
    let exe = PathBuf::from("/usr/bin/laplace-test-never-written");
    self_update_env(&mut env, &base, &exe);

    let out = env.run_in(&env.root, &["self-update"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("which owns that file"), "{err}");
    assert!(!exe.exists());
}

#[test]
fn self_update_under_cargo_bin_prints_the_cargo_command() {
    let mut env = setup();
    let base = serve_release(&env, "v99.0.0", false);
    let cargo_home = env.dir("cargo-home");
    let exe = cargo_home.join("bin").join("laplace");
    write(&exe, "old");
    self_update_env(&mut env, &base, &exe);
    env.extra_env
        .push(("CARGO_HOME".to_string(), cargo_home.display().to_string()));

    let out = env.run_in(&env.root, &["self-update"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("cargo install --locked --force --git"),
        "{}",
        stdout(&out)
    );
    assert_eq!(read(&exe), "old");
}

// -- Sampler Phase 4: kernel packages ------------------------------------------------

const KERNEL_MANIFEST: &str =
    "name = \"langevin\"\nversion = \"0.1.0\"\nkind = \"kernels\"\nlaplace = \">=0.3\"\n";
const MALA_KERNEL: &str = "kernel mala {\n  tuning { real<lower=0> eps = 0.5; }\n  step {\n    \
     propose(q + eps * std_normal_rng(dim), 0);\n  }\n}\n";

fn kernel_package(env: &Env, dir: &str, manifest: &str) -> PathBuf {
    let pkg = env.dir(dir);
    write(&pkg.join("laplace.toml"), manifest);
    write(&pkg.join("kernels").join("mala.lapis"), MALA_KERNEL);
    pkg
}

fn lock_entry<'a>(lock: &'a str, name: &str) -> &'a str {
    let start = lock
        .find(&format!("name = \"{name}\""))
        .unwrap_or_else(|| panic!("no `{name}` in\n{lock}"));
    let end = lock[start..]
        .find("[[package]]")
        .map_or(lock.len(), |e| start + e);
    &lock[start..end]
}

/// 4.1: a kernel package installs from a path and from git, and its lock
/// entry carries a checksum (and `kind`).
#[test]
fn a_kernel_package_installs_from_a_path_and_from_git() {
    let env = setup();
    kernel_package(&env, "langevin", KERNEL_MANIFEST);
    let project = env.dir("project");

    let out = env.run_in(&project, &["add", "langevin", "--path", "../langevin"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let lock = read(&project.join("laplace.lock"));
    let entry = lock_entry(&lock, "langevin");
    assert!(entry.contains("kind = \"kernels\""), "{entry}");
    assert!(entry.contains("checksum = \"sha256:"), "{entry}");
    assert!(entry.contains("source = \"path+../langevin\""), "{entry}");
    assert!(
        read(&project.join("laplace.toml")).contains("path = \"../langevin\""),
        "laplace.toml records the dependency as for any package"
    );
    let synced = fs::read_dir(env.home.join(".laplace/path-packages/langevin"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    assert_eq!(read(&synced.join("kernels/mala.lapis")), MALA_KERNEL);

    // From git, tagged.
    let (work, bare) = git_repo(
        &env,
        "langevin-git",
        &[
            ("laplace.toml", KERNEL_MANIFEST),
            ("kernels/mala.lapis", MALA_KERNEL),
        ],
    );
    git(&work, &["tag", "0.1.0"]);
    git(&work, &["push", "--quiet", "origin", "--tags"]);
    let git_project = env.dir("git-project");
    let out = env.run_in(
        &git_project,
        &[
            "add",
            "langevin",
            "--git",
            bare.to_str().unwrap(),
            "--tag",
            "0.1.0",
        ],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    let lock = read(&git_project.join("laplace.lock"));
    let entry = lock_entry(&lock, "langevin");
    assert!(entry.contains("kind = \"kernels\""), "{entry}");
    assert!(entry.contains("checksum = \"sha256:"), "{entry}");
    assert!(entry.contains("source = \"git+"), "{entry}");
    let cached = env.cache().join("langevin").join("0.1.0");
    assert_eq!(read(&cached.join("kernels/mala.lapis")), MALA_KERNEL);

    // `install` restores it from the lock alone, verifying the checksum.
    fs::remove_dir_all(&cached).unwrap();
    let out = env.run_in(&git_project, &["install"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(read(&cached.join("kernels/mala.lapis")), MALA_KERNEL);
    // ...and `update` leaves an unchanged lock byte for byte.
    let out = env.run_in(&git_project, &["update", "langevin"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(read(&git_project.join("laplace.lock")), lock);
}

#[test]
fn a_model_cannot_import_a_kernel_package() {
    let env = setup();
    kernel_package(&env, "langevin", KERNEL_MANIFEST);
    let project = env.dir("project");
    assert!(env
        .run_in(&project, &["add", "langevin", "--path", "../langevin"])
        .status
        .success());
    write(
        &project.join("model.laplace"),
        "library {\n  import langevin\n}\nparameters { real x; }\nmodel { x ~ normal(0, 1); }\n",
    );
    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("`langevin` is a kernel package"), "{err}");
    assert!(err.contains(".lapsampler"), "{err}");

    // A model that does not import it builds exactly as without it.
    write(
        &project.join("plain.laplace"),
        "parameters { real x; }\nmodel { x ~ normal(0, 1); }\n",
    );
    let out = env.run_in(&project, &["build", "plain.laplace", "-o", "plain.stan"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(
        read(&project.join("plain.stan")),
        "parameters { real x; }\nmodel { x ~ normal(0, 1); }\n"
    );
}

/// The old-compiler safeguard: without `laplace = ">=0.3"`, a compiler that
/// predates kernel packages would install one as an empty function library.
#[test]
fn a_kernel_package_must_require_a_kernel_aware_compiler() {
    let env = setup();
    kernel_package(
        &env,
        "langevin",
        "name = \"langevin\"\nversion = \"0.1.0\"\nkind = \"kernels\"\n",
    );
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "langevin", "--path", "../langevin"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("must require laplace 0.3.0 or newer"), "{err}");
    assert!(err.contains("laplace = \">=0.3\""), "{err}");
    assert!(!project.join("laplace.lock").exists());
}

#[test]
fn a_kernel_package_with_function_sources_or_no_kernels_is_refused() {
    let env = setup();
    let pkg = kernel_package(&env, "langevin", KERNEL_MANIFEST);
    write(&pkg.join("helpers.stan"), "real f() { return 1; }\n");
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "langevin", "--path", "../langevin"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("has function sources"),
        "{}",
        stderr(&out)
    );

    fs::remove_file(pkg.join("helpers.stan")).unwrap();
    fs::remove_dir_all(pkg.join("kernels")).unwrap();
    let out = env.run_in(&project, &["add", "langevin", "--path", "../langevin"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("no kernels/*.lapis"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn a_function_library_cannot_depend_on_a_kernel_package() {
    let env = setup();
    kernel_package(&env, "langevin", KERNEL_MANIFEST);
    let lib = env.dir("fns");
    write(
        &lib.join("laplace.toml"),
        "name = \"fns\"\nversion = \"1.0.0\"\n\n[dependencies]\nlangevin = { path = \"../langevin\" }\n",
    );
    write(
        &lib.join("fns.laplacelib"),
        "pub real one() { return 1; }\n",
    );
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "fns", "--path", "../fns"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains(
            "`fns` is a function library and depends on `langevin`, which is a kernel package"
        ),
        "{err}"
    );
}

// -- Sampler Phase 5.3: the release gate for kernel packages ------------------------

/// A kernel package in a git repo with an upstream, plus a fake
/// `laplace-sample` that logs its arguments and exits with `code`, on a
/// PATH that still has git.
fn kernel_release_env(code: Option<i32>) -> (Env, PathBuf, PathBuf) {
    let mut env = setup();
    let (work, _bare) = git_repo(
        &env,
        "langevin",
        &[
            ("laplace.toml", KERNEL_MANIFEST),
            ("kernels/mala.lapis", MALA_KERNEL),
            (
                "kernels/barker.lapis",
                &MALA_KERNEL.replace("mala", "barker"),
            ),
        ],
    );
    let bin = env.dir("bin");
    let log = env.root.join("sampler-calls.log");
    if let Some(code) = code {
        let script = bin.join("laplace-sample");
        write(
            &script,
            &format!(
                "#!/bin/sh\nif [ \"$1\" = --version ]; then echo \"laplace-sample {}\"; exit 0; fi\n\
                 echo \"$*\" >> {}\nexit {code}\n",
                env!("CARGO_PKG_VERSION"),
                log.display()
            ),
        );
        let mut perms = fs::metadata(&script).unwrap().permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
        fs::set_permissions(&script, perms).unwrap();
    }
    let git_dir = Path::new(&git(&env.root, &["--exec-path"])).to_path_buf();
    let path = format!("{}:/usr/bin:/bin:{}", bin.display(), git_dir.display());
    env.extra_env.push(("PATH".into(), path));
    (env, work, log)
}

#[test]
fn releasing_a_kernel_package_runs_every_kernel_through_the_must_pass_tier() {
    let (env, work, log) = kernel_release_env(Some(0));
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let calls = read(&log);
    let lines: Vec<&str> = calls.lines().collect();
    assert_eq!(lines.len(), 2, "{calls}");
    assert!(
        lines[0].starts_with("sampler test ")
            && lines[0].ends_with("kernels/barker.lapis --tier must-pass"),
        "{calls}"
    );
    assert!(
        lines[1].ends_with("kernels/mala.lapis --tier must-pass"),
        "{calls}"
    );
    assert!(
        stdout(&out).contains("releasing langevin 0.1.0 -> 0.1.1"),
        "{}",
        stdout(&out)
    );
}

#[test]
fn a_kernel_failing_the_must_pass_tier_blocks_the_release() {
    let (env, work, _log) = kernel_release_env(Some(1));
    let head = git(&work, &["rev-parse", "HEAD"]);
    let out = env.run_in(&work, &["release", "patch"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("not released:"), "{err}");
    assert!(err.contains("--skip-sampler-tests"), "{err}");
    assert_eq!(
        git(&work, &["rev-parse", "HEAD"]),
        head,
        "nothing committed"
    );
    assert_eq!(git(&work, &["tag", "--list"]), "", "nothing tagged");

    // --skip-sampler-tests releases without the gate, and says so.
    let out = env.run_in(
        &work,
        &["release", "patch", "--dry-run", "--skip-sampler-tests"],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("released without the must-pass sampler tests"),
        "{}",
        stderr(&out)
    );
}

/// Extensions C4 (Q39): a package with a passing and a failing population
/// kernel. The gate runs each through `laplace sampler test <kernel>`,
/// which runs a population kernel through its `tests/<kernel>.lapsampler`
/// (tested end to end in laplace-sample's `population_suite`); here the
/// fake binary fails only the broken one, and only it is named.
#[test]
fn a_package_with_a_passing_and_a_failing_population_kernel_is_not_released() {
    let mut env = setup();
    let pop = "kernel NAME uses population {\n  step {\n    \
               propose(col(others, 1), 0);\n  }\n}\n";
    let sampler = |k: &str| {
        format!(
            "sampler {k}_test {{\n  kernel {{ rest : ../kernels/{k}.lapis }}\n  \
             population {{ size = 8; }}\n}}\n"
        )
    };
    let (work, _bare) = git_repo(
        &env,
        "ensembles",
        &[
            (
                "laplace.toml",
                &KERNEL_MANIFEST.replace("langevin", "ensembles"),
            ),
            ("kernels/good.lapis", &pop.replace("NAME", "good")),
            ("kernels/broken.lapis", &pop.replace("NAME", "broken")),
            ("tests/good.lapsampler", &sampler("good")),
            ("tests/broken.lapsampler", &sampler("broken")),
        ],
    );
    let bin = env.dir("bin");
    let log = env.root.join("sampler-calls.log");
    let script = bin.join("laplace-sample");
    write(
        &script,
        &format!(
            "#!/bin/sh\nif [ \"$1\" = --version ]; then echo \"laplace-sample {}\"; exit 0; fi\n\
             echo \"$*\" >> {}\ncase \"$*\" in *broken*) exit 1;; esac\nexit 0\n",
            env!("CARGO_PKG_VERSION"),
            log.display()
        ),
    );
    let mut perms = fs::metadata(&script).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
    fs::set_permissions(&script, perms).unwrap();
    let git_dir = Path::new(&git(&env.root, &["--exec-path"])).to_path_buf();
    let path = format!("{}:/usr/bin:/bin:{}", bin.display(), git_dir.display());
    env.extra_env.push(("PATH".into(), path));

    let head = git(&work, &["rev-parse", "HEAD"]);
    let out = env.run_in(&work, &["release", "patch"]);
    assert!(!out.status.success());
    // Both kernels ran through the must-pass tier, by their kernel files.
    let calls = read(&log);
    assert!(
        calls.contains("kernels/broken.lapis --tier must-pass"),
        "{calls}"
    );
    assert!(
        calls.contains("kernels/good.lapis --tier must-pass"),
        "{calls}"
    );
    let err = stderr(&out);
    assert!(err.contains("not released:"), "{err}");
    assert!(
        err.contains("broken.lapis") && !err.contains("good.lapis"),
        "{err}"
    );
    assert!(err.contains("tests/NAME.lapsampler"), "{err}");
    assert_eq!(
        git(&work, &["rev-parse", "HEAD"]),
        head,
        "nothing committed"
    );
    assert_eq!(git(&work, &["tag", "--list"]), "", "nothing tagged");
}

#[test]
fn releasing_a_kernel_package_without_laplace_sample_explains() {
    let (env, work, log) = kernel_release_env(None);
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("needs the `laplace-sample` binary on PATH"),
        "{err}"
    );
    assert!(!log.exists());
}

#[test]
fn a_function_library_release_runs_no_sampler_tests() {
    let mut env = setup();
    let bin = env.dir("bin");
    let path = format!("{}:/usr/bin:/bin", bin.display());
    env.extra_env.push(("PATH".into(), path));
    let (work, _bare) = release_repo(&env);
    let out = env.run_in(&work, &["release", "minor", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(!stdout(&out).contains("release gate"));
}

// -- JAX step 7: model packages -----------------------------------------------------

const MODEL_MANIFEST: &str =
    "name = \"gp\"\nversion = \"0.1.0\"\nkind = \"models\"\nlaplace = \">=0.5\"\n";
const MODEL_FILE: &str = "functions {\n  pub real normal_model(vector y, real mu) {\n    \
     return normal_lpdf(y | mu, 1);\n  }\n}\n";

fn model_package(env: &Env, dir: &str, manifest: &str) -> PathBuf {
    let pkg = env.dir(dir);
    write(&pkg.join("laplace.toml"), manifest);
    write(&pkg.join("models").join("normal.lapis"), MODEL_FILE);
    pkg
}

/// 0.7: a model package is Lapis (`.lapis`, `pub`), which a 0.6 compiler
/// cannot read, so its release excludes those; and it must export
/// something.
#[test]
fn release_of_a_lapis_package_requires_0_7_and_a_pub_function() {
    // A laplace-sample that passes the package's tests: only the release
    // logic is under test here.
    let (env, work, _log) = sampler_package_env("gp", &model_files(), 0);
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains(
            "and laplace = \">=0.5, >=0.7\" in laplace.toml (it needs laplace >=0.7 for its \
             .lapis files"
        ),
        "{}",
        stdout(&out)
    );

    let (work, _bare) = git_repo(
        &env,
        "gp2",
        &[
            ("laplace.toml", &MODEL_MANIFEST.replace("\"gp\"", "\"gp2\"")),
            (
                "models/normal.lapis",
                &MODEL_FILE.replace("pub real", "real"),
            ),
        ],
    );
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("no function in models/ is marked `pub`"),
        "{}",
        stderr(&out)
    );
}

/// S2 (0.7): a model package may depend on model and kernel packages
/// (its `.lapis` files import them), never on a Stan function library.
#[test]
fn a_model_package_depends_on_model_packages_only() {
    let env = setup();
    model_package(&env, "core", &MODEL_MANIFEST.replace("\"gp\"", "\"core\""));
    model_package(
        &env,
        "gp",
        &format!("{MODEL_MANIFEST}\n[dependencies]\ncore = {{ path = \"../core\" }}\n"),
    );
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "gp", "--path", "../gp"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let lock = read(&project.join("laplace.lock"));
    assert!(
        lock_entry(&lock, "gp").contains("dependencies = [\"core\"]"),
        "{lock}"
    );
    assert!(
        lock_entry(&lock, "core").contains("kind = \"models\""),
        "{lock}"
    );

    let lib = env.dir("stats");
    write(
        &lib.join("laplace.toml"),
        "name = \"stats\"\nversion = \"1.0.0\"\n",
    );
    write(
        &lib.join("stats.laplacelib"),
        "pub real twice(real x) {\n  return 2 * x;\n}\n",
    );
    model_package(
        &env,
        "gp2",
        &format!(
            "{}\n[dependencies]\nstats = {{ path = \"../stats\" }}\n",
            MODEL_MANIFEST.replace("\"gp\"", "\"gp2\"")
        ),
    );
    let out = env.run_in(&project, &["add", "gp2", "--path", "../gp2"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains(
            "`gp2` is a model package and depends on `stats`, which is a function library"
        ),
        "{}",
        stderr(&out)
    );
}

#[test]
fn a_model_package_installs_and_stays_out_of_stan_code() {
    let env = setup();
    let pkg = model_package(&env, "gp", MODEL_MANIFEST);
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "gp", "--path", "../gp"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let lock = read(&project.join("laplace.lock"));
    let entry = lock_entry(&lock, "gp");
    assert!(entry.contains("kind = \"models\""), "{entry}");
    assert!(entry.contains("checksum = \"sha256:"), "{entry}");

    // A Stan model cannot import it...
    write(
        &project.join("model.laplace"),
        "library {\n  import gp\n}\nparameters { real x; }\nmodel { x ~ normal(0, 1); }\n",
    );
    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("`gp` is a model package"), "{err}");
    assert!(err.contains("log_density = gp::<function>(...)"), "{err}");

    // ...nor can a function library depend on it.
    let lib = env.dir("fns");
    write(
        &lib.join("laplace.toml"),
        "name = \"fns\"\nversion = \"1.0.0\"\n\n[dependencies]\ngp = { path = \"../gp\" }\n",
    );
    write(
        &lib.join("fns.laplacelib"),
        "pub real one() { return 1; }\n",
    );
    let other = env.dir("other");
    let out = env.run_in(&other, &["add", "fns", "--path", "../fns"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out)
            .contains("`fns` is a function library and depends on `gp`, which is a model package"),
        "{}",
        stderr(&out)
    );

    // A kernel in a model package's place is refused when it is copied.
    write(&pkg.join("kernels").join("mala.lapis"), MALA_KERNEL);
    let out = env.run_in(&project, &["install"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("is a model package but has kernels/*.lapis files"),
        "{}",
        stderr(&out)
    );
}

/// Compilers 0.3 and 0.4 know `kind` but not `models`; those before it
/// ignore `kind`. `laplace = ">=0.5"` stops both at the compiler gate.
#[test]
fn a_model_package_must_require_a_model_aware_compiler() {
    let env = setup();
    model_package(
        &env,
        "gp",
        &MODEL_MANIFEST.replace("laplace = \">=0.5\"", "laplace = \">=0.3\""),
    );
    let project = env.dir("project");
    let out = env.run_in(&project, &["add", "gp", "--path", "../gp"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("must require laplace 0.5.0 or newer"), "{err}");
    assert!(err.contains("laplace = \">=0.5\""), "{err}");
}

/// A package in a git repo with an upstream, plus a fake `laplace-sample`
/// that logs its arguments and exits with `code`, on a PATH with git.
fn sampler_package_env(name: &str, files: &[(&str, &str)], code: i32) -> (Env, PathBuf, PathBuf) {
    let mut env = setup();
    let (work, _bare) = git_repo(&env, name, files);
    let bin = env.dir("bin");
    let log = env.root.join("sampler-calls.log");
    let script = bin.join("laplace-sample");
    write(
        &script,
        &format!(
            "#!/bin/sh\nif [ \"$1\" = --version ]; then echo \"laplace-sample {}\"; exit 0; fi\n\
             echo \"$*\" >> {}\nexit {code}\n",
            env!("CARGO_PKG_VERSION"),
            log.display()
        ),
    );
    let mut perms = fs::metadata(&script).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
    fs::set_permissions(&script, perms).unwrap();
    let git_dir = Path::new(&git(&env.root, &["--exec-path"])).to_path_buf();
    let path = format!("{}:/usr/bin:/bin:{}", bin.display(), git_dir.display());
    env.extra_env.push(("PATH".into(), path));
    (env, work, log)
}

fn model_files() -> Vec<(&'static str, &'static str)> {
    vec![
        ("laplace.toml", MODEL_MANIFEST),
        ("models/normal.lapis", MODEL_FILE),
    ]
}

#[test]
fn laplace_test_in_a_model_package_runs_its_cases_on_the_jax_backend() {
    let (env, work, log) = sampler_package_env("gp", &model_files(), 0);
    let out = env.run_in(&work, &["test", "--filter", "scipy", "--require-coverage"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let calls = read(&log);
    assert_eq!(calls.lines().count(), 1, "{calls}");
    assert!(
        calls.starts_with("sampler test-models ")
            && calls
                .trim_end()
                .ends_with(" --filter scipy --require-coverage"),
        "{calls}"
    );
    let out = env.run_in(&work, &["test", "--no-run"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("a model package's tests run on the JAX backend"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn releasing_a_model_package_runs_its_tests_with_full_coverage() {
    let (env, work, log) = sampler_package_env("gp", &model_files(), 0);
    let out = env.run_in(&work, &["release", "patch", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let calls = read(&log);
    assert!(
        calls.starts_with("sampler test-models ")
            && calls.trim_end().ends_with("--require-coverage"),
        "{calls}"
    );
    assert!(
        stdout(&out).contains("releasing gp 0.1.0 -> 0.1.1"),
        "{}",
        stdout(&out)
    );

    let (env, work, _log) = sampler_package_env("gp", &model_files(), 1);
    let head = git(&work, &["rev-parse", "HEAD"]);
    let out = env.run_in(&work, &["release", "patch"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("not released: the tests of `gp` failed"),
        "{err}"
    );
    assert_eq!(
        git(&work, &["rev-parse", "HEAD"]),
        head,
        "nothing committed"
    );
    let out = env.run_in(&work, &["release", "patch", "--dry-run", "--skip-tests"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("released without running its tests"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn laplace_test_in_a_kernel_package_runs_the_must_pass_tier() {
    let barker = MALA_KERNEL.replace("mala", "barker");
    let files = [
        ("laplace.toml", KERNEL_MANIFEST),
        ("kernels/mala.lapis", MALA_KERNEL),
        ("kernels/barker.lapis", barker.as_str()),
    ];
    let (env, work, log) = sampler_package_env("langevin", &files, 0);
    let out = env.run_in(&work, &["test", "--filter", "mal"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let calls = read(&log);
    assert_eq!(calls.lines().count(), 1, "{calls}");
    assert!(
        calls
            .trim_end()
            .ends_with("kernels/mala.lapis --tier must-pass"),
        "{calls}"
    );

    let (env, work, _log) = sampler_package_env("langevin", &files, 1);
    let out = env.run_in(&work, &["test"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("barker.lapis") && err.contains("mala.lapis"),
        "{err}"
    );
    assert!(
        err.contains("did not pass the must-pass sampler tests"),
        "{err}"
    );
}

/// Rough edge 41: `laplace init` writes 0.1.0, so the first release of a
/// package is 0.1.0. That tags the current commit and changes nothing
/// else; once the tag exists, releasing 0.1.0 again is refused.
#[test]
fn release_can_tag_the_current_version_once() {
    let env = setup();
    let (work, bare) = release_repo(&env);
    let head = git(&work, &["rev-parse", "HEAD"]);

    let out = env.run_in(&work, &["release", "0.1.0", "--dry-run"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        stdout(&out).contains("its first release"),
        "{}",
        stdout(&out)
    );
    assert_eq!(remote_tags(&bare), "");

    let out = env.run_in(&work, &["release", "0.1.0"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(git(&work, &["rev-parse", "HEAD"]), head, "no new commit");
    assert_eq!(remote_tags(&bare), "0.1.0");
    assert_eq!(git(&bare, &["rev-parse", "0.1.0^{commit}"]), head);

    let out = env.run_in(&work, &["release", "0.1.0"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("0.1.0 is already released (tag `0.1.0`)"),
        "{}",
        stderr(&out)
    );
}

/// Rough edge 9: an error inside a path library names the file its author
/// edits, not the cached copy under ~/.laplace/path-packages/.
#[test]
fn an_error_in_a_path_library_names_the_authors_file() {
    let env = setup();
    let pkg = env.dir("curves-lib");
    write(
        &pkg.join("laplace.toml"),
        "name = \"curves\"\nversion = \"0.1.0\"\n",
    );
    write(
        &pkg.join("curves.laplacelib"),
        "pub real twice(real t) { return 2 * t; }\n",
    );
    let project = env.dir("project");
    write(
        &project.join("model.laplace"),
        "library {\n  import curves\n}\nmodel {\n}\n",
    );
    let out = env.run_in(&project, &["add", "curves", "--path", "../curves-lib"]);
    assert!(out.status.success(), "{}", stderr(&out));

    write(
        &pkg.join("curves.laplacelib"),
        "pub real twice(real t) { return 2 * t; }\npub nonsense\n",
    );
    let out = env.run_in(&project, &["build", "model.laplace"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("--> ../curves-lib/curves.laplacelib:2:1"),
        "{err}"
    );
    assert!(!err.contains("path-packages"), "{err}");
}
