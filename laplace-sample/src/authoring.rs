//! Library-author commands (Phase 4.3-4.5): `laplace sampler doc`,
//! `laplace sampler list`, `laplace new kernel`, and `laplace sampler
//! check` on a single `.lapis`.

use std::path::{Path, PathBuf};

use laplace::manifest::{self, PackageKind};
use laplace::metadata::{self, Detected};
use laplace::package::{KERNELS_DIR, LAPIS_EXTENSION, MODELS_DIR};

use crate::lapis::doc::kernel_doc;
use crate::lapis::kernel::LapisFile;
use crate::libraries::Project;
use crate::runner::BuiltIn;
use laplace_sampler_syntax::symbols::load_package_kernel;

/// `pkg::kernel` (an installed kernel package of the current project), a
/// `.lapis` path, or a built-in.
pub use laplace_sampler_syntax::symbols::doc;

/// Built-in kernels, then every kernel package of the current project with
/// each kernel's tuning values.
pub fn list(project: &Project) -> String {
    let mut out = String::from("Built-in kernels:\n");
    for b in BuiltIn::ALL {
        out += &b.line();
        out += "\n";
    }
    // Rough edge 68: the kernels built in by name but written as
    // `.lapis` were missing here.
    for entry in laplace_sampler_syntax::symbols::jax_kernel_entries() {
        let where_ = if laplace_sampler_syntax::builtin_kernels::jax_kernel(&entry.name).is_some() {
            "JAX backend, needs a target with batch(n)"
        } else if laplace_sampler_syntax::builtin_kernels::population_kernel(&entry.name)
            .is_some_and(|src| src.contains("shared_archive"))
        {
            "CPU backend, needs population { shared_archive { } }"
        } else {
            "CPU backend, needs population { }"
        };
        let tuning: Vec<String> = entry
            .settings
            .iter()
            .map(|t| match &t.adapt {
                Some(a) => format!("{} {a}", t.name),
                None => t.name.clone(),
            })
            .collect();
        out += &format!(
            "  {:<6} tuning: {}; {where_}{}\n",
            entry.name,
            if tuning.is_empty() {
                "none".to_string()
            } else {
                tuning.join(", ")
            },
            entry
                .brief
                .map(|b| format!("\n         {b}"))
                .unwrap_or_default()
        );
    }
    let libs = crate::libraries::installed(project);
    if libs.is_empty() {
        out += &format!(
            "\nNo kernel packages in {} (add one with `laplace add <name> --path <dir>`).\n",
            project.dir.join("laplace.lock").display()
        );
        return out;
    }
    for lib in libs {
        match lib {
            Err(e) => out += &format!("\n{e}\n"),
            Ok(lib) => {
                out += &format!("\n{} {} (`import {}`):\n", lib.name, lib.version, lib.name);
                for k in lib.kernels() {
                    match load_package_kernel(&lib, &k) {
                        Err(e) => out += &format!("  {}::{k}: does not load: {e}\n", lib.name),
                        Ok(f) => {
                            let d = kernel_doc(&f, &format!("{}::{k}", lib.name), "");
                            let tuning: Vec<String> = d
                                .tuning
                                .iter()
                                .map(|t| match &t.adapt {
                                    Some(a) => format!("{} {a}", t.name),
                                    None => t.name.clone(),
                                })
                                .collect();
                            out += &format!(
                                "  {}::{k:<10} tuning: {}{}\n",
                                lib.name,
                                if tuning.is_empty() {
                                    "none".to_string()
                                } else {
                                    tuning.join(", ")
                                },
                                d.brief.map(|b| format!("\n      {b}")).unwrap_or_default()
                            );
                        }
                    }
                }
            }
        }
    }
    out
}

/// `laplace sampler check kernels/x.lapis`: parse and check one kernel.
pub fn check_kernel(path: &Path) -> anyhow::Result<String> {
    let f = LapisFile::load(path)?;
    let c = f.check(None)?;
    let shared: Vec<&str> = f.parsed.shared.iter().map(|f| f.name.as_str()).collect();
    if !f.has_kernel() {
        // A5: a file of shared functions only.
        return Ok(format!(
            "ok: {} (no kernel; shared functions for its package: {})",
            path.display(),
            shared.join(", ")
        ));
    }
    let tags: Vec<String> = c
        .tuning
        .iter()
        .filter_map(|t| {
            t.adapt.map(|a| {
                let what = match a {
                    crate::lapis::check::AdaptKind::StepSize => "step size",
                    crate::lapis::check::AdaptKind::Metric => "metric",
                    crate::lapis::check::AdaptKind::TrajectoryLength => "trajectory length",
                };
                format!("{} ({what})", t.name)
            })
        })
        .collect();
    let mut out = format!(
        "ok: {} (kernel `{}`; {} tuning value(s){})",
        path.display(),
        f.name(),
        c.tuning.len(),
        if tags.is_empty() {
            String::new()
        } else {
            format!("; adapted: {}", tags.join(", "))
        }
    );
    if c.jax {
        out.push_str(
            "\n  marked `: jax`: it meets the JAX backend's rules (static shapes, array \
             capacities, no recursion); it runs here unchanged",
        );
    }
    if !shared.is_empty() {
        out.push_str(&format!(
            "\n  shares with its package: {}",
            shared.join(", ")
        ));
    }
    // Q33: the kernel checks; a warning does not change that.
    for w in &c.warnings {
        out.push_str(&format!("\nwarning: {w}"));
    }
    Ok(out)
}

/// `sampler emit-jax`: the kernel as a Python module for laplace-jax,
/// printed, or written to `out` (then the message says where).
pub fn emit_jax(path: &Path, out: Option<&Path>) -> anyhow::Result<String> {
    let f = LapisFile::load(path)?;
    let c = f.check(None)?;
    let label = path.display().to_string();
    let reg = laplace_sampler_syntax::lapis::builtins::Registry::standard();
    let py = laplace_sampler_syntax::lapis::jax_emit::emit(&c, &reg, &label).map_err(|es| {
        anyhow::anyhow!(
            "{}",
            es.iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("\n")
        )
    })?;
    match out {
        None => Ok(py.trim_end().to_string()),
        Some(o) => {
            std::fs::write(o, &py)
                .map_err(|e| anyhow::anyhow!("cannot write {}: {e}", o.display()))?;
            Ok(format!("wrote {}", o.display()))
        }
    }
}

/// What `laplace new kernel` scaffolds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelKind {
    /// A Metropolis-Hastings kernel ending in `propose()`.
    Proposal,
    /// A direct kernel ending in `move()`.
    Direct,
}

fn kernel_skeleton(name: &str, kind: KernelKind) -> String {
    match kind {
        KernelKind::Proposal => format!(
            "//@laplace
//@brief {name}: a one-line description of the kernel
//@param eps Step size (adapted toward 0.234 acceptance)
//@param m Diagonal inverse metric (adapted in warmup)
//
// A Metropolis-Hastings kernel: the step ends in propose(q_new, c), and
// laplace-sample accepts or rejects q_new with log probability
// lp(q_new) - lp(q) + c, where c is the log proposal correction
// log g(q | q_new) - log g(q_new | q) (0 for a symmetric proposal).
// Replace the random walk below with your proposal.
kernel {name} {{
  tuning {{
    real<lower=0> eps = 1 @adapt(step_size, target_accept = 0.234);
    vector<lower=0>[dim] m = rep_vector(1, dim) @adapt(metric);
  }}
  step {{
    vector[dim] q_new = q + eps * sqrt(m) .* std_normal_rng(dim);
    propose(q_new, 0);
  }}
}}
"
        ),
        KernelKind::Direct => format!(
            "//@laplace
//@brief {name}: a one-line description of the kernel
//
// A direct kernel: the step ends in move(q_new), which is always taken.
// Nothing is accepted or rejected for you, so the step itself must leave
// the target invariant (an exact conditional draw, say, or a kernel that
// does its own accept/reject). This skeleton stays where it is, which is
// trivially invariant: replace it.
kernel {name} {{
  step {{
    move(q);
  }}
}}
"
        ),
    }
}

fn test_skeleton(name: &str) -> String {
    format!(
        "# How `laplace sampler test` runs `{name}` on the reference targets
# (standard normal, correlated Gaussian, eight schools, ...). Read in
# Phase 5; every key is optional.
kernel = \"{name}\"
# Wrap it in adapt() when testing (it has @adapt tags).
adapt = true

# A random walk needs many steps per independent draw: 1000 draws leave
# every must-pass target \"did not converge\". Lower these once your
# kernel mixes faster (fewer draws = a faster `laplace test`).
[defaults]
warmup = 1000
draws = 100000
thin = 100

# Per-target overrides, e.g. a slow-mixing kernel on the correlated target:
# [targets.corr_gauss_10]
# draws = 200000
# thin = 200
"
    )
}

fn readme(package: &str, kernel: &str) -> String {
    format!(
        "# {package}

Sampler kernels for laplace models, used from a `.lapsampler` file.

```text
sampler fit {{
  library {{ import {package}; }}
  kernel {{
    rest : adapt({package}::{kernel})
  }}
}}
```

Add it to a project with `laplace add {package} --path <dir>` (or `--git <url>
--tag <tag>` once released); `laplace doc {package}::{kernel}` shows a kernel's
tuning values.

## Kernels

- `{kernel}` -- describe it here.
"
    )
}

fn write_new(path: &Path, contents: &str, created: &mut Vec<PathBuf>) -> anyhow::Result<()> {
    anyhow::ensure!(
        !path.exists(),
        "{} already exists; not overwriting it",
        path.display()
    );
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, contents)?;
    created.push(path.to_path_buf());
    Ok(())
}

/// What `laplace new kernel` can fill in from git and a license file (see
/// [`laplace::metadata::detect`]). Unit tests get nothing, so they never
/// read the developer's own git identity; [`kernel_package_manifest`] is
/// tested with fixed values instead.
fn detect_metadata(dir: &Path) -> Detected {
    if cfg!(test) {
        Detected::default()
    } else {
        metadata::detect(dir)
    }
}

/// A new kernel package's `laplace.toml`: the same metadata keys
/// `laplace init` scaffolds for a function library (an empty
/// `description`, `authors` from git, `license` and `repository` only
/// when detected), then the kernel-package keys.
fn kernel_package_manifest(pkg_name: &str, detected: &Detected) -> String {
    package_manifest(pkg_name, detected, PackageKind::Kernels)
}

/// A new kernel or model package's `laplace.toml`.
fn package_manifest(pkg_name: &str, detected: &Detected, kind: PackageKind) -> String {
    let quote = |s: &str| toml::Value::String(s.to_string()).to_string();
    let authors = detected
        .authors
        .iter()
        .map(|a| quote(a))
        .collect::<Vec<_>>()
        .join(", ");
    let mut text = format!(
        "name = \"{pkg_name}\"\nversion = \"0.1.0\"\ndescription = \"\"\nauthors = [{authors}]\n"
    );
    if let Some(license) = detected.license.exact() {
        text.push_str(&format!("license = {}\n", quote(license)));
    }
    if let Some(repository) = &detected.repository {
        text.push_str(&format!("repository = {}\n", quote(repository)));
    }
    // The scaffolded sources are Lapis, which older compilers cannot read.
    let requirement = manifest::LAPIS_REQUIREMENT;
    let what = if kind == PackageKind::Models {
        "Model"
    } else {
        "Kernel"
    };
    text.push_str(&format!(
        "kind = \"{}\"\n\
         # {what} packages need a compiler that knows them (older ones refuse it).\n\
         laplace = \"{requirement}\"\n",
        kind.as_str()
    ));
    text
}

/// A new model's file: one log density, a normal model to replace.
fn model_skeleton(name: &str) -> String {
    format!(
        "functions {{
  // Replace this model with your own; `laplace test` checks it against
  // tests/{name}.test.toml. `pub` exports it: a target names it as
  // `log_density = <package>::{name}(...)`. Functions without `pub` are
  // private helpers of the package.

  // @laplace
  // @brief The log density of a normal model for y with an unknown mean and scale.
  // @param y The observations.
  // @param mu The mean.
  // @param sigma The scale, positive.
  // @return The log density, constants included.
  pub real {name}(vector y, real mu, real sigma) {{
    return normal_lpdf(y | mu, sigma) + normal_lpdf(mu | 0, 10) + exponential_lpdf(sigma | 1);
  }}
}}
"
    )
}

/// A new model's tests. The expected values are the skeleton's, from SciPy.
fn model_test_skeleton(name: &str) -> String {
    format!(
        "# Cases for `laplace test`: each calls a function of the package with `args`
# and compares its value with `expected`, which must come from an independent
# implementation (Stan, SciPy, a derivation by hand). Where the value is
# finite, the gradient is checked against finite differences too.
#
# The values below are the skeleton's, from scipy.stats: replace them with
# your model's.

[[case]]
name = \"{name}: matches scipy\"
function = \"{name}\"
expected = -9.846295661248341
args = {{ y = [0.5, -1.2, 2.0], mu = 0.3, sigma = 1.5 }}

[[case]]
name = \"{name}: a negative scale is outside the support\"
function = \"{name}\"
expected = -inf
args = {{ y = [0.5], mu = 0.0, sigma = -1.0 }}
"
    )
}

fn model_readme(package: &str, model: &str) -> String {
    format!(
        "# {package}

Log densities for laplace's JAX backend, used from a `.lapsampler`'s
`target {{ }}`.

```text
sampler fit {{
  library {{ import {package}; }}
  target {{
    data       {{ int<lower=0> N; vector[N] y; }}
    parameters {{ real mu; real<lower=0> sigma; }}
    log_density = {package}::{model}(y, mu, sigma);
  }}
  kernel {{ rest : adapt(mala()); }}
}}
```

Add it to a project with `laplace add {package} --path <dir>` (or `--git <url>
--tag <tag>` once released); `laplace doc {package}::{model}` shows a
function. `laplace test` runs `tests/*.test.toml` on the JAX backend.

## Functions

- `{model}` -- describe it here.
"
    )
}

/// `laplace new model <name> [--package <pkg>]`: as [`new_kernel`], for a
/// model package (`kind = "models"`): `models/<name>.lapis` holding a
/// function `<name>`, and `tests/<name>.test.toml`.
pub fn new_model(name: &str, dir: &Path, package: Option<&str>) -> anyhow::Result<Vec<PathBuf>> {
    anyhow::ensure!(
        manifest::is_valid_package_name(name),
        "`{name}` cannot be a model name (it is used as `package::{name}`): {}",
        manifest::PACKAGE_NAME_RULE
    );
    if let Some(p) = package {
        anyhow::ensure!(
            manifest::is_valid_package_name(p),
            "`{p}` cannot be a package name: {}",
            manifest::PACKAGE_NAME_RULE
        );
    }
    let mut created = vec![];
    let here = dir.join("laplace.toml");
    let package_dir = match manifest::read_package_manifest(&here) {
        Ok(m) if m.kind == PackageKind::Models => {
            if let Some(p) = package.filter(|p| *p != m.name) {
                anyhow::bail!(
                    "this is the model package `{}`; --package {p} names another one (run it outside \
                     a package to create `{p}`, or drop --package to add `{name}` here)",
                    m.name
                );
            }
            dir.to_path_buf()
        }
        Ok(m) => anyhow::bail!(
            "{} is the {} `{}`; a model lives in a model package (`kind = \"models\"`). Run \
             `laplace new model {name}` outside it to create one",
            here.display(),
            if m.kind == PackageKind::Kernels {
                "kernel package"
            } else {
                "function library"
            },
            m.name
        ),
        Err(_) => {
            let pkg_name = package.unwrap_or(name);
            let pkg = dir.join(pkg_name);
            anyhow::ensure!(!pkg.exists(), "{} already exists", pkg.display());
            write_new(
                &pkg.join("laplace.toml"),
                &package_manifest(pkg_name, &detect_metadata(dir), PackageKind::Models),
                &mut created,
            )?;
            write_new(
                &pkg.join("README.md"),
                &model_readme(pkg_name, name),
                &mut created,
            )?;
            pkg
        }
    };
    write_new(
        &package_dir
            .join(MODELS_DIR)
            .join(format!("{name}.{LAPIS_EXTENSION}")),
        &model_skeleton(name),
        &mut created,
    )?;
    write_new(
        &package_dir.join("tests").join(format!("{name}.test.toml")),
        &model_test_skeleton(name),
        &mut created,
    )?;
    created.sort();
    Ok(created)
}

/// `laplace new kernel <name> [--package <pkg>]`. Inside a kernel package
/// (`dir` has a laplace.toml with `kind = "kernels"`): the kernel and its
/// test file. Anywhere else: a new kernel package `<dir>/<pkg>/` named
/// `<pkg>` (default: the kernel's name) with laplace.toml, the kernel, its
/// test file and a README. Returns the files created.
pub fn new_kernel(
    name: &str,
    kind: KernelKind,
    dir: &Path,
    package: Option<&str>,
) -> anyhow::Result<Vec<PathBuf>> {
    anyhow::ensure!(
        manifest::is_valid_package_name(name),
        "`{name}` cannot be a kernel name (it is used as `package::{name}`): {}",
        manifest::PACKAGE_NAME_RULE
    );
    if let Some(p) = package {
        anyhow::ensure!(
            manifest::is_valid_package_name(p),
            "`{p}` cannot be a package name: {}",
            manifest::PACKAGE_NAME_RULE
        );
    }
    let mut created = vec![];
    let here = dir.join("laplace.toml");
    let package_dir = match manifest::read_package_manifest(&here) {
        Ok(m) if m.kind == PackageKind::Kernels => {
            if let Some(p) = package.filter(|p| *p != m.name) {
                anyhow::bail!(
                    "this is the kernel package `{}`; --package {p} names another one (run it outside \
                     a package to create `{p}`, or drop --package to add `{name}` here)",
                    m.name
                );
            }
            dir.to_path_buf()
        }
        Ok(m) => anyhow::bail!(
            "{} is the function library `{}`; a kernel lives in a kernel package (`kind = \"kernels\"`). \
             Run `laplace new kernel {name}` outside it to create one",
            here.display(),
            m.name
        ),
        // No laplace.toml, or a project's (no `name`): a new package.
        Err(_) => {
            let pkg_name = package.unwrap_or(name);
            let pkg = dir.join(pkg_name);
            anyhow::ensure!(!pkg.exists(), "{} already exists", pkg.display());
            write_new(
                &pkg.join("laplace.toml"),
                &kernel_package_manifest(pkg_name, &detect_metadata(dir)),
                &mut created,
            )?;
            write_new(&pkg.join("README.md"), &readme(pkg_name, name), &mut created)?;
            pkg
        }
    };
    write_new(
        &package_dir
            .join(KERNELS_DIR)
            .join(format!("{name}.{LAPIS_EXTENSION}")),
        &kernel_skeleton(name, kind),
        &mut created,
    )?;
    write_new(
        &package_dir.join("tests").join(format!("{name}.test.toml")),
        &test_skeleton(name),
        &mut created,
    )?;
    created.sort();
    Ok(created)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_shows_built_ins_and_the_projects_kernel_packages() {
        use laplace::resolve::lockfile::{write_lockfile, LockedPackage, Lockfile};
        let tmp = tempfile::tempdir().unwrap();
        new_kernel("pmala", KernelKind::Proposal, tmp.path(), None).unwrap();
        new_kernel("exact", KernelKind::Direct, &tmp.path().join("pmala"), None).unwrap();
        let dir = tmp.path().join("project");
        std::fs::create_dir(&dir).unwrap();
        let project = Project {
            dir: dir.clone(),
            cache_root: tmp.path().join("home/.laplace/packages"),
        };
        let none = list(&project);
        assert!(
            none.contains("nuts   settings: step_size, target_accept, max_depth"),
            "{none}"
        );
        assert!(none.contains("No kernel packages in"), "{none}");
        // Rough edge 68: the kernels built in by name are listed too.
        for line in [
            "  demc   tuning: scale @adapt",
            "  demcz  tuning: scale @adapt",
            "  sgld   tuning: noise; JAX backend",
            "  sghmc  tuning: noise, friction; JAX backend",
        ] {
            assert!(none.contains(line), "{line}\n{none}");
        }
        assert!(
            none.contains("needs population { shared_archive { } }"),
            "{none}"
        );
        write_lockfile(
            &dir.join("laplace.lock"),
            &Lockfile {
                root: vec!["gps".into(), "pmala".into()],
                packages: vec![
                    LockedPackage::leaf("gps", "1.0.0", "sha256:0", "registry"),
                    LockedPackage {
                        kind: PackageKind::Kernels,
                        ..LockedPackage::leaf("pmala", "0.1.0", "sha256:0", "path+../pmala")
                    },
                ],
            },
        )
        .unwrap();
        let out = list(&project);
        assert!(out.contains("pmala 0.1.0 (`import pmala`):"), "{out}");
        assert!(out.contains("pmala::exact      tuning: none"), "{out}");
        assert!(
            out.contains(
                "pmala::pmala      tuning: eps @adapt(step_size, target_accept = 0.234), m @adapt(metric)"
            ),
            "{out}"
        );
        assert!(
            !out.contains("gps"),
            "function libraries are not listed: {out}"
        );
    }

    #[test]
    fn a_new_kernel_package_scaffolds_and_checks_unchanged() {
        let tmp = tempfile::tempdir().unwrap();
        let files = new_kernel("pmala", KernelKind::Proposal, tmp.path(), None).unwrap();
        let rel: Vec<String> = files
            .iter()
            .map(|p| p.strip_prefix(tmp.path()).unwrap().display().to_string())
            .collect();
        assert_eq!(
            rel,
            vec![
                "pmala/README.md",
                "pmala/kernels/pmala.lapis",
                "pmala/laplace.toml",
                "pmala/tests/pmala.test.toml"
            ]
        );
        let pkg = tmp.path().join("pmala");
        // The manifest is a valid kernel package for this compiler.
        let m = manifest::read_package_manifest(&pkg.join("laplace.toml")).unwrap();
        assert_eq!(m.kind, PackageKind::Kernels);
        assert_eq!(
            laplace::package::check_kernel_package(&pkg, &m),
            Ok(()),
            "the package shape the package manager requires"
        );
        // 4.4's check: `laplace sampler check` passes unchanged.
        let ok = check_kernel(&pkg.join("kernels/pmala.lapis")).unwrap();
        assert!(ok.starts_with("ok:"), "{ok}");
        assert!(ok.contains("adapted: eps (step size), m (metric)"), "{ok}");
        // The test file is valid TOML.
        let t: toml::Table =
            toml::from_str(&std::fs::read_to_string(pkg.join("tests/pmala.test.toml")).unwrap())
                .unwrap();
        assert_eq!(t["kernel"].as_str(), Some("pmala"));

        // Inside the package: only the kernel and its test file.
        let files = new_kernel("gibbs", KernelKind::Direct, &pkg, None).unwrap();
        let rel: Vec<String> = files
            .iter()
            .map(|p| p.strip_prefix(&pkg).unwrap().display().to_string())
            .collect();
        assert_eq!(rel, vec!["kernels/gibbs.lapis", "tests/gibbs.test.toml"]);
        let src = std::fs::read_to_string(pkg.join("kernels/gibbs.lapis")).unwrap();
        assert!(src.contains("move(q);"));
        assert!(check_kernel(&pkg.join("kernels/gibbs.lapis"))
            .unwrap()
            .starts_with("ok:"));
        assert!(laplace::package::check_kernel_package(&pkg, &m).is_ok());

        // --package (Q18): a package named apart from its first kernel.
        let files = new_kernel("mala", KernelKind::Proposal, tmp.path(), Some("langevin")).unwrap();
        assert!(files.contains(&tmp.path().join("langevin/kernels/mala.lapis")));
        let lm =
            manifest::read_package_manifest(&tmp.path().join("langevin/laplace.toml")).unwrap();
        assert_eq!(lm.name, "langevin");
        assert!(
            std::fs::read_to_string(tmp.path().join("langevin/README.md"))
                .unwrap()
                .contains("adapt(langevin::mala)")
        );
        let e = new_kernel("barker", KernelKind::Proposal, &pkg, Some("other"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("this is the kernel package `pmala`"), "{e}");
        assert!(new_kernel("barker", KernelKind::Proposal, &pkg, Some("pmala")).is_ok());
        assert!(new_kernel("x", KernelKind::Proposal, tmp.path(), Some("bad-name")).is_err());

        // Never overwrites; refuses bad names and function libraries.
        assert!(new_kernel("gibbs", KernelKind::Direct, &pkg, None)
            .unwrap_err()
            .to_string()
            .contains("already exists"));
        assert!(new_kernel("my-kernel", KernelKind::Proposal, tmp.path(), None).is_err());
        let lib = tmp.path().join("fns");
        std::fs::create_dir(&lib).unwrap();
        std::fs::write(
            lib.join("laplace.toml"),
            "name = \"fns\"\nversion = \"1.0.0\"\n",
        )
        .unwrap();
        let e = new_kernel("k", KernelKind::Proposal, &lib, None)
            .unwrap_err()
            .to_string();
        assert!(e.contains("is the function library `fns`"), "{e}");
    }

    #[test]
    fn a_new_kernel_package_manifest_carries_the_detected_metadata() {
        let detected = Detected {
            authors: vec!["A. \"Quoted\" Person".to_string()],
            repository: Some("https://github.com/someone/langevin".to_string()),
            license: metadata::LicenseGuess::Exact("MIT"),
        };
        let text = kernel_package_manifest("langevin", &detected);
        assert_eq!(
            text,
            "name = \"langevin\"\nversion = \"0.1.0\"\ndescription = \"\"\n\
             authors = ['A. \"Quoted\" Person']\nlicense = \"MIT\"\n\
             repository = \"https://github.com/someone/langevin\"\nkind = \"kernels\"\n\
             # Kernel packages need a compiler that knows them (older ones refuse it).\n\
             laplace = \">=0.7\"\n"
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        std::fs::write(&path, &text).unwrap();
        let m = manifest::read_package_manifest(&path).unwrap();
        assert_eq!(m.authors, vec!["A. \"Quoted\" Person".to_string()]);
        assert_eq!(m.kind, PackageKind::Kernels);
    }

    #[test]
    fn without_detected_metadata_the_manifest_has_only_the_placeholders() {
        let text = kernel_package_manifest("langevin", &Detected::default());
        assert!(
            text.contains("description = \"\"\nauthors = []\n"),
            "{text}"
        );
        assert!(!text.contains("license ="), "{text}");
        assert!(!text.contains("repository"), "{text}");
    }

    /// S3/S4: a new model exports its function (`pub`) and documents it
    /// with the same tags as a `.laplacelib`.
    #[test]
    fn a_new_model_is_public_and_documented() {
        let tmp = tempfile::tempdir().unwrap();
        new_model("normal", tmp.path(), Some("stats")).unwrap();
        let pkg = tmp.path().join("stats");
        let src = std::fs::read_to_string(pkg.join("models/normal.lapis")).unwrap();
        let k = crate::lapis::parse::parse("normal.lapis", &src).unwrap();
        assert_eq!(k.shared.len(), 1);
        assert!(k.shared[0].public);
        assert_eq!(laplace::package::lapis_public_function_count(&pkg), 1);
        let (sig, doc) = crate::lapis::doc::function_text(&src, k.shared[0].span);
        assert_eq!(sig, "real normal(vector y, real mu, real sigma)");
        assert_eq!(
            doc[0],
            "The log density of a normal model for y with an unknown mean and scale."
        );
        assert!(
            doc.contains(&"  sigma  The scale, positive.".to_string()),
            "{doc:?}"
        );
    }
}
