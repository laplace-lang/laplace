//! Extensions Phase A5: package-level shared functions. A `functions { }`
//! block outside the kernel is shared with every kernel in the package
//! (the `.lapis` files of one directory, an installed package's
//! `kernels/`); a file may hold only such blocks.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use laplace_sample::lapis::kernel::LapisFile;
use laplace_sample::libraries::KernelPackage;
use laplace_sample::runner::{chain_rng, run_chain, Init, Sampler};
use laplace_sample::target::analytic::DiagGaussian;
use laplace_sample::target::Target;

/// A fresh package directory `<tmp>/<name>/kernels` with `files`.
fn package(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("a5").join(name);
    let dir = root.join("kernels");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&dir).unwrap();
    for (f, src) in files {
        std::fs::write(dir.join(f), src).unwrap();
    }
    root
}

fn load(root: &Path, file: &str) -> anyhow::Result<LapisFile> {
    LapisFile::load(&root.join("kernels").join(file))
}

fn err(r: anyhow::Result<LapisFile>) -> String {
    format!("{:#}", r.expect_err("an error"))
}

/// A random walk whose jump comes from a shared helper.
const COMMON: &str = "\
// Shared by every kernel of this package.
functions {
  vector jump(vector x, real s) {
    return x + scale(s) * std_normal_rng(rows(x));
  }
  real scale(real s) {
    return 0.5 * s;
  }
}
";

fn walker(name: &str, extra: &str) -> String {
    format!(
        "{extra}kernel {name} {{\n  tuning {{\n    real<lower=0> s = 1;\n  }}\n  step {{\n    propose(jump(q, s), 0);\n  }}\n}}\n"
    )
}

/// The A5 check, first half: two kernels in one package call the same
/// shared helper, and both run.
#[test]
fn two_kernels_share_a_helper() {
    let root = package(
        "shared",
        &[
            ("common.lapis", COMMON),
            ("rw.lapis", &walker("rw", "")),
            // A kernel file may share functions too; `twice` is used by `rw2`.
            (
                "rw2.lapis",
                &walker(
                    "rw2",
                    "functions {\n  real twice(real x) {\n    return 2 * x;\n  }\n}\n",
                )
                .replace("jump(q, s)", "jump(q, twice(s) / 2)"),
            ),
        ],
    );
    let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(3));
    for k in ["rw", "rw2"] {
        let path = root.join("kernels").join(format!("{k}.lapis"));
        let sampler = Sampler::from_arg(path.to_str().unwrap(), &[]).unwrap();
        let mut kernel = sampler.build(t.clone(), 50, 50).unwrap();
        let mut n = 0;
        run_chain(
            t.as_ref(),
            kernel.as_mut(),
            &Init::Radius(2.0),
            50,
            50,
            &mut chain_rng(1, 1),
            |_| Ok(()),
            |_, _, _| {
                n += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(n, 50, "{k}");
        // What runs includes the shared file, so provenance covers it.
        let src = kernel.source();
        assert!(src.contains("vector jump(vector x, real s)"), "{k}");
    }
    // The functions-only file checks on its own, and is not a kernel.
    let common = load(&root, "common.lapis").unwrap();
    assert!(!common.has_kernel());
    let e = Sampler::from_arg(root.join("kernels/common.lapis").to_str().unwrap(), &[])
        .and_then(|s| {
            s.build(Arc::new(DiagGaussian::std_normal(3)), 1, 1)
                .map(|_| ())
        })
        .unwrap_err();
    assert!(
        format!("{e:#}").contains("defines no kernel, only shared functions"),
        "{e:#}"
    );

    // As an installed package: `common` is not listed or loadable as a
    // kernel, the kernels load with the package's functions, and messages
    // name files `<package>/kernels/<file>`.
    let p = KernelPackage {
        name: "walks".into(),
        version: "0.1.0".into(),
        kind: laplace::manifest::PackageKind::Kernels,
        dir: root.clone(),
        source_dir: None,
        imports: laplace_sample::lapis::imports::ImportScope {
            project_dir: root.clone(),
            cache_root: root.clone(),
            owner: Some("walks".into()),
        },
    };
    assert_eq!(p.kernels(), ["rw", "rw2"]);
    let e = p.kernel_file("common").unwrap_err();
    assert!(
        e.contains("is not a kernel") && e.contains("only shared functions"),
        "{e}"
    );
    let f = p.load_kernel("rw").unwrap();
    assert_eq!(f.package_sources[0].0, "walks/kernels/common.lapis");
}

/// The A5 check, second half: a kernel in another package cannot call it.
#[test]
fn another_package_cannot() {
    package(
        "owner",
        &[("common.lapis", COMMON), ("rw.lapis", &walker("rw", ""))],
    );
    let other = package("other", &[("rw.lapis", &walker("rw", ""))]);
    let e = err(load(&other, "rw.lapis"));
    assert!(e.contains("unknown function `jump`"), "{e}");
}

/// The A5 check: a duplicate name is a clear error, both across shared
/// files and between a shared function and a kernel's own.
#[test]
fn duplicate_names_are_errors() {
    let root = package(
        "dup",
        &[
            ("a.lapis", COMMON),
            (
                "b.lapis",
                "functions {\n  real scale(real s) {\n    return s;\n  }\n}\n",
            ),
            ("rw.lapis", &walker("rw", "")),
        ],
    );
    let e = err(load(&root, "rw.lapis"));
    let a = root.join("kernels/a.lapis").display().to_string();
    let b = root.join("kernels/b.lapis").display().to_string();
    assert!(
        e.contains(&format!("{b}:2:3: shared function `scale` is defined twice in this package: here and at {a}:6:3")),
        "{e}"
    );

    let root = package(
        "redefine",
        &[
            ("common.lapis", COMMON),
            (
                "rw.lapis",
                &walker("rw", "").replace(
                    "  step {",
                    "  functions {\n    real scale(real s) {\n      return s;\n    }\n  }\n  step {",
                ),
            ),
        ],
    );
    let e = err(load(&root, "rw.lapis"));
    assert!(
        e.contains("function `scale` is already a shared function of this package"),
        "{e}"
    );
    assert!(e.contains("rename one of them"), "{e}");
}

/// Shared code is checked in its own file, cannot reach a kernel's own
/// functions, and reports run-time errors in its own file.
#[test]
fn shared_code_errors_name_its_file() {
    // A type error inside a shared function: reported at the shared file.
    let root = package(
        "typo",
        &[
            ("common.lapis", &COMMON.replace("0.5 * s", "0.5 * q")),
            ("rw.lapis", &walker("rw", "")),
        ],
    );
    let e = err(load(&root, "rw.lapis"));
    let common = root.join("kernels/common.lapis").display().to_string();
    assert!(e.contains(&format!("{common}:7:")), "{e}");

    // A shared function calling one kernel's own function.
    let root = package(
        "reach",
        &[
            ("common.lapis", &COMMON.replace("0.5 * s", "mine(s)")),
            (
                "rw.lapis",
                &walker("rw", "").replace(
                    "  step {",
                    "  functions {\n    real mine(real s) {\n      return s;\n    }\n  }\n  step {",
                ),
            ),
        ],
    );
    let e = err(load(&root, "rw.lapis"));
    assert!(
        e.contains("a shared function can only call built-ins and other shared functions"),
        "{e}"
    );

    // A run-time error inside a shared function names the shared file.
    let root = package(
        "runtime",
        &[
            (
                "common.lapis",
                "functions {\n  real third(vector v) {\n    return v[3];\n  }\n}\n",
            ),
            (
                "rw.lapis",
                "kernel rw {\n  step {\n    real x = third(q);\n    propose(q, x - x);\n  }\n}\n",
            ),
        ],
    );
    let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(2));
    let path = root.join("kernels/rw.lapis");
    let sampler = Sampler::from_arg(path.to_str().unwrap(), &[]).unwrap();
    let mut k = sampler.build(t.clone(), 1, 1).unwrap();
    let e = run_chain(
        t.as_ref(),
        k.as_mut(),
        &Init::Radius(2.0),
        1,
        1,
        &mut chain_rng(1, 1),
        |_| Ok(()),
        |_, _, _| Ok(()),
    )
    .unwrap_err();
    let common = root.join("kernels/common.lapis").display().to_string();
    assert!(format!("{e:#}").contains(&format!("{common}:3:")), "{e:#}");
}

/// Existing kernels are unchanged: with no shared functions in their
/// directory, what runs is exactly the file.
#[test]
fn kernels_without_shared_functions_are_unchanged() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    for f in std::fs::read_dir(dir).unwrap() {
        let p = f.unwrap().path();
        if p.extension().and_then(|x| x.to_str()) != Some("lapis") {
            continue;
        }
        let k = LapisFile::load(&p).unwrap();
        assert!(
            k.package.is_empty() && k.package_sources.is_empty(),
            "{}",
            p.display()
        );
        assert_eq!(k.full_source(), k.source, "{}", p.display());
    }
}
