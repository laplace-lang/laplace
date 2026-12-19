//! S2 (0.7): `library { import pkg }` and `pkg::f(...)` in `.lapis` files.
//!
//! The fixture: a project that depends on the model package `feats`, which
//! itself depends on the model package `core`, plus a Stan function
//! library `gps` and a model package `bad` whose file imports something it
//! does not declare. The lock is written by hand; packages are path
//! dependencies, synced into the cache as `laplace build` does.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use laplace::manifest::PackageKind;
use laplace::resolve::lockfile::{write_lockfile, LockedPackage, Lockfile};
use laplace_sample::lapis::imports::ImportScope;
use laplace_sample::lapis::kernel::LapisFile;
use laplace_sample::lapsampler::SamplerFile;
use laplace_sample::libraries::Project;
use laplace_sample::runner::{chain_rng, run_chain, FileSampler, Init, Sampler};
use laplace_sample::target::analytic::DiagGaussian;
use laplace_sample::target::Target;

const CORE: &str = "functions {
  pub real sq(real x) { return x * x; }
  pub real prior(real mu) { return normal_lpdf(mu | 0, 10); }
  real hidden(real x) { return x; }
}
";

const FEATS: &str = "library {
  import core
}

functions {
  // A private helper calling an import of its own package.
  real shrink(real s) { return 0.9 * core::sq(s); }
  pub real scale(real s) { return shrink(s); }
  pub real model(vector y, real mu) {
    return normal_lpdf(y | mu, 1) + core::prior(mu);
  }
}
";

const WALK: &str = "library {
  import feats
}

kernel walk {
  tuning { real<lower=0> s = 1; }
  step {
    propose(q + feats::scale(s) * std_normal_rng(rows(q)), 0);
  }
}
";

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn model_package(root: &Path, name: &str, file: &str) {
    write(
        &root.join(name).join("laplace.toml"),
        &format!(
            "name = \"{name}\"\nversion = \"0.1.0\"\nkind = \"models\"\nlaplace = \">=0.5\"\n"
        ),
    );
    write(&root.join(name).join(format!("models/{name}.lapis")), file);
}

fn locked(name: &str, deps: &[&str], kind: PackageKind) -> LockedPackage {
    LockedPackage {
        kind,
        dependencies: deps.iter().map(|d| d.to_string()).collect(),
        ..LockedPackage::leaf(name, "0.1.0", "sha256:0", &format!("path+../{name}"))
    }
}

/// The fixture project; `walk` is `project/kernels/walk.lapis`.
fn project(walk: &str) -> (tempfile::TempDir, Project, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    model_package(root, "core", CORE);
    model_package(root, "feats", FEATS);
    model_package(
        root,
        "bad",
        "library { import core }\nfunctions {\n  pub real f(real x) { return core::sq(x); }\n}\n",
    );
    let dir = root.join("project");
    let lock = Lockfile {
        root: vec!["bad".into(), "feats".into(), "gps".into()],
        packages: vec![
            locked("bad", &[], PackageKind::Models),
            locked("core", &[], PackageKind::Models),
            locked("feats", &["core"], PackageKind::Models),
            LockedPackage::leaf("gps", "1.0.0", "sha256:0", "registry"),
        ],
    };
    write(&dir.join("laplace.toml"), "[dependencies]\n");
    write_lockfile(&dir.join("laplace.lock"), &lock).unwrap();
    let walk_path = dir.join("kernels/walk.lapis");
    write(&walk_path, walk);
    let project = Project {
        dir,
        cache_root: root.join("home/.laplace/packages"),
    };
    (tmp, project, walk_path)
}

fn load(p: &Project, walk: &Path) -> anyhow::Result<LapisFile> {
    LapisFile::load_in(walk, Some(&ImportScope::project(p)))
}

fn err(p: &Project, walk: &Path) -> String {
    format!("{:#}", load(p, walk).expect_err("an error"))
}

/// A kernel calls a public function of a model package, which calls a
/// private helper, which calls the package's own dependency. Everything
/// arrives renamed `pkg__f`, once, and the chain runs on the CPU.
#[test]
fn a_kernel_calls_a_model_package_and_what_it_imports() {
    let (_tmp, p, walk) = project(WALK);
    let f = load(&p, &walk).unwrap();
    let mut names: Vec<&str> = f.package.iter().map(|f| f.name.as_str()).collect();
    names.sort();
    assert_eq!(
        names,
        [
            "core__hidden",
            "core__prior",
            "core__sq",
            "feats__model",
            "feats__scale",
            "feats__shrink"
        ]
    );
    // Provenance covers both packages' files, named portably.
    let labels: Vec<&str> = f.package_sources.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(
        labels,
        ["core/models/core.lapis", "feats/models/feats.lapis"]
    );

    let sampler = Sampler::File(FileSampler {
        file: Arc::new(f),
        sets: vec![],
        adapt: true,
        target_accept: None,
    });
    let t: Arc<dyn Target> = Arc::new(DiagGaussian::std_normal(3));
    let mut chain = sampler.build(t.clone(), 50, 50).unwrap();
    let mut n = 0;
    run_chain(
        t.as_ref(),
        chain.as_mut(),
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
    assert_eq!(n, 50);
}

#[test]
fn what_a_file_may_call_follows_its_own_imports() {
    let (_tmp, p, walk) = project(&WALK.replace("library {\n  import feats\n}\n", ""));
    assert!(
        err(&p, &walk).contains(
            "walk.lapis:5:17: `feats::scale`: `feats` is not imported in this file. help: add \
             `library { import feats }` at the top of it"
        ),
        "{}",
        err(&p, &walk)
    );

    let cases = [
        (
            "feats::shrink",
            "`feats::shrink` is private to package `feats` (it is not marked `pub`); its public \
             functions are: model, scale",
        ),
        (
            "feats::nope",
            "`feats` has no function `nope`; its public functions are: model, scale",
        ),
    ];
    for (call, message) in cases {
        let (_tmp, p, walk) = project(&WALK.replace("feats::scale", call));
        let e = err(&p, &walk);
        assert!(e.contains(message), "{call}: {e}");
    }
}

#[test]
fn imports_are_private_and_name_lapis_packages_only() {
    let cases = [
        (
            "core",
            "`import core`: `core` is only a dependency of another package; imports are \
             private. help: `laplace add core`",
        ),
        (
            "gps",
            "`import gps`: `gps` is a Stan function library; a .lapis file can import model \
             and kernel packages",
        ),
        (
            "nothing",
            "`import nothing`: `nothing` is not a dependency of this project. help: `laplace \
             add nothing`",
        ),
        (
            "feats@2.0.0",
            "the `library { }` block imports `feats@2.0.0`, but laplace.lock pins `feats` at \
             0.1.0",
        ),
        (
            "feats@0.1",
            "invalid version in `import feats@0.1`: a pinned import names one exact version",
        ),
    ];
    for (import, message) in cases {
        let (_tmp, p, walk) = project(&WALK.replace("import feats", &format!("import {import}")));
        let e = err(&p, &walk);
        assert!(e.contains(message), "{import}: {e}");
    }

    // A package's file imports only its own [dependencies]; the error is
    // in its file.
    let (_tmp, p, walk) = project(
        &WALK
            .replace("import feats", "import bad")
            .replace("feats::scale(s)", "bad::f(s)"),
    );
    let e = err(&p, &walk);
    assert!(
        e.contains(
            "bad/models/bad.lapis:1:11: `import core`: `core` is not in the [dependencies] of \
             package `bad`; a package imports only what it declares itself"
        ),
        "{e}"
    );

    // One `library { }` per file.
    let (_tmp, p, walk) = project(&format!("library {{ import bad }}\n{WALK}"));
    assert!(
        err(&p, &walk).contains("a second `library { }`: a file has one (the first is at line 1)"),
        "{}",
        err(&p, &walk)
    );

    // Outside a project there is nothing to import from.
    let e = format!(
        "{:#}",
        LapisFile::from_source("walk.lapis", WALK.into()).unwrap_err()
    );
    assert!(
        e.contains("walk.lapis:2:3: `import feats`: this file is not in a project"),
        "{e}"
    );
}

/// A target names a model package's function; the package's own imports
/// come along, and its renamed helpers cannot be named.
#[test]
fn a_target_reaches_what_its_package_imports() {
    let (_tmp, p, _walk) = project(WALK);
    let src = |f: &str| {
        format!(
            "sampler s {{\n  library {{ import feats; }}\n  target {{\n    data {{ int N; \
             vector[N] y; }}\n    parameters {{ real mu; }}\n    log_density = {f}(y, mu);\n  \
             }}\n  kernel {{ rest : mala(); }}\n}}\n"
        )
    };
    let f = SamplerFile::from_source_in("s.lapsampler", src("feats::model"), &p.dir, &p)
        .unwrap_or_else(|e| panic!("{e:#?}"));
    let t = f.target.as_ref().unwrap();
    let files: Vec<&str> = t.sources.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(
        files,
        ["feats/models/feats.lapis", "core/models/core.lapis"]
    );

    let e = SamplerFile::from_source_in("s.lapsampler", src("feats::core__prior"), &p.dir, &p)
        .map(|_| ())
        .unwrap_err();
    assert!(
        e[0].to_string()
            .contains("`feats::core__prior` is private to package `feats`"),
        "{e:#?}"
    );
}

/// The editor finds the project above the file (its laplace.toml) and
/// reports import problems where they are written.
#[test]
fn the_editor_resolves_imports_from_the_project_above_the_file() {
    use laplace_sample::editor::check_lapis;
    let (_tmp, _p, walk) = project(WALK);
    let path = walk.display().to_string();
    assert_eq!(check_lapis(&path, WALK, None), []);
    let broken = WALK.replace("feats::scale", "feats::shrink");
    let d = check_lapis(&path, &broken, None);
    assert_eq!(d.len(), 1, "{d:#?}");
    assert_eq!((d[0].line, d[0].column), (8, 17));
    assert!(
        d[0].message.contains("is private to package `feats`"),
        "{d:#?}"
    );
}
