//! Phase 3.5: parsing, resolution and one failing-file test per check rule.

use std::path::Path;

use super::*;
use crate::blocks::parameters;
use crate::libraries::Project;

fn kernels_dir() -> String {
    format!("{}/kernels", env!("CARGO_MANIFEST_DIR"))
}

/// Load from text; relative kernel paths resolve against the shipped
/// kernels' parent directory (so ./kernels/mala.lapis works).
fn load(src: &str) -> Result<SamplerFile, Vec<String>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    SamplerFile::from_source("s.lapsampler", src.to_string(), dir)
        .map_err(|es| es.iter().map(|e| e.to_string()).collect())
}

fn one_error(src: &str) -> String {
    let es = load(src).expect_err("should fail");
    assert_eq!(es.len(), 1, "{es:#?}");
    es[0].trim_start_matches("s.lapsampler:").to_string()
}

/// Model with parameters beta (3), sigma, tau, theta (simplex[4]: 3).
fn model_params() -> Vec<Param> {
    let names: Vec<String> = [
        "beta.1", "beta.2", "beta.3", "sigma", "tau", "theta.1", "theta.2", "theta.3",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    parameters(&names).unwrap()
}

fn block_error(src: &str) -> String {
    let f = load(src).unwrap_or_else(|e| panic!("{e:#?}"));
    let es = f.blocks(&model_params()).expect_err("should fail");
    assert_eq!(es.len(), 1, "{es:#?}");
    es[0]
        .to_string()
        .trim_start_matches("s.lapsampler:")
        .to_string()
}

const PLAN: &str = r#"sampler hybrid {
  kernel {
    block(beta)              : nuts()
    block(sigma, tau) as sc  : adapt(mala(), target_accept = 0.57)
    rest                     : rwm()
  }
  warmup { iterations = 1000; }
  draws  { iterations = 1000; thin = 1; }
}
"#;

#[test]
fn the_plan_example_loads_and_covers_the_model() {
    let f = load(PLAN).unwrap();
    assert_eq!(f.ast.name, "hybrid");
    assert_eq!(
        (f.warmup(), f.draws(), f.thin()),
        (Some(1000), Some(1000), Some(1))
    );
    let blocks = f.blocks(&model_params()).unwrap();
    let labels: Vec<&str> = blocks.iter().map(|b| b.label.as_str()).collect();
    assert_eq!(labels, vec!["beta", "sc", "rest"]);
    assert_eq!(blocks[2].params, vec!["theta".to_string()]);
    assert_eq!(
        blocks[2].indices,
        vec![5, 6, 7],
        "simplex[4] owns 3 coordinates"
    );
    assert_eq!(
        render(&f.ast.lines[1].kernel),
        "adapt(mala(), target_accept = 0.57)"
    );
}

#[test]
fn every_combinator_and_local_kernels_parse() {
    let src = r#"
// a comment
sampler all {
  kernel {
    block(beta) : seq(adapt(./kernels/mala.lapis), repeat(3, rwm(step_size = 0.2)))
    block(theta) : mix(1: adapt(./kernels/rwm.lapis, target_accept = 0.3), 2.5: hmc(steps = 5, jitter = false))
    rest : ./kernels/mala.lapis(eps = 0.05)
  }
}"#;
    let f = load(src).unwrap_or_else(|e| panic!("{e:#?}"));
    assert_eq!(f.blocks(&model_params()).unwrap().len(), 3);
    let _ = kernels_dir();
}

// ---- syntax ------------------------------------------------------------------

#[test]
fn syntax_errors_point_at_line_and_column() {
    let e = one_error("sampler s {\n  kernel {\n    block(beta) nuts()\n  }\n}\n");
    assert!(e.starts_with("3:17: syntax error"), "{e}");
    let e = one_error("sampler s {\n  kernel {\n    rest : \n  }\n}\n");
    assert!(e.starts_with("4:3: syntax error: expected a kernel"), "{e}");
}

/// Rough edge 51: plain words for the common mistakes.
#[test]
fn common_mistakes_are_explained_in_plain_words() {
    let k = |line: &str| format!("sampler s {{\n  kernel {{\n    {line}\n  }}\n}}\n");
    let e = one_error("sampler s {\n  frob { }\n  kernel {\n    rest : nuts();\n  }\n}\n");
    assert!(
        e.starts_with("2:3: unknown section `frob`; the sections are library"),
        "{e}"
    );
    let e = one_error(&k("block(a[1], b) : nuts();"));
    assert!(
        e.contains("a block takes whole parameters, not elements: write `block(a, b)`"),
        "{e}"
    );
    let e = one_error(&k("rest : nuts;"));
    assert!(
        e.starts_with("3:12: a kernel is called with brackets: write `nuts()`"),
        "{e}"
    );
    let e = one_error(&k("rest as others : nuts();"));
    assert!(e.contains("`rest` cannot be renamed with `as`"), "{e}");
    let e = one_error(&k("rest : seq();"));
    assert!(e.contains("seq() needs at least one kernel"), "{e}");
}

/// Rough edge 54: caught by `sampler check`, not only by the run.
#[test]
fn a_hessian_metric_needs_a_kernel_with_a_dense_metric() {
    for kernel in ["nuts()", "adapt(rwm())"] {
        let e = one_error(&format!(
            "sampler s {{\n  kernel {{\n    rest : {kernel};\n  }}\n  init {{\n    optimize();\n    \
             metric = hessian;\n  }}\n}}\n"
        ));
        assert!(
            e.starts_with("5:3: `metric = hessian;` sets a dense metric, but no kernel"),
            "{e}"
        );
    }
}

/// S15: `--set label.key=value` changes the line so labelled, by its `as`
/// name, its joined parameters, or `rest`.
#[test]
fn set_reaches_a_labelled_kernel() {
    use laplace_sampler_syntax::lapsampler::{render, SamplerFile};
    let src = "sampler s {\n  kernel {\n    block(beta) : mala();\n    \
               block(sigma, tau) as sc : adapt(rwm(step_size = 1));\n    \
               block(a, b) : nuts();\n    rest : seq(mala(), rwm());\n  }\n}\n";
    let load = |sets: &[&str]| {
        SamplerFile::from_source_with_sets(
            "s.lapsampler",
            src.to_string(),
            Path::new(env!("CARGO_MANIFEST_DIR")),
            &Project::current(),
            &sets.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        )
    };
    let f = load(&[
        "sc.step_size=0.1",
        "sc.target_accept=0.3",
        "a_b.max_depth=7",
        "rest.step_size=2",
    ])
    .unwrap();
    let shown: Vec<String> = f.ast.lines.iter().map(|l| render(&l.kernel)).collect();
    assert_eq!(
        shown,
        [
            "mala()",
            "adapt(rwm(step_size = 0.1), target_accept = 0.3)",
            "nuts(max_depth = 7)",
            "seq(mala(step_size = 2), rwm())"
        ]
    );
    // Nothing was applied to "the first kernel", so no note about it.
    assert!(!f.warnings.iter().any(|w| w.to_string().contains("--set")));
    assert_eq!(
        crate::runner::Sampler::Composite(std::sync::Arc::new(f)).max_tree_depths(),
        [
            ("treedepth__".to_string(), 7),
            ("treedepth_a_b__".to_string(), 7)
        ]
    );
    let e = load(&["scale.step_size=0.1"]).unwrap_err()[0].to_string();
    assert!(
        e.contains(
            "--set scale.step_size: no kernel line is labelled `scale`; the labels are: beta, \
             sc, a_b, rest"
        ),
        "{e}"
    );
}

/// Rough edge 59: --set changes the first kernel in the file; its
/// `adapt()` takes target_accept.
#[test]
fn set_changes_the_first_kernel() {
    use laplace_sampler_syntax::lapsampler::{render, SamplerFile};
    let src = "sampler s {\n  kernel {\n    block(beta) : adapt(rwm(step_size = 1));\n    \
               rest : mala();\n  }\n}\n";
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sets = ["step_size=0.3".to_string(), "target_accept=0.3".to_string()];
    let f = SamplerFile::from_source_with_sets(
        "s.lapsampler",
        src.to_string(),
        dir,
        &Project::current(),
        &sets,
    )
    .unwrap();
    assert_eq!(
        render(&f.ast.lines[0].kernel),
        "adapt(rwm(step_size = 0.3), target_accept = 0.3)"
    );
    assert_eq!(render(&f.ast.lines[1].kernel), "mala()");
    assert!(f
        .warnings
        .iter()
        .any(|w| w.to_string().contains("--set applies to the first kernel")));
    let e = SamplerFile::from_source_with_sets(
        "s.lapsampler",
        src.to_string(),
        dir,
        &Project::current(),
        &["eps=1".to_string()],
    )
    .unwrap_err();
    assert!(
        e[0].to_string().contains("rwm() has no setting `eps`"),
        "{e:?}"
    );
}

// ---- structure -----------------------------------------------------------------

#[test]
fn no_kernel_block() {
    assert_eq!(
        one_error("sampler s {\n  warmup { iterations = 10; }\n}\n"),
        "1:1: sampler `s` has no `kernel { }` block"
    );
    assert_eq!(
        one_error("sampler s {\n  kernel { }\n}\n"),
        "2:3: `kernel { }` is empty"
    );
}

#[test]
fn duplicate_sections() {
    assert_eq!(
        one_error("sampler s {\n  kernel { rest : rwm() }\n  kernel { rest : rwm() }\n}\n"),
        "3:3: duplicate `kernel` block"
    );
}

#[test]
fn bad_run_settings() {
    assert_eq!(
        one_error("sampler s {\n  kernel { rest : rwm() }\n  draws { iterations = 10; thinning = 2; }\n}\n"),
        "3:28: unknown setting `thinning`; expected iterations or thin"
    );
    assert_eq!(
        one_error("sampler s {\n  kernel { rest : rwm() }\n  warmup { iterations = 10.5; }\n}\n"),
        "3:12: `iterations` must be a whole number, got 10.5"
    );
}

#[test]
fn rest_must_be_last() {
    assert_eq!(
        one_error("sampler s {\n  kernel {\n    rest : rwm()\n    block(beta) : mala()\n  }\n}\n"),
        "3:5: `rest` must be the last kernel line: it takes whatever the lines above left"
    );
}

#[test]
fn labels_must_be_unique() {
    assert_eq!(
        one_error("sampler s {\n  kernel {\n    block(beta) as b : rwm()\n    block(sigma) as b : rwm()\n  }\n}\n"),
        "4:5: block label `b` is already used at 3:5; name one with `as <label>`"
    );
}

// ---- kernels -------------------------------------------------------------------

#[test]
fn unknown_kernel() {
    let e = one_error("sampler s {\n  kernel { rest : langevin() }\n}\n");
    assert!(
        e.starts_with(
            "2:19: unknown kernel `langevin`: the built-in kernels are nuts, rwm, mala and hmc"
        ),
        "{e}"
    );
}

#[test]
fn unknown_or_misplaced_settings() {
    let e = one_error("sampler s {\n  kernel { rest : mala(eps = 0.1) }\n}\n");
    assert_eq!(
        e,
        "2:24: mala() has no setting `eps`; its settings are: step_size"
    );
    let e = one_error("sampler s {\n  kernel { rest : mala(target_accept = 0.5) }\n}\n");
    assert!(
        e.ends_with("(adaptation is explicit here: adapt(kernel, target_accept = ...))"),
        "{e}"
    );
    let e = one_error("sampler s {\n  kernel { rest : ./kernels/mala.lapis(m = 1) }\n}\n");
    assert_eq!(
        e,
        "2:40: ./kernels/mala.lapis has no tuning value `m`; its tuning values are: eps"
    );
}

// ---- library kernels (Phase 4.2) --------------------------------------------------

/// A project whose laplace.lock has a kernel package `langevin` (a path
/// dependency: mala, broken) and a function library `gps`.
fn project() -> (tempfile::TempDir, Project) {
    use laplace::manifest::PackageKind;
    use laplace::resolve::lockfile::{write_lockfile, LockedPackage, Lockfile};
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let pkg = root.join("langevin");
    std::fs::create_dir_all(pkg.join("kernels")).unwrap();
    std::fs::write(
        pkg.join("laplace.toml"),
        "name = \"langevin\"\nversion = \"0.1.0\"\nkind = \"kernels\"\nlaplace = \">=0.3\"\n",
    )
    .unwrap();
    std::fs::copy(
        format!("{}/mala.lapis", kernels_dir()),
        pkg.join("kernels/mala.lapis"),
    )
    .unwrap();
    std::fs::write(
        pkg.join("kernels/broken.lapis"),
        "kernel broken {\n  step {\n    move(nope);\n  }\n}\n",
    )
    .unwrap();
    let dir = root.join("project");
    std::fs::create_dir_all(&dir).unwrap();
    let lock = Lockfile {
        root: vec!["gps".into(), "langevin".into()],
        packages: vec![
            LockedPackage::leaf("gps", "1.0.0", "sha256:0", "registry"),
            LockedPackage {
                kind: PackageKind::Kernels,
                ..LockedPackage::leaf("langevin", "0.1.0", "sha256:0", "path+../langevin")
            },
        ],
    };
    write_lockfile(&dir.join("laplace.lock"), &lock).unwrap();
    let project = Project {
        dir,
        cache_root: root.join("home/.laplace/packages"),
    };
    (tmp, project)
}

fn load_in(src: &str, project: &Project) -> Result<SamplerFile, Vec<String>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    SamplerFile::from_source_in("s.lapsampler", src.to_string(), dir, project)
        .map_err(|es| es.iter().map(|e| e.to_string()).collect())
}

fn one_error_in(src: &str, project: &Project) -> String {
    let es = load_in(src, project).expect_err("should fail");
    assert_eq!(es.len(), 1, "{es:#?}");
    es[0].trim_start_matches("s.lapsampler:").to_string()
}

#[test]
fn a_library_kernel_resolves_through_the_lock_with_provenance() {
    let (_tmp, p) = project();
    let f = load_in(
        "sampler s {\n  library { import langevin }\n  kernel {\n    block(beta) : adapt(langevin::mala(eps = 0.1))\n    \
         block(theta) : seq(langevin::mala, ./kernels/rwm.lapis)\n    rest : nuts()\n  }\n}\n",
        &p,
    )
    .unwrap_or_else(|e| panic!("{e:#?}"));
    let target: Arc<dyn Target> = Arc::new(crate::target::analytic::DiagGaussian {
        mu: vec![0.0; 8],
        sd: vec![1.0; 8],
    });
    let built = f.instantiate(&model_params(), target, 10, 10).unwrap();
    let v: Vec<(&str, &str)> = built
        .lines
        .iter()
        .map(|l| (l.name.as_str(), l.version.as_str()))
        .collect();
    assert_eq!(
        v,
        vec![
            ("adapt(langevin::mala(eps = 0.1))", "langevin@0.1.0"),
            (
                "seq(langevin::mala, ./kernels/rwm.lapis)",
                "langevin@0.1.0+local"
            ),
            ("nuts()", crate::VERSION),
        ]
    );
    // The hash covers the installed kernel's own source.
    let mala = std::fs::read_to_string(format!("{}/mala.lapis", kernels_dir())).unwrap();
    assert!(built.lines[0].source.contains(&mala));
}

#[test]
fn library_kernel_errors() {
    let (_tmp, p) = project();
    let src = |lib: &str, k: &str| {
        format!("sampler s {{\n  library {{ {lib} }}\n  kernel {{ rest : {k} }}\n}}\n")
    };
    let e = one_error_in(&src("", "langevin::mala"), &p);
    assert!(
        e.starts_with("3:19: `langevin::mala`: `langevin` is not imported; add `import langevin`"),
        "{e}"
    );
    // S5: `@version` is an assertion on the lock, as in a `.laplace`.
    let e = one_error_in(&src("import langevin@0.2", "langevin::mala"), &p);
    assert!(
        e.starts_with("2:13: invalid version in `import langevin@0.2`: a pinned import names one exact version"),
        "{e}"
    );
    let e = one_error_in(&src("import langevin@0.2.0", "langevin::mala"), &p);
    assert!(
        e.starts_with(
            "2:13: the `library { }` block imports `langevin@0.2.0`, but laplace.lock pins \
             `langevin` at 0.1.0"
        ),
        "{e}"
    );
    load_in(&src("import langevin@0.1.0", "langevin::mala"), &p)
        .unwrap_or_else(|e| panic!("a pin that agrees with the lock: {e:#?}"));
    let e = one_error_in(&src("import langevin", "langevin::pmala"), &p);
    assert_eq!(
        e,
        "3:19: `langevin` 0.1.0 has no kernel `pmala`; its kernels are: broken, mala"
    );
    let e = one_error_in(&src("import langevin", "langevin::mala(m = 1)"), &p);
    assert!(
        e.starts_with("3:34: langevin::mala has no tuning value `m`; its tuning values are: eps"),
        "{e}"
    );
    let e = one_error_in(&src("import langevin", "langevin::broken"), &p);
    assert!(
        e.starts_with("3:19: langevin::broken does not check:"),
        "{e}"
    );
    assert!(
        e.contains("langevin/kernels/broken.lapis:3:10:"),
        "the kernel's own position, never the cache path: {e}"
    );
    let e = one_error_in(&src("import gps", "nuts()"), &p);
    assert!(e.starts_with("2:13: `gps` is a function library"), "{e}");
    let e = one_error_in(&src("import nothere", "nuts()"), &p);
    assert!(
        e.starts_with("2:13: `nothere` is not in laplace.lock -- add it with `laplace add nothere"),
        "{e}"
    );
    let e = one_error_in(&src("import langevin import langevin", "nuts()"), &p);
    assert!(e.starts_with("2:29: `langevin` is imported twice"), "{e}");
    // No lock at all.
    let elsewhere = Project {
        dir: p.dir.join("sub"),
        cache_root: p.cache_root.clone(),
    };
    let e = one_error_in(&src("import langevin", "langevin::mala"), &elsewhere);
    assert!(e.contains("there is no laplace.lock in"), "{e}");
}

#[test]
fn missing_or_failing_kernel_files() {
    let e = one_error("sampler s {\n  kernel { rest : ./kernels/nope.lapis }\n}\n");
    assert!(e.starts_with("2:19: cannot read"), "{e}");
}

/// Q14: a .lapis whose @adapt(step_size) has no target_accept is a
/// `laplace sampler check` error, reported at the line using it with the
/// kernel's own file:line:col.
#[test]
fn a_kernel_without_target_accept_is_a_check_error() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("k.lapis"),
        "kernel k {\n  tuning { real eps = 1 @adapt(step_size); }\n  step { move(q); }\n}\n",
    )
    .unwrap();
    let es = SamplerFile::from_source(
        "s.lapsampler",
        "sampler s {\n  kernel { rest : adapt(./k.lapis) }\n}\n".into(),
        tmp.path(),
    )
    .unwrap_err();
    let all = es
        .iter()
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        all.contains("s.lapsampler:2:25: ./k.lapis does not check:"),
        "{all}"
    );
    assert!(
        all.contains(
            "k.lapis:2:25: @adapt(step_size) needs the kernel's objective: a default acceptance target"
        ),
        "{all}"
    );
}

// ---- adapt contracts -------------------------------------------------------------

#[test]
fn adapt_needs_something_to_adapt() {
    let e = one_error("sampler s {\n  kernel { rest : adapt(nuts()) }\n}\n");
    assert_eq!(
        e,
        "2:19: adapt(): nuts() adapts its own step size and metric; use it without adapt()"
    );
    let e = one_error("sampler s {\n  kernel { rest : adapt(seq(rwm(), mala())) }\n}\n");
    assert!(
        e.starts_with("2:19: adapt(): adapt() wraps a single kernel, not seq(...)"),
        "{e}"
    );
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("f.lapis"),
        "kernel f {\n  tuning { real<lower=0> h = 0.1; }\n  step { propose(q + h * std_normal_rng(dim), 0); }\n}\n",
    )
    .unwrap();
    let es = SamplerFile::from_source(
        "s.lapsampler",
        "sampler s {\n  kernel { rest : adapt(./f.lapis) }\n}\n".into(),
        tmp.path(),
    )
    .unwrap_err();
    assert_eq!(es.len(), 1);
    assert!(
        es[0]
            .to_string()
            .contains("adapt(): ./f.lapis has nothing to adapt: tag its step size"),
        "{}",
        es[0]
    );
    let e = one_error("sampler s {\n  kernel { rest : adapt(mala(), target_accept = 1.2) }\n}\n");
    assert_eq!(
        e,
        "2:33: target_accept must be a number strictly between 0 and 1"
    );
}

#[test]
fn nuts_under_mix_and_on_inside_a_line() {
    let e = one_error("sampler s {\n  kernel { rest : mix(1: nuts(), 1: rwm()) }\n}\n");
    assert!(e.starts_with("2:26: nuts() cannot sit under mix()"), "{e}");
    let e = one_error("sampler s {\n  kernel { rest : on(block(beta), rwm()) }\n}\n");
    assert!(
        e.starts_with("2:19: on(block(...), ...) cannot be used inside a kernel line"),
        "{e}"
    );
    let e = one_error("sampler s {\n  kernel { rest : mix(0: rwm(), 1: mala()) }\n}\n");
    assert_eq!(e, "2:19: mix() weights must be positive numbers");
    let e = one_error("sampler s {\n  kernel { rest : repeat(0, rwm()) }\n}\n");
    assert_eq!(e, "2:19: repeat(n, ...) needs a whole number n >= 1, got 0");
}

// ---- blocks against the model (D2) ------------------------------------------------

#[test]
fn coverage_is_required() {
    let e = block_error("sampler s {\n  kernel {\n    block(beta) : nuts()\n  }\n}\n");
    assert_eq!(
        e,
        "2:3: parameter(s) `sigma`, `tau`, `theta` are in no block; add them to a block or end with `rest : <kernel>`"
    );
}

#[test]
fn unknown_parameter() {
    let e = block_error(
        "sampler s {\n  kernel {\n    block(gamma) : nuts()\n    rest : rwm()\n  }\n}\n",
    );
    assert_eq!(
        e,
        "3:5: the model has no parameter `gamma`; its parameters are: beta, sigma, tau, theta"
    );
}

#[test]
fn a_parameter_in_two_blocks() {
    let e = block_error("sampler s {\n  kernel {\n    block(beta) : nuts()\n    block(beta, sigma) as x : rwm()\n    rest : rwm()\n  }\n}\n");
    assert_eq!(
        e,
        "4:5: `beta` is already in the block at 3:5; a parameter belongs to one block"
    );
}

#[test]
fn rest_that_covers_nothing() {
    let e = block_error(
        "sampler s {\n  kernel {\n    block(beta, sigma, tau, theta) as all : nuts()\n    rest : rwm()\n  }\n}\n",
    );
    assert_eq!(
        e,
        "4:5: `rest` covers no parameters: every parameter is already in a block"
    );
}

// ---- never re-tune after warmup, for every combinator (Phase 3 review) -----------

/// Six coordinates in two correlated blocks `a` and `b`.
fn coupled_model() -> (std::sync::Arc<dyn crate::target::Target>, Vec<Param>) {
    let mut p = vec![vec![0.0; 6]; 6];
    for (i, row) in p.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = if i == j {
                2.0
            } else {
                0.3 + 0.05 * (i + j) as f64
            };
        }
    }
    let names: Vec<String> = ["a.1", "a.2", "a.3", "b.1", "b.2", "b.3"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    (
        std::sync::Arc::new(crate::target::analytic::Gaussian { precision: p }),
        parameters(&names).unwrap(),
    )
}

fn assert_frozen_after_warmup(src: &str) {
    use crate::runner::{chain_rng, initial_state, Init};
    use crate::state::Evaluator;
    let (target, params) = coupled_model();
    let f = load(src).unwrap_or_else(|e| panic!("{e:#?}"));
    let (warmup, draws) = (400, 300);
    let mut k = f
        .instantiate(&params, target.clone(), warmup, draws)
        .unwrap()
        .kernel;
    let mut ev = Evaluator::new(target.as_ref());
    let mut rng = chain_rng(9, 1);
    let mut st = initial_state(&Init::Radius(2.0), &mut ev, &mut rng).unwrap();
    k.init(&st, &mut ev, &mut rng).unwrap();
    let start = k.tunings();
    for _ in 0..warmup {
        k.step(&mut st, &mut ev, &mut rng).unwrap();
    }
    k.end_warmup().unwrap();
    let frozen = k.tunings();
    for ((path, before), (_, after)) in start.iter().zip(&frozen) {
        if path.contains("adapt/") || path.contains("nuts") {
            assert_ne!(before, after, "{path}: nothing adapted during warmup");
        }
    }
    for i in 0..draws {
        k.step(&mut st, &mut ev, &mut rng).unwrap();
        assert_eq!(
            k.tunings(),
            frozen,
            "{src}\nre-tuned at post-warmup step {i}"
        );
    }
}

#[test]
fn no_combinator_re_tunes_after_warmup() {
    // seq, repeat, adapt of Rust kernels, on (every line), mix with adapt()
    // inside (fewer warmup steps than the schedule expects), a .lapis.
    assert_frozen_after_warmup(
        "sampler s {\n  kernel {\n    block(a) : seq(adapt(mala()), repeat(2, adapt(hmc(steps = 4))))\n    \
         block(b) : mix(1: adapt(rwm()), 2: adapt(./kernels/mala.lapis))\n  }\n}\n",
    );
    // nuts() as a block, beside adapt(); and nuts() under repeat().
    assert_frozen_after_warmup(
        "sampler s {\n  kernel {\n    block(a) : nuts()\n    block(b) : repeat(3, nuts())\n  }\n}\n",
    );
    assert_frozen_after_warmup(
        "sampler s {\n  kernel {\n    block(a) : repeat(2, seq(nuts(), adapt(mala())))\n    rest : adapt(./kernels/rwm.lapis, target_accept = 0.3)\n  }\n}\n",
    );
}

// ---- init { optimize(...) } (extensions E5) -----------------------------------

fn with_init(init: &str) -> String {
    format!("sampler s {{\n  kernel {{ rest : rwm() }}\n  init {{ {init} }}\n}}\n")
}

#[test]
fn optimize_settings_default_and_parse() {
    use crate::optimize::{OptimizeSettings, DEFAULT_OPTIMIZE_ITERATIONS};
    let f = load(&with_init("optimize();")).unwrap();
    assert_eq!(
        f.optimize(),
        Some(OptimizeSettings {
            starts: None,
            iterations: DEFAULT_OPTIMIZE_ITERATIONS,
            restart: true,
            metric: None,
        })
    );
    let f = load(&with_init(
        "optimize(method = lbfgs, starts = 8, iterations = 500, on_failure = error);",
    ))
    .unwrap();
    let o = f.optimize().unwrap();
    assert_eq!((o.starts, o.iterations, o.restart), (Some(8), 500, false));
    assert_eq!(
        o.text(),
        "optimize(method = lbfgs, starts = 8, iterations = 500, on_failure = error)"
    );
    assert_eq!(load(PLAN).unwrap().optimize(), None);
    // B1: metric = hessian, which needs a kernel with a dense metric.
    let with_dense = |init: &str| {
        format!(
            "sampler s {{\n  kernel {{ rest : adapt(./tests/fixtures/hmc_dense.lapis) }}\n  \
             init {{ {init} }}\n}}\n"
        )
    };
    let f = load(&with_dense("optimize(starts = 2); metric = hessian;")).unwrap();
    let o = f.optimize().unwrap();
    assert!(o.metric == Some(crate::optimize::InitMetric::Hessian) && f.uses_hessian());
    assert_eq!(
        o.text(),
        "optimize(method = lbfgs, starts = 2, iterations = 2000, on_failure = restart); metric = hessian"
    );
    let o = load(&with_dense("optimize(); metric = hessian_adapt;"))
        .unwrap()
        .optimize()
        .unwrap();
    assert_eq!(o.metric, Some(crate::optimize::InitMetric::HessianAdapt));
    assert!(o.text().ends_with("; metric = hessian_adapt"));
}

#[test]
fn optimize_errors() {
    for (init, msg) in [
        ("optimize(method = bfgs);", "3:19: `method = bfgs`: the only method is lbfgs"),
        ("optimize(starts = 0);", "3:19: `starts` must be a whole number >= 1, got 0"),
        ("optimize(starts = 2.5);", "3:19: `starts` must be a whole number >= 1, got 2.5"),
        ("optimize(iterations = many);", "3:19: `iterations` must be a whole number >= 1, got many"),
        ("optimize(on_failure = retry);", "3:19: `on_failure = retry`: expected error or restart"),
        (
            "optimize(tolerance = 1);",
            "3:19: unknown optimize setting `tolerance`; expected method, starts, iterations or on_failure",
        ),
        ("optimize(starts = 2, starts = 3);", "3:31: `starts` is given twice"),
        ("optimize(); optimize();", "3:22: `optimize(...)` is given twice in `init { }`"),
        ("", "3:3: `init { }` is empty: write `optimize(...);` or remove it"),
        ("optimize(); colour = blue;", "3:22: unknown init setting `colour`; expected metric"),
        ("optimize(); metric = hessian; metric = hessian;", "3:40: `metric` is given twice in `init { }`"),
    ] {
        assert_eq!(one_error(&with_init(init)), msg, "{init}");
    }
    let e = one_error(&with_init("optimize(starts = )"));
    assert!(e.starts_with("3:28: syntax error"), "{e}");
    let e = one_error(
        "sampler s {\n  kernel { rest : rwm() }\n  init { optimize(); }\n  init { optimize(); }\n}\n",
    );
    assert_eq!(e, "4:3: duplicate `init` block");
}

#[test]
fn chains_and_starts() {
    use crate::optimize::OptimizeSettings;
    use crate::sample::resolve_chains;
    let o = |starts| OptimizeSettings {
        starts,
        iterations: 10,
        restart: false,
        metric: None,
    };
    assert_eq!(resolve_chains(None, None).unwrap(), 4);
    assert_eq!(resolve_chains(Some(2), None).unwrap(), 2);
    assert_eq!(resolve_chains(None, Some(&o(Some(6)))).unwrap(), 6);
    assert_eq!(resolve_chains(Some(6), Some(&o(Some(6)))).unwrap(), 6);
    assert_eq!(resolve_chains(Some(3), Some(&o(None))).unwrap(), 3);
    assert_eq!(resolve_chains(None, Some(&o(None))).unwrap(), 4);
    let e = resolve_chains(Some(4), Some(&o(Some(6))))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("--chains 4 disagrees with the sampler's `optimize(starts = 6)`"),
        "{e}"
    );
    assert!(resolve_chains(Some(0), None).is_err());
}

/// B1 (Q29): `hessian = ...;` in the file, `--hessian` over it, finite
/// differences without either.
#[test]
fn hessian_setting_and_precedence() {
    use crate::model::HessianMode::{Autodiff, FiniteDiff};
    use crate::runner::Sampler;
    let src = |kernel: &str, h: &str| {
        format!("sampler s {{\n  kernel {{ rest : {kernel} }}\n  {h}\n}}\n")
    };
    let probe = "./tests/fixtures/hessian_probe.lapis";
    let sampler = |s: String| Sampler::Composite(std::sync::Arc::new(load(&s).unwrap()));
    // Uses a Hessian.
    let s = sampler(src(probe, "hessian = autodiff;"));
    assert_eq!(s.hessian(), Some(Autodiff));
    assert_eq!(s.resolve_hessian(None).unwrap(), Autodiff);
    assert_eq!(s.resolve_hessian(Some(FiniteDiff)).unwrap(), FiniteDiff);
    let s = sampler(src(probe, "hessian = finite-diff;"));
    assert_eq!(s.resolve_hessian(None).unwrap(), FiniteDiff);
    assert_eq!(s.resolve_hessian(Some(Autodiff)).unwrap(), Autodiff);
    let s = sampler(src(probe, ""));
    assert_eq!(s.hessian(), None);
    assert_eq!(s.resolve_hessian(None).unwrap(), FiniteDiff);
    // Uses none: autodiff is an error that says where it came from.
    let s = sampler(src("rwm()", "hessian = autodiff;"));
    let e = s.resolve_hessian(None).unwrap_err().to_string();
    assert!(
        e.starts_with("`hessian = autodiff;` in s") && e.contains("never calls"),
        "{e}"
    );
    let e = s.resolve_hessian(Some(Autodiff)).unwrap_err().to_string();
    assert!(e.starts_with("--hessian autodiff"), "{e}");
    assert_eq!(s.resolve_hessian(Some(FiniteDiff)).unwrap(), FiniteDiff);
    // Checker errors.
    assert_eq!(
        one_error(&src("rwm()", "hessian = exact;")),
        "3:13: `hessian = exact`: expected finite-diff or autodiff"
    );
    assert_eq!(
        one_error(&src("rwm()", "hessian = autodiff; hessian = autodiff;")),
        "3:23: `hessian = ...;` is given twice"
    );
}

/// JAX step 7: a project depending on the model package `gp` (and the
/// kernel package of [`project`]).
fn model_project() -> (tempfile::TempDir, Project) {
    use laplace::manifest::PackageKind;
    use laplace::resolve::lockfile::{write_lockfile, LockedPackage, Lockfile};
    let (tmp, project) = project();
    let pkg = tmp.path().join("gp");
    std::fs::create_dir_all(pkg.join("models")).unwrap();
    std::fs::write(
        pkg.join("laplace.toml"),
        "name = \"gp\"\nversion = \"0.2.0\"\nkind = \"models\"\nlaplace = \">=0.5\"\n",
    )
    .unwrap();
    std::fs::write(
        pkg.join("models/normal.lapis"),
        "functions {\n  real centre(real mu) { return normal_lpdf(mu | 0, 10); }\n  \
         pub real normal_model(vector y, real mu, real sigma) {\n    \
         return normal_lpdf(y | mu, sigma) + centre(mu);\n  }\n}\n",
    )
    .unwrap();
    let lock_path = project.dir.join("laplace.lock");
    let mut lock = laplace::resolve::lockfile::read_lockfile(&lock_path).unwrap();
    lock.root.push("gp".into());
    lock.packages.push(LockedPackage {
        kind: PackageKind::Models,
        ..LockedPackage::leaf("gp", "0.2.0", "sha256:0", "path+../gp")
    });
    write_lockfile(&lock_path, &Lockfile { ..lock }).unwrap();
    (tmp, project)
}

const MODEL_TARGET: &str = "  target {\n    data { int N; vector[N] y; }\n    \
    parameters { real mu; real<lower=0> sigma; }\n    \
    log_density = gp::normal_model(y, mu, sigma);\n  }\n";

/// S3: a package exports its `pub` functions only; its private helpers
/// still run inside it.
#[test]
fn a_target_cannot_name_a_private_function_of_a_package() {
    let (_tmp, p) = model_project();
    let src = |f: &str| {
        format!(
            "sampler s {{\n  library {{ import gp; }}\n  target {{\n    data {{ int N; vector[N] y; }}\n    \
             parameters {{ real mu; }}\n    log_density = gp::{f}(mu);\n  }}\n  kernel {{ rest : mala(); }}\n}}\n"
        )
    };
    let e = one_error_in(&src("centre"), &p);
    assert_eq!(
        e,
        "6:5: `gp::centre` is private to package `gp` (it is not marked `pub`); its public \
         functions are: normal_model"
    );
    let e = one_error_in(&src("nope"), &p);
    assert_eq!(
        e,
        "6:5: `gp` has no function `nope`; its public functions are: normal_model"
    );
}

#[test]
fn a_target_names_a_function_of_a_model_package() {
    let (_tmp, p) = model_project();
    let f = load_in(
        &format!("sampler s {{\n  library {{ import gp; }}\n{MODEL_TARGET}  kernel {{ rest : mala(); }}\n}}\n"),
        &p,
    )
    .unwrap_or_else(|e| panic!("{e:#?}"));
    let t = f.target.as_ref().expect("a target");
    assert_eq!(t.entry, "normal_model");
    assert_eq!(t.label, "package gp 0.2.0");
    // The package's file is part of what runs (provenance hashes it).
    assert_eq!(t.sources.len(), 1);
    assert_eq!(t.sources[0].0, "gp/models/normal.lapis");
}

#[test]
fn a_model_package_has_no_kernels() {
    let (_tmp, p) = model_project();
    let e = one_error_in(
        &format!(
            "sampler s {{\n  library {{ import gp; }}\n{MODEL_TARGET}  kernel {{ rest : gp::normal_model(); }}\n}}\n"
        ),
        &p,
    );
    assert!(
        e.contains("`gp` is a model package: it has no kernels"),
        "{e}"
    );
}

/// Rough edge 56: one CSV column per stat() name, `accept` excluded (it is
/// accept_stat__), each name once across a composite's kernels.
#[test]
fn stat_names_are_columns_without_accept() {
    let dir = std::env::temp_dir().join(format!("lap-stat-names-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let k = dir.join("walk.lapis");
    std::fs::write(
        &k,
        "kernel walk {\n  step {\n    vector[dim] z = std_normal_rng(dim);\n    \
         stat(\"jump\", norm2(z));\n    stat(\"accept\", 1);\n    move(q + 0.1 * z);\n  }\n}\n",
    )
    .unwrap();
    let file = crate::runner::Sampler::from_arg(k.to_str().unwrap(), &[]).unwrap();
    assert_eq!(file.stat_names(), ["jump"]);
    let s = dir.join("two.lapsampler");
    std::fs::write(
        &s,
        "sampler two {\n  kernel {\n    block(a) : ./walk.lapis;\n    rest : ./walk.lapis;\n  }\n}\n",
    )
    .unwrap();
    let comp = crate::runner::Sampler::from_arg(s.to_str().unwrap(), &[]).unwrap();
    assert_eq!(comp.stat_names(), ["jump"]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `sampler check` on a target file summarizes the target instead of
/// asking for a model to check blocks against.
#[test]
fn check_summarizes_a_target() {
    let dir = std::env::temp_dir().join(format!("lap-check-target-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("m.lapis"),
        "functions {\n  real m(vector y, real mu) {\n    return normal_lpdf(y | mu, 1);\n  }\n}\n",
    )
    .unwrap();
    let s = dir.join("t.lapsampler");
    std::fs::write(
        &s,
        "sampler t {\n  target {\n    data { int<lower=1> N; vector[N] y; }\n    \
         parameters { real mu; }\n    log_density = ./m.lapis::m(y, mu);\n  }\n  \
         kernel { rest : mala(); }\n}\n",
    )
    .unwrap();
    let out = crate::sample::check_sampler(&s, None, None).unwrap();
    assert!(
        out.contains("target: log_density = m(...), 2 data and 1 parameter"),
        "{out}"
    );
    assert!(
        !out.contains("blocks not checked") && !out.contains("does not adapt"),
        "{out}"
    );
    // A batched target names both halves.
    std::fs::write(
        &s,
        "sampler t {\n  target {\n    data { int<lower=1> N; batch(10) { vector[N] y; } }\n    \
         parameters { real mu; }\n    log_prior = ./m.lapis::p(mu);\n    \
         log_likelihood = ./m.lapis::m(y, mu);\n  }\n  kernel { rest : sgld(); }\n}\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("m.lapis"),
        "functions {\n  real p(real mu) { return normal_lpdf(mu | 0, 1); }\n  \
         real m(vector y, real mu) {\n    return normal_lpdf(y | mu, 1);\n  }\n}\n",
    )
    .unwrap();
    let out = crate::sample::check_sampler(&s, None, None).unwrap();
    assert!(
        out.contains("target: log_prior = p(...), log_likelihood = m(...) on batches of 10"),
        "{out}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// 1.0 reads `.lapis` only: a sampler naming a `.lapkernel` file (a kernel
/// line, or a target's function file) is refused with the new name, and so
/// is the file on its own.
#[test]
fn a_lapkernel_file_is_refused_with_its_new_name() {
    let tmp = tempfile::tempdir().unwrap();
    let old = tmp.path().join("old.lapkernel");
    std::fs::copy(format!("{}/rwm.lapis", kernels_dir()), &old).unwrap();
    let refused = |src: &str| {
        let Err(es) = SamplerFile::from_source("s.lapsampler", src.to_string(), tmp.path()) else {
            panic!("a .lapkernel file was read");
        };
        let text: Vec<String> = es.iter().map(|e| e.to_string()).collect();
        let text = text.join("\n");
        assert!(text.contains("s.lapsampler:"), "{text}");
        assert!(text.contains("rename the file to old.lapis"), "{text}");
    };
    refused("sampler s {\n  kernel { rest : ./old.lapkernel }\n}\n");
    refused(
        "sampler s {\n  kernel { rest : rwm() }\n  target {\n    data { int N; vector[N] y; }\n    \
         parameters { real mu; }\n    log_density = ./old.lapkernel::f(y, mu);\n  }\n}\n",
    );
    let e = crate::runner::Sampler::from_arg(old.to_str().unwrap(), &[])
        .err()
        .unwrap();
    assert!(
        e.to_string().contains("rename the file to old.lapis"),
        "{e}"
    );
    // A kernel that needs the functions of an old file beside it.
    let k = tmp.path().join("k.lapis");
    std::fs::write(
        &k,
        "kernel k {\n  step {\n    vector[dim] z = shift(q);\n    propose(z);\n  }\n}\n",
    )
    .unwrap();
    let e = crate::runner::Sampler::from_arg(k.to_str().unwrap(), &[])
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("old.lapkernel (rename it to .lapis)"), "{e}");
}

/// S3: `laplace doc` shows what a model package exports: its `pub`
/// functions, with signatures written without `pub`.
#[test]
fn laplace_doc_shows_only_the_public_functions_of_a_model_package() {
    let (_tmp, p) = model_project();
    let overview = laplace_sampler_syntax::symbols::doc("gp", &p).unwrap();
    assert!(overview.contains("normal_model"), "{overview}");
    assert!(!overview.contains("centre"), "{overview}");
    let one = laplace_sampler_syntax::symbols::doc("gp::normal_model", &p).unwrap();
    assert!(
        one.contains("  real normal_model(vector y, real mu, real sigma)\n"),
        "{one}"
    );
    let e = laplace_sampler_syntax::symbols::doc("gp::centre", &p)
        .unwrap_err()
        .to_string();
    assert_eq!(
        e,
        "`gp` 0.2.0 keeps `centre` private (it is not marked `pub`); its public functions \
         are: normal_model"
    );
}
