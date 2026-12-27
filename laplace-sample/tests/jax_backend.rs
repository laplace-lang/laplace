//! JAX step 2: kernels compiled to Python for the laplace-jax runtime.
//!
//! The tests that run Python are ignored by default (like the BridgeStan
//! ones). They need `LAPLACE_PYTHON` pointing at a Python with `jax`:
//!
//!   LAPLACE_PYTHON=laplace-jax/.venv/bin/python \
//!     cargo test -p laplace-sample --test jax_backend -- --ignored

use std::path::{Path, PathBuf};
use std::process::Command;

use laplace_sampler_syntax::lapis::builtins::Registry;
use laplace_sampler_syntax::lapis::file::LapisFile;
use laplace_sampler_syntax::lapis::jax_emit::{self, LOWERED};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// The kernel at `src_path`, marked `: jax`, with every growable array
/// given a capacity of 2000 (the fixtures predate capacities): see
/// [`emit_marked_src`].
fn emit_marked(src_path: &Path) -> Result<String, String> {
    let src = std::fs::read_to_string(src_path)
        .unwrap()
        .replace("array[] ", "array[<= 2000] ");
    let name = src_path.file_stem().unwrap().to_string_lossy();
    emit_marked_src(&name, &src)
}

/// `src` with `kernel <name>` marked `: jax`, written to a scratch
/// directory of its own; then checked and emitted.
fn emit_marked_src(name: &str, src: &str) -> Result<String, String> {
    let marked = regex_mark(src);
    // One file per call: the tests run in parallel and emit the same kernels.
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("jax_kernels_{}_{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(format!("{name}.lapis"));
    std::fs::write(&p, marked).unwrap();
    let f = LapisFile::load(&p).map_err(|e| format!("{e:#}"))?;
    let c = f.check(None).map_err(|e| format!("{e:#}"))?;
    jax_emit::emit(&c, &Registry::standard(), &format!("{name}.lapis")).map_err(|es| {
        es.iter()
            .map(|e| e.message.clone())
            .collect::<Vec<_>>()
            .join("\n")
    })
}

fn regex_mark(src: &str) -> String {
    src.lines()
        .map(|l| match l.strip_prefix("kernel ") {
            Some(rest) if !rest.contains(" : jax") => {
                let (name, tail) = rest.split_once(' ').unwrap_or((rest, ""));
                format!("kernel {name} : jax {tail}")
            }
            _ => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

const KERNELS: &[&str] = &[
    "kernels/mala",
    "kernels/rwm",
    "tests/fixtures/am_dense",
    "tests/fixtures/am_diag",
    "tests/fixtures/broken_mala",
    "tests/fixtures/demcz",
    "tests/fixtures/ghmc",
    "tests/fixtures/hessian_probe",
    "tests/fixtures/hmc_dense",
    "tests/fixtures/hmc_dense_jitter",
    "tests/fixtures/hmc_energy",
    "tests/fixtures/hmc_diag",
    "tests/fixtures/hmc_diag_jitter",
    "tests/fixtures/mclmc",
    "tests/fixtures/smmala_softabs",
];

fn kernel_path(k: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("{k}.lapis"))
}

/// The runtime is released at the compiler's version: emitted modules ask
/// for exactly that (MAJOR.MINOR).
#[test]
fn the_runtime_has_the_compiler_version() {
    let py = std::fs::read_to_string(repo().join("laplace-jax/pyproject.toml")).unwrap();
    let want = format!("\nversion = \"{}\"\n", jax_emit::RUNTIME_VERSION);
    assert!(
        py.contains(&want),
        "laplace-jax/pyproject.toml lacks {want:?}"
    );
    let v =
        std::fs::read_to_string(repo().join("laplace-jax/src/laplace_jax/_version.py")).unwrap();
    assert!(v.contains(&format!("__version__ = \"{}\"", jax_emit::RUNTIME_VERSION)));
}

/// Every kernel the repository ships that passes `: jax` lowers.
#[test]
fn the_shipped_kernels_lower() {
    for k in KERNELS {
        if let Err(e) = emit_marked(&kernel_path(k)) {
            panic!("{k}: {e}");
        }
    }
    let py = emit_marked(&kernel_path("tests/fixtures/mclmc")).unwrap();
    assert!(py.contains("\nTRAJECTORY_LENGTH = (\"L\", 0.4)\n"), "{py}");
}

fn python() -> String {
    std::env::var("LAPLACE_PYTHON")
        .expect("set LAPLACE_PYTHON to a Python with jax (see the top of this file)")
}

/// `(succeeded, stdout, stderr)`.
fn try_python(script: &str, args: &[&str]) -> (bool, String, String) {
    let out = Command::new(python())
        .arg("-c")
        .arg(script)
        .args(args)
        .env("PYTHONPATH", repo().join("laplace-jax/src"))
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn run_python(script: &str, args: &[&str]) -> String {
    let (ok, out, err) = try_python(script, args);
    assert!(ok, "python failed:\n{out}{err}");
    out
}

#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_runtime_implements_exactly_the_lowered_builtins() {
    let got = run_python(
        "import laplace_jax.builtins as b; print('\\n'.join(b.__all__))",
        &[],
    );
    let got: Vec<&str> = got.lines().collect();
    let mut want = LOWERED.to_vec();
    want.sort();
    assert_eq!(got, want);
}

/// Each shipped kernel, compiled, samples a Gaussian with variances
/// 1..4 correctly on 128 chains at once (`broken_mala` is wrong on
/// purpose, and stays wrong).
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_compiled_kernels_sample_correctly() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_modules");
    std::fs::create_dir_all(&dir).unwrap();
    for k in KERNELS {
        let py = emit_marked(&kernel_path(k)).unwrap();
        let name = Path::new(k)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        std::fs::write(dir.join(format!("k_{name}.py")), py).unwrap();
    }
    let script = r#"
import sys, importlib
import jax, jax.numpy as jnp
import laplace_jax
from laplace_jax.run import sample, random_inits
sys.path.insert(0, sys.argv[1])
def logdensity(x):
    return -0.5 * jnp.sum(x * x / jnp.arange(1, x.shape[0] + 1))
for name in sys.argv[2:]:
    k = importlib.import_module("k_" + name)
    r = sample(k, logdensity, random_inits(jax.random.key(1), 128, 4), seed=3,
               num_warmup=300, num_draws=600)
    d = r.draws.reshape(-1, 4)
    print(name, " ".join("%.4f" % x for x in d.mean(0)), " ".join("%.4f" % x for x in d.var(0)))
"#;
    let names: Vec<String> = KERNELS
        .iter()
        .map(|k| {
            Path::new(k)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string()
        })
        .collect();
    let mut args = vec![dir.to_str().unwrap()];
    args.extend(names.iter().map(String::as_str));
    let out = run_python(script, &args);
    for line in out.lines() {
        let mut it = line.split_whitespace();
        let name = it.next().unwrap();
        let x: Vec<f64> = it.map(|v| v.parse().unwrap()).collect();
        let (mean, var) = x.split_at(4);
        let ok = mean.iter().all(|m| m.abs() < 0.15)
            && var
                .iter()
                .enumerate()
                .all(|(i, v)| (v / (i + 1) as f64 - 1.0).abs() < 0.12);
        if name == "broken_mala" {
            assert!(!ok, "broken_mala should be biased: {line}");
        } else {
            assert!(ok, "{line}");
        }
    }
    assert_eq!(out.lines().count(), KERNELS.len());
}

/// Adaptation is the same algorithm on both backends: on a Gaussian whose
/// scales span four orders of magnitude, the adapted step size and the
/// acceptance rate after warmup agree (averaged over chains; the draws
/// themselves differ, the generators do), and the metric finds the scales.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn adaptation_matches_the_rust_backend() {
    use laplace_sample::adapt::Adapt;
    use laplace_sample::kernel::{InvMetric, Kernel};
    use laplace_sample::lapis::kernel::{InterpretedKernel, LapisFile as RustFile};
    use laplace_sample::runner::{chain_rng, run_chain, Init};
    use laplace_sample::target::analytic::DiagGaussian;
    use std::sync::Arc;

    const SD: [f64; 5] = [1.0, 10.0, 100.0, 0.1, 3.0];
    const WARMUP: u64 = 1000;
    const DRAWS: u64 = 1000;
    let kernels = ["kernels/rwm", "kernels/mala", "tests/fixtures/hmc_diag"];

    // Rust: 24 chains each.
    let target = DiagGaussian {
        mu: vec![0.0; 5],
        sd: SD.to_vec(),
    };
    let mut rust = vec![];
    for k in kernels {
        let file = Arc::new(RustFile::load(&kernel_path(k)).unwrap());
        let (mut eps, mut acc, mut metric) = (0.0, 0.0, vec![0.0; 5]);
        let chains = 24;
        for c in 0..chains {
            let inner = InterpretedKernel::new(file.clone(), 5, &[]).unwrap();
            let mut kern = Adapt::new(Box::new(inner), None, WARMUP).unwrap();
            let mut a = vec![];
            run_chain(
                &target,
                &mut kern,
                &Init::Radius(2.0),
                WARMUP,
                DRAWS,
                &mut chain_rng(77, c + 1),
                |_| Ok(()),
                |_, i, _| {
                    a.push(i.accept_prob.unwrap_or(f64::NAN));
                    Ok(())
                },
            )
            .unwrap();
            let t = kern.tuning();
            eps += t.step_size.unwrap() / chains as f64;
            acc += a.iter().sum::<f64>() / a.len() as f64 / chains as f64;
            let Some(InvMetric::Diag(m)) = t.inv_metric else {
                panic!("{k}: no metric")
            };
            for (s, v) in metric.iter_mut().zip(m) {
                *s += v / chains as f64;
            }
        }
        rust.push((eps, acc, metric));
    }

    // JAX: 64 chains each.
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_adapt");
    std::fs::create_dir_all(&dir).unwrap();
    let mut names = vec![];
    for k in kernels {
        let name = Path::new(k)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        std::fs::write(
            dir.join(format!("a_{name}.py")),
            emit_marked(&kernel_path(k)).unwrap(),
        )
        .unwrap();
        names.push(name);
    }
    let script = r#"
import sys, importlib
import jax, jax.numpy as jnp
import laplace_jax
from laplace_jax.run import sample, random_inits
sys.path.insert(0, sys.argv[1])
sd = jnp.array([1.0, 10.0, 100.0, 0.1, 3.0])
def logdensity(x):
    return -0.5 * jnp.sum((x / sd) ** 2)
for name in sys.argv[2:]:
    k = importlib.import_module("a_" + name)
    r = sample(k, logdensity, random_inits(jax.random.key(1), 64, 5), seed=5,
               num_warmup=1000, num_draws=1000)
    m = r.tuning[k.METRIC].mean(0)
    print(name, float(r.tuning[k.STEP_SIZE].mean()), float(r.accept_prob.mean()),
          " ".join("%.6g" % x for x in m))
"#;
    let mut args = vec![dir.to_str().unwrap()];
    args.extend(names.iter().map(String::as_str));
    let out = run_python(script, &args);
    for ((line, (eps, acc, metric)), k) in out.lines().zip(&rust).zip(kernels) {
        let x: Vec<f64> = line
            .split_whitespace()
            .skip(1)
            .map(|v| v.parse().unwrap())
            .collect();
        let report = format!("{k}: rust eps {eps:.4} acc {acc:.3} metric {metric:.3?}; jax {line}");
        eprintln!("{report}");
        assert!((x[0] / eps - 1.0).abs() < 0.1, "step size: {report}");
        assert!((x[1] - acc).abs() < 0.04, "acceptance: {report}");
        for (j, v) in x[2..].iter().enumerate() {
            // Window estimates from autocorrelated draws are noisy (RWM most).
            assert!((v / metric[j] - 1.0).abs() < 0.3, "metric: {report}");
            assert!(
                (v / (SD[j] * SD[j]) - 1.0).abs() < 0.5,
                "metric scale: {report}"
            );
        }
    }
    assert_eq!(out.lines().count(), kernels.len());
}

/// The warmup windows are computed in Python: exactly Stan's, as in Rust.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_warmup_windows_match_the_rust_backend() {
    use laplace_sample::adapt::Schedule;
    let warmups = [
        0u64, 1, 19, 20, 21, 100, 149, 150, 151, 300, 1000, 1234, 5000,
    ];
    let script = r#"
import sys
from laplace_jax.adapt import stan_schedule
for w in sys.argv[1:]:
    s = stan_schedule(int(w))
    print(s.init_buffer, s.term_buffer, *s.window_ends)
"#;
    let args: Vec<String> = warmups.iter().map(u64::to_string).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run_python(script, &args);
    for (line, w) in out.lines().zip(warmups) {
        let s = Schedule::stan(w);
        let mut want = vec![s.init_buffer, s.term_buffer];
        want.extend(&s.window_ends);
        let want: Vec<String> = want.iter().map(u64::to_string).collect();
        assert_eq!(line.trim(), want.join(" "), "warmup {w}");
    }
    assert_eq!(out.lines().count(), warmups.len());
}

/// A run-time error stops the run with the Rust backend's message, the
/// place in the kernel, the chain and the iteration: here an archive whose
/// capacity is too small.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn a_full_array_stops_the_run() {
    let src = std::fs::read_to_string(kernel_path("tests/fixtures/demcz"))
        .unwrap()
        .replace("array[] ", "array[<= 10 * dim + 5] ");
    let py = emit_marked_src("demcz", &src).unwrap();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_full");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("small_demcz.py"), py).unwrap();
    let script = r#"
import sys
import jax, jax.numpy as jnp
import laplace_jax
from laplace_jax.run import sample, random_inits
sys.path.insert(0, sys.argv[1])
import small_demcz
sample(small_demcz, lambda x: -0.5 * jnp.sum(x * x), random_inits(jax.random.key(1), 4, 2),
       seed=1, num_warmup=50, num_draws=10)
"#;
    let (ok, _, err) = try_python(script, &[dir.to_str().unwrap()]);
    assert!(!ok);
    let last = err.lines().last().unwrap_or("");
    assert!(
        last.contains("ChainError: kernel `demcz`")
            && last.contains("chain 1, iteration 6 (warmup)")
            && last.contains("demcz.lapis:35:")
            && last.contains("append(): `archive` is full"),
        "{err}"
    );
}

/// `break` and `continue` in `for` and `while` loops, nested, compute the
/// same values on both backends.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn loops_with_break_and_continue_match_the_rust_backend() {
    use laplace_sample::kernel::Kernel;
    use laplace_sample::lapis::kernel::{InterpretedKernel, LapisFile as RustFile};
    use laplace_sample::runner::{chain_rng, run_chain, Init};
    use laplace_sample::target::analytic::DiagGaussian;
    use std::sync::Arc;

    let src = "kernel loops {
  step {
    real s = 0;
    for (i in 1:10) {
      if (i == 3) continue;
      s += i;
      if (s > 20) break;
      s += 0.5;
    }
    real w = 0;
    int j = 0;
    while (j < 50) {
      j += 1;
      if (j % 2 == 0) continue;
      for (k in 1:j) {
        if (k > 3) break;
        w += k * j;
      }
      if (w > 200) break;
    }
    stat(\"s\", s);
    stat(\"w\", w);
    stat(\"j\", j);
    propose(q, 0);
  }
}
";
    // Rust.
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_loops");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("loops.lapis");
    std::fs::write(&path, src).unwrap();
    let mut k = InterpretedKernel::new(Arc::new(RustFile::load(&path).unwrap()), 2, &[]).unwrap();
    let mut rust = vec![];
    run_chain(
        &DiagGaussian::std_normal(2),
        &mut k as &mut dyn Kernel,
        &Init::Radius(2.0),
        0,
        1,
        &mut chain_rng(1, 1),
        |_| Ok(()),
        |_, i, _| {
            rust = i.stats.iter().map(|(_, v)| *v).collect();
            Ok(())
        },
    )
    .unwrap();

    // JAX.
    std::fs::write(
        dir.join("k_loops.py"),
        emit_marked_src("loops", src).unwrap(),
    )
    .unwrap();
    let script = r#"
import sys
import jax, jax.numpy as jnp
import laplace_jax
from laplace_jax.run import sample
sys.path.insert(0, sys.argv[1])
import k_loops
r = sample(k_loops, lambda x: -0.5 * jnp.sum(x * x), jnp.zeros((1, 2)), seed=1,
           num_warmup=0, num_draws=1)
print(*(float(r.stats[n][0, 0]) for n in ("s", "w", "j")))
"#;
    let out = run_python(script, &[dir.to_str().unwrap()]);
    let jax: Vec<f64> = out.split_whitespace().map(|v| v.parse().unwrap()).collect();
    assert_eq!(
        rust,
        vec![27.5, 211.0, 11.0],
        "the expected values themselves"
    );
    assert_eq!(jax, rust);
}

// ---- the CLI: `laplace-sample sample --backend jax` -----------------------------

fn cli_dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("jax_cli_{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(
        d.join("gauss.py"),
        "import jax.numpy as jnp\nPARAM_NAMES = [\"a\", \"b\"]\nSD = jnp.array([1.0, 10.0])\n\
         def logdensity(x):\n    return -0.5 * jnp.sum((x / SD) ** 2)\n",
    )
    .unwrap();
    d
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

/// What the JAX backend refuses, before any Python runs.
#[test]
fn the_jax_cli_refuses_what_it_cannot_do() {
    let d = cli_dir("refuse");
    // A kernel that does not declare float32 (the shipped mala does).
    let mala = std::fs::read_to_string(repo().join("laplace-sample/kernels/mala.lapis"))
        .unwrap()
        .replace("kernel mala : jax(float32) {", "kernel mala : jax {");
    std::fs::write(d.join("mala64.lapis"), mala).unwrap();
    let fixture = kernel_path("tests/fixtures/hmc_diag");
    let fixture = fixture.to_str().unwrap();
    for (args, want) in [
        (vec!["sample", "--backend", "jax"], "needs a target"),
        (
            vec![
                "sample",
                "m.stan",
                "--backend",
                "jax",
                "--target",
                "gauss.py:logdensity",
            ],
            "not both",
        ),
        (
            vec!["sample", "m.stan", "--target", "gauss.py:logdensity"],
            "--target is for --backend jax",
        ),
        (
            vec![
                "sample",
                "--backend",
                "jax",
                "--target",
                "gauss.py:logdensity",
            ],
            "the default sampler, nuts, does not run on the JAX backend",
        ),
        (
            vec![
                "sample",
                "--backend",
                "jax",
                "--target",
                "gauss.py:logdensity",
                "--sampler",
                "hmc",
            ],
            "`hmc` does not run on the JAX backend yet",
        ),
        (
            vec![
                "sample",
                "--backend",
                "jax",
                "--target",
                "gauss.py:logdensity",
                "--sampler",
                fixture,
            ],
            "is not marked for the JAX backend",
        ),
        (
            vec![
                "sample",
                "--backend",
                "jax",
                "--target",
                "missing.py:f",
                "--sampler",
                "mala",
            ],
            "missing.py does not exist",
        ),
        (
            vec![
                "sample",
                "--backend",
                "jax",
                "--target",
                "gauss.py:logdensity",
                "--sampler",
                "mala",
                "--parallel-chains",
                "2",
            ],
            "--parallel-chains means nothing",
        ),
        (
            vec![
                "sample",
                "--backend",
                "jax",
                "--target",
                "gauss.py:logdensity",
                "--sampler",
                "mala",
                "--data",
                "d.json",
            ],
            "--data does not apply",
        ),
        (
            vec![
                "sample",
                "--backend",
                "jax",
                "--target",
                "gauss.py:logdensity",
                "--sampler",
                "mala64.lapis",
                "--precision",
                "float32",
            ],
            "kernel `mala` runs in float64 only",
        ),
        (
            vec!["sample", "m.stan", "--precision", "float32"],
            "--precision is for --backend jax",
        ),
    ] {
        let (ok, _, err) = cli(&d, &args);
        assert!(!ok && err.contains(want), "{args:?}: {err}");
    }
}

/// A JAX run writes one CSV per chain with the CPU backend's columns and
/// header, plus a `laplace_backend` line; the same seed gives the same
/// bytes; `--thin` keeps every n-th draw.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_jax_cli_writes_cmdstan_csvs() {
    let d = cli_dir("csv");
    let run = |out: &str, extra: &[&str]| {
        let mut args = vec![
            "sample",
            "--backend",
            "jax",
            "--target",
            "gauss.py:logdensity",
            "--sampler",
            "mala",
            "--chains",
            "8",
            "--seed",
            "11",
            "--warmup",
            "300",
            "--draws",
            "200",
            "--output-dir",
            out,
        ];
        args.extend(extra);
        let (ok, stdout, err) = cli(&d, &args);
        assert!(ok, "{err}");
        stdout
    };
    let printed = run("a", &[]);
    assert_eq!(printed.lines().count(), 8);
    assert!(printed.lines().next().unwrap().ends_with("gauss-1.csv"));
    run("b", &[]);
    for c in 1..=8 {
        let a = std::fs::read(d.join(format!("a/gauss-{c}.csv"))).unwrap();
        let b = std::fs::read(d.join(format!("b/gauss-{c}.csv"))).unwrap();
        assert!(a == b, "chain {c}: not byte-identical");
    }
    let text = std::fs::read_to_string(d.join("a/gauss-1.csv")).unwrap();
    for want in [
        "# model = gauss_model\n",
        "# num_samples = 200\n# num_warmup = 300\n",
        "# metric = diag_e\n# id = 1\n# seed = 11\n",
        &format!("# laplace_kernel_rest = mala {} sha256:", jax_emit::RUNTIME_VERSION),
        "# laplace_backend = jax (jax ",
        "\nlp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,divergent__,energy__,n_grad__,n_logp__,a,b\n# Adaptation terminated\n# Step size = ",
        "# Diagonal elements of inverse mass matrix:\n# ",
    ] {
        assert!(text.contains(want), "missing {want:?} in\n{}", &text[..1200.min(text.len())]);
    }
    let rows: Vec<&str> = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .collect();
    assert_eq!(rows.len(), 200);
    assert!(rows.iter().all(|r| r.split(',').count() == 11));
    // MALA: one gradient (with its density) per iteration, nothing else.
    let counts = |r: &str| -> (String, String) {
        let c: Vec<&str> = r.split(',').collect();
        (c[7].to_string(), c[8].to_string())
    };
    assert!(
        rows.iter().all(|r| counts(r) == ("1".into(), "0".into())),
        "{}",
        rows[0]
    );
    run("t", &["--thin", "7"]);
    let thinned = std::fs::read_to_string(d.join("t/gauss-1.csv")).unwrap();
    let rows: Vec<&str> = thinned
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .collect();
    assert_eq!(rows.len(), 29);
    // A kept row carries the cost of the iterations thinning dropped
    // before it, as on the CPU backend.
    assert_eq!(counts(rows[0]).0, "1");
    assert!(rows[1..].iter().all(|r| counts(r).0 == "7"));
}

/// An error inside the run comes back as the CLI's error, with the place
/// in the kernel, the chain and the iteration.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_jax_cli_reports_errors_from_the_run() {
    let d = cli_dir("err");
    let src = std::fs::read_to_string(kernel_path("tests/fixtures/demcz"))
        .unwrap()
        .replace("array[] ", "array[<= 10 * dim + 3] ");
    std::fs::write(d.join("demcz.lapis"), regex_mark(&src)).unwrap();
    let (ok, _, err) = cli(
        &d,
        &[
            "sample",
            "--backend",
            "jax",
            "--target",
            "gauss.py:logdensity",
            "--sampler",
            "demcz.lapis",
            "--chains",
            "2",
            "--seed",
            "1",
            "--output-dir",
            "o",
        ],
    );
    assert!(!ok);
    let last = err.lines().last().unwrap();
    assert!(
        last.starts_with("error: kernel `demcz`")
            && last.contains("chain 1, iteration 4 (warmup)")
            && last.contains("append(): `archive` is full"),
        "{err}"
    );
}

/// What stops a run on the CPU backend stops it on JAX, at the same place:
/// indices, declared bounds, integer division by zero.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_jax_cli_checks_what_the_cpu_backend_checks() {
    let d = cli_dir("checks");
    let run = |name: &str, kernel: &str| {
        std::fs::write(d.join(format!("{name}.lapis")), kernel).unwrap();
        cli(
            &d,
            &[
                "sample",
                "--backend",
                "jax",
                "--target",
                "gauss.py:logdensity",
                "--sampler",
                &format!("{name}.lapis"),
                "--chains",
                "1",
                "--warmup",
                "2",
                "--draws",
                "2",
                "--output-dir",
                name,
            ],
        )
    };
    for (name, body, want) in [
        (
            "read",
            "real s = q[n]; move(q + s);",
            "1:71: `q`: index out of range",
        ),
        (
            "write",
            "vector[dim] v = q; v[n] = 1; move(v);",
            "1:81: `v`: index out of range",
        ),
        (
            "slice",
            "real s = sum(q[2:n]); move(q + s);",
            "1:75: `q`: index out of range",
        ),
        ("func", "move(q + pick(q, n));", "`v`: index out of range"),
        (
            "bound",
            "real<lower=0> s = -1.0 * n; move(q + s);",
            "`s` must be >= 0",
        ),
        (
            "divide",
            "int h = dim / (n - 3); move(q + h);",
            "integer division by zero",
        ),
        (
            "literal",
            "int h = dim / 0; move(q + h);",
            "integer division by zero",
        ),
    ] {
        let k = if name == "func" {
            format!(
                "kernel {name} : jax {{ functions {{ real pick(vector v, int i) {{ return v[i]; }} }} \
                 tuning {{ int n = 3; }} step {{ {body} }} }}\n"
            )
        } else {
            let head = format!("kernel {name} : jax {{ tuning {{ int n = 3; }} step {{ ");
            format!("{head:<61}{body} }} }}\n")
        };
        let (ok, _, err) = run(name, &k);
        let last = err.lines().last().unwrap_or_default();
        assert!(
            !ok && last.contains("iteration 1 (warmup)"),
            "{name}: {err}"
        );
        assert!(last.contains(want), "{name}: {last}");
    }
    // What is not used is not checked, as on the CPU, where the other side
    // of `&&` or `? :` is not evaluated.
    let (ok, _, err) = run(
        "unused",
        "kernel unused : jax { tuning { int n = 3; } step { real s = n <= dim && q[n] > 0; \
         s += n <= dim ? q[n] : 0; if (n <= dim) s += q[n]; vector[dim] z = q; z[2:1] = q[2:1]; \
         move(z * 0.5 + 0 * s); } }\n",
    );
    assert!(ok, "{err}");
}

/// `stat()` values are columns after the diagnostics, NaN where a step
/// reported none, and a second run uses the first one's compiled programs.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_jax_cli_writes_stat_columns_and_keeps_compiled_programs() {
    let d = cli_dir("stats");
    std::fs::write(
        d.join("st.lapis"),
        "kernel st : jax { step { stat(\"two\", inv_logit(0) + 1.5); \
         if (iteration % 2 == 0) stat(\"even\", iteration); move(q * 0.5); } }\n",
    )
    .unwrap();
    let run = |out: &str| {
        let (ok, _, err) = cli(
            &d,
            &[
                "sample",
                "--backend",
                "jax",
                "--target",
                "gauss.py:logdensity",
                "--sampler",
                "st.lapis",
                "--chains",
                "1",
                "--warmup",
                "2",
                "--draws",
                "2",
                "--seed",
                "1",
                "--output-dir",
                out,
            ],
        );
        assert!(ok, "{err}");
        std::fs::read_to_string(d.join(out).join("gauss-1.csv")).unwrap()
    };
    let compiled = || {
        let mut names = vec![];
        for cpu in std::fs::read_dir(d.join("cache/compiled")).unwrap() {
            for f in std::fs::read_dir(cpu.unwrap().path()).unwrap() {
                names.push(f.unwrap().file_name());
            }
        }
        names.sort();
        names
    };
    let text = run("a");
    assert!(
        text.contains(",n_grad__,n_logp__,stat_even__,stat_two__,a,b\n"),
        "{text}"
    );
    let rows: Vec<Vec<&str>> = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .map(|l| l.split(',').collect())
        .collect();
    assert_eq!(rows[0][9..11], ["NaN", "2"]);
    assert_eq!(rows[1][9..11], ["4", "2"]);
    let first = compiled();
    assert!(!first.is_empty());
    assert_eq!(run("b"), text);
    assert_eq!(compiled(), first, "the second run compiled again");
}

/// `n_grad__` / `n_logp__` / `n_hess__`: every kernel costs, per saved
/// iteration, what it costs on the Rust backend. The CPU backend's cache
/// makes a second evaluation at a point it has seen free; the JAX emitter
/// reuses what it can prove known instead (the target at `q`, at an
/// evaluated proposal, through a stepping loop; the Hessian at `q`).
/// Kernels match to 5% (costs that depend on the draws match on average),
/// except the listed ones, where JAX does less, for the reason given.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn evaluation_counts_match_the_rust_backend() {
    use laplace_sample::adapt::Adapt;
    use laplace_sample::kernel::Kernel;
    use laplace_sample::lapis::kernel::{InterpretedKernel, LapisFile as RustFile};
    use laplace_sample::runner::{chain_rng, run_chain, Init};
    use laplace_sample::target::analytic::DiagGaussian;
    use std::sync::Arc;

    const WARMUP: u64 = 300;
    const DRAWS: u64 = 600;
    let target = DiagGaussian {
        mu: vec![0.0; 4],
        sd: (1..=4).map(|i| (i as f64).sqrt()).collect(),
    };
    let names: Vec<String> = KERNELS
        .iter()
        .map(|k| {
            Path::new(k)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string()
        })
        .collect();

    let mut rust = vec![];
    for k in KERNELS {
        let file = Arc::new(RustFile::load(&kernel_path(k)).unwrap());
        let mut sum = [0.0; 3];
        let chains = 8;
        for c in 0..chains {
            let inner = InterpretedKernel::new(file.clone(), 4, &[]).unwrap();
            // A kernel with nothing to adapt runs as it is (as JAX does).
            let mut kern: Box<dyn Kernel> =
                if inner.tuning().step_size.is_some() || inner.tuning().inv_metric.is_some() {
                    Box::new(Adapt::new(Box::new(inner), None, WARMUP).unwrap())
                } else {
                    Box::new(inner)
                };
            run_chain(
                &target,
                kern.as_mut(),
                &Init::Radius(2.0),
                WARMUP,
                DRAWS,
                &mut chain_rng(5, c + 1),
                |_| Ok(()),
                |_, i, _| {
                    sum[0] += i.n_grad as f64;
                    sum[1] += i.n_logp as f64;
                    sum[2] += i.n_hess as f64;
                    Ok(())
                },
            )
            .unwrap();
        }
        rust.push(sum.map(|s| s / (chains * DRAWS) as f64));
    }

    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_counts");
    std::fs::create_dir_all(&dir).unwrap();
    for (k, name) in KERNELS.iter().zip(&names) {
        let py = emit_marked(&kernel_path(k)).unwrap();
        std::fs::write(dir.join(format!("k_{name}.py")), py).unwrap();
    }
    let script = r#"
import sys, importlib
import jax, jax.numpy as jnp
import laplace_jax
from laplace_jax.run import sample, random_inits
sys.path.insert(0, sys.argv[1])
def logdensity(x):
    return -0.5 * jnp.sum(x * x / jnp.arange(1, x.shape[0] + 1))
for name in sys.argv[2:]:
    k = importlib.import_module("k_" + name)
    r = sample(k, logdensity, random_inits(jax.random.key(1), 32, 4), seed=3,
               num_warmup=300, num_draws=600)
    m = r.counts.reshape(-1, 3).astype(float).mean(0)
    print(name, " ".join("%.4f" % x for x in m))
"#;
    let mut args = vec![dir.to_str().unwrap()];
    args.extend(names.iter().map(String::as_str));
    let out = run_python(script, &args);
    assert_eq!(out.lines().count(), KERNELS.len(), "{out}");
    // Where JAX is cheaper. A gradient evaluation includes the density.
    const CHEAPER: &[(&str, &str)] = &[
        (
            "broken_mala",
            "Rust evaluates the density at the proposal, then the gradient only if it is \
             accepted; JAX evaluates both at once",
        ),
        (
            "ghmc",
            "Rust's 4-point cache loses q during a 5-step leapfrog and evaluates it again \
             on rejection",
        ),
        (
            "smmala_softabs",
            "Rust evaluates the density at the proposal again after its Hessian there",
        ),
    ];
    let mut report = String::new();
    let mut bad = false;
    for (line, (name, want)) in out.lines().zip(names.iter().zip(&rust)) {
        let mut it = line.split_whitespace();
        assert_eq!(it.next(), Some(name.as_str()));
        let got: Vec<f64> = it.map(|v| v.parse().unwrap()).collect();
        let same = got
            .iter()
            .zip(want)
            .all(|(g, w)| (g - w).abs() <= 0.05 * w.abs().max(1.0));
        let why = CHEAPER.iter().find(|(k, _)| k == name).map(|(_, w)| *w);
        let ok = match why {
            None => same,
            Some(_) => {
                let eps = 1e-9;
                !same
                    && got[0] <= want[0] + want[1] + eps
                    && got[0] + got[1] <= want[0] + want[1] + eps
                    && got[2] <= want[2] + eps
            }
        };
        bad |= !ok;
        report.push_str(&format!(
            "{} {name}: jax {got:?} rust {want:.4?}{}\n",
            if ok { "  " } else { "!!" },
            why.map_or(String::new(), |w| format!(" (cheaper: {w})"))
        ));
    }
    assert!(!bad, "per-iteration evaluations differ:\n{report}");
    eprintln!("{report}");
}

/// `--precision float32` with a kernel that allows it: a float32 run,
/// recorded in the header, values printed as the float32s they are.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_jax_cli_runs_float32_when_asked() {
    let d = cli_dir("f32");
    let (ok, _, err) = cli(
        &d,
        &[
            "sample",
            "--backend",
            "jax",
            "--target",
            "gauss.py:logdensity",
            "--sampler",
            "rwm",
            "--chains",
            "4",
            "--seed",
            "5",
            "--warmup",
            "200",
            "--draws",
            "300",
            "--precision",
            "float32",
            "--output-dir",
            "o",
        ],
    );
    assert!(ok, "{err}");
    let text = std::fs::read_to_string(d.join("o/gauss-1.csv")).unwrap();
    let backend = text
        .lines()
        .find(|l| l.starts_with("# laplace_backend"))
        .unwrap();
    assert!(backend.ends_with(", float32)"), "{backend}");
    let rows: Vec<&str> = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .collect();
    assert_eq!(rows.len(), 300);
    for r in &rows {
        for v in r.split(',').filter(|v| *v != "NaN") {
            // A float32 has at most 9 significant digits.
            let digits = v.trim_start_matches('-').split('e').next().unwrap();
            let sig = digits.replace('.', "").trim_start_matches('0').len();
            assert!(sig <= 9, "`{v}` in {r}");
            // ... and is exactly the shortest text of a float32.
            let x: f32 = v.parse().unwrap();
            assert_eq!(x.to_string(), *v, "`{v}` is not a float32's shortest text");
        }
    }
}

/// `@adapt(trajectory_length)` (E6) is the same rule on both backends:
/// Stan's windows over 90% of warmup, then the last 10% sets `L` from the
/// ESS of its draws. MCLMC's adapted step size and `L`, averaged over
/// chains, agree (the draws differ; the generators do).
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_trajectory_length_matches_the_rust_backend() {
    use laplace_sample::adapt::Adapt;
    use laplace_sample::kernel::Kernel;
    use laplace_sample::lapis::kernel::{InterpretedKernel, LapisFile as RustFile};
    use laplace_sample::runner::{chain_rng, run_chain, Init};
    use laplace_sample::target::analytic::DiagGaussian;
    use std::sync::Arc;

    const SD: [f64; 4] = [1.0, 3.0, 0.3, 2.0];
    const WARMUP: u64 = 1000;
    let target = DiagGaussian {
        mu: vec![0.0; 4],
        sd: SD.to_vec(),
    };
    let file = Arc::new(RustFile::load(&kernel_path("tests/fixtures/mclmc")).unwrap());
    let chains = 24;
    let (mut eps, mut len) = (0.0, 0.0);
    for c in 0..chains {
        let inner = InterpretedKernel::new(file.clone(), 4, &[]).unwrap();
        let mut kern = Adapt::new(Box::new(inner), None, WARMUP).unwrap();
        run_chain(
            &target,
            &mut kern,
            &Init::Radius(2.0),
            WARMUP,
            10,
            &mut chain_rng(9, c + 1),
            |_| Ok(()),
            |_, _, _| Ok(()),
        )
        .unwrap();
        eps += kern.tuning().step_size.unwrap() / chains as f64;
        len += kern.trajectory_length().unwrap() / chains as f64;
    }

    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_length");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("l_mclmc.py"),
        emit_marked(&kernel_path("tests/fixtures/mclmc")).unwrap(),
    )
    .unwrap();
    let script = r#"
import sys
import jax, jax.numpy as jnp
import laplace_jax
from laplace_jax.run import sample, random_inits
sys.path.insert(0, sys.argv[1])
import l_mclmc as k
sd = jnp.array([1.0, 3.0, 0.3, 2.0])
r = sample(k, lambda x: -0.5 * jnp.sum((x / sd) ** 2), random_inits(jax.random.key(1), 64, 4),
           seed=4, num_warmup=1000, num_draws=10)
print(float(r.tuning["eps"].mean()), float(r.tuning["L"].mean()), float(r.tuning["L"].min()))
"#;
    let out = run_python(script, &[dir.to_str().unwrap()]);
    let x: Vec<f64> = out.split_whitespace().map(|v| v.parse().unwrap()).collect();
    let report = format!(
        "rust eps {eps:.4} L {len:.4}; jax eps {} L {} (min {})",
        x[0], x[1], x[2]
    );
    eprintln!("{report}");
    // L moved off its default, sqrt(dim) = 2, on every chain.
    assert!(x[2] != 2.0, "{report}");
    assert!((x[0] / eps - 1.0).abs() < 0.1, "step size: {report}");
    assert!(
        (x[1] / len - 1.0).abs() < 0.15,
        "trajectory length: {report}"
    );
}

/// A kernel with `@adapt(trajectory_length)` writes the adapted `L` the way
/// the CPU backend does: one `laplace_trajectory_length` line after the
/// adaptation block.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn the_jax_cli_records_the_trajectory_length() {
    let d = cli_dir("length");
    let src = std::fs::read_to_string(kernel_path("tests/fixtures/mclmc")).unwrap();
    std::fs::write(d.join("mclmc.lapis"), regex_mark(&src)).unwrap();
    let (ok, _, err) = cli(
        &d,
        &[
            "sample",
            "--backend",
            "jax",
            "--target",
            "gauss.py:logdensity",
            "--sampler",
            "mclmc.lapis",
            "--chains",
            "2",
            "--seed",
            "1",
            "--output-dir",
            "o",
        ],
    );
    assert!(ok, "{err}");
    let text = std::fs::read_to_string(d.join("o/gauss-2.csv")).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let at = lines
        .iter()
        .position(|l| l.starts_with("# laplace_trajectory_length = "))
        .unwrap_or_else(|| panic!("no length line in\n{text}"));
    assert!(lines[at].ends_with(" (mclmc)"), "{}", lines[at]);
    assert!(lines[at - 2].starts_with("# Diagonal elements of inverse mass matrix:"));
    let l: f64 = lines[at]["# laplace_trajectory_length = ".len()..]
        .split(' ')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(l.is_finite() && l > 0.0 && l != 2.0, "{l}");
}

/// JAX step 3: a kernel built from the distribution built-ins lowers and
/// samples correctly. A random-scan Metropolis step: one coordinate picked
/// by `categorical_rng`, moved by a symmetric scale mixture (a Student-t
/// times independent positive gamma and Poisson factors), so plain MH is
/// exact; a statistic from `student_t_lpdf`.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax"]
fn a_kernel_of_distribution_builtins_samples_correctly() {
    let src = "kernel scan {
  tuning {
    real<lower=0> eps = 1.0 @adapt(step_size, target_accept = 0.4);
  }
  step {
    int j = categorical_rng(rep_vector(1.0 / dim, dim));
    int k = poisson_rng(2) + 1;
    real t = student_t_rng(5, 0, 1);
    real s = eps * t * gamma_rng(2, 2) / k;
    stat(\"t_lpdf\", student_t_lpdf(t | 5, 0, 1));
    vector[dim] q1 = q;
    q1[j] = q1[j] + s;
    propose(q1, 0);
  }
}
";
    let py = emit_marked_src("scan", src).unwrap();
    for f in [
        "categorical_rng",
        "poisson_rng",
        "student_t_rng",
        "gamma_rng",
        "student_t_lpdf",
    ] {
        assert!(py.contains(&format!("_b.{f}(")), "{f}: {py}");
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_scan");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("k_scan.py"), py).unwrap();
    let script = r#"
import sys
import jax, jax.numpy as jnp
import laplace_jax
from laplace_jax.run import sample, random_inits
sys.path.insert(0, sys.argv[1])
import k_scan as k
def logdensity(x):
    return -0.5 * jnp.sum(x * x / jnp.arange(1, x.shape[0] + 1))
r = sample(k, logdensity, random_inits(jax.random.key(1), 256, 4), seed=3,
           num_warmup=500, num_draws=2000)
d = r.draws.reshape(-1, 4)
t = r.stats["t_lpdf"]
print(" ".join("%.4f" % x for x in d.mean(0)), " ".join("%.4f" % x for x in d.var(0)),
      float(r.accept_prob.mean()), bool(jnp.all(jnp.isfinite(t))))
"#;
    let out = run_python(script, &[dir.to_str().unwrap()]);
    let x: Vec<&str> = out.split_whitespace().collect();
    let (mean, var): (Vec<f64>, Vec<f64>) = (
        x[..4].iter().map(|v| v.parse().unwrap()).collect(),
        x[4..8].iter().map(|v| v.parse().unwrap()).collect(),
    );
    assert!(mean.iter().all(|m| m.abs() < 0.1), "{out}");
    assert!(
        var.iter()
            .enumerate()
            .all(|(i, v)| (v / (i + 1) as f64 - 1.0).abs() < 0.1),
        "{out}"
    );
    let acc: f64 = x[8].parse().unwrap();
    assert!((acc - 0.4).abs() < 0.05, "adapted toward 0.4: {out}");
    assert_eq!(x[9], "True", "{out}");
}

/// JAX step 4: a small model with data, a constrained parameter, a
/// transformed parameter and a generated quantity, and a `print` in the
/// model block (native code writing to stdout, where the frames go).
const GQ_STAN: &str = "data { int N; vector[N] y; }
parameters { real mu; real<lower=0> sigma; }
transformed parameters { real log_sigma = log(sigma); }
model {
  mu ~ normal(0, 5);
  sigma ~ lognormal(0, 1);
  y ~ normal(mu, sigma);
  print(\"model block\");
}
generated quantities { real y_rep = normal_rng(mu, sigma); }
";
const GQ_DATA: &str = r#"{"N": 5, "y": [1.2, 0.4, 2.2, 1.9, 0.8]}"#;

/// A Stan model as a JAX function evaluates exactly what the CPU backend's
/// BridgeStan model does (the same library, called the same way), through
/// `value_and_grad`, `hessian`, `jit` and `vmap`; a gradient is one host
/// call; and where Stan throws, the log density is -inf.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax, and BridgeStan"]
fn a_stan_model_as_a_jax_target_is_bridgestans() {
    let d = cli_dir("stan_binding");
    std::fs::write(d.join("gq.stan"), GQ_STAN).unwrap();
    std::fs::write(d.join("gq.json"), GQ_DATA).unwrap();
    let prepared = laplace_sample::model::prepare(&d.join("gq.stan")).unwrap();
    let lib = std::sync::Arc::new(bridgestan::open_library(&prepared.library).unwrap());
    let data = std::ffi::CString::new(d.join("gq.json").to_str().unwrap()).unwrap();
    let model = bridgestan::Model::new(lib, Some(data), 1).unwrap();
    let points = [[0.3, -0.2], [1.5, 0.4], [-2.0, 1.1]];
    let mut want = vec![];
    for p in &points {
        let (mut g, mut h) = (vec![0.0; 2], vec![0.0; 4]);
        let lp = model.log_density_gradient(p, true, true, &mut g).unwrap();
        let (mut g2, mut h_lp) = (vec![0.0; 2], 0.0);
        h_lp += model
            .log_density_hessian(p, true, true, &mut g2, &mut h)
            .unwrap();
        assert_eq!(lp, h_lp);
        want.push(format!(
            "{lp:?} {:?} {:?} {:?} {:?} {:?} {:?}",
            g[0], g[1], h[0], h[1], h[2], h[3]
        ));
    }
    let script = r#"
import sys
import jax, jax.numpy as jnp, numpy as np
import laplace_jax
from laplace_jax.stan import StanModel
m = StanModel(sys.argv[1], sys.argv[2], 1)
assert m.unc_names == ["mu", "sigma"], m.unc_names
calls = {"g": 0, "h": 0}
g0, h0 = m.log_density_gradient, m.log_density_hessian
def g1(x): calls["g"] += 1; return g0(x)
def h1(x): calls["h"] += 1; return h0(x)
m.log_density_gradient, m.log_density_hessian = g1, h1
f = m.logdensity()
xs = jnp.array([[0.3, -0.2], [1.5, 0.4], [-2.0, 1.1]])
lp, g = jax.jit(jax.vmap(jax.value_and_grad(f)))(xs)
assert calls == {"g": 3, "h": 0}, calls
h = jax.jit(jax.vmap(jax.hessian(f)))(xs)
assert calls["h"] == 3, calls
for i in range(3):
    print(repr(float(lp[i])), *[repr(float(v)) for v in g[i]], *[repr(float(v)) for v in h[i].ravel()])
# Stan throws (sigma = exp(800) overflows to inf): -inf, a zero gradient.
lp, g = jax.value_and_grad(f)(jnp.array([0.0, 800.0]))
print(float(lp), bool(jnp.all(g == 0)))
"#;
    let out = run_python(
        script,
        &[
            prepared.library.to_str().unwrap(),
            d.join("gq.json").to_str().unwrap(),
        ],
    );
    // The model's own `print` lines (no fd isolation outside the CLI).
    let lines: Vec<&str> = out.lines().filter(|l| *l != "model block").collect();
    assert_eq!(lines.len(), 4, "{out}");
    for (got, want) in lines.iter().zip(&want) {
        // Python prints floats as Rust's {:?} does (shortest round trip).
        assert_eq!(got, want);
    }
    assert_eq!(lines[3], "-inf True", "{out}");
}

fn csv_columns(path: &Path) -> (Vec<String>, Vec<Vec<f64>>) {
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
    (head, rows)
}

/// `laplace-sample sample model.stan --backend jax`: the warning, the CPU
/// backend's columns (constrained, transformed parameters, generated
/// quantities), prints kept out of the frames, and the same posterior as
/// the CPU backend with the same kernel.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax, and BridgeStan"]
fn a_stan_model_samples_on_the_jax_backend() {
    let d = cli_dir("stan_cli");
    std::fs::write(d.join("gq.stan"), GQ_STAN).unwrap();
    std::fs::write(d.join("gq.json"), GQ_DATA).unwrap();
    let run = |backend: &str, chains: &str, out: &str| {
        let (ok, stdout, stderr) = cli(
            &d,
            &[
                "sample",
                "gq.stan",
                "--data",
                "gq.json",
                "--backend",
                backend,
                "--sampler",
                "mala",
                "--chains",
                chains,
                "--warmup",
                "500",
                "--draws",
                "1000",
                "--seed",
                "5",
                "--output-dir",
                out,
            ],
        );
        assert!(ok, "{stderr}");
        (stdout, stderr)
    };
    let (stdout, stderr) = run("jax", "32", "jax");
    assert!(stderr.contains("no speedup"), "{stderr}");
    assert!(stderr.contains("model block"), "the prints went to stderr");
    assert_eq!(
        stdout.lines().count(),
        32,
        "only the CSV paths on stdout: {stdout}"
    );
    run("cpu", "8", "cpu");

    let summary = |dir: &str, chains: usize| {
        let mut all: Vec<Vec<f64>> = vec![];
        let mut head = vec![];
        for c in 1..=chains {
            let (h, rows) = csv_columns(&d.join(dir).join(format!("gq-{c}.csv")));
            head = h;
            all.extend(rows);
        }
        (head, all)
    };
    let (head, jax) = summary("jax", 32);
    let (cpu_head, cpu) = summary("cpu", 8);
    let names = ["mu", "sigma", "log_sigma", "y_rep"];
    let at = |h: &[String], n: &str| h.iter().position(|c| c == n).unwrap();
    for n in names {
        assert_eq!(
            head.iter().filter(|c| *c == n).count(),
            1,
            "{n} in {head:?}"
        );
    }
    assert_eq!(
        head[head.len() - 4..],
        cpu_head[cpu_head.len() - 4..],
        "the CPU backend's parameter columns"
    );
    for r in &jax {
        let (s, ls) = (r[at(&head, "sigma")], r[at(&head, "log_sigma")]);
        assert!((ls - s.ln()).abs() < 1e-12);
    }
    // Means agree: a generous standard error (an effective sample size of
    // a tenth of the draws), 5 of them.
    for n in names {
        let stats = |rows: &[Vec<f64>], k: usize| {
            let v: Vec<f64> = rows.iter().map(|r| r[k]).collect();
            let m = v.iter().sum::<f64>() / v.len() as f64;
            let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64;
            (m, var / (v.len() as f64 / 10.0))
        };
        let (mj, vj) = stats(&jax, at(&head, n));
        let (mc, vc) = stats(&cpu, at(&cpu_head, n));
        assert!(
            (mj - mc).abs() < 5.0 * (vj + vc).sqrt(),
            "{n}: jax {mj}, cpu {mc}"
        );
    }
}

/// The evaluation columns of `laplace sampler test` rows, by target.
fn suite_rows(table: &str) -> Vec<(String, String, u64)> {
    table
        .lines()
        .filter(|l| {
            ["std_normal_10 ", "corr_gauss_10 ", "eight_schools_nc "]
                .iter()
                .any(|t| l.starts_with(t))
        })
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            // target, tier (two words), verdict, max|z|, R-hat, ESS, grads
            (f[0].to_string(), f[3].to_string(), f[7].parse().unwrap())
        })
        .collect()
}

/// JAX step 4: `laplace sampler test --backend jax` runs the kernel's JAX
/// twin on the reference suite (the models through BridgeStan). mala
/// passes the must-pass tier, with the CPU backend's evaluation counts
/// (every iteration, the ones after the last kept draw included).
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax, and BridgeStan"]
fn the_reference_suite_runs_on_the_jax_backend() {
    let d = cli_dir("suite");
    let run = |backend: &str| {
        let (ok, out, err) = cli(
            &d,
            &[
                "sampler",
                "test",
                "mala",
                "--backend",
                backend,
                "--no-compare",
                "--tier",
                "must-pass",
            ],
        );
        assert!(ok, "{backend}:\n{out}\n{err}");
        (out, err)
    };
    let (jax, err) = run("jax");
    assert!(err.contains("through BridgeStan"), "{err}");
    let (cpu, _) = run("cpu");
    let (j, c) = (suite_rows(&jax), suite_rows(&cpu));
    assert_eq!(j.len(), 3, "{jax}");
    for ((tj, vj, gj), (tc, _, gc)) in j.iter().zip(&c) {
        assert_eq!(tj, tc);
        assert_eq!(vj, "pass", "{jax}");
        assert_eq!(gj, gc, "{tj}: gradients, jax vs cpu");
    }
}

/// JAX step 4: `--sbc --backend jax`, one run with a replicate per chain:
/// mala's ranks are uniform; a kernel without its Metropolis-Hastings
/// correction fails.
#[test]
#[ignore = "needs LAPLACE_PYTHON with jax, and BridgeStan"]
fn sbc_runs_on_the_jax_backend_and_catches_a_broken_kernel() {
    let d = cli_dir("sbc");
    let broken = std::fs::read_to_string(kernel_path("tests/fixtures/broken_mala"))
        .unwrap()
        .replace("kernel broken_mala {", "kernel broken_mala : jax {");
    assert!(broken.contains(": jax"));
    std::fs::write(d.join("broken_mala.lapis"), broken).unwrap();
    let sbc = |k: &str, thin: &str| {
        cli(
            &d,
            &[
                "sampler",
                "test",
                k,
                "--sbc",
                "200",
                "--backend",
                "jax",
                "--sbc-thin",
                thin,
            ],
        )
    };
    let (ok, out, err) = sbc("mala", "4");
    assert!(ok, "{out}\n{err}");
    assert!(out.contains("ranks are uniform"), "{out}");
    // Without its correction the kernel also mixes slowly: at the default
    // thinning its kept draws are dependent, which (rough edge 64) is
    // INCONCLUSIVE rather than a verdict. Thinned enough to be independent,
    // the wrong target shows.
    let (ok, out, err) = sbc("broken_mala.lapis", "28");
    assert!(!ok, "{out}\n{err}");
    assert!(out.contains("ranks are NOT uniform"), "{out}\n{err}");
}
