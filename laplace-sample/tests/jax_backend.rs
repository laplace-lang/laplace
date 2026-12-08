//! JAX step 2: kernels compiled to Python for the laplace-jax runtime.
//!
//! The tests that run Python are ignored by default (like the BridgeStan
//! ones). They need `LAPLACE_PYTHON` pointing at a Python with `jax`:
//!
//!   LAPLACE_PYTHON=laplace-jax/.venv/bin/python \
//!     cargo test -p laplace-sample --test jax_backend -- --ignored

use std::path::{Path, PathBuf};
use std::process::Command;

use laplace_sampler_syntax::lapkernel::builtins::Registry;
use laplace_sampler_syntax::lapkernel::file::LapKernelFile;
use laplace_sampler_syntax::lapkernel::jax_emit::{self, LOWERED};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// `src` with `kernel <name>` marked `: jax`, written to the scratch
/// directory; then checked and emitted.
fn emit_marked(src_path: &Path) -> Result<String, String> {
    let src = std::fs::read_to_string(src_path).unwrap();
    let marked = regex_mark(&src);
    let name = src_path.file_stem().unwrap().to_string_lossy();
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("jax_{name}.lapkernel"));
    std::fs::write(&p, marked).unwrap();
    let f = LapKernelFile::load(&p).map_err(|e| format!("{e:#}"))?;
    let c = f.check(None).map_err(|e| format!("{e:#}"))?;
    jax_emit::emit(&c, &Registry::standard(), &format!("{name}.lapkernel"))
        .map_err(|es| es.iter().map(|e| e.message.clone()).collect::<Vec<_>>().join("\n"))
}

fn regex_mark(src: &str) -> String {
    src.lines()
        .map(|l| match l.strip_prefix("kernel ") {
            Some(rest) => {
                let (name, tail) = rest.split_once(' ').unwrap_or((rest, ""));
                format!("kernel {name} : jax {tail}")
            }
            None => l.to_string(),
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
    "tests/fixtures/ghmc",
    "tests/fixtures/hessian_probe",
    "tests/fixtures/hmc_dense",
    "tests/fixtures/hmc_dense_jitter",
    "tests/fixtures/hmc_diag",
    "tests/fixtures/hmc_diag_jitter",
    "tests/fixtures/smmala_softabs",
];

fn kernel_path(k: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("{k}.lapkernel"))
}

/// The runtime is released at the compiler's version: emitted modules ask
/// for exactly that (MAJOR.MINOR).
#[test]
fn the_runtime_has_the_compiler_version() {
    let py = std::fs::read_to_string(repo().join("laplace-jax/pyproject.toml")).unwrap();
    let want = format!("\nversion = \"{}\"\n", jax_emit::RUNTIME_VERSION);
    assert!(py.contains(&want), "laplace-jax/pyproject.toml lacks {want:?}");
    let v = std::fs::read_to_string(repo().join("laplace-jax/src/laplace_jax/_version.py")).unwrap();
    assert!(v.contains(&format!("__version__ = \"{}\"", jax_emit::RUNTIME_VERSION)));
}

/// Every kernel the repository ships that passes `: jax` lowers, except
/// those that need adaptation the runtime does not have yet.
#[test]
fn the_shipped_kernels_lower() {
    for k in KERNELS {
        if let Err(e) = emit_marked(&kernel_path(k)) {
            panic!("{k}: {e}");
        }
    }
    for (k, want) in [
        ("tests/fixtures/hmc_energy", "toward the statistic `max_energy_sq`"),
        ("tests/fixtures/mclmc", "@adapt(trajectory_length)"),
    ] {
        let e = emit_marked(&kernel_path(k)).unwrap_err();
        assert!(e.contains(want), "{k}: {e}");
    }
}

fn python() -> String {
    std::env::var("LAPLACE_PYTHON")
        .expect("set LAPLACE_PYTHON to a Python with jax (see the top of this file)")
}

fn run_python(script: &str, args: &[&str]) -> String {
    let out = Command::new(python())
        .arg("-c")
        .arg(script)
        .args(args)
        .env("PYTHONPATH", repo().join("laplace-jax/src"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "python failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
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
        let name = Path::new(k).file_name().unwrap().to_string_lossy().to_string();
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
        .map(|k| Path::new(k).file_name().unwrap().to_string_lossy().to_string())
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
