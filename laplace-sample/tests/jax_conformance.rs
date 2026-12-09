//! JAX step 4: injected randomness, step by step (the JAX backend spec,
//! section 10.2).
//!
//! The CPU backend's interpreter runs a kernel and records every random
//! number each step draws (each `*_rng` built-in's value, then a `propose`
//! step's accept uniform). The compiled JAX step then runs on the same
//! numbers (`laplace_jax.replay`) and must reach the same state after every
//! step, use exactly as many draws, and report the same acceptance
//! probability and statistics. Both sides evaluate the same Stan model
//! through BridgeStan, so a difference can only come from the translation
//! of the kernel.
//!
//! Ignored by default (it needs Python with jax, and BridgeStan):
//!
//!   LAPLACE_PYTHON=laplace-jax/.venv/bin/python \
//!     cargo test -p laplace-sample --test jax_conformance -- --ignored

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use laplace_sample::kernel::Kernel;
use laplace_sample::lapkernel::kernel::{InterpretedKernel, LapKernelFile};
use laplace_sample::runner::chain_rng;
use laplace_sample::state::{ChainState, Evaluator};
use laplace_sample::target::BridgeStanTarget;
use laplace_sampler_syntax::lapkernel::builtins::Registry;
use laplace_sampler_syntax::lapkernel::jax_emit;
use laplace_sampler_syntax::lapkernel::types::Value;
use serde_json::json;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// A 5-dimensional target that is not Gaussian (a small funnel) and has a
/// constrained parameter, so the kernels' accept/reject branches and
/// curvature-dependent paths all get exercised.
const MODEL: &str = "parameters { real a; real<lower=0> s; vector[3] z; }
model {
  a ~ normal(0, 1);
  s ~ lognormal(0, 0.5);
  z ~ normal(a, s);
}
";
const START: [f64; 5] = [0.3, -0.2, 0.5, 0.1, -0.4];
const STEPS: usize = 40;

/// Every kernel the JAX backend tests elsewhere (jax_backend.rs's
/// KERNELS), plus one built from the distribution built-ins.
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

/// A random-scan step from the distribution built-ins (int and vector
/// draws, a draw inside a branch, a statistic).
const SCAN: &str = "kernel scan : jax {
  tuning { real<lower=0> eps = 0.8; }
  step {
    int j = categorical_rng(rep_vector(1.0 / dim, dim));
    real s = eps * student_t_rng(5, 0, 1) * gamma_rng(2, 2) / (poisson_rng(2) + 1);
    if (bernoulli_rng(0.3) == 1) {
      s = s * exponential_rng(1);
    }
    vector[dim] q1 = q;
    q1[j] = q1[j] + s + 0.01 * normal_rng(0, 1);
    q1 = q1 + 0.01 * (multi_normal_rng(rep_vector(0, dim), identity_matrix(dim)) - 0.5 * dirichlet_rng(rep_vector(1, dim)));
    stat(\"t_lpdf\", student_t_lpdf(s | 5, 0, 1));
    propose(q1, 0);
  }
}
";

/// The kernel source, marked `: jax` if it is not, its growable arrays
/// given a capacity (demcz's archive).
fn marked(src: &str) -> String {
    let src = src.replace("array[] ", "array[<= 1000] ");
    if src.contains(": jax") {
        return src;
    }
    let i = src.find("kernel ").expect("a kernel");
    let brace = i + src[i..].find('{').unwrap();
    format!("{}: jax {}", &src[..brace], &src[brace..])
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Int(n) => vec![*n as f64],
        Value::Real(x) => vec![*x],
        Value::Vector(x) => x.iter().copied().collect(),
        other => panic!("a random built-in returned {other:?}"),
    }
}

fn num(x: f64) -> serde_json::Value {
    if x.is_finite() {
        json!(x)
    } else {
        json!(x.to_string().to_lowercase())
    }
}

/// One step's outcome on the CPU backend: q, lp, accept prob (NaN: none),
/// stats.
type Step = (Vec<f64>, f64, f64, Vec<(String, f64)>);

#[derive(Clone)]
struct Recorded {
    name: String,
    module: PathBuf,
    init_tape: Vec<Vec<f64>>,
    tapes: Vec<Vec<Vec<f64>>>,
    states: Vec<Step>,
}

/// Run `steps` steps of the kernel in `src` on the CPU backend, recording.
fn record(name: &str, src: &str, dir: &Path, target: &BridgeStanTarget) -> Recorded {
    let path = dir.join(format!("{name}.lapkernel"));
    std::fs::write(&path, marked(src)).unwrap();
    let file = Arc::new(LapKernelFile::load(&path).unwrap());
    let checked = file.check(None).unwrap();
    let py = jax_emit::emit(
        &checked,
        &Registry::standard(),
        &format!("{name}.lapkernel"),
    )
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let module = dir.join(format!("k_{name}.py"));
    std::fs::write(&module, py).unwrap();

    let mut k = InterpretedKernel::new(file, START.len(), &[]).unwrap();
    let mut ev = Evaluator::new(target);
    let mut rng = chain_rng(11, 1);
    let mut state = ChainState::at(START.to_vec(), &mut ev).unwrap();
    k.record_draws(true);
    k.init(&state, &mut ev, &mut rng).unwrap();
    let init_tape = k.take_draws().iter().map(flat).collect();
    k.end_warmup().unwrap();
    let (mut tapes, mut states) = (vec![], vec![]);
    for _ in 0..STEPS {
        let info = k.step(&mut state, &mut ev, &mut rng).unwrap();
        tapes.push(k.take_draws().iter().map(flat).collect());
        states.push((
            state.q.clone(),
            state.lp,
            info.accept_prob.unwrap_or(f64::NAN),
            info.stats.clone(),
        ));
    }
    Recorded {
        name: name.to_string(),
        module,
        init_tape,
        tapes,
        states,
    }
}

const REPLAY: &str = r#"
import importlib.util, json, sys
import jax.numpy as jnp
import laplace_jax
from laplace_jax import replay
from laplace_jax.stan import StanModel

def num(x):
    return float(x)

cases = json.load(open(sys.argv[1]))
fn = StanModel(sys.argv[2]).logdensity()
out = []
for c in cases:
    spec = importlib.util.spec_from_file_location("k_" + c["name"], c["module"])
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    tapes = [[[num(x) for x in d] for d in t] for t in c["tapes"]]
    init = [[num(x) for x in d] for d in c["init_tape"]]
    try:
        steps = replay.run(k, fn, jnp.asarray(c["start"]), init_tape=init, step_tapes=tapes)
        out.append({"name": c["name"], "steps": [
            {"q": [float(x) for x in s["q"]], "lp": s["lp"], "accept": s["accept_prob"],
             "stats": s["stats"], "draws": s["draws"], "error": s["error"]}
            for s in steps]})
    except Exception as e:  # reported per kernel
        out.append({"name": c["name"], "failed": f"{type(e).__name__}: {e}"})
def clean(v):
    # JSON has no NaN or infinities: as strings, as the Rust side writes them.
    if isinstance(v, float) and v != v:
        return "nan"
    if isinstance(v, float) and v in (float("inf"), float("-inf")):
        return "inf" if v > 0 else "-inf"
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    return v
print(json.dumps(clean(out), default=str))
"#;

fn close(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn json_f64(v: &serde_json::Value) -> f64 {
    match v {
        serde_json::Value::Number(n) => n.as_f64().unwrap(),
        serde_json::Value::String(s) => s.parse().unwrap(),
        serde_json::Value::Null => f64::NAN,
        other => panic!("{other}"),
    }
}

#[test]
#[ignore = "needs LAPLACE_PYTHON with jax, and BridgeStan"]
fn compiled_steps_replay_the_interpreters_random_numbers_exactly() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("jax_conformance");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("funnel5.stan"), MODEL).unwrap();
    let prepared = laplace_sample::model::prepare(&dir.join("funnel5.stan")).unwrap();
    let lib = Arc::new(bridgestan::open_library(&prepared.library).unwrap());
    let target = BridgeStanTarget {
        model: bridgestan::Model::new(lib, None::<std::ffi::CString>, 1).unwrap(),
    };

    let mut kernels: Vec<(String, String)> = KERNELS
        .iter()
        .map(|k| {
            let name = Path::new(k)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("{k}.lapkernel"));
            (name, std::fs::read_to_string(p).unwrap())
        })
        .collect();
    kernels.push(("scan".into(), SCAN.into()));
    let mut recorded: Vec<Recorded> = kernels
        .iter()
        .map(|(n, src)| record(n, src, &dir, &target))
        .collect();
    // The control: mala's compiled step with a subtle translation bug (the
    // backward mean's 0.5 as 0.45: only the correction changes), replayed
    // on mala's own tapes, must be caught.
    let mala = recorded.iter().find(|r| r.name == "mala").unwrap();
    let py = std::fs::read_to_string(&mala.module).unwrap();
    let bug = "mu_bwd = q_new + 0.5 * eps";
    assert_eq!(
        py.matches(bug).count(),
        1,
        "the control's line moved:\n{py}"
    );
    let tampered = dir.join("k_mala_tampered.py");
    std::fs::write(&tampered, py.replace(bug, "mu_bwd = q_new + 0.45 * eps")).unwrap();
    let control = Recorded {
        name: "mala_tampered".into(),
        module: tampered,
        init_tape: mala.init_tape.clone(),
        tapes: mala.tapes.clone(),
        states: mala.states.clone(),
    };
    recorded.push(control);

    let cases: Vec<serde_json::Value> = recorded
        .iter()
        .map(|r| {
            let tape = |t: &Vec<Vec<f64>>| {
                t.iter()
                    .map(|d| d.iter().map(|x| num(*x)).collect::<Vec<_>>())
                    .collect::<Vec<_>>()
            };
            json!({
                "name": r.name,
                "module": r.module,
                "start": START,
                "init_tape": tape(&r.init_tape),
                "tapes": r.tapes.iter().map(tape).collect::<Vec<_>>(),
            })
        })
        .collect();
    let file = dir.join("cases.json");
    std::fs::write(&file, serde_json::Value::Array(cases).to_string()).unwrap();
    let python = std::env::var("LAPLACE_PYTHON").unwrap_or_else(|_| "python3".into());
    let out = Command::new(python)
        .args(["-c", REPLAY, file.to_str().unwrap()])
        .arg(&prepared.library)
        .env("PYTHONPATH", repo().join("laplace-jax/src"))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{}\n{stdout}",
        String::from_utf8_lossy(&out.stderr)
    );
    let results: Vec<serde_json::Value> =
        serde_json::from_str(stdout.lines().last().unwrap()).unwrap();

    let mut wrong = vec![];
    let mut drawn = 0usize;
    for (r, res) in recorded.iter().zip(&results) {
        if let Some(f) = res.get("failed") {
            wrong.push(format!("{}: replay failed: {f}", r.name));
            continue;
        }
        let steps = res["steps"].as_array().unwrap();
        for (i, (((q, lp, acc, stats), tape), s)) in
            r.states.iter().zip(&r.tapes).zip(steps).enumerate()
        {
            drawn += tape.len();
            let mut diffs = vec![];
            let jq: Vec<f64> = s["q"].as_array().unwrap().iter().map(json_f64).collect();
            if !q.iter().zip(&jq).all(|(a, b)| close(*a, *b)) {
                diffs.push(format!("q: cpu {q:?}, jax {jq:?}"));
            }
            if !close(*lp, json_f64(&s["lp"])) {
                diffs.push(format!("lp: cpu {lp}, jax {}", s["lp"]));
            }
            if !acc.is_nan() && !close(*acc, json_f64(&s["accept"])) {
                diffs.push(format!("accept: cpu {acc}, jax {}", s["accept"]));
            }
            if s["draws"].as_u64().unwrap() as usize != tape.len() {
                diffs.push(format!(
                    "draws used: cpu {}, jax {}",
                    tape.len(),
                    s["draws"]
                ));
            }
            if s["error"].as_i64().unwrap() != 0 {
                diffs.push(format!("jax error code {}", s["error"]));
            }
            for (name, v) in stats {
                match s["stats"].get(name) {
                    Some(j) if close(*v, json_f64(j)) => {}
                    other => diffs.push(format!("stat {name}: cpu {v}, jax {other:?}")),
                }
            }
            if !diffs.is_empty() {
                wrong.push(format!("{} step {}: {}", r.name, i + 1, diffs.join("; ")));
                break; // the rest of the chain follows from this step
            }
        }
    }
    eprintln!(
        "{} kernels x {STEPS} steps replayed (and the control), {drawn} recorded draws",
        recorded.len() - 1
    );
    let (control, wrong): (Vec<String>, Vec<String>) = wrong
        .into_iter()
        .partition(|w| w.starts_with("mala_tampered "));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(control.len(), 1, "the tampered mala was not caught");
    eprintln!("control caught: {}", control[0]);
}
