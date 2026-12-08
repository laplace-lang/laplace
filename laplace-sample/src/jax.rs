//! `laplace-sample sample --backend jax` (experimental, JAX step 2).
//!
//! The kernel, marked `: jax`, is compiled to Python
//! (`laplace_sampler_syntax::lapkernel::jax_emit`) and run by the
//! `laplace-jax` package in a child process (`python -m laplace_jax.cli`),
//! every chain at once. The child streams the saved draws back in frames
//! (see that module for the protocol) and this side writes them with the
//! same CSV writer as the CPU backend, so the files have the same columns,
//! header and provenance lines; they add `# laplace_backend = jax ...`.
//!
//! Version 1 runs a Python target, `--target file.py:fn`: a JAX log density
//! on an unconstrained vector. A `.lapsampler` `target { }` and Stan models
//! come later (the JAX backend spec, sections 4 and 5).
//!
//! `n_grad__` / `n_logp__` / `n_hess__` count the evaluations JAX really
//! made. The CPU backend's cache makes a repeated evaluation at the same
//! point free; JAX has no cache, the emitter reuses what it can prove it
//! already has instead (see `jax_emit`), and costs on par or lower.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use laplace_sampler_syntax::lapkernel::builtins::Registry;
use laplace_sampler_syntax::lapkernel::jax_emit;

use crate::csv::{adaptation_lines, num, Header, KernelLine, Writer};
use crate::kernel::{InvMetric, Kernel, Tuning};
use crate::lapkernel::kernel::InterpretedKernel;
use crate::runner::Sampler;
use crate::sample::{resolve_run, SampleArgs, DEFAULT_CHAINS};

/// The built-in kernels that have a `.lapkernel` twin, marked `: jax`.
const BUILTIN_KERNELS: [(&str, &str); 2] = [
    ("rwm", include_str!("../kernels/rwm.lapkernel")),
    ("mala", include_str!("../kernels/mala.lapkernel")),
];

/// Where compiled kernels go: `$LAPLACE_JAX_CACHE`, else
/// `~/.laplace/cache/jax`.
pub fn cache_root() -> anyhow::Result<PathBuf> {
    if let Some(p) = std::env::var_os("LAPLACE_JAX_CACHE") {
        return Ok(PathBuf::from(p));
    }
    Ok(crate::bridgestan_src::laplace_home()?
        .join("cache")
        .join("jax"))
}

/// `LAPLACE_PYTHON`, else `python3`.
pub fn python() -> String {
    std::env::var("LAPLACE_PYTHON").unwrap_or_else(|_| "python3".to_string())
}

fn write_if_changed(path: &Path, text: &str) -> anyhow::Result<()> {
    if std::fs::read_to_string(path).ok().as_deref() != Some(text) {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, text)?;
    }
    Ok(())
}

/// `--sampler` as a `.lapkernel` path: a file as given, or a built-in's
/// twin written to the cache.
fn kernel_path(sampler: &str) -> anyhow::Result<String> {
    if sampler.ends_with(".lapkernel") {
        return Ok(sampler.to_string());
    }
    anyhow::ensure!(
        !sampler.ends_with(".lapsampler"),
        "a .lapsampler does not run on the JAX backend yet: give --sampler a kernel \
         (rwm, mala, or a .lapkernel marked `: jax`)"
    );
    let Some((name, src)) = BUILTIN_KERNELS.iter().find(|(n, _)| *n == sampler) else {
        anyhow::ensure!(
            sampler != "nuts",
            "the default sampler, nuts, does not run on the JAX backend yet. help: give \
             --sampler rwm, mala, or a .lapkernel marked `: jax`"
        );
        anyhow::bail!(
            "`{sampler}` does not run on the JAX backend yet. help: use rwm, mala, or a \
             .lapkernel marked `: jax`"
        );
    };
    let p = cache_root()?
        .join("builtin")
        .join(format!("{name}.lapkernel"));
    write_if_changed(&p, src)?;
    Ok(p.to_string_lossy().into_owned())
}

/// What the child reports first.
#[derive(serde::Deserialize)]
struct Hello {
    dim: usize,
    param_names: Vec<String>,
    jax_version: String,
    runtime_version: String,
    device: String,
    precision: String,
}

/// Each chain's tuning after warmup.
#[derive(serde::Deserialize)]
struct Adapted {
    step_size: Option<Vec<f64>>,
    /// Per chain: a vector (diagonal) or a matrix (rows).
    metric: Option<Vec<serde_json::Value>>,
    dense: bool,
    /// `@adapt(trajectory_length)` (E6): per chain. Absent from an older
    /// runtime, which had none.
    #[serde(default)]
    trajectory_length: Option<Vec<f64>>,
}

#[derive(serde::Deserialize)]
struct Failure {
    message: String,
}

enum Frame {
    Hello(Hello),
    Adapted(Adapted),
    Draws {
        chains: usize,
        rows: usize,
        cols: usize,
        values: Vec<f64>,
    },
    Error(String),
    Done,
}

fn read_frame(r: &mut impl Read) -> anyhow::Result<Option<Frame>> {
    let mut head = [0u8; 9];
    match r.read_exact(&mut head) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let len = u64::from_le_bytes(head[1..].try_into().unwrap()) as usize;
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload)?;
    Ok(Some(match head[0] {
        b'H' => Frame::Hello(serde_json::from_slice(&payload)?),
        b'A' => Frame::Adapted(serde_json::from_slice(&payload)?),
        b'E' => Frame::Error(serde_json::from_slice::<Failure>(&payload)?.message),
        b'Z' => Frame::Done,
        b'D' => {
            anyhow::ensure!(payload.len() >= 12, "a short draws frame");
            let u = |i: usize| u32::from_le_bytes(payload[i..i + 4].try_into().unwrap()) as usize;
            let (chains, rows, cols) = (u(0), u(4), u(8));
            let values: Vec<f64> = payload[12..]
                .chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
                .collect();
            anyhow::ensure!(
                values.len() == chains * rows * cols,
                "a draws frame of the wrong size"
            );
            Frame::Draws {
                chains,
                rows,
                cols,
                values,
            }
        }
        k => anyhow::bail!("unknown frame `{}` from laplace-jax", k as char),
    }))
}

/// A float32 value, as the shortest decimal that is that float32: `0.1`,
/// not the `0.10000000149011612` its float64 widening would print.
fn shortest_f32(x: f64) -> f64 {
    (x as f32).to_string().parse().unwrap_or(x)
}

fn tuning_of(a: &Adapted, chain: usize) -> anyhow::Result<Tuning> {
    let inv_metric = match &a.metric {
        None => None,
        Some(m) => {
            let m = &m[chain];
            Some(if a.dense {
                let rows: Vec<Vec<f64>> = serde_json::from_value(m.clone())?;
                let n = rows.len();
                InvMetric::Dense(nalgebra::DMatrix::from_fn(n, n, |i, j| rows[i][j]))
            } else {
                InvMetric::Diag(serde_json::from_value(m.clone())?)
            })
        }
    };
    Ok(Tuning {
        step_size: a.step_size.as_ref().map(|s| s[chain]),
        inv_metric,
    })
}

/// Run `--backend jax`; returns the CSV paths, in chain order.
/// `precision`: "float64" or "float32" (the kernel must declare it).
pub fn sample(args: &SampleArgs, target: &str, precision: &str) -> anyhow::Result<Vec<PathBuf>> {
    anyhow::ensure!(
        args.data.is_none(),
        "--data does not apply to a Python target: it loads its own data"
    );
    anyhow::ensure!(
        args.parallel_chains.is_none(),
        "--parallel-chains means nothing on the JAX backend: every chain runs at once, in \
         one program"
    );
    anyhow::ensure!(
        args.hessian.is_none(),
        "--hessian does not apply to the JAX backend: Hessians are exact (autodiff)"
    );
    let init_radius = match &args.init[..] {
        [] => 2.0,
        [r] => r
            .parse::<f64>()
            .ok()
            .filter(|r| r.is_finite() && *r >= 0.0)
            .ok_or_else(|| {
                anyhow::anyhow!("--init on the JAX backend is a radius (a number >= 0), got `{r}`")
            })?,
        _ => anyhow::bail!("--init on the JAX backend is one radius"),
    };
    let (path, fn_name) = target
        .rsplit_once(':')
        .ok_or_else(|| anyhow::anyhow!("--target expects file.py:function, got `{target}`"))?;
    let target_path = PathBuf::from(path);
    anyhow::ensure!(
        target_path.is_file(),
        "--target: {} does not exist",
        target_path.display()
    );
    anyhow::ensure!(
        !fn_name.is_empty(),
        "--target expects file.py:function, got `{target}`"
    );

    // The kernel: checked, marked, compiled.
    let kpath = kernel_path(&args.sampler)?;
    let spec = Sampler::from_arg(&kpath, &args.set)?;
    let Sampler::File(fs) = &spec else {
        unreachable!("kernel_path gives a .lapkernel")
    };
    let checked = fs.file.check(None)?;
    anyhow::ensure!(
        checked.jax,
        "{}: kernel `{}` is not marked for the JAX backend. help: write `kernel {} : jax {{`; \
         `laplace sampler check` then says whether it can run there",
        fs.file.path,
        checked.kernel.name,
        checked.kernel.name
    );
    anyhow::ensure!(
        precision == "float64" || checked.jax_float32,
        "kernel `{k}` runs in float64 only: it does not declare that it tolerates float32. \
         help: drop --precision, or, if the kernel does tolerate it, write \
         `kernel {k} : jax(float32) {{` (not for HMC-style kernels)",
        k = checked.kernel.name
    );
    let label = if args.sampler.ends_with(".lapkernel") {
        fs.file.path.clone()
    } else {
        format!("{} (built-in)", args.sampler)
    };
    let module = jax_emit::emit(&checked, &Registry::standard(), &label).map_err(|es| {
        anyhow::anyhow!(
            "{}",
            es.iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("\n")
        )
    })?;
    let key = &crate::sha256_hex(module.as_bytes())[..16];
    let module_path = cache_root()?
        .join("kernels")
        .join(key)
        .join(format!("{}.py", checked.kernel.name));
    write_if_changed(&module_path, &module)?;

    let run = resolve_run(args, &spec)?;
    let chains = args.chains.unwrap_or(DEFAULT_CHAINS);
    anyhow::ensure!(chains >= 1, "--chains must be at least 1");
    let seed = args.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let tuning: serde_json::Map<String, serde_json::Value> = fs
        .sets
        .iter()
        .map(|(k, v)| (k.clone(), serde_json::json!(v)))
        .collect();
    let cfg = serde_json::json!({
        "kernel": module_path,
        "target": target,
        "chains": chains,
        "warmup": run.warmup,
        "draws": run.draws,
        "thin": run.thin,
        "seed": seed,
        "init_radius": init_radius,
        "tuning": tuning,
        "adapt": fs.adapt,
        "target_accept": fs.target_accept,
        "precision": precision,
    });

    let py = python();
    let mut child = Command::new(&py)
        .args(["-m", "laplace_jax.cli"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| anyhow::anyhow!("cannot run `{py}` ({e}). help: {}", install_help()))?;
    {
        let mut stdin = child.stdin.take().expect("piped");
        writeln!(stdin, "{cfg}")?;
    }
    let mut out = BufReader::with_capacity(1 << 20, child.stdout.take().expect("piped"));
    let result = consume(
        &mut out, args, &spec, fs, &checked, run, chains, seed, target,
    );
    // Whatever happened, do not leave the child running.
    drop(out);
    let status = child.wait()?;
    match result {
        Ok(Some(paths)) => Ok(paths),
        Ok(None) => anyhow::bail!(
            "the JAX backend stopped before it started (Python: {status}). help: {}",
            install_help()
        ),
        Err(e) => Err(e),
    }
}

fn install_help() -> String {
    format!(
        "the JAX backend runs `$LAPLACE_PYTHON -m laplace_jax.cli` (else python3); that \
         Python needs jax and laplace-jax {v}: `pip install laplace-jax=={v}` (add \
         \"jax[cuda12]\" for an NVIDIA GPU)",
        v = crate::VERSION
    )
}

/// Reads the child's frames and writes the CSVs. `Ok(None)`: it said
/// nothing at all (it could not start).
#[allow(clippy::too_many_arguments)]
fn consume(
    out: &mut impl BufRead,
    args: &SampleArgs,
    spec: &Sampler,
    fs: &crate::runner::FileSampler,
    checked: &laplace_sampler_syntax::lapkernel::check::Checked,
    run: crate::sample::Run,
    chains: u64,
    seed: u64,
    target: &str,
) -> anyhow::Result<Option<Vec<PathBuf>>> {
    let stem = Path::new(target.rsplit_once(':').map_or(target, |(p, _)| p))
        .file_stem()
        .map_or("target".into(), |s| s.to_string_lossy().into_owned());
    let paths: Vec<PathBuf> = (1..=chains)
        .map(|c| args.output_dir.join(format!("{stem}-{c}.csv")))
        .collect();
    let hess = checked.uses_hessian;
    let mut writers: Vec<Writer<std::io::BufWriter<std::fs::File>>> = vec![];
    let mut step_sizes = vec![f64::NAN; chains as usize];
    let mut started = false;
    let mut adapted_seen = false;
    let mut dim = 0;
    let mut single = false;
    loop {
        let Some(frame) = read_frame(out)? else {
            if !started {
                return Ok(None);
            }
            anyhow::bail!("the JAX backend stopped in the middle of the run (see above)");
        };
        started = true;
        match frame {
            Frame::Hello(h) => {
                anyhow::ensure!(
                    h.param_names.len() == h.dim,
                    "laplace-jax sent {} names for {} parameters",
                    h.param_names.len(),
                    h.dim
                );
                dim = h.dim;
                single = h.precision == "float32";
                // The Rust kernel's own view: its name, version and source
                // for the provenance lines, and the --set values checked.
                let k = InterpretedKernel::new(fs.file.clone(), h.dim, &fs.sets)?;
                std::fs::create_dir_all(&args.output_dir)?;
                for (i, p) in paths.iter().enumerate() {
                    let header = Header {
                        model: format!("{stem}_model"),
                        chain_id: i as u64 + 1,
                        seed,
                        warmup: run.warmup,
                        draws: run.draws,
                        thin: run.thin,
                        sampler: if args.sampler.ends_with(".lapkernel") {
                            spec.name()
                        } else {
                            args.sampler.clone()
                        },
                        settings: spec.settings_text(),
                        kernels: vec![KernelLine {
                            label: "rest".to_string(),
                            name: k.name().to_string(),
                            // A built-in's twin is part of this release.
                            version: if args.sampler.ends_with(".lapkernel") {
                                k.version()
                            } else {
                                crate::VERSION.to_string()
                            },
                            source: k.source().into_owned(),
                        }],
                        dense_metric: checked.metric_dense,
                        hessian: None,
                        init: vec![],
                        backend: Some(format!(
                            "jax (jax {}, laplace-jax {}, {}, {})",
                            h.jax_version, h.runtime_version, h.device, h.precision
                        )),
                    };
                    let file = std::io::BufWriter::new(std::fs::File::create(p)?);
                    let block_cols = if hess {
                        vec!["n_hess__".to_string()]
                    } else {
                        vec![]
                    };
                    writers.push(Writer::with_block_columns(
                        file,
                        &header,
                        &block_cols,
                        &h.param_names,
                    )?);
                }
                eprintln!(
                    "JAX backend: {chains} chains of `{}` on {} (jax {})",
                    checked.kernel.name, h.device, h.jax_version
                );
            }
            Frame::Adapted(a) => {
                adapted_seen = true;
                for (c, w) in writers.iter_mut().enumerate() {
                    let mut t = tuning_of(&a, c)?;
                    if single {
                        t.step_size = t.step_size.map(shortest_f32);
                        match &mut t.inv_metric {
                            Some(InvMetric::Diag(v)) => {
                                v.iter_mut().for_each(|x| *x = shortest_f32(*x))
                            }
                            Some(InvMetric::Dense(m)) => {
                                m.iter_mut().for_each(|x| *x = shortest_f32(*x))
                            }
                            None => {}
                        }
                    }
                    step_sizes[c] = t.step_size.unwrap_or(f64::NAN);
                    if spec.adapts() && run.warmup > 0 {
                        w.comment_lines(&adaptation_lines(&t))?;
                    }
                    // E6, as the CPU backend writes it.
                    if let (Some(ls), true) = (&a.trajectory_length, run.warmup > 0) {
                        let l = if single { shortest_f32(ls[c]) } else { ls[c] };
                        w.comment_lines(&[format!(
                            "# laplace_trajectory_length = {l:?} ({})",
                            checked.kernel.name
                        )])?;
                    }
                }
            }
            Frame::Draws {
                chains: n,
                rows,
                cols,
                mut values,
            } => {
                if single {
                    values.iter_mut().for_each(|x| *x = shortest_f32(*x));
                }
                anyhow::ensure!(
                    adapted_seen && n == writers.len(),
                    "laplace-jax sent draws out of order"
                );
                // lp, accept, three counts, then the parameters.
                anyhow::ensure!(
                    cols == 5 + dim,
                    "laplace-jax sent {cols} columns for {dim} parameters (laplace-jax and \
                     laplace-sample are different versions?)"
                );
                let nan = num(f64::NAN);
                let count = |x: f64| (x as u64).to_string();
                for (c, w) in writers.iter_mut().enumerate() {
                    for r in 0..rows {
                        let row = &values[(c * rows + r) * cols..(c * rows + r + 1) * cols];
                        let mut sampler = vec![
                            num(row[0]),
                            num(row[1]),
                            num(step_sizes[c]),
                            nan.clone(),
                            nan.clone(),
                            nan.clone(),
                            nan.clone(),
                            count(row[2]),
                            count(row[3]),
                        ];
                        if hess {
                            sampler.push(count(row[4]));
                        }
                        w.row(&sampler, &row[5..])?;
                    }
                }
            }
            Frame::Error(m) => anyhow::bail!("{m}"),
            Frame::Done => break,
        }
    }
    for w in writers {
        w.finish()?;
    }
    Ok(Some(paths))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(kind: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![kind];
        v.extend((payload.len() as u64).to_le_bytes());
        v.extend(payload);
        v
    }

    /// The frames `laplace_jax.cli` writes, read back.
    #[test]
    fn frames_round_trip() {
        let mut bytes = frame(b'H', br#"{"dim": 2, "param_names": ["a", "b"], "jax_version": "0.1", "runtime_version": "0.4.0", "device": "cpu", "precision": "float64"}"#);
        let mut d = vec![];
        for x in [1u32, 2, 3] {
            d.extend(x.to_le_bytes());
        }
        for x in [1.0f64, 0.5, -2.0, 3.0, 0.25, f64::NAN] {
            d.extend(x.to_le_bytes());
        }
        bytes.extend(frame(b'D', &d));
        bytes.extend(frame(b'E', br#"{"message": "chain 1: no"}"#));
        bytes.extend(frame(b'Z', b""));
        let mut r = &bytes[..];
        assert!(matches!(read_frame(&mut r).unwrap(), Some(Frame::Hello(h)) if h.dim == 2));
        match read_frame(&mut r).unwrap() {
            Some(Frame::Draws {
                chains: 1,
                rows: 2,
                cols: 3,
                values,
            }) => {
                assert_eq!(&values[..5], &[1.0, 0.5, -2.0, 3.0, 0.25]);
                assert!(values[5].is_nan());
            }
            _ => panic!("draws"),
        }
        assert!(matches!(read_frame(&mut r).unwrap(), Some(Frame::Error(m)) if m == "chain 1: no"));
        assert!(matches!(read_frame(&mut r).unwrap(), Some(Frame::Done)));
        assert!(read_frame(&mut r).unwrap().is_none());
        // A draws frame that does not add up is refused.
        let bad = frame(b'D', &[1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]);
        assert!(read_frame(&mut &bad[..]).is_err());
    }

    /// The built-in twins are marked, so they run on JAX.
    #[test]
    fn the_builtin_twins_are_marked() {
        // rwm also tolerates float32; mala (gradient-based) stays float64.
        for (name, marker) in [("rwm", "jax(float32)"), ("mala", "jax")] {
            let src = BUILTIN_KERNELS.iter().find(|(n, _)| *n == name).unwrap().1;
            assert!(
                src.contains(&format!("kernel {name} : {marker} {{")),
                "{name}"
            );
        }
        assert_eq!(BUILTIN_KERNELS.len(), 2);
    }
}
