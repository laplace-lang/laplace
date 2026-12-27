//! `laplace-sample`. Usually reached through the compiler as
//! `laplace sample ...` / `laplace sampler ...`, which forward their
//! arguments here unchanged (D1).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use laplace_sample::authoring;
use laplace_sample::model::HessianMode;
use laplace_sample::output::Run;
use laplace_sample::runner::Sampler;
use laplace_sample::sample::{check_sampler, display, sample, SampleArgs};
use laplace_sample::summary::{Context, Summary};

#[derive(Parser)]
#[command(
    name = "laplace-sample",
    version,
    about = "Custom samplers for laplace models, on the CPU (through BridgeStan) or on JAX"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Sample a .laplace or .stan model and write one CmdStan-style CSV per
    /// chain (readable with cmdstanr::as_cmdstan_fit()), or one .npz with
    /// --output-format npz. Prints the files' paths, one per line, and a
    /// summary (R-hat, ESS, divergences) on stderr.
    Sample {
        /// The model: a .laplace file (compiled with `laplace build` first)
        /// or a .stan file. Not with --target
        model: Option<PathBuf>,
        /// The data: a JSON file (cmdstanr::write_stan_json format), an
        /// .npz, or a directory of .npy files, with one array per variable
        /// in Stan's index order (`array[J] vector[K]` has shape (J, K))
        #[arg(long)]
        data: Option<PathBuf>,
        /// A built-in sampler (nuts, rwm, mala, hmc; on the JAX backend also
        /// sgld, sghmc), a .lapis file, or a .lapsampler file composing
        /// kernels over parameter blocks
        #[arg(long, default_value = "nuts")]
        sampler: String,
        /// Number of chains (default 4, or the .lapsampler's `optimize(starts = N)`;
        /// given with starts, the two must agree)
        #[arg(long)]
        chains: Option<u64>,
        /// Chains run at the same time (default: all of them)
        #[arg(long)]
        parallel_chains: Option<u64>,
        /// Warmup iterations per chain, not saved (default: the
        /// .lapsampler's, else 1000)
        #[arg(long)]
        warmup: Option<u64>,
        /// Iterations per chain after warmup (default: the .lapsampler's,
        /// else 1000)
        #[arg(long)]
        draws: Option<u64>,
        /// Save every N-th draw (default: the .lapsampler's, else 1)
        #[arg(long)]
        thin: Option<u64>,
        /// Random seed (default: random, recorded in the CSV header)
        #[arg(long)]
        seed: Option<u64>,
        /// Initial values: a radius R for Uniform(-R, R) on the
        /// unconstrained scale (default 2), or a JSON file of parameter
        /// values; repeat once per chain for per-chain files
        #[arg(long)]
        init: Vec<String>,
        /// Sampler setting as key=value, repeatable. nuts: step_size,
        /// target_accept, max_depth. rwm, mala: step_size, target_accept,
        /// adapt. hmc: the same plus steps, jitter. A .lapis file: its
        /// int and real tuning values, adapt, and target_accept if it has
        /// an @adapt(step_size) value (default: the tag's). A .lapsampler:
        /// the first kernel in the file, or with <label>.<key>=<value> the
        /// kernel of the line so labelled (`block(a, b) as sc` is sc, a
        /// line without `as` its parameters joined with _, or rest).
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        /// Directory for the draws (`<model>-<chain>.csv`, or `<model>.npz`)
        #[arg(long, default_value = ".")]
        output_dir: PathBuf,
        /// csv: one CmdStan-style file per chain. npz: one NumPy file per
        /// run, each variable an array of shape (chains, draws, ...), with
        /// the CSV header's contents in _provenance.json
        #[arg(long, default_value = "csv", value_parser = ["csv", "npz"])]
        output_format: String,
        /// Save only these variables (whole ones: mu,beta), and always
        /// lp__ and the sampler's columns. A `posterior quantities` block
        /// still sees every variable (default: all)
        #[arg(long, value_delimiter = ',', value_name = "NAMES")]
        variables: Option<Vec<String>>,
        /// Do not print the summary line; warnings are still printed
        #[arg(long)]
        quiet: bool,
        /// How a kernel's log_density_hessian / hessian_vector are computed:
        /// finite-diff (finite differences of the gradient; no rebuild,
        /// every model) or autodiff (rebuilds the model with nested
        /// autodiff, cached separately; not for ODE or algebra-solver
        /// models). Overrides a .lapsampler's `hessian = ...;`; without
        /// either, finite-diff. Experimental
        #[arg(long, value_parser = ["finite-diff", "autodiff"])]
        hessian: Option<String>,
        /// Where the chains run: `cpu` (the default) or `jax`
        /// (experimental: every chain at once in JAX, on a GPU if JAX has
        /// one; needs the Python package laplace-jax, run with
        /// $LAPLACE_PYTHON, else python3). The kernel must be rwm, mala, sgld,
        /// sghmc, a .lapis marked `: jax`, or a .lapsampler with one kernel line
        /// (`rest : <kernel>`). A .lapsampler's `target { }` runs only here
        #[arg(long, default_value = "cpu", value_parser = ["cpu", "jax"])]
        backend: String,
        /// JAX backend: the target, a JAX log density as `file.py:function`
        /// taking the unconstrained parameter vector. The module says its
        /// dimension with PARAM_NAMES = [...] (the CSV columns) or DIM = n.
        /// Without it: the --sampler .lapsampler's `target { }`, else the
        /// model argument through BridgeStan, on the CPU (no speedup, for
        /// conformance testing)
        #[arg(long, value_name = "FILE.py:FUNCTION")]
        target: Option<String>,
        /// JAX backend: float64 (the default) or float32, for a kernel that
        /// declares it tolerates single precision (`kernel k : jax(float32)`).
        /// Much faster on consumer GPUs, which run float64 at 1/32 to 1/64
        /// of their float32 rate. Recorded in the CSV header
        #[arg(long, value_parser = ["float64", "float32"])]
        precision: Option<String>,
    },
    /// Work with .lapsampler files and kernels
    Sampler {
        #[command(subcommand)]
        action: SamplerAction,
    },
    /// Scaffold something new
    New {
        #[command(subcommand)]
        what: NewWhat,
    },
}

#[derive(Subcommand)]
enum NewWhat {
    /// A function library (`.laplacelib`): a new package `<name>/` with
    /// laplace.toml, <name>.laplacelib (one documented `pub` function) and
    /// tests/<name>.laplacetest covering it. `laplace init` adopts a
    /// directory that already has sources.
    Library {
        /// The package's name
        name: String,
    },
    /// A kernel. Outside a kernel package: a new package `<name>/` with
    /// laplace.toml, kernels/<name>.lapis, tests/<name>.test.toml and
    /// README.md. Inside one: only the kernel and its test file.
    Kernel {
        /// The kernel's name
        name: String,
        /// `proposal` (ends in propose(), Metropolis-Hastings) or `direct`
        /// (ends in move())
        #[arg(long, default_value = "proposal", value_parser = ["proposal", "direct"])]
        kind: String,
        /// The new package's name, when creating one (default: the
        /// kernel's name). Inside a kernel package it must be that package.
        #[arg(long)]
        package: Option<String>,
    },
    /// A model: a log density for a .lapsampler's target { }, run on the
    /// JAX backend. Outside a model package: a new package `<name>/` with
    /// laplace.toml (`kind = "models"`), models/<name>.lapis,
    /// tests/<name>.test.toml and README.md. Inside one: only the model
    /// and its tests.
    Model {
        /// The model function's name
        name: String,
        /// The new package's name, when creating one (default: the
        /// model's name). Inside a model package it must be that package.
        #[arg(long)]
        package: Option<String>,
    },
}

#[derive(Subcommand)]
enum SamplerAction {
    /// Check a .lapsampler: syntax, every kernel resolves (built-ins,
    /// local .lapis files and library kernels, which are checked too),
    /// settings, the adapt() contracts. With --model, also that every model
    /// parameter is in exactly one block. A .lapsampler with a `target { }`
    /// needs no model: the target is checked instead. Given a .lapis,
    /// check that one kernel.
    Check {
        /// A .lapsampler or .lapis file
        file: PathBuf,
        /// The model whose parameters the blocks must cover (.laplace or
        /// .stan); compiled with BridgeStan, cached
        #[arg(long)]
        model: Option<PathBuf>,
        /// The model's data, if it has any (sizes come from it)
        #[arg(long)]
        data: Option<PathBuf>,
    },
    /// A kernel's documentation: doc comments, tuning values with their
    /// @adapt tags, and whether its step ends in propose() or move(). Also
    /// a model package's functions (`laplace doc` forwards here for kernel
    /// and model packages).
    Doc {
        /// `<package>::<kernel>`, `<package>::<function>`, `<package>`, a
        /// built-in kernel, or a .lapis file
        spec: String,
    },
    /// Experimental: compile a kernel marked `: jax` to the Python module
    /// the laplace-jax runtime runs. Prints it, or writes it to --out. For
    /// reading what JAX will run; `laplace sample --backend jax` does this
    /// itself.
    EmitJax {
        /// The .lapis file
        kernel: PathBuf,
        /// Write the module to this file instead of printing it
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// The built-in kernels and the kernels of this project's kernel
    /// packages, with their settings and tuning values
    List,
    /// Run a model package's tests (`laplace test` there forwards here):
    /// each case in tests/*.test.toml calls a function of the package on
    /// the JAX backend and compares its value with the expected one, and
    /// its gradient with finite differences
    TestModels {
        /// The package directory (default: the current directory)
        #[arg(default_value = ".")]
        dir: PathBuf,
        /// Run only the cases whose name contains this text
        #[arg(long)]
        filter: Option<String>,
        /// Fail when a function is not reached by any case (the registry
        /// requires it)
        #[arg(long)]
        require_coverage: bool,
    },
    /// Run a kernel or sampler on the reference suite: standard normal,
    /// correlated Gaussian and non-centred eight schools must pass; Neal's
    /// funnel, a banana and a bimodal mixture are reported. Prints a table
    /// with ESS per gradient and per second and the ratio to plain NUTS;
    /// exits non-zero when a must-pass target does not pass.
    Test {
        /// A built-in (nuts, rwm, mala, hmc), `<package>::<kernel>`, a
        /// .lapis or a .lapsampler
        sampler: String,
        /// Draw counts and settings (default: the kernel's
        /// tests/<name>.test.toml, or <name>.test.toml beside a
        /// .lapsampler)
        #[arg(long)]
        config: Option<PathBuf>,
        /// A setting or tuning value as key=value, after the file's [set]
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        /// Only one tier: `must-pass` or `report-only`
        #[arg(long, value_parser = ["must-pass", "report-only"])]
        tier: Option<String>,
        #[arg(long, default_value_t = 20261123)]
        seed: u64,
        /// Skip the plain-NUTS runs (no ratios)
        #[arg(long)]
        no_compare: bool,
        /// Run simulation-based calibration instead: N replicates of a
        /// built-in hierarchical normal, ranks tested for uniformity with
        /// simultaneous ECDF bands
        #[arg(long, value_name = "N")]
        sbc: Option<usize>,
        /// SBC: warmup iterations per replicate
        #[arg(long, default_value_t = 500)]
        sbc_warmup: u64,
        /// SBC: iterations per kept draw (99 kept draws per replicate)
        #[arg(long, default_value_t = 4)]
        sbc_thin: u64,
        /// As `laplace sample --hessian`: finite-diff or autodiff; overrides
        /// a .lapsampler's `hessian = ...;`
        #[arg(long, value_parser = ["finite-diff", "autodiff"])]
        hessian: Option<String>,
        /// `jax`: run the kernel's JAX twin (rwm, mala, or a .lapis
        /// marked `: jax`) through laplace-jax, every chain at once, the
        /// models through BridgeStan. For conformance testing: it should
        /// pass exactly where the CPU backend does
        #[arg(long, default_value = "cpu", value_parser = ["cpu", "jax"])]
        backend: String,
        /// `--backend jax`: float64 (the default) or float32, for a kernel
        /// declaring `: jax(float32)`. The suite's models are Stan models
        /// (BridgeStan, double precision): this tests the kernel's own
        /// arithmetic in float32
        #[arg(long, value_parser = ["float64", "float32"])]
        precision: Option<String>,
    },
}

fn main() -> ExitCode {
    let report = |r: anyhow::Result<String>| match r {
        Ok(out) => {
            println!("{}", out.trim_end());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e:#}");
            ExitCode::FAILURE
        }
    };
    let project = laplace_sample::libraries::Project::current;
    match Cli::parse().command {
        Command::Sampler {
            action: SamplerAction::Check { file, model, data },
        } => {
            if laplace::package::is_lapis_spec(&file.to_string_lossy()) {
                report(authoring::check_kernel(&file))
            } else {
                report(check_sampler(&file, model.as_deref(), data.as_deref()))
            }
        }
        Command::Sampler {
            action: SamplerAction::Doc { spec },
        } => report(authoring::doc(&spec, &project())),
        Command::Sampler {
            action: SamplerAction::EmitJax { kernel, out },
        } => report(authoring::emit_jax(&kernel, out.as_deref())),
        Command::Sampler {
            action: SamplerAction::List,
        } => report(Ok(authoring::list(&project()))),
        Command::Sampler {
            action:
                SamplerAction::TestModels {
                    dir,
                    filter,
                    require_coverage,
                },
        } => {
            let options = laplace_sample::model_tests::Options {
                filter: filter.as_deref(),
                require_coverage,
            };
            match laplace_sample::model_tests::run(&dir, options) {
                Ok(o) => {
                    print!("{}", o.report);
                    if o.passed {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::FAILURE
                    }
                }
                Err(e) => {
                    eprintln!("{e:#}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::Sampler {
            action:
                SamplerAction::Test {
                    sampler,
                    config,
                    set,
                    tier,
                    seed,
                    no_compare,
                    sbc,
                    sbc_warmup,
                    sbc_thin,
                    hessian,
                    backend,
                    precision,
                },
        } => {
            let hessian = hessian.map(|h| HessianMode::parse(&h).expect("clap checked it"));
            if backend != "jax" && precision.is_some() {
                eprintln!("error: --precision is for --backend jax; the CPU backend is float64");
                return ExitCode::FAILURE;
            }
            let jax = (backend == "jax").then(|| precision.unwrap_or_else(|| "float64".into()));
            match sbc {
                Some(n) => sampler_sbc(
                    &sampler,
                    config.as_deref(),
                    &set,
                    jax,
                    laplace_sample::sbc::SbcSettings {
                        replicates: n,
                        warmup: sbc_warmup,
                        thin: sbc_thin,
                        seed,
                        hessian,
                        ..Default::default()
                    },
                ),
                None => sampler_test(
                    &sampler,
                    config.as_deref(),
                    &set,
                    tier.as_deref(),
                    seed,
                    !no_compare,
                    hessian,
                    jax,
                ),
            }
        }
        // The compiler runs this one itself; it is here for `new --help`
        // and for `laplace-sample` called directly.
        Command::New {
            what: NewWhat::Library { name },
        } => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            report(
                laplace::init::new_library(&name, &cwd)
                    .map(|files| laplace::init::new_library_summary(&name, &files))
                    .map_err(Into::into),
            )
        }
        Command::New {
            what:
                NewWhat::Kernel {
                    name,
                    kind,
                    package,
                },
        } => {
            let kind = if kind == "direct" {
                authoring::KernelKind::Direct
            } else {
                authoring::KernelKind::Proposal
            };
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            report(
                authoring::new_kernel(&name, kind, &cwd, package.as_deref()).map(|files| {
                    let shown: Vec<String> = files
                        .iter()
                        .map(|f| {
                            format!("  created {}", f.strip_prefix(&cwd).unwrap_or(f).display())
                        })
                        .collect();
                    format!(
                        "{}\ncheck it with `laplace sampler check {}`",
                        shown.join("\n"),
                        files
                            .iter()
                            .find(|f| laplace::package::is_lapis_path(f))
                            .map(|f| f.strip_prefix(&cwd).unwrap_or(f).display().to_string())
                            .unwrap_or_default()
                    )
                }),
            )
        }
        Command::New {
            what: NewWhat::Model { name, package },
        } => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            report(
                authoring::new_model(&name, &cwd, package.as_deref()).map(|files| {
                    let shown: Vec<String> = files
                        .iter()
                        .map(|f| {
                            format!("  created {}", f.strip_prefix(&cwd).unwrap_or(f).display())
                        })
                        .collect();
                    format!(
                        "{}
test it with `laplace test` in the package directory",
                        shown.join("\n")
                    )
                }),
            )
        }
        Command::Sample {
            model,
            data,
            sampler,
            chains,
            parallel_chains,
            warmup,
            draws,
            thin,
            seed,
            init,
            set,
            output_dir,
            output_format,
            variables,
            quiet,
            hessian,
            backend,
            target,
            precision,
        } => {
            if backend != "jax" && precision.is_some() {
                eprintln!("error: --precision is for --backend jax; the CPU backend is float64");
                return ExitCode::FAILURE;
            }
            let model = match (backend.as_str(), model, &target) {
                ("jax", None, Some(_)) => PathBuf::new(),
                ("jax", Some(_), Some(_)) => {
                    eprintln!("error: give a model or --target file.py:function, not both");
                    return ExitCode::FAILURE;
                }
                ("jax", Some(m), None) => m,
                // The .lapsampler's own target { } (JAX step 5).
                ("jax", None, None) if sampler.ends_with(".lapsampler") => PathBuf::new(),
                ("jax", None, None) => {
                    eprintln!(
                        "error: --backend jax needs a target: a .lapsampler with `target {{ }}` \
                         (--sampler), --target file.py:function (a JAX log density), or a Stan \
                         model (through BridgeStan, for conformance testing)"
                    );
                    return ExitCode::FAILURE;
                }
                (_, _, Some(_)) => {
                    eprintln!("error: --target is for --backend jax");
                    return ExitCode::FAILURE;
                }
                (_, Some(m), None) => m,
                (_, None, None) if sampler.ends_with(".lapsampler") => PathBuf::new(),
                (_, None, None) => {
                    eprintln!("error: give the model to sample (a .laplace or .stan file)");
                    return ExitCode::FAILURE;
                }
            };
            let args = SampleArgs {
                model,
                data,
                sampler,
                chains,
                parallel_chains,
                warmup,
                draws,
                thin,
                seed,
                init,
                set,
                output_dir,
                output: laplace_sample::output::Options {
                    format: if output_format == "npz" {
                        laplace_sample::output::Format::Npz
                    } else {
                        laplace_sample::output::Format::Csv
                    },
                    variables: variables.map(|v| v.iter().map(|s| s.trim().to_string()).collect()),
                    stage2: vec![],
                },
                hessian: hessian.map(|h| HessianMode::parse(&h).expect("clap checked it")),
            };
            if backend == "jax" {
                let t = match &target {
                    Some(t) => laplace_sample::jax::JaxTarget::Python(t),
                    None if args.model.as_os_str().is_empty() => {
                        laplace_sample::jax::JaxTarget::Sampler
                    }
                    None => laplace_sample::jax::JaxTarget::Stan,
                };
                return match laplace_sample::jax::sample(
                    &args,
                    t,
                    precision.as_deref().unwrap_or("float64"),
                ) {
                    Ok(run) => finish_sample(&args, &run, quiet),
                    Err(e) => {
                        eprintln!("error: {e:#}");
                        ExitCode::FAILURE
                    }
                };
            }
            // Fail on a bad --sampler (or a .lapis / .lapsampler that
            // does not parse or check) before compiling anything.
            if let Err(e) = Sampler::from_arg(&args.sampler, &args.set) {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
            match sample(&args) {
                Ok(run) => finish_sample(&args, &run, quiet),
                Err(e) => {
                    eprintln!("error: {e:#}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

/// Print the files' paths, then look at the draws for what a normal-looking
/// file can hide: absurd values fail the command (rough edge 60), chains
/// that never moved are a warning (rough edge 57). Then the summary (S14).
fn finish_sample(args: &SampleArgs, run: &Run, quiet: bool) -> ExitCode {
    for p in &run.files {
        println!("{}", display(p));
    }
    match laplace_sample::health::check(&run.chains, run.populations.is_some()) {
        Ok(warnings) => {
            for w in warnings {
                eprintln!("warning: {w}");
            }
        }
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::FAILURE;
        }
    }
    let sampler = Sampler::from_arg(&args.sampler, &args.set).ok();
    let summary = Summary::of(
        run,
        &Context {
            ensemble: sampler.as_ref().is_some_and(|s| s.optimize().is_some()),
            max_depth: sampler.map_or(vec![], |s| s.max_tree_depths()),
        },
    );
    if !quiet {
        eprintln!("{}", summary.line());
    }
    for w in summary.warnings() {
        eprintln!("warning: {w}");
    }
    posterior_quantities(args, run)
}

/// A model with a `posterior quantities` block: run stage 2 over the
/// chains just sampled. The result's path goes to stderr, so stdout stays
/// the list of draw files.
fn posterior_quantities(args: &SampleArgs, run: &Run) -> ExitCode {
    let Some(manifest) = laplace_sample::posterior::manifest_for(&args.model) else {
        return ExitCode::SUCCESS;
    };
    eprintln!(
        "Running the posterior quantities block over {} chains",
        run.chains.len()
    );
    match laplace_sample::posterior::run(&manifest, run, args.data.as_deref(), &args.output_dir) {
        Ok(path) => {
            eprintln!("wrote {}", display(&path));
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!(
                "error: posterior quantities: {e:#}\n  note: the draws are written; once fixed, \
                 run the block alone with `laplace posterior {} --csv <csv files>{}`",
                manifest.display(),
                if args.data.is_some() {
                    " --data <file>"
                } else {
                    ""
                }
            );
            ExitCode::FAILURE
        }
    }
}

/// `laplace sampler test`: exit 0 when every must-pass target passes.
#[allow(clippy::too_many_arguments)]
fn sampler_test(
    spec: &str,
    config: Option<&std::path::Path>,
    sets: &[String],
    tier: Option<&str>,
    seed: u64,
    compare: bool,
    hessian: Option<HessianMode>,
    jax: Option<String>,
) -> ExitCode {
    use laplace_sample::suite;
    // A5: a file of shared functions has nothing to test on its own; its
    // kernels are tested (and test it). The release gate runs this on
    // every kernels/*.lapis, so it is a success, not an error.
    if laplace::package::is_lapis_spec(spec) {
        if let Ok(f) = laplace_sample::lapis::kernel::LapisFile::load(std::path::Path::new(spec)) {
            if f.uses_batches() {
                eprintln!(
                    "error: {spec}: kernel `{}` uses batches, and the reference suite's models are \
                     Stan models, which have no batched data: there is no suite for \
                     stochastic-gradient kernels yet. help: check it on a batched target whose \
                     posterior is known (laplace's own tests run sgld and sghmc on a linear \
                     regression)",
                    f.name()
                );
                return ExitCode::FAILURE;
            }
            if !f.has_kernel() {
                println!(
                    "{spec}: shared functions only ({}), no kernel to test; the package's kernels \
                     use and test them",
                    f.parsed
                        .shared
                        .iter()
                        .map(|f| f.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                return ExitCode::SUCCESS;
            }
        }
    }
    let project = laplace_sample::libraries::Project::current();
    let prepared = match suite::prepare(spec, sets, config, &project) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("settings: {}; seed {seed}", prepared.config_source);
    let kernel = match jax_kernel(jax.as_deref(), &prepared, sets) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::FAILURE;
        }
    };
    let req = suite::Request {
        sampler: &prepared.sampler,
        config: &prepared.config,
        tier: tier.map(|t| {
            if t == "must-pass" {
                suite::Tier::MustPass
            } else {
                suite::Tier::ReportOnly
            }
        }),
        seed,
        compare,
        hessian,
        jax: kernel.as_ref(),
    };
    match suite::run_suite(&req, |t| eprintln!("running {t} ...")) {
        Ok(rows) => {
            print!("{}", suite::render(spec, &rows));
            // B1: the R-hat column, and the did-not-converge verdicts that
            // come from it, mean less for an optimization-started ensemble.
            if prepared.sampler.optimize().is_some() {
                println!("\n{}", laplace_sample::optimize::ENSEMBLE_NOTE);
            }
            if suite::passed(&rows) {
                ExitCode::SUCCESS
            } else {
                // Rough edge 63: say which of the two happened.
                println!("\nresult: {}", suite::failure_summary(&rows));
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

/// `laplace sampler test --sbc N`: exit 0 when every quantity's ranks are
/// uniform.
/// `--backend jax`: the sampler's JAX twin, with the test file's settings
/// and `--set`, and the note that the models go through BridgeStan.
fn jax_kernel(
    jax: Option<&str>,
    prepared: &laplace_sample::suite::Prepared,
    sets: &[String],
) -> anyhow::Result<Option<laplace_sample::jax::JaxKernel>> {
    let Some(precision) = jax else {
        return Ok(None);
    };
    let mut all = prepared.config.sets();
    all.extend(sets.iter().cloned());
    let k = laplace_sample::jax::for_test(&prepared.sampler, &all)?.with_precision(precision)?;
    eprintln!(
        "JAX backend: kernel `{}`; the models run through BridgeStan, on the CPU (conformance \
         testing: the times say nothing about the GPU)",
        k.checked.kernel.name
    );
    Ok(Some(k))
}

fn sampler_sbc(
    spec: &str,
    config: Option<&std::path::Path>,
    sets: &[String],
    jax: Option<String>,
    settings: laplace_sample::sbc::SbcSettings,
) -> ExitCode {
    let replicates = settings.replicates;
    use laplace_sample::{sbc, suite};
    let project = laplace_sample::libraries::Project::current();
    let prepared = match suite::prepare(spec, sets, config, &project) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::FAILURE;
        }
    };
    if replicates < 10 || settings.thin < 1 {
        eprintln!("error: --sbc needs at least 10 replicates and --sbc-thin at least 1");
        return ExitCode::FAILURE;
    }
    let kernel = match jax_kernel(jax.as_deref(), &prepared, sets) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::FAILURE;
        }
    };
    let done = std::sync::atomic::AtomicUsize::new(0);
    let result = match &kernel {
        Some(k) => sbc::run_sbc_jax(k, settings),
        None => sbc::run_sbc(&prepared.sampler, settings, |_| {
            let d = done.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            if d.is_multiple_of(50) || d == replicates {
                eprintln!("sbc: {d}/{replicates} replicates");
            }
        }),
    };
    match result {
        Ok(r) => {
            print!("{}", sbc::render(spec, &r));
            if r.pass() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
