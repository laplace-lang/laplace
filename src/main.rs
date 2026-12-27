//! The `laplace` CLI. All of the actual work lives in the library crate
//! (`src/lib.rs` and below); this file is argument parsing, filesystem
//! paths, and terminal output.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{CommandFactory, Parser, Subcommand};

use laplace::codegen::CodegenOptions;
use laplace::parser::library_block::{parse_library_block, ImportStatement};
use laplace::pipeline;
use laplace::resolve::{self, Registry};
use laplace::{docs, init, manifest, package, release, self_update, testing, validate};

#[derive(Parser)]
#[command(
    name = "laplace",
    version = laplace::version::LONG_VERSION,
    about = "Source-to-source preprocessor for Stan: package manager + namespaces + doc lookup",
    after_help = "Sampling commands (`laplace sample`, `laplace sampler`, `laplace new kernel`, \
                  `laplace new model`) \
                  run the separate, optional `laplace-sample` binary, found on PATH."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Scan the current directory's .stan and .laplacelib files and
    /// generate a starter laplace.toml. `exports` is guessed from
    /// @laplace-documented .stan functions; .laplacelib items are public
    /// when marked `pub` and need no manifest entry
    Init {
        /// Sync an existing laplace.toml with the sources instead: add
        /// newly documented .stan functions to `exports`, never remove or
        /// reorder anything, and warn about stale entries
        #[arg(long)]
        update: bool,
        /// With --update: also delete `exports` entries whose function no
        /// longer exists
        #[arg(long, requires = "update")]
        prune: bool,
    },
    /// Compile a .laplace file to .stan
    Build {
        /// The .laplace file to compile
        file: PathBuf,
        /// Output file (default: build/<name>.stan). An existing directory,
        /// or a path ending in `/`, means `<dir>/<name>.stan`.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Diff against the existing build output instead of writing; exits
        /// non-zero if they differ.
        #[arg(long)]
        check: bool,
        /// After writing, type-check the output with `stanc` (must be on
        /// PATH). Off by default so build never requires stanc installed.
        #[arg(long)]
        validate: bool,
        /// Write each imported package's functions to its own
        /// `<pkg>.stanfunctions` file next to the output and `#include` it,
        /// instead of inlining every function into the `.stan` file. Off by
        /// default, so a plain build still produces one self-contained file.
        #[arg(long)]
        split_functions: bool,
    },
    /// Install every package pinned in laplace.lock
    Install {
        /// CI mode: refuse a lock with path dependencies, which only exist
        /// on this machine (plain install only warns about them)
        #[arg(long)]
        locked: bool,
    },
    /// Add a dependency (optionally pinned to `<pkg>@<version>`), resolving
    /// it and updating laplace.toml + laplace.lock. Pass `--git <url>` with
    /// `--tag <tag>` or `--rev <rev>` to add a git dependency instead of
    /// resolving from the package index, and `--subdir <path>` if that
    /// repository keeps the package below its top level. Pass `--path <dir>`
    /// to depend on a local directory instead, re-read on every
    /// install/build/doc so edits show up without a version bump.
    Add {
        /// The package's name, optionally with a version range: `stats`,
        /// `stats@1.2`
        package: String,
        /// A git repository to take the package from (with --tag or --rev)
        #[arg(long, conflicts_with = "path")]
        git: Option<String>,
        /// A local package directory (relative to the project)
        #[arg(long)]
        path: Option<String>,
        /// With --git: the tag to pin
        #[arg(long)]
        tag: Option<String>,
        /// With --git: the commit to pin
        #[arg(long)]
        rev: Option<String>,
        /// Directory inside the git repository (or --path directory)
        /// holding the package's laplace.toml (default: its root)
        #[arg(long)]
        subdir: Option<String>,
        /// Use the local copy of the package index as it is, without
        /// updating it
        #[arg(long)]
        offline: bool,
    },
    /// Re-resolve a dependency to the latest version every requirement on
    /// it allows -- a direct dependency, or one another library brings in.
    /// Without a package, every locked package
    Update {
        /// The package to update (default: every locked package)
        package: Option<String>,
        /// Use the local copy of the package index as it is, without
        /// updating it
        #[arg(long)]
        offline: bool,
    },
    /// Remove a dependency from laplace.toml, and from laplace.lock along
    /// with every package only it needed
    Remove {
        /// The dependency to remove
        package: String,
        /// Use the local copy of the package index as it is, without
        /// updating it
        #[arg(long)]
        offline: bool,
    },
    /// Print a package function's signature and doc comment, or a
    /// package's overview (license, authors, functions)
    Doc {
        /// `<package>::<function>`, or `<package>` for its overview
        spec: String,
        /// Render as a standalone HTML file instead of printing to the
        /// terminal: brief/params/return as plain text, the example in a
        /// <pre><code> block, and the math field (if any) rendered with
        /// KaTeX. Requires -o/--output.
        #[arg(long)]
        html: bool,
        /// Output path for --html
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Release a package: bump `version` in its laplace.toml, commit,
    /// tag, and push the branch and the tag. Run inside the package's git
    /// repository. (This is a *package* release; the laplace compiler
    /// itself is released separately.)
    Release {
        /// An explicit version (`1.4.0`), or `patch`, `minor` or `major`
        version: String,
        /// Print every step and check everything, but change nothing
        #[arg(long)]
        dry_run: bool,
        /// The package directory (default: the current directory, or its
        /// only subdirectory holding a laplace.toml)
        #[arg(long)]
        path: Option<PathBuf>,
        /// A kernel package: release without running each kernel through
        /// `laplace sampler test --tier must-pass` (the release gate)
        #[arg(long)]
        skip_sampler_tests: bool,
        /// A function library: release without running its
        /// tests/*.laplacetest (the release gate)
        #[arg(long)]
        skip_tests: bool,
    },
    /// Record an existing package release (its tag) in the package index,
    /// through a pull request. Run after `laplace release`
    Publish {
        /// The package directory (default: the current directory, or its
        /// only subdirectory holding a laplace.toml)
        #[arg(long)]
        path: Option<PathBuf>,
        /// Check everything and run the tests, but open no pull request
        #[arg(long)]
        dry_run: bool,
        /// Do not run the tests locally (the index runs them anyway)
        #[arg(long)]
        skip_tests: bool,
    },
    /// Withdraw a published version from new resolutions (`--undo` to
    /// restore it), through a pull request. Nothing is deleted: locks that
    /// pin it keep it
    Yank {
        /// `<package>@<version>`
        spec: String,
        /// Restore a yanked version instead
        #[arg(long)]
        undo: bool,
    },
    /// Maintainer tools for the package index repository (run by its CI)
    Registry {
        #[command(subcommand)]
        command: RegistryCommand,
    },
    /// Run a package's tests. A function library: tests/*.laplacetest with
    /// CmdStan; all tests compile into one program, written to
    /// build/tests/<pkg>.stan; each test runs once in its own scope, and a
    /// failing assertion reports its file and line and lets the test go on.
    /// A model package: tests/*.test.toml on the JAX backend (laplace-sample
    /// and laplace-jax). A kernel package: each kernel's must-pass sampler
    /// tests (laplace-sample)
    Test {
        /// The package directory (default: the current directory, or its
        /// only subdirectory holding a laplace.toml)
        #[arg(long)]
        path: Option<PathBuf>,
        /// Run only the tests whose name contains this text
        #[arg(long)]
        filter: Option<String>,
        /// Only check that the tests compile (stanc), without building or
        /// running them
        #[arg(long)]
        no_run: bool,
        /// The CmdStan installation (default: `CMDSTAN`, else the newest
        /// ~/.cmdstan/cmdstan-<version>)
        #[arg(long, value_name = "DIR")]
        cmdstan: Option<PathBuf>,
        /// Fail when a public function is not called by any test (the
        /// registry requires every public function to be covered)
        #[arg(long)]
        require_coverage: bool,
    },
    /// Run a model's `posterior quantities` block over stage 1's draws:
    /// read the CmdStan CSV files, write stage 2's data, run stage 2 once
    /// with CmdStan, and write the block's results as JSON. Experimental
    Posterior {
        /// The manifest `laplace build` wrote: build/<model>.posterior.json
        manifest: PathBuf,
        /// Stage 1's CSV files, one per chain (CmdStan, cmdstanr,
        /// CmdStanPy or `laplace sample`), pooled in this order
        #[arg(long, required = true, num_args = 1.., value_name = "FILE")]
        csv: Vec<PathBuf>,
        /// The model's data, as for stage 1: a JSON file, an .npz, or a
        /// directory of .npy files
        #[arg(long)]
        data: Option<PathBuf>,
        /// Keep every k-th draw of each chain
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..))]
        thin: u64,
        /// Where to write the results (default:
        /// <folder of the first CSV>/<model>-posterior.json)
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Only write stage 2's data to this file and stop, to run stage 2
        /// with another Stan interface
        #[arg(long, value_name = "FILE")]
        emit_data_only: Option<PathBuf>,
        /// The CmdStan installation (default: `CMDSTAN`, else the newest
        /// ~/.cmdstan/cmdstan-<version>)
        #[arg(long, value_name = "DIR")]
        cmdstan: Option<PathBuf>,
        /// Seed for `_rng` calls in the block (default: the first CSV's)
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Update the laplace compiler itself to the latest release (or
    /// `--version X`). Explicit only: laplace never checks for updates on
    /// its own.
    SelfUpdate {
        /// Only report whether an update exists: exit 0 when up to date,
        /// 10 when an update is available
        #[arg(long)]
        check: bool,
        /// Install this release instead of the latest (downgrades allowed)
        #[arg(long = "version", value_name = "VERSION")]
        target_version: Option<String>,
        /// For a `cargo install`ed laplace: run the `cargo install` command
        /// instead of only printing it
        #[arg(long)]
        yes: bool,
    },
    /// Search the package index: a case-insensitive match on package names
    /// and descriptions, sorted by name
    Search {
        /// Text to look for (empty lists every registered package)
        #[arg(default_value = "")]
        query: String,
        /// Use the local copy of the package index as it is, without
        /// updating it
        #[arg(long)]
        offline: bool,
    },
    /// Show what the package index records about a registered package:
    /// repository, owners, license, authors, every version
    Info {
        /// The registered package's name
        package: String,
        /// Use the local copy of the package index as it is, without
        /// updating it
        #[arg(long)]
        offline: bool,
    },
    /// Print the compiler version (`--verbose` adds the commit, build date,
    /// target and the directories laplace reads and writes)
    Version {
        /// Also print the commit, build date, target and directories
        #[arg(short, long)]
        verbose: bool,
    },
    /// `sample`, `sampler` and `new`: forwarded unchanged to the optional
    /// `laplace-sample` binary (D1). The compiler never links the sampler.
    #[command(external_subcommand)]
    External(Vec<OsString>),
}

#[derive(Subcommand)]
enum RegistryCommand {
    /// Check a pull request on the index: classify the change between two
    /// revisions and validate it. Exit 0: may merge; 3: valid, but a
    /// maintainer must approve; 1: rejected
    Check {
        /// The pull request's base revision
        #[arg(long)]
        base: String,
        /// The pull request's head revision
        #[arg(long)]
        head: String,
        /// The GitHub login that opened the pull request
        #[arg(long)]
        actor: String,
        /// The index checkout (default: the current directory)
        #[arg(long)]
        index: Option<PathBuf>,
        /// Also write the Markdown report to this file
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Write a new entry with no versions, in canonical form (the approve
    /// workflow turns a registration issue into one)
    NewEntry {
        /// The package's name
        #[arg(long)]
        name: String,
        /// The package's git repository
        #[arg(long)]
        repo: String,
        /// The directory inside the repository holding laplace.toml
        #[arg(long)]
        subdir: Option<String>,
        /// A GitHub login allowed to publish (repeatable)
        #[arg(long = "owner", required = true)]
        owners: Vec<String>,
        /// The registration issue's number
        #[arg(long)]
        issue: u64,
        /// The registration date, YYYY-MM-DD
        #[arg(long)]
        date: String,
        /// The SPDX license expression
        #[arg(long)]
        license: Option<String>,
        /// An author (repeatable)
        #[arg(long = "author")]
        authors: Vec<String>,
        /// A one-line description
        #[arg(long)]
        description: Option<String>,
        /// A credit line (repeatable)
        #[arg(long = "credit")]
        credits: Vec<String>,
        /// The index checkout (default: the current directory)
        #[arg(long)]
        index: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {}", with_author_paths(err.to_string()));
            ExitCode::FAILURE
        }
    }
}

/// Rough edge 9: an error inside a `--path` library names its cached copy
/// (`~/.laplace/path-packages/<name>/<hash>/...`), which is not the file
/// its author edits. Point at the library's own folder instead, spelled as
/// laplace.lock spells it. Best effort: without a readable lock in the
/// current folder the text is left as it is.
fn with_author_paths(text: String) -> String {
    let Ok(lock) = resolve::lockfile::read_lockfile(Path::new("laplace.lock")) else {
        return text;
    };
    let Ok(project) = env::current_dir() else {
        return text;
    };
    let cache_root = default_cache_root();
    let mut text = text;
    for pkg in &lock.packages {
        let Some(relative) = resolve::path::parse_path_source(&pkg.source) else {
            continue;
        };
        let Ok(root) = project.join(relative).canonicalize() else {
            continue;
        };
        let cached = resolve::path::cache_dir(&cache_root, &pkg.name, &root);
        let shown = if relative.is_empty() { "." } else { relative };
        text = text.replace(&cached.display().to_string(), shown);
    }
    text
}

/// `laplace new library <name>`: scaffold a function library in `<name>/`,
/// with laplace.toml, <name>.laplacelib (one documented `pub` function) and
/// tests/<name>.laplacetest covering it.
#[derive(Parser)]
#[command(name = "laplace new library")]
struct NewLibrary {
    /// The package's name
    name: String,
}

/// `self-update --check`'s exit status when a newer release exists.
const EXIT_UPDATE_AVAILABLE: u8 = 10;

fn run() -> Result<ExitCode, CliError> {
    let command = Cli::parse().command;
    if let Command::External(args) = command {
        // `new kernel` and `new model` are laplace-sample's; a function
        // library needs only the compiler.
        if args[0] == "new" && args.get(1).is_some_and(|a| a == "library") {
            let NewLibrary { name } = NewLibrary::parse_from(&args[1..]);
            let files = init::new_library(&name, &env::current_dir()?)?;
            println!("{}", init::new_library_summary(&name, &files));
            return Ok(ExitCode::SUCCESS);
        }
        return dispatch_to_sampler(args);
    }
    // `laplace doc pkg::kernel` for a kernel package (Phase 4.3): the
    // kernels are read by laplace-sample, which can parse them.
    if let Command::Doc { spec, html, .. } = &command {
        if is_kernel_package_spec(spec) {
            if *html {
                return Err(CliError::Message(
                    "--html is for function libraries; a kernel or model package's doc is plain \
                     text"
                        .to_string(),
                ));
            }
            return dispatch_to_sampler(vec!["sampler".into(), "doc".into(), spec.into()]);
        }
    }
    if let Command::Registry {
        command:
            RegistryCommand::Check {
                base,
                head,
                actor,
                index,
                report,
            },
    } = &command
    {
        return cmd_registry_check(base, head, actor, index.clone(), report.clone());
    }
    if let Command::SelfUpdate {
        check,
        target_version,
        yes,
    } = command
    {
        return cmd_self_update(check, target_version.as_deref(), yes);
    }
    run_command(command).map(|()| ExitCode::SUCCESS)
}

fn run_command(command: Command) -> Result<(), CliError> {
    match command {
        Command::Init { update, prune } => cmd_init(update, prune),
        Command::Build {
            file,
            output,
            check,
            validate,
            split_functions,
        } => cmd_build(&file, output, check, validate, split_functions),
        Command::Install { locked } => cmd_install(locked),
        Command::Add {
            package,
            git,
            path,
            tag,
            rev,
            subdir,
            offline,
        } => cmd_add(
            &package,
            git.as_deref(),
            path.as_deref(),
            tag.as_deref(),
            rev.as_deref(),
            subdir.as_deref(),
            offline,
        ),
        Command::Update { package, offline } => cmd_update(package.as_deref(), offline),
        Command::Remove { package, offline } => cmd_remove(&package, offline),
        Command::Doc { spec, html, output } => cmd_doc(&spec, html, output),
        Command::Release {
            version,
            dry_run,
            path,
            skip_sampler_tests,
            skip_tests,
        } => cmd_release(&version, dry_run, path, skip_sampler_tests, skip_tests),
        Command::Test {
            path,
            filter,
            no_run,
            cmdstan,
            require_coverage,
        } => cmd_test(
            path,
            &TestOptions {
                filter: filter.as_deref(),
                no_run,
                cmdstan: cmdstan.as_deref(),
                require_coverage,
            },
        ),
        Command::Search { query, offline } => cmd_search(&query, offline),
        Command::Publish {
            path,
            dry_run,
            skip_tests,
        } => cmd_publish(path, dry_run, skip_tests),
        Command::Yank { spec, undo } => cmd_yank(&spec, undo),
        Command::Registry {
            command:
                RegistryCommand::NewEntry {
                    name,
                    repo,
                    subdir,
                    owners,
                    issue,
                    date,
                    license,
                    authors,
                    description,
                    credits,
                    index,
                },
        } => {
            let mut entry = laplace::registry::index::IndexEntry::new(
                &name,
                &repo,
                owners,
                laplace::registry::index::Registration { issue, date },
            );
            entry.subdir = subdir;
            entry.license = license;
            entry.authors = authors;
            entry.description = description;
            entry.credits = credits;
            let root = match index {
                Some(dir) => dir,
                None => env::current_dir()?,
            };
            let path =
                laplace::registry::check::new_entry(&root, &entry).map_err(CliError::Message)?;
            println!("wrote {}", path.display());
            Ok(())
        }
        Command::Registry {
            command: RegistryCommand::Check { .. },
        } => unreachable!("handled in run()"),
        Command::Info { package, offline } => cmd_info(&package, offline),
        Command::Version { verbose } => {
            cmd_version(verbose);
            Ok(())
        }
        Command::Posterior {
            manifest,
            csv,
            data,
            thin,
            output,
            emit_data_only,
            cmdstan,
            seed,
        } => cmd_posterior(&PosteriorOptions {
            manifest: &manifest,
            csv: &csv,
            data: data.as_deref(),
            thin: thin as usize,
            output: output.as_deref(),
            emit_data_only: emit_data_only.as_deref(),
            cmdstan: cmdstan.as_deref(),
            seed,
        }),
        Command::SelfUpdate { .. } => unreachable!("handled in run()"),
        Command::External(_) => unreachable!("handled in run()"),
    }
}

/// Subcommands that belong to `laplace-sample`. Anything else unknown is
/// still clap's "unrecognized subcommand" error.
const SAMPLER_SUBCOMMANDS: [&str; 3] = ["sample", "sampler", "new"];
const SAMPLER_BINARY: &str = "laplace-sample";

/// Cargo-style dispatch (D1): find `laplace-sample` on PATH and run it with
/// the arguments unchanged (`laplace sample x` runs `laplace-sample sample x`),
/// passing its exit status through.
fn dispatch_to_sampler(args: Vec<OsString>) -> Result<ExitCode, CliError> {
    let name = args[0].to_string_lossy().into_owned();
    if !SAMPLER_SUBCOMMANDS.contains(&name.as_str()) {
        Cli::command()
            .error(
                clap::error::ErrorKind::InvalidSubcommand,
                format!("unrecognized subcommand '{name}'"),
            )
            .exit();
    }
    let binary = find_on_path(SAMPLER_BINARY).ok_or(CliError::SamplerMissing(name))?;
    warn_on_sampler_version_mismatch(&binary);
    let status = std::process::Command::new(binary).args(&args).status()?;
    // A signal-terminated child has no code; report plain failure.
    Ok(ExitCode::from(status.code().map_or(1, |c| c as u8)))
}

/// laplace and laplace-sample are released together with one version (Q20).
/// Ask the `laplace-sample` about to run for its version, and warn (never
/// fail) when it is not this compiler's: a mismatched pair may disagree on
/// files, flags or CSV columns.
fn warn_on_sampler_version_mismatch(binary: &Path) {
    if let Some(message) = sampler_version_mismatch(binary) {
        eprintln!("{message}");
    }
}

fn sampler_version_mismatch(binary: &Path) -> Option<String> {
    let ours = env!("CARGO_PKG_VERSION");
    let reported = std::process::Command::new(binary)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            // `laplace-sample 0.3.0`
            String::from_utf8_lossy(&o.stdout)
                .split_whitespace()
                .nth(1)
                .map(str::to_string)
        });
    if reported.as_deref() == Some(ours) {
        return None;
    }
    let theirs =
        reported.unwrap_or_else(|| "of unknown version (`--version` did not answer)".to_string());
    Some(format!(
        "warning: this is laplace {ours}, but laplace-sample at {} is {theirs}; the two are released \
         together and should be the same version\n  help: install laplace-sample {ours}: `cargo install \
         --locked --git https://github.com/laplace-lang/laplace --tag v{ours} laplace-sample` (from a laplace \
         checkout: `cargo install --locked --path laplace-sample --root ~/.local --force`)",
        binary.display()
    ))
}

/// `pkg::name` or `pkg` where laplace.lock records `pkg` as a kernel or
/// model package: laplace-sample, which can parse `.lapis`, documents
/// it.
fn is_kernel_package_spec(spec: &str) -> bool {
    let package = spec.split_once("::").map_or(spec, |(p, _)| p);
    let locked = resolve::lockfile::read_lockfile(Path::new("laplace.lock"))
        .ok()
        .and_then(|lock| lock.get(package).map(|p| !p.kind.is_functions()));
    // In the package's own folder (as for function libraries, rough edge
    // 47): its laplace.toml says what it is.
    locked.unwrap_or_else(|| {
        manifest::read_package_manifest(Path::new("laplace.toml"))
            .is_ok_and(|m| m.name == package && !m.kind.is_functions())
    })
}

fn find_on_path(program: &str) -> Option<PathBuf> {
    let file = format!("{program}{}", env::consts::EXE_SUFFIX);
    env::split_paths(&env::var_os("PATH")?)
        .map(|dir| dir.join(&file))
        .find(|p| p.is_file())
}

#[derive(Debug, thiserror::Error)]
enum CliError {
    // Rough edge 49: most users have no checkout, so the command that
    // needs none comes first.
    #[error(
        "`laplace {0}` needs the `laplace-sample` binary, which is not on PATH.\n\
         Sampling is optional and installed separately, with Rust's cargo:\n    \
         cargo install --locked --git https://github.com/laplace-lang/laplace --tag v{ver} laplace-sample\n\
         (from a laplace checkout: `cargo install --locked --path laplace-sample --root ~/.local --force`)\n\
         `laplace build` and the package commands do not need it.",
        ver = env!("CARGO_PKG_VERSION")
    )]
    SamplerMissing(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Init(#[from] init::InitError),
    #[error(transparent)]
    LibraryBlock(#[from] laplace::parser::library_block::LibraryBlockError),
    #[error(transparent)]
    Package(Box<package::PackageError>),
    #[error(transparent)]
    Pipeline(Box<pipeline::PipelineError>),
    #[error(transparent)]
    Resolve(Box<resolve::ResolveError>),
    #[error(transparent)]
    Manifest(#[from] manifest::ManifestError),
    #[error(transparent)]
    Lockfile(#[from] resolve::lockfile::LockfileError),
    #[error(transparent)]
    Docs(Box<docs::DocsError>),
    #[error(transparent)]
    Validate(Box<validate::ValidateError>),
    #[error(transparent)]
    Release(Box<release::ReleaseError>),
    #[error(transparent)]
    SelfUpdate(Box<self_update::SelfUpdateError>),
    #[error(transparent)]
    Test(Box<testing::TestError>),
    #[error("{0}")]
    Message(String),
    #[error(
        "{} is out of date with `laplace build` (run without --check to update it)",
        .0.display()
    )]
    CheckFailed(PathBuf),
}

impl From<testing::TestError> for CliError {
    fn from(err: testing::TestError) -> Self {
        CliError::Test(Box::new(err))
    }
}

// ResolveError is boxed above (clippy::result_large_err) -- write the
// conversion by hand so `?` still works directly on a plain ResolveError.
impl From<resolve::ResolveError> for CliError {
    fn from(err: resolve::ResolveError) -> Self {
        CliError::Resolve(Box::new(err))
    }
}

// PipelineError carries a CodegenError, which clippy flags as a large
// error type to return by value -- box it and write the conversion by
// hand so `?` still works on a plain PipelineError.
impl From<pipeline::PipelineError> for CliError {
    fn from(err: pipeline::PipelineError) -> Self {
        CliError::Pipeline(Box::new(err))
    }
}

impl From<package::PackageError> for CliError {
    fn from(err: package::PackageError) -> Self {
        CliError::Package(Box::new(err))
    }
}

impl From<docs::DocsError> for CliError {
    fn from(err: docs::DocsError) -> Self {
        CliError::Docs(Box::new(err))
    }
}

impl From<self_update::SelfUpdateError> for CliError {
    fn from(err: self_update::SelfUpdateError) -> Self {
        CliError::SelfUpdate(Box::new(err))
    }
}

impl From<release::ReleaseError> for CliError {
    fn from(err: release::ReleaseError) -> Self {
        CliError::Release(Box::new(err))
    }
}

impl From<validate::ValidateError> for CliError {
    fn from(err: validate::ValidateError) -> Self {
        CliError::Validate(Box::new(err))
    }
}

fn cmd_init(update: bool, prune: bool) -> Result<(), CliError> {
    let dir = env::current_dir()?;
    if update {
        return cmd_init_update(&dir, prune);
    }
    let summary = init::init(&dir)?;
    let scan = &summary.scan;

    println!("wrote laplace.toml for `{}`", summary.name);
    if let Some(dir_name) = &summary.renamed_from {
        println!(
            "note: the directory name `{dir_name}` is not a valid package name, so `{}` was used \
             instead -- {}",
            summary.name,
            manifest::PACKAGE_NAME_RULE,
        );
    }
    if scan.source_files == 0 {
        println!(
            "no .stan or .laplacelib files found in this directory -- exports is empty, add \
             entries by hand"
        );
    } else if summary.wrote_exports {
        if scan.included.is_empty() {
            println!(
                "none of the {} {} in the .stan sources has a `// @laplace` doc comment -- \
                 exports is empty, add entries by hand",
                scan.stan_functions.len(),
                pluralize(scan.stan_functions.len(), "function", "functions"),
            );
        } else {
            println!(
                "included {} exported {}: {}",
                scan.included.len(),
                pluralize(scan.included.len(), "function", "functions"),
                scan.included.join(", "),
            );
        }
        if !scan.excluded.is_empty() {
            println!(
                "note: {} undocumented {} left out of exports (add manually if this guess is \
                 wrong): {}",
                scan.excluded.len(),
                pluralize(scan.excluded.len(), "function", "functions"),
                scan.excluded.join(", "),
            );
        }
    } else {
        println!(
            "no `exports` key written: every source is .laplacelib, where `pub` decides what is \
             public"
        );
    }
    report_laplacelib_visibility(scan);
    report_undeclared_imports(scan, &[]);
    report_metadata_gaps(&summary.gaps);
    if summary.wrote_example_test {
        println!(
            "wrote tests/example.laplacetest -- replace it with real tests and run them with \
             `laplace test`"
        );
    }
    if summary.ignored_build {
        println!("added /build/ to .gitignore -- `laplace test` writes its output there");
    }
    Ok(())
}

/// What `init` could not fill in for the package metadata, and how to.
fn report_metadata_gaps(gaps: &init::MetadataGaps) {
    use laplace::metadata::LicenseGuess;
    const REQUIRED: &str = "the laplace-lang registry will require one";
    match &gaps.license {
        None => {}
        Some(LicenseGuess::Choose(options)) => println!(
            "note: the license file is a GNU license, whose SPDX id depends on \"only\" vs \"or \
             later\" -- set `license` to one of {} ({REQUIRED})",
            options
                .iter()
                .map(|o| format!("\"{o}\""))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Some(_) => println!(
            "note: no `license` set -- add an SPDX expression such as `license = \"MIT\"` \
             ({REQUIRED})"
        ),
    }
    if gaps.authors {
        println!(
            "note: `authors` is empty -- add `authors = [\"Your Name\"]` (the laplace-lang \
             registry will require at least one author)"
        );
    }
}

fn cmd_init_update(dir: &Path, prune: bool) -> Result<(), CliError> {
    let summary = init::update(dir, prune)?;

    for key in &summary.added_keys {
        println!("added missing `{key}`");
    }
    if !summary.added_exports.is_empty() {
        println!(
            "added {} newly documented {} to exports: {}",
            summary.added_exports.len(),
            pluralize(summary.added_exports.len(), "function", "functions"),
            summary.added_exports.join(", "),
        );
    }
    for (name, reason) in &summary.stale_exports {
        let why = match reason {
            init::StaleReason::Missing => "no .stan file defines it any more",
            init::StaleReason::LaplacelibItem => {
                "it is a .laplacelib item -- write `pub` in front of it instead"
            }
        };
        if summary.pruned {
            println!("removed `{name}` from exports: {why}");
        } else {
            eprintln!(
                "warning: exports lists `{name}`, but {why} (run `laplace init --update --prune` \
                 to remove it)"
            );
        }
    }
    if summary.changed {
        println!("updated laplace.toml for `{}`", summary.name);
    } else {
        println!("laplace.toml is up to date");
    }
    report_laplacelib_visibility(&summary.scan);
    let declared = manifest::read_package_manifest(&dir.join("laplace.toml"))
        .map(|m| m.dependencies.into_keys().collect::<Vec<_>>())
        .unwrap_or_default();
    report_undeclared_imports(&summary.scan, &declared);
    report_metadata_gaps(&summary.gaps);
    Ok(())
}

/// The pub/private summary for `.laplacelib` items, shared by `init` and
/// `init --update`.
fn report_laplacelib_visibility(scan: &init::SourceScan) {
    let documented: Vec<&String> = scan
        .already_pub
        .iter()
        .filter(|name| !scan.pub_undocumented.contains(name))
        .collect();
    if !documented.is_empty() {
        println!(
            "public (`pub`, documented): {}",
            documented
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        );
    }
    if !scan.pub_undocumented.is_empty() {
        println!(
            "public (`pub`) but undocumented -- `laplace doc` will have nothing to show until \
             you add a `// @laplace` comment: {}",
            scan.pub_undocumented.join(", "),
        );
    }
    if !scan.needs_pub.is_empty() {
        println!(
            "private (no `pub`; write `pub` in front of an item to publish it -- `exports` does \
             not apply to .laplacelib items): {}",
            scan.needs_pub.join(", "),
        );
    }
}

fn report_undeclared_imports(scan: &init::SourceScan, declared: &[String]) {
    let missing: Vec<&String> = scan
        .imports
        .iter()
        .filter(|i| !declared.contains(i))
        .collect();
    if !missing.is_empty() {
        println!(
            "note: the sources import {} -- add {} under [dependencies] in laplace.toml",
            missing
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            pluralize(missing.len(), "it", "them"),
        );
    }
}

fn cmd_build(
    file: &Path,
    output: Option<PathBuf>,
    check: bool,
    validate: bool,
    split_functions: bool,
) -> Result<(), CliError> {
    warn_unknown_manifest_keys();
    manifest::check_project_compiler_requirement(Path::new("laplace.toml"))?;
    let source = laplace::parser::brace_match::without_bom(fs::read_to_string(file)?);
    let library_block = parse_library_block(&source)?;
    let imports: &[ImportStatement] = library_block
        .as_ref()
        .map(|b| b.imports.as_slice())
        .unwrap_or(&[]);

    let lockfile_path = PathBuf::from("laplace.lock");
    let cache_root = default_cache_root();
    warn_about_a_stale_lock(&lockfile_path, false)?;
    let lock = resolve::lockfile::read_lockfile(&lockfile_path)?;
    let roots = lock.root_names();

    // Direct imports first, in `library { }` order, then every transitive
    // dependency sorted by name. Codegen re-orders dependency-first and
    // falls back to this order for packages with no ordering relation, so a
    // project with no transitive dependencies compiles exactly as it always
    // has.
    let mut order: Vec<String> = Vec::new();
    for import in imports {
        let Some(locked) = lock.get(&import.name) else {
            return Err(CliError::Message(format!(
                "`{}` is imported but not recorded in laplace.lock -- run `laplace add {}` first",
                import.name, import.name
            )));
        };
        if locked.kind.is_kernels() {
            return Err(CliError::Message(format!(
                "`{}` is a kernel package: its kernels are used from a .lapsampler's library {{ }} \
                 block (`laplace sample model.laplace --sampler <file>.lapsampler`), not from a model\n  \
                 help: remove `import {}` from this file's library {{ }} block",
                import.name, import.name
            )));
        }
        if locked.kind.is_models() {
            return Err(CliError::Message(format!(
                "`{}` is a model package: its functions are Lapis log densities, named by a \
                 .lapsampler's target {{ }} (`log_density = {}::<function>(...)`), not Stan \
                 functions\n  help: remove `import {}` from this file's library {{ }} block",
                import.name, import.name, import.name
            )));
        }
        if !roots.iter().any(|r| r == &import.name) {
            return Err(CliError::Message(format!(
                "`{}` is imported but is only a transitive dependency (some other package pulls \
                 it in) -- a package's imports are private, so run `laplace add {}` to depend on \
                 it directly",
                import.name, import.name
            )));
        }
        order.push(import.name.clone());
    }
    let direct_count = order.len();
    for locked in lock.closure(&order.clone()) {
        if !order.iter().any(|n| n == &locked.name) {
            order.push(locked.name.clone());
        }
    }

    let mut installed = Vec::with_capacity(order.len());
    for name in &order {
        let locked = lock.get(name).ok_or_else(|| {
            CliError::Message(format!(
                "`{name}` is required by another locked package but has no laplace.lock entry -- \
                 the lockfile is inconsistent; re-run `laplace add`"
            ))
        })?;
        let (package_dir, note) =
            resolve::installed_package_dir(&lockfile_path, &cache_root, locked)?;
        print_notes(note.as_slice());
        if !package_dir.is_dir() {
            return Err(CliError::Message(format!(
                "`{}@{}` is in laplace.lock but not installed -- run `laplace install` first",
                locked.name, locked.version
            )));
        }
        // A path dependency is read from its cached copy, but its errors
        // name the folder the user edits (rough edge 67).
        let display = resolve::path::parse_path_source(&locked.source).map(PathBuf::from);
        installed.push(package::load_as(
            &package_dir,
            display.as_deref(),
            &locked.name,
        )?);
    }

    let options = CodegenOptions {
        split_functions,
        ..Default::default()
    };
    let generated = pipeline::compile(pipeline::CompileRequest {
        source: &source,
        source_name: file
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| file.display().to_string()),
        installed: &installed,
        options,
    })?;
    for warning in &generated.warnings {
        eprintln!("{warning}");
    }
    let output_path = resolve_output_path(file, output);
    let output_dir = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    // Stage 2 of a model with `posterior quantities`, and its manifest,
    // go next to stage 1: `model.stan` -> `model.posterior.stan` and
    // `model.posterior.json`.
    let stage2 = generated.posterior.as_deref().map(|stage| {
        let stem = output_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "model".to_string());
        let stage2_path = output_dir.join(format!("{stem}.posterior.stan"));
        let manifest_path = output_dir.join(format!("{stem}.posterior.json"));
        let file_name = |p: &Path| {
            p.file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default()
        };
        let manifest = stage
            .manifest
            .to_json(&file_name(&output_path), &file_name(&stage2_path));
        (stage, stage2_path, manifest_path, manifest)
    });

    if check {
        let existing = fs::read_to_string(&output_path).unwrap_or_default();
        if existing != generated.source {
            return Err(CliError::CheckFailed(output_path));
        }
        for file in &generated.function_files {
            let path = output_dir.join(&file.file_name);
            if fs::read_to_string(&path).unwrap_or_default() != file.contents {
                return Err(CliError::CheckFailed(path));
            }
        }
        if let Some((stage, stage2_path, manifest_path, manifest)) = &stage2 {
            if fs::read_to_string(stage2_path).unwrap_or_default() != stage.program.source {
                return Err(CliError::CheckFailed(stage2_path.clone()));
            }
            if fs::read_to_string(manifest_path).unwrap_or_default() != *manifest {
                return Err(CliError::CheckFailed(manifest_path.clone()));
            }
        }
        println!("{} is up to date", output_path.display());
        return Ok(());
    }

    fs::create_dir_all(&output_dir)?;
    fs::write(&output_path, &generated.source)?;
    for file in &generated.function_files {
        fs::write(output_dir.join(&file.file_name), &file.contents)?;
    }
    if let Some((stage, stage2_path, manifest_path, manifest)) = &stage2 {
        fs::write(stage2_path, &stage.program.source)?;
        fs::write(manifest_path, manifest)?;
    } else {
        // The block is gone: a stage 2 from an earlier build would be run
        // by `laplace sample` as if it were current. Only laplace's own
        // files are removed, recognised by their first bytes.
        let stem = output_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let old_stage2 = output_dir.join(format!("{stem}.posterior.stan"));
        let old_manifest = output_dir.join(format!("{stem}.posterior.json"));
        let ours = fs::read_to_string(&old_stage2).is_ok_and(|t| t.starts_with("// stage 2 of "))
            && fs::read_to_string(&old_manifest).is_ok_and(|t| t.starts_with("{\n  \"format\": "));
        if ours {
            fs::remove_file(&old_stage2)?;
            fs::remove_file(&old_manifest)?;
            println!(
                "removed {} and {} (the model has no `posterior quantities` block any more)",
                old_stage2.display(),
                old_manifest.display()
            );
        }
    }

    let lines = generated.source.lines().count();
    println!(
        "wrote {} ({} {}, {} {}{})",
        output_path.display(),
        lines,
        pluralize(lines, "line", "lines"),
        direct_count,
        pluralize(direct_count, "dependency", "dependencies"),
        match order.len() - direct_count {
            0 => String::new(),
            n => format!(" + {n} transitive"),
        },
    );

    if let Some((stage, stage2_path, manifest_path, _)) = &stage2 {
        let lines = stage.program.source.lines().count();
        let lifted = stage.manifest.variables.len();
        println!(
            "wrote {} ({} {}, stage 2: posterior quantities over {} {})",
            stage2_path.display(),
            lines,
            pluralize(lines, "line", "lines"),
            lifted,
            pluralize(lifted, "variable", "variables"),
        );
        println!("wrote {}", manifest_path.display());
    }
    for file in &generated.function_files {
        let path = output_dir.join(&file.file_name);
        println!("wrote {} ({})", path.display(), file.packages.join(", "),);
    }
    if !generated.function_files.is_empty() {
        println!(
            "note: keep the .stanfunctions files next to {} and compile with the include path \
             set to that directory -- `stanc --include-paths={}`, or \
             `cmdstan_model(..., include_paths = \"{}\")` in cmdstanr",
            output_path.display(),
            output_dir.display(),
            output_dir.display(),
        );
    }

    // `#include` lines are copied as they are, and Stan resolves them
    // against its include paths, not against the file that has them: name
    // the folder they were written relative to (rough edge 37).
    let source_dir = file
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf();
    // Only the model's own: `--split-functions` writes `#include` lines
    // for files it puts next to the output, which already resolve.
    let includes = generated.source.lines().any(|l| {
        l.trim_start().strip_prefix("#include").is_some_and(|rest| {
            let name = rest
                .trim()
                .trim_matches(|c| c == '"' || c == '<' || c == '>');
            !generated.function_files.iter().any(|f| f.file_name == name)
        })
    });
    if includes {
        println!(
            "note: {} keeps the model's `#include` lines; Stan looks for those files in its \
             include paths, so compile with `{}` among them -- `stanc --include-paths={}`, or \
             `cmdstan_model(..., include_paths = \"{}\")` in cmdstanr",
            output_path.display(),
            source_dir.display(),
            source_dir.display(),
            source_dir.display(),
        );
    }

    if validate {
        let extra = if includes { vec![source_dir] } else { vec![] };
        validate::validate_with_includes(&stanc_command(), &output_path, &generated, &extra)?;
        if let Some((stage, stage2_path, _, _)) = &stage2 {
            validate::validate_with_includes(
                &stanc_command(),
                stage2_path,
                &stage.program,
                &extra,
            )?;
        }
        println!("stanc: OK");
    }

    Ok(())
}

struct PosteriorOptions<'a> {
    manifest: &'a Path,
    csv: &'a [PathBuf],
    data: Option<&'a Path>,
    thin: usize,
    output: Option<&'a Path>,
    emit_data_only: Option<&'a Path>,
    cmdstan: Option<&'a Path>,
    seed: Option<u64>,
}

/// `laplace posterior`: stage 1's draws in, the block's results out.
fn cmd_posterior(options: &PosteriorOptions<'_>) -> Result<(), CliError> {
    use laplace::posterior::draws::{self, ManifestFile};

    let manifest_path = options.manifest;
    if manifest_path.extension().is_some_and(|e| e == "laplace") {
        let stem = manifest_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        return Err(CliError::Message(format!(
            "`laplace posterior` takes the manifest `laplace build` writes, not the model\n  \
             help: laplace posterior build/{stem}.posterior.json --csv ..."
        )));
    }
    let read = |path: &Path| {
        fs::read_to_string(path)
            .map_err(|e| CliError::Message(format!("cannot read {}: {e}", path.display())))
    };
    let manifest = ManifestFile::parse(manifest_path, &read(manifest_path)?)
        .map_err(|e| CliError::Message(e.to_string()))?;
    let build_dir = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf();
    let stage2_path = build_dir.join(&manifest.stage2);
    let stage2_source = read(&stage2_path)?;

    let columns = draws::csv_columns(&manifest);
    let mut chains = Vec::with_capacity(options.csv.len());
    for path in options.csv {
        chains.push(
            draws::read_csv(path, &read(path)?, &columns)
                .map_err(|e| CliError::Message(e.to_string()))?,
        );
    }
    let needed = draws::model_data_names(&manifest, &stage2_source);
    if options.data.is_none() && !needed.is_empty() {
        return Err(CliError::Message(format!(
            "stage 2 reads the model's data ({}), like stage 1\n  help: pass the same data \
             file: --data <file>",
            needed
                .iter()
                .map(|n| format!("`{n}`"))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    let user_data = options
        .data
        .map(|path| laplace::stan_data::read(path, &stage2_source, Some(&needed)))
        .transpose()
        .map_err(|e| CliError::Message(e.to_string()))?;
    let data = draws::stage2_data(
        &manifest,
        &stage2_source,
        &chains,
        user_data.as_deref(),
        options.thin,
    )
    .map_err(|e| CliError::Message(e.to_string()))?;
    for warning in &data.warnings {
        eprintln!("warning: {warning}");
    }

    if let Some(path) = options.emit_data_only {
        fs::write(path, &data.json)?;
        println!(
            "wrote {} ({} draws from {} {})",
            path.display(),
            data.draws,
            chains.len(),
            pluralize(chains.len(), "file", "files")
        );
        return Ok(());
    }

    let root = testing::cmdstan::find_cmdstan(options.cmdstan, home_dir().as_deref()).ok_or_else(
        || {
            CliError::Message(
                "`laplace posterior` runs stage 2 with CmdStan, and none was found\n  help: set \
                 CMDSTAN or pass --cmdstan <dir> (cmdstanr's `install_cmdstan()` puts it in \
                 ~/.cmdstan); or write the data with --emit-data-only <file> and run stage 2 \
                 with any Stan interface"
                    .to_string(),
            )
        },
    )?;
    let canonical = stage2_path
        .canonicalize()
        .unwrap_or_else(|_| stage2_path.clone());
    // `~/.laplace/cache/posterior/<stage 2 file>-<hash of its path>/`: one
    // build per stage 2 file, outside the project.
    let work_dir = {
        use sha2::{Digest, Sha256};
        let hash = format!(
            "{:x}",
            Sha256::digest(canonical.to_string_lossy().as_bytes())
        );
        laplace_home().join("cache").join("posterior").join(format!(
            "{}-{}",
            manifest.stage2,
            &hash[..12]
        ))
    };
    let backend = testing::cmdstan::CmdStan {
        root: root.clone(),
        work_dir: work_dir.clone(),
    };
    if backend.needs_build(&stage2_path) {
        eprintln!(
            "Compiling {} with CmdStan ({}); cached afterwards",
            stage2_path.display(),
            root.display()
        );
    }
    let exe = backend
        .build(&stage2_path, std::slice::from_ref(&build_dir))
        .map_err(|e| match e {
            testing::cmdstan::BackendError::Compile { output, .. } => CliError::Message(format!(
                "stage 2 ({}) does not compile with CmdStan:\n{output}",
                stage2_path.display()
            )),
            other => CliError::Message(other.to_string()),
        })?;

    let seed = options
        .seed
        .or_else(|| chains.first().and_then(|c| c.seed))
        .unwrap_or(1);
    let data_path = work_dir.join("data.json");
    let output_csv = work_dir.join("output.csv");
    fs::write(&data_path, &data.json)?;
    let run = std::process::Command::new(&exe)
        .current_dir(&work_dir)
        .args([
            "sample",
            "algorithm=fixed_param",
            "num_samples=1",
            "num_warmup=0",
        ])
        .arg("data")
        .arg(format!("file={}", data_path.display()))
        .args(["random", &format!("seed={seed}")])
        .arg("output")
        .arg(format!("file={}", output_csv.display()))
        // Stage 2's results are what the user reads: all the digits.
        .arg("sig_figs=18")
        .output()
        .map_err(|e| CliError::Message(format!("could not run {}: {e}", exe.display())))?;
    if !run.status.success() {
        let staged = work_dir.join(&manifest.stage2);
        let said = format!(
            "{}{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        )
        .replace(
            &staged.display().to_string(),
            &stage2_path.display().to_string(),
        );
        let said: Vec<&str> = said.lines().filter(|l| !l.trim().is_empty()).collect();
        // CmdStan prints its whole configuration first; what went wrong
        // is on the `Exception` / `Error` lines when it says so.
        let errors: Vec<&str> = said
            .iter()
            .copied()
            .filter(|l| l.contains("Exception") || l.contains("Error"))
            .collect();
        let tail = if errors.is_empty() {
            &said[said.len().saturating_sub(15)..]
        } else {
            &errors[..]
        };
        return Err(CliError::Message(format!(
            "stage 2 failed:\n{}",
            tail.join("\n")
        )));
    }

    let outputs: Vec<&str> = manifest.outputs.iter().map(String::as_str).collect();
    let row = draws::read_csv(&output_csv, &read(&output_csv)?, &outputs)
        .map_err(|e| CliError::Message(e.to_string()))?;
    let values = row.rows.first().cloned().unwrap_or_default();
    use sha2::{Digest, Sha256};
    let provenance = draws::Provenance {
        source: manifest.source.clone(),
        stage2: stage2_path.display().to_string(),
        stage2_sha256: format!("{:x}", Sha256::digest(stage2_source.as_bytes())),
        draw_files: options
            .csv
            .iter()
            .map(|p| p.display().to_string())
            .collect(),
        draws: data.draws,
        thin: options.thin,
        seed,
        runner: format!(
            "CmdStan ({})",
            root.file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| root.display().to_string())
        ),
    };
    let result = draws::render_output(&manifest, &row.columns, &values, &provenance)
        .map_err(|e| CliError::Message(e.to_string()))?;

    let output = match options.output {
        Some(path) => path.to_path_buf(),
        None => {
            let stem = Path::new(&manifest.source)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "model".to_string());
            let name = format!("{stem}-posterior.json");
            match options.csv[0]
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
            {
                Some(dir) => dir.join(name),
                None => PathBuf::from(name),
            }
        }
    };
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(&output, result)?;
    println!(
        "wrote {} ({} {} over {} draws)",
        output.display(),
        manifest.outputs.len(),
        pluralize(manifest.outputs.len(), "quantity", "quantities"),
        data.draws
    );
    Ok(())
}

/// Which `stanc` binary/command to invoke for `--validate`: `LAPLACE_STANC`
/// (so tests never depend on a real stanc install), else CmdStan's own
/// `bin/stanc` when CmdStan is found, else `stanc` on PATH -- the same
/// order `laplace test --no-run` uses.
fn stanc_command() -> String {
    env::var("LAPLACE_STANC").unwrap_or_else(|_| {
        testing::cmdstan::find_cmdstan(None, home_dir().as_deref())
            .map(|root| root.join("bin").join("stanc"))
            .filter(|stanc| stanc.is_file())
            .map_or_else(|| "stanc".to_string(), |stanc| stanc.display().to_string())
    })
}

fn default_output_path(file: &Path) -> PathBuf {
    PathBuf::from("build").join(output_file_name(file))
}

/// `-o/--output` names a file, but a directory is accepted too: an existing
/// directory, or a path spelled with a trailing separator, gets
/// `<name>.stan` appended rather than failing with a bare "Is a directory".
fn resolve_output_path(file: &Path, output: Option<PathBuf>) -> PathBuf {
    match output {
        None => default_output_path(file),
        Some(path) => {
            let names_a_dir = path.is_dir()
                || path
                    .as_os_str()
                    .to_str()
                    .is_some_and(|s| s.ends_with(std::path::MAIN_SEPARATOR) || s.ends_with('/'));
            if names_a_dir {
                path.join(output_file_name(file))
            } else {
                path
            }
        }
    }
}

fn output_file_name(file: &Path) -> String {
    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    format!("{stem}.stan")
}

fn pluralize(count: usize, singular: &'static str, plural: &'static str) -> &'static str {
    if count == 1 {
        singular
    } else {
        plural
    }
}

fn cmd_install(locked: bool) -> Result<(), CliError> {
    warn_unknown_manifest_keys();
    manifest::check_project_compiler_requirement(Path::new("laplace.toml"))?;
    let lockfile_path = PathBuf::from("laplace.lock");
    let registry = Registry::new(registry_root());
    let cache_root = default_cache_root();

    warn_about_a_stale_lock(&lockfile_path, true)?;
    let installed = resolve::install(&lockfile_path, &registry, &cache_root, locked)?;
    print_notes(&installed.notes);
    println!(
        "installed {} {}",
        installed.packages.len(),
        pluralize(installed.packages.len(), "package", "packages"),
    );
    Ok(())
}

/// Rough edges 43 and 44: say when laplace.lock no longer matches
/// laplace.toml. Without a lock while laplace.toml lists dependencies,
/// `install` (`missing_is_error`) fails rather than install nothing.
/// Best effort otherwise: a laplace.toml this cannot read is the business
/// of the commands that resolve.
fn warn_about_a_stale_lock(lockfile_path: &Path, missing_is_error: bool) -> Result<(), CliError> {
    let Ok(project) = manifest::read_project_manifest(Path::new("laplace.toml")) else {
        return Ok(());
    };
    if !lockfile_path.exists() {
        if missing_is_error && !project.dependencies.is_empty() {
            return Err(CliError::Message(format!(
                "laplace.toml lists {} but there is no laplace.lock, so there is nothing to \
                 install\n  help: run `laplace update` to resolve and lock them (`install` \
                 only restores what a lock pins)",
                project
                    .dependencies
                    .keys()
                    .map(|n| format!("`{n}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        return Ok(());
    }
    if let Ok(lock) = resolve::lockfile::read_lockfile(lockfile_path) {
        for warning in resolve::stale_lock_warnings(&project, &lock) {
            eprintln!("warning: {warning}");
        }
    }
    Ok(())
}

/// Print what the resolver noticed: information to stdout, warnings to
/// stderr.
/// Rough edge 63: a misspelled top-level key in laplace.toml is ignored,
/// so say so.
fn warn_unknown_manifest_keys() {
    for warning in manifest::unknown_key_warnings(Path::new("laplace.toml")) {
        eprintln!("warning: {warning}");
    }
}

fn print_notes(notes: &[resolve::Note]) {
    for note in notes {
        if note.is_warning() {
            eprintln!("warning: {note}");
        } else {
            println!("{note}");
        }
    }
}

fn cmd_add(
    spec: &str,
    git: Option<&str>,
    path: Option<&str>,
    tag: Option<&str>,
    rev: Option<&str>,
    subdir: Option<&str>,
    offline: bool,
) -> Result<(), CliError> {
    warn_unknown_manifest_keys();
    let project_manifest_path = PathBuf::from("laplace.toml");
    let lockfile_path = PathBuf::from("laplace.lock");
    let cache_root = default_cache_root();

    let (name, _) = parse_package_spec(spec);
    if !manifest::is_valid_package_name(name) {
        return Err(CliError::Message(format!(
            "invalid package name `{name}`: {}",
            manifest::PACKAGE_NAME_RULE
        )));
    }

    if let Some(url) = git {
        let registry = resolving_registry(offline);
        let resolved = resolve::add_git(
            &project_manifest_path,
            &lockfile_path,
            &registry,
            &cache_root,
            spec,
            url,
            tag,
            rev,
            subdir,
        )?;
        print_notes(&resolved.notes);
        let locked = resolved.locked;
        println!("added {}@{} (git)", locked.name, locked.version);
        return Ok(());
    }

    if let Some(dir) = path {
        if tag.is_some() || rev.is_some() {
            return Err(CliError::Message(
                "--tag/--rev only apply together with --git".to_string(),
            ));
        }
        let registry = resolving_registry(offline);
        let resolved = resolve::add_path(
            &project_manifest_path,
            &lockfile_path,
            &registry,
            &cache_root,
            spec,
            dir,
            subdir,
        )?;
        print_notes(&resolved.notes);
        let locked = resolved.locked;
        println!(
            "added {}@{} ({})",
            locked.name, locked.version, locked.source
        );
        return Ok(());
    }

    if tag.is_some() || rev.is_some() || subdir.is_some() {
        return Err(CliError::Message(
            "--tag/--rev/--subdir only apply together with --git (or --path, for --subdir)"
                .to_string(),
        ));
    }

    let (name, version) = parse_package_spec(spec);
    let registry = resolving_registry(offline);
    let resolved = resolve::add(
        &project_manifest_path,
        &lockfile_path,
        &registry,
        &cache_root,
        name,
        version,
    )?;
    print_notes(&resolved.notes);
    let locked = resolved.locked;
    println!("added {}@{}", locked.name, locked.version);
    Ok(())
}

fn cmd_update(package: Option<&str>, offline: bool) -> Result<(), CliError> {
    warn_unknown_manifest_keys();
    let project_manifest_path = PathBuf::from("laplace.toml");
    let lockfile_path = PathBuf::from("laplace.lock");
    let registry = resolving_registry(offline);
    let cache_root = default_cache_root();

    let Some(package) = package else {
        let relocked = resolve::update_all(
            &project_manifest_path,
            &lockfile_path,
            &registry,
            &cache_root,
        )?;
        print_notes(&relocked.notes);
        print_lock_changes(&relocked.changes, "everything is up to date");
        return Ok(());
    };

    let resolved = resolve::update(
        &project_manifest_path,
        &lockfile_path,
        &registry,
        &cache_root,
        package,
    )?;
    print_notes(&resolved.notes);
    let locked = resolved.locked;
    println!("updated {} to {}", locked.name, locked.version);
    Ok(())
}

fn cmd_remove(package: &str, offline: bool) -> Result<(), CliError> {
    warn_unknown_manifest_keys();
    let relocked = resolve::remove(
        Path::new("laplace.toml"),
        Path::new("laplace.lock"),
        &resolving_registry(offline),
        &default_cache_root(),
        package,
    )?;
    print_notes(&relocked.notes);
    println!("removed {package} from laplace.toml");
    print_lock_changes(&relocked.changes, "laplace.lock is unchanged");
    Ok(())
}

/// One line per package whose locked version changed.
fn print_lock_changes(changes: &[resolve::LockChange], none: &str) {
    if changes.is_empty() {
        println!("{none}");
    }
    for (name, old, new) in changes {
        match (old, new) {
            (Some(old), Some(new)) => println!("updated {name} {old} -> {new}"),
            (None, Some(new)) => println!("added {name}@{new}"),
            (Some(old), None) => println!("removed {name}@{old} from laplace.lock"),
            (None, None) => {}
        }
    }
}

fn cmd_doc(spec: &str, html: bool, output: Option<PathBuf>) -> Result<(), CliError> {
    manifest::check_project_compiler_requirement(Path::new("laplace.toml"))?;
    let lockfile_path = PathBuf::from("laplace.lock");
    let cache_root = default_cache_root();

    let (text, page) = match spec.split_once("::") {
        Some((package, func)) => {
            match docs::lookup_any(&lockfile_path, &cache_root, package, func)? {
                docs::Found::Functions(overloads) => (
                    docs::render_overloads(package, &overloads),
                    docs::render_html_overloads(package, &overloads),
                ),
                docs::Found::Item(item) => (
                    docs::render_item(package, &item),
                    docs::render_html_item(package, &item),
                ),
            }
        }
        None if manifest::is_valid_package_name(spec) => {
            let overview = docs::package_overview(&lockfile_path, &cache_root, spec)?;
            (
                docs::render_overview(&overview),
                docs::render_html_overview(&overview),
            )
        }
        None => {
            return Err(CliError::Message(format!(
                "expected `<package>::<function>` or `<package>`, got `{spec}`"
            )))
        }
    };

    if html {
        let output = output
            .ok_or_else(|| CliError::Message("--html requires -o/--output <path>".to_string()))?;
        fs::write(&output, page)?;
        println!("wrote {}", output.display());
    } else {
        print!("{text}");
    }
    Ok(())
}

fn cmd_release(
    bump: &str,
    dry_run: bool,
    path: Option<PathBuf>,
    skip_sampler_tests: bool,
    skip_tests: bool,
) -> Result<(), CliError> {
    let start = match path {
        Some(path) => path,
        None => env::current_dir()?,
    };
    let package_dir = release::find_package_dir(&start)?;
    let mut plan = release::plan(&package_dir, bump)?;
    if !plan.kernels.is_empty() {
        sampler_release_gate(&plan, skip_sampler_tests)?;
    } else if plan.models {
        model_release_gate(&package_dir, &plan, skip_tests)?;
    } else {
        test_release_gate(&package_dir, &mut plan, skip_tests)?;
    }

    for warning in &plan.warnings {
        eprintln!("warning: {warning}");
    }
    if plan.new == plan.current {
        println!(
            "releasing {} {} (tag `{}`: {})",
            plan.package, plan.new, plan.tag, plan.tag_reason
        );
    } else {
        println!(
            "releasing {} {} -> {} (tag `{}`: {})",
            plan.package, plan.current, plan.new, plan.tag, plan.tag_reason
        );
    }
    // Rough edge 47: "will commit" used to be printed while it committed.
    // A dry run says what it would do; a real release says what it did,
    // once it has.
    if dry_run {
        for (i, step) in plan.steps.iter().enumerate() {
            println!("  {}. would {step}", i + 1);
        }
        println!("dry run: nothing was changed");
        return Ok(());
    }
    release::execute(&plan)?;
    for (i, step) in plan.steps.iter().enumerate() {
        println!("  {}. done: {step}", i + 1);
    }
    println!(
        "released {} {} -- depend on it with `laplace add {} --git <url> --tag {}`",
        plan.package, plan.new, plan.package, plan.tag
    );
    Ok(())
}

/// The release gate for a kernel package (Phase 5.3, D6): every kernel must
/// pass the reference suite's must-pass tier. Runs before anything is
/// printed as a step, so `--dry-run` answers "would this release pass" too.
fn sampler_release_gate(plan: &release::ReleasePlan, skip: bool) -> Result<(), CliError> {
    if skip {
        eprintln!(
            "warning: --skip-sampler-tests: {} kernel(s) of `{}` are released without the must-pass \
             sampler tests",
            plan.kernels.len(),
            plan.package
        );
        return Ok(());
    }
    let binary = find_on_path(SAMPLER_BINARY).ok_or_else(|| {
        CliError::Message(format!(
            "`{}` is a kernel package: releasing it runs each kernel through `laplace sampler test \
             --tier must-pass`, which needs the `laplace-sample` binary on PATH\n  help: install it \
             (`cargo install --path laplace-sample`), or pass --skip-sampler-tests",
            plan.package
        ))
    })?;
    warn_on_sampler_version_mismatch(&binary);
    let failed = run_kernel_tests(&binary, &plan.kernels)?;
    if failed.is_empty() {
        return Ok(());
    }
    Err(CliError::Message(format!(
        "not released: {} did not pass the must-pass sampler tests (the tables above say which target and \
         why)\n  help: fix the kernel, or give it more draws if it did not converge, in the test \
         file named after it (kernels/NAME.lapis reads tests/NAME.test.toml; a population \
         kernel runs through tests/NAME.lapsampler and is judged by nested R-hat); \
         --skip-sampler-tests releases without the gate",
        failed.join(", ")
    )))
}

/// Run each kernel through `laplace sampler test --tier must-pass`; the
/// kernels that did not pass.
fn run_kernel_tests(binary: &Path, kernels: &[PathBuf]) -> Result<Vec<String>, CliError> {
    let mut failed = vec![];
    for kernel in kernels {
        println!("laplace sampler test {} --tier must-pass", kernel.display());
        let status = std::process::Command::new(binary)
            .args(["sampler", "test"])
            .arg(kernel)
            .args(["--tier", "must-pass"])
            .status()?;
        if !status.success() {
            failed.push(kernel.display().to_string());
        }
    }
    Ok(failed)
}

/// A kernel package's kernel files, `kernels/<name>.lapis`, sorted.
fn kernel_files(package_dir: &Path) -> Result<Vec<PathBuf>, CliError> {
    Ok(package::kernel_names(package_dir)?
        .into_iter()
        .map(|k| package::lapis_file(&package_dir.join(package::KERNELS_DIR), &k))
        .collect())
}

/// `laplace-sample` for testing a kernel or model package, or an error
/// saying `doing` needs it.
fn sampler_binary_for(package: &str, what: &str, doing: &str) -> Result<PathBuf, CliError> {
    let binary = find_on_path(SAMPLER_BINARY).ok_or_else(|| {
        CliError::Message(format!(
            "`{package}` is a {what} package: `{doing}` runs its tests with the `laplace-sample` \
             binary, which is not on PATH\n  help: install it (`cargo install --locked --git \
             https://github.com/laplace-lang/laplace --tag v{ver} laplace-sample`){}",
            if what == "model" {
                format!(
                    ", and the laplace-jax runtime (`pip install \"laplace-jax @ \
                     git+https://github.com/laplace-lang/laplace@v{ver}#subdirectory=laplace-jax\"`)",
                    ver = env!("CARGO_PKG_VERSION")
                )
            } else {
                String::new()
            },
            ver = env!("CARGO_PKG_VERSION")
        ))
    })?;
    warn_on_sampler_version_mismatch(&binary);
    Ok(binary)
}

/// Run a model package's tests: `laplace sampler test-models <dir>`.
/// `Ok(true)` when every case passed (and, if required, every function is
/// covered). The report is the child's.
fn run_model_tests(
    binary: &Path,
    package_dir: &Path,
    filter: Option<&str>,
    require_coverage: bool,
) -> Result<bool, CliError> {
    let mut cmd = std::process::Command::new(binary);
    cmd.args(["sampler", "test-models"]).arg(package_dir);
    if let Some(f) = filter {
        cmd.args(["--filter", f]);
    }
    if require_coverage {
        cmd.arg("--require-coverage");
    }
    Ok(cmd.status()?.success())
}

/// The release gate for a model package: its tests must pass on the JAX
/// backend, with every function covered, as the registry requires.
fn model_release_gate(
    package_dir: &Path,
    plan: &release::ReleasePlan,
    skip: bool,
) -> Result<(), CliError> {
    if skip {
        eprintln!(
            "warning: --skip-tests: `{}` is released without running its tests",
            plan.package
        );
        return Ok(());
    }
    let binary = sampler_binary_for(&plan.package, "model", "laplace release")
        .map_err(|e| CliError::Message(format!("{e}, or pass --skip-tests")))?;
    println!("release gate: laplace test");
    if run_model_tests(&binary, package_dir, None, true)? {
        return Ok(());
    }
    Err(CliError::Message(format!(
        "not released: the tests of `{}` failed or do not cover every function (the report \
         above says which)\n  help: fix them, or pass --skip-tests",
        plan.package
    )))
}

/// What `laplace test` was asked to do.
struct TestOptions<'a> {
    filter: Option<&'a str>,
    no_run: bool,
    cmdstan: Option<&'a Path>,
    require_coverage: bool,
}

fn cmd_test(path: Option<PathBuf>, options: &TestOptions<'_>) -> Result<(), CliError> {
    let start = match path {
        Some(path) => path,
        None => env::current_dir()?,
    };
    let package_dir = release::find_package_dir(&start)?;
    let manifest = manifest::read_package_manifest(&package_dir.join("laplace.toml"))?;
    match manifest.kind {
        manifest::PackageKind::Functions => {
            if let Ok(sources) = package::read_package_sources(&package_dir) {
                if let Some(w) = package::unread_warning(&sources.unread) {
                    eprintln!("warning: {w}");
                }
            }
        }
        manifest::PackageKind::Models => {
            if options.no_run || options.cmdstan.is_some() {
                return Err(CliError::Message(
                    "--no-run and --cmdstan are for function libraries; a model package's \
                     tests run on the JAX backend"
                        .into(),
                ));
            }
            let binary = sampler_binary_for(&manifest.name, "model", "laplace test")?;
            return if run_model_tests(
                &binary,
                &package_dir,
                options.filter,
                options.require_coverage,
            )? {
                Ok(())
            } else {
                Err(CliError::Message(format!(
                    "the tests of `{}` failed",
                    manifest.name
                )))
            };
        }
        manifest::PackageKind::Kernels => {
            if options.no_run || options.cmdstan.is_some() || options.require_coverage {
                return Err(CliError::Message(
                    "--no-run, --cmdstan and --require-coverage are for function libraries; a \
                     kernel package's tests are its kernels' must-pass sampler tests"
                        .into(),
                ));
            }
            let binary = sampler_binary_for(&manifest.name, "kernel", "laplace test")?;
            let kernels: Vec<PathBuf> = kernel_files(&package_dir)?
                .into_iter()
                .filter(|k| {
                    options.filter.is_none_or(|f| {
                        k.file_stem()
                            .is_some_and(|s| s.to_string_lossy().contains(f))
                    })
                })
                .collect();
            if kernels.is_empty() {
                println!(
                    "no kernel of `{}` has a name containing {:?}",
                    manifest.name,
                    options.filter.unwrap_or_default()
                );
                return Ok(());
            }
            let failed = run_kernel_tests(&binary, &kernels)?;
            return if failed.is_empty() {
                Ok(())
            } else {
                Err(CliError::Message(format!(
                    "{} did not pass the must-pass sampler tests",
                    failed.join(", ")
                )))
            };
        }
    }
    let prepared = testing::prepare(&package_dir, options.filter, &default_cache_root())?;
    print_notes(&prepared.notes);
    let program = &prepared.program;
    for warning in &program.generated.warnings {
        eprintln!("warning: {warning}");
    }
    let coverage_ok = report_coverage(
        &program.package,
        &prepared.coverage,
        options.require_coverage,
    );

    if prepared.files == 0 {
        println!(
            "no tests: {} has no .laplacetest files",
            package_dir.join(testing::TESTS_DIR).display()
        );
        return finish_tests(true, coverage_ok, &program.package);
    }
    let file = testing::write_program(&package_dir, program)?;
    // Relative to where the command was run, as `laplace build` prints it
    // (rough edge 47).
    let shown = env::current_dir()
        .ok()
        .and_then(|cwd| file.strip_prefix(&cwd).ok().map(Path::to_path_buf))
        .unwrap_or_else(|| file.clone());
    println!("wrote {}", shown.display());
    if program.tests.is_empty() {
        println!(
            "no test of `{}` has a name containing {:?}",
            program.package,
            options.filter.unwrap_or_default()
        );
        return finish_tests(true, coverage_ok, &program.package);
    }

    let cmdstan = testing::cmdstan::find_cmdstan(options.cmdstan, home_dir().as_deref());
    if options.no_run {
        let stanc = env::var("LAPLACE_STANC")
            .ok()
            .unwrap_or_else(|| match &cmdstan {
                Some(root) => root.join("bin").join("stanc").display().to_string(),
                None => "stanc".to_string(),
            });
        if let Err(e) = validate::validate(&stanc, &file, &program.generated) {
            let text = e.to_string();
            return Err(CliError::Message(with_test_location(text, program)));
        }
        let n = program.tests.len();
        println!(
            "stanc: OK ({n} test{} compile{}; not run)",
            if n == 1 { "" } else { "s" },
            if n == 1 { "s" } else { "" }
        );
        return finish_tests(true, coverage_ok, &program.package);
    }

    let root = cmdstan.ok_or_else(|| {
        CliError::Message(
            "`laplace test` runs the tests with CmdStan, which was not found\n  help: set \
             CMDSTAN or pass --cmdstan <dir> (cmdstanr's `install_cmdstan()` puts it in \
             ~/.cmdstan); --no-run only checks that the tests compile"
                .to_string(),
        )
    })?;
    let passed = run_tests(&package_dir, &file, program, root)?;
    finish_tests(passed, coverage_ok, &program.package)
}

/// Build and run a written test program with CmdStan, printing the
/// report. `Ok(true)` when every test passed.
fn run_tests(
    package_dir: &Path,
    file: &Path,
    program: &testing::TestProgram,
    cmdstan_root: PathBuf,
) -> Result<bool, CliError> {
    let backend = testing::cmdstan::CmdStan {
        work_dir: testing::cmdstan::work_dir(&laplace_home(), package_dir, &program.package),
        root: cmdstan_root,
    };
    use testing::cmdstan::TestBackend;
    if backend.needs_build(file) {
        println!(
            "building the test program with {} (a new or changed program takes a while to \
             compile)",
            backend.describe()
        );
    }
    let report = testing::run(&backend, file, program)
        .map_err(|e| CliError::Message(with_test_location(e.to_string(), program)))?;
    print!("{}", report.render());
    Ok(report.ok())
}

/// A compiler error about the test program, with the test file and line it
/// came from appended when the program line lies inside a test body.
fn with_test_location(text: String, program: &testing::TestProgram) -> String {
    match program.locate_error(&text) {
        Some(at) => format!("{}\n  --> {at}", text.trim_end()),
        None => text,
    }
}

/// Print which public functions no test calls. `false` when that is an
/// error (`--require-coverage`).
fn report_coverage(package: &str, coverage: &testing::Coverage, required: bool) -> bool {
    if !coverage.untestable.is_empty() {
        eprintln!(
            "note: not counted for coverage: {} -- `_lp` functions cannot run in a test, which \
             runs in `transformed data`",
            coverage.untestable.join(", ")
        );
    }
    if coverage.uncovered.is_empty() {
        return true;
    }
    let n = coverage.uncovered.len();
    let level = if required { "error" } else { "warning" };
    eprintln!(
        "{level}: {n} of {} public function{} of `{package}` {} not called by any test: {}",
        coverage.public.len(),
        if coverage.public.len() == 1 { "" } else { "s" },
        if n == 1 { "is" } else { "are" },
        coverage.uncovered.join(", ")
    );
    !required
}

fn finish_tests(passed: bool, coverage_ok: bool, package: &str) -> Result<(), CliError> {
    match (passed, coverage_ok) {
        (true, true) => Ok(()),
        (false, _) => Err(CliError::Message(format!(
            "the tests of `{package}` failed"
        ))),
        (true, false) => Err(CliError::Message(format!(
            "--require-coverage: every public function of `{package}` must be called by a test"
        ))),
    }
}

/// The release gate for a function library: its tests must pass. No
/// `tests/` directory means nothing to run; no CmdStan means the tests are
/// skipped with a warning, since a release must stay possible on a machine
/// without it. The program is written to the build cache, never into the
/// package, so a release does not touch the work tree.
fn test_release_gate(
    package_dir: &Path,
    plan: &mut release::ReleasePlan,
    skip: bool,
) -> Result<(), CliError> {
    if !package_dir.join(testing::TESTS_DIR).is_dir() {
        plan.warnings.push(format!(
            "`{}` has no tests/ directory; the laplace-lang registry requires tests covering \
             every public function (`laplace init` scaffolds one)",
            plan.package
        ));
        return Ok(());
    }
    if skip {
        eprintln!(
            "warning: --skip-tests: `{}` is released without running its tests",
            plan.package
        );
        return Ok(());
    }
    let Some(root) = testing::cmdstan::find_cmdstan(None, home_dir().as_deref()) else {
        plan.warnings.push(format!(
            "the tests of `{}` were not run: CmdStan was not found (set CMDSTAN to run them \
             before releasing)",
            plan.package
        ));
        return Ok(());
    };
    let prepared = testing::prepare(package_dir, None, &default_cache_root())?;
    let program = &prepared.program;
    report_coverage(&program.package, &prepared.coverage, false);
    if program.tests.is_empty() {
        return Ok(());
    }
    let work_dir = testing::cmdstan::work_dir(&laplace_home(), package_dir, &program.package);
    fs::create_dir_all(&work_dir)?;
    let file = work_dir.join(format!("{}.stan", program.package));
    testing::cmdstan::write_if_changed(&file, &program.generated.source)?;
    println!("release gate: laplace test");
    if run_tests(package_dir, &file, program, root)? {
        return Ok(());
    }
    Err(CliError::Message(format!(
        "not released: the tests of `{}` failed (the report above says which and where)\n  \
         help: fix them, or pass --skip-tests to release without them",
        plan.package
    )))
}

fn home_dir() -> Option<PathBuf> {
    env::var_os("HOME").map(PathBuf::from)
}

fn cmd_self_update(
    check: bool,
    target_version: Option<&str>,
    yes: bool,
) -> Result<ExitCode, CliError> {
    use laplace::version;
    use self_update::InstallMethod;

    let base = env::var("LAPLACE_RELEASES_URL")
        .unwrap_or_else(|_| self_update::DEFAULT_RELEASES_URL.to_string());
    let release = self_update::fetch_release(&base, target_version)?;
    let running = version::current();
    let Some(available) = release.version() else {
        return Err(CliError::Message(format!(
            "release `{}` is not tagged with a version",
            release.tag_name
        )));
    };

    let wanted = match target_version {
        // An explicit version is taken as asked, downgrades included.
        Some(_) => available != running,
        None => available > running,
    };
    if !wanted {
        println!("laplace {running} is up to date (latest release: {available})");
        return Ok(ExitCode::SUCCESS);
    }

    println!("laplace {running} -> {available}");
    if let Some(notes) = release
        .body
        .as_deref()
        .map(str::trim)
        .filter(|b| !b.is_empty())
    {
        println!("\nwhat changed in {}:", release.tag_name);
        for line in notes.lines() {
            println!("  {line}");
        }
        println!();
    }
    if check {
        println!("run `laplace self-update` to install it");
        return Ok(ExitCode::from(EXIT_UPDATE_AVAILABLE));
    }

    // Overridable so tests can aim the replacement at a scratch file
    // instead of the test binary itself.
    let exe = match env::var_os("LAPLACE_SELF_UPDATE_EXE") {
        Some(path) => PathBuf::from(path),
        None => env::current_exe()?,
    };
    let exe = exe.canonicalize().unwrap_or(exe);
    // Canonicalized like `exe`, so a symlinked $CARGO_HOME (or macOS's
    // /var -> /private/var) still matches the resolved binary path.
    let cargo_home = env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")))
        .map(|p| p.canonicalize().unwrap_or(p));
    let has = |program: &str| {
        env::var_os("PATH")
            .is_some_and(|paths| env::split_paths(&paths).any(|dir| dir.join(program).is_file()))
    };

    match self_update::install_method(&exe, cargo_home.as_deref(), has) {
        InstallMethod::PackageManager { manager, command } => {
            Err(self_update::SelfUpdateError::PackageManaged {
                exe,
                manager,
                command,
            }
            .into())
        }
        InstallMethod::Cargo { command } => {
            if !yes {
                println!(
                    "laplace was installed with cargo ({}); update it with:\n  {command}\n\
                     (or run `laplace self-update --yes` to do that now)",
                    exe.display()
                );
                return Ok(ExitCode::SUCCESS);
            }
            println!("running: {command}");
            self_update::cargo_install(&command)?;
            Ok(ExitCode::SUCCESS)
        }
        InstallMethod::Standalone => {
            self_update::replace_binary(&release, version::TARGET, &exe)?;
            println!("updated {} to laplace {available}", exe.display());
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn cmd_version(verbose: bool) {
    use laplace::version;

    println!("laplace {}", version::LONG_VERSION);
    if !verbose {
        return;
    }
    println!("version:    {}", version::VERSION);
    println!(
        "commit:     {}",
        version::commit().unwrap_or("unknown (not built from a git checkout)")
    );
    println!("built:      {}", version::BUILD_DATE);
    println!("target:     {}", version::TARGET);
    println!("cache:      {}", default_cache_root().display());
    let registry = registry_root();
    let from_env = if env::var_os("LAPLACE_REGISTRY").is_some() {
        " (from LAPLACE_REGISTRY)"
    } else {
        ""
    };
    println!("registry:   {}{from_env}", registry.display());
    let url = laplace::registry::index_url();
    let from_env = if env::var_os(laplace::registry::INDEX_URL_ENV).is_some() {
        " (from LAPLACE_INDEX)"
    } else {
        ""
    };
    println!("index:      {url}{from_env}");
    let clone = laplace::registry::sync::clone_dir(&laplace_home(), &url);
    let state = if clone.join(".git").is_dir() {
        ""
    } else {
        " (not downloaded yet)"
    };
    println!("index copy: {}{state}", clone.display());
}

/// The package index for a read-only command (`search`, `info`).
fn package_index(offline: bool) -> laplace::registry::sync::Index {
    laplace::registry::sync::Index::new(&laplace_home(), &laplace::registry::index_url(), offline)
}

fn cmd_search(query: &str, offline: bool) -> Result<(), CliError> {
    use laplace::registry::catalog;
    let index = package_index(offline);
    let entries = index.entries().map_err(registry_error)?;
    let hits = catalog::search(&entries, query);
    if hits.is_empty() {
        eprintln!(
            "no registered package matches `{query}`\n  help: a package that is not \
             registered can still be used straight from its repository: `laplace add <name> \
             --git <url> --tag <tag>`"
        );
        return Ok(());
    }
    print!("{}", catalog::render_search(&hits));
    Ok(())
}

fn cmd_info(package: &str, offline: bool) -> Result<(), CliError> {
    let index = package_index(offline);
    match index.entry(package).map_err(registry_error)? {
        Some(entry) => {
            print!(
                "{}",
                laplace::registry::catalog::render_info(&entry, index.url())
            );
            Ok(())
        }
        None => Err(CliError::Resolve(Box::new(
            resolve::ResolveError::PackageNotInIndex {
                package: package.to_string(),
                index: index.url().to_string(),
            },
        ))),
    }
}

fn publish_scratch() -> PathBuf {
    laplace_home().join("cache").join("publish")
}

fn cmd_publish(path: Option<PathBuf>, dry_run: bool, skip_tests: bool) -> Result<(), CliError> {
    use laplace::registry::publish::{self, Plan};
    let start = match path {
        Some(path) => path,
        None => env::current_dir()?,
    };
    let package_dir = release::find_package_dir(&start)?;
    let index = package_index(false);
    let scratch = publish_scratch();
    let plan = match publish::plan(&package_dir, &index, &scratch).map_err(publish_error)? {
        Plan::NotRegistered(request) => return Err(not_registered(&request, index.url())),
        Plan::Ready(plan) => plan,
    };
    println!(
        "publishing {} {} (tag `{}`, commit {})",
        plan.name, plan.version, plan.record.tag, plan.record.commit
    );
    let tests = publish_tests(&plan, skip_tests)?;
    let submission = publish::publish_submission(&plan, &tests);
    if dry_run {
        println!(
            "\n{}",
            submission
                .manual
                .split_once("\n\n")
                .map_or("", |(_, b)| b)
                .trim_end()
        );
        println!("\ndry run: every check passed; no pull request was opened");
        return Ok(());
    }
    submit_or_print(index.url(), &submission, &scratch)
}

/// The tests, on the fresh checkout of the released commit.
fn publish_tests(
    plan: &laplace::registry::publish::Publish,
    skip: bool,
) -> Result<laplace::registry::publish::TestsRun, CliError> {
    let gate = PackageGate {
        name: &plan.name,
        version: plan.version.to_string(),
        checkout: &plan.checkout,
        kind: plan.kind,
        verb: "published",
    };
    gate.run(skip)
}

/// The registry's test requirement on one package checkout: full coverage
/// and passing tests for a function library, the must-pass sampler tests
/// for a kernel package. Shared by `publish` and `registry check`.
struct PackageGate<'a> {
    name: &'a str,
    version: String,
    checkout: &'a Path,
    kind: manifest::PackageKind,
    /// "published", "accepted": what the refusal says did not happen.
    verb: &'static str,
}

impl PackageGate<'_> {
    fn run(&self, skip: bool) -> Result<laplace::registry::publish::TestsRun, CliError> {
        use laplace::registry::publish::TestsRun;
        let verb = self.verb;
        let refuse = |why: String| {
            CliError::Message(format!(
                "not {verb}: {why}\n  help: the index requires tests that pass and call every \
             public function"
            ))
        };
        if self.kind.is_kernels() {
            if skip {
                eprintln!("warning: --skip-tests: the kernels were not tested locally");
                return Ok(TestsRun::Skipped);
            }
            let kernels: Vec<PathBuf> = package::kernel_names(self.checkout)?
                .into_iter()
                .map(|k| package::lapis_file(&self.checkout.join(package::KERNELS_DIR), &k))
                .collect();
            let binary = find_on_path(SAMPLER_BINARY).ok_or_else(|| {
                CliError::Message(format!(
                    "`{}` is a kernel package: publishing it runs each kernel through `laplace \
                 sampler test --tier must-pass`, which needs the `laplace-sample` binary on \
                 PATH\n  help: install it, or pass --skip-tests",
                    self.name
                ))
            })?;
            for kernel in &kernels {
                let status = std::process::Command::new(&binary)
                    .args(["sampler", "test"])
                    .arg(kernel)
                    .args(["--tier", "must-pass"])
                    .status()?;
                if !status.success() {
                    return Err(refuse(format!(
                        "{} did not pass the must-pass sampler tests",
                        kernel.display()
                    )));
                }
            }
            return Ok(TestsRun::KernelsPassed {
                kernels: kernels.len(),
            });
        }
        if self.kind.is_models() {
            if skip {
                eprintln!("warning: --skip-tests: the model tests were not run locally");
                return Ok(TestsRun::Skipped);
            }
            let binary = sampler_binary_for(self.name, "model", "publishing")?;
            if !run_model_tests(&binary, self.checkout, None, true)? {
                return Err(refuse(format!(
                    "the tests of `{}` {} failed or do not cover every function",
                    self.name, self.version
                )));
            }
            return Ok(TestsRun::ModelsPassed);
        }

        if !self.checkout.join(testing::TESTS_DIR).is_dir() {
            return Err(refuse(format!(
                "`{}` {} has no tests/ directory",
                self.name, self.version
            )));
        }
        let prepared = testing::prepare(self.checkout, None, &default_cache_root())?;
        print_notes(&prepared.notes);
        let program = &prepared.program;
        if !report_coverage(&program.package, &prepared.coverage, true) {
            return Err(refuse(
                "not every public function is called by a test".to_string(),
            ));
        }
        if program.tests.is_empty() {
            return Err(refuse(format!("`{}` has no tests", self.name)));
        }
        if skip {
            eprintln!(
                "warning: --skip-tests: the {} tests were not run locally; the index runs them",
                program.tests.len()
            );
            return Ok(TestsRun::Skipped);
        }
        let root =
            testing::cmdstan::find_cmdstan(None, home_dir().as_deref()).ok_or_else(|| {
                CliError::Message(
            "`laplace publish` runs the tests with CmdStan, which was not found\n  help: set \
             CMDSTAN, or pass --skip-tests to leave them to the index"
                .to_string(),
        )
            })?;
        let work_dir = testing::cmdstan::work_dir(&laplace_home(), self.checkout, &program.package);
        fs::create_dir_all(&work_dir)?;
        let file = work_dir.join(format!("{}.stan", program.package));
        testing::cmdstan::write_if_changed(&file, &program.generated.source)?;
        println!("publish gate: laplace test");
        if !run_tests(self.checkout, &file, program, root)? {
            return Err(refuse(format!(
                "the tests of `{}` failed (the report above says which and where)",
                self.name
            )));
        }
        Ok(TestsRun::Passed {
            tests: program.tests.len(),
        })
    }
}

fn not_registered(
    request: &laplace::registry::publish::RegistrationRequest,
    index_url: &str,
) -> CliError {
    let mut text = format!(
        "`{}` is not registered in the package index {index_url}\n  registering a name is a \
         reviewed issue, not something `laplace publish` does.",
        request.name
    );
    match &request.issue_url {
        Some(url) => text.push_str(&format!(
            " Open this pre-filled form:\n    {url}\n  then run `laplace publish` again once \
             a maintainer has approved it"
        )),
        None => {
            text.push_str(" Ask the index's maintainers to register it with:");
            text.push_str(&format!(
                "\n    name: {}\n    repo: {}",
                request.name, request.repo
            ));
            if let Some(subdir) = &request.subdir {
                text.push_str(&format!("\n    subdir: {subdir}"));
            }
            if let Some(license) = &request.license {
                text.push_str(&format!("\n    license: {license}"));
            }
            if !request.authors.is_empty() {
                text.push_str(&format!("\n    authors: {}", request.authors.join(", ")));
            }
            if let Some(description) = &request.description {
                text.push_str(&format!("\n    description: {description}"));
            }
        }
    }
    CliError::Message(text)
}

fn cmd_yank(spec: &str, undo: bool) -> Result<(), CliError> {
    let (name, version) = parse_package_spec(spec);
    let version = version
        .and_then(|v| semver::Version::parse(v).ok())
        .ok_or_else(|| {
            CliError::Message(format!(
                "`{spec}`: name the exact version to yank, as `<package>@<version>` (for \
                 example `stats@1.2.0`)"
            ))
        })?;
    let index = package_index(false);
    let submission = laplace::registry::publish::yank_submission(&index, name, &version, undo)
        .map_err(publish_error)?;
    submit_or_print(index.url(), &submission, &publish_scratch())
}

/// Open the pull request with `gh`, or, without it, print what to do by
/// hand.
fn submit_or_print(
    index_url: &str,
    submission: &laplace::registry::publish::Submission,
    scratch: &Path,
) -> Result<(), CliError> {
    let Some(gh) = find_on_path("gh") else {
        println!(
            "`gh` (the GitHub CLI) is not on PATH, so no pull request was opened. To open it by \
             hand, {}\n\ntitle: {}\n\n{}",
            submission.manual.trim_end(),
            submission.title,
            submission.body
        );
        return Ok(());
    };
    let url = laplace::registry::publish::submit(index_url, submission, scratch, &gh)
        .map_err(publish_error)?;
    println!("opened pull request `{}`: {url}", submission.title);
    Ok(())
}

fn cmd_registry_check(
    base: &str,
    head: &str,
    actor: &str,
    index: Option<PathBuf>,
    report_file: Option<PathBuf>,
) -> Result<ExitCode, CliError> {
    use laplace::registry::check::{self, Snapshot};
    let root = match index {
        Some(dir) => dir,
        None => env::current_dir()?,
    };
    let base = Snapshot::from_git(&root, base).map_err(CliError::Message)?;
    let head = Snapshot::from_git(&root, head).map_err(CliError::Message)?;
    let scratch = laplace_home().join("cache").join("registry-check");
    let verifier = RealVerifier { scratch };
    let report = check::check(&base, &head, actor, &verifier);
    let text = report.render();
    print!("{text}");
    if let Some(path) = report_file {
        fs::write(&path, &text)?;
    }
    Ok(ExitCode::from(report.exit_code()))
}

/// The real world for `registry check`: git for tags and checkouts, the
/// publish gate for the tests.
struct RealVerifier {
    scratch: PathBuf,
}

impl laplace::registry::check::Verifier for RealVerifier {
    fn tag_commit(&self, repo: &str, tag: &str) -> Result<Option<String>, String> {
        laplace::registry::check::ls_remote_tag(repo, tag)
    }

    fn default_branch_commit(&self, repo: &str) -> Result<String, String> {
        laplace::registry::check::ls_remote_head(repo)
    }

    fn checkout(&self, repo: &str, commit: &str) -> Result<PathBuf, String> {
        let dest = self.scratch.join(commit);
        if dest.exists() {
            fs::remove_dir_all(&dest).map_err(|e| e.to_string())?;
        }
        fs::create_dir_all(&self.scratch).map_err(|e| e.to_string())?;
        resolve::fetch_commit(repo, commit, &dest).map_err(|e| e.to_string())?;
        Ok(dest)
    }

    fn test(&self, package_root: &Path, kind: manifest::PackageKind) -> Result<String, String> {
        use laplace::registry::publish::TestsRun;
        let m = manifest::read_package_manifest(&package_root.join("laplace.toml"))
            .map_err(|e| e.to_string())?;
        let gate = PackageGate {
            name: &m.name,
            version: m.version.clone(),
            checkout: package_root,
            kind,
            verb: "accepted",
        };
        // The test report is printed as it runs; `--report <file>` holds
        // the check's report alone, for a pull request comment.
        match gate.run(false) {
            Ok(TestsRun::Passed { tests }) => Ok(format!(
                "built, compiled by stanc and tested: {tests} test(s) pass, every public \
                 function covered"
            )),
            Ok(TestsRun::KernelsPassed { kernels }) => Ok(format!(
                "{kernels} kernel(s) pass the must-pass sampler tests"
            )),
            Ok(TestsRun::ModelsPassed) => {
                Ok("the model tests pass on the JAX backend, every function covered".into())
            }
            Ok(TestsRun::Skipped) => Err("the tests were not run".into()),
            Err(e) => Err(e.to_string()),
        }
    }
}

fn publish_error(err: laplace::registry::publish::PublishError) -> CliError {
    CliError::Message(err.to_string())
}

fn registry_error(err: laplace::registry::sync::RegistryError) -> CliError {
    CliError::Resolve(Box::new(err.into()))
}

/// Split `<pkg>` or `<pkg>@<version>` into its parts.
fn parse_package_spec(spec: &str) -> (&str, Option<&str>) {
    match spec.split_once('@') {
        Some((name, version)) => (name, Some(version)),
        None => (spec, None),
    }
}

fn laplace_home() -> PathBuf {
    resolve::laplace_home()
}

/// Where `laplace install`/`add`/`update` copy resolved packages, per the
/// design doc: `~/.laplace/packages/<name>/<version>/`.
fn default_cache_root() -> PathBuf {
    resolve::default_cache_root()
}

/// What `add` and `update` resolve ranges against: the package index
/// (`LAPLACE_INDEX`, else the official one), unless `LAPLACE_REGISTRY`
/// names a local filesystem registry, which then replaces it. The index is
/// only synced if the resolution actually looks something up in it.
fn resolving_registry(offline: bool) -> Registry {
    if env::var_os("LAPLACE_REGISTRY").is_some() {
        return Registry::new(registry_root());
    }
    let index = laplace::registry::sync::Index::new(
        &laplace_home(),
        &laplace::registry::index_url(),
        offline,
    );
    Registry::with_index(registry_root(), index)
}

/// The local filesystem registry: where `source = "registry"` lock entries
/// install from, and what ranges resolve against when `LAPLACE_REGISTRY`
/// is set. Defaults to `~/.laplace/registry`.
fn registry_root() -> PathBuf {
    env::var_os("LAPLACE_REGISTRY")
        .map(PathBuf::from)
        .unwrap_or_else(|| laplace_home().join("registry"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bare_and_pinned_package_specs() {
        assert_eq!(parse_package_spec("gps"), ("gps", None));
        assert_eq!(parse_package_spec("gps@1.0.0"), ("gps", Some("1.0.0")));
    }

    #[test]
    fn default_output_path_uses_the_input_file_stem() {
        assert_eq!(
            default_output_path(Path::new("model.laplace")),
            PathBuf::from("build/model.stan")
        );
        assert_eq!(
            default_output_path(Path::new("models/gp.laplace")),
            PathBuf::from("build/gp.stan")
        );
    }

    #[test]
    fn pluralize_picks_singular_only_for_exactly_one() {
        assert_eq!(pluralize(0, "line", "lines"), "lines");
        assert_eq!(pluralize(1, "line", "lines"), "line");
        assert_eq!(pluralize(2, "line", "lines"), "lines");
    }
}
