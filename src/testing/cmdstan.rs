//! The test backends. CmdStan is the only one today; the trait is there so
//! a second backend (JAX, for `.lapkernel` libraries) is an addition, not a
//! rewrite of `laplace test`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("could not run `{command}`: {source}")]
    Spawn {
        command: String,
        #[source]
        source: std::io::Error,
    },
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// stanc or the C++ build rejected the program. `output` is what it said.
    #[error("the test program does not compile with {backend}:\n{output}")]
    Compile { backend: String, output: String },
}

/// What one run of a test program printed.
#[derive(Debug, Clone, Default)]
pub struct RunOutput {
    pub stdout: String,
    pub stderr: String,
}

/// Something that can check and run a compiled test program.
pub trait TestBackend {
    /// For messages: `CmdStan (/home/me/.cmdstan/cmdstan-2.39.0)`.
    fn describe(&self) -> String;
    /// Build and run the program once. A non-zero exit is not an error
    /// here: a test that throws ends the program, and the report says so.
    fn run(&self, program: &Path) -> Result<RunOutput, BackendError>;
}

/// Where CmdStan builds the test program of the package in `package_dir`:
/// `<laplace home>/cache/tests/<name>-<hash of the directory>/`, one per
/// checkout so two copies of a package do not rebuild each other's program.
pub fn work_dir(laplace_home: &Path, package_dir: &Path, name: &str) -> PathBuf {
    use sha2::{Digest, Sha256};
    let dir = package_dir
        .canonicalize()
        .unwrap_or_else(|_| package_dir.to_path_buf());
    let hash = format!("{:x}", Sha256::digest(dir.to_string_lossy().as_bytes()));
    laplace_home
        .join("cache")
        .join("tests")
        .join(format!("{name}-{}", &hash[..12]))
}

/// The CmdStan installation to use: `explicit` (`--cmdstan`), else
/// `CMDSTAN`, else the newest `<home>/.cmdstan/cmdstan-<version>` -- the
/// places cmdstanr installs to and reads from.
pub fn find_cmdstan(explicit: Option<&Path>, home: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        return Some(dir.to_path_buf());
    }
    detect_cmdstan(std::env::var("CMDSTAN").ok(), home)
}

/// `CMDSTAN`, else the newest `<home>/.cmdstan/cmdstan-<version>`.
pub fn detect_cmdstan(cmdstan_env: Option<String>, home: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = cmdstan_env.filter(|p| !p.is_empty()) {
        let p = PathBuf::from(p);
        return p.is_dir().then_some(p);
    }
    let root = home?.join(".cmdstan");
    fs::read_dir(root)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .filter_map(|e| {
            let v = cmdstan_version(&e.file_name().to_string_lossy())?;
            Some((v, e.path()))
        })
        .max_by_key(|(v, _)| *v)
        .map(|(_, p)| p)
}

/// `(major, minor, patch)` of a `cmdstan-X.Y.Z` directory name.
fn cmdstan_version(name: &str) -> Option<(u64, u64, u64)> {
    let v = name.strip_prefix("cmdstan-")?;
    let mut it = v.split('.').map(|p| p.parse::<u64>().ok());
    Some((it.next()??, it.next()??, it.next().flatten().unwrap_or(0)))
}

/// CmdStan: `make` builds the program into an executable, which runs once
/// with `sample algorithm=fixed_param num_samples=1 num_warmup=0`. All the
/// tests run in `transformed data`, so one draw is all it takes.
pub struct CmdStan {
    pub root: PathBuf,
    /// Where the program is copied and built. Outside the package: what
    /// `make` leaves behind must not change the package's checksum.
    pub work_dir: PathBuf,
}

/// Write `text` to `path` unless it already holds exactly that, so a
/// timestamp-driven `make` does not rebuild an unchanged program.
pub fn write_if_changed(path: &Path, text: &str) -> std::io::Result<()> {
    if fs::read(path).ok().as_deref() == Some(text.as_bytes()) {
        return Ok(());
    }
    fs::write(path, text)
}

fn modified(path: &Path) -> Option<std::time::SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

impl CmdStan {
    fn staged_path(&self, program: &Path) -> PathBuf {
        self.work_dir
            .join(program.file_name().unwrap_or("tests.stan".as_ref()))
    }

    /// Whether [`TestBackend::run`] will have to compile `program` (the
    /// slow part), judged the way `make` judges it: a staged copy that
    /// differs, no executable, or an executable older than its source.
    pub fn needs_build(&self, program: &Path) -> bool {
        let staged = self.staged_path(program);
        let exe = staged.with_extension("");
        if fs::read(&staged).ok() != fs::read(program).ok() {
            return true;
        }
        match (modified(&staged), modified(&exe)) {
            (Some(source), Some(built)) => source > built,
            _ => true,
        }
    }

    /// Copy `program` into the work directory, rewriting it only when its
    /// content changed, so `make` (which goes by timestamps) does not
    /// rebuild an unchanged program.
    fn stage(&self, program: &Path) -> Result<PathBuf, BackendError> {
        fs::create_dir_all(&self.work_dir)?;
        let staged = self.staged_path(program);
        let text = fs::read(program)?;
        if fs::read(&staged).ok().as_deref() != Some(text.as_slice()) {
            fs::write(&staged, text)?;
        }
        Ok(staged)
    }

    fn output(
        &self,
        command: &mut Command,
        name: &str,
    ) -> Result<std::process::Output, BackendError> {
        command.output().map_err(|source| BackendError::Spawn {
            command: name.to_string(),
            source,
        })
    }

    /// The build's complaint, naming `program` rather than the staged copy
    /// (the two are byte-identical, so line numbers agree).
    fn compile_error(
        &self,
        output: &std::process::Output,
        staged: &Path,
        program: &Path,
    ) -> BackendError {
        let mut text = String::from_utf8_lossy(&output.stderr).into_owned();
        if text.trim().is_empty() {
            text = String::from_utf8_lossy(&output.stdout).into_owned();
        }
        let text = text.replace(
            &staged.display().to_string(),
            &program.display().to_string(),
        );
        BackendError::Compile {
            backend: "CmdStan".into(),
            output: text.trim_end().to_string(),
        }
    }
}

impl CmdStan {
    /// Stage `program` and build it with `make`, returning the executable.
    /// `include_paths` are where its `#include` files are (stanc does not
    /// look next to the staged copy's original).
    pub fn build(
        &self,
        program: &Path,
        include_paths: &[PathBuf],
    ) -> Result<PathBuf, BackendError> {
        let staged = self.stage(program)?;
        let exe = staged.with_extension("");
        let mut make = Command::new("make");
        make.arg("-C").arg(&self.root);
        if !include_paths.is_empty() {
            let paths: Vec<String> = include_paths
                .iter()
                .map(|p| p.display().to_string())
                .collect();
            make.arg(format!("STANCFLAGS=--include-paths={}", paths.join(",")));
        }
        let make = self.output(make.arg(&exe), "make")?;
        if !make.status.success() {
            return Err(self.compile_error(&make, &staged, program));
        }
        Ok(exe)
    }
}

impl TestBackend for CmdStan {
    fn describe(&self) -> String {
        format!("CmdStan ({})", self.root.display())
    }

    fn run(&self, program: &Path) -> Result<RunOutput, BackendError> {
        let exe = self.build(program, &[])?;
        let run = self.output(
            Command::new(&exe)
                .current_dir(&self.work_dir)
                .args([
                    "sample",
                    "algorithm=fixed_param",
                    "num_samples=1",
                    "num_warmup=0",
                    "random",
                    "seed=1",
                    "output",
                ])
                .arg(format!(
                    "file={}",
                    self.work_dir.join("output.csv").display()
                )),
            &exe.display().to_string(),
        )?;
        Ok(RunOutput {
            stdout: String::from_utf8_lossy(&run.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&run.stderr).into_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_explicit_directory_wins_then_the_newest_install() {
        let tmp = tempfile::tempdir().unwrap();
        for v in [
            "cmdstan-2.9.0",
            "cmdstan-2.38.0",
            "cmdstan-2.39.1",
            "cmdstan-notes",
        ] {
            fs::create_dir_all(tmp.path().join(".cmdstan").join(v)).unwrap();
        }
        assert_eq!(
            detect_cmdstan(None, Some(tmp.path())),
            Some(tmp.path().join(".cmdstan").join("cmdstan-2.39.1"))
        );
        let explicit = tmp.path().join("mine");
        assert_eq!(
            find_cmdstan(Some(&explicit), Some(tmp.path())),
            Some(explicit)
        );
        assert_eq!(
            detect_cmdstan(None, Some(&tmp.path().join("nowhere"))),
            None
        );
    }

    #[test]
    fn a_build_is_needed_only_for_a_new_or_changed_program() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = CmdStan {
            root: tmp.path().join("cmdstan"),
            work_dir: tmp.path().join("work"),
        };
        let program = tmp.path().join("p.stan");
        fs::write(&program, "model {}\n").unwrap();
        assert!(backend.needs_build(&program), "never built");

        let staged = backend.stage(&program).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(staged.with_extension(""), "binary").unwrap();
        assert!(!backend.needs_build(&program), "built from the same text");

        // Rewriting identical text keeps it built...
        write_if_changed(&program, "model {}\n").unwrap();
        backend.stage(&program).unwrap();
        assert!(!backend.needs_build(&program));
        // ...a change does not.
        write_if_changed(&program, "model { }\n").unwrap();
        assert!(backend.needs_build(&program));
    }

    #[test]
    fn staging_leaves_an_unchanged_program_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let program = tmp.path().join("stats.stan");
        fs::write(&program, "model { }\n").unwrap();
        let backend = CmdStan {
            root: tmp.path().join("cmdstan"),
            work_dir: tmp.path().join("work"),
        };
        let staged = backend.stage(&program).unwrap();
        let before = fs::metadata(&staged).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        backend.stage(&program).unwrap();
        assert_eq!(fs::metadata(&staged).unwrap().modified().unwrap(), before);
        fs::write(&program, "model { int x; }\n").unwrap();
        backend.stage(&program).unwrap();
        assert_eq!(fs::read_to_string(&staged).unwrap(), "model { int x; }\n");
    }
}
