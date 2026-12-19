//! A `.lapis` file, parsed and checked (Phase 2.4). laplace-sample runs
//! one as an `InterpretedKernel`.

use std::path::Path;

use super::ast::{FunDef, KernelFile};
use super::builtins::Registry;
use super::check::{check_in_package, AdaptKind, Checked};
use super::parse::parse;

/// A parsed `.lapis` file, checked without a dimension (types and
/// structure); [`LapisFile::check`] re-checks it with the block size.
#[derive(Clone, Debug, PartialEq)]
pub struct LapisFile {
    /// The path as given (messages, provenance).
    pub path: String,
    pub source: String,
    pub parsed: KernelFile,
    /// The shared functions of the other files in its package (A5): the
    /// `.lapis` files in the same directory, by file name.
    pub package: Vec<FunDef>,
    /// The files those come from, as `(name for messages, source)`, in the
    /// same order: they are part of what runs, so provenance hashes them.
    pub package_sources: Vec<(String, String)>,
    /// Package files that could not be read or parsed, so contribute
    /// nothing; named when the kernel then fails to check.
    pub package_skipped: Vec<String>,
}

/// The shared functions of every `.lapis` file in `dir` except
/// `exclude` (a file name), in file-name order. `label` names a file for
/// messages from its file name. Files that do not parse are skipped (their
/// own check reports them) and listed.
pub fn package_functions(
    dir: &Path,
    exclude: Option<&str>,
    label: &dyn Fn(&str) -> String,
) -> (Vec<FunDef>, Vec<(String, String)>, Vec<String>) {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_file() && laplace::package::is_lapis_path(p))
                .filter_map(|p| p.file_name().map(|s| s.to_string_lossy().to_string()))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    let (mut funs, mut sources, mut skipped) = (vec![], vec![], vec![]);
    for n in names.iter().filter(|n| Some(n.as_str()) != exclude) {
        let l = label(n);
        let Ok(src) = std::fs::read_to_string(dir.join(n)) else {
            skipped.push(l);
            continue;
        };
        // A cheap filter: a file with no `functions` at all shares nothing,
        // and most package files are kernels without shared functions.
        if !src.contains("functions") {
            continue;
        }
        match parse(&l, &src) {
            Ok(k) if !k.shared.is_empty() => {
                funs.extend(k.shared);
                sources.push((l, src));
            }
            Ok(_) => {}
            Err(_) => skipped.push(l),
        }
    }
    (funs, sources, skipped)
}

fn errors(es: Vec<super::LapError>) -> anyhow::Error {
    let lines: Vec<String> = es.iter().map(|e| e.to_string()).collect();
    anyhow::anyhow!("{}", lines.join("\n"))
}

impl LapisFile {
    /// Read and check `path`, with the shared functions of the other
    /// `.lapis` files in its directory (its package, A5).
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let source = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("cannot read {}: {e}", path.display()))?;
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
        let dir = parent.unwrap_or(Path::new("."));
        let label = |n: &str| match parent {
            Some(p) => p.join(n).display().to_string(),
            None => n.to_string(),
        };
        let own = path.file_name().map(|n| n.to_string_lossy().to_string());
        Self::with_package(
            &path.display().to_string(),
            source,
            package_functions(dir, own.as_deref(), &label),
        )
    }

    /// From source text, with no package: only its own functions.
    pub fn from_source(path: &str, source: String) -> anyhow::Result<Self> {
        Self::with_package(path, source, (vec![], vec![], vec![]))
    }

    /// From source text, with the shared functions of a package directory
    /// `dir` (an installed kernel package's `kernels/`); `own` is this
    /// file's name there, `label` names the others.
    pub fn from_source_in(
        path: &str,
        source: String,
        dir: &Path,
        own: &str,
        label: &dyn Fn(&str) -> String,
    ) -> anyhow::Result<Self> {
        Self::with_package(path, source, package_functions(dir, Some(own), label))
    }

    fn with_package(
        path: &str,
        source: String,
        (package, package_sources, package_skipped): (
            Vec<FunDef>,
            Vec<(String, String)>,
            Vec<String>,
        ),
    ) -> anyhow::Result<Self> {
        let parsed = parse(path, &source).map_err(|e| anyhow::anyhow!("{e}"))?;
        let me = Self {
            path: path.to_string(),
            source,
            parsed,
            package,
            package_sources,
            package_skipped,
        };
        me.check(None)?;
        Ok(me)
    }

    pub fn check(&self, dim: Option<usize>) -> anyhow::Result<Checked> {
        check_in_package(
            &self.path,
            &self.parsed,
            &self.package,
            dim,
            &Registry::standard(),
        )
        .map(|mut checked| {
            checked.warnings.extend(self.legacy_extension_warnings());
            checked
        })
        .map_err(|es| {
            if self.package_skipped.is_empty() {
                return errors(es);
            }
            anyhow::anyhow!(
                "{}\nnote: {} in this kernel's package could not be read or parsed, so its \
                 shared functions are not available here",
                errors(es),
                self.package_skipped.join(", ")
            )
        })
    }

    /// 0.7 renamed `.lapkernel` to `.lapis`: one warning for this file and
    /// one for each package file it reads that still has the old name.
    pub fn legacy_extension_warnings(&self) -> Vec<super::LapError> {
        let start = super::ast::Span { line: 1, col: 1 };
        std::iter::once(self.path.as_str())
            .chain(self.package_sources.iter().map(|(label, _)| label.as_str()))
            .filter_map(|f| {
                laplace::package::legacy_extension_message(f)
                    .map(|m| super::LapError::new(f, start, m))
            })
            .collect()
    }

    /// A kernel, or (A5) a file of shared functions only.
    pub fn has_kernel(&self) -> bool {
        self.parsed.has_kernel
    }

    /// What runs: this file's source, followed by each package file that
    /// contributes shared functions (A5), so a change to a shared helper
    /// changes the kernel's provenance hash. Exactly `source` when there
    /// are none.
    pub fn full_source(&self) -> String {
        let mut s = self.source.clone();
        for (label, src) in &self.package_sources {
            s.push_str(&format!("\n// ---- shared functions from {label} ----\n"));
            s.push_str(src);
        }
        s
    }

    pub fn name(&self) -> &str {
        &self.parsed.name
    }

    /// Names of the tuning values `--set` may change (scalars only).
    pub fn settable(&self) -> Vec<String> {
        self.parsed
            .tuning
            .iter()
            .filter(|d| matches!(d.ty, super::ast::TypeExpr::Int | super::ast::TypeExpr::Real))
            .map(|d| d.name.clone())
            .collect()
    }

    /// The kernel calls `log_density_hessian` or `hessian_vector` (E2).
    pub fn uses_hessian(&self) -> bool {
        self.check(None).map(|c| c.uses_hessian).unwrap_or(false)
    }

    /// `kernel name uses population` (extensions C2, E7).
    pub fn uses_population(&self) -> bool {
        self.parsed.uses_population
    }

    /// `kernel name : jax uses batches` (JAX step 9).
    pub fn uses_batches(&self) -> bool {
        self.parsed.uses_batches
    }

    /// The kernel reads `shared_archive` or `n_shared_archive` (C2).
    pub fn reads_shared_archive(&self) -> bool {
        self.check(None)
            .map(|c| c.reads_shared_archive)
            .unwrap_or(false)
    }

    pub fn has_adapt(&self, kind: AdaptKind) -> bool {
        self.check(None)
            .map(|c| match kind {
                AdaptKind::StepSize => c.step_size.is_some(),
                AdaptKind::Metric => c.metric.is_some(),
                AdaptKind::TrajectoryLength => c.trajectory_length.is_some(),
            })
            .unwrap_or(false)
    }
}
