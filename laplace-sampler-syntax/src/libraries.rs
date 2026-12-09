//! Installed kernel and model packages (Phase 4.2, JAX step 7): what
//! `library { import langevin }` in a `.lapsampler` refers to. A kernel
//! package's kernels are named on kernel lines; a model package's
//! functions (and a kernel package's shared functions) by `target { }`.
//!
//! Versions come only from the project's `laplace.toml` and `laplace.lock`,
//! through the compiler's own lockfile and installed-package code: an import
//! names a package, never a version, and resolves to exactly what `laplace
//! add` / `install` put in the cache (a path dependency is re-synced first,
//! as `laplace build` does).

use std::path::PathBuf;

use laplace::manifest::PackageKind;
use laplace::package::{kernel_names, KERNELS_DIR, LAPKERNEL_EXTENSION, MODELS_DIR};
use laplace::resolve::{self, lockfile};

/// The project a `.lapsampler` is used in: the current directory, as for
/// every `laplace` command, and the package cache.
#[derive(Clone, Debug)]
pub struct Project {
    pub dir: PathBuf,
    pub cache_root: PathBuf,
}

impl Project {
    pub fn current() -> Self {
        Self {
            dir: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            cache_root: resolve::default_cache_root(),
        }
    }

    pub(crate) fn lockfile(&self) -> PathBuf {
        self.dir.join("laplace.lock")
    }
}

/// One imported kernel or model package, as locked and installed.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelPackage {
    pub name: String,
    pub version: String,
    /// `Kernels` or `Models`.
    pub kind: PackageKind,
    /// Where its files are read from: the installed copy (for a path
    /// dependency, the cache entry it is synced into on every resolve).
    pub dir: PathBuf,
    /// A path dependency's own directory, where its files are edited
    /// (`None` for a registry or git package).
    pub source_dir: Option<PathBuf>,
}

impl KernelPackage {
    /// Where a target finds its functions: `models/` for a model package,
    /// `kernels/` (the shared functions) for a kernel package.
    pub fn functions_dir(&self) -> &'static str {
        if self.kind == PackageKind::Models {
            MODELS_DIR
        } else {
            KERNELS_DIR
        }
    }

    /// Its kernels: the stems of `kernels/*.lapkernel`, without the files
    /// that hold only shared functions (A5). None for a model package.
    pub fn kernels(&self) -> Vec<String> {
        if self.kind == PackageKind::Models {
            return vec![];
        }
        kernel_names(&self.dir)
            .unwrap_or_default()
            .into_iter()
            .filter(|n| !self.is_functions_only(n))
            .collect()
    }

    /// `kernels/<name>.lapkernel` parses and has no kernel (A5). A file
    /// that does not parse counts as a kernel, so its error is reported.
    fn is_functions_only(&self, name: &str) -> bool {
        let file = self
            .dir
            .join(KERNELS_DIR)
            .join(format!("{name}.{LAPKERNEL_EXTENSION}"));
        std::fs::read_to_string(&file)
            .ok()
            .and_then(|src| {
                crate::lapkernel::parse::parse(&display_path(&self.name, name), &src).ok()
            })
            .is_some_and(|k| !k.has_kernel)
    }

    /// Load and check `name`, with the package's shared functions (A5).
    /// Messages name files `<package>/kernels/<file>`.
    pub fn load_kernel(&self, name: &str) -> anyhow::Result<crate::lapkernel::file::LapKernelFile> {
        let file = self.kernel_file(name).map_err(anyhow::Error::msg)?;
        let src = std::fs::read_to_string(&file)
            .map_err(|e| anyhow::anyhow!("cannot read {}: {e}", file.display()))?;
        let package = self.name.clone();
        crate::lapkernel::file::LapKernelFile::from_source_in(
            &display_path(&self.name, name),
            src,
            &self.dir.join(KERNELS_DIR),
            &format!("{name}.{LAPKERNEL_EXTENSION}"),
            &move |f: &str| format!("{package}/{KERNELS_DIR}/{f}"),
        )
    }

    /// The file of `name`, or the reason there is none.
    pub fn kernel_file(&self, name: &str) -> Result<PathBuf, String> {
        if self.kind == PackageKind::Models {
            return Err(format!(
                "`{}` is a model package: it has no kernels; its functions are log densities, \
                 named by `target {{ }}` as `log_density = {}::<function>(...)`",
                self.name, self.name
            ));
        }
        let file = self
            .dir
            .join(KERNELS_DIR)
            .join(format!("{name}.{LAPKERNEL_EXTENSION}"));
        if file.is_file() {
            if self.is_functions_only(name) {
                return Err(format!(
                    "`{}::{name}` is not a kernel: {} holds only shared functions for the \
                     package's kernels ({})",
                    self.name,
                    display_path(&self.name, name),
                    self.kernels().join(", ")
                ));
            }
            return Ok(file);
        }
        Err(format!(
            "`{}` {} has no kernel `{name}`; its kernels are: {}",
            self.name,
            self.version,
            self.kernels().join(", ")
        ))
    }
}

/// Resolve `import <name>`. `Err` is the message, for the import's span.
pub fn resolve_import(project: &Project, name: &str) -> Result<KernelPackage, String> {
    let lock_path = project.lockfile();
    let add_hint =
        format!("add it with `laplace add {name} --path <dir>` (or `--git <url> --tag <tag>`)");
    if !lock_path.is_file() {
        return Err(format!(
            "`import {name}`: there is no laplace.lock in {} -- run from the project directory; {add_hint}",
            project.dir.display()
        ));
    }
    let lock = lockfile::read_lockfile(&lock_path).map_err(|e| e.to_string())?;
    let Some(locked) = lock.get(name) else {
        return Err(format!("`{name}` is not in laplace.lock -- {add_hint}"));
    };
    if locked.kind == PackageKind::Functions {
        return Err(format!(
            "`{name}` is a function library: its functions are used from a model's library {{ }} \
             block; a .lapsampler imports kernel packages (kind = \"kernels\") and model \
             packages (kind = \"models\")"
        ));
    }
    if !lock.root_names().iter().any(|r| r == name) {
        return Err(format!(
            "`{name}` is only a transitive dependency -- imports are private; {add_hint}"
        ));
    }
    let (dir, _note) = resolve::installed_package_dir(&lock_path, &project.cache_root, locked)
        .map_err(|e| e.to_string())?;
    if !dir.is_dir() {
        return Err(format!(
            "`{name}@{}` is in laplace.lock but not installed -- run `laplace install`",
            locked.version
        ));
    }
    let source_dir = resolve::parse_path_source(&locked.source)
        .and_then(|relative| project.dir.join(relative).canonicalize().ok());
    Ok(KernelPackage {
        name: name.to_string(),
        version: locked.version.clone(),
        kind: locked.kind,
        dir,
        source_dir,
    })
}

/// Every kernel package the project depends on directly (for `laplace
/// sampler list`). Empty without a lock.
pub fn installed(project: &Project) -> Vec<Result<KernelPackage, String>> {
    let Ok(lock) = lockfile::read_lockfile(&project.lockfile()) else {
        return vec![];
    };
    lock.root_names()
        .iter()
        .filter(|n| lock.get(n).is_some_and(|p| p.kind == PackageKind::Kernels))
        .map(|n| resolve_import(project, n))
        .collect()
}

/// A kernel's display path: `<package>/kernels/<name>.lapkernel`, never the
/// machine-specific cache path (messages, provenance).
pub fn display_path(package: &str, kernel: &str) -> String {
    format!("{package}/{KERNELS_DIR}/{kernel}.{LAPKERNEL_EXTENSION}")
}
