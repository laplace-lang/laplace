//! `laplace.toml` (project + package) parsing.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Project-level `laplace.toml`: dependency entries, either a semver range
/// (resolved via the local filesystem registry) or a git source.
///
/// ```toml
/// [dependencies]
/// gps = "^1.0"
/// gps2 = { git = "https://github.com/user/repo", tag = "0.1.0" }
/// gps3 = { git = "https://github.com/user/repo", rev = "abc123" }
/// gps4 = { path = "../gps" }
/// ```
///
/// An optional top-level `laplace = ">=0.2"` names the compiler versions
/// the project needs (see [`check_compiler_requirement`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectManifest {
    /// Semver range the running `laplace` must satisfy. `None` means any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace: Option<String>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, Dependency>,
}

/// A single dependency entry in the project manifest: either the plain
/// string form (a semver range, resolved via the local registry) or the
/// table form (a git source).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum Dependency {
    Range(String),
    Git(GitDependency),
    Path(PathDependency),
}

/// Not `#[serde(untagged)]` on the way in: an untagged enum reports any
/// mistake in a table as "data did not match any variant of untagged enum
/// Dependency" (rough edge 63). Pick the form by its keys instead, so the
/// error is the one that form gives (`unknown field `tag`, expected `path`
/// or `subdir``), still pointing at the entry.
impl<'de> Deserialize<'de> for Dependency {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let value = toml::Value::deserialize(deserializer)?;
        match value {
            toml::Value::String(range) => Ok(Dependency::Range(range)),
            toml::Value::Table(table) if table.contains_key("path") => {
                PathDependency::deserialize(toml::Value::Table(table))
                    .map(Dependency::Path)
                    .map_err(|e| D::Error::custom(format!("path dependency: {}", e.message())))
            }
            toml::Value::Table(table) if table.contains_key("git") => {
                GitDependency::deserialize(toml::Value::Table(table))
                    .map(Dependency::Git)
                    .map_err(|e| D::Error::custom(format!("git dependency: {}", e.message())))
            }
            toml::Value::Table(table) if table.contains_key("version") => {
                let range = table
                    .get("version")
                    .and_then(|v| v.as_str())
                    .unwrap_or("^1.0");
                Err(D::Error::custom(format!(
                    "a dependency from the registry is a plain range: write `\"{range}\"` \
                     instead of the table"
                )))
            }
            toml::Value::Table(_) => Err(D::Error::custom(
                "a dependency table needs `git` (with `tag` or `rev`) or `path`; a dependency \
                 from the registry is a plain range, as in `name = \"^1.0\"`",
            )),
            other => {
                let kind = other.type_str();
                let article = if kind.starts_with(['a', 'i']) {
                    "an"
                } else {
                    "a"
                };
                Err(D::Error::custom(format!(
                    "a dependency is a version range (`\"^1.0\"`) or a table with `git` or \
                     `path`, not {article} {kind}"
                )))
            }
        }
    }
}

impl Dependency {
    pub fn as_range(&self) -> Option<&str> {
        match self {
            Dependency::Range(range) => Some(range),
            Dependency::Git(_) | Dependency::Path(_) => None,
        }
    }
}

/// A package taken straight from a local directory -- the edit-and-test
/// loop for library authors. `path` is relative to the directory of the
/// `laplace.toml` that declares it. Not reproducible on another machine,
/// which `install --locked` and `laplace release` point out.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathDependency {
    pub path: String,
    /// Where the package's `laplace.toml` lives below `path`, matching the
    /// git form. `None` means `path` itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subdir: Option<String>,
}

impl PathDependency {
    /// The validated subdirectory the package is rooted in, if any.
    pub fn subdir(&self) -> Result<Option<&str>, ManifestError> {
        match self.subdir.as_deref() {
            None => Ok(None),
            Some(subdir) => {
                validate_subdir(subdir).map_err(|reason| ManifestError::PathSubdirInvalid {
                    path: self.path.clone(),
                    subdir: subdir.to_string(),
                    reason,
                })?;
                Ok(Some(subdir))
            }
        }
    }
}

/// The table form of a dependency entry: a git repository pinned to either
/// a tag or a commit rev (exactly one of the two), optionally with the
/// package rooted in a subdirectory of the repository rather than at its
/// top level.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitDependency {
    pub git: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rev: Option<String>,
    /// Where the package's `laplace.toml` lives relative to the repository
    /// root. `None` means the repository root itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subdir: Option<String>,
}

impl GitDependency {
    /// The single ref to check out. Exactly one of `tag`/`rev` must be set;
    /// anything else is a malformed manifest entry.
    pub fn git_ref(&self) -> Result<&str, ManifestError> {
        match (&self.tag, &self.rev) {
            (Some(tag), None) => Ok(tag),
            (None, Some(rev)) => Ok(rev),
            (None, None) => Err(ManifestError::GitRefMissing {
                git: self.git.clone(),
            }),
            (Some(_), Some(_)) => Err(ManifestError::GitRefAmbiguous {
                git: self.git.clone(),
            }),
        }
    }

    /// The validated subdirectory the package is rooted in, if any.
    pub fn subdir(&self) -> Result<Option<&str>, ManifestError> {
        match self.subdir.as_deref() {
            None => Ok(None),
            Some(subdir) => {
                validate_subdir(subdir).map_err(|reason| ManifestError::GitSubdirInvalid {
                    git: self.git.clone(),
                    subdir: subdir.to_string(),
                    reason,
                })?;
                Ok(Some(subdir))
            }
        }
    }
}

/// Whether `name` can be a package name. It becomes the prefix of Stan
/// identifiers (`pkg::func` -> `pkg__func`) and must survive the call-site
/// scanner, so it follows Stan's identifier rules: a letter, then letters,
/// digits and `_`. Notably no `-`: `laplace-splines::f(` would be read as
/// `laplace - splines::f(`.
pub fn is_valid_package_name(name: &str) -> bool {
    // `__` is reserved for generated names: the whole point of `pkg__func`
    // is that the two halves can be told apart, which a package name
    // containing `__` would defeat.
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !name.contains(crate::parser::identifiers::RESERVED_SEPARATOR)
}

/// Why `name` is not a valid package name, for error messages.
pub const PACKAGE_NAME_RULE: &str =
    "a package name must start with a letter and contain only letters, digits and single `_` \
     (it becomes the `pkg__` prefix of Stan identifiers, so `__` is reserved)";

/// Reject anything that is not a plain relative path *inside* the clone.
/// A `subdir` reaches the filesystem straight from `laplace.toml` and from
/// `laplace.lock`'s `source` string, so an absolute path or a `..`
/// component would let a manifest read and install files from outside the
/// checkout it is supposed to be confined to.
pub(crate) fn validate_subdir(subdir: &str) -> Result<(), &'static str> {
    use std::path::Component;

    if subdir.is_empty() {
        return Err("it is empty -- omit `subdir` for a package at the repository root");
    }
    if subdir.contains('#') {
        return Err(
            "it contains `#`, which laplace.lock uses to separate the subdirectory \
                    from the git ref",
        );
    }
    for component in Path::new(subdir).components() {
        match component {
            Component::Normal(_) => {}
            Component::CurDir => {}
            Component::ParentDir => return Err("it contains a `..` component"),
            Component::RootDir | Component::Prefix(_) => return Err("it is an absolute path"),
        }
    }
    Ok(())
}

/// Package-level `laplace.toml`, shipped alongside a package's `.stan` /
/// `.laplacelib` file(s) in the registry.
///
/// ```toml
/// name = "regression"
/// version = "1.0.0"
/// exports = ["fit"]
///
/// [dependencies]
/// stats = "^1.0"
/// ```
///
/// `[dependencies]` uses exactly the same syntax as a project's
/// `laplace.toml` -- that is what lets a `.laplacelib` library depend on
/// another library. A package with no `[dependencies]` table (every package
/// written before libraries could depend on libraries) reads as a leaf.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackageManifest {
    pub name: String,
    pub version: String,
    /// One line saying what the package is for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// `"Name"` or `"Name <email>"`, one per author.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub authors: Vec<String>,
    /// An SPDX license expression (`"MIT"`, `"MIT OR Apache-2.0"`). Only
    /// its shape is checked, by `laplace release`
    /// ([`crate::metadata::validate_license`]); reading a manifest never
    /// fails over it, so a consumer's build cannot break on a dependency's
    /// metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Where the source lives, as a web URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repository: Option<String>,
    /// Code ported or adapted from elsewhere, one line each, with its
    /// origin and license.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub credits: Vec<String>,
    /// Semver range the running `laplace` must satisfy to build this
    /// package, e.g. `">=0.2"` for a package that uses `pub`. `None` means
    /// any compiler.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace: Option<String>,
    /// What the package provides. Absent means a function library, exactly
    /// as before kernel packages existed, and it is never written for one.
    #[serde(default, skip_serializing_if = "PackageKind::is_functions")]
    pub kind: PackageKind,
    #[serde(default)]
    pub exports: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dependencies: BTreeMap<String, Dependency>,
}

impl PackageManifest {
    /// A leaf package manifest: no dependencies of its own.
    pub fn new(name: impl Into<String>, version: impl Into<String>, exports: Vec<String>) -> Self {
        PackageManifest {
            name: name.into(),
            version: version.into(),
            description: None,
            authors: Vec::new(),
            license: None,
            repository: None,
            credits: Vec::new(),
            laplace: None,
            kind: PackageKind::Functions,
            exports,
            dependencies: BTreeMap::new(),
        }
    }
}

/// `kind` in a package's `laplace.toml`.
///
/// - `functions` (the default): `.stan` / `.laplacelib` sources, used from a
///   model's `library { }` block. Every package before kernel packages.
/// - `kernels`: `.lapis` files under `kernels/`, used from a
///   `.lapsampler`'s `library { }` block by `laplace-sample` (Phase 4). The
///   compiler installs, locks and checksums them like any package, and never
///   compiles them.
/// - `models` (JAX step 7): functions-only `.lapis` files under
///   `models/`, the log densities a `.lapsampler`'s `target { }` names as
///   `package::function`. Handled like `kernels`: installed, locked and
///   checksummed, never compiled by this crate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PackageKind {
    #[default]
    Functions,
    Kernels,
    Models,
}

impl PackageKind {
    pub fn is_functions(&self) -> bool {
        *self == PackageKind::Functions
    }
    pub fn is_kernels(&self) -> bool {
        *self == PackageKind::Kernels
    }
    pub fn is_models(&self) -> bool {
        *self == PackageKind::Models
    }
    /// What `kind = "..."` says, as written.
    pub fn as_str(&self) -> &'static str {
        match self {
            PackageKind::Functions => "functions",
            PackageKind::Kernels => "kernels",
            PackageKind::Models => "models",
        }
    }
    /// The first compiler that understands this kind, and the requirement
    /// a package of it must declare; `None` for function libraries.
    pub fn since(&self) -> Option<(semver::Version, &'static str)> {
        match self {
            PackageKind::Functions => None,
            PackageKind::Kernels => Some((KERNEL_PACKAGES_SINCE, KERNEL_PACKAGES_REQUIREMENT)),
            PackageKind::Models => Some((MODEL_PACKAGES_SINCE, MODEL_PACKAGES_REQUIREMENT)),
        }
    }
}

/// The first compiler that understands kernel packages. A kernel package
/// must declare a `laplace` requirement that excludes every compiler before
/// it: those compilers ignore `kind` and would install a kernel package as
/// an empty function library (and rewrite the lock without saying so). With
/// the requirement they stop at the existing compiler gate instead, with
/// "requires laplace >=0.3 ... laplace self-update".
pub const KERNEL_PACKAGES_SINCE: semver::Version = semver::Version::new(0, 3, 0);

/// The first compiler that understands `posterior quantities`. A package
/// whose templates or macros contribute to that block must keep older
/// compilers out: they do not know the block as a template target and
/// reject the library. `laplace release` adds the requirement.
pub const POSTERIOR_SINCE: semver::Version = semver::Version::new(0, 6, 0);

/// The requirement `laplace release` adds for [`POSTERIOR_SINCE`].
pub const POSTERIOR_REQUIREMENT: &str = ">=0.6";

/// `current` raised to keep compilers before `since` out, or `None` when it
/// already does. An existing range is kept and `requirement` appended, so
/// an upper bound survives; a range that does not parse is replaced.
pub fn raised_requirement(
    current: Option<&str>,
    since: &semver::Version,
    requirement: &str,
) -> Option<String> {
    let parsed = current.and_then(|r| semver::VersionReq::parse(r).ok());
    if parsed
        .as_ref()
        .is_some_and(|r| excludes_compilers_before(r, since))
    {
        return None;
    }
    Some(match (current, parsed) {
        (Some(range), Some(_)) => format!("{range}, {requirement}"),
        _ => requirement.to_string(),
    })
}

/// The first compiler that reads Lapis (`.lapis`) files and `pub`
/// functions. Before it, kernel and model package files were `.lapkernel`
/// and every model function was public: an older compiler finds no kernels
/// in a `.lapis` package and cannot parse `pub`.
pub const LAPIS_SINCE: semver::Version = semver::Version::new(0, 7, 0);

/// The requirement `laplace new kernel` and `laplace new model` write, and
/// `laplace release` adds, for [`LAPIS_SINCE`].
pub const LAPIS_REQUIREMENT: &str = ">=0.7";

/// The least requirement a kernel package may have.
pub const KERNEL_PACKAGES_REQUIREMENT: &str = ">=0.3";

/// The first compiler that understands model packages (`kind = "models"`).
/// Compilers from 0.3 reject the value as an unknown `kind`, those before
/// ignore it; a model package's `laplace` requirement stops both at the
/// compiler gate, with "self-update", before either.
pub const MODEL_PACKAGES_SINCE: semver::Version = semver::Version::new(0, 5, 0);

/// The least requirement a model package may have.
pub const MODEL_PACKAGES_REQUIREMENT: &str = ">=0.5";

/// Does `req` admit only versions at or above [`KERNEL_PACKAGES_SINCE`]?
#[cfg(test)]
fn excludes_pre_kernel_compilers(req: &semver::VersionReq) -> bool {
    excludes_compilers_before(req, &KERNEL_PACKAGES_SINCE)
}

/// Does `req` admit only versions at or above `since`? True when one of
/// its comparators (they all must hold) has a lower bound there. Shared by
/// every "older compilers would misread this" gate: kernel packages, and
/// projects that use the registry.
pub fn excludes_compilers_before(req: &semver::VersionReq, since: &semver::Version) -> bool {
    use semver::Op;
    let since = (since.major, since.minor, since.patch);
    req.comparators.iter().any(|c| {
        let (major, minor, patch) = (c.major, c.minor, c.patch);
        let lower = match c.op {
            Op::Exact | Op::GreaterEq | Op::Tilde | Op::Caret | Op::Wildcard => {
                Some((major, minor.unwrap_or(0), patch.unwrap_or(0)))
            }
            Op::Greater => Some(match (minor, patch) {
                (None, _) => (major + 1, 0, 0),
                (Some(m), None) => (major, m + 1, 0),
                (Some(m), Some(p)) => (major, m, p + 1),
            }),
            _ => None,
        };
        lower.is_some_and(|l| l >= since)
    })
}

#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("failed to read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse {path}: {source}{hint}")]
    Parse {
        path: PathBuf,
        #[source]
        source: Box<toml::de::Error>,
        /// A `help:` line for a mistake laplace recognises, or nothing.
        hint: String,
    },

    #[error("failed to serialize manifest for {path}: {source}")]
    Serialize {
        path: PathBuf,
        #[source]
        source: toml::ser::Error,
    },

    #[error("git dependency `{git}` needs a `tag` or a `rev`")]
    GitRefMissing { git: String },

    #[error("git dependency `{git}` has an invalid `subdir` (`{subdir}`): {reason}")]
    GitSubdirInvalid {
        git: String,
        subdir: String,
        reason: &'static str,
    },

    #[error("git dependency `{git}` cannot have both `tag` and `rev` set")]
    GitRefAmbiguous { git: String },

    #[error("path dependency `{path}` has an invalid `subdir` (`{subdir}`): {reason}")]
    PathSubdirInvalid {
        path: String,
        subdir: String,
        reason: &'static str,
    },

    #[error(
        "{path} requires laplace {required}, but this is laplace {running}\n  help: update the \
         compiler with `laplace self-update` (it prints the right command if laplace came from a \
         package manager)"
    )]
    CompilerTooOld {
        path: PathBuf,
        required: String,
        running: String,
    },

    #[error(
        "{path}: a package with `kind = \"{kind}\"` must require laplace {since} or newer, \
         or older compilers would install it as an empty function library\n  help: add `laplace = \
         \"{requirement}\"` to it{found}"
    )]
    KernelPackageNeedsCompilerRequirement {
        path: PathBuf,
        kind: &'static str,
        since: String,
        requirement: &'static str,
        found: String,
    },

    #[error(
        "{path} requires laplace {required}, which ends before this compiler (laplace {running})\n  \
         help: {help}"
    )]
    CompilerTooNew {
        path: PathBuf,
        required: String,
        running: String,
        help: String,
    },

    #[error(
        "{path}: `version = \"{version}\"` is not a valid version: {source}\n  help: a version has \
         three numbers, as in `1.0.0`"
    )]
    InvalidPackageVersion {
        path: PathBuf,
        version: String,
        #[source]
        source: semver::Error,
    },

    #[error("{path}: `laplace = \"{value}\"` is not a valid version requirement: {source}")]
    InvalidCompilerRequirement {
        path: PathBuf,
        value: String,
        #[source]
        source: semver::Error,
    },
}

impl ManifestError {
    /// The same error, naming `path` as the file it is about: for a path
    /// dependency read from its cached copy, the user's own file (rough
    /// edge 67).
    pub fn shown_at(self, path: &Path) -> Self {
        use ManifestError::*;
        let p = path.to_path_buf();
        match self {
            Io { source, .. } => Io { path: p, source },
            Parse { source, hint, .. } => Parse {
                path: p,
                source,
                hint,
            },
            Serialize { source, .. } => Serialize { path: p, source },
            CompilerTooOld {
                required, running, ..
            } => CompilerTooOld {
                path: p,
                required,
                running,
            },
            CompilerTooNew {
                required,
                running,
                help,
                ..
            } => CompilerTooNew {
                path: p,
                required,
                running,
                help,
            },
            KernelPackageNeedsCompilerRequirement {
                kind,
                since,
                requirement,
                found,
                ..
            } => KernelPackageNeedsCompilerRequirement {
                path: p,
                kind,
                since,
                requirement,
                found,
            },
            InvalidCompilerRequirement { value, source, .. } => InvalidCompilerRequirement {
                path: p,
                value,
                source,
            },
            InvalidPackageVersion {
                version, source, ..
            } => InvalidPackageVersion {
                path: p,
                version,
                source,
            },
            other => other,
        }
    }
}

/// Check a manifest's `laplace = "<range>"` against the running compiler.
/// `None` (no key) accepts every compiler.
pub fn check_compiler_requirement(
    path: &Path,
    required: Option<&str>,
) -> Result<(), ManifestError> {
    check_compiler_requirement_against(path, required, &crate::version::current())
}

fn check_compiler_requirement_against(
    path: &Path,
    required: Option<&str>,
    running: &semver::Version,
) -> Result<(), ManifestError> {
    let Some(required) = required else {
        return Ok(());
    };
    let req = semver::VersionReq::parse(required).map_err(|source| {
        ManifestError::InvalidCompilerRequirement {
            path: path.to_path_buf(),
            value: required.to_string(),
            source,
        }
    })?;
    if req.matches(running) {
        return Ok(());
    }
    if let Some(help) = too_new_help(required, &req, running) {
        return Err(ManifestError::CompilerTooNew {
            path: path.to_path_buf(),
            required: required.to_string(),
            running: running.to_string(),
            help,
        });
    }
    Err(ManifestError::CompilerTooOld {
        path: path.to_path_buf(),
        required: required.to_string(),
        running: running.to_string(),
    })
}

/// The lowest version a comparator admits, if it has a lower bound.
fn comparator_lower_bound(c: &semver::Comparator) -> Option<semver::Version> {
    use semver::Op;
    let (major, minor, patch) = (c.major, c.minor, c.patch);
    let (major, minor, patch) = match c.op {
        Op::Exact | Op::GreaterEq | Op::Tilde | Op::Caret | Op::Wildcard => {
            (major, minor.unwrap_or(0), patch.unwrap_or(0))
        }
        Op::Greater => match (minor, patch) {
            (None, _) => (major + 1, 0, 0),
            (Some(m), None) => (major, m + 1, 0),
            (Some(m), Some(p)) => (major, m, p + 1),
        },
        _ => return None,
    };
    Some(semver::Version::new(major, minor, patch))
}

/// When `req` refuses `running` only because the compiler is *newer* than
/// it allows (rough edge 63: `laplace = "0.4"` means `^0.4`, which a 0.5
/// compiler fails), the help to give instead of "update the compiler".
/// `None` when some comparator wants a newer compiler: then updating is
/// the right advice.
fn too_new_help(
    required: &str,
    req: &semver::VersionReq,
    running: &semver::Version,
) -> Option<String> {
    let plain = semver::Version::new(running.major, running.minor, running.patch);
    let mut lowest: Option<semver::Version> = None;
    for c in &req.comparators {
        let lower = comparator_lower_bound(c);
        if let Some(l) = &lower {
            if lowest.as_ref().is_none_or(|cur| l > cur) {
                lowest = Some(l.clone());
            }
        }
        if c.matches(running) {
            continue;
        }
        if lower.is_some_and(|l| plain < l) {
            return None;
        }
    }
    let suggestion = match &lowest {
        Some(l) if l.patch == 0 => format!("laplace = \">={}.{}\"", l.major, l.minor),
        Some(l) => format!("laplace = \">={l}\""),
        None => "laplace = \">=...\"".to_string(),
    };
    let bare = required
        .trim_start()
        .starts_with(|ch: char| ch.is_ascii_digit());
    Some(if bare && req.comparators.len() == 1 {
        format!(
            "a range without an operator means `^{}`, which does not include laplace \
             {running}; if newer compilers are fine, write `{suggestion}`",
            required.trim()
        )
    } else {
        format!("if newer compilers are fine, widen the range, for example to `{suggestion}`")
    })
}

/// Parse a manifest, enforcing its `laplace` requirement.
///
/// The requirement is checked even when the manifest does not otherwise
/// parse: a manifest written for a newer compiler may well use syntax this
/// one does not know, and "you need laplace >=0.3" is the useful message
/// there, not "unknown field". The bare parse error is only reported when
/// the requirement is absent or satisfied.
fn parse_checked<T: serde::de::DeserializeOwned>(
    path: &Path,
    text: &str,
    requirement: impl Fn(&T) -> Option<&str>,
) -> Result<T, ManifestError> {
    match toml::from_str::<T>(text) {
        Ok(parsed) => {
            check_compiler_requirement(path, requirement(&parsed))?;
            Ok(parsed)
        }
        Err(source) => {
            let raw = toml::from_str::<toml::Table>(text).ok();
            let required = raw
                .as_ref()
                .and_then(|table| table.get("laplace"))
                .and_then(|value| value.as_str());
            check_compiler_requirement(path, required)?;
            // The header Cargo, uv and others have, and laplace does not.
            let hint = ["package", "project"]
                .into_iter()
                .find(|key| {
                    raw.as_ref()
                        .is_some_and(|t| t.get(*key).is_some_and(|v| v.is_table()))
                })
                .map(|key| {
                    format!(
                        "  help: laplace.toml has no `[{key}]` header; write `name = ...` and \
                         `version = ...` at the top of the file"
                    )
                })
                .unwrap_or_default();
            Err(ManifestError::Parse {
                path: path.to_path_buf(),
                source: Box::new(source),
                hint,
            })
        }
    }
}

/// Enforce a project's `laplace` requirement without reading anything else
/// from its manifest. `build`, `install` and `doc` call this: they work from
/// `laplace.lock` alone and must not consult the dependency ranges, but a
/// compiler gate decides nothing about *what* gets installed, only whether
/// this binary may try. A missing or unreadable manifest imposes nothing --
/// the commands that need it report that themselves.
pub fn check_project_compiler_requirement(path: &Path) -> Result<(), ManifestError> {
    let Ok(text) = fs::read_to_string(path) else {
        return Ok(());
    };
    let Ok(table) = toml::from_str::<toml::Table>(&text) else {
        return Ok(());
    };
    check_compiler_requirement(path, table.get("laplace").and_then(|v| v.as_str()))
}

/// Every top-level key a `laplace.toml` can have: a project's, and a
/// package's (a package folder is also a project when its tests need
/// dependencies).
pub const KNOWN_MANIFEST_KEYS: &[&str] = &[
    "laplace",
    "dependencies",
    "name",
    "version",
    "description",
    "authors",
    "license",
    "repository",
    "credits",
    "kind",
    "exports",
];

/// Warnings for top-level keys of `laplace.toml` that this compiler does
/// not know (rough edge 63). They are ignored, not refused, so that a newer
/// compiler can add keys older ones skip; the warning keeps a misspelling
/// from going unnoticed. Best effort: an unreadable file gives none.
pub fn unknown_key_warnings(path: &Path) -> Vec<String> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(table) = toml::from_str::<toml::Table>(&text) else {
        return Vec::new();
    };
    table
        .keys()
        .filter(|key| !KNOWN_MANIFEST_KEYS.contains(&key.as_str()))
        .map(|key| {
            let hint = KNOWN_MANIFEST_KEYS
                .iter()
                .filter(|known| edit_distance(key, known) <= 2)
                .min_by_key(|known| edit_distance(key, known))
                .map(|known| format!(" (did you mean `{known}`?)"))
                .unwrap_or_default();
            format!(
                "{}: `{key}` is not a key laplace {} knows, so it is ignored{hint}",
                path.display(),
                crate::version::current()
            )
        })
        .collect()
}

/// Levenshtein distance, for "did you mean".
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cur = row[j + 1];
            row[j + 1] = if ca == *cb {
                prev
            } else {
                1 + prev.min(row[j]).min(cur)
            };
            prev = cur;
        }
    }
    row[b.len()]
}

/// Read a project's `laplace.toml`. A missing file is treated as an empty
/// manifest (no dependencies yet) rather than an error, so a fresh project
/// can run `laplace add` before `laplace.toml` exists.
pub fn read_project_manifest(path: &Path) -> Result<ProjectManifest, ManifestError> {
    match fs::read_to_string(path) {
        Ok(text) => parse_checked(path, &text, |m: &ProjectManifest| m.laplace.as_deref()),
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
            Ok(ProjectManifest::default())
        }
        Err(source) => Err(ManifestError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

pub fn write_project_manifest(
    path: &Path,
    manifest: &ProjectManifest,
) -> Result<(), ManifestError> {
    // Edit the file that is there rather than replacing it: everything
    // this struct does not model (comments, a package's `name` and
    // `version` when `laplace add` runs inside a library) must survive.
    let text = match fs::read_to_string(path)
        .ok()
        .and_then(|old| old.parse::<toml_edit::DocumentMut>().ok())
    {
        Some(mut doc) => {
            merge_project_keys(&mut doc, manifest);
            doc.to_string()
        }
        // A new file goes through the same merge, so its dependencies are
        // inline tables like every later one, not `[dependencies.name]`
        // sub-tables (rough edge 63).
        None => {
            let mut doc = toml_edit::DocumentMut::new();
            merge_project_keys(&mut doc, manifest);
            doc.to_string()
        }
    };
    fs::write(path, text).map_err(|source| ManifestError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Make `doc`'s `laplace` key and `[dependencies]` say what `manifest`
/// says, leaving every entry that already does untouched.
fn merge_project_keys(doc: &mut toml_edit::DocumentMut, manifest: &ProjectManifest) {
    use toml_edit::{Item, Table, Value};
    match &manifest.laplace {
        Some(range) if doc.get("laplace").and_then(|i| i.as_str()) != Some(range) => {
            doc["laplace"] = toml_edit::value(range.clone());
        }
        Some(_) => {}
        None => {
            doc.remove("laplace");
        }
    }

    if doc
        .get("dependencies")
        .and_then(Item::as_table_like)
        .is_none()
    {
        if manifest.dependencies.is_empty() {
            return;
        }
        doc["dependencies"] = Item::Table(Table::new());
    }
    let deps = doc["dependencies"]
        .as_table_like_mut()
        .expect("just ensured");
    let stale: Vec<String> = deps
        .iter()
        .map(|(k, _)| k.to_string())
        .filter(|k| !manifest.dependencies.contains_key(k))
        .collect();
    for name in stale {
        deps.remove(&name);
    }
    for (name, dep) in &manifest.dependencies {
        let current = deps.get(name).and_then(|item| {
            let text = format!("x = {}", item_as_value_text(item)?);
            toml::from_str::<BTreeMap<String, Dependency>>(&text)
                .ok()?
                .remove("x")
        });
        if current.as_ref() == Some(dep) {
            continue;
        }
        let value: Value = match dep {
            Dependency::Range(range) => Value::from(range.clone()),
            other => {
                let text = toml::to_string(&BTreeMap::from([("x", other)]))
                    .expect("a dependency serializes");
                let parsed: toml_edit::DocumentMut = text.parse().expect("toml writes toml");
                match parsed["x"].clone() {
                    Item::Table(table) => Value::InlineTable(table.into_inline_table()),
                    Item::Value(v) => v,
                    _ => unreachable!("a dependency is a string or a table"),
                }
            }
        };
        deps.insert(name, Item::Value(value));
    }
}

/// An item's text as a TOML value, for re-reading it as a [`Dependency`].
fn item_as_value_text(item: &toml_edit::Item) -> Option<String> {
    match item {
        toml_edit::Item::Value(v) => Some(v.to_string()),
        toml_edit::Item::Table(t) => Some(t.clone().into_inline_table().to_string()),
        _ => None,
    }
}

/// Read a package's own `laplace.toml`. Unlike the project manifest, this
/// must exist -- every package in the registry ships one. Fails with
/// [`ManifestError::CompilerTooOld`] if the package needs a newer laplace.
pub fn read_package_manifest(path: &Path) -> Result<PackageManifest, ManifestError> {
    let text = fs::read_to_string(path).map_err(|source| ManifestError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let manifest = parse_checked(path, &text, |m: &PackageManifest| m.laplace.as_deref())?;
    check_kernel_package_gate(path, &manifest)?;
    // Rough edge 63: `version = "0.2"` used to be accepted here and fail
    // later with a message that named neither the file nor the package.
    semver::Version::parse(&manifest.version).map_err(|source| {
        ManifestError::InvalidPackageVersion {
            path: path.to_path_buf(),
            version: manifest.version.clone(),
            source,
        }
    })?;
    Ok(manifest)
}

/// A kernel or model package must keep the compilers that do not know its
/// kind out (see [`KERNEL_PACKAGES_SINCE`], [`MODEL_PACKAGES_SINCE`]).
fn check_kernel_package_gate(path: &Path, m: &PackageManifest) -> Result<(), ManifestError> {
    let Some((since, requirement)) = m.kind.since() else {
        return Ok(());
    };
    let ok = m
        .laplace
        .as_deref()
        .and_then(|r| semver::VersionReq::parse(r).ok())
        .is_some_and(|r| excludes_compilers_before(&r, &since));
    if ok {
        return Ok(());
    }
    Err(ManifestError::KernelPackageNeedsCompilerRequirement {
        path: path.to_path_buf(),
        kind: m.kind.as_str(),
        since: since.to_string(),
        requirement,
        found: match &m.laplace {
            Some(r) => format!(" (it has `laplace = \"{r}\"`)"),
            None => String::new(),
        },
    })
}

pub fn write_package_manifest(
    path: &Path,
    manifest: &PackageManifest,
) -> Result<(), ManifestError> {
    let text = toml::to_string_pretty(manifest).map_err(|source| ManifestError::Serialize {
        path: path.to_path_buf(),
        source,
    })?;
    fs::write(path, text).map_err(|source| ManifestError::Io {
        path: path.to_path_buf(),
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- rough edge 63 ----------------------------------------------------

    fn requirement_error(required: &str, running: &str) -> String {
        check_compiler_requirement_against(
            Path::new("laplace.toml"),
            Some(required),
            &semver::Version::parse(running).unwrap(),
        )
        .unwrap_err()
        .to_string()
    }

    #[test]
    fn a_cargo_style_header_is_named_in_the_error() {
        let text = "[package]\nname = \"x\"\nversion = \"0.1.0\"\n";
        let error = parse_checked::<PackageManifest>(Path::new("laplace.toml"), text, |m| {
            m.laplace.as_deref()
        })
        .unwrap_err();
        assert!(
            error.to_string().contains("has no `[package]` header"),
            "{error}"
        );
    }

    #[test]
    fn a_requirement_is_raised_only_when_it_lets_older_compilers_in() {
        let since = POSTERIOR_SINCE;
        let raise = |r: Option<&str>| raised_requirement(r, &since, POSTERIOR_REQUIREMENT);
        assert_eq!(raise(None).as_deref(), Some(">=0.6"));
        assert_eq!(raise(Some(">=0.4")).as_deref(), Some(">=0.4, >=0.6"));
        assert_eq!(
            raise(Some(">=0.4, <1")).as_deref(),
            Some(">=0.4, <1, >=0.6")
        );
        assert_eq!(raise(Some("not a range")).as_deref(), Some(">=0.6"));
        assert_eq!(raise(Some(">=0.6")), None);
        assert_eq!(raise(Some("^0.7")), None);
    }

    #[test]
    fn a_bare_range_that_a_newer_compiler_fails_says_so_instead_of_update() {
        let err = requirement_error("0.4", "0.5.0");
        assert!(
            err.contains("ends before this compiler (laplace 0.5.0)"),
            "{err}"
        );
        assert!(err.contains("means `^0.4`"), "{err}");
        assert!(err.contains("`laplace = \">=0.4\"`"), "{err}");
        assert!(!err.contains("self-update"), "{err}");
    }

    #[test]
    fn an_upper_bound_below_the_compiler_suggests_widening() {
        let err = requirement_error(">=0.3, <0.5", "0.5.0");
        assert!(err.contains("widen the range"), "{err}");
        assert!(err.contains("`laplace = \">=0.3\"`"), "{err}");
    }

    #[test]
    fn a_requirement_above_the_compiler_still_says_update() {
        for required in ["^0.7", ">=0.6", "0.7", ">=0.3, >=0.6"] {
            let err = requirement_error(required, "0.5.0");
            assert!(err.contains("self-update"), "{required}: {err}");
        }
    }

    fn parse_deps(text: &str) -> Result<ProjectManifest, String> {
        toml::from_str::<ProjectManifest>(text).map_err(|e| e.to_string())
    }

    #[test]
    fn a_wrong_key_in_a_path_dependency_is_named() {
        let err = parse_deps("[dependencies]\nc = { path = \"../c\", tag = \"x\" }\n").unwrap_err();
        assert!(
            err.contains("path dependency: unknown field `tag`"),
            "{err}"
        );
        assert!(!err.contains("untagged"), "{err}");
    }

    #[test]
    fn a_cargo_style_version_table_says_to_write_the_range() {
        let err = parse_deps("[dependencies]\nc = { version = \"1.2\" }\n").unwrap_err();
        assert!(
            err.contains("write `\"1.2\"` instead of the table"),
            "{err}"
        );
        let err = parse_deps("[dependencies]\nc = { foo = 1 }\n").unwrap_err();
        assert!(err.contains("needs `git`"), "{err}");
        let err = parse_deps("[dependencies]\nc = 3\n").unwrap_err();
        assert!(err.contains("not an integer"), "{err}");
    }

    #[test]
    fn every_dependency_form_still_reads() {
        let m = parse_deps(
            "[dependencies]\na = \"^1.0\"\nb = { git = \"u\", tag = \"t\" }\n\
             c = { path = \"../c\", subdir = \"s\" }\n",
        )
        .unwrap();
        assert_eq!(m.dependencies["a"], Dependency::Range("^1.0".into()));
        assert!(matches!(m.dependencies["b"], Dependency::Git(_)));
        assert!(matches!(m.dependencies["c"], Dependency::Path(_)));
    }

    #[test]
    fn a_package_version_with_two_numbers_names_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(&path, "name = \"c\"\nversion = \"0.2\"\n").unwrap();
        let err = read_package_manifest(&path).unwrap_err().to_string();
        assert!(err.contains(&path.display().to_string()), "{err}");
        assert!(
            err.contains("`version = \"0.2\"` is not a valid version"),
            "{err}"
        );
    }

    #[test]
    fn unknown_top_level_keys_are_warned_about_with_a_suggestion() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            "naem = \"x\"\nzzz = 1\nlaplace = \">=0.1\"\n[dependencies]\n",
        )
        .unwrap();
        let warnings = unknown_key_warnings(&path);
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(warnings[0].contains("`naem`") && warnings[0].contains("did you mean `name`?"));
        assert!(warnings[1].contains("`zzz`") && !warnings[1].contains("did you mean"));
    }

    #[test]
    fn a_new_manifest_writes_inline_dependency_tables() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        let mut manifest = ProjectManifest::default();
        manifest.dependencies.insert(
            "curves".into(),
            Dependency::Path(PathDependency {
                path: "../curves".into(),
                subdir: None,
            }),
        );
        write_project_manifest(&path, &manifest).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(text, "[dependencies]\ncurves = { path = \"../curves\" }\n");
        assert_eq!(read_project_manifest(&path).unwrap(), manifest);
    }

    #[test]
    fn missing_project_manifest_reads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        assert_eq!(
            read_project_manifest(&path).unwrap(),
            ProjectManifest::default()
        );
    }

    #[test]
    fn project_manifest_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        let mut manifest = ProjectManifest::default();
        manifest
            .dependencies
            .insert("gps".to_string(), Dependency::Range("^1.0".to_string()));

        write_project_manifest(&path, &manifest).unwrap();
        assert_eq!(read_project_manifest(&path).unwrap(), manifest);
    }

    #[test]
    fn project_manifest_parses_git_table_form() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            concat!(
                "[dependencies]\n",
                "gps = { git = \"https://github.com/user/repo\", tag = \"0.1.0\" }\n",
                "gps2 = { git = \"https://github.com/user/repo\", rev = \"abc123\" }\n",
            ),
        )
        .unwrap();

        let manifest = read_project_manifest(&path).unwrap();
        assert_eq!(
            manifest.dependencies.get("gps").unwrap(),
            &Dependency::Git(GitDependency {
                git: "https://github.com/user/repo".to_string(),
                tag: Some("0.1.0".to_string()),
                rev: None,
                subdir: None,
            })
        );
        assert_eq!(manifest.dependencies.get("gps").unwrap().as_range(), None);
        assert_eq!(
            manifest.dependencies.get("gps2").unwrap(),
            &Dependency::Git(GitDependency {
                git: "https://github.com/user/repo".to_string(),
                tag: None,
                rev: Some("abc123".to_string()),
                subdir: None,
            })
        );
    }

    #[test]
    fn git_dependency_parses_and_round_trips_a_subdir() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            concat!(
                "[dependencies]\n",
                "gps = { git = \"https://github.com/user/repo\", tag = \"0.1.0\", \
                 subdir = \"laplace\" }\n",
            ),
        )
        .unwrap();

        let manifest = read_project_manifest(&path).unwrap();
        let dep = GitDependency {
            git: "https://github.com/user/repo".to_string(),
            tag: Some("0.1.0".to_string()),
            rev: None,
            subdir: Some("laplace".to_string()),
        };
        assert_eq!(
            manifest.dependencies.get("gps").unwrap(),
            &Dependency::Git(dep.clone())
        );
        assert_eq!(dep.subdir().unwrap(), Some("laplace"));

        // Writing it back and reading it again keeps the subdir.
        let out = dir.path().join("out.toml");
        write_project_manifest(&out, &manifest).unwrap();
        assert_eq!(read_project_manifest(&out).unwrap(), manifest);
    }

    #[test]
    fn a_git_dependency_without_a_subdir_serializes_without_the_key() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        let mut manifest = ProjectManifest::default();
        manifest.dependencies.insert(
            "gps".to_string(),
            Dependency::Git(GitDependency {
                git: "https://example.com/repo".to_string(),
                tag: Some("0.1.0".to_string()),
                rev: None,
                subdir: None,
            }),
        );
        write_project_manifest(&path, &manifest).unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("subdir"));
    }

    #[test]
    fn a_subdir_that_escapes_the_repository_is_rejected() {
        for bad in ["../elsewhere", "/etc", "", "lib#x", "a/../../b"] {
            let dep = GitDependency {
                git: "https://example.com/repo".to_string(),
                tag: Some("0.1.0".to_string()),
                rev: None,
                subdir: Some(bad.to_string()),
            };
            assert!(
                matches!(dep.subdir(), Err(ManifestError::GitSubdirInvalid { .. })),
                "expected `{bad}` to be rejected"
            );
        }
    }

    #[test]
    fn a_nested_subdir_is_accepted() {
        let dep = GitDependency {
            git: "https://example.com/repo".to_string(),
            tag: Some("0.1.0".to_string()),
            rev: None,
            subdir: Some("pkgs/stats".to_string()),
        };
        assert_eq!(dep.subdir().unwrap(), Some("pkgs/stats"));
    }

    #[test]
    fn git_dependency_requires_exactly_one_of_tag_or_rev() {
        let neither = GitDependency {
            git: "https://example.com/repo".to_string(),
            tag: None,
            rev: None,
            subdir: None,
        };
        assert!(matches!(
            neither.git_ref(),
            Err(ManifestError::GitRefMissing { .. })
        ));

        let both = GitDependency {
            git: "https://example.com/repo".to_string(),
            tag: Some("0.1.0".to_string()),
            rev: Some("abc123".to_string()),
            subdir: None,
        };
        assert!(matches!(
            both.git_ref(),
            Err(ManifestError::GitRefAmbiguous { .. })
        ));

        let tag_only = GitDependency {
            git: "https://example.com/repo".to_string(),
            tag: Some("0.1.0".to_string()),
            rev: None,
            subdir: None,
        };
        assert_eq!(tag_only.git_ref().unwrap(), "0.1.0");
    }

    #[test]
    fn package_manifest_parses_name_version_exports() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            "name = \"gps\"\nversion = \"1.0.0\"\nexports = [\"rbf_cov\", \"matern_cov\"]\n",
        )
        .unwrap();

        let manifest = read_package_manifest(&path).unwrap();
        assert_eq!(manifest.name, "gps");
        assert_eq!(manifest.version, "1.0.0");
        assert_eq!(manifest.exports, vec!["rbf_cov", "matern_cov"]);
        assert!(manifest.dependencies.is_empty());
    }

    #[test]
    fn package_manifest_parses_its_own_dependencies() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            concat!(
                "name = \"regression\"\n",
                "version = \"1.0.0\"\n",
                "exports = [\"fit\"]\n",
                "\n[dependencies]\n",
                "stats = \"^1.0\"\n",
                "priors = { git = \"https://example.com/priors\", tag = \"0.2.0\" }\n",
            ),
        )
        .unwrap();

        let manifest = read_package_manifest(&path).unwrap();
        assert_eq!(
            manifest.dependencies.get("stats").unwrap().as_range(),
            Some("^1.0")
        );
        assert!(matches!(
            manifest.dependencies.get("priors").unwrap(),
            Dependency::Git(_)
        ));
    }

    #[test]
    fn a_package_manifest_with_dependencies_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        let mut manifest = PackageManifest::new("regression", "1.0.0", vec!["fit".to_string()]);
        manifest
            .dependencies
            .insert("stats".to_string(), Dependency::Range("^1.0".to_string()));

        write_package_manifest(&path, &manifest).unwrap();
        assert_eq!(read_package_manifest(&path).unwrap(), manifest);
    }

    #[test]
    fn missing_package_manifest_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        assert!(read_package_manifest(&path).is_err());
    }

    fn v(s: &str) -> semver::Version {
        semver::Version::parse(s).unwrap()
    }

    #[test]
    fn a_satisfied_compiler_requirement_passes() {
        let path = Path::new("laplace.toml");
        assert!(check_compiler_requirement_against(path, Some(">=0.2"), &v("0.2.0")).is_ok());
        assert!(check_compiler_requirement_against(path, Some("^0.2"), &v("0.2.7")).is_ok());
    }

    #[test]
    fn a_missing_compiler_requirement_accepts_any_compiler() {
        let path = Path::new("laplace.toml");
        assert!(check_compiler_requirement_against(path, None, &v("0.0.1")).is_ok());
    }

    #[test]
    fn an_unsatisfied_compiler_requirement_names_both_versions_and_the_fix() {
        let path = Path::new("pkg/laplace.toml");
        let err = check_compiler_requirement_against(path, Some(">=0.3"), &v("0.2.0")).unwrap_err();
        let message = err.to_string();
        assert!(matches!(err, ManifestError::CompilerTooOld { .. }));
        assert!(message.contains("requires laplace >=0.3"), "{message}");
        assert!(message.contains("this is laplace 0.2.0"), "{message}");
        assert!(message.contains("laplace self-update"), "{message}");
    }

    #[test]
    fn a_malformed_compiler_requirement_is_reported_as_such() {
        let err = check_compiler_requirement_against(
            Path::new("laplace.toml"),
            Some("not a range"),
            &v("0.2.0"),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            ManifestError::InvalidCompilerRequirement { .. }
        ));
    }

    #[test]
    fn the_running_compiler_satisfies_its_own_minor_series() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        let series = format!(
            ">={}.{}",
            crate::version::current().major,
            crate::version::current().minor
        );
        fs::write(
            &path,
            format!("name = \"gps\"\nversion = \"1.0.0\"\nlaplace = \"{series}\"\n"),
        )
        .unwrap();
        let manifest = read_package_manifest(&path).unwrap();
        assert_eq!(manifest.laplace.as_deref(), Some(series.as_str()));
    }

    #[test]
    fn a_package_needing_a_newer_compiler_fails_to_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            "name = \"gps\"\nversion = \"1.0.0\"\nlaplace = \">=99.0\"\n",
        )
        .unwrap();
        assert!(matches!(
            read_package_manifest(&path),
            Err(ManifestError::CompilerTooOld { .. })
        ));
    }

    /// A manifest written for a newer compiler may use syntax this one
    /// cannot parse at all. The requirement still wins over the parse error.
    #[test]
    fn an_unparseable_manifest_for_a_newer_compiler_reports_the_requirement() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            "name = \"gps\"\nversion = \"1.0.0\"\nlaplace = \">=99.0\"\n\
             [dependencies]\nstats = { registry = \"future\", features = [1] }\n",
        )
        .unwrap();
        let err = read_package_manifest(&path).unwrap_err();
        assert!(matches!(err, ManifestError::CompilerTooOld { .. }), "{err}");

        // Without the requirement, the same text is a plain parse error.
        fs::write(
            &path,
            "name = \"gps\"\nversion = \"1.0.0\"\n\
             [dependencies]\nstats = { registry = \"future\", features = [1] }\n",
        )
        .unwrap();
        assert!(matches!(
            read_package_manifest(&path),
            Err(ManifestError::Parse { .. })
        ));
    }

    #[test]
    fn a_project_manifest_requirement_round_trips_through_add() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            "laplace = \">=0.2\"\n\n[dependencies]\ngps = \"^1.0\"\n",
        )
        .unwrap();
        let manifest = read_project_manifest(&path).unwrap();
        assert_eq!(manifest.laplace.as_deref(), Some(">=0.2"));
        write_project_manifest(&path, &manifest).unwrap();
        assert!(fs::read_to_string(&path)
            .unwrap()
            .contains("laplace = \">=0.2\""));
    }

    #[test]
    fn the_project_gate_ignores_a_missing_manifest_and_enforces_a_present_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        assert!(check_project_compiler_requirement(&path).is_ok());
        fs::write(&path, "laplace = \">=99\"\n").unwrap();
        assert!(matches!(
            check_project_compiler_requirement(&path),
            Err(ManifestError::CompilerTooOld { .. })
        ));
    }

    #[test]
    fn a_path_dependency_parses_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            "[dependencies]\ngps = { path = \"../gps\" }\nkern = { path = \"../repo\", subdir = \"lib\" }\n",
        )
        .unwrap();
        let manifest = read_project_manifest(&path).unwrap();
        assert_eq!(
            manifest.dependencies["gps"],
            Dependency::Path(PathDependency {
                path: "../gps".to_string(),
                subdir: None,
            })
        );
        match &manifest.dependencies["kern"] {
            Dependency::Path(dep) => assert_eq!(dep.subdir().unwrap(), Some("lib")),
            other => panic!("expected a path dependency, got {other:?}"),
        }
        write_project_manifest(&path, &manifest).unwrap();
        assert_eq!(read_project_manifest(&path).unwrap(), manifest);
    }

    #[test]
    fn a_manifest_without_kind_is_a_function_library_and_writes_no_kind() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(&path, "name = \"gps\"\nversion = \"1.0.0\"\n").unwrap();
        let m = read_package_manifest(&path).unwrap();
        assert_eq!(m.kind, PackageKind::Functions);
        write_package_manifest(&path, &m).unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("kind"));
        // An explicit `kind = "functions"` means the same.
        fs::write(
            &path,
            "name = \"gps\"\nversion = \"1.0.0\"\nkind = \"functions\"\n",
        )
        .unwrap();
        assert_eq!(
            read_package_manifest(&path).unwrap().kind,
            PackageKind::Functions
        );
    }

    #[test]
    fn a_kernel_package_parses_with_its_compiler_requirement() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            "name = \"langevin\"\nversion = \"0.1.0\"\nkind = \"kernels\"\nlaplace = \">=0.3\"\n",
        )
        .unwrap();
        let m = read_package_manifest(&path).unwrap();
        assert_eq!(m.kind, PackageKind::Kernels);
        write_package_manifest(&path, &m).unwrap();
        assert_eq!(read_package_manifest(&path).unwrap(), m);
    }

    #[test]
    fn a_kernel_package_must_keep_pre_kernel_compilers_out() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        for bad in [
            "",
            "laplace = \">=0.2\"\n",
            "laplace = \"*\"\n",
            "laplace = \"<99.0\"\n",
        ] {
            fs::write(
                &path,
                format!("name = \"langevin\"\nversion = \"0.1.0\"\nkind = \"kernels\"\n{bad}"),
            )
            .unwrap();
            let err = read_package_manifest(&path).unwrap_err();
            assert!(
                matches!(
                    err,
                    ManifestError::KernelPackageNeedsCompilerRequirement { .. }
                ),
                "{bad}: {err}"
            );
            assert!(err.to_string().contains("laplace = \">=0.3\""), "{err}");
        }
    }

    #[test]
    fn a_model_package_must_keep_compilers_before_models_out() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        let text =
            |req: &str| format!("name = \"gp\"\nversion = \"0.1.0\"\nkind = \"models\"\n{req}");
        // A kernel package's requirement is not enough: 0.3 and 0.4 know
        // `kind` but not `models`.
        for bad in ["", "laplace = \">=0.3\"\n", "laplace = \">=0.4\"\n"] {
            fs::write(&path, text(bad)).unwrap();
            let err = read_package_manifest(&path).unwrap_err().to_string();
            assert!(
                err.contains("a package with `kind = \"models\"` must require laplace 0.5.0"),
                "{err}"
            );
            assert!(err.contains("laplace = \">=0.5\""), "{err}");
        }
        fs::write(&path, text("laplace = \">=0.5\"\n")).unwrap();
        let m = read_package_manifest(&path).unwrap();
        assert_eq!(m.kind, PackageKind::Models);
        write_package_manifest(&path, &m).unwrap();
        assert!(fs::read_to_string(&path)
            .unwrap()
            .contains("kind = \"models\""));
    }

    #[test]
    fn which_requirements_exclude_pre_kernel_compilers() {
        let r = |s: &str| excludes_pre_kernel_compilers(&semver::VersionReq::parse(s).unwrap());
        for ok in [
            ">=0.3",
            ">=0.3.0",
            "^0.3",
            "~0.3.1",
            ">0.2",
            ">=0.2, >=0.3",
            "=0.4.0",
            "1.*",
            ">=1",
        ] {
            assert!(r(ok), "{ok}");
        }
        for bad in [
            ">=0.2",
            ">0.2.5",
            "^0.2",
            "*",
            "<1.0",
            ">=0.1, <0.4",
            "0.2.*",
        ] {
            assert!(!r(bad), "{bad}");
        }
    }

    const WITH_METADATA: &str = r#"name = "stats"
version = "1.0.0"
description = "Common statistical helper functions"
authors = ["A. Person <a@example.org>", "B. Person"]
license = "MIT OR Apache-2.0"
repository = "https://github.com/someone/stats"
credits = ["softmax_stable adapted from somewhere, BSD-3-Clause"]
exports = ["mean_"]
"#;

    #[test]
    fn package_metadata_parses_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(&path, WITH_METADATA).unwrap();
        let m = read_package_manifest(&path).unwrap();
        assert_eq!(
            m.description.as_deref(),
            Some("Common statistical helper functions")
        );
        assert_eq!(m.authors, vec!["A. Person <a@example.org>", "B. Person"]);
        assert_eq!(m.license.as_deref(), Some("MIT OR Apache-2.0"));
        assert_eq!(
            m.repository.as_deref(),
            Some("https://github.com/someone/stats")
        );
        assert_eq!(m.credits.len(), 1);

        write_package_manifest(&path, &m).unwrap();
        assert_eq!(read_package_manifest(&path).unwrap(), m);
    }

    #[test]
    fn a_manifest_without_metadata_writes_none_of_the_keys() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        write_package_manifest(&path, &PackageManifest::new("gps", "0.1.0", vec![])).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        for key in ["description", "authors", "license", "repository", "credits"] {
            assert!(!text.contains(key), "{key} in:\n{text}");
        }
    }

    #[test]
    fn a_malformed_license_never_stops_a_manifest_from_reading() {
        // Consumers read their dependencies' manifests on every build;
        // metadata must not be able to break that. `laplace release` is
        // where the license's shape is checked.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        fs::write(
            &path,
            "name = \"gps\"\nversion = \"0.1.0\"\nlicense = \"MIT/Apache\"\n",
        )
        .unwrap();
        assert_eq!(
            read_package_manifest(&path).unwrap().license.as_deref(),
            Some("MIT/Apache")
        );
    }

    /// Compilers released before these keys existed must keep reading
    /// manifests that use them, which is why using them needs no
    /// `laplace = ">=..."` gate. That holds only while `PackageManifest`
    /// ignores keys it does not know: this test fails if someone adds
    /// `#[serde(deny_unknown_fields)]`.
    #[test]
    fn unknown_keys_are_ignored_so_older_compilers_read_newer_manifests() {
        /// `PackageManifest` as laplace 0.3 had it, before the metadata keys.
        #[derive(Deserialize)]
        #[allow(dead_code)]
        struct PreMetadataManifest {
            name: String,
            version: String,
            #[serde(default)]
            laplace: Option<String>,
            #[serde(default)]
            exports: Vec<String>,
            #[serde(default)]
            dependencies: BTreeMap<String, Dependency>,
        }
        let old: PreMetadataManifest = toml::from_str(WITH_METADATA).unwrap();
        assert_eq!(old.name, "stats");

        // The same rule, forward: today's struct reads a key from a future
        // compiler.
        let future = format!("{WITH_METADATA}some_future_key = {{ anything = 1 }}\n");
        let m: PackageManifest = toml::from_str(&future).unwrap();
        assert_eq!(m.name, "stats");
    }

    #[test]
    fn package_manifest_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laplace.toml");
        let manifest = PackageManifest::new("gps", "0.1.0", vec!["rbf_cov".to_string()]);

        write_package_manifest(&path, &manifest).unwrap();
        assert_eq!(read_package_manifest(&path).unwrap(), manifest);
    }

    #[test]
    fn writing_the_project_manifest_keeps_everything_it_does_not_model() {
        // `laplace add` run inside a library: the package's own keys and
        // the author's comments must survive.
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("laplace.toml");
        fs::write(
            &path,
            "# my library\nname = \"stats\"\nversion = \"1.0.0\"\n\n[dependencies]\n\
             # pinned on purpose\nold = \"^1.0\"\ngone = \"^2\"\n",
        )
        .unwrap();
        let mut manifest = read_project_manifest(&path).unwrap();
        manifest.dependencies.remove("gone");
        manifest.dependencies.insert(
            "dist".into(),
            Dependency::Path(PathDependency {
                path: "../dist".into(),
                subdir: None,
            }),
        );
        write_project_manifest(&path, &manifest).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "# my library\nname = \"stats\"\nversion = \"1.0.0\"\n\n[dependencies]\n\
             # pinned on purpose\nold = \"^1.0\"\ndist = { path = \"../dist\" }\n"
        );
        let package = read_package_manifest(&path).unwrap();
        assert_eq!(package.name, "stats");
        assert_eq!(read_project_manifest(&path).unwrap(), manifest);
    }
}
