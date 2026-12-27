//! Loading a package directory (`laplace.toml` + source files) into the
//! shape codegen wants.
//!
//! A package's sources are its `.stan` files (plain Stan, passed through
//! verbatim) and its `.laplacelib` files (the library dialect: may import
//! other packages, see [`crate::parser::laplacelib`]). Both kinds are read
//! in filename order and concatenated into one body, so a multi-file
//! package behaves exactly like a single-file one -- unchanged from how
//! multi-file `.stan` packages have always worked.

use std::fs;
use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::codegen::InstalledPackage;
use crate::manifest::{self, ManifestError, PackageManifest};
use crate::parser::laplacelib::{self, LaplaceLibError, LAPLACELIB_EXTENSION};
use crate::parser::macros::LocatedMacro;
use crate::parser::origin::{FileOrigin, LineSegment, PackageOrigin};
use crate::parser::signatures::extract_signatures;
use crate::parser::template::LocatedTemplate;
use crate::parser::visibility::{ItemKind, Visibility};

#[derive(Debug, Error)]
pub enum PackageError {
    #[error("failed to read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error(transparent)]
    Manifest(#[from] ManifestError),

    #[error(transparent)]
    LaplaceLib(#[from] LaplaceLibError),

    #[error(
        "{file} has a `functions {{ }}` block, which a package's `.stan` file cannot have\n  \
         help: a package's `.stan` file holds bare function definitions -- delete the \
         `functions {{` line and its closing `}}`, or rename the file to `.laplacelib`, \
         which may keep the wrapper"
    )]
    StanFileHasFunctionsBlock { file: String },

    #[error(
        "package `{package}` lists `{export}` in `exports`, but no file it reads defines it\n  \
         read: {read}{hint}"
    )]
    ExportNotFound {
        package: String,
        export: String,
        read: String,
        hint: String,
    },

    #[error(
        "{kind} `{name}` is defined twice\n  --> {first}\n  --> {second}\n  help: a {kind} \
         cannot be overloaded -- delete one definition or rename it"
    )]
    DuplicateDefinition {
        kind: &'static str,
        name: String,
        first: String,
        second: String,
    },

    #[error(
        "{path} imports `{import}`, but `{package}`'s laplace.toml does not list it under \
         [dependencies] -- a library must declare every package it imports"
    )]
    UndeclaredImport {
        path: PathBuf,
        package: String,
        import: String,
    },

    #[error(
        "`{package}`'s laplace.toml lists `{item}` under `exports`, but `{item}` is defined in a \
         `.laplacelib` file, where visibility comes from the `pub` keyword and `exports` is \
         ignored\n  help: write `pub` in front of `{item}`'s definition and drop it from \
         `exports` (`exports` still applies to a package's plain `.stan` files)"
    )]
    ExportsListsLaplacelibItem { package: String, item: String },

    #[error(
        "`{package}` marks some definitions of the {kind} `{item}` `pub` and others not -- \
         visibility applies to the name, because Stan has one flat function namespace\n  help: \
         mark every definition of `{item}` `pub`, or none of them"
    )]
    InconsistentVisibility {
        package: String,
        item: String,
        kind: &'static str,
    },
}

/// A package's concatenated source body plus everything it imports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageSources {
    /// Every `.stan` file verbatim and every `.laplacelib` file's body
    /// (`library { }` stripped, `functions { }` unwrapped, `pub` markers
    /// removed), concatenated in filename order.
    pub body: String,
    /// Package names imported by this package's `.laplacelib` files,
    /// sorted and deduplicated.
    pub imports: Vec<String>,
    /// How many source files went into `body`.
    pub files: usize,
    /// Which file and line each byte of `body` was written on.
    pub origin: PackageOrigin,
    /// Every item name defined in a `.laplacelib` file, sorted and
    /// deduplicated. These take their visibility from `pub`, never from
    /// the manifest's `exports`.
    pub laplacelib_items: Vec<String>,
    /// The `.laplacelib` item names marked `pub`, sorted and deduplicated.
    pub public_items: Vec<String>,
    /// Every `@template` the package defines, with where it was
    /// written. Kept apart from `public_items`, which is the function
    /// API: nothing calls a template, a `@use` expands it.
    pub templates: Vec<LocatedTemplate>,
    /// Every `@macro` the package defines, with where it was written.
    pub macros: Vec<LocatedMacro>,
    /// Source-looking files laplace does *not* read, relative to the
    /// package directory: `.stanfunctions` files, and `.laplacelib` files
    /// in subfolders (rough edges 38 and 45). Only the files directly in
    /// the package directory with `.stan` or `.laplacelib` are read; these
    /// are reported so their functions do not silently go missing.
    pub unread: Vec<String>,
    /// A `.laplacelib` name with both a `pub` and a non-`pub` definition,
    /// as `(name, item kind)`. Reported as an error by
    /// [`load_with_manifest`], which knows the package's name.
    pub inconsistent: Option<(String, &'static str)>,
}

/// Read and combine every source file in `package_dir`.
pub fn read_package_sources(package_dir: &Path) -> Result<PackageSources, PackageError> {
    read_package_sources_as(package_dir, None)
}

/// [`read_package_sources`], with error messages naming `display_dir`
/// instead of `package_dir` when it is given: the user's own folder for a
/// path dependency, read from its cached copy (rough edge 67).
pub fn read_package_sources_as(
    package_dir: &Path,
    display_dir: Option<&Path>,
) -> Result<PackageSources, PackageError> {
    let mut paths: Vec<PathBuf> = fs::read_dir(package_dir)
        .map_err(|source| PackageError::Io {
            path: package_dir.to_path_buf(),
            source,
        })?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            matches!(
                path.extension().and_then(|ext| ext.to_str()),
                Some("stan") | Some(LAPLACELIB_EXTENSION)
            )
        })
        .collect();
    // Filename order, so a multi-file package concatenates deterministically.
    paths.sort();

    let mut body = String::new();
    let mut imports: Vec<String> = Vec::new();
    let mut origin = PackageOrigin::default();
    let mut laplacelib_items: Vec<String> = Vec::new();
    let mut public_items: Vec<String> = Vec::new();
    // Every `.laplacelib` item's visibility, to catch a name that is
    // `pub` in one definition and not in another.
    let mut seen: Vec<(String, ItemKind, Visibility)> = Vec::new();
    let mut templates: Vec<LocatedTemplate> = Vec::new();
    let mut macros: Vec<LocatedMacro> = Vec::new();

    for path in &paths {
        let text = fs::read_to_string(path).map_err(|source| PackageError::Io {
            path: path.clone(),
            source,
        })?;
        let text = crate::parser::brace_match::without_bom(text);
        // The file name alone: provenance comments and error messages must
        // not leak the machine-specific cache path, or build output would
        // stop being reproducible across machines.
        let file = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let base = body.len();

        if path.extension().and_then(|ext| ext.to_str()) == Some(LAPLACELIB_EXTENSION) {
            let shown = match display_dir {
                Some(dir) => dir.join(&file),
                None => path.clone(),
            };
            let parsed = laplacelib::parse(&shown, &text)?;
            imports.extend(parsed.imports.iter().map(|i| i.name.clone()));
            for item in &parsed.items {
                laplacelib_items.push(item.name.clone());
                if item.visibility.is_public() {
                    public_items.push(item.name.clone());
                }
                seen.push((item.name.clone(), item.kind, item.visibility));
            }
            templates.extend(parsed.located_templates(&file));
            macros.extend(parsed.located_macros(&file));
            for template in &parsed.templates {
                seen.push((
                    template.name.clone(),
                    ItemKind::Template,
                    template.visibility,
                ));
            }
            for definition in &parsed.macros {
                seen.push((
                    definition.name.clone(),
                    ItemKind::Macro,
                    definition.visibility,
                ));
            }
            body.push_str(&parsed.body);
            origin.files.push(FileOrigin {
                file,
                body_range: base..body.len(),
                segments: parsed.segments,
            });
        } else {
            if crate::parser::blocks::find_top_level_blocks(&text)
                .iter()
                .any(|b| b.kind == crate::parser::blocks::BlockKind::Functions)
            {
                return Err(PackageError::StanFileHasFunctionsBlock { file });
            }
            body.push_str(&text);
            origin.files.push(FileOrigin {
                file,
                body_range: base..body.len(),
                segments: vec![LineSegment {
                    range: 0..text.len(),
                    original_line: 1,
                    original_offset: 0,
                }],
            });
        }
        body.push('\n');
    }

    // Rough edges 13 and 20: two definitions of one template or macro
    // name used to leave one of them silently unused.
    let defined = |kind, list: Vec<(&String, &String, usize)>| {
        for (i, (name, file, line)) in list.iter().enumerate() {
            if let Some((_, first_file, first_line)) = list[..i].iter().find(|o| o.0 == *name) {
                return Err(PackageError::DuplicateDefinition {
                    kind,
                    name: name.to_string(),
                    first: format!("{first_file}:{first_line}"),
                    second: format!("{file}:{line}"),
                });
            }
        }
        Ok(())
    };
    defined(
        "template",
        templates
            .iter()
            .map(|t| (&t.def.name, &t.file, t.line))
            .collect(),
    )?;
    defined(
        "macro",
        macros
            .iter()
            .map(|m| (&m.def.name, &m.file, m.line))
            .collect(),
    )?;

    imports.sort();
    imports.dedup();
    laplacelib_items.sort();
    laplacelib_items.dedup();
    public_items.sort();
    public_items.dedup();

    Ok(PackageSources {
        body,
        imports,
        files: paths.len(),
        origin,
        laplacelib_items,
        public_items,
        templates,
        macros,
        unread: unread_sources(package_dir),
        inconsistent: first_inconsistent_visibility(&seen),
    })
}

/// See [`PackageSources::unread`]. Sorted; folders laplace writes or reads
/// for other purposes (`build`, `tests`, `kernels`, `models`) and hidden
/// ones are skipped.
fn unread_sources(package_dir: &Path) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, top: bool, out: &mut Vec<String>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.filter_map(|e| e.ok()) {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                let skipped = name.starts_with('.')
                    || (top && matches!(name.as_str(), "build" | "tests" | "kernels" | "models"));
                if !skipped {
                    walk(root, &path, false, out);
                }
            } else if kind.is_file() {
                let ext = path.extension().and_then(|e| e.to_str());
                let unread =
                    ext == Some("stanfunctions") || (!top && ext == Some(LAPLACELIB_EXTENSION));
                if unread {
                    let rel = path.strip_prefix(root).unwrap_or(&path);
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(package_dir, package_dir, true, &mut out);
    out.sort();
    out
}

/// One line saying which files of a package are not read, for warnings.
pub fn unread_warning(unread: &[String]) -> Option<String> {
    (!unread.is_empty()).then(|| {
        format!(
            "{} {} not read -- laplace reads only the `.stan` and `.laplacelib` files directly \
             in the package folder, so {} functions do not exist for users",
            unread.join(", "),
            if unread.len() == 1 { "is" } else { "are" },
            if unread.len() == 1 { "its" } else { "their" },
        )
    })
}

/// A name with both a `pub` and a non-`pub` definition, if there is one.
/// Reported from [`load_with_manifest`], which knows the package name.
fn first_inconsistent_visibility(
    seen: &[(String, ItemKind, Visibility)],
) -> Option<(String, &'static str)> {
    let mut sorted: Vec<&(String, ItemKind, Visibility)> = seen.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    sorted
        .windows(2)
        .find(|pair| pair[0].0 == pair[1].0 && pair[0].2 != pair[1].2)
        .map(|pair| (pair[0].0.clone(), pair[0].1.describe()))
}

/// Where a kernel package keeps its kernels.
pub const KERNELS_DIR: &str = "kernels";
/// The extension of a Lapis source file (kernels and model functions).
pub const LAPIS_EXTENSION: &str = "lapis";
/// The extension Lapis files had before 0.7 (the language was called
/// "lapkernel"). Still read, with a warning, until 1.0 drops it.
pub const LEGACY_LAPIS_EXTENSION: &str = "lapkernel";

/// Is `ext` (without the dot) a Lapis file's extension, current or legacy?
pub fn is_lapis_extension(ext: &str) -> bool {
    ext == LAPIS_EXTENSION || ext == LEGACY_LAPIS_EXTENSION
}

/// Is `path` named like a Lapis file (`.lapis`, or the legacy `.lapkernel`)?
pub fn is_lapis_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(is_lapis_extension)
}

/// Does `spec` (a command-line argument or a path in a `.lapsampler`) name a
/// Lapis file?
pub fn is_lapis_spec(spec: &str) -> bool {
    is_lapis_path(Path::new(spec))
}

/// `dir/<stem>.lapis`, or `dir/<stem>.lapkernel` when only the legacy file
/// exists. A package written before 0.7 keeps working; new files are
/// `.lapis`.
pub fn lapis_file(dir: &Path, stem: &str) -> PathBuf {
    let current = dir.join(format!("{stem}.{LAPIS_EXTENSION}"));
    let legacy = dir.join(format!("{stem}.{LEGACY_LAPIS_EXTENSION}"));
    if !current.exists() && legacy.exists() {
        legacy
    } else {
        current
    }
}

/// The warning for a file still named `.lapkernel`, or `None`. Callers
/// report it (the library never prints).
pub fn legacy_extension_warning(path: &str) -> Option<String> {
    legacy_extension_message(path).map(|m| format!("{path}: {m}"))
}

/// [`legacy_extension_warning`] without the leading path, for messages that
/// carry their file separately (a checker diagnostic).
pub fn legacy_extension_message(path: &str) -> Option<String> {
    let p = Path::new(path);
    if p.extension().and_then(|e| e.to_str()) != Some(LEGACY_LAPIS_EXTENSION) {
        return None;
    }
    let renamed = p.with_extension(LAPIS_EXTENSION);
    let renamed = renamed.file_name().unwrap_or_default().to_string_lossy();
    Some(format!(
        "the .{LEGACY_LAPIS_EXTENSION} extension is renamed .{LAPIS_EXTENSION} (the language is \
         now called Lapis); laplace 1.0 will no longer read .{LEGACY_LAPIS_EXTENSION} files. \
         help: rename the file to {renamed}"
    ))
}

/// The kernels a kernel package provides: the stems of `kernels/*.lapis`,
/// sorted. Each is used as `package::stem` from a `.lapsampler`.
pub fn kernel_names(package_dir: &Path) -> std::io::Result<Vec<String>> {
    lapis_stems(&package_dir.join(KERNELS_DIR))
}

/// Where a model package keeps its model functions (JAX step 7).
pub const MODELS_DIR: &str = "models";

/// The `.lapis` files of a model package: the stems of
/// `models/*.lapis`, sorted. A file's name is not part of any
/// `package::name`: a target names the function.
pub fn model_files(package_dir: &Path) -> std::io::Result<Vec<String>> {
    lapis_stems(&package_dir.join(MODELS_DIR))
}

fn lapis_stems(dir: &Path) -> std::io::Result<Vec<String>> {
    if !dir.is_dir() {
        return Ok(vec![]);
    }
    let mut names: Vec<String> = fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_lapis_path(p))
        .filter_map(|p| p.file_stem().map(|s| s.to_string_lossy().to_string()))
        .collect();
    names.sort();
    // `mala.lapis` beside a leftover `mala.lapkernel` is one kernel:
    // `lapis_file` reads the `.lapis` one.
    names.dedup();
    Ok(names)
}

/// How many functions in a model package's `models/` files are marked
/// `pub` (S3). Lexical, as the compiler never parses Lapis: a line that
/// starts `pub <return type>`. Enough to refuse a package that would export
/// nothing; laplace-sample checks the files themselves.
pub fn lapis_public_function_count(package_dir: &Path) -> usize {
    const TYPES: [&str; 7] = ["void", "int", "real", "vector", "matrix", "tuple", "array"];
    let Ok(rd) = fs::read_dir(package_dir.join(MODELS_DIR)) else {
        return 0;
    };
    rd.filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_lapis_path(p))
        .filter_map(|p| fs::read_to_string(p).ok())
        .map(|src| {
            src.lines()
                .filter_map(|l| l.trim_start().strip_prefix("pub"))
                .filter(|rest| {
                    rest.starts_with(char::is_whitespace)
                        && TYPES.iter().any(|t| {
                            rest.trim_start().strip_prefix(t).is_some_and(|r| {
                                r.starts_with(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                            })
                        })
                })
                .count()
        })
        .sum()
}

/// A kernel or model package's files still named `.lapkernel`, as paths
/// relative to the package (`kernels/mala.lapkernel`), sorted.
pub fn legacy_lapis_files(package_dir: &Path) -> Vec<String> {
    let mut out = vec![];
    for sub in [KERNELS_DIR, MODELS_DIR] {
        let Ok(rd) = fs::read_dir(package_dir.join(sub)) else {
            continue;
        };
        for p in rd.filter_map(|e| e.ok()).map(|e| e.path()) {
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some(LEGACY_LAPIS_EXTENSION)
            {
                if let Some(n) = p.file_name() {
                    out.push(format!("{sub}/{}", n.to_string_lossy()));
                }
            }
        }
    }
    out.sort();
    out
}

/// The shape a package's `kind` asks for, checked wherever the package
/// manager copies one. Nothing for a function library.
pub fn check_package_kind(package_dir: &Path, m: &PackageManifest) -> Result<(), String> {
    match m.kind {
        manifest::PackageKind::Functions => Ok(()),
        manifest::PackageKind::Kernels => check_kernel_package(package_dir, m),
        manifest::PackageKind::Models => check_model_package(package_dir, m),
    }
}

/// What kernel and model packages share: no function sources and no
/// `exports`.
fn check_lapis_package(package_dir: &Path, m: &PackageManifest, what: &str) -> Result<(), String> {
    let sources = read_package_sources(package_dir).map_err(|e| e.to_string())?;
    if sources.files > 0 {
        return Err(format!(
            "is a {what} package but has function sources (.stan / .laplacelib); keep \
             functions in a separate function library"
        ));
    }
    if !m.exports.is_empty() {
        return Err(format!(
            "is a {what} package but lists `exports`, which only function libraries have"
        ));
    }
    // S2 (0.7): `[dependencies]` are what its `.lapis` files may import.
    // That each is a kernel or model package is checked once the graph is
    // resolved (`ResolveError::LapisPackageDependsOnFunctions`).
    Ok(())
}

/// The shape of a model package (`kind = "models"`): `models/*.lapis`,
/// and nothing a function library or a kernel package would have. That
/// the files hold functions only is checked by `laplace-sample`, which can
/// parse them.
pub fn check_model_package(package_dir: &Path, m: &PackageManifest) -> Result<(), String> {
    let io = |e: std::io::Error| format!("cannot be read: {e}");
    if model_files(package_dir).map_err(io)?.is_empty() {
        return Err(format!(
            "is a model package with no {MODELS_DIR}/*.{LAPIS_EXTENSION} files"
        ));
    }
    if !kernel_names(package_dir).map_err(io)?.is_empty() {
        return Err(format!(
            "is a model package but has {KERNELS_DIR}/*.{LAPIS_EXTENSION} files; kernels \
             belong in a kernel package (`kind = \"kernels\"`)"
        ));
    }
    check_lapis_package(package_dir, m, "model")
}

/// The shape of a kernel package (`kind = "kernels"`), checked wherever the
/// package manager copies one: `kernels/*.lapis` and nothing a function
/// library would have. `Err` is the problem, worded to follow "`<name>`
/// (<dir>) ...". The kernels themselves are checked by `laplace sampler
/// check`, which can parse them; the compiler never does.
pub fn check_kernel_package(package_dir: &Path, m: &PackageManifest) -> Result<(), String> {
    let io = |e: std::io::Error| format!("cannot be read: {e}");
    let names = kernel_names(package_dir).map_err(io)?;
    if names.is_empty() {
        return Err(format!(
            "is a kernel package with no {KERNELS_DIR}/*.{LAPIS_EXTENSION} files"
        ));
    }
    if let Some(bad) = names.iter().find(|n| !manifest::is_valid_package_name(n)) {
        return Err(format!(
            "has a kernel file named `{bad}.{LAPIS_EXTENSION}`; kernel names are used as \
             `{}::<name>`, so they follow the package-name rule: {}",
            m.name,
            manifest::PACKAGE_NAME_RULE
        ));
    }
    check_lapis_package(package_dir, m, "kernel")
}

/// Load `package_dir` into an [`InstalledPackage`] ready for codegen.
///
/// Cross-checks the package's `.laplacelib` `library { }` imports against
/// its manifest `[dependencies]`: importing something the manifest never
/// declares would leave the resolver with no version range to work from, so
/// it is rejected here rather than failing mysteriously later.
pub fn load(package_dir: &Path, name: &str) -> Result<InstalledPackage, PackageError> {
    load_as(package_dir, None, name)
}

/// [`load`], with error messages naming `display_dir` instead of
/// `package_dir` when it is given (see [`read_package_sources_as`]).
pub fn load_as(
    package_dir: &Path,
    display_dir: Option<&Path>,
    name: &str,
) -> Result<InstalledPackage, PackageError> {
    let manifest_path = package_dir.join("laplace.toml");
    let pkg_manifest =
        manifest::read_package_manifest(&manifest_path).map_err(|e| match display_dir {
            Some(dir) => e.shown_at(&dir.join("laplace.toml")),
            None => e,
        })?;
    load_with_manifest_as(package_dir, display_dir, name, &pkg_manifest)
}

pub fn load_with_manifest(
    package_dir: &Path,
    name: &str,
    pkg_manifest: &PackageManifest,
) -> Result<InstalledPackage, PackageError> {
    load_with_manifest_as(package_dir, None, name, pkg_manifest)
}

fn load_with_manifest_as(
    package_dir: &Path,
    display_dir: Option<&Path>,
    name: &str,
    pkg_manifest: &PackageManifest,
) -> Result<InstalledPackage, PackageError> {
    let mut sources = read_package_sources_as(package_dir, display_dir)?;
    sources.origin.display_dir = display_dir.map(|d| d.display().to_string());

    for import in &sources.imports {
        if !pkg_manifest.dependencies.contains_key(import) {
            return Err(PackageError::UndeclaredImport {
                path: display_dir.unwrap_or(package_dir).to_path_buf(),
                package: name.to_string(),
                import: import.clone(),
            });
        }
    }

    let exported = public_names(name, &sources, pkg_manifest)?;
    let signatures = extract_signatures(&sources.body);
    if let Some(export) = pkg_manifest
        .exports
        .iter()
        .find(|e| !signatures.iter().any(|s| &s.name == *e))
    {
        let read: Vec<&str> = sources
            .origin
            .files
            .iter()
            .map(|f| f.file.as_str())
            .collect();
        return Err(PackageError::ExportNotFound {
            package: name.to_string(),
            export: export.clone(),
            read: if read.is_empty() {
                "no source files".to_string()
            } else {
                read.join(", ")
            },
            hint: unread_warning(&sources.unread)
                .map(|w| format!("\n  note: {w}"))
                .unwrap_or_default(),
        });
    }
    Ok(InstalledPackage {
        name: name.to_string(),
        version: pkg_manifest.version.clone(),
        source: sources.body,
        signatures,
        exported,
        dependencies: sources.imports,
        origin: sources.origin,
        templates: sources.templates,
        macros: sources.macros,
    })
}

/// A package's public API: the names a consumer may write as
/// `pkg::name`.
///
/// There are two dialects and one rule each, by design:
///
/// - a `.laplacelib` item is public exactly when it is marked `pub`
/// - a plain `.stan` file's function is public exactly when the manifest's
///   `exports` lists it, which is how every package worked before `pub`
///   existed and is why those packages keep compiling unchanged
///
/// Listing a `.laplacelib` item in `exports` is therefore a contradiction,
/// not a second way to say `pub`: it is rejected rather than honoured,
/// because honouring it would leave two places to look for one answer and
/// silently ignoring it would un-export the item without saying so.
fn public_names(
    package: &str,
    sources: &PackageSources,
    pkg_manifest: &PackageManifest,
) -> Result<Vec<String>, PackageError> {
    if let Some((item, kind)) = &sources.inconsistent {
        return Err(PackageError::InconsistentVisibility {
            package: package.to_string(),
            item: item.clone(),
            kind,
        });
    }

    let mut public = sources.public_items.clone();
    for export in &pkg_manifest.exports {
        if sources.laplacelib_items.contains(export) {
            return Err(PackageError::ExportsListsLaplacelibItem {
                package: package.to_string(),
                item: export.clone(),
            });
        }
        public.push(export.clone());
    }
    public.sort();
    public.dedup();
    Ok(public)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, name: &str, contents: &str) {
        fs::write(dir.join(name), contents).unwrap();
    }

    fn manifest_toml(body: &str) -> String {
        body.to_string()
    }

    // ---- 0.7: `.lapkernel` renamed `.lapis` ----

    #[test]
    fn both_extensions_name_a_lapis_file_until_1_0() {
        assert!(is_lapis_spec("./k/mala.lapis"));
        assert!(is_lapis_spec("./k/mala.lapkernel"));
        assert!(!is_lapis_spec("./k/mala.lapsampler"));
        assert!(!is_lapis_spec("model.laplace"));
        assert_eq!(legacy_extension_warning("a/mala.lapis"), None);
        let w = legacy_extension_warning("a/mala.lapkernel").unwrap();
        assert!(
            w.starts_with("a/mala.lapkernel: the .lapkernel extension is renamed .lapis"),
            "{w}"
        );
        assert!(w.ends_with("help: rename the file to mala.lapis"), "{w}");
    }

    #[test]
    fn a_package_written_before_0_7_still_finds_its_kernels() {
        let tmp = tempfile::tempdir().unwrap();
        let kernels = tmp.path().join(KERNELS_DIR);
        fs::create_dir_all(&kernels).unwrap();
        write(&kernels, "old.lapkernel", "kernel old { }\n");
        write(&kernels, "new.lapis", "kernel new { }\n");
        // Both, renamed half way: one kernel, read from the `.lapis` file.
        write(&kernels, "both.lapis", "kernel both { }\n");
        write(&kernels, "both.lapkernel", "kernel both { }\n");
        assert_eq!(kernel_names(tmp.path()).unwrap(), ["both", "new", "old"]);
        assert_eq!(lapis_file(&kernels, "old"), kernels.join("old.lapkernel"));
        assert_eq!(lapis_file(&kernels, "both"), kernels.join("both.lapis"));
        assert_eq!(
            lapis_file(&kernels, "missing"),
            kernels.join("missing.lapis")
        );
        assert_eq!(
            legacy_lapis_files(tmp.path()),
            ["kernels/both.lapkernel", "kernels/old.lapkernel"]
        );
    }

    #[test]
    fn a_stan_file_wrapped_in_functions_is_an_error_that_says_so() {
        // Rough edge 38: it used to be "declares export `twice`, but no
        // such function was found".
        let tmp = tempfile::tempdir().unwrap();
        write(
            tmp.path(),
            "h.stan",
            "functions {\n  real twice(real x) { return 2 * x; }\n}\n",
        );
        let err = read_package_sources(tmp.path()).unwrap_err().to_string();
        assert!(err.contains("h.stan has a `functions { }` block"), "{err}");
    }

    #[test]
    fn files_that_are_not_read_are_listed_and_named_by_a_missing_export() {
        // Rough edges 38 and 45.
        let tmp = tempfile::tempdir().unwrap();
        write(
            tmp.path(),
            "h.stanfunctions",
            "real twice(real x) { return 2 * x; }\n",
        );
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        write(
            tmp.path(),
            "src/two.laplacelib",
            "pub real thrice(real x) { return 3 * x; }\n",
        );
        fs::create_dir_all(tmp.path().join("tests")).unwrap();
        write(tmp.path(), "tests/a.laplacelib", "");
        write(tmp.path(), "one.stan", "real once(real x) { return x; }\n");
        let sources = read_package_sources(tmp.path()).unwrap();
        assert_eq!(
            sources.unread,
            vec!["h.stanfunctions", "src/two.laplacelib"]
        );

        let manifest: PackageManifest =
            toml::from_str("name = \"h\"\nversion = \"0.1.0\"\nexports = [\"twice\"]\n").unwrap();
        let err = load_with_manifest(tmp.path(), "h", &manifest)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("lists `twice` in `exports`, but no file it reads defines it"),
            "{err}"
        );
        assert!(err.contains("read: one.stan"), "{err}");
        assert!(
            err.contains("h.stanfunctions, src/two.laplacelib are not read"),
            "{err}"
        );
    }

    #[test]
    fn a_template_or_macro_defined_twice_is_an_error_naming_both_lines() {
        // Rough edges 13 and 20: the first definition used to win silently.
        let tmp = tempfile::tempdir().unwrap();
        write(
            tmp.path(),
            "a.laplacelib",
            "pub @template tt($a: ident) {\n  parameters { real $a; }\n}\n",
        );
        write(
            tmp.path(),
            "b.laplacelib",
            "pub @template tt($a: ident) {\n  parameters { real<lower=0> $a; }\n}\n",
        );
        let err = read_package_sources(tmp.path()).unwrap_err().to_string();
        assert!(err.contains("template `tt` is defined twice"), "{err}");
        assert!(
            err.contains("a.laplacelib:1") && err.contains("b.laplacelib:1"),
            "{err}"
        );

        let tmp = tempfile::tempdir().unwrap();
        let mac = "pub @macro mm($p: ident) : stmt in model {\n  $p ~ normal(0, 1);\n}\n";
        write(tmp.path(), "a.laplacelib", &format!("{mac}\n{mac}"));
        let err = read_package_sources(tmp.path()).unwrap_err().to_string();
        assert!(err.contains("macro `mm` is defined twice"), "{err}");
        assert!(
            err.contains("a.laplacelib:1") && err.contains("a.laplacelib:5"),
            "{err}"
        );
    }

    #[test]
    fn plain_stan_files_are_concatenated_verbatim_in_filename_order() {
        let tmp = tempfile::tempdir().unwrap();
        write(tmp.path(), "b.stan", "real b() { return 2; }\n");
        write(tmp.path(), "a.stan", "real a() { return 1; }\n");

        let sources = read_package_sources(tmp.path()).unwrap();
        assert_eq!(
            sources.body,
            "real a() { return 1; }\n\nreal b() { return 2; }\n\n"
        );
        assert!(sources.imports.is_empty());
    }

    #[test]
    fn laplacelib_files_contribute_their_body_and_their_imports() {
        let tmp = tempfile::tempdir().unwrap();
        write(
            tmp.path(),
            "regression.laplacelib",
            "library {\n  import stats\n}\n\nreal fit() {\n  return stats::mean_();\n}\n",
        );

        let sources = read_package_sources(tmp.path()).unwrap();
        assert_eq!(sources.imports, vec!["stats"]);
        assert!(!sources.body.contains("library"));
        assert!(sources.body.contains("stats::mean_()"));
    }

    #[test]
    fn a_package_can_mix_stan_and_laplacelib_files() {
        let tmp = tempfile::tempdir().unwrap();
        write(tmp.path(), "helpers.stan", "real helper() { return 0; }\n");
        write(
            tmp.path(),
            "main.laplacelib",
            "library {\n  import stats\n}\nreal fit() { return helper(); }\n",
        );

        let sources = read_package_sources(tmp.path()).unwrap();
        assert!(sources.body.contains("real helper()"));
        assert!(sources.body.contains("real fit()"));
        assert_eq!(sources.imports, vec!["stats"]);
    }

    #[test]
    fn non_source_files_are_ignored() {
        let tmp = tempfile::tempdir().unwrap();
        write(tmp.path(), "a.stan", "real a() { return 1; }\n");
        write(tmp.path(), "README.md", "# hi\n");
        write(tmp.path(), "docs.json", "{}\n");

        let sources = read_package_sources(tmp.path()).unwrap();
        assert_eq!(sources.body, "real a() { return 1; }\n\n");
    }

    #[test]
    fn load_fills_in_version_exports_and_dependencies() {
        let tmp = tempfile::tempdir().unwrap();
        write(
            tmp.path(),
            "laplace.toml",
            &manifest_toml(concat!(
                "name = \"regression\"\n",
                "version = \"1.2.0\"\n",
                "[dependencies]\n",
                "stats = \"^1.0\"\n",
            )),
        );
        write(
            tmp.path(),
            "regression.laplacelib",
            "library {\n  import stats\n}\npub real fit() { return stats::mean_(); }\n",
        );

        let pkg = load(tmp.path(), "regression").unwrap();
        assert_eq!(pkg.version, "1.2.0");
        assert_eq!(pkg.exported, vec!["fit"]);
        assert_eq!(pkg.dependencies, vec!["stats"]);
        assert_eq!(pkg.signatures.len(), 1);
        assert_eq!(pkg.signatures[0].name, "fit");
    }

    #[test]
    fn importing_something_the_manifest_never_declares_is_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        write(
            tmp.path(),
            "laplace.toml",
            "name = \"regression\"\nversion = \"1.0.0\"\nexports = [\"fit\"]\n",
        );
        write(
            tmp.path(),
            "regression.laplacelib",
            "library {\n  import stats\n}\nreal fit() { return stats::mean_(); }\n",
        );

        let err = load(tmp.path(), "regression").unwrap_err();
        assert!(
            matches!(err, PackageError::UndeclaredImport { .. }),
            "{err:?}"
        );
        let rendered = err.to_string();
        assert!(rendered.contains("stats"), "{rendered}");
        assert!(rendered.contains("[dependencies]"), "{rendered}");
    }

    #[test]
    fn a_model_block_in_a_laplacelib_is_rejected_at_load_time() {
        let tmp = tempfile::tempdir().unwrap();
        write(
            tmp.path(),
            "laplace.toml",
            "name = \"bad\"\nversion = \"1.0.0\"\nexports = []\n",
        );
        write(
            tmp.path(),
            "bad.laplacelib",
            "model {\n  y ~ normal(0, 1);\n}\n",
        );

        let err = load(tmp.path(), "bad").unwrap_err();
        assert!(matches!(err, PackageError::LaplaceLib(_)), "{err:?}");
        assert!(err.to_string().contains("model"));
    }

    fn kernel_manifest() -> PackageManifest {
        PackageManifest {
            kind: manifest::PackageKind::Kernels,
            laplace: Some(">=0.3".into()),
            ..PackageManifest::new("langevin", "0.1.0", vec![])
        }
    }

    #[test]
    fn a_kernel_package_holds_kernels_and_nothing_else() {
        let tmp = tempfile::tempdir().unwrap();
        let m = kernel_manifest();
        let err = check_kernel_package(tmp.path(), &m).unwrap_err();
        assert!(err.contains("no kernels/*.lapis"), "{err}");

        fs::create_dir(tmp.path().join("kernels")).unwrap();
        write(
            &tmp.path().join("kernels"),
            "mala.lapis",
            "kernel mala { step { move(q); } }\n",
        );
        write(
            &tmp.path().join("kernels"),
            "pmala.lapis",
            "kernel pmala { step { move(q); } }\n",
        );
        write(&tmp.path().join("kernels"), "notes.txt", "not a kernel\n");
        assert_eq!(kernel_names(tmp.path()).unwrap(), vec!["mala", "pmala"]);
        assert_eq!(check_kernel_package(tmp.path(), &m), Ok(()));

        let mut with_exports = m.clone();
        with_exports.exports = vec!["mala".into()];
        assert!(check_kernel_package(tmp.path(), &with_exports)
            .unwrap_err()
            .contains("exports"));
        let mut with_deps = m.clone();
        with_deps
            .dependencies
            .insert("x".into(), manifest::Dependency::Range("^1".into()));
        // S2 (0.7): a kernel package may import kernel and model packages.
        assert_eq!(check_kernel_package(tmp.path(), &with_deps), Ok(()));

        write(
            &tmp.path().join("kernels"),
            "my-kernel.lapis",
            "kernel k { step { move(q); } }\n",
        );
        assert!(check_kernel_package(tmp.path(), &m)
            .unwrap_err()
            .contains("my-kernel.lapis"));
        fs::remove_file(tmp.path().join("kernels/my-kernel.lapis")).unwrap();

        write(tmp.path(), "helpers.stan", "real f() { return 1; }\n");
        assert!(check_kernel_package(tmp.path(), &m)
            .unwrap_err()
            .contains("function sources"));
    }

    #[test]
    fn reading_sources_is_deterministic() {
        let tmp = tempfile::tempdir().unwrap();
        for name in ["c.stan", "a.stan", "b.laplacelib"] {
            write(tmp.path(), name, "real f() { return 1; }\n");
        }
        assert_eq!(
            read_package_sources(tmp.path()).unwrap(),
            read_package_sources(tmp.path()).unwrap()
        );
    }
}
