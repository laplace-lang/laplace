//! Doc comment -> `docs.json` extraction, and `laplace doc <pkg>::<func>`
//! lookup/render.
//!
//! `docs.json` is written into a package's installed directory
//! (`cache_root/<name>/<version>/docs.json`) whenever that package lands in
//! the cache -- see `resolve::install_one`, which calls `write_sidecar`
//! after every copy, so `add`/`update`/`install` all keep it current.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::parser::signatures::{extract_signatures, Doc, FunctionSig};
use crate::resolve::lockfile::{self, LockfileError};

/// The full `docs.json` sidecar for one installed package version: every
/// top-level function Task 2 could extract, sorted by name for determinism.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackageDocs {
    pub package: String,
    pub version: String,
    /// Which doc extractor wrote this file ([`DOCS_FORMAT`]). A sidecar
    /// from an older extractor is rebuilt from source on lookup, so a fix to
    /// doc parsing reaches already-installed packages without a reinstall.
    /// Absent in files written before it existed, which read as 0.
    #[serde(default)]
    pub format: u32,
    pub functions: Vec<FunctionSig>,
    /// Names defined in a `.laplacelib` file without `pub`: private to
    /// the package, so `laplace doc` does not show them. Only
    /// `.laplacelib` items appear here -- a plain `.stan` package has no
    /// `pub` keyword, so its functions are all documented as before.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub private: Vec<String>,
    /// The public templates and macros, sorted by name (rough edges 23
    /// and 29: `laplace doc` used to know only functions).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<ItemDoc>,
}

/// A template or macro, as `laplace doc` shows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemDoc {
    pub name: String,
    /// `template` or `macro`.
    pub kind: String,
    /// The header without the name's package: `ncp($name: ident, $N:
    /// expr)`, or for a macro `shared(each $xs: ident, $d: expr) : stmt
    /// in model`.
    pub header: String,
    pub doc: Option<Doc>,
}

impl ItemDoc {
    /// How a model writes it: `@use stats::ncp(...)`.
    pub fn usage(&self, package: &str) -> String {
        let directive = if self.kind == "template" {
            "@use"
        } else {
            "@expand"
        };
        format!("{directive} {package}::{}", self.header)
    }
}

/// What `laplace doc <pkg>::<name>` found.
#[derive(Debug, Clone)]
pub enum Found {
    Functions(Vec<FunctionSig>),
    Item(ItemDoc),
}

/// Bump whenever doc extraction changes what it produces for the same
/// source. 1: a plain comment glued above `// @laplace` no longer hides the
/// doc block. 2: `private` records which `.laplacelib` items are not
/// `pub`, so a sidecar written before `pub` existed is rebuilt rather
/// than trusted to know what is public. 3: `items` holds the templates
/// and macros, and doc tags match whole words.
pub const DOCS_FORMAT: u32 = 3;

#[derive(Debug, Error)]
pub enum DocsError {
    #[error("failed to access {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("failed to serialize docs for {path}: {source}")]
    Serialize {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error(transparent)]
    Lockfile(#[from] LockfileError),

    #[error("`{package}` is not a dependency of this project (not found in laplace.lock)")]
    PackageNotInLockfile { package: String },

    #[error("`{package}` is locked but not installed at {path} -- run `laplace install`?")]
    PackageNotInstalled { package: String, path: PathBuf },

    #[error("package `{package}` has no function named `{func}`")]
    FunctionNotFound { package: String, func: String },

    #[error(
        "`{package}::{func}` is private to package `{package}`: the installed \
         `{package}@{version}` defines `{func}` without `pub`\n  help: only items marked `pub` \
         are part of `{package}`'s documented API. If you expected it to be public, the \
         installed copy may be older than you think -- laplace.lock pins {version} from \
         `{pkg_source}`; check that this version/tag contains the `pub`, then run \
         `laplace update {package}` (which also refreshes a cache whose source changed \
         without a version bump)"
    )]
    ItemIsPrivate {
        package: String,
        func: String,
        version: String,
        pkg_source: String,
    },

    #[error(transparent)]
    Package(Box<crate::package::PackageError>),

    #[error(transparent)]
    Manifest(#[from] crate::manifest::ManifestError),

    #[error(transparent)]
    Resolve(Box<crate::resolve::ResolveError>),
}

/// Extract every function signature from `package_dir`'s `.stan` file(s)
/// and write them to `package_dir/docs.json`. Called after a package is
/// copied into the cache, so `laplace doc` never has to re-parse Stan
/// source at lookup time.
pub fn write_sidecar(
    package_dir: &Path,
    name: &str,
    version: &str,
) -> Result<PackageDocs, DocsError> {
    write_sidecar_as(package_dir, None, name, version)
}

/// [`write_sidecar`], with error messages naming `display_dir` (the
/// user's own folder of a path dependency) instead of the cache copy
/// (rough edge 67).
pub fn write_sidecar_as(
    package_dir: &Path,
    display_dir: Option<&Path>,
    name: &str,
    version: &str,
) -> Result<PackageDocs, DocsError> {
    let docs = extract_docs_as(package_dir, display_dir, name, version)?;
    write_docs_json(&package_dir.join("docs.json"), &docs)?;
    Ok(docs)
}

/// What [`write_sidecar`] writes, without writing it: used on a package's
/// own folder, where a new file would change its checksum.
fn extract_docs(package_dir: &Path, name: &str, version: &str) -> Result<PackageDocs, DocsError> {
    extract_docs_as(package_dir, None, name, version)
}

fn extract_docs_as(
    package_dir: &Path,
    display_dir: Option<&Path>,
    name: &str,
    version: &str,
) -> Result<PackageDocs, DocsError> {
    let sources = crate::package::read_package_sources_as(package_dir, display_dir)
        .map_err(|source| DocsError::Package(Box::new(source)))?;

    let mut functions = extract_signatures(&sources.body);
    functions.sort_by(|a, b| a.name.cmp(&b.name));

    let private: Vec<String> = sources
        .laplacelib_items
        .iter()
        .filter(|name| !sources.public_items.contains(name))
        .cloned()
        .collect();

    let mut items: Vec<ItemDoc> = sources
        .templates
        .iter()
        .filter(|t| t.def.visibility == crate::parser::visibility::Visibility::Public)
        .map(|t| ItemDoc {
            name: t.def.name.clone(),
            kind: "template".to_string(),
            header: format!("{};", t.def.signature()),
            doc: t.def.doc.clone(),
        })
        .chain(
            sources
                .macros
                .iter()
                .filter(|m| m.def.visibility == crate::parser::visibility::Visibility::Public)
                .map(|m| ItemDoc {
                    name: m.def.name.clone(),
                    kind: "macro".to_string(),
                    header: m.def.signature().trim_matches('`').to_string(),
                    doc: m.def.doc.clone(),
                }),
        )
        .collect();
    items.sort_by(|a, b| a.name.cmp(&b.name));

    let docs = PackageDocs {
        package: name.to_string(),
        version: version.to_string(),
        format: DOCS_FORMAT,
        functions,
        private,
        items,
    };
    Ok(docs)
}

fn write_docs_json(path: &Path, docs: &PackageDocs) -> Result<(), DocsError> {
    let text = serde_json::to_string_pretty(docs).map_err(|source| DocsError::Serialize {
        path: path.to_path_buf(),
        source,
    })?;
    fs::write(path, text).map_err(|source| DocsError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn read_docs_json(path: &Path) -> Result<PackageDocs, DocsError> {
    let text = fs::read_to_string(path).map_err(|source| DocsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&text).map_err(|source| DocsError::Parse {
        path: path.to_path_buf(),
        source,
    })
}

/// `laplace doc <pkg>::<func>`: resolve `pkg`'s installed version via the
/// project's lockfile, load its `docs.json`, and find every overload of
/// `func`, in source order. Never empty on success.
pub fn lookup(
    lockfile_path: &Path,
    cache_root: &Path,
    package: &str,
    func: &str,
) -> Result<Vec<FunctionSig>, DocsError> {
    let installed = installed_docs(lockfile_path, cache_root, package)?;
    let (locked, docs) = (installed.locked, installed.docs);
    if docs.private.iter().any(|name| name == func) {
        return Err(DocsError::ItemIsPrivate {
            package: package.to_string(),
            func: func.to_string(),
            version: locked.version.clone(),
            pkg_source: locked.source.clone(),
        });
    }
    let overloads: Vec<FunctionSig> = docs
        .functions
        .into_iter()
        .filter(|f| f.name == func)
        .collect();
    if overloads.is_empty() {
        return Err(DocsError::FunctionNotFound {
            package: package.to_string(),
            func: func.to_string(),
        });
    }
    Ok(overloads)
}

/// `laplace doc <pkg>::<name>`: a function's overloads, or else a public
/// template or macro of that name.
pub fn lookup_any(
    lockfile_path: &Path,
    cache_root: &Path,
    package: &str,
    name: &str,
) -> Result<Found, DocsError> {
    match lookup(lockfile_path, cache_root, package, name) {
        Ok(overloads) => Ok(Found::Functions(overloads)),
        Err(DocsError::FunctionNotFound { .. }) => {
            let installed = installed_docs(lockfile_path, cache_root, package)?;
            installed
                .docs
                .items
                .into_iter()
                .find(|i| i.name == name)
                .map(Found::Item)
                .ok_or(DocsError::FunctionNotFound {
                    package: package.to_string(),
                    func: name.to_string(),
                })
        }
        Err(e) => Err(e),
    }
}

/// A template or macro as terminal text.
pub fn render_item(package: &str, item: &ItemDoc) -> String {
    let what = if item.kind == "template" {
        "template: write it at the top level of a model, outside every block"
    } else {
        "statement macro: write it on its own line inside one of those blocks"
    };
    format!(
        "{}\n({what})\n{}",
        item.usage(package),
        doc_body(item.doc.as_ref(), &item.kind)
    )
}

/// A template or macro as a standalone HTML page.
pub fn render_html_item(package: &str, item: &ItemDoc) -> String {
    let usage = item.usage(package);
    let body = format!(
        "<h1>{}</h1>\n<p>{}</p>\n{}",
        html_escape(&usage),
        html_escape(&item.kind),
        html_doc_body(item.doc.as_ref(), &item.kind)
    );
    wrap_html(&format!("{package}::{}", item.name), &body)
}

/// An installed package as `laplace doc` sees it: its lock entry, its
/// manifest and its (current-format) sidecar.
struct InstalledDocs {
    locked: lockfile::LockedPackage,
    manifest: Option<crate::manifest::PackageManifest>,
    docs: PackageDocs,
}

fn installed_docs(
    lockfile_path: &Path,
    cache_root: &Path,
    package: &str,
) -> Result<InstalledDocs, DocsError> {
    let lock = match lockfile::read_lockfile(lockfile_path) {
        Ok(lock) => Some(lock),
        Err(e) => match own_package_docs(lockfile_path, package)? {
            Some(docs) => return Ok(docs),
            None => return Err(e.into()),
        },
    };
    let Some(locked) = lock
        .iter()
        .flat_map(|l| l.packages.iter())
        .find(|p| p.name == package)
    else {
        if let Some(docs) = own_package_docs(lockfile_path, package)? {
            return Ok(docs);
        }
        return Err(DocsError::PackageNotInLockfile {
            package: package.to_string(),
        });
    };

    // A path dependency is re-synced from its directory first, so the docs
    // shown are the ones in the source being edited.
    let (package_dir, _) = crate::resolve::installed_package_dir(lockfile_path, cache_root, locked)
        .map_err(|e| DocsError::Resolve(Box::new(e)))?;
    let docs_path = package_dir.join("docs.json");
    if !docs_path.is_file() {
        return Err(DocsError::PackageNotInstalled {
            package: package.to_string(),
            path: package_dir,
        });
    }

    let manifest_path = package_dir.join("laplace.toml");
    let manifest = if manifest_path.is_file() {
        Some(crate::manifest::read_package_manifest(&manifest_path)?)
    } else {
        None
    };

    let mut docs = read_docs_json(&docs_path)?;
    if docs.format < DOCS_FORMAT {
        docs = write_sidecar(&package_dir, &locked.name, &locked.version)?;
    }
    Ok(InstalledDocs {
        locked: locked.clone(),
        manifest,
        docs,
    })
}

/// Rough edge 47: `laplace doc curves` run in the folder of `curves`
/// itself, where its author would try it. The package is read from its
/// own sources, and nothing is written there.
fn own_package_docs(
    lockfile_path: &Path,
    package: &str,
) -> Result<Option<InstalledDocs>, DocsError> {
    let dir = lockfile_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let manifest_path = dir.join("laplace.toml");
    let Ok(manifest) = crate::manifest::read_package_manifest(&manifest_path) else {
        return Ok(None);
    };
    if manifest.name != package {
        return Ok(None);
    }
    let docs = extract_docs(dir, &manifest.name, &manifest.version)?;
    Ok(Some(InstalledDocs {
        locked: lockfile::LockedPackage {
            name: manifest.name.clone(),
            version: manifest.version.clone(),
            checksum: String::new(),
            source: format!("path+{}", dir.display()),
            fetch: None,
            dependencies: Vec::new(),
            kind: manifest.kind,
        },
        manifest: Some(manifest),
        docs,
    }))
}

/// `laplace doc <pkg>`: what the package is, who wrote it, under what
/// license, and its public functions with their one-line briefs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageOverview {
    pub name: String,
    pub version: String,
    pub description: Option<String>,
    pub authors: Vec<String>,
    pub license: Option<String>,
    pub repository: Option<String>,
    pub credits: Vec<String>,
    /// Public functions, one entry per name (overloads collapsed), sorted,
    /// with the first brief any overload documents.
    pub functions: Vec<(String, Option<String>)>,
    /// The heading over `functions`: `functions`; `laplace-sample` fills
    /// in a kernel package's `kernels` or a model package's
    /// `model functions`.
    pub section: &'static str,
    /// Public templates and macros: `(kind, name, brief)`, sorted by name.
    pub items: Vec<(String, String, Option<String>)>,
}

pub fn package_overview(
    lockfile_path: &Path,
    cache_root: &Path,
    package: &str,
) -> Result<PackageOverview, DocsError> {
    let installed = installed_docs(lockfile_path, cache_root, package)?;
    let manifest = installed.manifest.unwrap_or_else(|| {
        crate::manifest::PackageManifest::new(
            installed.locked.name.clone(),
            installed.locked.version.clone(),
            Vec::new(),
        )
    });

    let mut functions: Vec<(String, Option<String>)> = Vec::new();
    for sig in &installed.docs.functions {
        if installed.docs.private.contains(&sig.name) {
            continue;
        }
        let brief = sig.doc.as_ref().and_then(|d| d.brief.clone());
        match functions.iter_mut().find(|(name, _)| *name == sig.name) {
            Some((_, existing)) => {
                if existing.is_none() {
                    *existing = brief;
                }
            }
            None => functions.push((sig.name.clone(), brief)),
        }
    }
    functions.sort_by(|a, b| a.0.cmp(&b.0));

    Ok(PackageOverview {
        name: installed.locked.name,
        version: installed.locked.version,
        description: manifest.description.filter(|d| !d.trim().is_empty()),
        authors: manifest.authors,
        license: manifest.license,
        repository: manifest.repository,
        credits: manifest.credits,
        functions,
        section: "functions",
        items: installed
            .docs
            .items
            .iter()
            .map(|i| {
                (
                    i.kind.clone(),
                    i.name.clone(),
                    i.doc.as_ref().and_then(|d| d.brief.clone()),
                )
            })
            .collect(),
    })
}

/// The overview as terminal text.
pub fn render_overview(o: &PackageOverview) -> String {
    const NOT_DECLARED: &str = "(not declared)";
    let mut out = format!("{} {}\n", o.name, o.version);
    if let Some(description) = &o.description {
        out.push_str(&format!("{description}\n"));
    }
    out.push('\n');
    let field = |out: &mut String, label: &str, value: &str| {
        out.push_str(&format!("{label:<11} {value}\n"));
    };
    field(
        &mut out,
        "license",
        o.license.as_deref().unwrap_or(NOT_DECLARED),
    );
    let authors = o.authors.join(", ");
    field(
        &mut out,
        "authors",
        if authors.trim().is_empty() {
            NOT_DECLARED
        } else {
            &authors
        },
    );
    if let Some(repository) = &o.repository {
        field(&mut out, "repository", repository);
    }
    for (i, credit) in o.credits.iter().enumerate() {
        field(&mut out, if i == 0 { "credits" } else { "" }, credit);
    }

    out.push_str(&format!("\n{}\n", o.section));
    if o.functions.is_empty() {
        out.push_str("  (none)\n");
    }
    let width = o
        .functions
        .iter()
        .map(|(name, _)| o.name.len() + 2 + name.len())
        .max()
        .unwrap_or(0);
    for (name, brief) in &o.functions {
        let qualified = format!("{}::{name}", o.name);
        match brief {
            Some(brief) => out.push_str(&format!("  {qualified:<width$}  {brief}\n")),
            None => out.push_str(&format!("  {qualified}\n")),
        }
    }
    for (kind, heading) in [("template", "templates"), ("macro", "macros")] {
        let items: Vec<_> = o.items.iter().filter(|i| i.0 == kind).collect();
        if items.is_empty() {
            continue;
        }
        out.push_str(&format!("\n{heading}\n"));
        let width = items
            .iter()
            .map(|(_, name, _)| o.name.len() + 2 + name.len())
            .max()
            .unwrap_or(0);
        for (_, name, brief) in items {
            let qualified = format!("{}::{name}", o.name);
            match brief {
                Some(brief) => out.push_str(&format!("  {qualified:<width$}  {brief}\n")),
                None => out.push_str(&format!("  {qualified}\n")),
            }
        }
    }
    out
}

/// The overview as a standalone HTML file, like `laplace doc --html` for a
/// function.
pub fn render_html_overview(o: &PackageOverview) -> String {
    let mut body = format!(
        "<h1>{} {}</h1>\n",
        html_escape(&o.name),
        html_escape(&o.version)
    );
    if let Some(description) = &o.description {
        body.push_str(&format!("<p>{}</p>\n", html_escape(description)));
    }
    body.push_str("<dl>\n");
    let mut field = |label: &str, value: String| {
        body.push_str(&format!("<dt>{label}</dt><dd>{value}</dd>\n"));
    };
    field(
        "License",
        html_escape(o.license.as_deref().unwrap_or("not declared")),
    );
    field(
        "Authors",
        if o.authors.is_empty() {
            "not declared".to_string()
        } else {
            html_escape(&o.authors.join(", "))
        },
    );
    if let Some(repository) = &o.repository {
        let url = html_escape(repository);
        let link = if repository.starts_with("https://") || repository.starts_with("http://") {
            format!("<a href=\"{url}\">{url}</a>")
        } else {
            url
        };
        field("Repository", link);
    }
    for credit in &o.credits {
        field("Credits", html_escape(credit));
    }
    body.push_str("</dl>\n<h2>Functions</h2>\n<ul>\n");
    for (name, brief) in &o.functions {
        body.push_str(&format!(
            "<li><code>{}::{}</code>{}</li>\n",
            html_escape(&o.name),
            html_escape(name),
            brief
                .as_ref()
                .map(|b| format!(" — {}", html_escape(b)))
                .unwrap_or_default()
        ));
    }
    body.push_str("</ul>\n");
    for (kind, heading) in [("template", "Templates"), ("macro", "Macros")] {
        let items: Vec<_> = o.items.iter().filter(|i| i.0 == kind).collect();
        if items.is_empty() {
            continue;
        }
        body.push_str(&format!("<h2>{heading}</h2>\n<ul>\n"));
        for (_, name, brief) in items {
            body.push_str(&format!(
                "<li><code>{}::{}</code>{}</li>\n",
                html_escape(&o.name),
                html_escape(name),
                brief
                    .as_ref()
                    .map(|b| format!(" — {}", html_escape(b)))
                    .unwrap_or_default()
            ));
        }
        body.push_str("</ul>\n");
    }
    wrap_html(&format!("{} {}", o.name, o.version), &body)
}

/// Overloads that share one doc comment, for rendering: consecutive
/// signatures with an identical doc, plus any undocumented overload directly
/// after a documented one (a library typically writes one `@laplace` block
/// above the first of several overloads).
fn group_overloads(sigs: &[FunctionSig]) -> Vec<(Vec<&FunctionSig>, Option<&Doc>)> {
    let mut groups: Vec<(Vec<&FunctionSig>, Option<&Doc>)> = Vec::new();
    for sig in sigs {
        let joins_previous = match groups.last() {
            Some((_, group_doc)) => sig.doc.is_none() || sig.doc.as_ref() == *group_doc,
            None => false,
        };
        if joins_previous {
            groups.last_mut().expect("checked above").0.push(sig);
        } else {
            groups.push((vec![sig], sig.doc.as_ref()));
        }
    }
    groups
}

/// Render every overload of one name for the terminal: each group of
/// overloads sharing a doc comment lists its signatures, then the doc once.
pub fn render_overloads(package: &str, sigs: &[FunctionSig]) -> String {
    let mut out = String::new();
    if sigs.len() > 1 {
        out.push_str(&format!(
            "{package}::{} has {} overloads\n\n",
            sigs[0].name,
            sigs.len()
        ));
    }
    for (i, (members, doc)) in group_overloads(sigs).into_iter().enumerate() {
        if i > 0 {
            out.push_str("\n---\n\n");
        }
        for sig in members {
            out.push_str(&signature_line(package, sig));
            out.push('\n');
        }
        out.push_str(&doc_body(doc, "function"));
    }
    out
}

fn signature_line(package: &str, sig: &FunctionSig) -> String {
    let params_sig = sig
        .params
        .iter()
        .map(|(name, ty)| format!("{name}: {ty}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "{package}::{}({params_sig}) -> {}",
        sig.name, sig.return_type
    )
}

/// Pretty-print a function's signature and doc comment (if any) for
/// terminal display. A function with no `// @laplace` doc comment still
/// renders its signature, with a note that no docs are available.
pub fn render(package: &str, sig: &FunctionSig) -> String {
    format!(
        "{}\n{}",
        signature_line(package, sig),
        doc_body(sig.doc.as_ref(), "function")
    )
}

/// The part of [`render`] below the signature line. `what` is `function`,
/// `template` or `macro` (rough edge 69: a template used to be called a
/// function here).
fn doc_body(doc: Option<&Doc>, what: &str) -> String {
    let mut out = String::new();
    let Some(doc) = doc else {
        out.push_str(&format!(
            "\n(no @laplace documentation available for this {what})\n"
        ));
        return out;
    };
    if doc.is_empty() {
        // Rough edge 35: a bare `@laplace` printed only the signature.
        out.push_str("\n(the @laplace comment has no @brief, @param, @return or @example yet)\n");
        return out;
    }

    if let Some(brief) = &doc.brief {
        out.push('\n');
        out.push_str(brief);
        out.push('\n');
    }

    if let Some(math) = &doc.math {
        out.push_str("\nMath:\n");
        for line in math.lines() {
            out.push_str("  ");
            out.push_str(line);
            out.push('\n');
        }
    }

    if !doc.params.is_empty() {
        out.push_str("\nParameters:\n");
        let width = doc
            .params
            .iter()
            .map(|(name, _)| name.len())
            .max()
            .unwrap_or(0);
        for (name, desc) in &doc.params {
            out.push_str(&format!("  {name:width$}  {desc}\n"));
        }
    }

    if let Some(ret) = &doc.return_doc {
        out.push_str("\nReturns:\n  ");
        out.push_str(ret);
        out.push('\n');
    }

    if let Some(example) = &doc.example {
        out.push_str("\nExample:\n");
        for line in example.lines() {
            out.push_str("  ");
            out.push_str(line);
            out.push('\n');
        }
    }

    out
}

/// Render a function's signature and doc comment as a minimal standalone
/// HTML file: brief/params/return as plain text, the example in a
/// `<pre><code>` block (preserving line breaks and monospacing, since it's
/// Stan code, not prose), and -- if present -- the math field in a KaTeX
/// auto-render span loaded from a CDN script tag, so opening the file in
/// any browser renders both the formula and a correctly formatted example.
pub fn render_html(package: &str, sig: &FunctionSig) -> String {
    render_html_overloads(package, std::slice::from_ref(sig))
}

/// [`render_html`] for every overload of one name, grouped the same way as
/// [`render_overloads`].
pub fn render_html_overloads(package: &str, sigs: &[FunctionSig]) -> String {
    let title = match sigs {
        [only] => signature_line(package, only),
        _ => format!("{package}::{}", sigs[0].name),
    };
    let mut body = String::new();
    for (members, doc) in group_overloads(sigs) {
        for sig in members {
            body.push_str(&format!(
                "<h1>{}</h1>\n",
                html_escape(&signature_line(package, sig))
            ));
        }
        body.push_str(&html_doc_body(doc, "function"));
    }
    wrap_html(&title, &body)
}

fn html_doc_body(doc: Option<&Doc>, what: &str) -> String {
    let mut body = String::new();
    let Some(doc) = doc else {
        body.push_str(&format!(
            "<p><em>no @laplace documentation available for this {what}</em></p>\n"
        ));
        return body;
    };

    if let Some(brief) = &doc.brief {
        body.push_str(&format!("<p>{}</p>\n", html_escape(brief)));
    }

    if let Some(math) = &doc.math {
        body.push_str("<span class=\"math\">\\[");
        body.push_str(&html_escape(math));
        body.push_str("\\]</span>\n");
    }

    if !doc.params.is_empty() {
        body.push_str("<h2>Parameters</h2>\n<ul>\n");
        for (name, desc) in &doc.params {
            body.push_str(&format!(
                "<li><strong>{}</strong>: {}</li>\n",
                html_escape(name),
                html_escape(desc)
            ));
        }
        body.push_str("</ul>\n");
    }

    if let Some(ret) = &doc.return_doc {
        body.push_str(&format!("<h2>Returns</h2>\n<p>{}</p>\n", html_escape(ret)));
    }

    if let Some(example) = &doc.example {
        body.push_str(&format!(
            "<h2>Example</h2>\n<pre><code>{}</code></pre>\n",
            html_escape(example)
        ));
    }

    body
}

fn wrap_html(title: &str, body: &str) -> String {
    let title = html_escape(title);
    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js"></script>
</head>
<body>
{body}<script>
document.addEventListener("DOMContentLoaded", function () {{
  renderMathInElement(document.body, {{
    delimiters: [
      {{left: "\\[", right: "\\]", display: true}},
      {{left: "\\(", right: "\\)", display: false}}
    ]
  }});
}});
</script>
</body>
</html>
"#
    )
}

fn html_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::signatures::Doc;
    use crate::resolve::lockfile::{LockedPackage, Lockfile};

    const RBF_COV_SOURCE: &str = r#"// @laplace
// @brief Squared exponential (RBF) covariance matrix.
// @param x Vector of input locations.
// @param alpha Marginal standard deviation of the GP.
// @param rho Length-scale of the GP.
// @return An N x N positive semi-definite covariance matrix.
// @example rbf_cov(x, 1.0, 0.5)
matrix rbf_cov(vector x, real alpha, real rho) {
  return gp_exp_quad_cov(x, alpha, rho);
}

real jitter(real epsilon) {
  return epsilon;
}
"#;

    fn write_gps_package(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("laplace.toml"),
            "name = \"gps\"\nversion = \"1.0.0\"\nexports = [\"rbf_cov\"]\n",
        )
        .unwrap();
        fs::write(dir.join("gps.stan"), RBF_COV_SOURCE).unwrap();
    }

    #[test]
    fn write_sidecar_then_read_docs_json_round_trips() {
        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("gps").join("1.0.0");
        write_gps_package(&pkg_dir);

        let docs = write_sidecar(&pkg_dir, "gps", "1.0.0").unwrap();
        assert_eq!(docs.package, "gps");
        assert_eq!(docs.version, "1.0.0");
        // sorted by name: jitter before rbf_cov
        assert_eq!(
            docs.functions
                .iter()
                .map(|f| f.name.as_str())
                .collect::<Vec<_>>(),
            vec!["jitter", "rbf_cov"]
        );

        let reloaded = read_docs_json(&pkg_dir.join("docs.json")).unwrap();
        assert_eq!(reloaded.functions.len(), 2);
        let rbf = reloaded
            .functions
            .iter()
            .find(|f| f.name == "rbf_cov")
            .unwrap();
        assert_eq!(
            rbf.doc.as_ref().unwrap().brief.as_deref(),
            Some("Squared exponential (RBF) covariance matrix.")
        );
    }

    fn fixture() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let lockfile_path = tmp.path().join("laplace.lock");
        let cache_root = tmp.path().join("cache");
        (tmp, lockfile_path, cache_root)
    }

    #[test]
    fn lookup_finds_a_documented_function() {
        let (_tmp, lockfile_path, cache_root) = fixture();
        let pkg_dir = cache_root.join("gps").join("1.0.0");
        write_gps_package(&pkg_dir);
        write_sidecar(&pkg_dir, "gps", "1.0.0").unwrap();

        lockfile::write_lockfile(
            &lockfile_path,
            &Lockfile {
                root: vec!["gps".to_string()],
                packages: vec![LockedPackage::leaf(
                    "gps",
                    "1.0.0",
                    "sha256:whatever",
                    "registry",
                )],
            },
        )
        .unwrap();

        let sigs = lookup(&lockfile_path, &cache_root, "gps", "rbf_cov").unwrap();
        assert_eq!(sigs.len(), 1);
        assert_eq!(sigs[0].name, "rbf_cov");
        assert!(sigs[0].doc.is_some());
    }

    #[test]
    fn lookup_rebuilds_a_sidecar_from_an_older_extractor() {
        let (_tmp, lockfile_path, cache_root) = fixture();
        let pkg_dir = cache_root.join("gps").join("1.0.0");
        write_gps_package(&pkg_dir);
        // What an older laplace wrote: no `format`, and the doc lost.
        fs::write(
            pkg_dir.join("docs.json"),
            r#"{"package":"gps","version":"1.0.0","functions":[{"name":"rbf_cov","params":[],"return_type":"matrix","doc":null}]}"#,
        )
        .unwrap();
        lockfile::write_lockfile(
            &lockfile_path,
            &Lockfile {
                root: vec!["gps".to_string()],
                packages: vec![LockedPackage::leaf(
                    "gps",
                    "1.0.0",
                    "sha256:whatever",
                    "registry",
                )],
            },
        )
        .unwrap();

        let sigs = lookup(&lockfile_path, &cache_root, "gps", "rbf_cov").unwrap();
        assert!(sigs[0].doc.is_some());
        let rewritten = read_docs_json(&pkg_dir.join("docs.json")).unwrap();
        assert_eq!(rewritten.format, DOCS_FORMAT);
    }

    #[test]
    fn lookup_package_not_in_lockfile_errors() {
        let (_tmp, lockfile_path, cache_root) = fixture();
        let err = lookup(&lockfile_path, &cache_root, "gps", "rbf_cov").unwrap_err();
        assert!(matches!(err, DocsError::PackageNotInLockfile { .. }));
    }

    #[test]
    fn lookup_locked_but_not_installed_errors() {
        let (_tmp, lockfile_path, cache_root) = fixture();
        lockfile::write_lockfile(
            &lockfile_path,
            &Lockfile {
                root: vec!["gps".to_string()],
                packages: vec![LockedPackage::leaf(
                    "gps",
                    "1.0.0",
                    "sha256:whatever",
                    "registry",
                )],
            },
        )
        .unwrap();

        let err = lookup(&lockfile_path, &cache_root, "gps", "rbf_cov").unwrap_err();
        assert!(matches!(err, DocsError::PackageNotInstalled { .. }));
    }

    #[test]
    fn lookup_function_not_found_errors() {
        let (_tmp, lockfile_path, cache_root) = fixture();
        let pkg_dir = cache_root.join("gps").join("1.0.0");
        write_gps_package(&pkg_dir);
        write_sidecar(&pkg_dir, "gps", "1.0.0").unwrap();
        lockfile::write_lockfile(
            &lockfile_path,
            &Lockfile {
                root: vec!["gps".to_string()],
                packages: vec![LockedPackage::leaf(
                    "gps",
                    "1.0.0",
                    "sha256:whatever",
                    "registry",
                )],
            },
        )
        .unwrap();

        let err = lookup(&lockfile_path, &cache_root, "gps", "matern_cov").unwrap_err();
        assert!(matches!(err, DocsError::FunctionNotFound { .. }));
    }

    #[test]
    fn render_includes_brief_params_return_and_example() {
        let sig = FunctionSig {
            name: "rbf_cov".to_string(),
            params: vec![
                ("x".to_string(), "vector".to_string()),
                ("alpha".to_string(), "real".to_string()),
            ],
            return_type: "matrix".to_string(),
            doc: Some(Doc {
                brief: Some("Squared exponential covariance.".to_string()),
                params: vec![
                    ("x".to_string(), "Input locations.".to_string()),
                    ("alpha".to_string(), "Marginal std dev.".to_string()),
                ],
                return_doc: Some("An N x N matrix.".to_string()),
                example: Some("rbf_cov(x, 1.0)".to_string()),
                math: None,
                unknown_tags: vec![],
            }),
            ..Default::default()
        };

        let rendered = render("gps", &sig);
        assert!(rendered.starts_with("gps::rbf_cov(x: vector, alpha: real) -> matrix\n"));
        assert!(rendered.contains("Squared exponential covariance."));
        assert!(rendered.contains("Parameters:"));
        assert!(rendered.contains("x      Input locations."));
        assert!(rendered.contains("alpha  Marginal std dev."));
        assert!(rendered.contains("Returns:\n  An N x N matrix."));
        assert!(rendered.contains("Example:\n  rbf_cov(x, 1.0)"));
    }

    #[test]
    fn render_overloads_shows_every_signature_and_shares_the_doc() {
        let source = "// @laplace\n// @brief Hill curve.\nreal hill(real x) {\n  return x;\n}\n\
                      vector hill(vector x) {\n  return x;\n}\n\n\
                      // @laplace\n// @brief Matrix form.\nmatrix hill(matrix x) {\n  return x;\n}\n";
        let sigs = extract_signatures(source);
        let rendered = render_overloads("kinetics", &sigs);

        assert!(
            rendered.starts_with("kinetics::hill has 3 overloads\n"),
            "{rendered}"
        );
        assert!(rendered.contains(
            "kinetics::hill(x: real) -> real\nkinetics::hill(x: vector) -> vector\n\nHill curve.\n"
        ), "{rendered}");
        assert!(
            rendered.contains("kinetics::hill(x: matrix) -> matrix\n\nMatrix form.\n"),
            "{rendered}"
        );
        assert_eq!(rendered.matches("Hill curve.").count(), 1);
        assert!(!rendered.contains("no @laplace documentation"));

        let html = render_html_overloads("kinetics", &sigs);
        assert_eq!(html.matches("<h1>").count(), 3);
    }

    #[test]
    fn render_overloads_of_a_single_function_matches_render() {
        let sigs =
            extract_signatures("// @laplace\n// @brief One.\nreal f(real x) {\n  return x;\n}\n");
        assert_eq!(render_overloads("p", &sigs), render("p", &sigs[0]));
    }

    #[test]
    fn render_without_doc_notes_no_documentation_available() {
        let sig = FunctionSig {
            name: "jitter".to_string(),
            params: vec![("epsilon".to_string(), "real".to_string())],
            return_type: "real".to_string(),
            doc: None,
            ..Default::default()
        };

        let rendered = render("gps", &sig);
        assert!(rendered.starts_with("gps::jitter(epsilon: real) -> real\n"));
        assert!(rendered.contains("no @laplace documentation available"));
    }

    const RBF_COV_WITH_MATH_SOURCE: &str = r#"// @laplace
// @brief Squared exponential (RBF) covariance matrix.
// @math k(x, x') = \alpha^2 \exp\left(
//   -\frac{(x - x')^2}{2 \rho^2}
// \right)
// @param x Vector of input locations.
// @return An N x N positive semi-definite covariance matrix.
// @example matrix k = rbf_cov(x, 1.0, 0.5);
//   print(k);
matrix rbf_cov(vector x, real alpha, real rho) {
  return gp_exp_quad_cov(x, alpha, rho);
}

real jitter(real epsilon) {
  return epsilon;
}
"#;

    fn write_gps_package_with_math(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("laplace.toml"),
            "name = \"gps\"\nversion = \"1.0.0\"\nexports = [\"rbf_cov\"]\n",
        )
        .unwrap();
        fs::write(dir.join("gps.stan"), RBF_COV_WITH_MATH_SOURCE).unwrap();
    }

    #[test]
    fn math_round_trips_through_docs_json_verbatim() {
        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("gps").join("1.0.0");
        write_gps_package_with_math(&pkg_dir);

        write_sidecar(&pkg_dir, "gps", "1.0.0").unwrap();
        let reloaded = read_docs_json(&pkg_dir.join("docs.json")).unwrap();
        let rbf = reloaded
            .functions
            .iter()
            .find(|f| f.name == "rbf_cov")
            .unwrap();

        let expected_math =
            "k(x, x') = \\alpha^2 \\exp\\left(\n-\\frac{(x - x')^2}{2 \\rho^2}\n\\right)";
        assert_eq!(
            rbf.doc.as_ref().unwrap().math.as_deref(),
            Some(expected_math)
        );

        let rendered = render("gps", rbf);
        assert!(rendered.contains("Math:\n"));
        for line in expected_math.lines() {
            assert!(
                rendered.contains(line),
                "rendered output missing math line: {line}"
            );
        }

        let html = render_html("gps", rbf);
        assert!(html.contains("<span class=\"math\">"));
        // `&` in the LaTeX must be HTML-escaped so the browser hands KaTeX
        // back the original raw string via textContent.
        assert!(html.contains(&html_escape(expected_math)));
        assert!(html.contains("katex"));
    }

    #[test]
    fn no_math_tag_means_no_math_section_anywhere() {
        // `write_gps_package` (defined above) uses RBF_COV_SOURCE, which is
        // documented (@brief/@param/@return/@example) but has no @math tag.
        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("gps").join("1.0.0");
        write_gps_package(&pkg_dir);

        write_sidecar(&pkg_dir, "gps", "1.0.0").unwrap();
        let reloaded = read_docs_json(&pkg_dir.join("docs.json")).unwrap();
        let rbf = reloaded
            .functions
            .iter()
            .find(|f| f.name == "rbf_cov")
            .unwrap();
        assert_eq!(rbf.doc.as_ref().unwrap().math, None);

        let rendered = render("gps", rbf);
        assert!(!rendered.contains("Math:"));

        let html = render_html("gps", rbf);
        assert!(!html.contains("class=\"math\""));

        // docs.json must omit the `math` key entirely (not serialize it as
        // `null`) for a documented function with no @math tag.
        let raw_json = fs::read_to_string(pkg_dir.join("docs.json")).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
        let rbf_json = parsed["functions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == "rbf_cov")
            .unwrap();
        assert!(rbf_json["doc"].get("math").is_none());
    }

    #[test]
    fn multiline_example_preserves_line_breaks_through_json_and_render() {
        let tmp = tempfile::tempdir().unwrap();
        let pkg_dir = tmp.path().join("gps").join("1.0.0");
        write_gps_package_with_math(&pkg_dir);

        write_sidecar(&pkg_dir, "gps", "1.0.0").unwrap();
        let reloaded = read_docs_json(&pkg_dir.join("docs.json")).unwrap();
        let rbf = reloaded
            .functions
            .iter()
            .find(|f| f.name == "rbf_cov")
            .unwrap();

        let expected_example = "matrix k = rbf_cov(x, 1.0, 0.5);\nprint(k);";
        assert_eq!(
            rbf.doc.as_ref().unwrap().example.as_deref(),
            Some(expected_example)
        );

        let rendered = render("gps", rbf);
        assert!(rendered.contains("Example:\n  matrix k = rbf_cov(x, 1.0, 0.5);\n  print(k);\n"));

        let html = render_html("gps", rbf);
        assert!(html.contains(&format!(
            "<pre><code>{}</code></pre>",
            html_escape(expected_example)
        )));
    }

    // ---- `laplace doc <pkg>`: the package overview --------------------

    fn install_with_manifest(
        manifest: &str,
        sources: &[(&str, &str)],
    ) -> (tempfile::TempDir, PathBuf, PathBuf) {
        let (tmp, lockfile_path, cache_root) = fixture();
        let pkg_dir = cache_root.join("gps").join("1.0.0");
        fs::create_dir_all(&pkg_dir).unwrap();
        fs::write(pkg_dir.join("laplace.toml"), manifest).unwrap();
        for (file, text) in sources {
            fs::write(pkg_dir.join(file), text).unwrap();
        }
        write_sidecar(&pkg_dir, "gps", "1.0.0").unwrap();
        lockfile::write_lockfile(
            &lockfile_path,
            &Lockfile {
                root: vec!["gps".to_string()],
                packages: vec![LockedPackage::leaf("gps", "1.0.0", "sha256:x", "registry")],
            },
        )
        .unwrap();
        (tmp, lockfile_path, cache_root)
    }

    #[test]
    fn the_overview_shows_metadata_and_public_functions_only() {
        let (_tmp, lockfile_path, cache_root) = install_with_manifest(
            "name = \"gps\"\nversion = \"1.0.0\"\ndescription = \"Gaussian processes\"\n\
             authors = [\"A. Person\", \"B. Person\"]\nlicense = \"MIT\"\n\
             repository = \"https://github.com/someone/gps\"\n\
             credits = [\"rbf adapted from X, BSD-3-Clause\", \"matern from Y, MIT\"]\n",
            &[(
                "gps.laplacelib",
                "// @laplace\n// @brief Squared exponential.\npub real rbf(real x) {\n  return x;\n}\n\
                 pub real rbf(vector x) {\n  return 1;\n}\n\
                 pub real bare() {\n  return 2;\n}\n\
                 real hidden() {\n  return 3;\n}\n",
            )],
        );
        let o = package_overview(&lockfile_path, &cache_root, "gps").unwrap();
        assert_eq!(
            o.functions,
            vec![
                ("bare".to_string(), None),
                ("rbf".to_string(), Some("Squared exponential.".to_string())),
            ]
        );
        assert_eq!(
            render_overview(&o),
            "gps 1.0.0\nGaussian processes\n\n\
             license     MIT\n\
             authors     A. Person, B. Person\n\
             repository  https://github.com/someone/gps\n\
             credits     rbf adapted from X, BSD-3-Clause\n\
             \x20           matern from Y, MIT\n\
             \nfunctions\n\
             \x20 gps::bare\n\
             \x20 gps::rbf   Squared exponential.\n"
        );
        let html = render_html_overview(&o);
        assert!(
            html.contains("<a href=\"https://github.com/someone/gps\">"),
            "{html}"
        );
        assert!(!html.contains("hidden"), "{html}");
    }

    #[test]
    fn the_overview_says_when_license_and_authors_are_not_declared() {
        let (_tmp, lockfile_path, cache_root) = install_with_manifest(
            "name = \"gps\"\nversion = \"1.0.0\"\ndescription = \"\"\nexports = [\"rbf_cov\"]\n",
            &[("gps.stan", RBF_COV_SOURCE)],
        );
        let text = render_overview(&package_overview(&lockfile_path, &cache_root, "gps").unwrap());
        assert!(
            text.starts_with("gps 1.0.0\n\n"),
            "an empty description is not shown:\n{text}"
        );
        assert!(text.contains("license     (not declared)"), "{text}");
        assert!(text.contains("authors     (not declared)"), "{text}");
        assert!(!text.contains("repository"), "{text}");
    }

    #[test]
    fn the_overview_of_an_unknown_package_is_the_lookup_error() {
        let (_tmp, lockfile_path, cache_root) = install_with_manifest(
            "name = \"gps\"\nversion = \"1.0.0\"\n",
            &[("gps.stan", RBF_COV_SOURCE)],
        );
        assert!(matches!(
            package_overview(&lockfile_path, &cache_root, "stats"),
            Err(DocsError::PackageNotInLockfile { .. })
        ));
    }

    #[test]
    fn a_bare_laplace_marker_says_there_is_nothing_yet() {
        // Rough edge 35.
        let sigs = crate::parser::signatures::extract_signatures(
            "// @laplace\nreal f(real x) {\n  return x;\n}\n",
        );
        let text = render_overloads("p", &sigs);
        assert!(
            text.contains("has no @brief, @param, @return or @example yet"),
            "{text}"
        );
    }

    #[test]
    fn an_undocumented_template_or_macro_is_called_what_it_is() {
        // Rough edge 69: it used to say "for this function".
        for kind in ["template", "macro"] {
            let item = ItemDoc {
                name: "t".into(),
                kind: kind.into(),
                header: "t($n: ident)".into(),
                doc: None,
            };
            let text = render_item("pkg", &item);
            assert!(
                text.contains(&format!(
                    "no @laplace documentation available for this {kind}"
                )),
                "{text}"
            );
            let html = render_html_item("pkg", &item);
            assert!(
                html.contains(&format!("available for this {kind}")),
                "{html}"
            );
        }
    }
}
