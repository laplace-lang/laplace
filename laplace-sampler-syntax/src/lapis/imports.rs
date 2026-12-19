//! S2 (0.7): `library { import pkg }` and `pkg::f(...)` in a `.lapis`
//! file.
//!
//! Imports are resolved when a file is loaded, before it is checked, by
//! flattening. Each imported package's public functions, and everything
//! they reach, are loaded once and renamed with the compiler's own
//! mangling: `pkg::f` becomes `pkg__f`, also inside the package's own
//! bodies. Then each `pkg::f(` call is rewritten to `pkg__f(`. The renamed
//! functions join the file's package functions (A5), so the checker, the
//! CPU interpreter and the JAX emitter see ordinary functions and need
//! nothing new. S1 keeps `__` out of hand-written names, so a mangled name
//! cannot clash with one.
//!
//! Scope follows CLAUDE.md decision 3 (imports are private):
//! - a project file imports the project's direct dependencies;
//! - a package file imports the packages in that package's own
//!   `[dependencies]`.
//!
//! Both come from one `laplace.lock`, the project's DAG. A package is
//! loaded once however many files reach it (decision 4), and the lock
//! holds one version of each name (decision 2).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use laplace::manifest::PackageKind;
use laplace::package::{KERNELS_DIR, MODELS_DIR};
use laplace::resolve::{self, lockfile};

use super::ast::*;
use super::parse::parse;
use super::LapError;
use crate::libraries::Project;

/// Where a file's imports are looked up: a project's `laplace.lock` and
/// package cache, and whose dependencies are in scope: the project's own
/// (`owner = None`) or those of the package `owner`.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportScope {
    pub project_dir: PathBuf,
    pub cache_root: PathBuf,
    pub owner: Option<String>,
}

impl ImportScope {
    /// A file of `project` itself.
    pub fn project(project: &Project) -> Self {
        Self {
            project_dir: project.dir.clone(),
            cache_root: project.cache_root.clone(),
            owner: None,
        }
    }

    /// A file of the current directory's project.
    pub fn current() -> Self {
        Self::project(&Project::current())
    }

    /// The project that holds `file`: the nearest directory at or above
    /// it with a `laplace.toml` (a project, or a package being developed,
    /// whose own lock holds its dependencies). `None` outside any.
    pub fn around(file: &Path) -> Option<Self> {
        let start = std::path::absolute(file).ok()?;
        start
            .ancestors()
            .skip(1)
            .find(|d| d.join("laplace.toml").is_file())
            .map(|d| Self {
                project_dir: d.to_path_buf(),
                cache_root: resolve::default_cache_root(),
                owner: None,
            })
    }

    /// The scope of a file of the package `name`, in the same lock.
    pub fn of_package(&self, name: &str) -> Self {
        Self {
            owner: Some(name.to_string()),
            ..self.clone()
        }
    }

    fn lock_path(&self) -> PathBuf {
        self.project_dir.join("laplace.lock")
    }

    /// The installed package `import name` refers to here, or why there
    /// is none (the message for the import's span).
    fn locate(&self, name: &str) -> Result<Located, String> {
        let add = format!("help: `laplace add {name}`");
        let lock_path = self.lock_path();
        if !lock_path.is_file() {
            return Err(format!(
                "`import {name}`: there is no laplace.lock in {} -- run from the project \
                 directory. {add}",
                self.project_dir.display()
            ));
        }
        let lock = lockfile::read_lockfile(&lock_path).map_err(|e| e.to_string())?;
        let in_scope = match &self.owner {
            None => lock.root_names().iter().any(|r| r == name),
            Some(owner) => lock
                .get(owner)
                .is_some_and(|p| p.dependencies.iter().any(|d| d == name)),
        };
        let Some(locked) = lock.get(name).filter(|_| in_scope) else {
            return Err(match &self.owner {
                Some(owner) => format!(
                    "`import {name}`: `{name}` is not in the [dependencies] of package \
                     `{owner}`; a package imports only what it declares itself. help: add \
                     `{name}` to {owner}'s laplace.toml"
                ),
                None if lock.get(name).is_some() => format!(
                    "`import {name}`: `{name}` is only a dependency of another package; \
                     imports are private. {add}"
                ),
                None => {
                    format!("`import {name}`: `{name}` is not a dependency of this project. {add}")
                }
            });
        };
        if locked.kind == PackageKind::Functions {
            return Err(format!(
                "`import {name}`: `{name}` is a Stan function library; a .lapis file can import \
                 model and kernel packages"
            ));
        }
        let (dir, _note) = resolve::installed_package_dir(&lock_path, &self.cache_root, locked)
            .map_err(|e| e.to_string())?;
        if !dir.is_dir() {
            return Err(format!(
                "`{name}@{}` is in laplace.lock but not installed -- run `laplace install`",
                locked.version
            ));
        }
        Ok(Located {
            version: locked.version.clone(),
            functions_dir: dir.join(if locked.kind == PackageKind::Models {
                MODELS_DIR
            } else {
                KERNELS_DIR
            }),
            sub: if locked.kind == PackageKind::Models {
                MODELS_DIR
            } else {
                KERNELS_DIR
            },
        })
    }
}

struct Located {
    version: String,
    functions_dir: PathBuf,
    sub: &'static str,
}

/// What a package exports, for checking `pkg::f` calls.
#[derive(Clone, Debug, Default)]
struct Exports {
    all: BTreeSet<String>,
    public: BTreeSet<String>,
}

/// The packages loaded for one file and its package: their functions,
/// already renamed `pkg__f`, in load order (a package after what it
/// imports), and their files for provenance.
#[derive(Clone, Debug, Default)]
pub struct Imports {
    pub functions: Vec<FunDef>,
    pub sources: Vec<(String, String)>,
    packages: BTreeMap<String, Exports>,
    loading: BTreeSet<String>,
}

/// `pkg::f` as laplace writes it in generated code.
pub fn mangle(package: &str, name: &str) -> String {
    format!("{package}__{name}")
}

/// The problem with `import name@pinned` when the lock pins `locked`, if
/// any: the same check and message as a `.laplace` `library { }` (S5).
pub fn pin_problem(name: &str, pinned: &str, locked: &str) -> Option<String> {
    if semver::Version::parse(pinned).is_err() {
        return Some(format!(
            "invalid version in `import {name}@{pinned}`: a pinned import names one exact \
             version, e.g. `import {name}@1.2.0`"
        ));
    }
    (!laplace::parser::library_block::pin_matches(pinned, locked)).then(|| {
        format!(
            "the `library {{ }}` block imports `{name}@{pinned}`, but laplace.lock pins \
             `{name}` at {locked} -- change the dependency in laplace.toml and re-lock \
             (`laplace add` / `laplace update`), or drop the `@{pinned}` to use the locked \
             version"
        )
    })
}

/// Resolve the `library { }` of one parsed file, `k`, named `file` in
/// messages. Every package it imports is loaded into `acc`, and each
/// `pkg::f(` call in it is rewritten to `pkg__f(`. `scope` is `None` for a
/// file loaded outside any project, which then cannot import anything.
pub fn resolve_file(
    file: &str,
    k: &mut KernelFile,
    scope: Option<&ImportScope>,
    acc: &mut Imports,
) -> Vec<LapError> {
    let mut errors = vec![];
    let imports = k.imports.clone();
    for imp in &imports {
        let err = |m: String| LapError::new(file, imp.span, m);
        let Some(scope) = scope else {
            errors.push(err(format!(
                "`import {}`: this file is not in a project (no laplace.toml above it), so it \
                 cannot import packages",
                imp.name
            )));
            continue;
        };
        if acc.loading.contains(&imp.name) {
            errors.push(err(format!(
                "`import {}`: an import cycle -- `{}` imports, directly or not, the package \
                 that imports it",
                imp.name, imp.name
            )));
            continue;
        }
        match scope.locate(&imp.name) {
            Err(m) => errors.push(err(m)),
            Ok(found) => {
                if let Some(m) = imp
                    .version
                    .as_deref()
                    .and_then(|v| pin_problem(&imp.name, v, &found.version))
                {
                    errors.push(err(m));
                }
                if !acc.packages.contains_key(&imp.name) {
                    errors.extend(load_package(
                        &imp.name,
                        &found,
                        &scope.of_package(&imp.name),
                        acc,
                    ));
                }
            }
        }
    }

    let imported: BTreeSet<&str> = imports.iter().map(|i| i.name.as_str()).collect();
    calls_mut(k, &mut |name, span| {
        let Some((pkg, f)) = name.split_once("::") else {
            return;
        };
        let err = |m: String| LapError::new(file, span, m);
        if !imported.contains(pkg) {
            errors.push(err(format!(
                "`{pkg}::{f}`: `{pkg}` is not imported in this file. help: add `library {{ \
                 import {pkg} }}` at the top of it"
            )));
            return;
        }
        // An import that did not resolve has its own error.
        let Some(exports) = acc.packages.get(pkg) else {
            return;
        };
        let listed = if exports.public.is_empty() {
            format!("`{pkg}` exports no functions (none is marked `pub`)")
        } else {
            format!(
                "its public functions are: {}",
                exports
                    .public
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        if !exports.all.contains(f) {
            errors.push(err(format!("`{pkg}` has no function `{f}`; {listed}")));
        } else if !exports.public.contains(f) {
            errors.push(err(format!(
                "`{pkg}::{f}` is private to package `{pkg}` (it is not marked `pub`); {listed}"
            )));
        } else {
            *name = mangle(pkg, f);
        }
    });
    errors
}

/// Load the package `name` (found at `found`) into `acc`: every shared
/// function of its `.lapis` files, with what each file imports resolved
/// in `scope` (the package's own dependencies), then renamed `name__f`.
fn load_package(
    name: &str,
    found: &Located,
    scope: &ImportScope,
    acc: &mut Imports,
) -> Vec<LapError> {
    acc.loading.insert(name.to_string());
    let mut errors = vec![];
    let mut files: Vec<(String, String, Vec<FunDef>)> = vec![];
    for f in lapis_files(&found.functions_dir) {
        let label = format!("{name}/{}/{f}", found.sub);
        let Ok(src) = std::fs::read_to_string(found.functions_dir.join(&f)) else {
            errors.push(LapError::new(
                &label,
                Span { line: 1, col: 1 },
                "cannot be read",
            ));
            continue;
        };
        match parse(&label, &src) {
            Err(e) => errors.push(e),
            Ok(mut k) if !k.shared.is_empty() => {
                errors.extend(resolve_file(&label, &mut k, Some(scope), acc));
                files.push((label, src, k.shared));
            }
            Ok(_) => {}
        }
    }
    let mut exports = Exports::default();
    for (_, _, funs) in &files {
        for f in funs {
            exports.all.insert(f.name.clone());
            if f.public {
                exports.public.insert(f.name.clone());
            }
        }
    }
    for (label, src, funs) in files {
        for mut f in funs {
            f.name = mangle(name, &f.name);
            // Not an export of whatever imports it: a target cannot name it.
            f.public = false;
            calls_in_fundef_mut(&mut f, &mut |callee, _| {
                if exports.all.contains(callee.as_str()) {
                    *callee = mangle(name, callee);
                }
            });
            acc.functions.push(f);
        }
        acc.sources.push((label, src));
    }
    acc.packages.insert(name.to_string(), exports);
    acc.loading.remove(name);
    errors
}

/// The `.lapis` (and legacy `.lapkernel`) file names in `dir`, sorted.
pub fn lapis_files(dir: &Path) -> Vec<String> {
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
    names
}

// ---- a mutable walk over every call name -----------------------------------

type OnCall<'a> = dyn FnMut(&mut String, Span) + 'a;

fn calls_mut(k: &mut KernelFile, f: &mut OnCall) {
    for d in k.tuning.iter_mut().chain(k.state.iter_mut()) {
        decl(d, f);
    }
    if let Some(b) = &mut k.init {
        block(b, f);
    }
    if let Some(b) = &mut k.step {
        block(b, f);
    }
    for fun in k.functions.iter_mut().chain(k.shared.iter_mut()) {
        calls_in_fundef_mut(fun, f);
    }
}

fn calls_in_fundef_mut(fun: &mut FunDef, f: &mut OnCall) {
    for (t, _) in &mut fun.params {
        ty(t, f);
    }
    ty(&mut fun.ret, f);
    block(&mut fun.body, f);
}

fn block(b: &mut Block, f: &mut OnCall) {
    for s in &mut b.stmts {
        stmt(s, f);
    }
}

fn decl(d: &mut Decl, f: &mut OnCall) {
    ty(&mut d.ty, f);
    for e in [&mut d.bounds.lower, &mut d.bounds.upper, &mut d.init]
        .into_iter()
        .flatten()
    {
        expr(e, f);
    }
    if let Some(a) = &mut d.adapt {
        for (_, e) in &mut a.args {
            expr(e, f);
        }
    }
}

fn ty(t: &mut TypeExpr, f: &mut OnCall) {
    match t {
        TypeExpr::Vector(Some(n)) => expr(n, f),
        TypeExpr::Matrix(Some((r, c))) => {
            expr(r, f);
            expr(c, f);
        }
        TypeExpr::Tuple(ts) => ts.iter_mut().for_each(|t| ty(t, f)),
        TypeExpr::Array(t, cap) => {
            ty(t, f);
            if let Some(c) = cap {
                expr(c, f);
            }
        }
        _ => {}
    }
}

fn stmt(s: &mut Stmt, f: &mut OnCall) {
    match s {
        Stmt::Decl(d) => decl(d, f),
        Stmt::Assign { target, value, .. } => {
            target.index.iter_mut().for_each(|e| expr(e, f));
            expr(value, f);
        }
        Stmt::Destructure { targets, value, .. } => {
            for t in targets {
                if let DestructTarget::Declare(t, _, _) = t {
                    ty(t, f);
                }
            }
            expr(value, f);
        }
        Stmt::If {
            cond, then, els, ..
        } => {
            expr(cond, f);
            stmt(then, f);
            if let Some(e) = els {
                stmt(e, f);
            }
        }
        Stmt::For { lo, hi, body, .. } => {
            expr(lo, f);
            expr(hi, f);
            stmt(body, f);
        }
        Stmt::While { cond, body, .. } => {
            expr(cond, f);
            stmt(body, f);
        }
        Stmt::Return(Some(e), _) | Stmt::Expr(e) => expr(e, f),
        Stmt::Block(b) => block(b, f),
        Stmt::Return(None, _) | Stmt::Break(_) | Stmt::Continue(_) => {}
    }
}

fn expr(e: &mut Expr, f: &mut OnCall) {
    let span = e.span;
    match &mut e.kind {
        ExprKind::Call { name, args, .. } => {
            f(name, span);
            args.iter_mut().for_each(|a| expr(a, f));
        }
        ExprKind::Binary(_, a, b) => {
            expr(a, f);
            expr(b, f);
        }
        ExprKind::Unary(_, a) | ExprKind::TupleIndex(a, _) => expr(a, f),
        ExprKind::Index(a, idx) => {
            expr(a, f);
            idx.iter_mut().for_each(|i| expr(i, f));
        }
        ExprKind::Tuple(es) => es.iter_mut().for_each(|x| expr(x, f)),
        ExprKind::Int(_) | ExprKind::Real(_) | ExprKind::Str(_) | ExprKind::Var(_) => {}
    }
}
