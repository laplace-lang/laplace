//! Library API for editor support: parse and check `.lapis` and
//! `.lapsampler` source text and get diagnostics back, without BridgeStan,
//! a C++ toolchain or a compiled model. Also what an editor shows about
//! names ([`builtins`], [`combinators`], [`kernel_index`], from
//! `crate::symbols`).
//!
//! Both functions take the text as the editor holds it (it need not be
//! saved) and never touch a model. They run exactly the checks
//! `laplace sampler check` runs before it needs a model; the one check
//! left out is block coverage (D2: every model parameter in exactly one
//! block), which needs the model's parameters. See
//! `docs/sampler/lsp-integration.md`.
//!
//! ```
//! use laplace_sampler_syntax::editor::{check_lapis, Severity};
//! let ds = check_lapis("k.lapis", "kernel k {\n  step {\n    move(nope);\n  }\n}\n", None);
//! assert_eq!(ds.len(), 1);
//! assert_eq!((ds[0].line, ds[0].column, ds[0].severity), (3, 10, Severity::Error));
//! assert_eq!(ds[0].message, "unknown name `nope`");
//! ```

use std::path::Path;

use crate::lapis::ast::{FunDef, TypeExpr};
use crate::lapis::builtins::Registry;
use crate::lapis::file::{package_functions, with_imports};
use crate::lapis::imports::{resolve_file, ImportScope, Imports};
use crate::lapis::{check, parse, LapError};
use crate::lapsampler::SamplerFile;
pub use crate::libraries::Project;
pub use crate::symbols::{
    adapt_tags, batch_builtins, builtins, combinators, init_items, init_settings, kernel_index,
    population_builtins, population_settings, sampler_sections, sampler_settings,
    shared_archive_settings, target_parts, AdaptTag, Builtin, BuiltinKind, Combinator, InitItem,
    KernelEntry, KernelOrigin, KernelSetting, PopulationSetting, SamplerSetting, TargetPart,
    ADAPT_DOC, ARRAY_DOC, BATCHES_DOC, JAX_MARKER_DOC, POPULATION_DOC, SHARED_ARCHIVE_DOC,
    TARGET_DOC, WARMUP_DOC,
};

/// How bad a diagnostic is. An [`Severity::Error`] means `laplace sample`
/// would refuse the file. A [`Severity::Warning`] means it runs but
/// something looks wrong: a write to a `@warmup` state field outside
/// `if (is_warmup)` (experimental, Q33), or a `population { }` mismatch
/// that still runs (a shared archive no kernel reads; C2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

/// One problem, at a position.
#[derive(Clone, Debug, PartialEq)]
pub struct Diagnostic {
    /// The file the problem is in: the `path` passed in, or another file it
    /// refers to (a library kernel is reported as
    /// `<package>/kernels/<name>.lapis`, a local one by its path).
    pub file: String,
    /// 1-based line and column (columns count characters) of where the
    /// problem starts. A position is a point, not a range. `0, 0` means
    /// the whole file (it could not be read).
    pub line: usize,
    pub column: usize,
    pub severity: Severity,
    /// One line, except when a `.lapsampler` refers to a kernel file that
    /// does not check: then the message is `<kernel> does not check:`
    /// followed by that file's own diagnostics, one per indented line, each
    /// with its own `file:line:column`.
    pub message: String,
}

impl From<LapError> for Diagnostic {
    fn from(e: LapError) -> Self {
        Self {
            file: e.file,
            line: e.span.line,
            column: e.span.col,
            severity: Severity::Error,
            message: e.message,
        }
    }
}

/// Parse and check one `.lapis`. `dim` is the size of the block the
/// kernel will update, if known (it only sharpens size checks); pass
/// `None` in an editor. Sorted by position; empty means the kernel checks.
pub fn check_lapis(path: &str, source: &str, dim: Option<usize>) -> Vec<Diagnostic> {
    let mut parsed = match parse::parse(path, source) {
        Ok(p) => p,
        // A syntax error stops parsing: there is exactly one.
        Err(e) => return vec![e.into()],
    };
    // A5: the shared functions of the other files in its package, read
    // from disk (only this file's text is the editor's). S2: what this
    // file and they import, from the project the file is in.
    let scope = ImportScope::around(Path::new(path));
    let mut acc = Imports::default();
    let mut import_errors = resolve_file(path, &mut parsed, scope.as_ref(), &mut acc);
    let p = Path::new(path);
    let parent = p.parent().filter(|d| !d.as_os_str().is_empty());
    let label = |n: &str| match parent {
        Some(d) => d.join(n).display().to_string(),
        None => n.to_string(),
    };
    let own = p.file_name().map(|n| n.to_string_lossy().to_string());
    let package = with_imports(
        vec![],
        package_functions(
            parent.unwrap_or(Path::new(".")),
            own.as_deref(),
            &label,
            scope.as_ref(),
            &mut acc,
        ),
        acc,
    );
    import_errors.extend(package.errors);
    if !import_errors.is_empty() {
        let mut out: Vec<Diagnostic> = import_errors.into_iter().map(Diagnostic::from).collect();
        out.sort_by_key(|d| (d.line, d.column));
        return out;
    }
    let (result, warnings) = check::check_with_warnings(
        path,
        &parsed,
        &package.functions,
        dim,
        &Registry::standard(),
    );
    let mut out: Vec<Diagnostic> = result
        .err()
        .unwrap_or_default()
        .into_iter()
        .map(Diagnostic::from)
        .collect();
    out.extend(warnings.into_iter().map(|w| Diagnostic {
        severity: Severity::Warning,
        ..Diagnostic::from(w)
    }));
    out.sort_by_key(|d| (d.line, d.column));
    out
}

/// The shared functions of the other `.lapis` files in `path`'s
/// directory, its package (A5), named as `path` names its directory.
fn package_of(path: &str) -> (Vec<FunDef>, Vec<(String, String)>, Vec<String>) {
    let p = Path::new(path);
    let parent = p.parent().filter(|d| !d.as_os_str().is_empty());
    let label = |n: &str| match parent {
        Some(d) => d.join(n).display().to_string(),
        None => n.to_string(),
    };
    let own = p.file_name().map(|n| n.to_string_lossy().to_string());
    let mut acc = Imports::default();
    let scope = ImportScope::around(p);
    let f = package_functions(
        parent.unwrap_or(Path::new(".")),
        own.as_deref(),
        &label,
        scope.as_ref(),
        &mut acc,
    );
    (f.functions, f.sources, f.skipped)
}

/// A package-level shared function (A5), for hover, completion and
/// go-to-definition.
#[derive(Clone, Debug, PartialEq)]
pub struct SharedFunction {
    pub name: String,
    /// As in a hover: `vector jump(vector x, real s)`.
    pub signature: String,
    /// Where it is defined: `file` is named as the `path` passed in names
    /// its directory; 1-based line and column of the definition.
    pub file: String,
    pub line: usize,
    pub column: usize,
    /// The `//` comment lines right above the definition, without `//`.
    pub doc: Option<String>,
}

/// Every shared function a kernel at `path` (whose text is `source`) can
/// call: its package's and its own file's, by file, then by line. Empty if
/// `source` does not parse.
pub fn shared_functions(path: &str, source: &str) -> Vec<SharedFunction> {
    let Ok(parsed) = parse::parse(path, source) else {
        return vec![];
    };
    let (package, sources, _) = package_of(path);
    let text_of = |file: &str| -> Option<&str> {
        if file == path {
            return Some(source);
        }
        sources
            .iter()
            .find(|(l, _)| l == file)
            .map(|(_, s)| s.as_str())
    };
    let mut all: Vec<FunDef> = package.into_iter().chain(parsed.shared).collect();
    all.sort_by(|a, b| a.origin.cmp(&b.origin).then(a.span.line.cmp(&b.span.line)));
    all.into_iter()
        .map(|f| {
            let file = f.origin.clone().unwrap_or_else(|| path.to_string());
            let doc = text_of(&file).and_then(|t| doc_above(t, f.span.line));
            SharedFunction {
                signature: signature(&f),
                name: f.name,
                file,
                line: f.span.line,
                column: f.span.col,
                doc,
            }
        })
        .collect()
}

/// The functions a `.lapsampler` target can name as `package::f`: those of
/// the imported kernel or model package `package` (its `kernels/` or
/// `models/` directory), as [`shared_functions`] gives them. Empty if the
/// package does not resolve or has no `.lapis` files.
pub fn library_functions(project: &Project, package: &str) -> Vec<SharedFunction> {
    let Ok(lib) = crate::libraries::resolve_import(project, package) else {
        return vec![];
    };
    let dir = lib.dir.join(lib.functions_dir());
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| laplace::package::is_lapis_path(p))
        .collect();
    files.sort();
    // Any one file: its package's functions come with it.
    let Some(first) = files.first() else {
        return vec![];
    };
    let Ok(text) = std::fs::read_to_string(first) else {
        return vec![];
    };
    shared_functions(&first.display().to_string(), &text)
}

fn signature(f: &FunDef) -> String {
    fn ty(t: &TypeExpr) -> String {
        match t {
            TypeExpr::Void => "void".into(),
            TypeExpr::Int => "int".into(),
            TypeExpr::Real => "real".into(),
            TypeExpr::Vector(_) => "vector".into(),
            TypeExpr::Matrix(_) => "matrix".into(),
            TypeExpr::Tuple(ts) => format!(
                "tuple({})",
                ts.iter().map(ty).collect::<Vec<_>>().join(", ")
            ),
            TypeExpr::Array(t, _) => format!("array[] {}", ty(t)),
        }
    }
    let params: Vec<String> = f
        .params
        .iter()
        .map(|(t, n)| format!("{} {n}", ty(t)))
        .collect();
    format!("{} {}({})", ty(&f.ret), f.name, params.join(", "))
}

/// The `//` comment lines directly above 1-based `line` (not `//@` ones).
fn doc_above(text: &str, line: usize) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut doc = vec![];
    let mut i = line.checked_sub(1)?;
    while i > 0 {
        match lines.get(i - 1)?.trim().strip_prefix("//") {
            Some(c) if !c.starts_with('@') => doc.push(c.trim().to_string()),
            _ => break,
        }
        i -= 1;
    }
    doc.reverse();
    (!doc.is_empty()).then(|| doc.join("\n"))
}

/// Parse and check one `.lapsampler`: syntax, structure, run settings,
/// built-in kernels and their settings, local `.lapis` files (read
/// from disk, relative to `dir`, and checked), library kernels (`import`
/// resolved in `project`'s laplace.lock, as `laplace sample` does), the
/// `adapt()` contracts. Block coverage needs a model and is not checked.
/// Sorted by file and position. The file checks when no diagnostic is a
/// [`Severity::Error`]: a file that checks may still carry warnings
/// (`population { }` mismatches that run, C2).
pub fn check_lapsampler(
    path: &str,
    source: &str,
    dir: &Path,
    project: &Project,
) -> Vec<Diagnostic> {
    match SamplerFile::from_source_in(path, source.to_string(), dir, project) {
        Ok(f) => f
            .warnings
            .into_iter()
            .map(|w| Diagnostic {
                severity: Severity::Warning,
                ..Diagnostic::from(w)
            })
            .collect(),
        Err(es) => es.into_iter().map(Diagnostic::from).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kernel_that_checks_has_no_diagnostics() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../laplace-sample/kernels/mala.lapis"
        ))
        .unwrap();
        assert_eq!(check_lapis("mala.lapis", &src, None), vec![]);
    }

    #[test]
    fn kernel_syntax_and_check_errors_carry_positions() {
        let ds = check_lapis(
            "k.lapis",
            "kernel k {\n  step {\n    move(q)\n  }\n}\n",
            None,
        );
        assert_eq!(ds.len(), 1);
        // The missing `;` is reported where it belongs, at the end of
        // `move(q)` (rough edge 56).
        assert_eq!(
            (ds[0].file.as_str(), ds[0].line, ds[0].column),
            ("k.lapis", 3, 12)
        );
        assert!(
            ds[0].message.starts_with("syntax error"),
            "{}",
            ds[0].message
        );

        let ds = check_lapis(
            "k.lapis",
            "kernel k {\n  tuning {\n    real eps = 1 @adapt(step_size);\n  }\n  step {\n    move(x);\n  }\n}\n",
            None,
        );
        let at: Vec<(usize, usize)> = ds.iter().map(|d| (d.line, d.column)).collect();
        assert_eq!(at.len(), 2, "{ds:#?}");
        assert!(at.windows(2).all(|w| w[0] <= w[1]), "sorted: {at:?}");
        assert!(ds.iter().all(|d| d.severity == Severity::Error));
        assert!(
            ds.iter().any(|d| d.message.contains("target_accept")),
            "{ds:#?}"
        );
    }

    /// Extensions A1: the dense metric and `eigendecompose_sym` are covered
    /// by the editor's diagnostics and built-in list.
    #[test]
    fn dense_metric_and_eigendecompose_in_the_editor() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../laplace-sample/tests/fixtures"
        );
        for f in ["am_dense", "hmc_dense"] {
            let src = std::fs::read_to_string(format!("{dir}/{f}.lapis")).unwrap();
            assert_eq!(
                check_lapis(&format!("{f}.lapis"), &src, None),
                vec![],
                "{f}"
            );
        }
        // a non-square dense metric, and the dense context used as a vector
        let ds = check_lapis(
            "k.lapis",
            "kernel k {\n  tuning {\n    matrix[dim, 3] S = rep_matrix(0, dim, 3) @adapt(metric);\n  }\n  step {\n    move(q);\n  }\n}\n",
            Some(4),
        );
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!((ds[0].line, ds[0].column), (3, 46));
        assert!(
            ds[0].message.contains("a matrix[dim, dim] (dense)"),
            "{}",
            ds[0].message
        );
        let ds = check_lapis(
            "k.lapis",
            "kernel k {\n  tuning {\n    matrix[dim, dim] S @adapt(metric);\n  }\n  step {\n    move(q + metric .* q);\n  }\n}\n",
            Some(2),
        );
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!(ds[0].line, 6);
        // eigendecompose_sym: listed with its signature, and type-checked
        let b = builtins();
        let e = b
            .iter()
            .find(|b| b.name == "eigendecompose_sym")
            .expect("listed");
        assert_eq!(
            e.signatures,
            ["tuple(matrix, vector) eigendecompose_sym(matrix m)"]
        );
        let ds = check_lapis(
            "k.lapis",
            "kernel k {\n  step {\n    (matrix[dim, dim] V, vector[dim] l) = eigendecompose_sym(identity_matrix(dim));\n    (vector[dim] w, matrix[dim, dim] U) = eigendecompose_sym(identity_matrix(dim));\n    move(q);\n  }\n}\n",
            Some(2),
        );
        assert!(
            !ds.is_empty() && ds.iter().all(|d| d.line == 4),
            "only the swapped destructuring: {ds:#?}"
        );
        let lf = b.iter().find(|b| b.name == "leapfrog").unwrap();
        assert_eq!(lf.signatures.len(), 2, "vector and matrix metric");
    }

    /// Extensions A3: `stat()`, string literals and the generalized
    /// `@adapt(step_size, ...)` reach the editor: listed, documented, and
    /// diagnosed at the right place.
    /// A5: shared functions in the editor. Diagnostics see the package on
    /// disk; `shared_functions` gives hover and go-to-definition data.
    #[test]
    fn shared_functions_in_the_editor() {
        let root = std::env::temp_dir().join(format!("laplace-a5-editor-{}", std::process::id()));
        let (pkg, other) = (root.join("pkg"), root.join("other"));
        for d in [&pkg, &other] {
            std::fs::create_dir_all(d).unwrap();
        }
        let common = "functions {\n  // Half of s.\n  // Used by every walker.\n  real half(real s) {\n    return 0.5 * s;\n  }\n}\n";
        std::fs::write(pkg.join("common.lapis"), common).unwrap();
        let kernel =
            "kernel rw {\n  step {\n    propose(q + half(1) * std_normal_rng(dim), 0);\n  }\n}\n";
        // The edited file need not be saved: only its siblings are read.
        let path = pkg.join("rw.lapis").display().to_string();
        assert_eq!(check_lapis(&path, kernel, None), vec![]);
        let ds = check_lapis(&other.join("rw.lapis").display().to_string(), kernel, None);
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!((ds[0].line, ds[0].column), (3, 17));
        assert_eq!(ds[0].message, "unknown function `half`");
        // A clash is reported in the file it is in, naming the other.
        let mine = kernel.replace(
            "  step {",
            "  functions {\n    real half(real s) {\n      return s;\n    }\n  }\n  step {",
        );
        let ds = check_lapis(&path, &mine, None);
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!((ds[0].file.as_str(), ds[0].line), (path.as_str(), 3));
        assert!(ds[0]
            .message
            .contains("already a shared function of this package"));
        assert!(ds[0]
            .message
            .contains(&format!("{}:4:3", pkg.join("common.lapis").display())));
        // An error inside a sibling's shared function is that file's.
        std::fs::write(
            pkg.join("common.lapis"),
            common.replace("0.5 * s", "0.5 * nope"),
        )
        .unwrap();
        let ds = check_lapis(&path, kernel, None);
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!(ds[0].file, pkg.join("common.lapis").display().to_string());
        assert_eq!(ds[0].line, 5);
        std::fs::write(pkg.join("common.lapis"), common).unwrap();
        // Hover / go-to-definition: the package's, then the file's own.
        let own = format!("functions {{\n  int one() {{\n    return 1;\n  }}\n}}\n{kernel}");
        let fs = shared_functions(&path, &own);
        assert_eq!(
            fs.iter()
                .map(|f| (f.name.as_str(), f.signature.as_str(), f.line, f.column))
                .collect::<Vec<_>>(),
            [
                ("half", "real half(real s)", 4, 3),
                ("one", "int one()", 2, 3)
            ]
        );
        assert_eq!(fs[0].file, pkg.join("common.lapis").display().to_string());
        assert_eq!(
            fs[0].doc.as_deref(),
            Some("Half of s.\nUsed by every walker.")
        );
        assert_eq!(
            (fs[1].file.as_str(), fs[1].doc.as_deref()),
            (path.as_str(), None)
        );
        // A functions-only file checks on its own.
        assert_eq!(
            check_lapis(
                &pkg.join("common.lapis").display().to_string(),
                common,
                None
            ),
            vec![]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// E5: `init { optimize(...) }` in the editor: its errors, and the
    /// hover data the symbol API gives for it.
    #[test]
    fn init_optimize_in_the_editor() {
        let dir = Path::new(".");
        let project = Project::current();
        let src = |init: &str| {
            format!("sampler s {{\n  kernel {{ rest : adapt(rwm()) }}\n  init {{\n    {init}\n  }}\n}}\n")
        };
        for item in crate::symbols::init_items() {
            assert_eq!(
                check_lapsampler("s.lapsampler", &src(item.example), dir, &project),
                vec![]
            );
        }
        let ds = check_lapsampler(
            "s.lapsampler",
            &src("optimize(starts = 0, on_failure = retry);"),
            dir,
            &project,
        );
        assert_eq!(
            ds.iter()
                .map(|d| (d.line, d.column, d.message.as_str()))
                .collect::<Vec<_>>(),
            [
                (4, 14, "`starts` must be a whole number >= 1, got 0"),
                (4, 26, "`on_failure = retry`: expected error or restart"),
            ]
        );
        let ds = check_lapsampler("s.lapsampler", &src("optimize(starts = )"), dir, &project);
        assert_eq!(ds.len(), 1);
        assert!(
            ds[0].message.starts_with("syntax error"),
            "{}",
            ds[0].message
        );
        let opt = &crate::symbols::init_items()[0];
        assert_eq!(opt.name, "optimize");
        assert!(opt.doc.contains("Jacobian") && opt.doc.contains("R-hat"));
        // B1: every init setting, with every word, checks; another word is
        // diagnosed at the value.
        assert!(opt.doc.contains("metric = hessian"));
        for (name, words) in crate::symbols::init_settings() {
            for w in *words {
                // The word parses; rwm() has no dense metric, which is
                // the only thing reported (rough edge 54).
                let s = src(&format!("optimize(); {name} = {w};"));
                let ds = check_lapsampler("s.lapsampler", &s, dir, &project);
                assert!(
                    ds.iter()
                        .all(|d| d.message.contains("sets a dense metric, but no kernel")),
                    "{ds:?}"
                );
            }
        }
        let ds = check_lapsampler(
            "s.lapsampler",
            &src("optimize(); metric = diag;"),
            dir,
            &project,
        );
        assert_eq!(
            ds.iter()
                .map(|d| (d.line, d.column, d.message.as_str()))
                .collect::<Vec<_>>(),
            [(
                4,
                26,
                "`metric = diag`: expected hessian (the dense metric -H^-1 at each chain's \
                 optimum, kept) or hessian_adapt (-H^-1, then adapted in warmup)"
            )]
        );
        assert!(crate::symbols::sampler_sections().contains(&"init"));
        // B1: `hessian = ...;`, every word checks; another is diagnosed at it.
        let top =
            |h: &str| format!("sampler s {{\n  kernel {{ rest : adapt(rwm()) }}\n  {h}\n}}\n");
        for set in crate::symbols::sampler_settings() {
            assert!(set.doc.contains("Experimental") && set.doc.contains("--hessian"));
            for w in set.words {
                assert_eq!(
                    check_lapsampler(
                        "s.lapsampler",
                        &top(&format!("{} = {w};", set.name)),
                        dir,
                        &project
                    ),
                    vec![]
                );
            }
        }
        let ds = check_lapsampler("s.lapsampler", &top("hessian = exact;"), dir, &project);
        assert_eq!(
            ds.iter()
                .map(|d| (d.line, d.column, d.message.as_str()))
                .collect::<Vec<_>>(),
            [(3, 13, "`hessian = exact`: expected finite-diff or autodiff")]
        );
    }

    #[test]
    fn warmup_state_in_the_editor() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../laplace-sample/tests/fixtures"
        );
        let src = std::fs::read_to_string(format!("{dir}/demcz.lapis")).unwrap();
        // The archive has no capacity (JAX step 0): a warning, at its
        // declaration, and nothing else.
        let ds = check_lapis("demcz.lapis", &src, None);
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!(ds[0].severity, Severity::Warning);
        assert!(ds[0]
            .message
            .contains("`archive` is a growable array without a capacity"));
        // @warmup on a local: at the tag.
        let k = "kernel k {\n  step {\n    real x = 1 @warmup;\n    propose(q, x);\n  }\n}\n";
        let ds = check_lapis("k.lapis", k, None);
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!((ds[0].line, ds[0].column), (3, 16));
        assert!(ds[0].message.contains("only allowed on state fields"));
        // Appending the wrong element type: at the call.
        let k = "kernel k {\n  state {\n    array[<= 10] vector[dim] a @warmup;\n  }\n  step {\n    append(a, 1.0);\n    propose(q, 0);\n  }\n}\n";
        let ds = check_lapis("k.lapis", k, None);
        assert_eq!(ds.len(), 2, "{ds:#?}");
        assert_eq!(
            (ds[0].line, ds[0].column, ds[0].severity),
            (6, 5, Severity::Error)
        );
        assert!(ds[0].message.contains("a holds vector, x is real"));
        // And it is unguarded (Q33), at the same place.
        assert_eq!(
            (ds[1].line, ds[1].column, ds[1].severity),
            (6, 5, Severity::Warning)
        );
        // A syntax slip in the new type: an error, not a crash. (Before
        // S8 the slip was `array[2]`, which is now a fixed-size array.)
        let ds = check_lapis("k.lapis", &k.replace("array[<= 10]", "array[<= ]"), None);
        assert!(
            ds.iter()
                .any(|d| d.message.starts_with("syntax error") && d.line == 3),
            "{ds:#?}"
        );
        // Q33: an unguarded write is a warning, beside any errors.
        let k = "kernel k {\n  state {\n    real s @warmup;\n  }\n  step {\n    s = 1;\n    propose(q, nope);\n  }\n}\n";
        let ds = check_lapis("k.lapis", k, None);
        assert_eq!(ds.len(), 2, "{ds:#?}");
        assert_eq!(
            (ds[0].line, ds[0].column, ds[0].severity),
            (6, 5, Severity::Warning)
        );
        assert!(ds[0].message.contains("outside `if (is_warmup)`"));
        assert_eq!((ds[1].line, ds[1].severity), (7, Severity::Error));
        // Listed and documented.
        let b = builtins();
        for (name, kind) in [
            ("is_warmup", BuiltinKind::Value),
            ("iteration", BuiltinKind::Value),
            ("append", BuiltinKind::Function),
        ] {
            let e = b.iter().find(|b| b.name == name).expect(name);
            assert_eq!(e.kind, kind, "{name}");
            assert!(e.doc.contains("Experimental") && e.needs_chain, "{name}");
        }
        let size = b.iter().find(|b| b.name == "size").unwrap();
        assert!(size.signatures.contains(&"int size(array[] T a)"));
        assert!(WARMUP_DOC.contains("frozen") && WARMUP_DOC.contains("is_warmup"));
        assert!(ARRAY_DOC.contains("append(a, x)"));
    }

    #[test]
    fn adapt_objectives_and_stat_in_the_editor() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../laplace-sample/tests/fixtures"
        );
        for f in ["ghmc.lapis", "hmc_energy.lapis"] {
            let src = std::fs::read_to_string(format!("{dir}/{f}")).unwrap();
            assert_eq!(check_lapis(f, &src, None), vec![], "{f}");
        }
        let ok = "kernel k {\n  tuning {\n    real<lower=0> h = 0.5 @adapt(step_size, stat = \"err\", target = 0.1, increases = true);\n  }\n  step {\n    stat(\"err\", h);\n    propose(q + h * std_normal_rng(dim), 0);\n  }\n}\n";
        assert_eq!(check_lapis("k.lapis", ok, None), vec![]);
        // Q24: a move() kernel adapting toward an acceptance it never reports.
        let ds = check_lapis(
            "k.lapis",
            "kernel k {\n  tuning {\n    real<lower=0> h = 0.5 @adapt(step_size, target_accept = 0.6);\n  }\n  step {\n    move(q);\n  }\n}\n",
            None,
        );
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!((ds[0].line, ds[0].column), (3, 27), "on the tag");
        assert!(ds[0].message.contains("stat(\"accept\", a)"));
        // The tagged statistic is never reported: the error is on the tag.
        let ds = check_lapis("k.lapis", &ok.replace("stat(\"err\", h);", ""), None);
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!(ds[0].line, 3);
        assert!(ds[0].message.contains("never reports stat(\"err\", ...)"));
        // A malformed string: a syntax error, not a crash.
        let ds = check_lapis(
            "k.lapis",
            &ok.replace("stat(\"err\", h)", "stat(\"err, h)"),
            None,
        );
        assert!(
            ds.iter()
                .any(|d| d.message.starts_with("syntax error") && d.line == 6),
            "{ds:#?}"
        );
        // Listed and documented.
        let b = builtins();
        let e = b.iter().find(|b| b.name == "stat").expect("stat is listed");
        assert_eq!(e.signatures, ["void stat(string name, real value)"]);
        assert_eq!(e.kind, BuiltinKind::Function);
        assert!(e.needs_chain && e.rng == "none");
        assert!(e.doc.contains("Experimental") && e.doc.contains("increases"));
        let tag = crate::symbols::adapt_tags()
            .iter()
            .find(|t| t.name == "step_size")
            .unwrap();
        assert!(tag
            .doc
            .contains("stat = \"name\", target = x, increases = true|false"));
        assert!(tag.doc.contains("shorthand"));
        assert!(tag.doc.contains("`gain = x`") && tag.doc.contains("0.25"));
        // gain is diagnosed at its value.
        let ds = check_lapis(
            "k.lapis",
            &ok.replace("increases = true", "increases = true, gain = 0"),
            None,
        );
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert!(ds[0].message.contains("gain must be a positive number"));
    }

    /// Extensions E6: `@adapt(trajectory_length)` is documented as
    /// experimental and diagnosed at the offending argument.
    #[test]
    fn trajectory_length_in_the_editor() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../laplace-sample/tests/fixtures/mclmc.lapis"
        ))
        .unwrap();
        assert!(check_lapis("mclmc.lapis", &src, None).is_empty());
        let tag = crate::symbols::adapt_tags()
            .iter()
            .find(|t| t.name == "trajectory_length")
            .expect("listed");
        assert!(tag.doc.contains("Experimental") && tag.doc.contains("l_factor"));
        assert!(tag.doc.contains("approximate (unadjusted)"));
        assert!(tag.doc.contains("laplace_trajectory_length"));
        let bad = src.replace("from = \"ess\")", "from = \"ess\", factor = 0)");
        let ds = check_lapis("mclmc.lapis", &bad, None);
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert!(ds[0].message.contains("factor must be a positive number"));
        let line = bad.lines().position(|l| l.contains("factor = 0")).unwrap() + 1;
        assert_eq!(ds[0].line, line);
        assert_eq!(
            ds[0].column,
            bad.lines().nth(line - 1).unwrap().find("0)").unwrap() + 1
        );
    }

    /// Extensions A2: `log_density_hessian` and `hessian_vector` are listed,
    /// documented as experimental, and diagnosed like any context function.
    #[test]
    fn hessian_functions_in_the_editor() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../laplace-sample/tests/fixtures"
        );
        let src = std::fs::read_to_string(format!("{dir}/smmala_softabs.lapis")).unwrap();
        assert_eq!(check_lapis("smmala_softabs.lapis", &src, None), vec![]);
        let b = builtins();
        for (name, sig) in [
            (
                "log_density_hessian",
                "tuple(real, vector[dim], matrix[dim, dim]) log_density_hessian(vector[dim] x)",
            ),
            (
                "hessian_vector",
                "tuple(real, vector[dim]) hessian_vector(vector[dim] x, vector[dim] v)",
            ),
        ] {
            let e = b.iter().find(|b| b.name == name).expect(name);
            assert_eq!(e.signatures, [sig]);
            assert_eq!(e.kind, BuiltinKind::Function);
            assert!(e.needs_chain && e.rng == "none");
            assert!(
                e.doc.contains("Experimental") && e.doc.contains("n_hess__"),
                "{name}"
            );
        }
        // wrong arity, wrong destructuring, and use in a tuning default
        let ds = check_lapis(
            "k.lapis",
            "kernel k {\n  tuning {\n    real x = hessian_vector(rep_vector(0, dim), rep_vector(0, dim)).1;\n  }\n  step {\n    (real a, vector[dim] g) = log_density_hessian(q);\n    (real b, vector[dim] w) = hessian_vector(q);\n    move(q);\n  }\n}\n",
            Some(2),
        );
        let at: Vec<usize> = ds.iter().map(|d| d.line).collect();
        assert!(
            at.contains(&3) && at.contains(&6) && at.contains(&7),
            "{ds:#?}"
        );
        assert!(
            ds.iter()
                .any(|d| d.message.contains("needs a running chain")),
            "{ds:#?}"
        );
    }

    /// C2 (E7, E11): `uses population`, its context names, and
    /// `population { }`, in the editor: one case per rule.
    #[test]
    fn population_mode_in_the_editor() {
        let k = |head: &str, body: &str| {
            format!("kernel k{head} {{\n  step {{\n    {body}\n  }}\n}}\n")
        };
        let msgs = |ds: Vec<Diagnostic>| {
            ds.into_iter()
                .map(|d| (d.line, d.column, d.severity, d.message))
                .collect::<Vec<_>>()
        };
        // Every context name reads in a population kernel.
        let read = "propose(q + 0 * (col(others, 1) + col(shared_archive, 1)) \
                    + 0 * (n_others + n_shared_archive + sum(others_lp)), 0);";
        assert_eq!(
            check_lapis("k.lapis", &k(" uses population", read), None),
            vec![]
        );
        // ...and is unknown elsewhere, with a pointer to `uses population`.
        let ds = msgs(check_lapis(
            "k.lapis",
            &k("", "propose(col(others, 1), 0);"),
            None,
        ));
        assert!(
            ds[0]
                .3
                .contains("only defined in a kernel that `uses population`"),
            "{ds:?}"
        );
        // Outside a population kernel the names stay ordinary identifiers.
        let ok = "vector[dim] others = q;\n    propose(others, 0);";
        assert_eq!(check_lapis("k.lapis", &k("", ok), None), vec![]);
        // Inside one they cannot be redeclared.
        let ds = msgs(check_lapis("k.lapis", &k(" uses population", ok), None));
        assert!(ds[0].3.contains("cannot be redeclared"), "{ds:?}");
        // `uses` is not reserved either.
        let uses = "real uses = 1;\n    propose(q * uses, 0);";
        assert_eq!(check_lapis("k.lapis", &k("", uses), None), vec![]);
        // Hover data: the population names, separately from the others.
        let pop = population_builtins();
        let names: Vec<&str> = pop.iter().map(|b| b.name).collect();
        assert_eq!(
            names,
            [
                "others",
                "others_lp",
                "n_others",
                "shared_archive",
                "n_shared_archive"
            ]
        );
        assert!(pop
            .iter()
            .all(|b| b.kind == BuiltinKind::Value && !b.doc.is_empty()));
        assert!(builtins().iter().all(|b| !names.contains(&b.name)));

        // ---- .lapsampler ----------------------------------------------------
        let dir = &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../laplace-sample/tests/fixtures/population");
        let project = Project {
            dir: dir.to_path_buf(),
            cache_root: dir.join("no-cache"),
        };
        let s = |kernel: &str, pop: &str| {
            format!("sampler s {{\n  kernel {{ rest : {kernel} }}\n{pop}}}\n")
        };
        let check = |src: &str| msgs(check_lapsampler("s.lapsampler", src, dir, &project));
        for f in ["demc", "mixed", "rwm_pop", "rwm_ordinary"] {
            let src = std::fs::read_to_string(dir.join(format!("{f}.lapsampler"))).unwrap();
            assert_eq!(check(&src), vec![], "{f}");
        }
        // Every setting and every word checks.
        let full = "  population {\n    size = 8; adapt = per_member; init_jitter = 0;\n    \
                    shared_archive { initial = 20; thin = 2; max = 50; }\n  }\n";
        assert_eq!(check(&s("adapt(./demcz.lapis)", full)), vec![]);
        for w in population_settings()[1].words {
            let p = format!("  population {{ size = 6; adapt = {w}; }}\n");
            assert_eq!(check(&s("adapt(./demc.lapis)", &p)), vec![]);
        }
        // A population kernel needs the section, at the kernel.
        let ds = check(&s("adapt(./demc.lapis)", ""));
        assert_eq!((ds[0].0, ds[0].1), (2, 25), "{ds:?}");
        assert!(ds[0].3.contains("needs a `population { size = N; }`"));
        // The section needs a population kernel.
        let ds = check(&s("rwm()", "  population { size = 8; }\n"));
        assert!(
            ds[0]
                .3
                .contains("no kernel in this sampler `uses population`"),
            "{ds:?}"
        );
        // E11: size >= 6.
        let ds = check(&s("adapt(./demc.lapis)", "  population { size = 5; }\n"));
        assert_eq!((ds[0].0, ds[0].1), (3, 16), "{ds:?}");
        assert!(ds[0].3.contains("at least 6"), "{ds:?}");
        // Settings: values, names, duplicates.
        for (p, want) in [
            (
                "size = 8; adapt = pooled;",
                "`adapt = pooled`: expected shared",
            ),
            (
                "size = 8; init_jitter = -1;",
                "`init_jitter` must be a number >= 0",
            ),
            ("size = 8; sise = 3;", "unknown population setting `sise`"),
            ("size = 8; size = 9;", "`size` is given twice"),
            (
                "size = 8; shared_archive { every = 2; }",
                "unknown shared_archive setting `every`",
            ),
            (
                "size = 8; shared_archive { } shared_archive { }",
                "`shared_archive { }` is given twice",
            ),
        ] {
            let ds = check(&s(
                "adapt(./demcz.lapis)",
                &format!("  population {{ {p} }}\n"),
            ));
            assert!(ds.iter().any(|d| d.3.contains(want)), "{p}: {ds:?}");
        }
        // Warnings: an archive nobody reads; a reader with no archive.
        let ds = check(&s(
            "adapt(./demc.lapis)",
            "  population { size = 8; shared_archive { } }\n",
        ));
        assert_eq!(ds.len(), 1, "{ds:?}");
        assert_eq!(ds[0].2, Severity::Warning);
        assert!(ds[0].3.contains("no kernel reads `shared_archive`"));
        // Rough edge 54: a reader with no archive is an error now, since
        // such a run always stops.
        let ds = check(&s("adapt(./demcz.lapis)", "  population { size = 8; }\n"));
        assert_eq!(ds[0].2, Severity::Error, "{ds:?}");
        assert!(ds[0].3.contains("has no `shared_archive { }` section"));
        // Q27: not with init { optimize }.
        let ds = check(&s(
            "adapt(./demc.lapis)",
            "  population { size = 8; }\n  init { optimize(); }\n",
        ));
        assert!(
            ds.iter()
                .any(|d| d.3.contains("cannot be combined with `population { }`")),
            "{ds:?}"
        );
        // Hover data.
        assert!(crate::symbols::sampler_sections().contains(&"population"));
        assert!(POPULATION_DOC.contains("Experimental") && SHARED_ARCHIVE_DOC.contains("Frozen"));
        let names: Vec<&str> = population_settings().iter().map(|s| s.name).collect();
        assert_eq!(names, ["size", "adapt", "init_jitter"]);
        let names: Vec<&str> = shared_archive_settings().iter().map(|s| s.name).collect();
        assert_eq!(names, ["initial", "thin", "max"]);
    }

    #[test]
    fn sampler_diagnostics_need_no_model() {
        // The shipped kernels are in laplace-sample/kernels.
        let dir = &Path::new(env!("CARGO_MANIFEST_DIR")).join("../laplace-sample");
        let project = Project {
            dir: dir.to_path_buf(),
            cache_root: dir.join("no-cache"),
        };
        let ok = "sampler s {\n  kernel {\n    block(beta) : adapt(./kernels/mala.lapis)\n    rest : nuts()\n  }\n}\n";
        assert_eq!(check_lapsampler("s.lapsampler", ok, dir, &project), vec![]);
        let bad = "sampler s {\n  kernel {\n    block(beta) : nuts(step = 1)\n    rest : frob()\n  }\n}\n";
        let ds = check_lapsampler("s.lapsampler", bad, dir, &project);
        let at: Vec<(usize, usize)> = ds.iter().map(|d| (d.line, d.column)).collect();
        assert_eq!(at, vec![(3, 24), (4, 12)], "{ds:#?}");
        assert!(
            ds[0].message.contains("nuts() has no setting `step`"),
            "{}",
            ds[0].message
        );
        assert!(
            ds[1].message.starts_with("unknown kernel `frob`"),
            "{}",
            ds[1].message
        );
    }

    /// Every symbol table `lsp-integration.md` documents is reachable from
    /// `editor`, the module editors depend on (B1's `init` and sampler
    /// tables were public in `symbols` only).
    #[test]
    fn the_documented_symbol_tables_are_in_the_editor_api() {
        let optimize: &InitItem = &init_items()[0];
        assert_eq!(optimize.name, "optimize");
        assert_eq!(init_settings()[0].0, "metric");
        let hessian: &SamplerSetting = &sampler_settings()[0];
        assert_eq!(hessian.name, "hessian");
        assert!(sampler_sections().contains(&"population"));
        assert_eq!(population_builtins().len(), 5);
        assert_eq!(population_settings()[0].name, "size");
        assert_eq!(shared_archive_settings().len(), 3);
    }
}
