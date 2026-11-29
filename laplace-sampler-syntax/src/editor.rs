//! Library API for editor support: parse and check `.lapkernel` and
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
//! use laplace_sampler_syntax::editor::{check_lapkernel, Severity};
//! let ds = check_lapkernel("k.lapkernel", "kernel k {\n  step {\n    move(nope);\n  }\n}\n", None);
//! assert_eq!(ds.len(), 1);
//! assert_eq!((ds[0].line, ds[0].column, ds[0].severity), (3, 10, Severity::Error));
//! assert_eq!(ds[0].message, "unknown name `nope`");
//! ```

use std::path::Path;

use crate::lapkernel::builtins::Registry;
use crate::lapkernel::{check, parse, LapError};
use crate::lapsampler::SamplerFile;
pub use crate::libraries::Project;
pub use crate::symbols::{
    adapt_tags, builtins, combinators, kernel_index, AdaptTag, Builtin, BuiltinKind, Combinator,
    KernelEntry, KernelOrigin, KernelSetting, ADAPT_DOC, ARRAY_DOC, WARMUP_DOC,
};

/// How bad a diagnostic is. An [`Severity::Error`] means `laplace sample`
/// would refuse the file. A [`Severity::Warning`] means it runs but
/// something looks wrong; the one warning today (experimental, Q33) is a
/// write to a `@warmup` state field outside `if (is_warmup)`.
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
    /// `<package>/kernels/<name>.lapkernel`, a local one by its path).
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

/// Parse and check one `.lapkernel`. `dim` is the size of the block the
/// kernel will update, if known (it only sharpens size checks); pass
/// `None` in an editor. Sorted by position; empty means the kernel checks.
pub fn check_lapkernel(path: &str, source: &str, dim: Option<usize>) -> Vec<Diagnostic> {
    let parsed = match parse::parse(path, source) {
        Ok(p) => p,
        // A syntax error stops parsing: there is exactly one.
        Err(e) => return vec![e.into()],
    };
    let (result, warnings) =
        check::check_with_warnings(path, &parsed, &[], dim, &Registry::standard());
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

/// Parse and check one `.lapsampler`: syntax, structure, run settings,
/// built-in kernels and their settings, local `.lapkernel` files (read
/// from disk, relative to `dir`, and checked), library kernels (`import`
/// resolved in `project`'s laplace.lock, as `laplace sample` does), the
/// `adapt()` contracts. Block coverage needs a model and is not checked.
/// Sorted by file and position; empty means the file checks.
pub fn check_lapsampler(
    path: &str,
    source: &str,
    dir: &Path,
    project: &Project,
) -> Vec<Diagnostic> {
    match SamplerFile::from_source_in(path, source.to_string(), dir, project) {
        Ok(_) => vec![],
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
            "/../laplace-sample/kernels/mala.lapkernel"
        ))
        .unwrap();
        assert_eq!(check_lapkernel("mala.lapkernel", &src, None), vec![]);
    }

    #[test]
    fn kernel_syntax_and_check_errors_carry_positions() {
        let ds = check_lapkernel(
            "k.lapkernel",
            "kernel k {\n  step {\n    move(q)\n  }\n}\n",
            None,
        );
        assert_eq!(ds.len(), 1);
        assert_eq!(
            (ds[0].file.as_str(), ds[0].line, ds[0].column),
            ("k.lapkernel", 4, 3)
        );
        assert!(
            ds[0].message.starts_with("syntax error"),
            "{}",
            ds[0].message
        );

        let ds = check_lapkernel(
            "k.lapkernel",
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
            let src = std::fs::read_to_string(format!("{dir}/{f}.lapkernel")).unwrap();
            assert_eq!(
                check_lapkernel(&format!("{f}.lapkernel"), &src, None),
                vec![],
                "{f}"
            );
        }
        // a non-square dense metric, and the dense context used as a vector
        let ds = check_lapkernel(
            "k.lapkernel",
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
        let ds = check_lapkernel(
            "k.lapkernel",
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
        let ds = check_lapkernel(
            "k.lapkernel",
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
    #[test]
    fn warmup_state_in_the_editor() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../laplace-sample/tests/fixtures"
        );
        let src = std::fs::read_to_string(format!("{dir}/demcz.lapkernel")).unwrap();
        assert_eq!(check_lapkernel("demcz.lapkernel", &src, None), vec![]);
        // @warmup on a local: at the tag.
        let k = "kernel k {\n  step {\n    real x = 1 @warmup;\n    propose(q, x);\n  }\n}\n";
        let ds = check_lapkernel("k.lapkernel", k, None);
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!((ds[0].line, ds[0].column), (3, 16));
        assert!(ds[0].message.contains("only allowed on state fields"));
        // Appending the wrong element type: at the call.
        let k = "kernel k {\n  state {\n    array[] vector[dim] a @warmup;\n  }\n  step {\n    append(a, 1.0);\n    propose(q, 0);\n  }\n}\n";
        let ds = check_lapkernel("k.lapkernel", k, None);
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
        // A syntax slip in the new type: an error, not a crash.
        let ds = check_lapkernel("k.lapkernel", &k.replace("array[]", "array[2]"), None);
        assert!(
            ds.iter()
                .any(|d| d.message.starts_with("syntax error") && d.line == 3),
            "{ds:#?}"
        );
        // Q33: an unguarded write is a warning, beside any errors.
        let k = "kernel k {\n  state {\n    real s @warmup;\n  }\n  step {\n    s = 1;\n    propose(q, nope);\n  }\n}\n";
        let ds = check_lapkernel("k.lapkernel", k, None);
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
        for f in ["ghmc.lapkernel", "hmc_energy.lapkernel"] {
            let src = std::fs::read_to_string(format!("{dir}/{f}")).unwrap();
            assert_eq!(check_lapkernel(f, &src, None), vec![], "{f}");
        }
        let ok = "kernel k {\n  tuning {\n    real<lower=0> h = 0.5 @adapt(step_size, stat = \"err\", target = 0.1, increases = true);\n  }\n  step {\n    stat(\"err\", h);\n    propose(q + h * std_normal_rng(dim), 0);\n  }\n}\n";
        assert_eq!(check_lapkernel("k.lapkernel", ok, None), vec![]);
        // Q24: a move() kernel adapting toward an acceptance it never reports.
        let ds = check_lapkernel(
            "k.lapkernel",
            "kernel k {\n  tuning {\n    real<lower=0> h = 0.5 @adapt(step_size, target_accept = 0.6);\n  }\n  step {\n    move(q);\n  }\n}\n",
            None,
        );
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!((ds[0].line, ds[0].column), (3, 27), "on the tag");
        assert!(ds[0].message.contains("stat(\"accept\", a)"));
        // The tagged statistic is never reported: the error is on the tag.
        let ds = check_lapkernel("k.lapkernel", &ok.replace("stat(\"err\", h);", ""), None);
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert_eq!(ds[0].line, 3);
        assert!(ds[0].message.contains("never reports stat(\"err\", ...)"));
        // A malformed string: a syntax error, not a crash.
        let ds = check_lapkernel(
            "k.lapkernel",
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
        let ds = check_lapkernel(
            "k.lapkernel",
            &ok.replace("increases = true", "increases = true, gain = 0"),
            None,
        );
        assert_eq!(ds.len(), 1, "{ds:#?}");
        assert!(ds[0].message.contains("gain must be a positive number"));
    }

    /// Extensions A2: `log_density_hessian` and `hessian_vector` are listed,
    /// documented as experimental, and diagnosed like any context function.
    #[test]
    fn hessian_functions_in_the_editor() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../laplace-sample/tests/fixtures"
        );
        let src = std::fs::read_to_string(format!("{dir}/smmala_softabs.lapkernel")).unwrap();
        assert_eq!(
            check_lapkernel("smmala_softabs.lapkernel", &src, None),
            vec![]
        );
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
        let ds = check_lapkernel(
            "k.lapkernel",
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

    #[test]
    fn sampler_diagnostics_need_no_model() {
        // The shipped kernels are in laplace-sample/kernels.
        let dir = &Path::new(env!("CARGO_MANIFEST_DIR")).join("../laplace-sample");
        let project = Project {
            dir: dir.to_path_buf(),
            cache_root: dir.join("no-cache"),
        };
        let ok = "sampler s {\n  kernel {\n    block(beta) : adapt(./kernels/mala.lapkernel)\n    rest : nuts()\n  }\n}\n";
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
}
