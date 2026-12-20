//! `laplace doc pkg::kernel` / `laplace sampler doc` (Phase 4.3): a kernel's
//! doc comments, its tuning values with their `@adapt` tags, and whether its
//! step ends in `propose()` or `move()`.
//!
//! Declarations are shown as the author wrote them (the source text of each
//! tuning declaration), so the doc never disagrees with the file.

use super::ast::{Expr, ExprKind, Span, Stmt};
use super::file::LapisFile;
use laplace::parser::signatures::{as_line_comments, comment_start};

/// One tuning value: its declaration (without the tag), its `@adapt` tag,
/// and its `//@param` text.
#[derive(Clone, Debug, PartialEq)]
pub struct TuningDoc {
    pub name: String,
    pub decl: String,
    pub adapt: Option<String>,
    pub doc: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KernelDoc {
    /// What the user writes: `langevin::mala`, or the file path.
    pub title: String,
    /// `langevin 0.1.0, kernels/mala.lapis`, or the file path.
    pub origin: String,
    pub brief: Option<String>,
    pub tuning: Vec<TuningDoc>,
    /// `//@param` entries naming no tuning value (shown, so nothing is lost).
    pub other_params: Vec<(String, String)>,
    /// The terminals the step can end in, in source order: `propose`, `move`.
    pub ends_in: Vec<&'static str>,
}

/// The source text from `span` to the next `;` (exclusive).
fn decl_text(source: &str, span: Span) -> String {
    let start: usize = source
        .split_inclusive('\n')
        .take(span.line.saturating_sub(1))
        .map(str::len)
        .sum::<usize>()
        + span.col.saturating_sub(1);
    let rest = &source[start.min(source.len())..];
    let text = rest.split(';').next().unwrap_or(rest);
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn collect_terminals(s: &Stmt, out: &mut Vec<&'static str>) {
    match s {
        Stmt::Expr(Expr {
            kind: ExprKind::Call { name, .. },
            ..
        }) => {
            for t in ["propose", "move"] {
                if name == t && !out.contains(&t) {
                    out.push(t);
                }
            }
        }
        Stmt::Block(b) => b.stmts.iter().for_each(|x| collect_terminals(x, out)),
        Stmt::If { then, els, .. } => {
            collect_terminals(then, out);
            if let Some(e) = els {
                collect_terminals(e, out);
            }
        }
        Stmt::For { body, .. } | Stmt::While { body, .. } => collect_terminals(body, out),
        _ => {}
    }
}

pub fn kernel_doc(file: &LapisFile, title: &str, origin: &str) -> KernelDoc {
    let k = &file.parsed;
    let docs = &k.docs;
    let tuning: Vec<TuningDoc> = k
        .tuning
        .iter()
        .map(|d| {
            let text = decl_text(&file.source, d.span);
            let (decl, adapt) = match text.split_once("@adapt") {
                Some((a, b)) => (
                    a.trim().to_string(),
                    Some(format!("@adapt{}", b.trim_end())),
                ),
                None => (text.clone(), None),
            };
            TuningDoc {
                name: d.name.clone(),
                decl,
                adapt,
                doc: docs
                    .params
                    .iter()
                    .find(|(n, _)| *n == d.name)
                    .map(|(_, t)| t.clone()),
            }
        })
        .collect();
    let other_params = docs
        .params
        .iter()
        .filter(|(n, _)| !k.tuning.iter().any(|d| &d.name == n))
        .cloned()
        .collect();
    let mut ends_in = vec![];
    if let Some(step) = &k.step {
        step.stmts
            .iter()
            .for_each(|s| collect_terminals(s, &mut ends_in));
    }
    KernelDoc {
        title: title.to_string(),
        origin: origin.to_string(),
        brief: docs.brief.clone(),
        tuning,
        other_params,
        ends_in,
    }
}

pub fn render(d: &KernelDoc) -> String {
    let mut out = format!("{}  ({})\n\n", d.title, d.origin);
    match &d.brief {
        Some(b) => out += &format!("  {b}\n\n"),
        None => out += "  (no //@brief doc comment)\n\n",
    }
    if d.tuning.is_empty() {
        out += "Tuning values: none\n\n";
    } else {
        out += "Tuning values (set as `name = value` after the kernel, e.g. in a .lapsampler):\n";
        for t in &d.tuning {
            out += &format!("  {}", t.decl);
            if let Some(a) = &t.adapt {
                out += &format!("   {a}");
            }
            out += "\n";
            if let Some(doc) = &t.doc {
                out += &format!("      {doc}\n");
            }
        }
        out += "\n";
    }
    for (n, t) in &d.other_params {
        out += &format!("  (//@param {n}: {t} -- no tuning value of that name)\n");
    }
    let step = match d.ends_in.as_slice() {
        ["propose"] => {
            "ends in propose(): a Metropolis-Hastings proposal; laplace-sample accepts or \
                        rejects it (one uniform)"
        }
        ["move"] => {
            "ends in move(): a direct move, always taken; the kernel itself must leave the \
                     target invariant"
        }
        [] => "has no propose()/move() (it does not check)",
        _ => "ends in propose() on some paths and move() on others",
    };
    out += &format!("Step: {step}.\n");
    let adapts: Vec<&str> = d
        .tuning
        .iter()
        .filter(|t| t.adapt.is_some())
        .map(|t| t.name.as_str())
        .collect();
    out += &if adapts.is_empty() {
        "Adaptation: nothing to adapt; use it without adapt().\n".to_string()
    } else {
        format!(
            "Adaptation: adapt({}) tunes {} in warmup, then freezes them.\n",
            d.title,
            adapts.join(" and ")
        )
    };
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shipped(name: &str) -> LapisFile {
        LapisFile::load(std::path::Path::new(&format!(
            "{}/../laplace-sample/kernels/{name}.lapis",
            env!("CARGO_MANIFEST_DIR")
        )))
        .unwrap()
    }

    #[test]
    fn the_shipped_mala_documents_itself() {
        let d = kernel_doc(
            &shipped("mala"),
            "langevin::mala",
            "langevin 0.1.0, kernels/mala.lapis",
        );
        assert_eq!(
            d.brief.as_deref(),
            Some("Metropolis-adjusted Langevin algorithm with a diagonal metric")
        );
        assert_eq!(d.tuning.len(), 2);
        assert_eq!(d.tuning[0].decl, "real<lower=0> eps = 1");
        assert_eq!(
            d.tuning[0].adapt.as_deref(),
            Some("@adapt(step_size, target_accept = 0.574)")
        );
        assert_eq!(
            d.tuning[0].doc.as_deref(),
            Some("Step size (adapted toward 0.574 acceptance)")
        );
        assert_eq!(
            d.tuning[1].decl,
            "vector<lower=0>[dim] m = rep_vector(1, dim)"
        );
        assert_eq!(d.tuning[1].adapt.as_deref(), Some("@adapt(metric)"));
        assert_eq!(d.ends_in, vec!["propose"]);
        let r = render(&d);
        assert!(
            r.starts_with("langevin::mala  (langevin 0.1.0, kernels/mala.lapis)\n"),
            "{r}"
        );
        assert!(r.contains("Step: ends in propose()"), "{r}");
        assert!(
            r.contains("adapt(langevin::mala) tunes eps and m in warmup"),
            "{r}"
        );
    }

    #[test]
    fn a_move_kernel_without_docs_or_tags() {
        let f = LapisFile::from_source(
            "k.lapis",
            "kernel k {\n  tuning {\n    real h = 0.1;\n  }\n  step {\n    if (h > 0) {\n      move(q);\n    } else {\n      \
             propose(q, 0);\n    }\n  }\n}\n"
                .into(),
        )
        .unwrap();
        let d = kernel_doc(&f, "k.lapis", "k.lapis");
        assert_eq!(d.ends_in, vec!["move", "propose"]);
        let r = render(&d);
        assert!(r.contains("(no //@brief doc comment)"), "{r}");
        assert!(r.contains("  real h = 0.1\n"), "{r}");
        assert!(
            r.contains("propose() on some paths and move() on others"),
            "{r}"
        );
        assert!(r.contains("nothing to adapt"), "{r}");
        let only_move = LapisFile::from_source(
            "m.lapis",
            "kernel m {\n  step {\n    move(q);\n  }\n}\n".into(),
        )
        .unwrap();
        assert!(render(&kernel_doc(&only_move, "m", "m")).contains("ends in move(): a direct move"));
    }
}

/// JAX step 7: a model package's function, for `laplace doc pkg::f`.
#[derive(Clone, Debug, PartialEq)]
pub struct FunctionDoc {
    /// `gp::gp_regression`.
    pub title: String,
    /// `gp 0.1.0, models/regression.lapis:8`.
    pub origin: String,
    /// The signature as written: `real gp_regression(vector y, real mu)`.
    pub signature: String,
    /// The comment lines right above the definition, without their `//`.
    pub doc: Vec<String>,
    pub params: Vec<String>,
}

/// The signature of the function defined at `span` in `source` (its text
/// up to the body's `{`), and the comment right above it, `//` lines or a
/// `/** ... */` block.
pub fn function_text(source: &str, span: Span) -> (String, Vec<String>) {
    let lines: Vec<&str> = source.lines().collect();
    let start: usize = source
        .split_inclusive('\n')
        .take(span.line.saturating_sub(1))
        .map(str::len)
        .sum::<usize>()
        + span.col.saturating_sub(1);
    let rest = &source[start.min(source.len())..];
    let signature = rest.split('{').next().unwrap_or(rest);
    let signature = signature.split_whitespace().collect::<Vec<_>>().join(" ");
    // `pub` is visibility, not part of the signature (as in `.laplacelib`).
    let signature = signature
        .strip_prefix("pub ")
        .map(str::to_string)
        .unwrap_or(signature);
    let end = span.line.saturating_sub(1).min(lines.len());
    let from = comment_start(&lines, end);
    let raw: Vec<String> = as_line_comments(&lines[from..end])
        .iter()
        .map(|l| l.trim().to_string())
        .collect();
    (signature, doc_lines(&raw))
}

/// S4: a function's comment, read like a `.laplacelib` doc. With
/// `// @laplace`, the tags after it; with tags but no marker, the tags;
/// with neither, the comment itself is the description (as before 0.7).
/// Returned as display lines, the brief first.
fn doc_lines(raw: &[String]) -> Vec<String> {
    let stripped = |l: &String| l.trim_start_matches('/').trim().to_string();
    let marker = raw.iter().rposition(|l| stripped(l) == "@laplace");
    let tagged = raw.iter().any(|l| {
        let t = stripped(l);
        t.starts_with('@') && t[1..].starts_with(|c: char| c.is_ascii_alphabetic())
    });
    if marker.is_none() && !tagged {
        return raw.iter().map(stripped).collect();
    }
    let from = marker.map_or(0, |m| m + 1);
    let doc = laplace::parser::signatures::doc_from_lines(&raw[from..]);
    let mut out = vec![];
    if let Some(b) = &doc.brief {
        out.push(b.clone());
    }
    if !doc.params.is_empty() {
        out.push(String::new());
        out.push("Parameters:".to_string());
        for (name, desc) in &doc.params {
            out.push(format!("  {name}  {desc}"));
        }
    }
    if let Some(r) = &doc.return_doc {
        out.push(String::new());
        out.push(format!("Returns: {r}"));
    }
    if let Some(e) = &doc.example {
        out.push(String::new());
        out.push("Example:".to_string());
        out.extend(e.lines().map(|l| format!("  {l}")));
    }
    if let Some(m) = &doc.math {
        out.push(String::new());
        out.push("Math:".to_string());
        out.extend(m.lines().map(|l| format!("  {l}")));
    }
    out
}

/// The first doc line, for a package overview.
pub fn brief(doc: &[String]) -> Option<String> {
    doc.iter().find(|l| !l.is_empty()).cloned()
}

pub fn render_function(d: &FunctionDoc) -> String {
    let mut out = format!("{}  ({})\n\n  {}\n", d.title, d.origin, d.signature);
    if d.doc.is_empty() {
        out.push_str("\n(no doc comment)\n");
    } else {
        out.push('\n');
        for l in &d.doc {
            out.push_str(l);
            out.push('\n');
        }
    }
    out.push_str(&format!(
        "\nUse it in a .lapsampler's target {{ }}, passing data and parameter names:\n  \
         log_density = {}({});\n",
        d.title,
        d.params.join(", ")
    ));
    out
}

#[cfg(test)]
mod function_tests {
    use super::*;

    #[test]
    fn a_function_keeps_its_signature_and_the_comments_above_it() {
        let src = "functions {\n  // unrelated\n\n  /// The density.\n  // Second line.\n  real f(vector y,\n         real mu) {\n    return 0;\n  }\n}\n";
        let (sig, doc) = function_text(src, Span { line: 6, col: 3 });
        assert_eq!(sig, "real f(vector y, real mu)");
        assert_eq!(doc, ["The density.", "Second line."]);
        assert_eq!(brief(&doc).as_deref(), Some("The density."));
    }

    /// S4: the same tags as a `.laplacelib` doc, with or without a space
    /// after `//`.
    #[test]
    fn a_function_doc_reads_laplacelib_tags() {
        let src = "functions {\n  // banner, not documentation\n  // @laplace\n  //@brief Logistic regression.\n  // @param X Design matrix.\n  //@param y Outcomes,\n  //   0 or 1.\n  // @return The log density.\n  // @example logistic(X, y)\n  real logistic(matrix X, array[] int y) {\n    return 0;\n  }\n}\n";
        let (_, doc) = function_text(src, Span { line: 10, col: 3 });
        assert_eq!(
            doc,
            [
                "Logistic regression.",
                "",
                "Parameters:",
                "  X  Design matrix.",
                "  y  Outcomes, 0 or 1.",
                "",
                "Returns: The log density.",
                "",
                "Example:",
                "  logistic(X, y)",
            ]
        );
        assert_eq!(brief(&doc).as_deref(), Some("Logistic regression."));
        // A `/** */` block is the same comment.
        let block = "functions {\n  /**\n   * @laplace\n   * @brief Logistic regression.\n   * @param X Design matrix.\n   * @return The log density.\n   */\n  pub real logistic(matrix X) {\n    return 0;\n  }\n}\n";
        let (sig, doc) = function_text(block, Span { line: 8, col: 3 });
        assert_eq!(sig, "real logistic(matrix X)");
        assert_eq!(
            doc,
            [
                "Logistic regression.",
                "",
                "Parameters:",
                "  X  Design matrix.",
                "",
                "Returns: The log density.",
            ]
        );
        for one_line in ["/** @brief Short. */", "/* Short. */", "/*\n  Short.\n*/"] {
            let src = format!("{one_line}\nreal f(real x) {{ return x; }}\n");
            let line = one_line.lines().count() + 1;
            let (_, doc) = function_text(&src, Span { line, col: 1 });
            assert_eq!(doc, ["Short."], "{one_line}");
        }
        // Not a comment above the function: code with a trailing note.
        let (_, doc) = function_text(
            "real g(real x) { return x; } /* g */\nreal f(real x) { return x; }\n",
            Span { line: 2, col: 1 },
        );
        assert!(doc.is_empty(), "{doc:?}");
        // Tags without the marker are read too.
        let (_, doc) = function_text(
            "// @brief Short.\nreal f(real x) { return x; }\n",
            Span { line: 2, col: 1 },
        );
        assert_eq!(doc, ["Short."]);
    }
}
