//! `pkg::func` -> `pkg__func` mangling and call-site rewriting.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use crate::parser::brace_match::{is_ident_char, CodeMask};

/// Mangle a package-qualified function name into its Stan-safe form.
pub fn mangle(package: &str, func: &str) -> String {
    format!("{package}__{func}")
}

/// The names one piece of code resolves, and what each becomes.
///
/// Every rename happens in one left-to-right pass over the original text.
/// Renaming one name after another instead lets a later rename read an
/// earlier one's output: `ap(x, f, g)` bound to `g, f` turned `f(x)` into
/// `g(x)` and then back into `f(x)`.
#[derive(Default)]
pub struct Renames<'a> {
    /// Names that stand for a function given from outside (a higher-order
    /// function's parameters). They win over the package's own names.
    bound: HashMap<&'a str, &'a str>,
    /// The package the code was written in, and the functions it defines.
    package: Option<(&'a str, HashSet<&'a str>)>,
}

impl<'a> Renames<'a> {
    /// The renames for code written inside `package`.
    pub fn in_package<S: AsRef<str>>(package: &'a str, functions: &'a [S]) -> Self {
        Renames {
            bound: HashMap::new(),
            package: Some((package, functions.iter().map(AsRef::as_ref).collect())),
        }
    }

    /// Also call `output_name` wherever `param` is called.
    pub fn bind(&mut self, param: &'a str, output_name: &'a str) {
        self.bound.insert(param, output_name);
    }

    /// Rewrite `text`: bound names, the package's own names, and
    /// `dep::func` references.
    ///
    /// `foreign` are the ranges of `text`, in order, that somebody else
    /// wrote (a caller's `expr` argument to a template or macro). Only
    /// `dep::func` is rewritten there: a plain name in it is the caller's.
    pub fn apply(&self, text: &str, foreign: &[Range<usize>]) -> String {
        let mask = CodeMask::new(text);
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len() + text.len() / 8);
        let mut cursor = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if !is_ident_char(bytes[i]) || !mask.is_real(i) {
                i += 1;
                continue;
            }
            let start = i;
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            let name = &text[start..i];

            if let Some(end) = qualified_end(text, i) {
                let func = &text[i + 2..end];
                if is_called(text, end) || in_argument_position(bytes, &mask, start, end) {
                    out.push_str(&text[cursor..start]);
                    out.push_str(&mangle(name, func));
                    cursor = end;
                }
                i = end;
                continue;
            }

            let called = is_called(text, i);
            let bound = self.bound.get(name).filter(|_| called);
            let replacement = match bound {
                Some(output) => Some(output.to_string()),
                None if foreign.iter().any(|r| r.contains(&start)) => None,
                None => self.own(text, &mask, start..i, called),
            };
            if let Some(replacement) = replacement {
                out.push_str(&text[cursor..start]);
                out.push_str(&replacement);
                cursor = i;
            }
        }
        out.push_str(&text[cursor..]);
        out
    }

    /// What the package's own name at `range` becomes, if it is one.
    fn own(
        &self,
        text: &str,
        mask: &CodeMask,
        range: Range<usize>,
        called: bool,
    ) -> Option<String> {
        let (package, functions) = self.package.as_ref()?;
        let name = &text[range.clone()];
        let defines =
            |name: &str| functions.contains(name) || defines_unnormalized(functions, name);
        let ours = if called {
            // `y ~ my(m)` is Stan's way to write `my_lpdf(y | m)`.
            defines(name)
                || (DENSITY_SUFFIXES
                    .iter()
                    .any(|suffix| functions.contains(format!("{name}{suffix}").as_str()))
                    && preceded_by_tilde(text.as_bytes(), mask, range.start))
        } else {
            defines(name) && passed_as_function(text, mask, range, functions)
        };
        ours.then(|| mangle(package, name))
    }
}

/// Suffixes Stan appends when it resolves `y ~ dist(...)`.
pub const DENSITY_SUFFIXES: [&str; 2] = ["_lpdf", "_lpmf"];

/// The function that `name` is an unnormalized form of: Stan derives
/// `my_lupdf` from `my_lpdf` and `my_lupmf` from `my_lpmf`.
pub fn normalized_density(name: &str) -> Option<String> {
    let base = |suffix: &str| name.strip_suffix(suffix).filter(|b| !b.is_empty());
    base("_lupdf")
        .map(|b| format!("{b}_lpdf"))
        .or_else(|| base("_lupmf").map(|b| format!("{b}_lpmf")))
}

fn defines_unnormalized(functions: &HashSet<&str>, name: &str) -> bool {
    normalized_density(name).is_some_and(|full| functions.contains(full.as_str()))
}

/// Prefixes of the Stan functions that take another function as an argument.
/// User-defined functions cannot, so no other call passes one.
const TAKES_A_FUNCTION: [&str; 10] = [
    "ode_",
    "dae",
    "integrate_",
    "reduce_sum",
    "map_rect",
    "algebra_solver",
    "solve_newton",
    "solve_powell",
    "laplace_marginal",
    "laplace_latent",
];

/// Whether the name at `range` is a function handed to one of Stan's own
/// higher-order functions: `rhs` in `ode_rk45(rhs, y0, ...)`.
///
/// It is the first argument, except in the `laplace_` family, whose
/// covariance function comes later and is followed by a tuple of its own
/// arguments. Anywhere else a bare name is a variable, which may share its
/// name with a function of the package.
fn passed_as_function(
    text: &str,
    mask: &CodeMask,
    range: Range<usize>,
    own_functions: &HashSet<&str>,
) -> bool {
    let bytes = text.as_bytes();
    if !in_argument_position(bytes, mask, range.start, range.end) {
        return false;
    }
    let mut depth = 0usize;
    let mut first = true;
    let mut at = range.start;
    while at > 0 {
        at -= 1;
        if !mask.is_real(at) {
            continue;
        }
        match bytes[at] {
            b')' | b']' | b'}' => depth += 1,
            b'(' if depth == 0 => break,
            b'[' | b'{' if depth == 0 => return false,
            b'(' | b'[' | b'{' => depth -= 1,
            b';' => return false,
            b',' | b'|' if depth == 0 => first = false,
            _ => {}
        }
    }
    if bytes.get(at) != Some(&b'(') {
        return false;
    }
    let mut end = at;
    while end > 0 && (bytes[end - 1].is_ascii_whitespace() || !mask.is_real(end - 1)) {
        end -= 1;
    }
    let mut start = end;
    while start > 0 && is_ident_char(bytes[start - 1]) {
        start -= 1;
    }
    let callee = &text[start..end];
    if own_functions.contains(callee) || !TAKES_A_FUNCTION.iter().any(|p| callee.starts_with(p)) {
        return false;
    }
    first
        || (callee.starts_with("laplace_") && {
            let comma = next_real(bytes, mask, range.end);
            comma.is_some_and(|c| {
                bytes[c] == b','
                    && next_real(bytes, mask, c + 1).is_some_and(|open| bytes[open] == b'(')
            })
        })
}

/// Whether `text[start..end]` is a whole argument: between `(` or `,` and
/// `,` or `)`.
fn in_argument_position(bytes: &[u8], mask: &CodeMask, start: usize, end: usize) -> bool {
    matches!(previous_real(bytes, mask, start), Some(b'(' | b','))
        && next_real(bytes, mask, end).is_some_and(|i| matches!(bytes[i], b',' | b')'))
}

/// The last byte before `at` that is neither blank nor in a comment.
fn previous_real(bytes: &[u8], mask: &CodeMask, at: usize) -> Option<u8> {
    (0..at)
        .rev()
        .find(|&i| mask.is_real(i) && !bytes[i].is_ascii_whitespace())
        .map(|i| bytes[i])
}

/// Where the first byte from `at` on that is neither blank nor in a comment is.
fn next_real(bytes: &[u8], mask: &CodeMask, at: usize) -> Option<usize> {
    (at..bytes.len()).find(|&i| mask.is_real(i) && !bytes[i].is_ascii_whitespace())
}

/// Whether a `(` follows, after optional whitespace.
fn is_called(text: &str, end: usize) -> bool {
    text[end..].trim_start().starts_with('(')
}

/// With a name ending at `end`, where `::func` after it ends.
fn qualified_end(text: &str, end: usize) -> Option<usize> {
    let after = text[end..].strip_prefix("::")?;
    let len = after.bytes().take_while(|b| is_ident_char(*b)).count();
    (len > 0).then_some(end + 2 + len)
}

/// Apply a package's own mangling to a fragment of its code that is
/// going to be emitted *outside* the package's text.
///
/// A template or macro expansion is written from a package's source but
/// lands in the model's own text, where the per-package renaming pass will
/// never see it, so the fragment has to arrive already mangled. `foreign`
/// is as in [`Renames::apply`].
pub fn mangle_fragment(
    text: &str,
    package: &str,
    functions: &[String],
    foreign: &[Range<usize>],
) -> String {
    Renames::in_package(package, functions).apply(text, foreign)
}

/// One `package::func(` call site found in a source text, or a
/// `package::func` passed as an argument (`ode_rk45(lib::rhs, ...)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualifiedCall {
    pub package: String,
    pub func: String,
    /// Byte range of the `package::func` text itself (not including the `(`).
    pub range: Range<usize>,
    /// The call is the right-hand side of a `~` distribution statement
    /// (`y ~ pkg::dist(...)`), which Stan resolves to `dist_lpdf`/`dist_lpmf`.
    pub after_tilde: bool,
}

/// Find every `identifier::identifier(` occurrence in `source`, and every
/// `identifier::identifier` that is a whole argument, ignoring matches
/// inside comments and string literals.
pub fn find_qualified_calls(source: &str) -> Vec<QualifiedCall> {
    let mask = CodeMask::new(source);
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i + 1 < bytes.len() {
        if mask.is_real(i) && bytes[i] == b':' && bytes.get(i + 1) == Some(&b':') {
            let pkg_end = i;
            let mut pkg_start = i;
            while pkg_start > 0
                && is_ident_char(bytes[pkg_start - 1])
                && mask.is_real(pkg_start - 1)
            {
                pkg_start -= 1;
            }

            let func_start = i + 2;
            let mut func_end = func_start;
            while func_end < bytes.len() && is_ident_char(bytes[func_end]) && mask.is_real(func_end)
            {
                func_end += 1;
            }

            if pkg_start < pkg_end
                && func_start < func_end
                && (is_called(source, func_end)
                    || in_argument_position(bytes, &mask, pkg_start, func_end))
            {
                out.push(QualifiedCall {
                    package: source[pkg_start..pkg_end].to_string(),
                    func: source[func_start..func_end].to_string(),
                    range: pkg_start..func_end,
                    after_tilde: preceded_by_tilde(bytes, &mask, pkg_start),
                });
                i = func_end;
                continue;
            }
        }
        i += 1;
    }

    out
}

/// Whether the last real (non-comment, non-whitespace) byte before `at` is `~`.
fn preceded_by_tilde(bytes: &[u8], mask: &CodeMask, at: usize) -> bool {
    previous_real(bytes, mask, at) == Some(b'~')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rename(source: &str, package: &str, function: &str) -> String {
        Renames::in_package(package, &[function]).apply(source, &[])
    }

    #[test]
    fn mangle_fragment_rewrites_own_names_and_dependency_calls() {
        let fragment = "  real y = helper(1) + dep::other(2);\n";
        let mangled = mangle_fragment(fragment, "stats", &["helper".to_string()], &[]);
        assert_eq!(mangled, "  real y = stats__helper(1) + dep__other(2);\n");
    }

    #[test]
    fn mangle_fragment_leaves_unknown_names_alone() {
        // A Stan built-in, or one of the model's own functions: not
        // this package's to rename.
        let fragment = "  real y = exp(1);\n";
        assert_eq!(
            mangle_fragment(fragment, "stats", &["helper".to_string()], &[]),
            fragment
        );
    }

    #[test]
    fn mangle_fragment_does_not_rename_inside_an_already_mangled_name() {
        let fragment = "stats__helper(x)";
        assert_eq!(
            mangle_fragment(fragment, "stats", &["helper".to_string()], &[]),
            fragment
        );
    }

    #[test]
    fn names_in_a_callers_text_stay_the_callers() {
        let text = "real y = shift(1) + (shift(2) + dep::f(3));";
        let foreign = text.find("(shift").unwrap()..text.len() - 1;
        assert_eq!(
            mangle_fragment(text, "lib", &["shift".to_string()], &[foreign]),
            "real y = lib__shift(1) + (shift(2) + dep__f(3));"
        );
    }

    #[test]
    fn a_covariance_function_of_stans_laplace_family_is_renamed() {
        let text = "laplace_marginal(ll, (y, k), 1, k, (k, 2))";
        let names = ["ll".to_string(), "k".to_string()];
        assert_eq!(
            mangle_fragment(text, "lib", &names, &[]),
            "laplace_marginal(lib__ll, (y, k), 1, lib__k, (k, 2))"
        );
    }

    #[test]
    fn mangle_joins_with_double_underscore() {
        assert_eq!(mangle("gps", "rbf_cov"), "gps__rbf_cov");
    }

    #[test]
    fn renames_definition_and_internal_call_site() {
        let source = "matrix rbf_cov(vector x) {\n  return rbf_cov(x);\n}\n";
        let renamed = rename(source, "gps", "rbf_cov");
        assert_eq!(
            renamed,
            "matrix gps__rbf_cov(vector x) {\n  return gps__rbf_cov(x);\n}\n"
        );
    }

    #[test]
    fn does_not_rename_substring_matches() {
        let source = "real rbf_cov_jittered(real x) {\n  return rbf_cov_jittered_helper(x);\n}\n";
        let renamed = rename(source, "gps", "rbf_cov");
        assert_eq!(renamed, source);
    }

    #[test]
    fn does_not_rename_without_trailing_paren() {
        let source = "real x = rbf_cov + 1;\n";
        let renamed = rename(source, "gps", "rbf_cov");
        assert_eq!(renamed, source);
    }

    #[test]
    fn ignores_occurrences_in_comments_and_strings() {
        let source = "// calls rbf_cov(x) in a comment\nreal y = 1; // print(\"rbf_cov(x)\")\n";
        let renamed = rename(source, "gps", "rbf_cov");
        assert_eq!(renamed, source);
    }

    #[test]
    fn find_qualified_calls_extracts_package_and_func() {
        let source = "matrix K = gps::rbf_cov(x, alpha, rho);\n";
        let calls = find_qualified_calls(source);
        assert_eq!(
            calls,
            vec![QualifiedCall {
                package: "gps".to_string(),
                func: "rbf_cov".to_string(),
                range: 11..23,
                after_tilde: false,
            }]
        );
        assert_eq!(&source[calls[0].range.clone()], "gps::rbf_cov");
    }

    #[test]
    fn find_qualified_calls_ignores_non_call_double_colons() {
        // No trailing `(` -- not a call, shouldn't match.
        let source = "gps::rbf_cov;\n";
        assert_eq!(find_qualified_calls(source), vec![]);
    }

    #[test]
    fn find_qualified_calls_ignores_comments_and_strings() {
        let source = "// gps::rbf_cov(x)\nreal y = 1; // \"gps::rbf_cov(x)\"\n";
        assert_eq!(find_qualified_calls(source), vec![]);
    }

    #[test]
    fn find_qualified_calls_marks_distribution_statements() {
        let source = "y ~ gp::marginal_normal(mu, K, sigma);\nz ~ // note\n  gp::other(1);\nreal a = gp::f(1);\n";
        let calls = find_qualified_calls(source);
        assert_eq!(
            calls.iter().map(|c| c.after_tilde).collect::<Vec<_>>(),
            vec![true, true, false]
        );
    }

    #[test]
    fn find_qualified_calls_finds_multiple_in_order() {
        let source = "gps::rbf_cov(x); splines::basis(x);\n";
        let calls = find_qualified_calls(source);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].package, "gps");
        assert_eq!(calls[1].package, "splines");
    }
}
