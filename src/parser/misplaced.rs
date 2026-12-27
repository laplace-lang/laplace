//! Laplace syntax written where it has no meaning, which used to reach the
//! `.stan` output untouched so that only stanc complained (rough edges 4,
//! 5, 6, 17, 28):
//!
//! - spaces around `::` (`curves :: logistic(x)`), in `.laplace` and
//!   `.laplacelib` sources -- the call is not recognised with them;
//! - `lib.f(x)` for `lib::f(x)`: Stan has no such call, and reported it as
//!   "Invalid character found";
//! - `pub`, `@template` and `@macro` in a `.laplace` model, where they mean
//!   nothing: they belong in a `.laplacelib`;
//! - a near miss for `pub` in front of a `.laplacelib` function (`public`,
//!   `Pub`, `export`), which made the function private and was copied
//!   into the output.
//!
//! Lexical only, like [`crate::parser::directives`]: comments (`//` and
//! `/* */`) and strings are skipped, nothing is parsed. `pub` alone is a
//! legal Stan variable name, so it is only flagged in front of a type
//! keyword, where it can only have been meant as the laplace keyword.

use thiserror::Error;

use crate::parser::brace_match::is_ident_char;

#[derive(Debug, Error, PartialEq, Eq)]
#[error("{message}")]
pub struct Misplaced {
    pub message: String,
    pub help: String,
    /// Byte offset of the offending text.
    pub offset: usize,
}

/// Which kind of source is being checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// A `.laplace` model.
    Model,
    /// A `.laplacelib` library.
    Library,
}

/// Function return types: what may follow `pub` in a definition.
const RETURN_TYPES: &[&str] = &[
    "void",
    "int",
    "real",
    "complex",
    "vector",
    "row_vector",
    "matrix",
    "complex_vector",
    "complex_row_vector",
    "complex_matrix",
    "array",
    "tuple",
    "data",
];

/// Words someone might write for `pub`.
const NEAR_PUB: &[&str] = &["public", "Pub", "PUB", "Public", "export", "pubic"];

/// `true` for every byte that is code: not inside a comment or a string.
fn code_bytes(source: &str) -> Vec<bool> {
    let bytes = source.as_bytes();
    let mut code = vec![true; bytes.len()];
    let mut i = 0usize;
    let blank = |code: &mut Vec<bool>, from: usize, to: usize| {
        for c in &mut code[from..to.min(bytes.len())] {
            *c = false;
        }
    };
    while i < bytes.len() {
        match bytes[i] {
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                let end = source[i..].find('\n').map_or(bytes.len(), |n| i + n);
                blank(&mut code, i, end);
                i = end;
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                let end = source[i + 2..]
                    .find("*/")
                    .map_or(bytes.len(), |n| i + 2 + n + 2);
                blank(&mut code, i, end);
                i = end;
            }
            b'"' => {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] != b'"' {
                    j += if bytes[j] == b'\\' { 2 } else { 1 };
                }
                let end = (j + 1).min(bytes.len());
                blank(&mut code, i, end);
                i = end;
            }
            _ => i += 1,
        }
    }
    code
}

/// The first misplaced construct in `source`, if any.
pub fn check(source: &str, dialect: Dialect) -> Result<(), Misplaced> {
    let bytes = source.as_bytes();
    let code = code_bytes(source);
    let skip_space = |mut at: usize| {
        while at < bytes.len() && bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        at
    };
    let word_at = |at: usize| {
        let mut end = at;
        while end < bytes.len() && is_ident_char(bytes[end]) {
            end += 1;
        }
        &source[at..end]
    };

    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !code[i] {
            i += 1;
            continue;
        }
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            b':' if bytes.get(i + 1) == Some(&b':') => {
                let spaced_before = i > 0 && bytes[i - 1].is_ascii_whitespace();
                let spaced_after = bytes.get(i + 2).is_some_and(u8::is_ascii_whitespace);
                if spaced_before || spaced_after {
                    let before = source[..i].trim_end();
                    let start = before
                        .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                        .map_or(0, |p| p + 1);
                    let package = &before[start..];
                    let after = skip_space(i + 2);
                    let item = word_at(after);
                    if !package.is_empty() && !item.is_empty() {
                        return Err(Misplaced {
                            message: format!(
                                "`{package} :: {item}` has spaces around `::`, so it is not \
                                 read as a call into `{package}`"
                            ),
                            help: format!("write `{package}::{item}`, without spaces"),
                            offset: start,
                        });
                    }
                }
                i += 2;
                continue;
            }
            b'.' if i > 0 && is_ident_char(bytes[i - 1]) => {
                let start = source[..i]
                    .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .map_or(0, |p| p + 1);
                let (package, item) = (&source[start..i], word_at(i + 1));
                let is_name = |s: &str| s.starts_with(|c: char| c.is_ascii_alphabetic());
                if is_name(package)
                    && is_name(item)
                    && bytes.get(skip_space(i + 1 + item.len())) == Some(&b'(')
                {
                    return Err(Misplaced {
                        message: format!("`{package}.{item}(` is not a call into a package"),
                        help: format!("write `{package}::{item}(`"),
                        offset: start,
                    });
                }
            }
            b'@' if dialect == Dialect::Model => {
                let word = word_at(i + 1);
                if word == "template" || word == "macro" {
                    let using = if word == "template" {
                        "@use"
                    } else {
                        "@expand"
                    };
                    return Err(Misplaced {
                        message: format!("`@{word}` cannot be defined in a `.laplace` model"),
                        help: format!(
                            "a {word} is defined in a library's `.laplacelib` file and used in a \
                             model with `{using}`; move it to a library (`laplace add <lib> \
                             --path <dir>` while you work on it)"
                        ),
                        offset: i,
                    });
                }
            }
            c if is_ident_char(c) && (i == 0 || !is_ident_char(bytes[i - 1])) => {
                let word = word_at(i);
                let next = skip_space(i + word.len());
                let next_word = word_at(next);
                let before_a_type = next > i + word.len() && RETURN_TYPES.contains(&next_word);
                if dialect == Dialect::Model && word == "pub" && before_a_type {
                    return Err(Misplaced {
                        message: "`pub` has no meaning in a `.laplace` model".to_string(),
                        help: "`pub` marks what a library exports and belongs in a \
                               `.laplacelib` file; a model's own functions need no marker, \
                               so delete it"
                            .to_string(),
                        offset: i,
                    });
                }
                if dialect == Dialect::Library
                    && depth == 0
                    && NEAR_PUB.contains(&word)
                    && before_a_type
                {
                    return Err(Misplaced {
                        message: format!("`{word}` in front of a function"),
                        help: "did you mean `pub`? A `.laplacelib` function is private unless \
                               it starts with `pub`, written exactly so"
                            .to_string(),
                        offset: i,
                    });
                }
                i += word.len().max(1);
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(source: &str, dialect: Dialect) -> String {
        let e = check(source, dialect).unwrap_err();
        format!("{} | {} | {}", e.message, e.help, e.offset)
    }

    #[test]
    fn a_dotted_call_is_pointed_at_the_double_colon() {
        for dialect in [Dialect::Model, Dialect::Library] {
            let error = check("real a = lib.f(1);", dialect).unwrap_err();
            assert_eq!(error.help, "write `lib::f(`");
            assert_eq!(error.offset, 9);
        }
        for fine in ["real a = t.1 + (2.e5) + x.*(y) + 1.0;", "// see lib.f(1)\n"] {
            assert_eq!(check(fine, Dialect::Model), Ok(()), "{fine}");
        }
    }

    #[test]
    fn spaces_around_the_path_separator() {
        let src = "model {\n  y ~ normal(curves :: logistic(x), 1);\n}\n";
        let m = message(src, Dialect::Model);
        assert!(m.contains("`curves :: logistic` has spaces"), "{m}");
        assert!(m.contains("write `curves::logistic`"), "{m}");
        assert!(
            m.ends_with(&format!("| {}", src.find("curves").unwrap())),
            "{m}"
        );
        assert!(check("real f() { return a ::b(1); }", Dialect::Library).is_err());
        assert!(check("real f() { return a::b(1); }", Dialect::Library).is_ok());
        assert!(check("// a :: b\n/* c :: d */ print(\"e :: f\");", Dialect::Model).is_ok());
    }

    #[test]
    fn library_constructs_in_a_model() {
        let m = message(
            "functions {\n  pub real f(real x) { return x; }\n}\n",
            Dialect::Model,
        );
        assert!(
            m.contains("`pub` has no meaning in a `.laplace` model"),
            "{m}"
        );
        // `pub` is a legal variable name.
        assert!(check(
            "data {\n  real pub;\n}\nmodel { pub ~ normal(0, 1); }\n",
            Dialect::Model
        )
        .is_ok());
        let m = message("pub @template t($a: ident) {\n}\n", Dialect::Model);
        assert!(
            m.contains("`@template` cannot be defined in a `.laplace` model"),
            "{m}"
        );
        assert!(m.contains("`@use`"), "{m}");
        let m = message("@macro m($a: ident) : stmt in model {\n}\n", Dialect::Model);
        assert!(m.contains("`@expand`"), "{m}");
        // Fine in a library.
        assert!(check("pub real f(real x) { return x; }\n", Dialect::Library).is_ok());
    }

    #[test]
    fn a_near_miss_for_pub_in_a_library() {
        for word in ["public", "Pub"] {
            let m = message(
                &format!("{word} real f(real x) {{ return x; }}\n"),
                Dialect::Library,
            );
            assert!(m.contains("did you mean `pub`?"), "{m}");
        }
        // Inside a body it is somebody's variable.
        assert!(check(
            "real f(real x) { real public = x; return public; }\n",
            Dialect::Library
        )
        .is_ok());
    }
}
