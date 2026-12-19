//! `.laplacetest`: a library's test files (`tests/*.laplacetest`).
//!
//! ```text
//! library {
//!   import dist            // optional: another of the package's own dependencies
//! }
//!
//! test "std_normal density at 0 matches R dnorm(0, log = TRUE)" {
//!   real x = stats::normal_lpdf_safe(0 | 0, 1);
//!   expect_near(x, -0.91893853320467274, 1e-12);
//! }
//! ```
//!
//! Only `test "<name>" { ... }` items and at most one `library { }` block are
//! allowed at the top level. A test body is opaque Stan statements, like any
//! block content: this parser finds its braces and nothing else.
//!
//! The header grammar is `[@attr ...] test "<name>" { ... }`, and every
//! `@attr` is an error today ("unknown test attribute"). That keeps the slot
//! free: a later attribute (for example `@portable`, for tests that also run
//! on a JAX backend) is then not a breaking change.

use std::ops::Range;

use thiserror::Error;

use crate::parser::brace_match::{is_ident_char, CodeMask};
use crate::parser::library_block::{parse_import_statements, ImportStatement};

/// The file extension of a library test file.
pub const LAPLACETEST_EXTENSION: &str = "laplacetest";

/// One parsed test file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestFile {
    /// The file's own `library { }` imports.
    pub imports: Vec<ImportStatement>,
    pub tests: Vec<TestCase>,
}

/// One `test "<name>" { ... }`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestCase {
    pub name: String,
    /// Byte offset of the `test` keyword.
    pub offset: usize,
    /// The body, between (not including) its braces.
    pub body: Range<usize>,
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("{message}")]
pub struct TestParseError {
    /// Byte offset the error points at.
    pub offset: usize,
    pub message: String,
    pub help: Option<String>,
}

fn error(offset: usize, message: impl Into<String>, help: Option<&str>) -> TestParseError {
    TestParseError {
        offset,
        message: message.into(),
        help: help.map(str::to_string),
    }
}

/// Rough edge 39: templates and macros cannot be used in a test yet.
pub const NO_TEMPLATES_YET: &str = "templates and macros cannot be used in a test yet";
/// The help for [`NO_TEMPLATES_YET`].
pub const NO_TEMPLATES_HELP: &str =
    "a test body runs inside one `{ }` scope in `transformed data`, where `@use` and \
     `@expand` have no place to expand to; build a small model that uses them instead \
     (`laplace build --validate`). Coverage counts functions only";

const SHAPE_HELP: &str =
    "a .laplacetest file holds `test \"<name>\" { ... }` items and at most one `library { }` block";

/// Parse a `.laplacetest` file.
pub fn parse(source: &str) -> Result<TestFile, TestParseError> {
    let mask = CodeMask::new(source);
    let bytes = source.as_bytes();
    let mut imports: Option<Vec<ImportStatement>> = None;
    let mut tests = Vec::new();
    let mut i = 0usize;

    loop {
        i = skip_trivia(bytes, i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'@' {
            let end = ident_end(bytes, i + 1);
            let word = &source[i + 1..end];
            if matches!(word, "use" | "expand") {
                return Err(error(
                    i,
                    NO_TEMPLATES_YET.to_string(),
                    Some(NO_TEMPLATES_HELP),
                ));
            }
            return Err(error(
                i,
                format!("unknown test attribute `@{word}`"),
                Some("no test attributes exist yet; write `test \"<name>\" { ... }`"),
            ));
        }
        let end = ident_end(bytes, i);
        let word = &source[i..end];
        match word {
            "library" => {
                if imports.is_some() {
                    return Err(error(i, "a second `library { }` block", Some(SHAPE_HELP)));
                }
                let open = skip_trivia(bytes, end);
                if bytes.get(open) != Some(&b'{') {
                    return Err(error(open, "expected `{` after `library`", None));
                }
                let close = mask
                    .match_closing_brace(source, open)
                    .ok_or_else(|| error(i, "this `library {` is never closed", None))?;
                let parsed = parse_import_statements(&source[open + 1..close])
                    .map_err(|e| error(i, e.to_string(), None))?;
                imports = Some(parsed);
                i = close + 1;
            }
            "test" => {
                let quote = skip_trivia(bytes, end);
                if bytes.get(quote) != Some(&b'"') {
                    return Err(error(
                        quote,
                        "expected the test's name, as a string, after `test`",
                        Some("write `test \"what it checks\" { ... }`"),
                    ));
                }
                let name_end = source[quote + 1..]
                    .find(['"', '\n'])
                    .map(|n| quote + 1 + n)
                    .filter(|&n| bytes[n] == b'"')
                    .ok_or_else(|| {
                        error(
                            quote,
                            "the test name's string is not closed on its line",
                            None,
                        )
                    })?;
                let name = &source[quote + 1..name_end];
                if name.trim().is_empty() {
                    return Err(error(quote, "a test name cannot be empty", None));
                }
                if name.contains('\\') {
                    return Err(error(
                        quote,
                        "a test name cannot contain `\\`",
                        Some("test names are plain text; escapes are not supported"),
                    ));
                }
                let open = skip_trivia(bytes, name_end + 1);
                if bytes.get(open) != Some(&b'{') {
                    return Err(error(
                        open,
                        format!("expected `{{` to open the body of test \"{name}\""),
                        None,
                    ));
                }
                let close = mask.match_closing_brace(source, open).ok_or_else(|| {
                    error(
                        i,
                        format!("the body of test \"{name}\" is never closed"),
                        None,
                    )
                })?;
                tests.push(TestCase {
                    name: name.to_string(),
                    offset: i,
                    body: open + 1..close,
                });
                i = close + 1;
            }
            _ => {
                let shown = if word.is_empty() {
                    source[i..]
                        .chars()
                        .next()
                        .map(String::from)
                        .unwrap_or_default()
                } else {
                    word.to_string()
                };
                return Err(error(
                    i,
                    format!("expected `test` or `library`, found `{shown}`"),
                    Some(SHAPE_HELP),
                ));
            }
        }
    }

    Ok(TestFile {
        imports: imports.unwrap_or_default(),
        tests,
    })
}

/// Skip whitespace, `//` comments and `/* */` comments.
fn skip_trivia(bytes: &[u8], mut i: usize) -> usize {
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes[i..].starts_with(b"//") {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if bytes[i..].starts_with(b"/*") {
            i += 2;
            while i < bytes.len() && !bytes[i..].starts_with(b"*/") {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            return i;
        }
    }
}

fn ident_end(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && is_ident_char(bytes[i]) {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASIC: &str = r#"// Tests for stats.
library {
  import dist
}

/* a block comment */
test "density at 0" {
  real x = stats::f(0);
  expect_near(x, 1, 1e-12);
}

test "a } in a comment or a string does not end the body" {
  // }
  print("}");
}
"#;

    #[test]
    fn a_file_with_imports_and_tests_parses() {
        let file = parse(BASIC).unwrap();
        assert_eq!(file.imports.len(), 1);
        assert_eq!(file.imports[0].name, "dist");
        assert_eq!(file.tests.len(), 2);
        assert_eq!(file.tests[0].name, "density at 0");
        assert_eq!(
            &BASIC[file.tests[0].body.clone()],
            "\n  real x = stats::f(0);\n  expect_near(x, 1, 1e-12);\n"
        );
        assert_eq!(
            &BASIC[file.tests[0].offset..file.tests[0].offset + 4],
            "test"
        );
        assert!(BASIC[file.tests[1].body.clone()].contains("print(\"}\");"));
    }

    #[test]
    fn a_comment_only_file_has_no_tests() {
        let file = parse("// test \"later\" {\n// }\n").unwrap();
        assert!(file.tests.is_empty());
        assert!(file.imports.is_empty());
        assert!(parse("").unwrap().tests.is_empty());
    }

    #[test]
    fn a_one_line_test_parses() {
        let source = r#"test "one line" { expect_true(1); }"#;
        let file = parse(source).unwrap();
        assert_eq!(&source[file.tests[0].body.clone()], " expect_true(1); ");
    }

    #[test]
    fn an_attribute_before_a_test_is_reserved() {
        let err = parse("@portable test \"x\" { }").unwrap_err();
        assert_eq!(err.message, "unknown test attribute `@portable`");
        assert_eq!(err.offset, 0);
    }

    #[test]
    fn anything_else_at_the_top_level_is_an_error() {
        for (source, expected) in [
            ("functions { }", "found `functions`"),
            ("real x = 1;", "found `real`"),
            ("{ }", "found `{`"),
            ("library { }\nlibrary { }", "a second `library { }` block"),
            ("test { }", "expected the test's name"),
            ("test \"\" { }", "cannot be empty"),
            ("test \"a\\b\" { }", "cannot contain"),
            ("test \"open\n\" { }", "not closed on its line"),
            (
                "test \"x\" ;",
                "expected `{` to open the body of test \"x\"",
            ),
            ("test \"x\" {", "never closed"),
        ] {
            let err = parse(source).unwrap_err();
            assert!(
                err.message.contains(expected),
                "{source:?}: {}",
                err.message
            );
        }
    }

    #[test]
    fn an_error_points_at_the_offending_item() {
        let source = "test \"ok\" { }\n\nreal x;\n";
        let err = parse(source).unwrap_err();
        assert_eq!(&source[err.offset..err.offset + 4], "real");
    }
}
