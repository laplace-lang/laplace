//! `@<word>` is reserved for laplace's own constructs.
//!
//! laplace marks its additions to Stan with an `@` word: `@use`,
//! `@expand`, `@template`, `@macro`, `@wait`. Stan itself has no `@`
//! syntax, so an `@` word laplace does not recognise used to be passed
//! through to the `.stan` output untouched, and only stanc rejected it --
//! far from the line that caused it. Worse, it meant a library could ship
//! an `@` word that a later laplace wants to give a meaning (`@portable`
//! is planned), so the reservation is enforced now, in `.laplace` and
//! `.laplacelib` sources.
//!
//! Plain `.stan` package files are not checked: they are ordinary Stan,
//! passed through verbatim, exactly as for the `__` rule in
//! [`crate::parser::identifiers`]. Comments -- `//` *and* `/* */` -- and
//! string literals are skipped, so doc-comment tags (`@laplace`, `@param`,
//! Doxygen-style `/** @param x ... */`) and `print()` text are unaffected.
//! The shared [`crate::parser::brace_match::CodeMask`] does not know block
//! comments, and `@param` inside one is common in Stan code, so this
//! module scans for itself.

use thiserror::Error;

use crate::parser::brace_match::is_ident_char;

/// Every `@` word laplace gives a meaning to in `.laplace` and
/// `.laplacelib` sources. Where each one is *allowed* is checked by the
/// construct's own parser; this list only decides which words exist.
pub const KNOWN_DIRECTIVES: &[&str] = &["use", "expand", "template", "macro", "wait", "lp"];

#[derive(Debug, Error, PartialEq, Eq)]
#[error("`@{word}` is not a laplace construct")]
pub struct UnknownDirective {
    pub word: String,
    /// Byte offset of the `@`.
    pub offset: usize,
}

impl UnknownDirective {
    /// The `help:` line to print under the error.
    pub fn help(&self) -> String {
        let known = KNOWN_DIRECTIVES
            .iter()
            .map(|w| format!("`@{w}`"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "laplace reserves `@` words for its own constructs ({known}); Stan has no `@` \
             syntax, so remove it or check the spelling"
        )
    }
}

/// Reject the first `@<word>` in `source` that is not in
/// [`KNOWN_DIRECTIVES`]. An `@` not followed by an identifier is left
/// alone; it is not a directive, and stanc reports it.
pub fn check_directives(source: &str) -> Result<(), UnknownDirective> {
    match directive_uses(source)
        .into_iter()
        .find(|(word, _)| !KNOWN_DIRECTIVES.contains(word))
    {
        Some((word, offset)) => Err(UnknownDirective {
            word: word.to_string(),
            offset,
        }),
        None => Ok(()),
    }
}

/// Every `@<word>` in `source` outside comments and strings, with the
/// byte offset of its `@`, in order.
pub fn directive_uses(source: &str) -> Vec<(&str, usize)> {
    let bytes = source.as_bytes();
    let mut found = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                i = memchr_from(bytes, i + 2, b'\n').map_or(bytes.len(), |n| n + 1);
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                // An unterminated block comment runs to the end of the
                // file; stanc reports that, not this check.
                i = find_from(bytes, i + 2, b"*/").map_or(bytes.len(), |n| n + 2);
            }
            b'"' => {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] != b'"' {
                    j += if bytes[j] == b'\\' { 2 } else { 1 };
                }
                i = j + 1;
            }
            b'@' => {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len() && is_ident_char(bytes[end]) {
                    end += 1;
                }
                let word = &source[start..end];
                if !word.is_empty() && !word.starts_with(|c: char| c.is_ascii_digit()) {
                    found.push((word, i));
                }
                i = end.max(start);
            }
            _ => i += 1,
        }
    }

    found
}

fn memchr_from(bytes: &[u8], from: usize, target: u8) -> Option<usize> {
    bytes
        .get(from..)?
        .iter()
        .position(|&b| b == target)
        .map(|n| from + n)
}

fn find_from(bytes: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    bytes
        .get(from..)?
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|n| from + n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_stan_passes() {
        let source = "parameters {\n  real y;\n}\nmodel {\n  y ~ normal(0, 1);\n}\n";
        assert_eq!(check_directives(source), Ok(()));
    }

    #[test]
    fn every_known_directive_passes() {
        let source = "@use stats::ncp(theta, K);\n\
                      @template t($n: ident) { }\n\
                      @macro m($x: expr) : stmt in model { }\n\
                      model {\n  @expand stats::m(x);\n}\n\
                      functions {\n  real f(func(real) -> real g) {\n    @wait(g) r = g(1);\n    return r;\n  }\n}\n";
        assert_eq!(check_directives(source), Ok(()));
    }

    #[test]
    fn an_unknown_directive_on_a_function_is_rejected() {
        let source = "functions {\n  @portable real f(real x) {\n    return x;\n  }\n}\n";
        let err = check_directives(source).unwrap_err();
        assert_eq!(err.word, "portable");
        assert_eq!(&source[err.offset..err.offset + 9], "@portable");
    }

    #[test]
    fn a_misspelled_directive_is_rejected() {
        let err = check_directives("@uses stats::ncp(theta, K);\n").unwrap_err();
        assert_eq!(err.word, "uses");
    }

    #[test]
    fn directives_are_case_sensitive() {
        let err = check_directives("@Use stats::ncp(theta, K);\n").unwrap_err();
        assert_eq!(err.word, "Use");
    }

    #[test]
    fn doc_comment_tags_are_ignored() {
        let source = "/**\n * @laplace\n * @brief Adds one.\n * @param x A number.\n */\n\
                      // @portable is planned\nreal f(real x) {\n  return x + 1;\n}\n";
        assert_eq!(check_directives(source), Ok(()));
    }

    #[test]
    fn block_comments_are_ignored_even_with_quotes_inside() {
        let source = "/* it's a \"quote */ real f(real x) {\n  return x;\n}\n\
                      /*\n @todo later\n*/\n";
        assert_eq!(check_directives(source), Ok(()));
        // ...but code after a block comment is still checked.
        let err = check_directives("/* fine */ @portable real f();\n").unwrap_err();
        assert_eq!(err.word, "portable");
    }

    #[test]
    fn a_line_comment_ends_at_the_newline() {
        let err = check_directives("// @fine\n@bad\n").unwrap_err();
        assert_eq!(err.word, "bad");
    }

    #[test]
    fn string_literals_are_ignored() {
        let source = "model {\n  print(\"mail me@example.com\");\n}\n";
        assert_eq!(check_directives(source), Ok(()));
    }

    #[test]
    fn a_bare_at_sign_is_left_to_stanc() {
        assert_eq!(check_directives("model {\n  @ \n}\n"), Ok(()));
        assert_eq!(check_directives("model {\n  @1\n}\n"), Ok(()));
    }

    #[test]
    fn the_first_offender_is_the_one_reported() {
        let source = "@foo\n@bar\n";
        assert_eq!(check_directives(source).unwrap_err().word, "foo");
    }

    #[test]
    fn the_help_text_lists_the_known_directives() {
        let help = check_directives("@foo\n").unwrap_err().help();
        for word in KNOWN_DIRECTIVES {
            assert!(help.contains(&format!("`@{word}`")), "{help}");
        }
    }
}
