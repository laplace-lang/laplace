//! Finds the `library { }` block in a `.laplace` source file and extracts its
//! `import` statements. Everything outside the block is left untouched here;
//! codegen (Task 4) is responsible for actually deleting the block from the
//! final output, using the byte range this module reports.

use std::ops::Range;

use thiserror::Error;

/// One `import` statement inside a `library { }` block, e.g. `import gps` or
/// `import gps@1.0.0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportStatement {
    pub name: String,
    pub version: Option<String>,
}

/// Does `import pkg@pinned` agree with the version the lock pins? Shared
/// by every dialect with a `library { }` block (`.laplace`, `.lapsampler`,
/// `.lapis`): the pin is an assertion, never a way to choose a version.
pub fn pin_matches(pinned: &str, locked: &str) -> bool {
    match (
        semver::Version::parse(pinned),
        semver::Version::parse(locked),
    ) {
        (Ok(a), Ok(b)) => a == b,
        _ => pinned == locked,
    }
}

/// A parsed `library { }` block: its imports, and the byte range it occupies
/// in the source (including the `library` keyword and both braces).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryBlock {
    pub imports: Vec<ImportStatement>,
    pub byte_range: Range<usize>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum LibraryBlockError {
    #[error("`library {{` block opened at byte {start} is never closed with a matching `}}`")]
    UnclosedBlock { start: usize },

    #[error(
        "a second `library {{ }}` block, on line {line} (the first is on line {first})\n  help: \
         a model has one `library {{ }}` block; move these imports into the first one"
    )]
    SecondBlock { line: usize, first: usize },

    #[error(
        "malformed import statement `{statement}`: expected `import <name>` or `import <name>@<version>`"
    )]
    MalformedImport { statement: String },

    #[error("`{name}` is imported twice\n  help: delete one of the two `import {name}` lines")]
    DuplicateImport { name: String },

    #[error("import statement `{statement}` has no package name")]
    EmptyPackageName { statement: String },

    #[error(
        "invalid package name in `{statement}`: {}",
        crate::manifest::PACKAGE_NAME_RULE
    )]
    InvalidPackageName { statement: String },

    #[error(
        "invalid version in `{statement}`: a pinned import names one exact version, \
         e.g. `import {name}@1.2.0`"
    )]
    InvalidVersion { statement: String, name: String },
}

/// Find the `library { }` block in `source`, if present, and parse its imports.
///
/// Returns `Ok(None)` if the source contains no `library { ... }` block at all
/// (e.g. the bare word `library` appears in a comment but is never followed by
/// a brace). Does not inspect anything outside the block.
pub fn parse_library_block(source: &str) -> Result<Option<LibraryBlock>, LibraryBlockError> {
    let Some((keyword_start, open_brace)) = find_library_block_header(source) else {
        return Ok(None);
    };
    // Rough edge 3: a second block used to be copied into the output.
    let libraries: Vec<_> = crate::parser::blocks::find_top_level_blocks(source)
        .into_iter()
        .filter(|b| b.kind == crate::parser::blocks::BlockKind::Library)
        .collect();
    if let [first, second, ..] = libraries.as_slice() {
        let line = |at: usize| source[..at].matches('\n').count() + 1;
        return Err(LibraryBlockError::SecondBlock {
            line: line(second.byte_range.start),
            first: line(first.byte_range.start),
        });
    }

    let close_brace =
        find_matching_brace(source, open_brace).ok_or(LibraryBlockError::UnclosedBlock {
            start: keyword_start,
        })?;

    let body = &source[open_brace + 1..close_brace];
    let imports = parse_import_statements(body)?;

    Ok(Some(LibraryBlock {
        imports,
        byte_range: keyword_start..close_brace + 1,
    }))
}

/// Locate a `library` keyword (as a whole word) that is followed, possibly
/// after whitespace, by `{`. Returns `(keyword_start, open_brace_index)`.
fn find_library_block_header(source: &str) -> Option<(usize, usize)> {
    let bytes = source.as_bytes();
    let mut search_from = 0;
    while let Some(rel) = source[search_from..].find("library") {
        let start = search_from + rel;
        let end = start + "library".len();
        let is_whole_word = (start == 0 || !is_ident_char(bytes[start - 1]))
            && (end == bytes.len() || !is_ident_char(bytes[end]));

        if is_whole_word {
            let after = &source[end..];
            let trimmed = after.trim_start();
            if trimmed.starts_with('{') {
                let open_brace = end + (after.len() - trimmed.len());
                return Some((start, open_brace));
            }
        }

        search_from = end;
    }
    None
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Given the index of an opening `{`, find the index of its matching `}`.
fn find_matching_brace(source: &str, open_brace: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (i, c) in source[open_brace..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open_brace + i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse the *body* of a `library { }` block (the text between the braces)
/// into its import statements.
///
/// Exposed separately from [`parse_library_block`] so the `.laplacelib`
/// dialect can reuse exactly this logic on a block it located itself --
/// import syntax must never diverge between the two source dialects.
pub fn parse_import_statements(body: &str) -> Result<Vec<ImportStatement>, LibraryBlockError> {
    let mut imports = Vec::new();
    for statement in split_statements(body) {
        let statement = statement.trim();
        if statement.is_empty() {
            continue;
        }
        let import = parse_one_import(statement)?;
        // Rough edge 7: a repeated import used to surface as "two
        // different packages named ... were handed to codegen".
        if imports
            .iter()
            .any(|i: &ImportStatement| i.name == import.name)
        {
            return Err(LibraryBlockError::DuplicateImport { name: import.name });
        }
        imports.push(import);
    }
    Ok(imports)
}

/// Split the block body into individual statements on line comments,
/// newlines, and semicolons (imports may be one-per-line or `;`-separated).
fn split_statements(body: &str) -> Vec<String> {
    body.lines()
        .map(strip_line_comment)
        .flat_map(|line| line.split(';').map(str::to_string).collect::<Vec<_>>())
        .collect()
}

fn strip_line_comment(line: &str) -> String {
    match line.find("//") {
        Some(idx) => line[..idx].to_string(),
        None => line.to_string(),
    }
}

fn parse_one_import(statement: &str) -> Result<ImportStatement, LibraryBlockError> {
    let Some(rest) = statement.strip_prefix("import") else {
        return Err(LibraryBlockError::MalformedImport {
            statement: statement.to_string(),
        });
    };

    // Reject e.g. `importgps`, where "import" only matched as a prefix of a
    // longer identifier rather than as the keyword.
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return Err(LibraryBlockError::MalformedImport {
            statement: statement.to_string(),
        });
    }

    let rest = rest.trim();
    if rest.is_empty() {
        return Err(LibraryBlockError::EmptyPackageName {
            statement: statement.to_string(),
        });
    }

    let (name, version) = match rest.split_once('@') {
        Some((name, version)) => (name.trim(), Some(version.trim())),
        None => (rest, None),
    };

    if name.is_empty() {
        return Err(LibraryBlockError::EmptyPackageName {
            statement: statement.to_string(),
        });
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(LibraryBlockError::MalformedImport {
            statement: statement.to_string(),
        });
    }
    if !crate::manifest::is_valid_package_name(name) {
        return Err(LibraryBlockError::InvalidPackageName {
            statement: statement.to_string(),
        });
    }
    if let Some(version) = version {
        if version.is_empty() {
            return Err(LibraryBlockError::MalformedImport {
                statement: statement.to_string(),
            });
        }
        if semver::Version::parse(version).is_err() {
            return Err(LibraryBlockError::InvalidVersion {
                statement: statement.to_string(),
                name: name.to_string(),
            });
        }
    }

    Ok(ImportStatement {
        name: name.to_string(),
        version: version.map(str::to_string),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_import_written_twice_is_an_error() {
        let src = "library {\n  import curves\n  import curves\n}\n";
        assert_eq!(
            parse_library_block(src).unwrap_err(),
            LibraryBlockError::DuplicateImport {
                name: "curves".to_string()
            }
        );
    }

    #[test]
    fn a_second_library_block_is_an_error() {
        let src = "library {\n  import a\n}\ndata { }\nlibrary {\n  import b\n}\n";
        assert_eq!(
            parse_library_block(src).unwrap_err(),
            LibraryBlockError::SecondBlock { line: 5, first: 1 }
        );
        // One in a comment does not count.
        let src = "library {\n  import a\n}\n// library { import b }\n";
        assert!(parse_library_block(src).is_ok());
    }

    #[test]
    fn no_library_block_returns_none() {
        let source = "data {\n  int n;\n}\nmodel {\n}\n";
        assert_eq!(parse_library_block(source).unwrap(), None);
    }

    #[test]
    fn library_word_in_comment_without_brace_is_ignored() {
        let source = "// library note: nothing here\ndata {}\n";
        assert_eq!(parse_library_block(source).unwrap(), None);
    }

    #[test]
    fn identifier_containing_library_is_not_matched() {
        let source = "mylibrary { import gps }\n";
        assert_eq!(parse_library_block(source).unwrap(), None);
    }

    #[test]
    fn empty_library_block() {
        let source = "library {}\ndata {}\n";
        let block = parse_library_block(source).unwrap().unwrap();
        assert!(block.imports.is_empty());
        assert_eq!(&source[block.byte_range.clone()], "library {}");
    }

    #[test]
    fn multiple_imports() {
        let source = "library {\n  import gps\n  import splines\n  import utils\n}\n";
        let block = parse_library_block(source).unwrap().unwrap();
        assert_eq!(
            block.imports,
            vec![
                ImportStatement {
                    name: "gps".into(),
                    version: None
                },
                ImportStatement {
                    name: "splines".into(),
                    version: None
                },
                ImportStatement {
                    name: "utils".into(),
                    version: None
                },
            ]
        );
    }

    #[test]
    fn pinned_and_unpinned_mixed() {
        let source = "library {\n  import gps@1.0.0\n  import utils\n  import splines@0.3.1\n}\n";
        let block = parse_library_block(source).unwrap().unwrap();
        assert_eq!(
            block.imports,
            vec![
                ImportStatement {
                    name: "gps".into(),
                    version: Some("1.0.0".into())
                },
                ImportStatement {
                    name: "utils".into(),
                    version: None
                },
                ImportStatement {
                    name: "splines".into(),
                    version: Some("0.3.1".into())
                },
            ]
        );
    }

    #[test]
    fn semicolon_separated_imports_on_one_line() {
        let source = "library { import gps@1.0.0; import utils; }\n";
        let block = parse_library_block(source).unwrap().unwrap();
        assert_eq!(
            block.imports,
            vec![
                ImportStatement {
                    name: "gps".into(),
                    version: Some("1.0.0".into())
                },
                ImportStatement {
                    name: "utils".into(),
                    version: None
                },
            ]
        );
    }

    #[test]
    fn comment_inside_library_block_is_stripped() {
        let source = "library {\n  import gps // pinned later\n  import utils\n}\n";
        let block = parse_library_block(source).unwrap().unwrap();
        assert_eq!(
            block.imports,
            vec![
                ImportStatement {
                    name: "gps".into(),
                    version: None
                },
                ImportStatement {
                    name: "utils".into(),
                    version: None
                },
            ]
        );
    }

    #[test]
    fn byte_range_covers_full_block_for_deletion() {
        let source = "functions {}\nlibrary {\n  import gps\n}\ndata {}\n";
        let block = parse_library_block(source).unwrap().unwrap();
        assert_eq!(
            &source[block.byte_range.clone()],
            "library {\n  import gps\n}"
        );
    }

    #[test]
    fn missing_closing_brace_is_an_error() {
        let source = "library {\n  import gps\ndata {\n  int n;\n}\n";
        let err = parse_library_block(source).unwrap_err();
        assert_eq!(err, LibraryBlockError::UnclosedBlock { start: 0 });
    }

    #[test]
    fn malformed_import_missing_import_keyword() {
        let source = "library {\n  gps\n}\n";
        let err = parse_library_block(source).unwrap_err();
        assert_eq!(
            err,
            LibraryBlockError::MalformedImport {
                statement: "gps".to_string()
            }
        );
    }

    #[test]
    fn malformed_import_concatenated_keyword() {
        let source = "library {\n  importgps\n}\n";
        let err = parse_library_block(source).unwrap_err();
        assert_eq!(
            err,
            LibraryBlockError::MalformedImport {
                statement: "importgps".to_string()
            }
        );
    }

    #[test]
    fn malformed_import_empty_package_name() {
        let source = "library {\n  import\n}\n";
        let err = parse_library_block(source).unwrap_err();
        assert_eq!(
            err,
            LibraryBlockError::EmptyPackageName {
                statement: "import".to_string()
            }
        );
    }

    #[test]
    fn hyphenated_package_name_is_rejected_with_the_naming_rule() {
        let source = "library {\n  import laplace-splines\n}\n";
        let err = parse_library_block(source).unwrap_err();
        assert_eq!(
            err,
            LibraryBlockError::InvalidPackageName {
                statement: "import laplace-splines".to_string()
            }
        );
        assert!(err.to_string().contains("start with a letter"), "{err}");
    }

    #[test]
    fn pinned_version_must_be_an_exact_semver_version() {
        let source = "library {\n  import splines@not-a-version\n}\n";
        let err = parse_library_block(source).unwrap_err();
        assert_eq!(
            err,
            LibraryBlockError::InvalidVersion {
                statement: "import splines@not-a-version".to_string(),
                name: "splines".to_string(),
            }
        );
    }

    #[test]
    fn malformed_import_empty_version() {
        let source = "library {\n  import gps@\n}\n";
        let err = parse_library_block(source).unwrap_err();
        assert_eq!(
            err,
            LibraryBlockError::MalformedImport {
                statement: "import gps@".to_string()
            }
        );
    }
}
