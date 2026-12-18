//! `posterior quantities`: laplace's last block, which runs once over the
//! whole posterior instead of once per draw.
//!
//! `laplace build` splits a program with the block into two plain Stan
//! programs. Stage 1 is the model as written, without the block. Stage 2
//! takes stage 1's draws as data and runs the block once. The spec is
//! `claude-instructions/posterior_quantities.md`.
//!
//! This module holds what is independent of stage 2's contents:
//!
//! - [`check`]: where the block may be written (once, last, followed by
//!   `{`). Runs on the model's own source in `pipeline::Pass::Parse`.
//! - [`split_stages`]: removes the block from the compiled text, keeping
//!   its body for stage 2. Runs in `pipeline::Pass::SplitStages`, after
//!   every other pass, so the body arrives with `pkg::f` calls already
//!   mangled, templates expanded and higher-order functions specialized.
//!
//! Like the rest of laplace, nothing here parses Stan: the block is found
//! by the same shallow scanner as every other block.

use thiserror::Error;

use crate::codegen::GeneratedStan;
use crate::parser::blocks::{find_top_level_blocks, BlockKind};
use crate::parser::brace_match::{is_ident_char, CodeMask};

/// A `posterior quantities` block written where it cannot go.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PosteriorError {
    #[error("`posterior quantities` must be followed by `{{`")]
    Header { offset: usize },

    #[error("a program can have only one `posterior quantities` block")]
    Duplicate { offset: usize },

    #[error("`posterior quantities` must be the last block, but `{block}` comes after it")]
    NotLast { offset: usize, block: &'static str },
}

impl PosteriorError {
    /// Byte offset of the offending text in the checked source.
    pub fn offset(&self) -> usize {
        match self {
            PosteriorError::Header { offset }
            | PosteriorError::Duplicate { offset }
            | PosteriorError::NotLast { offset, .. } => *offset,
        }
    }

    pub fn help(&self) -> String {
        match self {
            PosteriorError::Header { .. } => "the block takes no options: thin the draws with \
                 `laplace posterior --thin <k>`, and get the number of draws with `size(x)` of \
                 any model variable `x`"
                .to_string(),
            PosteriorError::Duplicate { .. } => {
                "put everything into one `posterior quantities` block".to_string()
            }
            PosteriorError::NotLast { .. } => {
                "move the `posterior quantities` block to the end of the file".to_string()
            }
        }
    }
}

/// The block's body, taken out of stage 1 for stage 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PosteriorBlock {
    /// The body as compiled, between the braces: calls already mangled,
    /// template pieces already spliced in.
    pub body: String,
    /// Line of the model's own file the block was written on, if the
    /// header line came from it.
    pub source_line: Option<usize>,
}

/// Check where `posterior quantities` is written in a `.laplace` source:
/// at most once, as the last block, and always followed by `{`.
pub fn check(source: &str) -> Result<(), PosteriorError> {
    let blocks = find_top_level_blocks(source);

    // A header with anything between it and `{` (`[thin = 2]`, say) is
    // not a block to the scanner at all, so it would otherwise reach the
    // output untouched. Look for the two words outside every block.
    let mask = CodeMask::new(source);
    let bytes = source.as_bytes();
    let mut i = 0;
    while let Some(found) = source[i..].find("posterior") {
        let at = i + found;
        i = at + "posterior".len();
        let inside_block = blocks
            .iter()
            .any(|b| b.byte_range.start <= at && at < b.byte_range.end);
        let starts_word = at == 0 || !is_ident_char(bytes[at - 1]);
        let ends_word = i >= bytes.len() || !is_ident_char(bytes[i]);
        if inside_block || !starts_word || !ends_word || !mask.is_real(at) {
            continue;
        }
        let rest = source[i..].trim_start();
        let Some(after) = rest.strip_prefix("quantities") else {
            continue;
        };
        if after.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
            continue;
        }
        if !after.trim_start().starts_with('{') || !blocks.iter().any(|b| b.byte_range.start == at)
        {
            return Err(PosteriorError::Header { offset: at });
        }
    }

    let mut seen = None;
    for block in &blocks {
        if block.kind == BlockKind::PosteriorQuantities {
            if seen.is_some() {
                return Err(PosteriorError::Duplicate {
                    offset: block.byte_range.start,
                });
            }
            seen = Some(block);
        } else if seen.is_some() && block.kind != BlockKind::Library {
            return Err(PosteriorError::NotLast {
                offset: block.byte_range.start,
                block: block.kind.keyword(),
            });
        }
    }
    Ok(())
}

/// Take the `posterior quantities` block out of compiled stage 1 text.
///
/// A program without the block is left exactly as it was, byte for byte.
/// With it, the block and the blank lines before it go; anything after it
/// (a trailing comment) stays. `source_lines` is kept in step, so error
/// lines from stanc still map back to the model's own file.
pub fn split_stages(generated: &mut GeneratedStan) {
    let text = &generated.source;
    let Some(block) = find_top_level_blocks(text)
        .into_iter()
        .find(|b| b.kind == BlockKind::PosteriorQuantities)
    else {
        return;
    };

    let line_of = |byte: usize| text[..byte].matches('\n').count();
    let source_line = generated
        .source_lines
        .get(line_of(block.byte_range.start))
        .copied()
        .flatten();
    let body = text[block.body_range.clone()].to_string();

    let before = text[..block.byte_range.start].trim_end();
    let after = &text[block.byte_range.end..];
    let after_trimmed = after.trim_start();

    let mut stage1 = String::with_capacity(before.len() + after_trimmed.len() + 2);
    stage1.push_str(before);
    stage1.push('\n');
    let kept_before = before.matches('\n').count() + 1;
    let mut lines: Vec<Option<usize>> = generated.source_lines[..kept_before].to_vec();
    if !after_trimmed.is_empty() {
        stage1.push('\n');
        lines.push(None);
        stage1.push_str(after_trimmed);
        let first = line_of(text.len() - after_trimmed.len());
        let count = after_trimmed.split_inclusive('\n').count();
        lines.extend_from_slice(&generated.source_lines[first..first + count]);
    }

    generated.source = stage1;
    generated.source_lines = lines;
    generated.posterior = Some(PosteriorBlock { body, source_line });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(source: &str) -> PosteriorError {
        check(source).unwrap_err()
    }

    #[test]
    fn a_program_without_the_block_passes() {
        check("data { int N; }\nmodel { }\n").unwrap();
        // The word alone, as a Stan name, is fine.
        check("data { real posterior; }\nmodel { posterior ~ normal(0, 1); }\n").unwrap();
        // In a comment it is nothing.
        check("model { }\n// posterior quantities [thin = 2] {\n").unwrap();
    }

    #[test]
    fn the_last_block_passes() {
        check(
            "library { import stats }\nparameters { real mu; }\nmodel { }\n\
             posterior quantities {\n  real m = mean(mu);\n}\n",
        )
        .unwrap();
        // Two words split over lines, as Stan allows for `generated quantities`.
        check("model { }\nposterior\n  quantities { }\n").unwrap();
    }

    #[test]
    fn options_in_the_header_are_refused() {
        let source = "model { }\nposterior quantities [thin = 2] {\n}\n";
        let e = err(source);
        assert_eq!(e, PosteriorError::Header { offset: 10 });
        assert!(e.help().contains("laplace posterior --thin"));
        assert!(e.help().contains("size(x)"));
    }

    #[test]
    fn a_second_block_is_refused_where_it_starts() {
        let source = "model { }\nposterior quantities { }\nposterior quantities { }\n";
        assert_eq!(err(source), PosteriorError::Duplicate { offset: 35 });
    }

    #[test]
    fn a_block_after_it_is_refused() {
        let source = "model { }\nposterior quantities { }\ngenerated quantities { }\n";
        assert_eq!(
            err(source),
            PosteriorError::NotLast {
                offset: 35,
                block: "generated quantities"
            }
        );
    }

    fn generated(text: &str) -> GeneratedStan {
        GeneratedStan {
            source: text.to_string(),
            package_line_ranges: Vec::new(),
            function_files: Vec::new(),
            warnings: Vec::new(),
            source_lines: (1..=text.lines().count()).map(Some).collect(),
            source_name: "m.laplace".to_string(),
            posterior: None,
        }
    }

    #[test]
    fn a_program_without_the_block_is_unchanged() {
        let text = "data {\n  int N;\n}\n\nmodel {\n}\n";
        let mut g = generated(text);
        let before = g.clone();
        split_stages(&mut g);
        assert_eq!(g, before);
    }

    #[test]
    fn the_block_is_taken_out_with_the_blank_lines_before_it() {
        let text = "model {\n}\n\nposterior quantities {\n  real m = mean(mu);\n}\n";
        let mut g = generated(text);
        split_stages(&mut g);
        assert_eq!(g.source, "model {\n}\n");
        assert_eq!(g.source_lines, vec![Some(1), Some(2)]);
        let block = g.posterior.unwrap();
        assert_eq!(block.body, "\n  real m = mean(mu);\n");
        assert_eq!(block.source_line, Some(4));
    }

    #[test]
    fn a_trailing_comment_stays_and_keeps_its_line() {
        let text = "model {\n}\nposterior quantities {\n}\n// end\n";
        let mut g = generated(text);
        split_stages(&mut g);
        assert_eq!(g.source, "model {\n}\n\n// end\n");
        assert_eq!(g.source_lines, vec![Some(1), Some(2), None, Some(5)]);
    }
}
