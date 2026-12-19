//! Stage 2: the `posterior quantities` block as a plain Stan program that
//! reads stage 1's draws as data and runs once.
//!
//! ```stan
//! // stage 2 of model.laplace: the `posterior quantities` block, run once
//! // with stage 1's draws as data (see `laplace posterior`)
//! functions { /* stage 1's, verbatim */ }
//! data {
//!   /* stage 1's data, verbatim */
//!   // stage 1's draws
//!   int<lower=1> laplace__draws;
//!   array[laplace__draws] real mu;
//! }
//! transformed data { /* stage 1's, verbatim */ }
//! generated quantities { /* the block's body */ }
//! ```
//!
//! Only the model variables the block names are lifted (inferred select):
//! a name from `parameters`, `transformed parameters` or `generated
//! quantities`, declared at the block's top level, used in the body as a
//! value. `@lp` adds `lp__`. Nothing is type-checked here: stanc does
//! that on the stage 2 file, like on stage 1.
//!
//! A size stage 2's data block cannot evaluate -- one naming a
//! `transformed data` variable, which is declared after `data` -- becomes
//! a generated data variable `laplace__dim_<name>_<k>`, which
//! `laplace posterior` reads off the CSV header. The manifest lists them.

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::codegen::GeneratedStan;
use crate::parser::blocks::{find_top_level_blocks, BlockKind, TopLevelBlock};
use crate::parser::brace_match::CodeMask;
use crate::parser::declarations::{
    declarations, identifier_uses, loop_variables, typed_declarations,
};
use crate::parser::directives::directive_uses;
use crate::posterior::lift::{self, LiftError, Shape};

/// Stage 2's draw count: a data variable, so hand-written code reads it
/// as `size(x)` of any lifted `x` instead.
pub const DRAWS: &str = "laplace__draws";

/// What `@lp` becomes in stage 2.
pub const LP: &str = "laplace__lp";

/// The manifest's format version. `laplace posterior` refuses one it
/// does not know.
pub const MANIFEST_FORMAT: u32 = 1;

/// The block's body cannot become stage 2.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum Stage2Error {
    #[error(
        "`{name}` is already declared in `{block}`, so `posterior quantities` cannot declare it"
    )]
    Collision {
        offset: usize,
        name: String,
        block: &'static str,
    },

    #[error("`{name}` is a `{ty}`, which `posterior quantities` cannot use yet")]
    Unsupported {
        offset: usize,
        name: String,
        ty: String,
    },

    #[error("laplace cannot read the type of `{name}` (`{text}`), so `posterior quantities` cannot use it")]
    Unreadable {
        offset: usize,
        name: String,
        text: String,
    },
}

impl Stage2Error {
    /// Byte offset in the compiled text the block was taken from.
    pub fn offset(&self) -> usize {
        match self {
            Stage2Error::Collision { offset, .. }
            | Stage2Error::Unsupported { offset, .. }
            | Stage2Error::Unreadable { offset, .. } => *offset,
        }
    }

    pub fn help(&self) -> String {
        match self {
            Stage2Error::Collision { name, block, .. } => {
                let meaning = if matches!(*block, "data" | "transformed data") {
                    "the model's data, unchanged"
                } else {
                    "the model's variable, one value per draw"
                };
                format!(
                    "inside `posterior quantities`, `{name}` already means {meaning}; give the \
                     new variable another name"
                )
            }
            Stage2Error::Unsupported { name, .. } => format!(
                "complex and tuple variables cannot be read back from the draws yet; compute what \
                 you need from `{name}` in `generated quantities` as a real-valued variable, and \
                 use that"
            ),
            Stage2Error::Unreadable { .. } => {
                "write the declaration with one of Stan's own types (`real`, `vector[N]`, \
                 `array[N] real`, `simplex[K]`, ...)"
                    .to_string()
            }
        }
    }
}

/// Stage 2 and its manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PosteriorStage {
    /// The stage 2 program, with the same line mapping and function files
    /// as stage 1, so `--validate` and `--split-functions` treat it alike.
    pub program: GeneratedStan,
    pub manifest: Manifest,
}

/// What `laplace posterior` needs to turn stage 1's CSV files into stage
/// 2's data. Written next to stage 2 as `<name>.posterior.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    /// The `.laplace` file both stages were compiled from.
    pub source: String,
    /// Every lifted variable, in the order stage 2 declares them.
    pub variables: Vec<ManifestVariable>,
    /// Generated sizes stage 2 cannot compute, read off the CSV header.
    pub sizes: Vec<ManifestSize>,
    /// The block's own top-level variables: stage 2's outputs.
    pub outputs: Vec<String>,
}

/// One lifted variable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestVariable {
    /// The stage 2 data variable.
    pub name: String,
    /// The CmdStan CSV column it is read from (`mu` for `mu.1`, `mu.2`, ...).
    pub column: String,
    /// The block it is declared in: `parameters`, `transformed parameters`,
    /// `generated quantities`, or `sampler` for `lp__`.
    pub block: String,
    /// Element type in stage 2: `real`, `int`, `vector`, `row_vector`,
    /// `matrix`.
    #[serde(rename = "type")]
    pub element: String,
    /// The sizes of one draw, as stage 2 writes them.
    pub dims: Vec<String>,
}

/// A size stage 2 takes as data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestSize {
    pub name: String,
    pub variable: String,
    /// Which of the variable's `dims` it is, from 1.
    pub dim: usize,
}

impl Manifest {
    /// The manifest as written to disk. File names are the caller's: they
    /// depend on where `laplace build` writes.
    pub fn to_json(&self, stage1: &str, stage2: &str) -> String {
        #[derive(Serialize)]
        struct File<'a> {
            format: u32,
            source: &'a str,
            stage1: &'a str,
            stage2: &'a str,
            draws: &'a str,
            variables: &'a [ManifestVariable],
            sizes: &'a [ManifestSize],
            outputs: &'a [String],
        }
        let mut json = serde_json::to_string_pretty(&File {
            format: MANIFEST_FORMAT,
            source: &self.source,
            stage1,
            stage2,
            draws: DRAWS,
            variables: &self.variables,
            sizes: &self.sizes,
            outputs: &self.outputs,
        })
        .expect("the manifest is plain data");
        json.push('\n');
        json
    }
}

/// One variable of the model a block may name.
struct ModelVariable {
    name: String,
    block: BlockKind,
    /// Offset of the name in the compiled text.
    offset: usize,
    shape: Result<Shape, LiftError>,
    type_text: String,
}

/// Build stage 2 from compiled text that still holds the `posterior
/// quantities` block `block`. `generated` supplies the line mapping and
/// function files of that same text.
pub fn emit(
    generated: &GeneratedStan,
    block: &TopLevelBlock,
) -> Result<PosteriorStage, Stage2Error> {
    let text = generated.source.as_str();
    let blocks = find_top_level_blocks(text);
    let find = |kind: BlockKind| blocks.iter().find(|b| b.kind == kind);

    let names_in = |kind: BlockKind| -> Vec<(String, usize)> {
        find(kind)
            .map(|b| {
                declarations(&text[b.body_range.clone()])
                    .into_iter()
                    .filter(|d| d.depth == 0)
                    .map(|d| (d.name, b.body_range.start + d.range.start))
                    .collect()
            })
            .unwrap_or_default()
    };
    let data_names: BTreeSet<String> = names_in(BlockKind::Data)
        .into_iter()
        .map(|(n, _)| n)
        .collect();

    // Every name the block could mean, with where it is declared.
    let mut variables: Vec<ModelVariable> = Vec::new();
    let mut taken: HashMap<String, &'static str> = HashMap::new();
    for kind in [BlockKind::Data, BlockKind::TransformedData] {
        for (name, _) in names_in(kind) {
            taken.entry(name).or_insert(kind.keyword());
        }
    }
    for b in blocks.iter().filter(|b| {
        matches!(
            b.kind,
            BlockKind::Parameters
                | BlockKind::TransformedParameters
                | BlockKind::GeneratedQuantities
        )
    }) {
        let body = &text[b.body_range.clone()];
        for declaration in typed_declarations(body)
            .into_iter()
            .filter(|d| d.depth == 0)
        {
            let type_text = body[declaration.type_range.clone()].to_string();
            for name in declaration.names {
                taken.entry(name.name.clone()).or_insert(b.kind.keyword());
                variables.push(ModelVariable {
                    offset: b.body_range.start + name.range.start,
                    name: name.name,
                    block: b.kind,
                    shape: lift::shape(&type_text),
                    type_text: type_text.clone(),
                });
            }
        }
        // `parameters` holds nothing but declarations, so a statement
        // there that laplace could not read is a type it does not know.
        if b.kind == BlockKind::Parameters {
            for (name, offset, statement) in unread_statements(body) {
                taken.entry(name.clone()).or_insert(b.kind.keyword());
                let ty = statement
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string();
                let ty = ty.split(['(', '[', '<']).next().unwrap_or("").to_string();
                variables.push(ModelVariable {
                    name,
                    block: b.kind,
                    offset: b.body_range.start + offset,
                    shape: Err(if matches!(ty.as_str(), "tuple" | "complex") {
                        LiftError::Unsupported(ty)
                    } else {
                        LiftError::Unreadable
                    }),
                    type_text: statement,
                });
            }
        }
    }
    variables.sort_by_key(|v| v.offset);

    // The body: `@lp` out, the block's own names checked, references found.
    let body_start = block.body_range.start;
    let body = &text[block.body_range.clone()];
    let lp_uses: Vec<usize> = directive_uses(body)
        .into_iter()
        .filter(|(word, _)| *word == "lp")
        .map(|(_, at)| at)
        .collect();
    let mut stage2_body = String::with_capacity(body.len());
    let mut copied = 0;
    for at in &lp_uses {
        stage2_body.push_str(&body[copied..*at]);
        stage2_body.push_str(LP);
        copied = at + "@lp".len();
    }
    stage2_body.push_str(&body[copied..]);

    for declared in declarations(body).into_iter().chain(loop_variables(body)) {
        if let Some(block) = taken.get(&declared.name) {
            return Err(Stage2Error::Collision {
                offset: body_start + declared.range.start,
                name: declared.name,
                block,
            });
        }
    }

    let mut first_use: HashMap<String, usize> = HashMap::new();
    for u in identifier_uses(body) {
        let after_at = u.range.start > 0 && body.as_bytes()[u.range.start - 1] == b'@';
        if u.is_value_reference() && !after_at {
            first_use
                .entry(u.name)
                .or_insert(body_start + u.range.start);
        }
    }

    // The lifted declarations, in the order the model declares them.
    let mut lifted_lines = Vec::new();
    let mut manifest_variables = Vec::new();
    let mut sizes = Vec::new();
    if !lp_uses.is_empty() {
        lifted_lines.push(format!("array[{DRAWS}] real {LP};"));
        manifest_variables.push(ManifestVariable {
            name: LP.to_string(),
            column: "lp__".to_string(),
            block: "sampler".to_string(),
            element: "real".to_string(),
            dims: Vec::new(),
        });
    }
    for variable in &variables {
        let Some(&used_at) = first_use.get(&variable.name) else {
            continue;
        };
        let shape = match &variable.shape {
            Ok(shape) => shape,
            Err(LiftError::Unsupported(ty)) => {
                return Err(Stage2Error::Unsupported {
                    offset: used_at,
                    name: variable.name.clone(),
                    ty: ty.clone(),
                })
            }
            Err(LiftError::Unreadable) => {
                return Err(Stage2Error::Unreadable {
                    offset: used_at,
                    name: variable.name.clone(),
                    text: variable
                        .type_text
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" "),
                })
            }
        };

        // A size naming anything but `data` cannot be evaluated in stage
        // 2's data block: it becomes a generated size of its own. The
        // same expression gets the same name (`cov_matrix[K]`).
        let mut renamed: Vec<(String, String)> = Vec::new();
        let mut dims = Vec::with_capacity(shape.dims.len());
        for (k, dim) in shape.dims.iter().enumerate() {
            let data_only = identifier_uses(dim)
                .iter()
                .filter(|u| u.is_value_reference())
                .all(|u| data_names.contains(&u.name));
            if data_only {
                dims.push(dim.clone());
                continue;
            }
            if let Some((_, name)) = renamed.iter().find(|(text, _)| text == dim) {
                dims.push(name.clone());
                continue;
            }
            let name = format!("laplace__dim_{}_{}", variable.name, k + 1);
            sizes.push(ManifestSize {
                name: name.clone(),
                variable: variable.name.clone(),
                dim: k + 1,
            });
            renamed.push((dim.clone(), name.clone()));
            dims.push(name);
        }

        lifted_lines.push(format!("{} {};", shape.lifted(DRAWS, &dims), variable.name));
        manifest_variables.push(ManifestVariable {
            name: variable.name.clone(),
            column: variable.name.clone(),
            block: variable.block.keyword().to_string(),
            element: shape.element.to_string(),
            dims,
        });
    }

    let outputs: Vec<String> = typed_declarations(body)
        .into_iter()
        .filter(|d| d.depth == 0)
        .flat_map(|d| d.names)
        .map(|d| d.name)
        .collect();

    // Emit.
    let mut out = Emitter::new(generated);
    out.generated(&format!(
        "// stage 2 of {}: the `posterior quantities` block, run once",
        generated.source_name
    ));
    out.generated("// with stage 1's draws as data (see `laplace posterior`)");
    let functions_shift = find(BlockKind::Functions).map(|b| {
        let before = out.lines.len() as isize;
        let from = line_index(text, b.byte_range.start) as isize;
        out.copy(b.byte_range.clone());
        before - from
    });

    match find(BlockKind::Data) {
        Some(b) => {
            let end = text[..b.body_range.end].trim_end().len();
            out.copy(b.byte_range.start..end);
        }
        None => out.generated("data {"),
    }
    out.generated("  // stage 1's draws");
    out.generated(&format!("  int<lower=1> {DRAWS};"));
    for size in &sizes {
        out.generated(&format!("  int<lower=0> {};", size.name));
    }
    for line in &lifted_lines {
        out.generated(&format!("  {line}"));
    }
    out.generated("}");

    if let Some(b) = find(BlockKind::TransformedData) {
        out.copy(b.byte_range.clone());
    }

    // `generated quantities {` + the body + `}` has the block's own line
    // structure, so each line maps where the block's did.
    let first = line_index(text, block.byte_range.start);
    let gq = format!("generated quantities {{{stage2_body}}}\n");
    let count = gq.lines().count();
    out.text.push_str(&gq);
    out.lines
        .extend((0..count).map(|k| generated.source_lines.get(first + k).copied().flatten()));

    // Package lines move with the functions block they are in.
    let package_line_ranges = match functions_shift {
        Some(shift) => generated
            .package_line_ranges
            .iter()
            .map(|r| crate::codegen::PackageLineRange {
                package: r.package.clone(),
                lines: (*r.lines.start() as isize + shift) as usize
                    ..=(*r.lines.end() as isize + shift) as usize,
            })
            .collect(),
        None => Vec::new(),
    };

    Ok(PosteriorStage {
        program: GeneratedStan {
            source: out.text,
            package_line_ranges,
            function_files: generated.function_files.clone(),
            warnings: Vec::new(),
            source_lines: out.lines,
            source_name: generated.source_name.clone(),
            posterior: None,
        },
        manifest: Manifest {
            source: generated.source_name.clone(),
            variables: manifest_variables,
            sizes,
            outputs,
        },
    })
}

/// 0-based line index of byte `offset`.
fn line_index(text: &str, offset: usize) -> usize {
    text[..offset].matches('\n').count()
}

/// Stage 2's text, built line by line with each line's origin.
struct Emitter<'a> {
    from: &'a GeneratedStan,
    text: String,
    lines: Vec<Option<usize>>,
}

impl<'a> Emitter<'a> {
    fn new(from: &'a GeneratedStan) -> Self {
        Emitter {
            from,
            text: String::new(),
            lines: Vec::new(),
        }
    }

    /// A line laplace wrote: it comes from nowhere in the model.
    fn generated(&mut self, line: &str) {
        self.text.push_str(line);
        self.text.push('\n');
        self.lines.push(None);
    }

    /// Copy `range` of the source text, keeping each line's origin.
    fn copy(&mut self, range: Range<usize>) {
        let first = line_index(&self.from.source, range.start);
        let piece = &self.from.source[range];
        for (k, line) in piece.lines().enumerate() {
            self.text.push_str(line);
            self.text.push('\n');
            self.lines
                .push(self.from.source_lines.get(first + k).copied().flatten());
        }
    }
}

/// Top-level statements of a `parameters` body that are not declarations
/// laplace can read, as (last name, offset of that name, statement).
fn unread_statements(body: &str) -> Vec<(String, usize, String)> {
    let mask = CodeMask::new(body);
    let mut found = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, byte) in body.bytes().enumerate() {
        if !mask.is_real(i) {
            continue;
        }
        match byte {
            b'{' | b'(' | b'[' => depth += 1,
            b'}' | b')' | b']' => depth = depth.saturating_sub(1),
            b';' if depth == 0 => {
                let statement_start = start;
                let statement = &body[statement_start..i];
                start = i + 1;
                if statement.trim().is_empty() || !typed_declarations(statement).is_empty() {
                    continue;
                }
                if let Some(u) = identifier_uses(statement).into_iter().last() {
                    found.push((
                        u.name,
                        statement_start + u.range.start,
                        statement.trim().to_string(),
                    ));
                }
            }
            _ => {}
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn stage2(text: &str) -> Result<PosteriorStage, Stage2Error> {
        let g = generated(text);
        let block = find_top_level_blocks(text)
            .into_iter()
            .find(|b| b.kind == BlockKind::PosteriorQuantities)
            .expect("the test program has the block");
        emit(&g, &block)
    }

    /// The stage 2 data lines laplace generated, without indentation.
    fn draws_lines(stage: &PosteriorStage) -> Vec<String> {
        let text = &stage.program.source;
        let start = text.find("// stage 1's draws\n").unwrap() + "// stage 1's draws\n".len();
        text[start..]
            .lines()
            .take_while(|l| *l != "}")
            .map(|l| l.trim().to_string())
            .collect()
    }

    #[test]
    fn the_whole_program_for_a_small_model() {
        let text = "functions {\n  real f(real x) { return x; }\n}\ndata {\n  int N;\n}\n\
                    transformed data {\n  real c = 1;\n}\nparameters {\n  real mu;\n}\n\
                    model {\n}\nposterior quantities {\n  real m = mean(mu);\n}\n";
        let stage = stage2(text).unwrap();
        assert_eq!(
            stage.program.source,
            "// stage 2 of m.laplace: the `posterior quantities` block, run once\n\
             // with stage 1's draws as data (see `laplace posterior`)\n\
             functions {\n  real f(real x) { return x; }\n}\n\
             data {\n  int N;\n  // stage 1's draws\n  int<lower=1> laplace__draws;\n  \
             array[laplace__draws] real mu;\n}\n\
             transformed data {\n  real c = 1;\n}\n\
             generated quantities {\n  real m = mean(mu);\n}\n"
        );
        assert_eq!(
            stage.program.source_lines,
            vec![
                None,
                None,
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                None,
                None,
                None,
                None,
                Some(7),
                Some(8),
                Some(9),
                Some(15),
                Some(16),
                Some(17),
            ]
        );
        assert_eq!(stage.manifest.outputs, vec!["m"]);
    }

    #[test]
    fn a_model_without_data_gets_a_data_block_for_the_draws() {
        let stage =
            stage2("parameters {\n  real mu;\n}\nposterior quantities {\n  real m = mu[1];\n}\n")
                .unwrap();
        assert!(stage.program.source.contains(
            "data {\n  // stage 1's draws\n  int<lower=1> laplace__draws;\n  array[laplace__draws] real mu;\n}\n"
        ));
    }

    #[test]
    fn only_referenced_variables_are_lifted_in_declaration_order() {
        let stage = stage2(
            "parameters {\n  real a;\n  real b;\n  real c;\n}\n\
             generated quantities {\n  real d = 1;\n}\n\
             posterior quantities {\n  real m = mean(d) + mean(a);\n}\n",
        )
        .unwrap();
        assert_eq!(
            draws_lines(&stage),
            vec![
                "int<lower=1> laplace__draws;",
                "array[laplace__draws] real a;",
                "array[laplace__draws] real d;",
            ]
        );
        let names: Vec<_> = stage.manifest.variables.iter().map(|v| &v.name).collect();
        assert_eq!(names, ["a", "d"]);
        assert_eq!(stage.manifest.variables[1].block, "generated quantities");
    }

    #[test]
    fn several_names_in_one_declaration_are_each_lifted() {
        let stage = stage2(
            "parameters {\n  real<lower=0> a, b;\n  vector[3] u = rep_vector(0, 3), v;\n}\n\
             posterior quantities {\n  real m = mean(b) + u[1, 1] + v[1, 2];\n}\n",
        )
        .unwrap();
        assert_eq!(
            draws_lines(&stage)[1..],
            [
                "array[laplace__draws] real b;",
                "array[laplace__draws] vector[3] u;",
                "array[laplace__draws] vector[3] v;",
            ]
        );
    }

    #[test]
    fn declarations_in_a_nested_scope_are_not_lifted() {
        let stage = stage2(
            "parameters {\n  real mu;\n}\ngenerated quantities {\n  {\n    real inner = mu;\n  }\n}\n\
             posterior quantities {\n  real m = inner;\n}\n",
        )
        .unwrap();
        assert_eq!(draws_lines(&stage), ["int<lower=1> laplace__draws;"]);
    }

    #[test]
    fn a_call_or_a_word_inside_a_comment_is_not_a_reference() {
        let stage = stage2(
            "parameters {\n  real mu;\n  real sd;\n}\n\
             posterior quantities {\n  // mu\n  real m = sd(rep_vector(0, 2));\n}\n",
        )
        .unwrap();
        assert_eq!(draws_lines(&stage), ["int<lower=1> laplace__draws;"]);
    }

    #[test]
    fn at_lp_reads_lp_from_the_draws() {
        let stage = stage2(
            "parameters {\n  real lp;\n}\nposterior quantities {\n  real best = max(@lp);\n}\n",
        )
        .unwrap();
        // `@lp` is not the parameter `lp`.
        assert_eq!(
            draws_lines(&stage),
            [
                "int<lower=1> laplace__draws;",
                "array[laplace__draws] real laplace__lp;"
            ]
        );
        assert!(stage
            .program
            .source
            .contains("  real best = max(laplace__lp);\n"));
        let lp = &stage.manifest.variables[0];
        assert_eq!((lp.column.as_str(), lp.block.as_str()), ("lp__", "sampler"));
    }

    #[test]
    fn a_size_from_transformed_data_becomes_a_generated_size() {
        let stage = stage2(
            "data {\n  int N;\n}\ntransformed data {\n  int K = N + 1;\n}\n\
             parameters {\n  array[N] vector[K] a;\n  cov_matrix[K] S;\n}\n\
             posterior quantities {\n  real m = a[1, 1, 1] + S[1, 1, 1];\n}\n",
        )
        .unwrap();
        assert_eq!(
            draws_lines(&stage),
            [
                "int<lower=1> laplace__draws;",
                "int<lower=0> laplace__dim_a_2;",
                "int<lower=0> laplace__dim_S_1;",
                "array[laplace__draws, N] vector[laplace__dim_a_2] a;",
                "array[laplace__draws] matrix[laplace__dim_S_1, laplace__dim_S_1] S;",
            ]
        );
        assert_eq!(
            stage.manifest.sizes,
            vec![
                ManifestSize {
                    name: "laplace__dim_a_2".into(),
                    variable: "a".into(),
                    dim: 2
                },
                ManifestSize {
                    name: "laplace__dim_S_1".into(),
                    variable: "S".into(),
                    dim: 1
                },
            ]
        );
        assert_eq!(
            stage.manifest.variables[1].dims,
            ["laplace__dim_S_1", "laplace__dim_S_1"]
        );
    }

    #[test]
    fn declaring_a_model_name_is_a_collision() {
        for (decl, block) in [
            ("real mu = 1;", "parameters"),
            ("real N = 1;", "data"),
            ("real g = 1;", "generated quantities"),
            ("for (mu in 1:2) { }", "parameters"),
            ("{ real g = 1; }", "generated quantities"),
        ] {
            let text = format!(
                "data {{\n  int N;\n}}\nparameters {{\n  real mu;\n}}\n\
                 generated quantities {{\n  real g = 1;\n}}\n\
                 posterior quantities {{\n  {decl}\n}}\n"
            );
            match stage2(&text).unwrap_err() {
                Stage2Error::Collision { block: b, .. } => assert_eq!(b, block, "{decl}"),
                other => panic!("{decl}: {other:?}"),
            }
        }
    }

    #[test]
    fn complex_and_tuple_variables_are_refused_only_when_used() {
        let complex = "parameters {\n  real mu;\n}\n\
                       generated quantities {\n  complex z = to_complex(mu, 0);\n}\n";
        stage2(&format!(
            "{complex}posterior quantities {{\n  real m = mean(mu);\n}}\n"
        ))
        .unwrap();
        let err = stage2(&format!(
            "{complex}posterior quantities {{\n  real m = get_real(z[1]);\n}}\n"
        ))
        .unwrap_err();
        assert!(
            matches!(&err, Stage2Error::Unsupported { name, ty, .. } if name == "z" && ty == "complex"),
            "{err:?}"
        );

        let err = stage2(
            "parameters {\n  tuple(real, real) t;\n}\nposterior quantities {\n  real m = t[1].1;\n}\n",
        )
        .unwrap_err();
        assert!(
            matches!(&err, Stage2Error::Unsupported { name, ty, .. } if name == "t" && ty == "tuple"),
            "{err:?}"
        );
    }

    #[test]
    fn an_unknown_parameter_type_is_refused_when_used() {
        let text = "parameters {\n  fancy_matrix[3] F;\n}\nposterior quantities {\n  real m = F[1, 1, 1];\n}\n";
        let err = stage2(text).unwrap_err();
        assert!(
            matches!(&err, Stage2Error::Unreadable { name, text, .. } if name == "F" && text == "fancy_matrix[3] F"),
            "{err:?}"
        );
        // ...at the use, where the block names it.
        assert_eq!(&text[err.offset()..err.offset() + 1], "F");
        assert!(text[..err.offset()].contains("posterior quantities"));
    }

    #[test]
    fn package_lines_move_with_the_functions_block() {
        let text = "functions {\n  real f() { return 1; }\n}\nposterior quantities {\n}\n";
        let mut g = generated(text);
        g.package_line_ranges = vec![crate::codegen::PackageLineRange {
            package: "p".into(),
            lines: 2..=2,
        }];
        let block = find_top_level_blocks(text)
            .into_iter()
            .find(|b| b.kind == BlockKind::PosteriorQuantities)
            .unwrap();
        let stage = emit(&g, &block).unwrap();
        // Two header comment lines come first.
        assert_eq!(stage.program.package_line_ranges[0].lines, 4..=4);
        assert_eq!(
            stage.program.source.lines().nth(3),
            Some("  real f() { return 1; }")
        );
    }

    #[test]
    fn the_manifest_is_stable_json() {
        let stage = stage2(
            "parameters {\n  vector[2] b;\n}\nposterior quantities {\n  real m = b[1, 1];\n}\n",
        )
        .unwrap();
        assert_eq!(
            stage.manifest.to_json("m.stan", "m.posterior.stan"),
            r#"{
  "format": 1,
  "source": "m.laplace",
  "stage1": "m.stan",
  "stage2": "m.posterior.stan",
  "draws": "laplace__draws",
  "variables": [
    {
      "name": "b",
      "column": "b",
      "block": "parameters",
      "type": "vector",
      "dims": [
        "2"
      ]
    }
  ],
  "sizes": [],
  "outputs": [
    "m"
  ]
}
"#
        );
    }
}
