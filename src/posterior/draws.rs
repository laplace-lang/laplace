//! From stage 1's draws to stage 2's data, and from stage 2's one output
//! row to the result file.
//!
//! Runner-independent: `laplace posterior` runs stage 2 with CmdStan,
//! `laplace sample` with BridgeStan, and both go through here, so they
//! read the draws and write the result identically.
//!
//! - [`ManifestFile::parse`] reads `<stem>.posterior.json`.
//! - [`read_csv`] reads one CmdStan CSV file (laplace-sample writes the
//!   same shape): `#` comment lines, one header row, one row per draw.
//!   Only the columns of the manifest's variables are kept.
//! - [`stage2_data`] thins each chain, pools the chains in the order
//!   given, and writes stage 2's JSON data: the user's data plus
//!   `laplace__draws`, the generated sizes, and every variable as an
//!   array over draws.
//! - [`render_output`] turns stage 2's output (flattened names and values,
//!   as a CSV row has them) into the result JSON.
//!
//! Values stay the text the CSV has, so nothing is rounded on the way.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use thiserror::Error;

use crate::parser::blocks::{find_top_level_blocks, BlockKind};
use crate::posterior::stage2::{ManifestSize, ManifestVariable, DRAWS, MANIFEST_FORMAT};

#[derive(Debug, Error)]
pub enum DrawsError {
    #[error("{path}: not a manifest laplace can read: {message}")]
    Manifest { path: String, message: String },

    #[error(
        "{path} has format {found}, and this laplace reads format {MANIFEST_FORMAT}\n  help: \
         rebuild the model with this compiler (`laplace build`)"
    )]
    ManifestFormat { path: String, found: u64 },

    #[error("{path}: {message}")]
    Csv { path: String, message: String },

    #[error("{path} has no column for {names}, which `posterior quantities` uses\n  help: {help}")]
    MissingVariables {
        path: String,
        /// Every missing one: `` `mu` (parameters), `s` (...) ``.
        names: String,
        help: String,
    },

    #[error(
        "the draw files disagree about `{name}`: {first} has {first_count} columns for it, \
         {other} has {other_count}"
    )]
    ChainsDisagree {
        name: String,
        first: String,
        first_count: usize,
        other: String,
        other_count: usize,
    },

    #[error("`{name}` in {path} has {found} indices per column, but stage 2 declares it with {expected}")]
    Rank {
        path: String,
        name: String,
        found: usize,
        expected: usize,
    },

    #[error("{0}")]
    Data(String),

    #[error("no draws are left: {0}")]
    NoDraws(String),
}

/// `<stem>.posterior.json`, as read back.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ManifestFile {
    pub format: u64,
    pub source: String,
    pub stage1: String,
    pub stage2: String,
    pub draws: String,
    pub variables: Vec<ManifestVariable>,
    pub sizes: Vec<ManifestSize>,
    pub outputs: Vec<String>,
}

impl ManifestFile {
    pub fn parse(path: &Path, text: &str) -> Result<Self, DrawsError> {
        let manifest_error = |message: String| DrawsError::Manifest {
            path: path.display().to_string(),
            message,
        };
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| manifest_error(e.to_string()))?;
        let format = value
            .get("format")
            .and_then(|f| f.as_u64())
            .ok_or_else(|| manifest_error("no `format`".to_string()))?;
        if format != u64::from(MANIFEST_FORMAT) {
            return Err(DrawsError::ManifestFormat {
                path: path.display().to_string(),
                found: format,
            });
        }
        serde_json::from_value(value).map_err(|e| manifest_error(e.to_string()))
    }
}

/// One CSV file's draws: the kept columns, warmup rows already dropped.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainDraws {
    pub path: PathBuf,
    /// Column names, for the kept columns only.
    pub columns: Vec<String>,
    /// One row per saved draw, values as written.
    pub rows: Vec<Vec<String>>,
    /// The `seed` the header records, if any.
    pub seed: Option<u64>,
    /// `laplace sample --variables`: the variables the file was cut down
    /// to, as its header records them.
    pub only: Option<String>,
}

/// Whether `column` is one of `variable`'s: `mu`, or `mu.1.2`.
fn belongs_to(column: &str, variable: &str) -> bool {
    column == variable
        || column
            .strip_prefix(variable)
            .is_some_and(|rest| rest.starts_with('.'))
}

/// Read one CmdStan CSV, keeping the columns of `variables` (CSV base
/// names). Saved warmup rows (`save_warmup = 1`) are dropped.
pub fn read_csv(path: &Path, text: &str, variables: &[&str]) -> Result<ChainDraws, DrawsError> {
    let csv_error = |message: String| DrawsError::Csv {
        path: path.display().to_string(),
        message,
    };
    let mut settings: BTreeMap<String, String> = BTreeMap::new();
    let mut header: Option<Vec<String>> = None;
    let mut keep: Vec<usize> = Vec::new();
    let mut rows = Vec::new();

    for (n, line) in text.lines().enumerate() {
        if let Some(comment) = line.strip_prefix('#') {
            // `#     num_warmup = 1000 (Default)`; the first of a key wins.
            if let Some((key, value)) = comment.split_once('=') {
                let value = value.trim().trim_end_matches("(Default)").trim();
                settings
                    .entry(key.trim().to_string())
                    .or_insert_with(|| value.to_string());
            }
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        let cells: Vec<&str> = line.split(',').collect();
        match &header {
            None => {
                keep = cells
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| variables.iter().any(|v| belongs_to(c, v)))
                    .map(|(i, _)| i)
                    .collect();
                header = Some(cells.iter().map(|c| c.to_string()).collect());
            }
            Some(names) => {
                if cells.len() != names.len() {
                    return Err(csv_error(format!(
                        "line {} has {} values, the header has {} columns",
                        n + 1,
                        cells.len(),
                        names.len()
                    )));
                }
                rows.push(keep.iter().map(|&i| cells[i].trim().to_string()).collect());
            }
        }
    }
    let header = header.ok_or_else(|| csv_error("no header row".to_string()))?;

    let number = |key: &str| settings.get(key).and_then(|v| v.parse::<u64>().ok());
    let save_warmup = settings
        .get("save_warmup")
        .is_some_and(|v| v == "1" || v == "true");
    if save_warmup {
        let thin = number("thin").unwrap_or(1).max(1);
        let warmup = number("num_warmup").unwrap_or(0).div_ceil(thin) as usize;
        rows.drain(..warmup.min(rows.len()));
    }

    Ok(ChainDraws {
        path: path.to_path_buf(),
        columns: keep.iter().map(|&i| header[i].clone()).collect(),
        rows,
        seed: number("seed"),
        only: settings.get("laplace_variables").cloned(),
    })
}

/// Stage 2's data, ready to write.
#[derive(Debug, Clone, PartialEq)]
pub struct Stage2Data {
    pub json: String,
    /// Kept draws, all chains together.
    pub draws: usize,
    pub warnings: Vec<String>,
}

/// One variable's columns: each column's indices, in column order.
struct Layout {
    /// Size of each dimension of one draw.
    shape: Vec<usize>,
    /// Column position (in `ChainDraws::columns`) of each cell, in
    /// row-major order of the indices.
    cells: Vec<usize>,
}

/// Indices of a flattened column name: `beta.2.3` -> `[2, 3]`.
fn indices(column: &str) -> Option<Vec<usize>> {
    column
        .split('.')
        .skip(1)
        .map(|i| i.parse::<usize>().ok().filter(|i| *i > 0))
        .collect()
}

/// Where `name`'s cells are among `columns`, or `None` if it has none.
fn layout(columns: &[String], name: &str) -> Result<Option<Layout>, String> {
    let mut found: Vec<(Vec<usize>, usize)> = Vec::new();
    for (position, column) in columns.iter().enumerate() {
        if belongs_to(column, name) {
            let idx = indices(column).ok_or_else(|| format!("cannot read column `{column}`"))?;
            found.push((idx, position));
        }
    }
    if found.is_empty() {
        return Ok(None);
    }
    let rank = found[0].0.len();
    if found.iter().any(|(i, _)| i.len() != rank) {
        return Err(format!(
            "the columns of `{name}` have different numbers of indices"
        ));
    }
    let mut shape = vec![0usize; rank];
    for (idx, _) in &found {
        for (d, i) in idx.iter().enumerate() {
            shape[d] = shape[d].max(*i);
        }
    }
    if found.len() != shape.iter().product::<usize>() {
        return Err(format!("`{name}` is missing columns"));
    }
    found.sort();
    Ok(Some(Layout {
        shape,
        cells: found.into_iter().map(|(_, p)| p).collect(),
    }))
}

/// A CSV value as a JSON value Stan reads: numbers as written, the
/// non-finite ones as CmdStan's JSON strings, integers without a fraction.
fn json_value(token: &str, integer: bool) -> Result<String, String> {
    let value: f64 = token
        .parse()
        .map_err(|_| format!("`{token}` is not a number"))?;
    if value.is_nan() {
        return Ok("\"NaN\"".to_string());
    }
    if value.is_infinite() {
        return Ok(if value > 0.0 { "\"Inf\"" } else { "\"-Inf\"" }.to_string());
    }
    if integer {
        if value.fract() != 0.0 {
            return Err(format!("`{token}` is not an integer"));
        }
        return Ok(format!("{}", value as i64));
    }
    if is_json_number(token) {
        Ok(token.to_string())
    } else {
        Ok(format!("{value:?}"))
    }
}

/// A result value in its shortest form that reads back as the same
/// number: stage 2 writes 18 significant digits, most of them noise of
/// the binary representation. Integers stay as written.
fn shortest(token: &str) -> Result<String, String> {
    let integer = !token.is_empty()
        && token
            .trim_start_matches('-')
            .bytes()
            .all(|b| b.is_ascii_digit());
    if integer {
        return Ok(token.to_string());
    }
    let value: f64 = token
        .parse()
        .map_err(|_| format!("`{token}` is not a number"))?;
    if !value.is_finite() {
        return json_value(token, false);
    }
    // A whole number is written as one, as CmdStan writes it, so CmdStan
    // and BridgeStan results read the same.
    if value.fract() == 0.0 && value.abs() < 1e15 {
        return Ok(format!("{}", value as i64));
    }
    Ok(format!("{value:?}"))
}

/// The model's own data stage 2 reads: its `data` block's names, without
/// the ones laplace generates and the draws.
pub fn model_data_names(manifest: &ManifestFile, stage2_source: &str) -> Vec<String> {
    find_top_level_blocks(stage2_source)
        .into_iter()
        .find(|b| b.kind == BlockKind::Data)
        .map(|b| {
            crate::parser::declarations::declarations(&stage2_source[b.body_range])
                .into_iter()
                .filter(|d| {
                    d.depth == 0
                        && !d.name.starts_with("laplace__")
                        && !manifest.variables.iter().any(|v| v.name == d.name)
                })
                .map(|d| d.name)
                .collect()
        })
        .unwrap_or_default()
}

/// JSON's number grammar: `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`.
fn is_json_number(text: &str) -> bool {
    let b = text.as_bytes();
    let mut i = 0;
    let digits = |i: &mut usize| {
        let start = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        *i > start
    };
    if b.get(i) == Some(&b'-') {
        i += 1;
    }
    if b.get(i) == Some(&b'0') {
        i += 1;
    } else if !digits(&mut i) {
        return false;
    }
    if b.get(i) == Some(&b'.') {
        i += 1;
        if !digits(&mut i) {
            return false;
        }
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        if !digits(&mut i) {
            return false;
        }
    }
    i == b.len()
}

/// Write the cells of one value of `shape`, nested first index outermost
/// (a matrix is an array of rows, as Stan's JSON wants it).
fn nested(out: &mut String, shape: &[usize], cells: &mut impl Iterator<Item = String>) {
    match shape.split_first() {
        None => out.push_str(&cells.next().expect("one cell per index")),
        Some((n, rest)) => {
            out.push('[');
            for k in 0..*n {
                if k > 0 {
                    out.push(',');
                }
                nested(out, rest, cells);
            }
            out.push(']');
        }
    }
}

/// Every variable stage 2 needs must have columns; name all that do not.
fn missing_variables(manifest: &ManifestFile, chain: &ChainDraws) -> Result<(), DrawsError> {
    let missing: Vec<&ManifestVariable> = manifest
        .variables
        .iter()
        .filter(|v| !chain.columns.iter().any(|c| belongs_to(c, &v.column)))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let help = if let Some(only) = &chain.only {
        format!(
            "the file was saved with `--variables {only}`; sample again with these variables \
             too, or without --variables (`laplace sample` runs the block itself, on all the \
             draws)"
        )
    } else if missing.iter().any(|v| v.block == "generated quantities") {
        "run stage 1 with its generated quantities (a fit from `$sample()` has them; \
         `$generate_quantities()` adds them)"
            .to_string()
    } else if missing.iter().all(|v| v.dims.is_empty()) {
        "give the CSV files stage 1 wrote, unchanged".to_string()
    } else {
        "give the CSV files stage 1 wrote, unchanged; a variable of size 0 has no columns, \
         which `laplace posterior` cannot read yet"
            .to_string()
    };
    Err(DrawsError::MissingVariables {
        path: chain.path.display().to_string(),
        names: missing
            .iter()
            .map(|v| format!("`{}` ({})", v.column, v.block))
            .collect::<Vec<_>>()
            .join(", "),
        help,
    })
}

/// Build stage 2's data from the draws.
///
/// `thin` keeps every `thin`-th saved draw of each chain, starting with
/// the first. `user_data` is the model's own data (a JSON object), whose
/// keys are copied as they are. `stage2_source` is only read for a
/// warning about `_rng` in `transformed data`.
pub fn stage2_data(
    manifest: &ManifestFile,
    stage2_source: &str,
    chains: &[ChainDraws],
    user_data: Option<&str>,
    thin: usize,
) -> Result<Stage2Data, DrawsError> {
    let thin = thin.max(1);
    let first = chains
        .first()
        .ok_or_else(|| DrawsError::NoDraws("no draw files were given".to_string()))?;
    let kept: Vec<Vec<&Vec<String>>> = chains
        .iter()
        .map(|c| c.rows.iter().step_by(thin).collect())
        .collect();
    let draws: usize = kept.iter().map(Vec::len).sum();
    if draws == 0 {
        return Err(DrawsError::NoDraws(format!(
            "the draw files have no post-warmup rows{}",
            if thin > 1 { " (before thinning)" } else { "" }
        )));
    }

    let mut out = String::from("{\n");
    let mut entries: Vec<String> = Vec::new();
    if let Some(text) = user_data {
        let value: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| DrawsError::Data(format!("the data file is not JSON: {e}")))?;
        let object = value
            .as_object()
            .ok_or_else(|| DrawsError::Data("the data file is not a JSON object".to_string()))?;
        for (key, value) in object {
            if key.contains("__") {
                continue;
            }
            entries.push(format!(
                "{}: {}",
                serde_json::to_string(key).expect("a string"),
                serde_json::to_string(value).expect("JSON from JSON")
            ));
        }
    }
    entries.push(format!("\"{DRAWS}\": {draws}"));

    missing_variables(manifest, first)?;

    let mut layouts = Vec::with_capacity(manifest.variables.len());
    for variable in &manifest.variables {
        let found =
            layout(&first.columns, &variable.column).map_err(|message| DrawsError::Csv {
                path: first.path.display().to_string(),
                message,
            })?;
        let found = found.expect("checked by missing_variables");
        if found.shape.len() != variable.dims.len() {
            return Err(DrawsError::Rank {
                path: first.path.display().to_string(),
                name: variable.column.clone(),
                found: found.shape.len(),
                expected: variable.dims.len(),
            });
        }
        for chain in &chains[1..] {
            let other = layout(&chain.columns, &variable.column)
                .ok()
                .flatten()
                .map_or(0, |l| l.cells.len());
            if other != found.cells.len() {
                return Err(DrawsError::ChainsDisagree {
                    name: variable.column.clone(),
                    first: first.path.display().to_string(),
                    first_count: found.cells.len(),
                    other: chain.path.display().to_string(),
                    other_count: other,
                });
            }
        }
        layouts.push(found);
    }

    for size in &manifest.sizes {
        let position = manifest
            .variables
            .iter()
            .position(|v| v.name == size.variable)
            .ok_or_else(|| {
                DrawsError::Data(format!(
                    "the manifest's size `{}` names `{}`, which it does not list",
                    size.name, size.variable
                ))
            })?;
        let value = layouts[position]
            .shape
            .get(size.dim - 1)
            .copied()
            .unwrap_or(0);
        entries.push(format!("\"{}\": {value}", size.name));
    }

    for (variable, layout) in manifest.variables.iter().zip(&layouts) {
        let integer = variable.element == "int";
        let mut text = String::new();
        text.push('[');
        let mut first_draw = true;
        for (chain, rows) in chains.iter().zip(&kept) {
            // Each chain's own column order: files from different runs
            // may order them differently.
            let chain_layout = layout_for(chain, &variable.column)?;
            for row in rows {
                if !first_draw {
                    text.push(',');
                }
                first_draw = false;
                let mut cells = Vec::with_capacity(chain_layout.cells.len());
                for &c in &chain_layout.cells {
                    cells.push(json_value(&row[c], integer).map_err(|m| DrawsError::Csv {
                        path: chain.path.display().to_string(),
                        message: format!("`{}`: {m}", variable.column),
                    })?);
                }
                nested(&mut text, &layout.shape, &mut cells.into_iter());
            }
        }
        text.push(']');
        entries.push(format!("\"{}\": {text}", variable.name));
    }

    out.push_str(&entries.join(",\n"));
    out.push_str("\n}\n");

    let mut warnings = Vec::new();
    if let Some(td) = find_top_level_blocks(stage2_source)
        .into_iter()
        .find(|b| b.kind == BlockKind::TransformedData)
    {
        if stage2_source[td.body_range].contains("_rng(") {
            warnings.push(
                "`transformed data` draws random numbers (`_rng`), and stage 2 runs it again: \
                 its values there can differ from stage 1's"
                    .to_string(),
            );
        }
    }
    if out.len() > 500 * 1024 * 1024 {
        warnings.push(format!(
            "stage 2's data is {} MB; `--thin <k>` keeps every k-th draw",
            out.len() / (1024 * 1024)
        ));
    }

    Ok(Stage2Data {
        json: out,
        draws,
        warnings,
    })
}

fn layout_for(chain: &ChainDraws, column: &str) -> Result<Layout, DrawsError> {
    layout(&chain.columns, column)
        .map_err(|message| DrawsError::Csv {
            path: chain.path.display().to_string(),
            message,
        })?
        .ok_or_else(|| DrawsError::Csv {
            path: chain.path.display().to_string(),
            message: format!("no columns for `{column}`"),
        })
}

/// Where a result came from: written as the result's `_provenance`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance {
    pub source: String,
    pub stage2: String,
    pub stage2_sha256: String,
    pub draw_files: Vec<String>,
    pub draws: usize,
    pub thin: usize,
    pub seed: u64,
    /// What ran stage 2: `CmdStan 2.39.0`, `BridgeStan`.
    pub runner: String,
}

/// The result file: every output of the block by name, then
/// `_provenance`. `names` and `values` are stage 2's flattened output
/// (`x.1`, `x.2`, ...), as a CSV row or BridgeStan has them.
pub fn render_output(
    manifest: &ManifestFile,
    names: &[String],
    values: &[String],
    provenance: &Provenance,
) -> Result<String, DrawsError> {
    let mut entries = Vec::new();
    for output in &manifest.outputs {
        let found = layout(names, output)
            .map_err(DrawsError::Data)?
            .ok_or_else(|| {
                DrawsError::Data(format!("stage 2's output has no value for `{output}`"))
            })?;
        let mut cells = Vec::with_capacity(found.cells.len());
        for &c in &found.cells {
            cells.push(shortest(&values[c]).map_err(DrawsError::Data)?);
        }
        let mut text = String::new();
        nested(&mut text, &found.shape, &mut cells.into_iter());
        entries.push(format!(
            "  {}: {text}",
            serde_json::to_string(output).expect("a string")
        ));
    }
    let strings = |items: &[String]| {
        items
            .iter()
            .map(|s| serde_json::to_string(s).expect("a string"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    entries.push(format!(
        "  \"_provenance\": {{\n    \"laplace\": {},\n    \"source\": {},\n    \"stage2\": {},\n    \
         \"stage2_sha256\": {},\n    \"draw_files\": [{}],\n    \"draws\": {},\n    \"thin\": {},\n    \
         \"seed\": {},\n    \"runner\": {}\n  }}",
        serde_json::to_string(crate::version::VERSION).expect("a string"),
        serde_json::to_string(&provenance.source).expect("a string"),
        serde_json::to_string(&provenance.stage2).expect("a string"),
        serde_json::to_string(&provenance.stage2_sha256).expect("a string"),
        strings(&provenance.draw_files),
        provenance.draws,
        provenance.thin,
        provenance.seed,
        serde_json::to_string(&provenance.runner).expect("a string"),
    ));
    Ok(format!("{{\n{}\n}}\n", entries.join(",\n")))
}

/// The CSV base names `read_csv` must keep for `manifest`.
pub fn csv_columns(manifest: &ManifestFile) -> Vec<&str> {
    manifest
        .variables
        .iter()
        .map(|v| v.column.as_str())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn variable(name: &str, block: &str, element: &str, dims: &[&str]) -> ManifestVariable {
        ManifestVariable {
            name: name.to_string(),
            column: name.to_string(),
            block: block.to_string(),
            element: element.to_string(),
            dims: dims.iter().map(|d| d.to_string()).collect(),
        }
    }

    fn manifest(variables: Vec<ManifestVariable>, outputs: &[&str]) -> ManifestFile {
        ManifestFile {
            format: 1,
            source: "m.laplace".into(),
            stage1: "m.stan".into(),
            stage2: "m.posterior.stan".into(),
            draws: DRAWS.into(),
            variables,
            sizes: Vec::new(),
            outputs: outputs.iter().map(|o| o.to_string()).collect(),
        }
    }

    fn csv(path: &str, text: &str, keep: &[&str]) -> ChainDraws {
        read_csv(Path::new(path), text, keep).unwrap()
    }

    const CMDSTAN_CSV: &str = "\
# model = m_model
#   method = sample (Default)
#     sample
#       num_samples = 2
#       num_warmup = 3
#       save_warmup = true
#       thin = 2
#   random
#     seed = 42
lp__,accept_stat__,mu,beta.1,beta.2
-1,0.9,10,11,12
-2,0.9,20,21,22
# Adaptation terminated
-3,0.9,30,31,32
-4,0.9,40,41,42
#  Elapsed Time: 0.1 seconds
";

    #[test]
    fn a_cmdstan_csv_keeps_the_asked_columns_and_drops_saved_warmup() {
        let c = csv("a.csv", CMDSTAN_CSV, &["mu", "lp__"]);
        assert_eq!(c.columns, ["lp__", "mu"]);
        // ceil(3 warmup / thin 2) = 2 warmup rows dropped.
        assert_eq!(c.rows, vec![vec!["-3", "30"], vec!["-4", "40"]]);
        assert_eq!(c.seed, Some(42));
    }

    #[test]
    fn without_saved_warmup_every_row_is_a_draw() {
        let text = "# save_warmup = 0\n# num_warmup = 1000\nmu\n1\n2\n";
        assert_eq!(csv("a.csv", text, &["mu"]).rows.len(), 2);
        // `mu` is not `mu_raw`.
        let text = "mu_raw,mu\n1,2\n";
        assert_eq!(csv("a.csv", text, &["mu"]).columns, ["mu"]);
    }

    #[test]
    fn a_short_row_is_an_error_with_its_line() {
        let err = read_csv(Path::new("a.csv"), "mu,s\n1,2\n3\n", &["mu"]).unwrap_err();
        assert!(err.to_string().contains("line 3 has 1 values"), "{err}");
    }

    #[test]
    fn chains_are_thinned_then_pooled_in_order() {
        let m = manifest(vec![variable("mu", "parameters", "real", &[])], &[]);
        let a = csv("a.csv", "mu\n1\n2\n3\n", &["mu"]);
        let b = csv("b.csv", "mu\n4\n5\n", &["mu"]);
        let data = stage2_data(&m, "", &[a, b], None, 2).unwrap();
        assert_eq!(data.draws, 3);
        assert_eq!(data.json, "{\n\"laplace__draws\": 3,\n\"mu\": [1,3,4]\n}\n");
    }

    #[test]
    fn a_matrix_is_rebuilt_as_rows_from_column_major_columns() {
        let mut m = manifest(
            vec![variable(
                "S",
                "parameters",
                "matrix",
                &["laplace__dim_S_1", "laplace__dim_S_1"],
            )],
            &[],
        );
        m.sizes = vec![ManifestSize {
            name: "laplace__dim_S_1".into(),
            variable: "S".into(),
            dim: 1,
        }];
        // CmdStan writes S.1.1, S.2.1, S.1.2, S.2.2.
        let c = csv("a.csv", "S.1.1,S.2.1,S.1.2,S.2.2\n1,2,3,4\n", &["S"]);
        let data = stage2_data(&m, "", &[c], None, 1).unwrap();
        assert!(
            data.json.contains("\"laplace__dim_S_1\": 2,\n"),
            "{}",
            data.json
        );
        assert!(
            data.json.contains("\"S\": [[[1,3],[2,4]]]"),
            "{}",
            data.json
        );
    }

    #[test]
    fn values_are_written_as_stan_reads_them() {
        let m = manifest(
            vec![
                variable("x", "generated quantities", "real", &["3"]),
                variable("k", "generated quantities", "int", &[]),
            ],
            &[],
        );
        let c = csv("a.csv", "x.1,x.2,x.3,k\nnan,-inf,1e-05,3.0\n", &["x", "k"]);
        let data = stage2_data(&m, "", &[c], None, 1).unwrap();
        assert!(
            data.json.contains("\"x\": [[\"NaN\",\"-Inf\",1e-05]]"),
            "{}",
            data.json
        );
        assert!(data.json.contains("\"k\": [3]"), "{}", data.json);
    }

    #[test]
    fn the_users_data_comes_first_and_unchanged() {
        let m = manifest(vec![variable("mu", "parameters", "real", &[])], &[]);
        let c = csv("a.csv", "mu\n1\n", &["mu"]);
        let data = stage2_data(&m, "", &[c], Some(r#"{"y": [1.5, 2], "N": 2}"#), 1).unwrap();
        assert_eq!(
            data.json,
            "{\n\"N\": 2,\n\"y\": [1.5,2],\n\"laplace__draws\": 1,\n\"mu\": [1]\n}\n"
        );
        let err =
            stage2_data(&m, "", &[csv("a.csv", "mu\n1\n", &["mu"])], Some("[1]"), 1).unwrap_err();
        assert!(err.to_string().contains("not a JSON object"), "{err}");
    }

    #[test]
    fn a_missing_generated_quantity_says_how_to_get_it() {
        let m = manifest(
            vec![variable("y_rep", "generated quantities", "real", &[])],
            &[],
        );
        let c = csv("a.csv", "mu\n1\n", &["y_rep"]);
        let err = stage2_data(&m, "", &[c], None, 1).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("a.csv has no column for `y_rep`"), "{text}");
        assert!(text.contains("generated quantities"), "{text}");
    }

    /// A file `laplace sample --variables` cut down: every missing
    /// variable is named, and the help says where they went.
    #[test]
    fn a_filtered_file_names_every_missing_variable() {
        let m = manifest(
            vec![
                variable("mu", "parameters", "real", &[]),
                variable("tau", "parameters", "real", &[]),
                variable("b", "transformed parameters", "vector", &["K"]),
            ],
            &[],
        );
        let text = "# laplace_variables = mu\nlp__,mu\n0,1\n";
        let c = csv("a.csv", text, &["mu", "tau", "b"]);
        let text = stage2_data(&m, "", &[c], None, 1).unwrap_err().to_string();
        assert!(
            text.contains("no column for `tau` (parameters), `b` (transformed parameters)"),
            "{text}"
        );
        assert!(text.contains("saved with `--variables mu`"), "{text}");
    }

    #[test]
    fn chains_with_different_columns_are_refused() {
        let m = manifest(vec![variable("b", "parameters", "vector", &["K"])], &[]);
        let a = csv("a.csv", "b.1,b.2\n1,2\n", &["b"]);
        let b = csv("b.csv", "b.1\n1\n", &["b"]);
        let err = stage2_data(&m, "", &[a, b], None, 1).unwrap_err();
        assert!(matches!(err, DrawsError::ChainsDisagree { .. }), "{err}");
    }

    #[test]
    fn a_wrong_rank_is_refused() {
        let m = manifest(vec![variable("b", "parameters", "vector", &["K"])], &[]);
        let c = csv("a.csv", "b\n1\n", &["b"]);
        let err = stage2_data(&m, "", &[c], None, 1).unwrap_err();
        assert!(
            matches!(
                err,
                DrawsError::Rank {
                    found: 0,
                    expected: 1,
                    ..
                }
            ),
            "{err}"
        );
    }

    #[test]
    fn rng_in_transformed_data_is_a_warning() {
        let m = manifest(vec![variable("mu", "parameters", "real", &[])], &[]);
        let stage2 = "transformed data {\n  real z = normal_rng(0, 1);\n}\n";
        let c = csv("a.csv", "mu\n1\n", &["mu"]);
        let data = stage2_data(&m, stage2, &[c], None, 1).unwrap();
        assert_eq!(data.warnings.len(), 1);
        assert!(data.warnings[0].contains("_rng"));
    }

    #[test]
    fn the_result_names_every_output_in_order() {
        let m = manifest(vec![], &["q", "v", "k"]);
        let names: Vec<String> = ["lp__", "q", "v.1", "v.2", "k"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let values: Vec<String> = ["0", "0.53056997726599997", "1e300", "nan", "3"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let provenance = Provenance {
            source: "m.laplace".into(),
            stage2: "build/m.posterior.stan".into(),
            stage2_sha256: "ab".into(),
            draw_files: vec!["a.csv".into()],
            draws: 10,
            thin: 1,
            seed: 7,
            runner: "CmdStan".into(),
        };
        let text = render_output(&m, &names, &values, &provenance).unwrap();
        assert!(
            text.starts_with(
                "{\n  \"q\": 0.530569977266,\n  \"v\": [1e300,\"NaN\"],\n  \"k\": 3,\n  \"_provenance\": {\n"
            ),
            "{text}"
        );
        assert!(text.contains("\"draw_files\": [\"a.csv\"],"), "{text}");
        serde_json::from_str::<serde_json::Value>(&text).unwrap();
    }

    #[test]
    fn a_manifest_of_another_format_is_refused() {
        let err = ManifestFile::parse(Path::new("m.json"), r#"{"format": 2}"#).unwrap_err();
        assert!(
            matches!(err, DrawsError::ManifestFormat { found: 2, .. }),
            "{err}"
        );
        assert!(err.to_string().contains("laplace build"));
    }

    #[test]
    fn json_number_grammar() {
        for good in ["0", "-1", "1.5", "1e-05", "2E+10", "-0.25"] {
            assert!(is_json_number(good), "{good}");
        }
        for bad in ["01", ".5", "1.", "+1", "1e", "nan", ""] {
            assert!(!is_json_number(bad), "{bad}");
        }
    }
}
