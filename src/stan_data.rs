//! A Stan model's data, in the form a Stan interface takes: JSON text.
//!
//! `--data` is a JSON file (passed through as it is), an `.npz`, or a
//! directory of `.npy` files. Arrays are converted to JSON here: one per
//! variable of the model's `data` block, row-major with Stan's index order
//! (`matrix[N, K]` is `(N, K)`, `array[J] vector[K]` is `(J, K)`).
//!
//! What can be checked without evaluating a size is checked here, against
//! the declaration: an array for every variable, integers for `int`, the
//! number of dimensions. The sizes themselves are expressions, which
//! laplace does not read; Stan checks those and names the variable.

use std::path::Path;

use thiserror::Error;

use crate::arrays::{is_array_data, ArrayError, Arrays, Kind, Values};
use crate::parser::blocks::{find_top_level_blocks, BlockKind};
use crate::parser::declarations::typed_declarations;
use crate::posterior::lift;

#[derive(Debug, Error)]
pub enum StanDataError {
    #[error("cannot read {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },

    #[error(transparent)]
    Arrays(#[from] ArrayError),

    #[error(
        "{path} has no array `{name}`, which the model declares as `{declared} {name}`; it has: \
         {found}"
    )]
    Missing {
        path: String,
        name: String,
        declared: String,
        found: String,
    },

    #[error("{path}: `{name}` is declared `{declared}`, and its array {problem}")]
    Mismatch {
        path: String,
        name: String,
        declared: String,
        problem: String,
    },
}

/// One variable of the `data` block.
struct Declared {
    name: String,
    /// The type as written, on one line.
    text: String,
    /// `None` for a type arrays cannot hold (complex numbers). A tuple is
    /// not read as a declaration at all, and Stan reports it missing.
    shape: Option<lift::Shape>,
}

fn data_block(stan_source: &str) -> Vec<Declared> {
    let Some(block) = find_top_level_blocks(stan_source)
        .into_iter()
        .find(|b| b.kind == BlockKind::Data)
    else {
        return vec![];
    };
    let body = &stan_source[block.body_range];
    typed_declarations(body)
        .into_iter()
        .filter(|d| d.depth == 0)
        .flat_map(|d| {
            let text = &body[d.type_range.clone()];
            let shown = text.split_whitespace().collect::<Vec<_>>().join(" ");
            let shape = lift::shape(text).ok();
            d.names.into_iter().map(move |n| Declared {
                name: n.name,
                text: shown.clone(),
                shape: shape.clone(),
            })
        })
        .collect()
}

/// `path` as JSON text for the model in `stan_source`. `only` names the
/// variables to convert (stage 2's `data` block also declares the draws,
/// which are not the user's); `None` means every one.
pub fn read(
    path: &Path,
    stan_source: &str,
    only: Option<&[String]>,
) -> Result<String, StanDataError> {
    if !is_array_data(path) {
        return std::fs::read_to_string(path).map_err(|source| StanDataError::Io {
            path: path.display().to_string(),
            source,
        });
    }
    let arrays = Arrays::open(path)?;
    let mut entries = vec![];
    for d in data_block(stan_source) {
        if only.is_some_and(|names| !names.contains(&d.name)) {
            continue;
        }
        entries.push(format!("\"{}\": {}", d.name, variable(&arrays, &d)?));
    }
    Ok(format!("{{\n{}\n}}\n", entries.join(",\n")))
}

fn variable(arrays: &Arrays, d: &Declared) -> Result<String, StanDataError> {
    let mismatch = |problem: String| StanDataError::Mismatch {
        path: arrays.path().display().to_string(),
        name: d.name.clone(),
        declared: d.text.clone(),
        problem,
    };
    let Some(info) = arrays.info(&d.name)? else {
        return Err(StanDataError::Missing {
            path: arrays.path().display().to_string(),
            name: d.name.clone(),
            declared: d.text.clone(),
            found: arrays.names().join(", "),
        });
    };
    let Some(shape) = &d.shape else {
        return Err(mismatch(
            "cannot hold that type. help: give this model's data as JSON".to_string(),
        ));
    };
    let is_int = shape.element == "int";
    if let Some(problem) = wrong_type(info.kind, &info.descr, is_int) {
        return Err(mismatch(problem));
    }
    if info.shape.len() != shape.dims.len() {
        return Err(mismatch(format!(
            "has shape {}: {} dimension(s), not {}",
            info.shape_text(),
            info.shape.len(),
            shape.dims.len()
        )));
    }
    let (info, values) = arrays.read(&d.name)?.expect("it has a header");
    let mut out = String::new();
    match values {
        Values::Int(v) => nested(&mut out, &info.shape, &mut v.iter().map(i64::to_string)),
        Values::Real(v) => nested(&mut out, &info.shape, &mut v.iter().map(|x| real(*x))),
    }
    Ok(out)
}

/// Why an array of this type cannot be an `int` or a real variable.
pub fn wrong_type(kind: Kind, descr: &str, is_int: bool) -> Option<String> {
    match (kind, is_int) {
        (Kind::Int | Kind::Uint, _) | (Kind::Float, false) => None,
        (Kind::Float, true) => Some(format!(
            "holds floats ({descr}). help: save it with an integer dtype (`x.astype(int)`)"
        )),
        (Kind::Bool, _) => {
            Some("holds booleans. help: save it with a numeric dtype (`x.astype(int)`)".to_string())
        }
        (Kind::Other, _) => Some(format!("holds {descr}, not numbers")),
    }
}

/// A real as Stan's JSON has it: the shortest decimal that reads back as
/// the same number, the non-finite ones as strings.
fn real(x: f64) -> String {
    if x.is_nan() {
        "\"NaN\"".to_string()
    } else if x.is_infinite() {
        if x > 0.0 { "\"Inf\"" } else { "\"-Inf\"" }.to_string()
    } else {
        format!("{x:?}")
    }
}

fn nested(out: &mut String, shape: &[usize], cells: &mut impl Iterator<Item = String>) {
    let Some((n, rest)) = shape.split_first() else {
        out.push_str(&cells.next().expect("one value per cell"));
        return;
    };
    out.push('[');
    for i in 0..*n {
        if i > 0 {
            out.push(',');
        }
        nested(out, rest, cells);
    }
    out.push(']');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrays::NpzWriter;

    const MODEL: &str = "data {\n  int<lower=0> N, K;\n  array[N] int y;\n  matrix[N, K] x;\n  \
                         real s;\n}\nparameters { real mu; }\n";

    /// An integer `.npy`, which laplace reads but never writes.
    fn int_npy(shape: &str, v: &[i64]) -> Vec<u8> {
        let dict = format!("{{'descr': '<i8', 'fortran_order': False, 'shape': {shape}, }}\n");
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((dict.len() as u16).to_le_bytes());
        out.extend(dict.as_bytes());
        out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        out
    }

    /// `x` and `s` are floats, the rest ints.
    fn npz(dir: &Path, y: Vec<u8>, x_shape: &[usize]) -> std::path::PathBuf {
        let path = dir.join("d.npz");
        let mut w = NpzWriter::new(std::fs::File::create(&path).unwrap());
        w.bytes("N.npy", &int_npy("()", &[2])).unwrap();
        w.bytes("K.npy", &int_npy("()", &[3])).unwrap();
        w.bytes("y.npy", &y).unwrap();
        let n = x_shape.iter().product::<usize>();
        w.array("x", x_shape, (0..n).map(|i| i as f64 + 0.1))
            .unwrap();
        w.array("s", &[], std::iter::once(f64::INFINITY)).unwrap();
        w.array("unused", &[1], std::iter::once(0.0)).unwrap();
        w.finish().unwrap();
        path
    }

    #[test]
    fn arrays_become_stans_json() {
        let dir = tempfile::tempdir().unwrap();
        let path = npz(dir.path(), int_npy("(2,)", &[1, -1]), &[2, 3]);
        assert_eq!(
            read(&path, MODEL, None).unwrap(),
            "{\n\"N\": 2,\n\"K\": 3,\n\"y\": [1,-1],\n\"x\": [[0.1,1.1,2.1],[3.1,4.1,5.1]],\n\
             \"s\": \"Inf\"\n}\n"
        );
        assert_eq!(
            read(&path, MODEL, Some(&["N".to_string()])).unwrap(),
            "{\n\"N\": 2\n}\n"
        );
    }

    #[test]
    fn mismatches_name_the_variable_its_type_and_the_array() {
        let dir = tempfile::tempdir().unwrap();
        let path = npz(dir.path(), int_npy("(2,)", &[1, 2]), &[6]);
        let e = read(&path, MODEL, None).unwrap_err().to_string();
        assert!(
            e.contains(
                "`x` is declared `matrix[N, K]`, and its array has shape (6,): 1 dimension(s), \
                 not 2"
            ),
            "{e}"
        );
        let e = read(&path, "data { int s; }", None)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("`s` is declared `int`, and its array holds floats (<f8)"),
            "{e}"
        );
        let e = read(&path, "data { real z; }", None)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("no array `z`") && e.contains("N, K, y, x, s, unused"),
            "{e}"
        );
        let e = read(&path, "data { complex s; }", None)
            .unwrap_err()
            .to_string();
        assert!(e.contains("data as JSON"), "{e}");
    }

    #[test]
    fn empty_dimensions_and_json_files() {
        let mut out = String::new();
        nested(&mut out, &[3, 0], &mut std::iter::empty());
        assert_eq!(out, "[[],[],[]]");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("d.json");
        std::fs::write(&path, "{\"N\": 1}").unwrap();
        assert_eq!(read(&path, MODEL, None).unwrap(), "{\"N\": 1}");
    }
}
