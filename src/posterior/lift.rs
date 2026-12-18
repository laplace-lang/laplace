//! The type a model variable has in stage 2, where it is data: one value
//! per draw.
//!
//! `real<lower=0> sigma` becomes `array[laplace__draws] real sigma`,
//! `simplex[K] w` becomes `array[laplace__draws] vector[K] w`. Lifting is
//! a rewrite of the *type text* only. Nothing here knows what a size
//! expression means: sizes are copied as written, and the caller decides
//! whether stage 2's data block can still evaluate them.
//!
//! The mapping, for the element type (spec §4.2):
//!
//! | Declared | In stage 2 |
//! | --- | --- |
//! | `real<…>`, `int<…>`, `vector<…>[N]`, … | the same, without `<…>` |
//! | `simplex`, `unit_vector`, `ordered`, `positive_ordered`, `sum_to_zero_vector` `[K]` | `vector[K]` |
//! | `cov_matrix`, `corr_matrix`, `cholesky_factor_corr` `[K]` | `matrix[K, K]` |
//! | `cholesky_factor_cov[M]` / `[M, N]` | `matrix[M, M]` / `matrix[M, N]` |
//! | `column_stochastic_matrix`, `row_stochastic_matrix`, `sum_to_zero_matrix` `[N, M]` | `matrix[N, M]` |
//! | `complex…`, `tuple(…)` | not supported yet |

/// What a lifted variable is made of: its element type and every size,
/// array sizes first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    /// `real`, `int`, `vector`, `row_vector` or `matrix`.
    pub element: &'static str,
    /// Every dimension of one draw, as written: array sizes, then the
    /// element's own (one for a vector, two for a matrix). A square
    /// type written with one size (`cov_matrix[K]`) has it twice.
    pub dims: Vec<String>,
    /// How many of `dims` are array sizes.
    pub array_rank: usize,
}

/// Why a type cannot be lifted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiftError {
    /// A type laplace knows but stage 2 does not support yet.
    Unsupported(String),
    /// Type text this module cannot read.
    Unreadable,
}

impl Shape {
    /// The stage 2 declaration type for these per-draw dims (which may
    /// have been renamed by the caller): `array[<draws>, <array dims>]`
    /// then the element type with its sizes.
    pub fn lifted(&self, draws: &str, dims: &[String]) -> String {
        let (array, element) = dims.split_at(self.array_rank);
        let mut out = format!("array[{draws}");
        for dim in array {
            out.push_str(", ");
            out.push_str(dim);
        }
        out.push_str("] ");
        out.push_str(self.element);
        if !element.is_empty() {
            out.push('[');
            out.push_str(&element.join(", "));
            out.push(']');
        }
        out
    }
}

/// Read a declaration's type text (`array[N] vector<lower=0>[K]`) into a
/// [`Shape`].
pub fn shape(type_text: &str) -> Result<Shape, LiftError> {
    let mut rest = type_text.trim();
    let mut dims = Vec::new();

    let (mut keyword, after) = split_word(rest).ok_or(LiftError::Unreadable)?;
    rest = after;
    if keyword == "array" {
        let (sizes, after) = bracketed(rest, '[', ']').ok_or(LiftError::Unreadable)?;
        dims.extend(split_top_level(sizes));
        let (element, after) = split_word(after).ok_or(LiftError::Unreadable)?;
        keyword = element;
        rest = after;
    }
    let array_rank = dims.len();

    // Constraints are dropped: a draw already satisfies them, and stage 2
    // reads draws as data.
    if rest.trim_start().starts_with('<') {
        let (_, after) = bracketed(rest, '<', '>').ok_or(LiftError::Unreadable)?;
        rest = after;
    }
    let sizes = if rest.trim_start().starts_with('[') {
        let (sizes, after) = bracketed(rest, '[', ']').ok_or(LiftError::Unreadable)?;
        rest = after;
        split_top_level(sizes)
    } else {
        Vec::new()
    };
    if !rest.trim().is_empty() {
        return Err(LiftError::Unreadable);
    }

    let (element, element_dims) = match (keyword, sizes.len()) {
        ("real" | "int", 0) => (keyword_static(keyword), vec![]),
        ("vector" | "row_vector", 1) => (keyword_static(keyword), sizes),
        ("simplex" | "unit_vector" | "ordered" | "positive_ordered" | "sum_to_zero_vector", 1) => {
            ("vector", sizes)
        }
        (
            "matrix" | "column_stochastic_matrix" | "row_stochastic_matrix" | "sum_to_zero_matrix",
            2,
        ) => ("matrix", sizes),
        ("cov_matrix" | "corr_matrix" | "cholesky_factor_corr" | "cholesky_factor_cov", 1) => {
            ("matrix", vec![sizes[0].clone(), sizes[0].clone()])
        }
        ("cholesky_factor_cov", 2) => ("matrix", sizes),
        (
            "complex" | "complex_vector" | "complex_row_vector" | "complex_matrix" | "tuple"
            | "void",
            _,
        ) => return Err(LiftError::Unsupported(keyword.to_string())),
        _ => return Err(LiftError::Unreadable),
    };
    dims.extend(element_dims);
    Ok(Shape {
        element,
        dims,
        array_rank,
    })
}

fn keyword_static(keyword: &str) -> &'static str {
    match keyword {
        "real" => "real",
        "int" => "int",
        "vector" => "vector",
        "row_vector" => "row_vector",
        _ => unreachable!("only called for plain element types"),
    }
}

/// The leading identifier of `text`, and what follows it.
fn split_word(text: &str) -> Option<(&str, &str)> {
    let text = text.trim_start();
    let end = text
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(text.len());
    (end > 0).then(|| (&text[..end], &text[end..]))
}

/// The contents of the bracket pair `text` starts with, and what follows
/// the closer. Nested brackets of every kind are skipped over.
fn bracketed(text: &str, open: char, close: char) -> Option<(&str, &str)> {
    let text = text.trim_start();
    if !text.starts_with(open) {
        return None;
    }
    let mut depth = 0i32;
    for (i, c) in text.char_indices() {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return Some((&text[1..i], &text[i + 1..]));
            }
        }
    }
    None
}

/// Split a size list at its top-level commas: `N, size(x[1, 2])` is two
/// sizes.
fn split_top_level(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0;
    for (i, c) in text.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(text[start..i].trim().to_string());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(text[start..].trim().to_string());
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lift(type_text: &str) -> String {
        let shape = shape(type_text).unwrap();
        shape.lifted("S", &shape.dims)
    }

    #[test]
    fn scalars_lose_their_constraints() {
        assert_eq!(lift("real"), "array[S] real");
        assert_eq!(lift("real<lower=0>"), "array[S] real");
        assert_eq!(lift("real<offset=mu, multiplier=tau>"), "array[S] real");
        assert_eq!(lift("int<lower=0, upper=N>"), "array[S] int");
    }

    #[test]
    fn arrays_gain_a_leading_draw_dimension() {
        assert_eq!(lift("array[N] real"), "array[S, N] real");
        assert_eq!(lift("array[N, M] real<lower=0>"), "array[S, N, M] real");
        assert_eq!(lift("array[J] vector<lower=0>[K]"), "array[S, J] vector[K]");
    }

    #[test]
    fn vectors_and_matrices_keep_their_sizes() {
        assert_eq!(lift("vector[K]"), "array[S] vector[K]");
        assert_eq!(lift("row_vector<lower=0>[K]"), "array[S] row_vector[K]");
        assert_eq!(lift("matrix[N, M]"), "array[S] matrix[N, M]");
        assert_eq!(
            lift("matrix<lower=0>[N, size(x)]"),
            "array[S] matrix[N, size(x)]"
        );
    }

    #[test]
    fn constrained_vectors_become_vectors() {
        for t in [
            "simplex",
            "unit_vector",
            "ordered",
            "positive_ordered",
            "sum_to_zero_vector",
        ] {
            assert_eq!(lift(&format!("{t}[K]")), "array[S] vector[K]", "{t}");
        }
    }

    #[test]
    fn constrained_matrices_become_matrices() {
        for t in [
            "cov_matrix",
            "corr_matrix",
            "cholesky_factor_corr",
            "cholesky_factor_cov",
        ] {
            assert_eq!(lift(&format!("{t}[K]")), "array[S] matrix[K, K]", "{t}");
        }
        assert_eq!(lift("cholesky_factor_cov[M, N]"), "array[S] matrix[M, N]");
        for t in [
            "column_stochastic_matrix",
            "row_stochastic_matrix",
            "sum_to_zero_matrix",
        ] {
            assert_eq!(lift(&format!("{t}[N, M]")), "array[S] matrix[N, M]", "{t}");
        }
        assert_eq!(lift("array[J] cov_matrix[K]"), "array[S, J] matrix[K, K]");
    }

    #[test]
    fn dims_list_every_size_of_one_draw() {
        let s = shape("array[J] cov_matrix[K]").unwrap();
        assert_eq!(s.dims, vec!["J", "K", "K"]);
        assert_eq!(s.array_rank, 1);
        assert_eq!(s.element, "matrix");
    }

    #[test]
    fn complex_and_tuple_types_are_not_supported_yet() {
        assert_eq!(
            shape("complex").unwrap_err(),
            LiftError::Unsupported("complex".into())
        );
        assert_eq!(
            shape("array[N] complex_vector[K]").unwrap_err(),
            LiftError::Unsupported("complex_vector".into())
        );
    }

    #[test]
    fn a_wrong_number_of_sizes_is_unreadable() {
        assert_eq!(shape("vector").unwrap_err(), LiftError::Unreadable);
        assert_eq!(shape("matrix[N]").unwrap_err(), LiftError::Unreadable);
        assert_eq!(shape("real[N]").unwrap_err(), LiftError::Unreadable);
    }
}
