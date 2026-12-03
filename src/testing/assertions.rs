//! The test assertions: their meaning, independent of any backend, and their
//! Stan implementation.
//!
//! **Semantics** (any backend must implement exactly these):
//! - `expect_true(c)`: passes when `c` is non-zero.
//! - `expect_eq(a, b)` on integers: passes when `a == b`.
//! - `expect_near(a, b, tol)`: passes when `a == b` (so `+inf` equals
//!   `+inf`), or when both are finite and `|a - b| <= tol`.
//! - `expect_rel_near(a, b, tol)`: the same, with
//!   `|a - b| <= tol * max(|a|, |b|)`.
//! - NaN never passes a comparison, not even against NaN.
//! - The near forms also take `vector`, `row_vector`, `matrix` and
//!   `array[] real`: sizes (or shapes) must match, then every element must
//!   pass. The first failing element is reported.
//!
//! By convention the first argument is the value under test and the second
//! the expected one.
//!
//! **Protocol.** A failing assertion prints one line,
//! `LAPLACE_TEST FAIL <id> <kind> <values...>`, and returns; the test goes on.
//! `<id>` names the call site, which the runner knows (file, line, test).
//! Stan functions cannot take strings, which is why the site is an id that
//! [`crate::testing`] appends as an extra last argument, rather than a name.
//!
//! | kind | values | meaning |
//! | --- | --- | --- |
//! | `false` | | `expect_true` failed |
//! | `unequal` | a b | `expect_eq` failed |
//! | `value` | a b diff tol | scalar near failed |
//! | `element` | i a b diff tol | element `i` of a vector or array failed |
//! | `element2` | i j a b diff tol | element `[i, j]` of a matrix failed |
//! | `size` | na nb | element counts differ |
//! | `shape` | ra ca rb cb | matrix shapes differ |

/// The assertions a test body may call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssertionKind {
    True,
    Eq,
    Near,
    RelNear,
}

impl AssertionKind {
    pub const ALL: [AssertionKind; 4] = [
        AssertionKind::True,
        AssertionKind::Eq,
        AssertionKind::Near,
        AssertionKind::RelNear,
    ];

    pub fn name(self) -> &'static str {
        match self {
            AssertionKind::True => "expect_true",
            AssertionKind::Eq => "expect_eq",
            AssertionKind::Near => "expect_near",
            AssertionKind::RelNear => "expect_rel_near",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == name)
    }
}

/// The Stan definitions of every assertion, for the test program's
/// `functions { }` block. Indented two spaces.
pub fn stan_definitions() -> String {
    let mut out = String::from(
        "  // -- laplace test assertions. Each takes the call site's id as its last\n\
         \x20 // argument; `laplace test` appends it. A failure prints one line and returns.\n\
         \x20 int laplace_test_close(real a, real b, real tol, int relative) {\n\
         \x20   if (a == b) return 1;\n\
         \x20   if (is_nan(a) || is_nan(b) || is_inf(a) || is_inf(b)) return 0;\n\
         \x20   if (relative) return abs(a - b) <= tol * fmax(abs(a), abs(b));\n\
         \x20   return abs(a - b) <= tol;\n\
         \x20 }\n\
         \x20 void expect_true(int condition, int id) {\n\
         \x20   if (!condition) print(\"LAPLACE_TEST FAIL \", id, \" false\");\n\
         \x20 }\n\
         \x20 void expect_eq(int a, int b, int id) {\n\
         \x20   if (a != b) print(\"LAPLACE_TEST FAIL \", id, \" unequal \", a, \" \", b);\n\
         \x20 }\n",
    );
    for (name, relative) in [("expect_near", 0), ("expect_rel_near", 1)] {
        out.push_str(&format!(
            "  void {name}(real a, real b, real tol, int id) {{\n\
             \x20   if (!laplace_test_close(a, b, tol, {relative}))\n\
             \x20     print(\"LAPLACE_TEST FAIL \", id, \" value \", a, \" \", b, \" \", abs(a - b), \" \", tol);\n\
             \x20 }}\n"
        ));
        for ty in ["vector", "row_vector", "array[] real"] {
            out.push_str(&format!(
                "  void {name}({ty} a, {ty} b, real tol, int id) {{\n\
                 \x20   if (num_elements(a) != num_elements(b)) {{\n\
                 \x20     print(\"LAPLACE_TEST FAIL \", id, \" size \", num_elements(a), \" \", num_elements(b));\n\
                 \x20     return;\n\
                 \x20   }}\n\
                 \x20   for (i in 1:num_elements(a)) {{\n\
                 \x20     if (!laplace_test_close(a[i], b[i], tol, {relative})) {{\n\
                 \x20       print(\"LAPLACE_TEST FAIL \", id, \" element \", i, \" \", a[i], \" \", b[i], \" \", abs(a[i] - b[i]), \" \", tol);\n\
                 \x20       return;\n\
                 \x20     }}\n\
                 \x20   }}\n\
                 \x20 }}\n"
            ));
        }
        out.push_str(&format!(
            "  void {name}(matrix a, matrix b, real tol, int id) {{\n\
             \x20   if (rows(a) != rows(b) || cols(a) != cols(b)) {{\n\
             \x20     print(\"LAPLACE_TEST FAIL \", id, \" shape \", rows(a), \" \", cols(a), \" \", rows(b), \" \", cols(b));\n\
             \x20     return;\n\
             \x20   }}\n\
             \x20   for (i in 1:rows(a)) {{\n\
             \x20     for (j in 1:cols(a)) {{\n\
             \x20       if (!laplace_test_close(a[i, j], b[i, j], tol, {relative})) {{\n\
             \x20         print(\"LAPLACE_TEST FAIL \", id, \" element2 \", i, \" \", j, \" \", a[i, j], \" \", b[i, j], \" \", abs(a[i, j] - b[i, j]), \" \", tol);\n\
             \x20         return;\n\
             \x20       }}\n\
             \x20     }}\n\
             \x20   }}\n\
             \x20 }}\n"
        ));
    }
    out
}

/// A human sentence for one failure line's `<kind> <values...>`, given the
/// assertion that printed it. `None` if the line is malformed.
pub fn describe_failure(kind: AssertionKind, words: &[&str]) -> Option<String> {
    let tolerance = |diff: &str, tol: &str| match kind {
        AssertionKind::RelNear => {
            format!("|difference| {diff} > {tol} x max(|got|, |expected|)")
        }
        _ => format!("|difference| {diff} > tolerance {tol}"),
    };
    Some(match words {
        ["false"] => "condition is false".to_string(),
        ["unequal", a, b] => format!("got {a}, expected {b}"),
        ["value", a, b, diff, tol] => {
            format!("got {a}, expected {b} ({})", tolerance(diff, tol))
        }
        ["element", i, a, b, diff, tol] => {
            format!(
                "element [{i}]: got {a}, expected {b} ({})",
                tolerance(diff, tol)
            )
        }
        ["element2", i, j, a, b, diff, tol] => format!(
            "element [{i}, {j}]: got {a}, expected {b} ({})",
            tolerance(diff, tol)
        ),
        ["size", na, nb] => format!("size mismatch: got {na} elements, expected {nb}"),
        ["shape", ra, ca, rb, cb] => {
            format!("shape mismatch: got {ra} x {ca}, expected {rb} x {cb}")
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for kind in AssertionKind::ALL {
            assert_eq!(AssertionKind::from_name(kind.name()), Some(kind));
        }
        assert_eq!(AssertionKind::from_name("expect"), None);
    }

    #[test]
    fn the_definitions_cover_every_overload_and_avoid_reserved_names() {
        let stan = stan_definitions();
        for signature in [
            "void expect_true(int condition, int id)",
            "void expect_eq(int a, int b, int id)",
            "void expect_near(real a, real b, real tol, int id)",
            "void expect_near(vector a, vector b, real tol, int id)",
            "void expect_near(row_vector a, row_vector b, real tol, int id)",
            "void expect_near(array[] real a, array[] real b, real tol, int id)",
            "void expect_near(matrix a, matrix b, real tol, int id)",
            "void expect_rel_near(real a, real b, real tol, int id)",
            "void expect_rel_near(matrix a, matrix b, real tol, int id)",
        ] {
            assert!(stan.contains(signature), "missing {signature}");
        }
        // The program goes through the normal compiler, which rejects `__`.
        assert!(!stan.contains("__"));
        assert!(crate::parser::identifiers::check_identifiers(&stan).is_ok());
    }

    #[test]
    fn failures_read_as_sentences() {
        let near = AssertionKind::Near;
        assert_eq!(
            describe_failure(near, &["value", "0.999", "1", "0.001", "1e-12"]).unwrap(),
            "got 0.999, expected 1 (|difference| 0.001 > tolerance 1e-12)"
        );
        assert_eq!(
            describe_failure(
                AssertionKind::RelNear,
                &["element", "2", "1", "2", "1", "0.1"]
            )
            .unwrap(),
            "element [2]: got 1, expected 2 (|difference| 1 > 0.1 x max(|got|, |expected|))"
        );
        assert_eq!(
            describe_failure(near, &["shape", "2", "3", "3", "2"]).unwrap(),
            "shape mismatch: got 2 x 3, expected 3 x 2"
        );
        assert_eq!(
            describe_failure(AssertionKind::True, &["false"]).unwrap(),
            "condition is false"
        );
        assert_eq!(describe_failure(near, &["value", "1"]), None);
    }
}
