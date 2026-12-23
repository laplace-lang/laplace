//! Static types, and the runtime values they describe.

use std::fmt;

use nalgebra::{DMatrix, DVector};

/// A size known when checking (`dim` is bound to the block size, literals,
/// and integer arithmetic on them), or only at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size {
    Known(usize),
    Unknown,
}

impl Size {
    /// Sizes agree unless both are known and differ.
    pub fn agrees(self, other: Size) -> bool {
        match (self, other) {
            (Size::Known(a), Size::Known(b)) => a == b,
            _ => true,
        }
    }
    /// The more informative of two agreeing sizes.
    pub fn meet(self, other: Size) -> Size {
        match self {
            Size::Known(_) => self,
            Size::Unknown => other,
        }
    }
}

impl fmt::Display for Size {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Size::Known(n) => write!(f, "{n}"),
            Size::Unknown => f.write_str("?"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    Void,
    Int,
    Real,
    Vector(Size),
    Matrix(Size, Size),
    Tuple(Vec<Ty>),
    /// A string literal (E3): only a statistic's name in `stat()`. No
    /// variable, parameter or return value can have this type.
    Str,
    /// `array[] T` (E4): growable; its length is a run-time matter. The
    /// second field is the declared size (`array[<= N] T`, JAX step 0, or
    /// S8's `array[N] T`), also a run-time matter: the checker always
    /// writes `None`, the interpreter fills it in so that nested arrays
    /// keep theirs. It never affects which values a type accepts.
    Array(Box<Ty>, Option<ArrayLen>),
}

/// The size a declaration gives an array, evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrayLen {
    /// `array[<= N]`: a capacity.
    AtMost(usize),
    /// `array[N]` (S8): exactly `N` elements, always.
    Exactly(usize),
}

impl ArrayLen {
    /// The most elements the array may hold.
    pub fn max(self) -> usize {
        match self {
            ArrayLen::AtMost(n) | ArrayLen::Exactly(n) => n,
        }
    }
}

impl Ty {
    pub fn is_scalar(&self) -> bool {
        matches!(self, Ty::Int | Ty::Real)
    }

    /// Can a value of type `value` be stored in a variable of type `self`?
    /// Same shape, agreeing sizes; `int` promotes to `real`.
    pub fn accepts(&self, value: &Ty) -> bool {
        match (self, value) {
            (Ty::Real, Ty::Int) => true,
            (Ty::Vector(a), Ty::Vector(b)) => a.agrees(*b),
            (Ty::Matrix(a, b), Ty::Matrix(c, d)) => a.agrees(*c) && b.agrees(*d),
            (Ty::Tuple(a), Ty::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.accepts(y))
            }
            // No promotion inside an array: an array[] int is not an
            // array[] real.
            (Ty::Array(a, _), Ty::Array(b, _)) => match (a.as_ref(), b.as_ref()) {
                (Ty::Real, Ty::Int) => false,
                (a, b) => a.accepts(b),
            },
            (a, b) => a == b,
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ty::Void => f.write_str("void"),
            Ty::Int => f.write_str("int"),
            Ty::Real => f.write_str("real"),
            Ty::Str => f.write_str("string"),
            Ty::Array(t, _) => write!(f, "array[] {t}"),
            Ty::Vector(Size::Unknown) => f.write_str("vector"),
            Ty::Vector(n) => write!(f, "vector[{n}]"),
            Ty::Matrix(Size::Unknown, Size::Unknown) => f.write_str("matrix"),
            Ty::Matrix(r, c) => write!(f, "matrix[{r}, {c}]"),
            Ty::Tuple(ts) => {
                f.write_str("tuple(")?;
                for (i, t) in ts.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{t}")?;
                }
                f.write_str(")")
            }
        }
    }
}

/// A run-time value. Vectors and matrices are nalgebra types (2.3).
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Void,
    Int(i64),
    Real(f64),
    Vector(DVector<f64>),
    Matrix(DMatrix<f64>),
    Tuple(Vec<Value>),
    /// `array[] T` (E4): the declared element type (sizes as evaluated
    /// when declared), so an empty array still knows what it holds, and the
    /// declared capacity (`array[<= N] T`), `None` when there is none.
    Array {
        elem: Ty,
        items: Vec<Value>,
        capacity: Option<ArrayLen>,
    },
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Void => "void",
            Value::Int(_) => "int",
            Value::Real(_) => "real",
            Value::Vector(_) => "vector",
            Value::Matrix(_) => "matrix",
            Value::Tuple(_) => "tuple",
            Value::Array { .. } => "array",
        }
    }

    pub fn ty(&self) -> Ty {
        match self {
            Value::Void => Ty::Void,
            Value::Int(_) => Ty::Int,
            Value::Real(_) => Ty::Real,
            Value::Vector(v) => Ty::Vector(Size::Known(v.len())),
            Value::Matrix(m) => Ty::Matrix(Size::Known(m.nrows()), Size::Known(m.ncols())),
            Value::Tuple(vs) => Ty::Tuple(vs.iter().map(Value::ty).collect()),
            Value::Array { elem, capacity, .. } => Ty::Array(Box::new(elem.clone()), *capacity),
        }
    }

    /// A scalar as f64 (`int` promotes).
    pub fn as_real(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Real(x) => Some(*x),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }

    pub fn as_vector(&self) -> Option<&DVector<f64>> {
        match self {
            Value::Vector(v) => Some(v),
            _ => None,
        }
    }
}
