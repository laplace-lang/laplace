//! Implementations of the kernel standard library
//! (`laplace_sampler_syntax::lapis::builtins::stdlib`), keyed by the
//! same names. The registry there owns each function's type rule and
//! documentation; this file owns what it computes.
//!
//! Errors are returned without the function's name: the interpreter
//! prefixes it (`file:line:col: gamma_rng: alpha must be positive, got 0`).

use std::f64::consts::{LN_2, PI, SQRT_2};

use nalgebra::{DMatrix, DVector};
use rand::RngExt;
use rand_distr::{Beta, Binomial, Exp1, Gamma, Poisson, StandardNormal, StudentT};

use super::{
    binary_math, broadcast_len, elem, elems, inv_logit, log1m, log1p_exp, log_sum_exp, mat_arg,
    real_arg, same_len, size_arg, unary_math, vec_arg, CallFn, Ctx, Native, Value, HALF_LN_2PI,
};
use crate::kernel::ChainRng;
use laplace_sampler_syntax::lapis::types::Ty;

/// S10: the type of an array's elements, or of a matrix shared by all.
fn batch_elem(v: &Value) -> Ty {
    match v {
        Value::Array { elem, .. } => elem.clone(),
        v => v.ty(),
    }
}

/// S10: `f` on each pair of elements; a value that is not an array is
/// shared by all of them. The result has the first array's length and
/// capacity.
fn batch_map(
    a: &Value,
    b: &Value,
    elem: Ty,
    f: impl Fn(&Value, &Value) -> Result<Value, String>,
) -> Result<Value, String> {
    let (items, capacity) = match (a, b) {
        (
            Value::Array {
                items: x, capacity, ..
            },
            Value::Array { items: y, .. },
        ) => {
            if x.len() != y.len() {
                return Err(format!(
                    "the two arrays need the same length: {} and {}",
                    x.len(),
                    y.len()
                ));
            }
            (x.iter().zip(y).map(|(x, y)| f(x, y)).collect(), capacity)
        }
        (
            Value::Array {
                items: x, capacity, ..
            },
            w,
        ) => (x.iter().map(|x| f(x, w)).collect(), capacity),
        (
            w,
            Value::Array {
                items: y, capacity, ..
            },
        ) => (y.iter().map(|y| f(w, y)).collect(), capacity),
        _ => return Err("expected an array".into()),
    };
    let items: Result<Vec<Value>, String> = items;
    Ok(Value::Array {
        elem,
        items: items?,
        capacity: *capacity,
    })
}

pub(super) fn push(entries: &mut Vec<(&'static str, Native)>) {
    let rows: &[(&'static str, CallFn)] = &[
        // ---- trigonometric and hyperbolic ------------------------------------
        ("sin", |_, a| unary_math(&a[0], f64::sin)),
        ("cos", |_, a| unary_math(&a[0], f64::cos)),
        ("tan", |_, a| unary_math(&a[0], f64::tan)),
        ("asin", |_, a| unary_math(&a[0], f64::asin)),
        ("acos", |_, a| unary_math(&a[0], f64::acos)),
        ("atan", |_, a| unary_math(&a[0], f64::atan)),
        ("sinh", |_, a| unary_math(&a[0], f64::sinh)),
        ("cosh", |_, a| unary_math(&a[0], f64::cosh)),
        ("asinh", |_, a| unary_math(&a[0], f64::asinh)),
        ("acosh", |_, a| unary_math(&a[0], f64::acosh)),
        ("atanh", |_, a| unary_math(&a[0], f64::atanh)),
        // ---- powers and logarithms -------------------------------------------
        ("log2", |_, a| unary_math(&a[0], f64::log2)),
        ("log10", |_, a| unary_math(&a[0], f64::log10)),
        ("exp2", |_, a| unary_math(&a[0], f64::exp2)),
        ("cbrt", |_, a| unary_math(&a[0], f64::cbrt)),
        // ---- rounding --------------------------------------------------------
        ("floor", |_, a| unary_math(&a[0], f64::floor)),
        ("ceil", |_, a| unary_math(&a[0], f64::ceil)),
        ("round", |_, a| unary_math(&a[0], f64::round)),
        ("trunc", |_, a| unary_math(&a[0], f64::trunc)),
        // ---- special functions -----------------------------------------------
        ("erf", |_, a| unary_math(&a[0], libm::erf)),
        ("erfc", |_, a| unary_math(&a[0], libm::erfc)),
        ("Phi", |_, a| unary_math(&a[0], phi)),
        ("Phi_approx", |_, a| {
            unary_math(&a[0], |x| inv_logit(0.07056 * x * x * x + 1.5976 * x))
        }),
        ("inv_Phi", |_, a| unary_math(&a[0], inv_phi)),
        ("lgamma", |_, a| unary_math(&a[0], libm::lgamma)),
        ("tgamma", |_, a| unary_math(&a[0], libm::tgamma)),
        ("digamma", |_, a| unary_math(&a[0], digamma)),
        ("inv_cloglog", |_, a| {
            unary_math(&a[0], |x| -(-x.exp()).exp_m1())
        }),
        // ---- two arguments ---------------------------------------------------
        ("pow", |_, a| binary_math(a, f64::powf)),
        ("atan2", |_, a| binary_math(a, f64::atan2)),
        ("hypot", |_, a| binary_math(a, f64::hypot)),
        ("fdim", |_, a| {
            binary_math(a, |x, y| {
                if x.is_nan() || y.is_nan() {
                    f64::NAN
                } else {
                    (x - y).max(0.0)
                }
            })
        }),
        ("fmod", |_, a| binary_math(a, |x, y| x % y)),
        ("lbeta", |_, a| binary_math(a, lbeta)),
        ("lchoose", |_, a| binary_math(a, lchoose)),
        ("log_mix", |_, a| {
            let (theta, lp1, lp2) = (real_arg(&a[0])?, real_arg(&a[1])?, real_arg(&a[2])?);
            probability("theta", theta)?;
            Ok(Value::Real(log_sum_exp(&[
                theta.ln() + lp1,
                log1m(theta) + lp2,
            ])))
        }),
        // ---- integers and conversions ----------------------------------------
        ("to_int", |_, a| {
            let x = real_arg(&a[0])?;
            // i64::MAX is not an f64; 2^63 is the first value past it.
            const LIMIT: f64 = 9_223_372_036_854_775_808.0;
            if !x.is_finite() || x.trunc() >= LIMIT || x.trunc() < -LIMIT {
                return Err(format!("{x} is not in the int range"));
            }
            Ok(Value::Int(x.trunc() as i64))
        }),
        ("int_step", |_, a| {
            Ok(Value::Int((real_arg(&a[0])? > 0.0) as i64))
        }),
        ("choose", |_, a| {
            let (n, k) = (int_arg(&a[0])?, int_arg(&a[1])?);
            choose(n, k).map(Value::Int)
        }),
        ("to_vector", |_, a| match &a[0] {
            Value::Matrix(m) => Ok(Value::Vector(DVector::from_column_slice(m.as_slice()))),
            Value::Vector(v) => Ok(Value::Vector(v.clone())),
            other => Ok(Value::Vector(DVector::from_element(1, real_arg(other)?))),
        }),
        ("to_matrix", |_, a| {
            let x = elems(&a[0])?;
            let (r, c) = match a {
                [_] => (x.len(), 1),
                [_, r, c] => (size_arg(r)?, size_arg(c)?),
                _ => unreachable!(),
            };
            if r * c != x.len() {
                return Err(format!(
                    "{r} x {c} is {} elements, the input has {}",
                    r * c,
                    x.len()
                ));
            }
            Ok(Value::Matrix(DMatrix::from_column_slice(r, c, x)))
        }),
        ("select", |_, a| select(&a[0], &a[1], &a[2])),
        ("size", |_, a| match &a[0] {
            Value::Array { items, .. } => Ok(Value::Int(items.len() as i64)),
            v => Ok(Value::Int(elems(v)?.len() as i64)),
        }),
        ("num_elements", |_, a| {
            Ok(Value::Int(elems(&a[0])?.len() as i64))
        }),
        // ---- reductions --------------------------------------------------------
        ("prod", |_, a| {
            Ok(Value::Real(elems(&a[0])?.iter().product()))
        }),
        ("variance", |_, a| variance(elems(&a[0])?).map(Value::Real)),
        ("sd", |_, a| {
            variance(elems(&a[0])?).map(|v| Value::Real(v.sqrt()))
        }),
        ("norm1", |_, a| {
            Ok(Value::Real(vec_arg(&a[0])?.iter().map(|x| x.abs()).sum()))
        }),
        ("distance", |_, a| {
            let (x, y) = (vec_arg(&a[0])?, vec_arg(&a[1])?);
            same_len("distance", x, y)?;
            Ok(Value::Real((x - y).norm()))
        }),
        // ---- building and reshaping vectors --------------------------------------
        ("zeros_vector", |_, a| {
            Ok(Value::Vector(DVector::zeros(size_arg(&a[0])?)))
        }),
        ("ones_vector", |_, a| {
            Ok(Value::Vector(DVector::from_element(size_arg(&a[0])?, 1.0)))
        }),
        ("linspaced_vector", |_, a| {
            let (n, lo, hi) = (size_arg(&a[0])?, real_arg(&a[1])?, real_arg(&a[2])?);
            Ok(Value::Vector(DVector::from_fn(n, |i, _| {
                if i + 1 == n {
                    hi
                } else {
                    lo + (hi - lo) * i as f64 / (n - 1) as f64
                }
            })))
        }),
        ("one_hot_vector", |_, a| {
            let n = size_arg(&a[0])?;
            let k = position(&a[1], n, "position")?;
            let mut v = DVector::zeros(n);
            v[k] = 1.0;
            Ok(Value::Vector(v))
        }),
        ("head", |_, a| {
            let (v, n) = (vec_arg(&a[0])?, size_arg(&a[1])?);
            fits(n, v.len())?;
            Ok(Value::Vector(v.rows(0, n).into_owned()))
        }),
        ("tail", |_, a| {
            let (v, n) = (vec_arg(&a[0])?, size_arg(&a[1])?);
            fits(n, v.len())?;
            Ok(Value::Vector(v.rows(v.len() - n, n).into_owned()))
        }),
        ("segment", |_, a| {
            let (v, n) = (vec_arg(&a[0])?, size_arg(&a[2])?);
            let i = int_arg(&a[1])?;
            if i < 1 || (i as usize - 1) + n > v.len() {
                return Err(format!(
                    "{n} elements from position {i} do not fit in a vector of {}",
                    v.len()
                ));
            }
            Ok(Value::Vector(v.rows(i as usize - 1, n).into_owned()))
        }),
        ("append_row", |_, a| match (&a[0], &a[1]) {
            (Value::Matrix(x), Value::Matrix(y)) => {
                if x.ncols() != y.ncols() {
                    return Err(format!(
                        "the matrices have {} and {} columns",
                        x.ncols(),
                        y.ncols()
                    ));
                }
                let r = x.nrows();
                Ok(Value::Matrix(DMatrix::from_fn(
                    r + y.nrows(),
                    x.ncols(),
                    |i, j| {
                        if i < r {
                            x[(i, j)]
                        } else {
                            y[(i - r, j)]
                        }
                    },
                )))
            }
            (x, y) => {
                let mut out = column(x)?;
                out.extend(column(y)?);
                Ok(Value::Vector(DVector::from_vec(out)))
            }
        }),
        ("append_col", |_, a| {
            let (x, y) = (as_matrix(&a[0])?, as_matrix(&a[1])?);
            if x.nrows() != y.nrows() {
                return Err(format!("the two have {} and {} rows", x.nrows(), y.nrows()));
            }
            let c = x.ncols();
            Ok(Value::Matrix(DMatrix::from_fn(
                x.nrows(),
                c + y.ncols(),
                |i, j| {
                    if j < c {
                        x[(i, j)]
                    } else {
                        y[(i, j - c)]
                    }
                },
            )))
        }),
        ("reverse", |_, a| {
            let v = vec_arg(&a[0])?;
            Ok(Value::Vector(DVector::from_iterator(
                v.len(),
                v.iter().rev().copied(),
            )))
        }),
        ("sort_asc", |_, a| sorted(vec_arg(&a[0])?, false)),
        ("sort_desc", |_, a| sorted(vec_arg(&a[0])?, true)),
        ("cumulative_sum", |_, a| {
            let mut total = 0.0;
            Ok(Value::Vector(vec_arg(&a[0])?.map(|x| {
                total += x;
                total
            })))
        }),
        // ---- matrices and linear algebra -----------------------------------------
        ("identity_matrix", |_, a| {
            let n = size_arg(&a[0])?;
            Ok(Value::Matrix(DMatrix::identity(n, n)))
        }),
        ("diag_matrix", |_, a| {
            Ok(Value::Matrix(DMatrix::from_diagonal(vec_arg(&a[0])?)))
        }),
        ("diagonal", |_, a| {
            let m = mat_arg(&a[0])?;
            let n = m.nrows().min(m.ncols());
            Ok(Value::Vector(DVector::from_fn(n, |i, _| m[(i, i)])))
        }),
        ("trace", |_, a| {
            let m = mat_arg(&a[0])?;
            Ok(Value::Real(
                (0..m.nrows().min(m.ncols())).map(|i| m[(i, i)]).sum(),
            ))
        }),
        ("determinant", |_, a| {
            Ok(Value::Real(square_arg(&a[0])?.clone().lu().determinant()))
        }),
        ("log_determinant", |_, a| {
            let u = square_arg(&a[0])?.clone().lu().u();
            Ok(Value::Real(
                (0..u.nrows()).map(|i| u[(i, i)].abs().ln()).sum(),
            ))
        }),
        ("inverse", |_, a| {
            square_arg(&a[0])?
                .clone()
                .try_inverse()
                .map(Value::Matrix)
                .ok_or_else(|| "the matrix is singular".to_string())
        }),
        ("cholesky_decompose", |_, a| {
            cholesky(mat_arg(&a[0])?).map(Value::Matrix)
        }),
        ("eigenvalues_sym", |_, a| {
            eigen_sym(mat_arg(&a[0])?).map(|(v, _)| Value::Vector(v))
        }),
        ("eigenvectors_sym", |_, a| {
            eigen_sym(mat_arg(&a[0])?).map(|(_, m)| Value::Matrix(m))
        }),
        ("eigendecompose_sym", |_, a| {
            eigen_sym(mat_arg(&a[0])?)
                .map(|(v, m)| Value::Tuple(vec![Value::Matrix(m), Value::Vector(v)]))
        }),
        ("crossprod", |_, a| {
            let m = mat_arg(&a[0])?;
            match a.get(1) {
                // S9: A' * B, without forming A'.
                Some(b) => {
                    let b = mat_arg(b)?;
                    if m.nrows() != b.nrows() {
                        return Err(format!(
                            "A and B need as many rows: {} and {}",
                            m.nrows(),
                            b.nrows()
                        ));
                    }
                    Ok(Value::Matrix(m.tr_mul(b)))
                }
                None => Ok(Value::Matrix(m.tr_mul(m))),
            }
        }),
        ("tcrossprod", |_, a| {
            let m = mat_arg(&a[0])?;
            match a.get(1) {
                // S9: A * B'.
                Some(b) => {
                    let b = mat_arg(b)?;
                    if m.ncols() != b.ncols() {
                        return Err(format!(
                            "A and B need as many columns: {} and {}",
                            m.ncols(),
                            b.ncols()
                        ));
                    }
                    Ok(Value::Matrix(m * b.transpose()))
                }
                None => Ok(Value::Matrix(m * m.transpose())),
            }
        }),
        // ---- stacks of matrices (S10) ----------------------------------------
        ("batch_multiply", |_, a| {
            let elem = match (batch_elem(&a[0]), batch_elem(&a[1])) {
                (Ty::Matrix(r, _), Ty::Matrix(_, c)) => Ty::Matrix(r, c),
                (Ty::Matrix(r, _), _) => Ty::Vector(r),
                _ => return Err("expected arrays of matrices".into()),
            };
            batch_map(&a[0], &a[1], elem, |x, y| {
                let x = mat_arg(x)?;
                let rows = match y {
                    Value::Vector(v) => v.len(),
                    y => mat_arg(y)?.nrows(),
                };
                if x.ncols() != rows {
                    return Err(format!(
                        "a {} x {} matrix times one with {rows} rows",
                        x.nrows(),
                        x.ncols()
                    ));
                }
                Ok(match y {
                    Value::Vector(v) => Value::Vector(x * v),
                    y => Value::Matrix(x * mat_arg(y)?),
                })
            })
        }),
        ("batch_crossprod", |_, a| {
            let elem = match (batch_elem(&a[0]), batch_elem(&a[1])) {
                (Ty::Matrix(_, r), Ty::Matrix(_, c)) => Ty::Matrix(r, c),
                _ => return Err("expected arrays of matrices".into()),
            };
            batch_map(&a[0], &a[1], elem, |x, y| {
                let (x, y) = (mat_arg(x)?, mat_arg(y)?);
                if x.nrows() != y.nrows() {
                    return Err(format!(
                        "the matrices need as many rows: {} and {}",
                        x.nrows(),
                        y.nrows()
                    ));
                }
                Ok(Value::Matrix(x.tr_mul(y)))
            })
        }),
        ("batch_transpose", |_, a| {
            let Value::Array {
                elem: Ty::Matrix(r, c),
                items,
                capacity,
            } = &a[0]
            else {
                return Err("expected an array of matrices".into());
            };
            Ok(Value::Array {
                elem: Ty::Matrix(*c, *r),
                items: items
                    .iter()
                    .map(|m| Ok(Value::Matrix(mat_arg(m)?.transpose())))
                    .collect::<Result<_, String>>()?,
                capacity: *capacity,
            })
        }),
        ("multiply_lower_tri_self_transpose", |_, a| {
            let l = mat_arg(&a[0])?.lower_triangle();
            Ok(Value::Matrix(&l * l.transpose()))
        }),
        ("quad_form", |_, a| {
            let (m, v) = (square_arg(&a[0])?, vec_arg(&a[1])?);
            rhs_rows(m, v.len())?;
            Ok(Value::Real(v.dot(&(m * v))))
        }),
        ("mdivide_left", |_, a| {
            let m = square_arg(&a[0])?;
            let lu = m.clone().lu();
            solve(m, &a[1], |b| lu.solve(b)).ok_or_else(|| "the matrix is singular".to_string())?
        }),
        ("mdivide_left_tri_low", |_, a| {
            let m = square_arg(&a[0])?;
            solve(m, &a[1], |b| m.solve_lower_triangular(b))
                .ok_or_else(|| "a diagonal element of L is zero".to_string())?
        }),
        ("mdivide_left_spd", |_, a| {
            let m = mat_arg(&a[0])?;
            cholesky(m)?;
            let chol = m.clone().cholesky().expect("checked by cholesky()");
            solve(m, &a[1], |b| Some(chol.solve(b))).expect("a Cholesky solve cannot fail")
        }),
        // ---- random numbers: continuous, broadcasting ------------------------------
        ("exponential_rng", |c, a| {
            draw_each(c, a, |rng, p| {
                positive("beta", p[0])?;
                let e: f64 = rng.sample(Exp1);
                Ok(e / p[0])
            })
        }),
        ("gamma_rng", |c, a| {
            draw_each(c, a, |rng, p| {
                positive("alpha", p[0])?;
                positive("beta", p[1])?;
                let g = Gamma::new(p[0], 1.0 / p[1]).map_err(|e| e.to_string())?;
                Ok(rng.sample(g))
            })
        }),
        ("beta_rng", |c, a| {
            draw_each(c, a, |rng, p| {
                positive("a", p[0])?;
                positive("b", p[1])?;
                let b = Beta::new(p[0], p[1]).map_err(|e| e.to_string())?;
                Ok(rng.sample(b))
            })
        }),
        ("lognormal_rng", |c, a| {
            draw_each(c, a, |rng, p| {
                positive("sigma", p[1])?;
                let z: f64 = rng.sample(StandardNormal);
                Ok((p[0] + p[1] * z).exp())
            })
        }),
        ("cauchy_rng", |c, a| {
            draw_each(c, a, |rng, p| {
                positive("sigma", p[1])?;
                let u: f64 = rng.random();
                Ok(p[0] + p[1] * (PI * (u - 0.5)).tan())
            })
        }),
        ("double_exponential_rng", |c, a| {
            draw_each(c, a, |rng, p| {
                positive("sigma", p[1])?;
                let w: f64 = rng.random::<f64>() - 0.5;
                Ok(p[0] - p[1] * w.signum() * (1.0 - 2.0 * w.abs()).ln())
            })
        }),
        ("student_t_rng", |c, a| {
            draw_each(c, a, |rng, p| {
                positive("nu", p[0])?;
                positive("sigma", p[2])?;
                let t = StudentT::new(p[0]).map_err(|e| e.to_string())?;
                Ok(p[1] + p[2] * rng.sample(t))
            })
        }),
        ("chi_square_rng", |c, a| {
            draw_each(c, a, |rng, p| {
                positive("nu", p[0])?;
                let g = Gamma::new(p[0] / 2.0, 2.0).map_err(|e| e.to_string())?;
                Ok(rng.sample(g))
            })
        }),
        // ---- random numbers: discrete --------------------------------------------
        ("bernoulli_rng", |c, a| {
            let theta = real_arg(&a[0])?;
            probability("theta", theta)?;
            let u: f64 = c.rng()?.random();
            Ok(Value::Int((u < theta) as i64))
        }),
        ("bernoulli_logit_rng", |c, a| {
            let alpha = real_arg(&a[0])?;
            if alpha.is_nan() {
                return Err("alpha is NaN".into());
            }
            let u: f64 = c.rng()?.random();
            Ok(Value::Int((u < inv_logit(alpha)) as i64))
        }),
        ("binomial_rng", |c, a| {
            let (n, theta) = (int_arg(&a[0])?, real_arg(&a[1])?);
            if n < 0 {
                return Err(format!("N must be non-negative, got {n}"));
            }
            probability("theta", theta)?;
            let b = Binomial::new(n as u64, theta).map_err(|e| e.to_string())?;
            Ok(Value::Int(c.rng()?.sample(b) as i64))
        }),
        ("poisson_rng", |c, a| poisson(c, real_arg(&a[0])?)),
        ("poisson_log_rng", |c, a| poisson(c, real_arg(&a[0])?.exp())),
        ("categorical_rng", |c, a| {
            let theta = vec_arg(&a[0])?;
            simplex(theta)?;
            let u: f64 = c.rng()?.random();
            Ok(Value::Int(pick(theta.as_slice(), u)))
        }),
        ("categorical_logit_rng", |c, a| {
            let w = softmax(vec_arg(&a[0])?)?;
            let u: f64 = c.rng()?.random();
            Ok(Value::Int(pick(w.as_slice(), u)))
        }),
        ("discrete_range_rng", |c, a| {
            let (lo, hi) = (int_arg(&a[0])?, int_arg(&a[1])?);
            if lo > hi {
                return Err(format!("lower {lo} is above upper {hi}"));
            }
            let span = (hi as i128 - lo as i128 + 1) as f64;
            let u: f64 = c.rng()?.random();
            Ok(Value::Int(
                ((lo as i128 + (u * span) as i128).min(hi as i128)) as i64,
            ))
        }),
        // ---- random numbers: multivariate ----------------------------------------
        ("multi_normal_rng", |c, a| {
            let mu = vec_arg(&a[0])?;
            let l = cholesky(mat_arg(&a[1])?)?;
            rhs_rows(&l, mu.len())?;
            Ok(Value::Vector(mu + l * normals(c.rng()?, mu.len())))
        }),
        ("multi_normal_cholesky_rng", |c, a| {
            let mu = vec_arg(&a[0])?;
            let l = square_arg(&a[1])?.lower_triangle();
            rhs_rows(&l, mu.len())?;
            Ok(Value::Vector(mu + l * normals(c.rng()?, mu.len())))
        }),
        ("dirichlet_rng", |c, a| {
            let alpha = vec_arg(&a[0])?;
            let rng = c.rng()?;
            let mut g = DVector::zeros(alpha.len());
            for (i, &k) in alpha.iter().enumerate() {
                positive("alpha", k)?;
                g[i] = rng.sample(Gamma::new(k, 1.0).map_err(|e| e.to_string())?);
            }
            let total = g.sum();
            Ok(Value::Vector(g / total))
        }),
        // ---- densities ----------------------------------------------------------------
        ("exponential_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, beta) = (p[0], p[1]);
                positive("beta", beta)?;
                Ok(if y < 0.0 {
                    f64::NEG_INFINITY
                } else {
                    beta.ln() - beta * y
                })
            })
        }),
        ("gamma_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, alpha, beta) = (p[0], p[1], p[2]);
                positive("alpha", alpha)?;
                positive("beta", beta)?;
                if y < 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                Ok(alpha * beta.ln() - libm::lgamma(alpha) + xlogy(alpha - 1.0, y) - beta * y)
            })
        }),
        ("beta_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, x, z) = (p[0], p[1], p[2]);
                positive("a", x)?;
                positive("b", z)?;
                if !(0.0..=1.0).contains(&y) {
                    return Ok(f64::NEG_INFINITY);
                }
                Ok(xlogy(x - 1.0, y) + xlog1my(z - 1.0, y) - lbeta(x, z))
            })
        }),
        ("lognormal_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, mu, sigma) = (p[0], p[1], p[2]);
                positive("sigma", sigma)?;
                if y <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                let z = (y.ln() - mu) / sigma;
                Ok(-y.ln() - sigma.ln() - HALF_LN_2PI - 0.5 * z * z)
            })
        }),
        ("cauchy_lpdf", |_, a| {
            sum_each(a, |p| {
                positive("sigma", p[2])?;
                let z = (p[0] - p[1]) / p[2];
                Ok(-PI.ln() - p[2].ln() - (z * z).ln_1p())
            })
        }),
        ("double_exponential_lpdf", |_, a| {
            sum_each(a, |p| {
                positive("sigma", p[2])?;
                Ok(-LN_2 - p[2].ln() - (p[0] - p[1]).abs() / p[2])
            })
        }),
        ("student_t_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, nu, mu, sigma) = (p[0], p[1], p[2], p[3]);
                positive("nu", nu)?;
                positive("sigma", sigma)?;
                let z = (y - mu) / sigma;
                Ok(libm::lgamma((nu + 1.0) / 2.0)
                    - libm::lgamma(nu / 2.0)
                    - 0.5 * (nu * PI).ln()
                    - sigma.ln()
                    - (nu + 1.0) / 2.0 * (z * z / nu).ln_1p())
            })
        }),
        ("uniform_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, lo, hi) = (p[0], p[1], p[2]);
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return Err(format!("needs finite a < b, got a = {lo}, b = {hi}"));
                }
                Ok(if (lo..=hi).contains(&y) {
                    -(hi - lo).ln()
                } else {
                    f64::NEG_INFINITY
                })
            })
        }),
        ("logistic_lpdf", |_, a| {
            sum_each(a, |p| {
                positive("sigma", p[2])?;
                let z = (p[0] - p[1]) / p[2];
                Ok(-z - p[2].ln() - 2.0 * log1p_exp(-z))
            })
        }),
        ("multi_normal_lpdf", |_, a| {
            let l = cholesky(mat_arg(&a[2])?)?;
            mvn_cholesky_lpdf(vec_arg(&a[0])?, vec_arg(&a[1])?, &l)
        }),
        ("multi_normal_cholesky_lpdf", |_, a| {
            let l = square_arg(&a[2])?.lower_triangle();
            mvn_cholesky_lpdf(vec_arg(&a[0])?, vec_arg(&a[1])?, &l)
        }),
        ("normal_lcdf", |_, a| {
            sum_each(a, |p| {
                positive("sigma", p[2])?;
                Ok(log_phi((p[0] - p[1]) / p[2]))
            })
        }),
        ("normal_lccdf", |_, a| {
            sum_each(a, |p| {
                positive("sigma", p[2])?;
                Ok(log_phi(-(p[0] - p[1]) / p[2]))
            })
        }),
        ("std_normal_lcdf", |_, a| sum_each(a, |p| Ok(log_phi(p[0])))),
        ("std_normal_lccdf", |_, a| {
            sum_each(a, |p| Ok(log_phi(-p[0])))
        }),
        ("bernoulli_lpmf", |_, a| {
            sum_pmf(a, 1, |n, p| {
                probability("theta", p[0])?;
                Ok(match n[0] {
                    1 => p[0].ln(),
                    0 => log1m(p[0]),
                    _ => f64::NEG_INFINITY,
                })
            })
        }),
        ("bernoulli_logit_lpmf", |_, a| {
            sum_pmf(a, 1, |n, p| {
                Ok(match n[0] {
                    1 => -log1p_exp(-p[0]),
                    0 => -log1p_exp(p[0]),
                    _ => f64::NEG_INFINITY,
                })
            })
        }),
        ("poisson_lpmf", |_, a| {
            sum_pmf(a, 1, |n, p| {
                let lambda = p[0];
                if lambda.is_nan() || lambda < 0.0 {
                    return Err(format!("lambda must be non-negative, got {lambda}"));
                }
                Ok(if n[0] < 0 {
                    f64::NEG_INFINITY
                } else {
                    xlogy(n[0] as f64, lambda) - lambda - libm::lgamma(n[0] as f64 + 1.0)
                })
            })
        }),
        ("poisson_log_lpmf", |_, a| {
            sum_pmf(a, 1, |n, p| {
                let (n, alpha) = (n[0], p[0]);
                Ok(if n < 0 {
                    f64::NEG_INFINITY
                } else if alpha == f64::NEG_INFINITY {
                    if n == 0 {
                        0.0
                    } else {
                        f64::NEG_INFINITY
                    }
                } else {
                    n as f64 * alpha - alpha.exp() - libm::lgamma(n as f64 + 1.0)
                })
            })
        }),
        ("binomial_lpmf", |_, a| {
            sum_pmf(a, 2, |n, p| {
                let (n, big_n, theta) = (n[0], n[1], p[0]);
                if big_n < 0 {
                    return Err(format!("N must be non-negative, got {big_n}"));
                }
                probability("theta", theta)?;
                Ok(if n < 0 || n > big_n {
                    f64::NEG_INFINITY
                } else {
                    let (n, big_n) = (n as f64, big_n as f64);
                    lchoose(big_n, n) + xlogy(n, theta) + xlog1my(big_n - n, theta)
                })
            })
        }),
        ("binomial_logit_lpmf", |_, a| {
            sum_pmf(a, 2, |n, p| {
                let (n, big_n, alpha) = (n[0], n[1], p[0]);
                if big_n < 0 {
                    return Err(format!("N must be non-negative, got {big_n}"));
                }
                if alpha.is_nan() {
                    return Err("alpha is NaN".into());
                }
                Ok(if n < 0 || n > big_n {
                    f64::NEG_INFINITY
                } else {
                    let (n, big_n) = (n as f64, big_n as f64);
                    lchoose(big_n, n)
                        - xmul(n, log1p_exp(-alpha))
                        - xmul(big_n - n, log1p_exp(alpha))
                })
            })
        }),
        ("beta_binomial_lpmf", |_, a| {
            sum_pmf(a, 2, |n, p| {
                let (n, big_n, x, y) = (n[0], n[1], p[0], p[1]);
                if big_n < 0 {
                    return Err(format!("N must be non-negative, got {big_n}"));
                }
                positive("a", x)?;
                positive("b", y)?;
                Ok(if n < 0 || n > big_n {
                    f64::NEG_INFINITY
                } else {
                    let (n, big_n) = (n as f64, big_n as f64);
                    lchoose(big_n, n) + lbeta(n + x, big_n - n + y) - lbeta(x, y)
                })
            })
        }),
        ("neg_binomial_2_lpmf", |_, a| {
            sum_pmf(a, 1, |n, p| {
                let (n, mu, phi) = (n[0], p[0], p[1]);
                positive("mu", mu)?;
                positive("phi", phi)?;
                Ok(if n < 0 {
                    f64::NEG_INFINITY
                } else {
                    let n = n as f64;
                    nb2_lchoose(n, phi) + xlogy(n, mu)
                        - phi * (mu / phi).ln_1p()
                        - xmul(n, (mu + phi).ln())
                })
            })
        }),
        ("neg_binomial_2_log_lpmf", |_, a| {
            sum_pmf(a, 1, |n, p| {
                let (n, eta, phi) = (n[0], p[0], p[1]);
                if !eta.is_finite() {
                    return Err(format!("eta must be finite, got {eta}"));
                }
                positive("phi", phi)?;
                Ok(if n < 0 {
                    f64::NEG_INFINITY
                } else {
                    let n = n as f64;
                    // log(mu + phi), with mu = exp(eta), without overflow.
                    let log_mu_phi = log_sum_exp(&[eta, phi.ln()]);
                    // phi * log(phi / (mu + phi)), without the cancellation
                    // of two close logarithms when phi is large.
                    nb2_lchoose(n, phi) + n * eta - phi * log1p_exp(eta - phi.ln()) - n * log_mu_phi
                })
            })
        }),
        ("categorical_lpmf", |_, a| {
            let theta = vec_arg(&a[1])?;
            simplex(theta)?;
            sum_categorical(&a[0], theta.len(), |k| theta[k].ln())
        }),
        ("categorical_logit_lpmf", |_, a| {
            let beta = vec_arg(&a[1])?;
            let total = log_sum_exp(beta.as_slice());
            sum_categorical(&a[0], beta.len(), |k| beta[k] - total)
        }),
        ("ordered_logistic_lpmf", |_, a| {
            let c = vec_arg(&a[2])?;
            if let Some(x) = c.iter().find(|x| !x.is_finite()) {
                return Err(format!("the cutpoints must be finite, has {x}"));
            }
            if let Some(i) = (1..c.len()).find(|&i| c[i] <= c[i - 1]) {
                return Err(format!(
                    "the cutpoints must increase, has {} then {} at [{}]",
                    c[i - 1],
                    c[i],
                    i + 1
                ));
            }
            sum_pmf(&a[..2], 1, |k, p| {
                let eta = p[0];
                if !eta.is_finite() {
                    return Err(format!("eta must be finite, got {eta}"));
                }
                if k[0] < 1 || k[0] as usize > c.len() + 1 {
                    return Ok(f64::NEG_INFINITY);
                }
                let k = k[0] as usize;
                // inv_logit(x) - inv_logit(y) =
                //   inv_logit(x) inv_logit(-y) (1 - exp(y - x)),
                // with x = inf in the first category, y = -inf in the last.
                let below = (k > 1).then(|| c[k - 2]);
                let above = (k <= c.len()).then(|| c[k - 1]);
                let mut lp = 0.0;
                if let Some(lo) = below {
                    lp -= log1p_exp(lo - eta);
                }
                if let Some(hi) = above {
                    lp -= log1p_exp(eta - hi);
                }
                if let (Some(lo), Some(hi)) = (below, above) {
                    lp += (-(lo - hi).exp_m1()).ln();
                }
                Ok(lp)
            })
        }),
        ("dirichlet_lpdf", |_, a| {
            let (theta, alpha) = (vec_arg(&a[0])?, vec_arg(&a[1])?);
            same_len("dirichlet", theta, alpha)?;
            for x in alpha.iter() {
                positive("alpha", *x)?;
            }
            simplex(theta)?;
            let mut lp = libm::lgamma(alpha.sum());
            for (t, x) in theta.iter().zip(alpha) {
                lp += xlogy(x - 1.0, *t) - libm::lgamma(*x);
            }
            Ok(Value::Real(lp))
        }),
        ("lkj_corr_cholesky_lpdf", |_, a| {
            let (l, eta) = (square_arg(&a[0])?, real_arg(&a[1])?);
            positive("eta", eta)?;
            positive_diagonal(l)?;
            let n = l.nrows();
            let mut lp = 0.0;
            for k in 1..n {
                // The normalizing constant (Lewandowski, Kurowicka and Joe,
                // 2009) and the density, for row k + 1.
                let rest = (n - 1 - k) as f64;
                lp += libm::lgamma(eta + 0.5 * (n - 1) as f64)
                    - libm::lgamma(eta + 0.5 * rest)
                    - 0.5 * k as f64 * PI.ln()
                    + (rest + 2.0 * eta - 2.0) * l[(k, k)].ln();
            }
            Ok(Value::Real(lp))
        }),
        // ---- densities added for targets ------------------------------------------
        ("inv_gamma_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, alpha, beta) = (p[0], p[1], p[2]);
                positive("alpha", alpha)?;
                positive("beta", beta)?;
                if y <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                Ok(alpha * beta.ln() - libm::lgamma(alpha) - (alpha + 1.0) * y.ln() - beta / y)
            })
        }),
        ("weibull_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, alpha, sigma) = (p[0], p[1], p[2]);
                positive("alpha", alpha)?;
                positive("sigma", sigma)?;
                if y < 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                Ok(alpha.ln() - sigma.ln() + xlogy(alpha - 1.0, y / sigma)
                    - (y / sigma).powf(alpha))
            })
        }),
        ("chi_square_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, nu) = (p[0], p[1]);
                positive("nu", nu)?;
                if y < 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                let h = nu / 2.0;
                Ok(-h * LN_2 - libm::lgamma(h) + xlogy(h - 1.0, y) - y / 2.0)
            })
        }),
        ("inv_chi_square_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, nu) = (p[0], p[1]);
                positive("nu", nu)?;
                if y <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                let h = nu / 2.0;
                Ok(-h * LN_2 - libm::lgamma(h) - (h + 1.0) * y.ln() - 0.5 / y)
            })
        }),
        ("scaled_inv_chi_square_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, nu, sc) = (p[0], p[1], p[2]);
                positive("nu", nu)?;
                positive("s", sc)?;
                if y <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                let h = nu / 2.0;
                Ok(h * h.ln() - libm::lgamma(h) + nu * sc.ln()
                    - (h + 1.0) * y.ln()
                    - h * sc * sc / y)
            })
        }),
        ("gumbel_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, mu, beta) = (p[0], p[1], p[2]);
                positive("beta", beta)?;
                let z = (y - mu) / beta;
                Ok(-beta.ln() - z - (-z).exp())
            })
        }),
        ("pareto_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, y_min, alpha) = (p[0], p[1], p[2]);
                positive("y_min", y_min)?;
                positive("alpha", alpha)?;
                if y < y_min {
                    return Ok(f64::NEG_INFINITY);
                }
                Ok(alpha.ln() + alpha * y_min.ln() - (alpha + 1.0) * y.ln())
            })
        }),
        ("skew_normal_lpdf", |_, a| {
            sum_each(a, |p| {
                let (y, xi, omega, alpha) = (p[0], p[1], p[2], p[3]);
                positive("omega", omega)?;
                if !alpha.is_finite() {
                    return Err(format!("alpha must be finite, got {alpha}"));
                }
                let z = (y - xi) / omega;
                Ok(LN_2 - HALF_LN_2PI - omega.ln() - 0.5 * z * z + log_phi(alpha * z))
            })
        }),
        // ---- Gaussian-process covariances ------------------------------------------
        ("gp_exp_quad_cov", |_, a| {
            gp_cov(a, 2, |d2, h| {
                h[0] * h[0] * (-d2 / (2.0 * h[1] * h[1])).exp()
            })
        }),
        ("gp_matern32_cov", |_, a| {
            gp_cov(a, 2, |d2, h| {
                let r = 3f64.sqrt() * d2.sqrt() / h[1];
                h[0] * h[0] * (1.0 + r) * (-r).exp()
            })
        }),
        ("gp_matern52_cov", |_, a| {
            gp_cov(a, 2, |d2, h| {
                let r = 5f64.sqrt() * d2.sqrt() / h[1];
                h[0] * h[0] * (1.0 + r + r * r / 3.0) * (-r).exp()
            })
        }),
        ("gp_exponential_cov", |_, a| {
            gp_cov(a, 2, |d2, h| h[0] * h[0] * (-d2.sqrt() / h[1]).exp())
        }),
        ("gp_periodic_cov", |_, a| {
            gp_cov(a, 3, |d2, h| {
                let s = (PI * d2.sqrt() / h[2]).sin();
                h[0] * h[0] * (-2.0 * s * s / (h[1] * h[1])).exp()
            })
        }),
        ("gp_dot_prod_cov", |_, a| gp_dot_prod(a)),
        // ---- more linear algebra -----------------------------------------------------
        ("add_diag", |_, a| {
            let mut m = mat_arg(&a[0])?.clone();
            let n = m.nrows().min(m.ncols());
            match &a[1] {
                Value::Vector(d) => {
                    if d.len() != n {
                        return Err(format!("a diagonal of {n} with a vector of {}", d.len()));
                    }
                    for i in 0..n {
                        m[(i, i)] += d[i];
                    }
                }
                d => {
                    let d = real_arg(d)?;
                    for i in 0..n {
                        m[(i, i)] += d;
                    }
                }
            }
            Ok(Value::Matrix(m))
        }),
        ("diag_pre_multiply", |_, a| {
            let (v, m) = (vec_arg(&a[0])?, mat_arg(&a[1])?);
            rhs_rows(m, v.len())?;
            let mut out = m.clone();
            for (i, mut row) in out.row_iter_mut().enumerate() {
                row *= v[i];
            }
            Ok(Value::Matrix(out))
        }),
        ("diag_post_multiply", |_, a| {
            let (m, v) = (mat_arg(&a[0])?, vec_arg(&a[1])?);
            if m.ncols() != v.len() {
                return Err(format!(
                    "a matrix of {} columns with a vector of {}",
                    m.ncols(),
                    v.len()
                ));
            }
            let mut out = m.clone();
            for (j, mut col) in out.column_iter_mut().enumerate() {
                col *= v[j];
            }
            Ok(Value::Matrix(out))
        }),
        ("quad_form_diag", |_, a| {
            let (m, v) = (square_arg(&a[0])?, vec_arg(&a[1])?);
            rhs_rows(m, v.len())?;
            Ok(Value::Matrix(DMatrix::from_fn(
                m.nrows(),
                m.ncols(),
                |i, j| v[i] * m[(i, j)] * v[j],
            )))
        }),
        ("quad_form_sym", |_, a| {
            let (m, v) = (mat_arg(&a[0])?, vec_arg(&a[1])?);
            symmetric(m)?;
            rhs_rows(m, v.len())?;
            Ok(Value::Real(v.dot(&(m * v))))
        }),
        ("trace_quad_form", |_, a| {
            let (m, b) = (square_arg(&a[0])?, mat_arg(&a[1])?);
            rhs_rows(m, b.nrows())?;
            Ok(Value::Real((b.transpose() * m * b).trace()))
        }),
        ("mdivide_right", |_, a| {
            let (b, m) = (mat_arg(&a[0])?, square_arg(&a[1])?);
            right_cols(b, m)?;
            // B A⁻¹ = (A'⁻¹ B')'.
            let x = m
                .transpose()
                .lu()
                .solve(&b.transpose())
                .ok_or("the matrix is singular")?;
            Ok(Value::Matrix(x.transpose()))
        }),
        ("mdivide_right_tri_low", |_, a| {
            let (b, l) = (mat_arg(&a[0])?, square_arg(&a[1])?);
            right_cols(b, l)?;
            let x = l
                .lower_triangle()
                .transpose()
                .solve_upper_triangular(&b.transpose())
                .ok_or("the matrix is singular")?;
            Ok(Value::Matrix(x.transpose()))
        }),
        ("mdivide_right_spd", |_, a| {
            let (b, m) = (mat_arg(&a[0])?, mat_arg(&a[1])?);
            let c = spd(m)?;
            right_cols(b, m)?;
            Ok(Value::Matrix(c.solve(&b.transpose()).transpose()))
        }),
        ("log_determinant_spd", |_, a| {
            let l = cholesky(mat_arg(&a[0])?)?;
            Ok(Value::Real(
                2.0 * l.diagonal().iter().map(|d| d.ln()).sum::<f64>(),
            ))
        }),
        ("inverse_spd", |_, a| {
            Ok(Value::Matrix(spd(mat_arg(&a[0])?)?.inverse()))
        }),
        ("chol2inv", |_, a| {
            let l = square_arg(&a[0])?.lower_triangle();
            let n = l.nrows();
            let li = l
                .solve_lower_triangular(&DMatrix::identity(n, n))
                .ok_or("the Cholesky factor is singular")?;
            Ok(Value::Matrix(li.transpose() * li))
        }),
        ("rows_dot_product", |_, a| {
            let (x, y) = (mat_arg(&a[0])?, mat_arg(&a[1])?);
            if x.shape() != y.shape() {
                return Err(format!(
                    "the matrices are {} x {} and {} x {}",
                    x.nrows(),
                    x.ncols(),
                    y.nrows(),
                    y.ncols()
                ));
            }
            Ok(Value::Vector(DVector::from_fn(x.nrows(), |i, _| {
                x.row(i).dot(&y.row(i))
            })))
        }),
        ("rows_dot_self", |_, a| {
            let x = mat_arg(&a[0])?;
            Ok(Value::Vector(DVector::from_fn(x.nrows(), |i, _| {
                x.row(i).norm_squared()
            })))
        }),
        ("symmetrize_from_lower_tri", |_, a| {
            let m = square_arg(&a[0])?;
            Ok(Value::Matrix(DMatrix::from_fn(
                m.nrows(),
                m.ncols(),
                |i, j| m[(i.max(j), i.min(j))],
            )))
        }),
    ];
    for &(name, call) in rows {
        entries.push((name, Native::Function(call)));
    }
}

// ---- argument checks -----------------------------------------------------------------

/// `select(c, a, b)`: elementwise if, nonzero (and NaN) picking `a`.
fn select(c: &Value, a: &Value, b: &Value) -> Result<Value, String> {
    let pick = |x: f64| x != 0.0;
    // Element i of a value of the condition's shape, or a real broadcast.
    let at = |v: &Value, i: usize| -> Result<f64, String> {
        match v {
            Value::Int(k) => Ok(*k as f64),
            Value::Real(x) => Ok(*x),
            v => Ok(elems(v)?[i]),
        }
    };
    match c {
        Value::Int(_) | Value::Real(_) => {
            let chosen = if pick(c.as_real().unwrap_or(0.0)) {
                a
            } else {
                b
            };
            Ok(match chosen {
                Value::Int(k) => Value::Real(*k as f64),
                v => v.clone(),
            })
        }
        Value::Vector(cv) => {
            for v in [a, b] {
                if let Value::Vector(x) = v {
                    if x.len() != cv.len() {
                        return Err(format!("sizes {} and {} differ", x.len(), cv.len()));
                    }
                }
            }
            let mut out = cv.clone();
            for (i, ci) in cv.iter().enumerate() {
                out[i] = if pick(*ci) { at(a, i)? } else { at(b, i)? };
            }
            Ok(Value::Vector(out))
        }
        Value::Matrix(cm) => {
            for v in [a, b] {
                if let Value::Matrix(x) = v {
                    if x.shape() != cm.shape() {
                        return Err(format!(
                            "shapes {:?} and {:?} differ",
                            x.shape(),
                            cm.shape()
                        ));
                    }
                }
            }
            let mut out = cm.clone();
            for (i, ci) in cm.iter().enumerate() {
                out.as_mut_slice()[i] = if pick(*ci) { at(a, i)? } else { at(b, i)? };
            }
            Ok(Value::Matrix(out))
        }
        v => Err(format!(
            "the condition must be a number, vector or matrix, got {}",
            v.type_name()
        )),
    }
}

fn int_arg(v: &Value) -> Result<i64, String> {
    v.as_int()
        .ok_or_else(|| format!("expected an int, got {}", v.type_name()))
}

fn positive(name: &str, x: f64) -> Result<(), String> {
    if x > 0.0 && x.is_finite() {
        Ok(())
    } else {
        Err(format!("{name} must be positive and finite, got {x}"))
    }
}

fn probability(name: &str, x: f64) -> Result<(), String> {
    if (0.0..=1.0).contains(&x) {
        Ok(())
    } else {
        Err(format!("{name} must be in [0, 1], got {x}"))
    }
}

/// 1-based position in 1..=n -> 0-based.
fn position(v: &Value, n: usize, what: &str) -> Result<usize, String> {
    let k = int_arg(v)?;
    if k >= 1 && (k as usize) <= n {
        Ok(k as usize - 1)
    } else {
        Err(format!("{what} {k} is out of range 1..{n}"))
    }
}

fn fits(n: usize, len: usize) -> Result<(), String> {
    if n <= len {
        Ok(())
    } else {
        Err(format!("{n} elements asked for, the vector has {len}"))
    }
}

fn square_arg(v: &Value) -> Result<&DMatrix<f64>, String> {
    let m = mat_arg(v)?;
    if m.is_square() {
        Ok(m)
    } else {
        Err(format!(
            "needs a square matrix, got {} x {}",
            m.nrows(),
            m.ncols()
        ))
    }
}

fn rhs_rows(m: &DMatrix<f64>, rows: usize) -> Result<(), String> {
    if m.nrows() == rows {
        Ok(())
    } else {
        Err(format!(
            "a {} x {} matrix with {rows} elements on the other side",
            m.nrows(),
            m.ncols()
        ))
    }
}

/// Symmetric to Stan's tolerance (1e-8, relative to the larger element).
fn symmetric(m: &DMatrix<f64>) -> Result<(), String> {
    if !m.is_square() {
        return Err(format!(
            "needs a square matrix, got {} x {}",
            m.nrows(),
            m.ncols()
        ));
    }
    for i in 0..m.nrows() {
        for j in i + 1..m.ncols() {
            let (x, y) = (m[(i, j)], m[(j, i)]);
            let gap = (x - y).abs();
            if gap.is_nan() || gap > 1e-8 * x.abs().max(y.abs()).max(1.0) {
                return Err(format!(
                    "the matrix is not symmetric: m[{}, {}] = {x}, m[{}, {}] = {y}",
                    i + 1,
                    j + 1,
                    j + 1,
                    i + 1
                ));
            }
        }
    }
    Ok(())
}

fn simplex(theta: &DVector<f64>) -> Result<(), String> {
    if let Some(x) = theta.iter().find(|x| !x.is_finite() || **x < 0.0) {
        return Err(format!("theta must be non-negative and finite, has {x}"));
    }
    let total: f64 = theta.sum();
    if (total - 1.0).abs() > 1e-8 {
        return Err(format!("theta must sum to 1, sums to {total}"));
    }
    Ok(())
}

// ---- shared computations ---------------------------------------------------------------

/// A vector argument as one column, a real as one element.
fn column(v: &Value) -> Result<Vec<f64>, String> {
    match v {
        Value::Vector(x) => Ok(x.as_slice().to_vec()),
        other => Ok(vec![real_arg(other)?]),
    }
}

/// A matrix, or a vector as a one-column matrix.
fn as_matrix(v: &Value) -> Result<DMatrix<f64>, String> {
    match v {
        Value::Matrix(m) => Ok(m.clone()),
        Value::Vector(x) => Ok(DMatrix::from_column_slice(x.len(), 1, x.as_slice())),
        other => Err(format!(
            "expected a matrix or vector, got {}",
            other.type_name()
        )),
    }
}

fn variance(x: &[f64]) -> Result<f64, String> {
    if x.len() < 2 {
        return Err(format!("needs at least 2 elements, got {}", x.len()));
    }
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    Ok(x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0))
}

fn sorted(v: &DVector<f64>, descending: bool) -> Result<Value, String> {
    if v.iter().any(|x| x.is_nan()) {
        return Err("cannot sort a vector containing NaN".into());
    }
    let mut xs = v.as_slice().to_vec();
    xs.sort_by(|a, b| a.partial_cmp(b).expect("no NaN"));
    if descending {
        xs.reverse();
    }
    Ok(Value::Vector(DVector::from_vec(xs)))
}

fn choose(n: i64, k: i64) -> Result<i64, String> {
    if n < 0 || k < 0 {
        return Err(format!(
            "n and k must be non-negative, got n = {n}, k = {k}"
        ));
    }
    if k > n {
        return Ok(0);
    }
    let k = k.min(n - k);
    let mut r: i128 = 1;
    for i in 1..=k as i128 {
        // r * (n - k + i) / i is exact at every step (a binomial coefficient)
        r = r * (n as i128 - k as i128 + i) / i;
        if r > i64::MAX as i128 {
            return Err(format!("choose({n}, {k}) overflows an int"));
        }
    }
    Ok(r as i64)
}

/// L * L' = m, checking symmetry first (nalgebra reads one triangle only).
fn cholesky(m: &DMatrix<f64>) -> Result<DMatrix<f64>, String> {
    symmetric(m)?;
    m.clone()
        .cholesky()
        .map(|c| c.l())
        .ok_or_else(|| "the matrix is not positive definite".to_string())
}

/// Eigenvalues ascending, with their eigenvectors as columns in that order.
fn eigen_sym(m: &DMatrix<f64>) -> Result<(DVector<f64>, DMatrix<f64>), String> {
    symmetric(m)?;
    let e = m.clone().symmetric_eigen();
    let mut order: Vec<usize> = (0..e.eigenvalues.len()).collect();
    order.sort_by(|&i, &j| {
        e.eigenvalues[i]
            .partial_cmp(&e.eigenvalues[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let values = DVector::from_iterator(order.len(), order.iter().map(|&i| e.eigenvalues[i]));
    let mut vectors =
        DMatrix::from_fn(m.nrows(), order.len(), |r, c| e.eigenvectors[(r, order[c])]);
    // The sign convention (JAX step 4): the largest-magnitude component of
    // each eigenvector, the first on a tie, is positive. An eigenvector's
    // sign is otherwise the linear-algebra library's choice, and a kernel
    // that draws along eigenvectors would differ by backend.
    for mut col in vectors.column_iter_mut() {
        let mut k = 0;
        for (i, x) in col.iter().enumerate() {
            if x.abs() > col[k].abs() {
                k = i;
            }
        }
        if col[k] < 0.0 {
            col.neg_mut();
        }
    }
    Ok((values, vectors))
}

/// `m \ b` for a vector or matrix b, with the size checked first.
fn solve(
    m: &DMatrix<f64>,
    b: &Value,
    f: impl Fn(&DMatrix<f64>) -> Option<DMatrix<f64>>,
) -> Option<Result<Value, String>> {
    let rhs = match as_matrix(b) {
        Ok(rhs) => rhs,
        Err(e) => return Some(Err(e)),
    };
    if let Err(e) = rhs_rows(m, rhs.nrows()) {
        return Some(Err(e));
    }
    let x = f(&rhs)?;
    Some(Ok(match b {
        Value::Vector(_) => Value::Vector(x.column(0).into_owned()),
        _ => Value::Matrix(x),
    }))
}

fn softmax(x: &DVector<f64>) -> Result<DVector<f64>, String> {
    if x.iter().any(|v| v.is_nan()) {
        return Err("beta contains NaN".into());
    }
    let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if m == f64::NEG_INFINITY {
        return Err("every element of beta is -inf".into());
    }
    let w = x.map(|v| (v - m).exp());
    let total = w.sum();
    Ok(w / total)
}

/// The 1-based category a uniform u falls in, through the cumulative sum.
/// Rounding can leave the total just under u: the last category with any
/// weight takes it.
fn pick(w: &[f64], u: f64) -> i64 {
    let mut total = 0.0;
    for (k, &x) in w.iter().enumerate() {
        total += x;
        if u < total {
            return k as i64 + 1;
        }
    }
    w.iter().rposition(|&x| x > 0.0).map_or(w.len(), |k| k + 1) as i64
}

fn poisson(c: &mut Ctx<'_, '_>, lambda: f64) -> Result<Value, String> {
    if lambda.is_nan() || lambda < 0.0 {
        return Err(format!("lambda must be non-negative, got {lambda}"));
    }
    if lambda >= (1u64 << 30) as f64 {
        return Err(format!("lambda must be below 2^30, got {lambda}"));
    }
    if lambda == 0.0 {
        return Ok(Value::Int(0));
    }
    let p = Poisson::new(lambda).map_err(|e| e.to_string())?;
    Ok(Value::Int(c.rng()?.sample(p) as i64))
}

fn normals(rng: &mut ChainRng, n: usize) -> DVector<f64> {
    DVector::from_iterator(n, (0..n).map(|_| rng.sample::<f64, _>(StandardNormal)))
}

/// One draw per broadcast element, in index order: a real if every
/// argument is a real, else a vector.
fn draw_each(
    c: &mut Ctx<'_, '_>,
    a: &[Value],
    mut f: impl FnMut(&mut ChainRng, &[f64]) -> Result<f64, String>,
) -> Result<Value, String> {
    let n = broadcast_len(a)?;
    let rng = c.rng()?;
    let mut p = vec![0.0; a.len()];
    let mut one = |i: usize, p: &mut Vec<f64>| {
        for (k, v) in a.iter().enumerate() {
            p[k] = elem(v, i);
        }
        f(rng, p)
    };
    match n {
        None => one(0, &mut p).map(Value::Real),
        Some(n) => {
            let mut out = DVector::zeros(n);
            for i in 0..n {
                out[i] = one(i, &mut p)?;
            }
            Ok(Value::Vector(out))
        }
    }
}

/// A density summed over broadcast elements.
fn sum_each(a: &[Value], f: fn(&[f64]) -> Result<f64, String>) -> Result<Value, String> {
    let n = broadcast_len(a)?.unwrap_or(1);
    let mut p = vec![0.0; a.len()];
    let mut total = 0.0;
    for i in 0..n {
        for (k, v) in a.iter().enumerate() {
            p[k] = elem(v, i);
        }
        total += f(&p)?;
    }
    Ok(Value::Real(total))
}

/// The elements of an `int` (one) or an `array[] int`.
fn int_items(v: &Value) -> Result<Vec<i64>, String> {
    match v {
        Value::Int(n) => Ok(vec![*n]),
        Value::Array { items, .. } => items.iter().map(int_arg).collect(),
        other => Err(format!(
            "expected an int or an array of ints, got {}",
            other.type_name()
        )),
    }
}

/// A mass function summed over its broadcast elements: the first `ints`
/// arguments are `int` or `array[] int` (outcomes, trial counts), the rest
/// reals or vectors. Arrays and vectors must agree in length; a single
/// value broadcasts.
fn sum_pmf(
    a: &[Value],
    ints: usize,
    f: impl Fn(&[i64], &[f64]) -> Result<f64, String>,
) -> Result<Value, String> {
    let int_args: Vec<(bool, Vec<i64>)> = a[..ints]
        .iter()
        .map(|v| Ok((matches!(v, Value::Array { .. }), int_items(v)?)))
        .collect::<Result<_, String>>()?;
    let mut n = broadcast_len(&a[ints..])?;
    for (is_array, items) in &int_args {
        if *is_array {
            match n {
                Some(m) if m != items.len() => {
                    return Err(format!("sizes {m} and {} differ", items.len()))
                }
                _ => n = Some(items.len()),
            }
        }
    }
    let n = n.unwrap_or(1);
    let mut k = vec![0; ints];
    let mut p = vec![0.0; a.len() - ints];
    let mut total = 0.0;
    for i in 0..n {
        for (j, (is_array, items)) in int_args.iter().enumerate() {
            k[j] = if *is_array { items[i] } else { items[0] };
        }
        for (j, v) in a[ints..].iter().enumerate() {
            p[j] = elem(v, i);
        }
        total += f(&k, &p)?;
    }
    Ok(Value::Real(total))
}

/// `f(k)` (0-based) summed over the 1-based categories in an `int` or
/// `array[] int`; -inf for one out of range.
fn sum_categorical(k: &Value, n: usize, f: impl Fn(usize) -> f64) -> Result<Value, String> {
    let mut total = 0.0;
    for k in int_items(k)? {
        total += if k < 1 || k as usize > n {
            f64::NEG_INFINITY
        } else {
            f(k as usize - 1)
        };
    }
    Ok(Value::Real(total))
}

/// `c * x`, 0 when c is 0 (whatever x is).
fn xmul(c: f64, x: f64) -> f64 {
    if c == 0.0 {
        0.0
    } else {
        c * x
    }
}

/// log of the binomial coefficient (n + phi - 1 over n).
fn nb2_lchoose(n: f64, phi: f64) -> f64 {
    lgamma_diff(phi, n) - libm::lgamma(n + 1.0)
}

/// The Stirling series' remainder, lgamma(x) - ((x - 1/2) log x - x +
/// log(2π) / 2), for x >= 10.
fn stirling_rest(x: f64) -> f64 {
    let w = 1.0 / (x * x);
    (1.0 / 12.0
        + w * (-1.0 / 360.0
            + w * (1.0 / 1260.0 + w * (-1.0 / 1680.0 + w * (1.0 / 1188.0 - w * 691.0 / 360360.0)))))
        / x
}

/// lgamma(a + n) - lgamma(a), without the cancellation a large `a` gives
/// (a negative binomial's precision phi, say): through the Stirling series
/// above 10.
fn lgamma_diff(a: f64, n: f64) -> f64 {
    if a < 10.0 || n == 0.0 {
        return libm::lgamma(a + n) - libm::lgamma(a);
    }
    (a - 0.5) * (n / a).ln_1p() + n * (a + n).ln() - n + stirling_rest(a + n) - stirling_rest(a)
}

/// The Cholesky decomposition of a symmetric positive-definite matrix.
fn spd(m: &DMatrix<f64>) -> Result<nalgebra::Cholesky<f64, nalgebra::Dyn>, String> {
    symmetric(m)?;
    m.clone()
        .cholesky()
        .ok_or_else(|| "the matrix is not positive definite".to_string())
}

fn right_cols(b: &DMatrix<f64>, m: &DMatrix<f64>) -> Result<(), String> {
    if b.ncols() == m.nrows() {
        Ok(())
    } else {
        Err(format!(
            "a left-hand side of {} columns with a {} x {} matrix",
            b.ncols(),
            m.nrows(),
            m.ncols()
        ))
    }
}

/// The points of a GP covariance: each a row (an `array[] real` gives one
/// column).
fn gp_points(v: &Value) -> Result<DMatrix<f64>, String> {
    let Value::Array { items, elem, .. } = v else {
        return Err(format!(
            "expected an array of points, got {}",
            v.type_name()
        ));
    };
    let dim = match elem {
        Ty::Vector(_) => items.first().map_or(0, |x| match x {
            Value::Vector(x) => x.len(),
            _ => 0,
        }),
        _ => 1,
    };
    let mut m = DMatrix::zeros(items.len(), dim);
    for (i, x) in items.iter().enumerate() {
        let row: Vec<f64> = match x {
            Value::Vector(x) => x.iter().copied().collect(),
            x => vec![real_arg(x)?],
        };
        if row.len() != dim {
            return Err(format!(
                "point {} has {} dimensions, point 1 has {dim}",
                i + 1,
                row.len()
            ));
        }
        for (j, x) in row.into_iter().enumerate() {
            if x.is_nan() {
                return Err(format!("point {} is NaN", i + 1));
            }
            m[(i, j)] = x;
        }
    }
    Ok(m)
}

/// The two point sets of a covariance (one twice for `f(x, ...)`), and the
/// `hypers` real hyperparameters after them.
/// Two point sets (rows) and the hyperparameters after them.
type GpArgs = (DMatrix<f64>, DMatrix<f64>, Vec<f64>);

fn gp_args(a: &[Value], hypers: usize) -> Result<GpArgs, String> {
    let n = a.len() - hypers;
    let x1 = gp_points(&a[0])?;
    let x2 = if n == 2 {
        gp_points(&a[1])?
    } else {
        x1.clone()
    };
    if x1.nrows() > 0 && x2.nrows() > 0 && x1.ncols() != x2.ncols() {
        return Err(format!(
            "the points have {} and {} dimensions",
            x1.ncols(),
            x2.ncols()
        ));
    }
    let h = a[n..].iter().map(real_arg).collect::<Result<Vec<_>, _>>()?;
    Ok((x1, x2, h))
}

/// A stationary covariance: `k(squared distance, hyperparameters)`. Every
/// hyperparameter (sigma, l, p) must be positive.
fn gp_cov(a: &[Value], hypers: usize, k: fn(f64, &[f64]) -> f64) -> Result<Value, String> {
    let (x1, x2, h) = gp_args(a, hypers)?;
    for (name, x) in ["sigma", "l", "p"].iter().zip(&h) {
        positive(name, *x)?;
    }
    Ok(Value::Matrix(DMatrix::from_fn(
        x1.nrows(),
        x2.nrows(),
        |i, j| k((x1.row(i) - x2.row(j)).norm_squared(), &h),
    )))
}

fn gp_dot_prod(a: &[Value]) -> Result<Value, String> {
    let (x1, x2, h) = gp_args(a, 1)?;
    let sigma = h[0];
    if !(sigma >= 0.0 && sigma.is_finite()) {
        return Err(format!(
            "sigma must be non-negative and finite, got {sigma}"
        ));
    }
    Ok(Value::Matrix(DMatrix::from_fn(
        x1.nrows(),
        x2.nrows(),
        |i, j| sigma * sigma + x1.row(i).dot(&x2.row(j)),
    )))
}

fn positive_diagonal(l: &DMatrix<f64>) -> Result<(), String> {
    match (0..l.nrows()).find(|&i| l[(i, i)].is_nan() || l[(i, i)] <= 0.0) {
        Some(i) => Err(format!(
            "the Cholesky factor needs a positive diagonal, has {} at [{}, {}]",
            l[(i, i)],
            i + 1,
            i + 1
        )),
        None => Ok(()),
    }
}

fn mvn_cholesky_lpdf(
    y: &DVector<f64>,
    mu: &DVector<f64>,
    l: &DMatrix<f64>,
) -> Result<Value, String> {
    same_len("multi_normal", y, mu)?;
    rhs_rows(l, y.len())?;
    positive_diagonal(l)?;
    let r = l
        .solve_lower_triangular(&(y - mu))
        .ok_or("the Cholesky factor is singular")?;
    let log_det: f64 = (0..l.nrows()).map(|i| l[(i, i)].ln()).sum();
    Ok(Value::Real(
        -(y.len() as f64) * HALF_LN_2PI - log_det - 0.5 * r.norm_squared(),
    ))
}

// ---- special functions ---------------------------------------------------------------------

/// c * log(y), with 0 * log(0) = 0 (a density's boundary term).
fn xlogy(c: f64, y: f64) -> f64 {
    if c == 0.0 && !y.is_nan() {
        0.0
    } else {
        c * y.ln()
    }
}

/// c * log(1 - y), with 0 * log(0) = 0.
fn xlog1my(c: f64, y: f64) -> f64 {
    if c == 0.0 && !y.is_nan() {
        0.0
    } else {
        c * log1m(y)
    }
}

fn lbeta(a: f64, b: f64) -> f64 {
    libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b)
}

fn lchoose(n: f64, k: f64) -> f64 {
    libm::lgamma(n + 1.0) - libm::lgamma(k + 1.0) - libm::lgamma(n - k + 1.0)
}

fn phi(x: f64) -> f64 {
    0.5 * libm::erfc(-x / SQRT_2)
}

/// log Phi(z), accurate in both tails: log1p of the upper tail above 0,
/// erfc in the middle, the asymptotic series where erfc underflows.
fn log_phi(z: f64) -> f64 {
    if z.is_nan() {
        f64::NAN
    } else if z > 0.0 {
        (-0.5 * libm::erfc(z / SQRT_2)).ln_1p()
    } else if z > -37.5 {
        (0.5 * libm::erfc(-z / SQRT_2)).ln()
    } else if z == f64::NEG_INFINITY {
        f64::NEG_INFINITY
    } else {
        let w = 1.0 / (z * z);
        -0.5 * z * z - HALF_LN_2PI - (-z).ln() + (-w + 3.0 * w * w - 15.0 * w * w * w).ln_1p()
    }
}

/// Standard normal quantile: Acklam's rational approximation (relative
/// error 1.15e-9), then one Halley step on Phi, which brings it to about
/// machine precision. Computed on the lower half; the upper by symmetry.
fn inv_phi(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.38357751867269e2,
        -3.066479806614716e1,
        2.506628277459239e0,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838e0,
        -2.549732539343734e0,
        4.374664141464968e0,
        2.938163982698783e0,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996e0,
        3.754408661907416e0,
    ];
    const LOW: f64 = 0.02425;
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p > 0.5 {
        // 1 - p is exact here (Sterbenz), and the refinement below stays
        // accurate only where Phi(x) is not close to 1.
        return -inv_phi(1.0 - p);
    }
    let tail = |q: f64| {
        let q = (-2.0 * q.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    let x = if p < LOW {
        tail(p)
    } else if p <= 1.0 - LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail(1.0 - p)
    };
    let e = phi(x) - p;
    let u = e * (2.0 * PI).sqrt() * (0.5 * x * x).exp();
    x - u / (1.0 + 0.5 * x * u)
}

/// ψ(x): reflection below 0, the recurrence ψ(x) = ψ(x + 1) - 1/x up to
/// x >= 15 (where the series is exact to rounding), then the asymptotic series.
fn digamma(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY || (x <= 0.0 && x == x.floor()) {
        return f64::NAN;
    }
    if x < 0.0 {
        return digamma(1.0 - x) - PI / (PI * x).tan();
    }
    let (mut x, mut r) = (x, 0.0);
    while x < 15.0 {
        r -= 1.0 / x;
        x += 1.0;
    }
    let f = 1.0 / (x * x);
    r + x.ln()
        - 0.5 / x
        - f * (1.0 / 12.0 - f * (1.0 / 120.0 - f * (1.0 / 252.0 - f * (1.0 / 240.0 - f / 132.0))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        a == b || (a - b).abs() <= tol * a.abs().max(b.abs()).max(1e-300)
    }

    #[test]
    fn special_functions_against_known_values() {
        // Phi and its inverse
        assert!(close(phi(1.959963984540054), 0.975, 1e-15));
        for p in [1e-300, 1e-20, 0.001, 0.02425, 0.3, 0.5, 0.9, 0.999] {
            assert!(close(phi(inv_phi(p)), p, 1e-13), "inv_Phi({p})");
        }
        assert_eq!(inv_phi(0.5), 0.0);
        // log Phi in both tails
        assert!(close(log_phi(-40.0), -804.6084420137538, 1e-12));
        assert!(close(log_phi(10.0), -7.619853024160527e-24, 1e-9));
        assert!(close(log_phi(0.0), -LN_2, 1e-15));
        // digamma: ψ(1) = -γ, ψ(1/2) = -γ - 2 ln 2, reflection
        let gamma = std::f64::consts::EULER_GAMMA;
        assert!(close(digamma(1.0), -gamma, 1e-14));
        assert!(close(digamma(0.5), -gamma - 2.0 * LN_2, 1e-14));
        assert!(close(digamma(-0.5), 0.03648997397857652, 1e-12));
        assert!(digamma(-2.0).is_nan());
        assert!(close(lchoose(10.0, 3.0), 120f64.ln(), 1e-13));
    }

    /// lgamma(a + n) - lgamma(a) through the Stirling series, against the
    /// exact sum of logs for integer n.
    #[test]
    fn lgamma_differences_are_exact_for_large_arguments() {
        for (a, n) in [(10.0, 3.0), (1e4, 25.0), (3.7e6, 1000.0), (12.5, 0.0)] {
            let exact: f64 = (0..n as usize).map(|k| (a + k as f64).ln()).sum();
            assert!(close(lgamma_diff(a, n), exact, 1e-14), "{a} {n}");
        }
        assert!(close(
            lgamma_diff(2.5, 4.0),
            libm::lgamma(6.5) - libm::lgamma(2.5),
            1e-14
        ));
    }

    fn native(name: &str) -> super::super::CallFn {
        let mut entries = vec![];
        push(&mut entries);
        match entries.into_iter().find(|(n, _)| *n == name) {
            Some((_, Native::Function(f))) => f,
            _ => panic!("{name}"),
        }
    }

    fn ints(xs: &[i64]) -> Value {
        Value::Array {
            elem: Ty::Int,
            items: xs.iter().map(|x| Value::Int(*x)).collect(),
            capacity: None,
        }
    }

    /// The mass functions take `array[] int` outcomes: summed, sizes
    /// checked, an int or a real broadcasting.
    #[test]
    fn mass_functions_sum_over_arrays_of_outcomes() {
        let f = |name: &str, a: &[Value]| {
            let mut c = Ctx {
                dim: 0,
                state: None,
                ev: None,
                rng: None,
                metric: None,
                phase: Default::default(),
                population: None,
            };
            native(name)(&mut c, a)
        };
        let v = |x: &[f64]| Value::Vector(DVector::from_column_slice(x));
        let one = |n, l| match f("poisson_lpmf", &[Value::Int(n), Value::Real(l)]) {
            Ok(Value::Real(x)) => x,
            other => panic!("{other:?}"),
        };
        let Ok(Value::Real(sum)) = f("poisson_lpmf", &[ints(&[1, 4]), v(&[2.0, 3.0])]) else {
            panic!()
        };
        assert!(close(sum, one(1, 2.0) + one(4, 3.0), 1e-15));
        let Ok(Value::Real(bc)) = f("poisson_lpmf", &[ints(&[1, 4]), Value::Real(2.0)]) else {
            panic!()
        };
        assert!(close(bc, one(1, 2.0) + one(4, 2.0), 1e-15));
        assert_eq!(
            f("poisson_lpmf", &[ints(&[1, 4, 2]), v(&[2.0, 3.0])]).unwrap_err(),
            "sizes 2 and 3 differ"
        );
        assert_eq!(
            f(
                "binomial_lpmf",
                &[ints(&[1, 2]), ints(&[3]), Value::Real(0.5)]
            )
            .unwrap_err(),
            "sizes 2 and 1 differ"
        );
        // An empty array: nothing to add.
        assert_eq!(
            f("bernoulli_lpmf", &[ints(&[]), Value::Real(0.5)]).unwrap(),
            Value::Real(0.0)
        );
        assert_eq!(
            f("categorical_logit_lpmf", &[ints(&[1, 3]), v(&[0.0, 0.0])]).unwrap(),
            Value::Real(f64::NEG_INFINITY)
        );
    }

    /// `select`: elementwise if, both branches computed, reals broadcast.
    #[test]
    fn select_is_an_elementwise_if() {
        use nalgebra::{DMatrix, DVector};
        let v = |x: &[f64]| Value::Vector(DVector::from_column_slice(x));
        let l: [f64; 3] = [0.0, 2.0, -3.0];
        let k: f64 = 100.0;
        let soft = DVector::from_iterator(3, l.iter().map(|x| x / (k * x).tanh()));
        assert!(soft[0].is_nan());
        let out = select(&v(&l), &Value::Vector(soft), &Value::Real(1.0 / k)).unwrap();
        assert_eq!(out, v(&[0.01, 2.0, 3.0]));
        // NaN in the condition picks a, as `if` would.
        assert_eq!(
            select(&v(&[f64::NAN, 0.0]), &Value::Real(1.0), &Value::Int(2)).unwrap(),
            v(&[1.0, 2.0])
        );
        // A real condition picks a whole value.
        assert_eq!(
            select(&Value::Int(0), &v(&[1.0]), &v(&[5.0])).unwrap(),
            v(&[5.0])
        );
        assert_eq!(
            select(&Value::Real(1.0), &Value::Int(3), &Value::Real(0.5)).unwrap(),
            Value::Real(3.0)
        );
        // Matrices, column-major like everything else.
        let c = Value::Matrix(DMatrix::from_column_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]));
        let a = Value::Matrix(DMatrix::from_column_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]));
        assert_eq!(
            select(&c, &a, &Value::Real(0.0)).unwrap(),
            Value::Matrix(DMatrix::from_column_slice(2, 2, &[1.0, 0.0, 0.0, 4.0]))
        );
        assert!(select(&v(&[1.0, 0.0]), &v(&[1.0]), &Value::Real(0.0)).is_err());
    }

    #[test]
    fn exact_integers() {
        assert_eq!(choose(10, 3), Ok(120));
        assert_eq!(choose(3, 5), Ok(0));
        assert_eq!(choose(66, 33), Ok(7219428434016265740));
        assert!(choose(68, 34).is_err());
        assert!(choose(-1, 0).is_err());
    }

    #[test]
    fn categorical_pick_inverts_the_cumulative_sum() {
        let w = [0.2, 0.0, 0.5, 0.3];
        assert_eq!(pick(&w, 0.0), 1);
        assert_eq!(pick(&w, 0.2), 3);
        assert_eq!(pick(&w, 0.69), 3);
        assert_eq!(pick(&w, 0.7), 4);
        // rounding left the total below u: the last category with weight
        assert_eq!(pick(&[0.5, 0.49999999999, 0.0], 0.999999999999), 2);
    }
}
