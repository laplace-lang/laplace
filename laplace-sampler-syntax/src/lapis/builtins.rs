//! The built-in kernel context and function library, as one registry: what
//! each built-in is called, its documentation, its type rule and its RNG use.
//!
//! Everything a `.lapis` can name without declaring it lives here:
//! context values (`q`, `lp`, `grad`, `dim`, `metric`), context functions
//! (`log_density`, `log_density_grad`, `leapfrog`), the terminal statements
//! (`propose`, `move`), and the small function library. Each [`Entry`]
//! carries its type rule (used by the checker, 2.2) and its RNG use,
//! documented because the Phase 2 equivalence tests replay the random
//! stream draw for draw. The implementations live in laplace-sample
//! (`lapis::natives`), keyed by the same names; a test there checks the
//! two lists agree.
//!
//! Adding a built-in is one `entries.push(...)` in [`Registry::standard`]
//! plus its implementation in `natives`.
//! Candidates recorded for after v1 (`docs/sampler/open-questions.md`):
//! `is_warmup`, `iteration` (extensions A4). The Hessian and the
//! Hessian-vector product arrived in extensions A2.
//!
//! Elementwise arithmetic (`+ - * / .* ./ ^`, unary `-`) is built into the
//! interpreter, not this table.

use super::types::{Size, Ty};

mod stdlib;

/// Type rule: argument types, their values when they are compile-time
/// integer constants, and `dim` when known.
pub type SigFn = fn(&[Ty], &[Option<i64>], Option<usize>) -> Result<Ty, String>;

pub enum Kind {
    /// A context value such as `q`.
    Value { ty: fn(Option<usize>) -> Ty },
    /// A function. Terminal functions (`propose`, `move`) end a step.
    Function { sig: SigFn, terminal: bool },
}

pub struct Entry {
    pub name: &'static str,
    /// How it is written, with its type: `vector[dim] q` for a value,
    /// `real log_density(vector[dim] x)` for a function, one per overload.
    /// A test checks each against the type rule.
    pub signatures: &'static [&'static str],
    /// What it is or does (the signature is not repeated here).
    pub doc: &'static str,
    /// Random numbers drawn from the chain stream per call ("none" if none).
    pub rng: &'static str,
    /// Needs a running chain (chain state, evaluator or RNG): not allowed in
    /// tuning defaults.
    pub needs_chain: bool,
    pub kind: Kind,
}

pub struct Registry {
    entries: Vec<Entry>,
    /// The population context (extensions C2, E7): defined only in a
    /// `kernel ... uses population` kernel. Kept apart from `entries` so
    /// that these names are never reserved elsewhere: an ordinary kernel
    /// may declare its own `others`.
    population: Vec<Entry>,
    /// JAX step 9: what a `uses batches` kernel reads. Apart from
    /// `entries` for the same reason as `population`.
    batches: Vec<Entry>,
}

/// The names of the batch context, in documentation order.
pub const BATCH_CONTEXT: [&str; 3] = ["log_density_grad_batch", "data_size", "batch_size"];

/// The names of the population context, in documentation order.
pub const POPULATION_CONTEXT: [&str; 5] = [
    "others",
    "others_lp",
    "n_others",
    "shared_archive",
    "n_shared_archive",
];

impl Registry {
    pub fn get(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name)
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// A population context value (only in a `uses population` kernel).
    pub fn get_population(&self, name: &str) -> Option<&Entry> {
        self.population.iter().find(|e| e.name == name)
    }

    pub fn population_entries(&self) -> &[Entry] {
        &self.population
    }

    /// A batch context value or function (only in a `uses batches` kernel).
    pub fn get_batches(&self, name: &str) -> Option<&Entry> {
        self.batches.iter().find(|e| e.name == name)
    }

    pub fn batch_entries(&self) -> &[Entry] {
        &self.batches
    }

    /// A name a kernel may not declare as a function or variable: a context
    /// value or function, a terminal or an RNG. Library functions (pure, no
    /// chain needed) are not reserved: a kernel's own function or variable
    /// of that name wins, so adding to the library never breaks a kernel.
    pub fn reserved(&self, name: &str) -> bool {
        self.get(name).is_some_and(|e| {
            e.needs_chain
                || matches!(
                    e.kind,
                    Kind::Value { .. } | Kind::Function { terminal: true, .. }
                )
        })
    }

    /// The v1 registry.
    pub fn standard() -> Registry {
        let mut entries = vec![];

        // ---- context values ----------------------------------------------
        entries.push(Entry {
            name: "q",
            signatures: &["vector[dim] q"],
            doc: Q_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Value { ty: dim_vector },
        });
        entries.push(Entry {
            name: "lp",
            signatures: &["real lp"],
            doc: LP_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Value { ty: |_| Ty::Real },
        });
        entries.push(Entry {
            name: "grad",
            signatures: &["vector[dim] grad"],
            doc: GRAD_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Value { ty: dim_vector },
        });
        entries.push(Entry {
            name: "dim",
            signatures: &["int dim"],
            doc: DIM_DOC,
            rng: "none",
            needs_chain: false,
            kind: Kind::Value { ty: |_| Ty::Int },
        });
        entries.push(Entry {
            name: "metric",
            signatures: &["vector[dim] metric"],
            doc: METRIC_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Value { ty: dim_vector },
        });

        // ---- warmup-only state (E4) ---------------------------------------
        entries.push(Entry {
            name: "is_warmup",
            signatures: &["int is_warmup"],
            doc: IS_WARMUP_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Value { ty: |_| Ty::Int },
        });
        entries.push(Entry {
            name: "iteration",
            signatures: &["int iteration"],
            doc: ITERATION_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Value { ty: |_| Ty::Int },
        });
        entries.push(Entry {
            name: "append",
            signatures: &["void append(array[] T a, T x)"],
            doc: APPEND_DOC,
            rng: "none",
            // Reserved (it writes its first argument), and like every
            // writing statement not allowed in a tuning default.
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, _| match a {
                    [Ty::Array(t, _), x] if t.accepts(x) => Ok(Ty::Void),
                    [Ty::Array(t, _), x] => Err(format!("a holds {t}, x is {x}")),
                    _ => Err(bad_args("append(array[] T a, T x)", a)),
                },
                terminal: false,
            },
        });

        // ---- context functions -------------------------------------------
        entries.push(Entry {
            name: "log_density",
            signatures: &["real log_density(vector[dim] x)"],
            doc: LOG_DENSITY_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, d| {
                    expect(a, &[Ty::Vector(dim_size(d))], "log_density(vector[dim] x)")?;
                    Ok(Ty::Real)
                },
                terminal: false,
            },
        });
        entries.push(Entry {
            name: "log_density_grad",
            signatures: &["tuple(real, vector[dim]) log_density_grad(vector[dim] x)"],
            doc: LOG_DENSITY_GRAD_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, d| {
                    expect(
                        a,
                        &[Ty::Vector(dim_size(d))],
                        "log_density_grad(vector[dim] x)",
                    )?;
                    Ok(Ty::Tuple(vec![Ty::Real, Ty::Vector(dim_size(d))]))
                },
                terminal: false,
            },
        });
        entries.push(Entry {
            name: "log_density_hessian",
            signatures: &[
                "tuple(real, vector[dim], matrix[dim, dim]) log_density_hessian(vector[dim] x)",
            ],
            doc: LOG_DENSITY_HESSIAN_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, d| {
                    let n = dim_size(d);
                    expect(a, &[Ty::Vector(n)], "log_density_hessian(vector[dim] x)")?;
                    Ok(Ty::Tuple(vec![Ty::Real, Ty::Vector(n), Ty::Matrix(n, n)]))
                },
                terminal: false,
            },
        });
        entries.push(Entry {
            name: "hessian_vector",
            signatures: &["tuple(real, vector[dim]) hessian_vector(vector[dim] x, vector[dim] v)"],
            doc: HESSIAN_VECTOR_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, d| {
                    let n = dim_size(d);
                    expect(
                        a,
                        &[Ty::Vector(n), Ty::Vector(n)],
                        "hessian_vector(vector[dim] x, vector[dim] v)",
                    )?;
                    Ok(Ty::Tuple(vec![Ty::Real, Ty::Vector(n)]))
                },
                terminal: false,
            },
        });
        entries.push(Entry {
            name: "leapfrog",
            signatures: &[
                "tuple(vector, vector, real, vector) leapfrog(vector q, vector p, real eps, int steps, vector metric)",
                "tuple(vector, vector, real, vector) leapfrog(vector q, vector p, real eps, int steps, matrix metric)",
            ],
            doc: LEAPFROG_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, d| {
                    let n = dim_size(d);
                    let v = Ty::Vector(n);
                    let m = Ty::Matrix(n, n);
                    let lead = [v.clone(), v.clone(), Ty::Real, Ty::Int];
                    let with = |metric: &Ty| [&lead[..], std::slice::from_ref(metric)].concat();
                    expect(a, &with(&v), "")
                        .or_else(|_| expect(a, &with(&m), ""))
                        .map_err(|_| {
                            bad_args(
                                "leapfrog(vector q, vector p, real eps, int steps, vector metric) or \
                                 leapfrog(..., matrix metric)",
                                a,
                            )
                        })?;
                    Ok(Ty::Tuple(vec![v.clone(), v.clone(), Ty::Real, v]))
                },
                terminal: false,
            },
        });

        // ---- terminal statements -----------------------------------------
        entries.push(Entry {
            name: "propose",
            signatures: &["void propose(vector[dim] q_new, real log_correction)"],
            doc: PROPOSE_DOC,
            rng: "one uniform (the MH accept draw), always",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, d| {
                    expect(
                        a,
                        &[Ty::Vector(dim_size(d)), Ty::Real],
                        "propose(vector[dim] q_new, real log_correction)",
                    )?;
                    Ok(Ty::Void)
                },
                terminal: true,
            },
        });
        entries.push(Entry {
            name: "move",
            signatures: &["void move(vector[dim] q_new)"],
            doc: MOVE_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, d| {
                    expect(a, &[Ty::Vector(dim_size(d))], "move(vector[dim] q_new)")?;
                    Ok(Ty::Void)
                },
                terminal: true,
            },
        });

        // ---- statistics (E3) ----------------------------------------------
        entries.push(Entry {
            name: "stat",
            signatures: &["void stat(string name, real value)"],
            doc: STAT_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, _| {
                    expect(a, &[Ty::Str, Ty::Real], "stat(\"name\", real value)")?;
                    Ok(Ty::Void)
                },
                terminal: false,
            },
        });

        // ---- debugging (rough edge 56) -----------------------------------
        entries.push(Entry {
            name: "print",
            signatures: &["void print(string|int|real|vector|matrix x)"],
            doc: PRINT_DOC,
            rng: "none",
            needs_chain: false,
            kind: Kind::Function {
                sig: |a, _, _| {
                    if a.is_empty() || a.contains(&Ty::Void) {
                        return Err("print(...) takes one or more values or strings".into());
                    }
                    Ok(Ty::Void)
                },
                terminal: false,
            },
        });

        // ---- random numbers ----------------------------------------------
        entries.push(Entry {
            name: "std_normal_rng",
            signatures: &["real std_normal_rng()", "vector[n] std_normal_rng(int n)"],
            doc: "independent N(0, 1) draws: one real, or a vector of n",
            rng: "one normal draw (rand_distr::StandardNormal) per element, in index order",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, k, _| match a {
                    [] => Ok(Ty::Real),
                    [Ty::Int] => Ok(Ty::Vector(const_size(k[0])?)),
                    _ => Err(bad_args("std_normal_rng() or std_normal_rng(int n)", a)),
                },
                terminal: false,
            },
        });
        entries.push(Entry {
            name: "normal_rng",
            signatures: &[
                "real normal_rng(real mu, real sigma)",
                "vector normal_rng(vector mu, real|vector sigma)",
                "vector normal_rng(real mu, vector sigma)",
            ],
            doc: "mu + sigma * z with z ~ N(0, 1); a vector if mu or sigma is a vector",
            rng: "one normal draw (rand_distr::StandardNormal) per element, in index order",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, _| {
                    if a.len() != 2
                        || !a
                            .iter()
                            .all(|t| t.is_scalar() || matches!(t, Ty::Vector(_)))
                    {
                        return Err(bad_args("normal_rng(real|vector mu, real|vector sigma)", a));
                    }
                    broadcast_type(a)
                },
                terminal: false,
            },
        });
        entries.push(Entry {
            name: "uniform_rng",
            signatures: &[
                "real uniform_rng(real a, real b)",
                "vector uniform_rng(vector a, vector b)",
            ],
            doc: "a + (b - a) * u with u uniform on [0, 1); a vector if a or b is a vector \
                  (a real broadcasts)",
            rng: "one uniform (rng.random::<f64>()) per element, in index order",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, _| {
                    if a.len() != 2
                        || !a
                            .iter()
                            .all(|t| t.is_scalar() || matches!(t, Ty::Vector(_)))
                    {
                        return Err(bad_args("uniform_rng(real|vector a, real|vector b)", a));
                    }
                    broadcast_type(a)
                },
                terminal: false,
            },
        });

        // ---- densities -----------------------------------------------------
        entries.push(Entry {
            name: "normal_lpdf",
            signatures: &["real normal_lpdf(real|vector y | real|vector mu, real|vector sigma)"],
            doc: "sum of normal log densities, with constants",
            rng: "none",
            needs_chain: false,
            kind: Kind::Function {
                sig: |a, _, _| {
                    if a.len() != 3
                        || !a
                            .iter()
                            .all(|t| t.is_scalar() || matches!(t, Ty::Vector(_)))
                    {
                        return Err(bad_args(
                            "normal_lpdf(real|vector y | real|vector mu, real|vector sigma)",
                            a,
                        ));
                    }
                    broadcast_type(a)?;
                    Ok(Ty::Real)
                },
                terminal: false,
            },
        });
        entries.push(Entry {
            name: "std_normal_lpdf",
            signatures: &["real std_normal_lpdf(real|vector y)"],
            doc: "sum of standard normal log densities, with constants",
            rng: "none",
            needs_chain: false,
            kind: Kind::Function {
                sig: |a, _, _| match a {
                    [t] if t.is_scalar() || matches!(t, Ty::Vector(_)) => Ok(Ty::Real),
                    _ => Err(bad_args("std_normal_lpdf(real|vector y)", a)),
                },
                terminal: false,
            },
        });

        // ---- math ------------------------------------------------------------
        entries.push(Entry {
            name: "dot_product",
            signatures: &["real dot_product(vector a, vector b)"],
            doc: "sum of a[i] * b[i]",
            rng: "none",
            needs_chain: false,
            kind: Kind::Function {
                sig: |a, _, _| match a {
                    [Ty::Vector(x), Ty::Vector(y)] if x.agrees(*y) => Ok(Ty::Real),
                    [Ty::Vector(x), Ty::Vector(y)] => {
                        Err(format!("dot_product: sizes {x} and {y} differ"))
                    }
                    _ => Err(bad_args("dot_product(vector a, vector b)", a)),
                },
                terminal: false,
            },
        });
        entries.push(Entry {
            name: "sum",
            signatures: &["real sum(vector v)", "real sum(matrix m)"],
            doc: "sum of the elements",
            rng: "none",
            needs_chain: false,
            kind: Kind::Function {
                sig: |a, _, _| match a {
                    [Ty::Vector(_) | Ty::Matrix(..)] => Ok(Ty::Real),
                    _ => Err(bad_args("sum(vector v) or sum(matrix m)", a)),
                },
                terminal: false,
            },
        });
        entries.push(Entry {
            name: "rep_vector",
            signatures: &["vector[n] rep_vector(real x, int n)"],
            doc: "vector[n] with every element x",
            rng: "none",
            needs_chain: false,
            kind: Kind::Function {
                sig: |a, k, _| match a {
                    [x, Ty::Int] if x.is_scalar() => Ok(Ty::Vector(const_size(k[1])?)),
                    _ => Err(bad_args("rep_vector(real x, int n)", a)),
                },
                terminal: false,
            },
        });
        // Pure functions: no chain, no random numbers. Where Stan has a
        // numerically safe composite (`log1p_exp(x)` for `log(1 + exp(x))`)
        // that is the one offered; docs/sampler/kernel-functions.md lists
        // them all with the formulas the implementations use.
        type Pure = (&'static str, &'static [&'static str], &'static str, SigFn);
        let pure: &[Pure] = &[
            // ---- elementwise, one argument --------------------------------
            ("exp", &["real exp(real x)", "vector exp(vector x)", "matrix exp(matrix x)"],
                "e^x, elementwise for vectors and matrices", unary_math_sig),
            ("log", &["real log(real x)", "vector log(vector x)", "matrix log(matrix x)"],
                "natural logarithm, elementwise for vectors and matrices. NaN for x < 0, -inf at 0", unary_math_sig),
            ("sqrt", &["real sqrt(real x)", "vector sqrt(vector x)", "matrix sqrt(matrix x)"],
                "square root, elementwise for vectors and matrices. NaN for x < 0", unary_math_sig),
            ("square", &["real square(real x)", "vector square(vector x)", "matrix square(matrix x)"],
                "x * x, elementwise for vectors and matrices", unary_math_sig),
            ("abs", &["real abs(real x)", "vector abs(vector x)", "matrix abs(matrix x)"],
                "absolute value, elementwise for vectors and matrices", unary_math_sig),
            ("inv", &["real inv(real x)", "vector inv(vector x)", "matrix inv(matrix x)"],
                "1 / x, elementwise for vectors and matrices", unary_math_sig),
            ("inv_sqrt", &["real inv_sqrt(real x)", "vector inv_sqrt(vector x)", "matrix inv_sqrt(matrix x)"],
                "1 / sqrt(x), elementwise for vectors and matrices", unary_math_sig),
            ("inv_square", &["real inv_square(real x)", "vector inv_square(vector x)", "matrix inv_square(matrix x)"],
                "1 / x^2, elementwise for vectors and matrices", unary_math_sig),
            ("expm1", &["real expm1(real x)", "vector expm1(vector x)", "matrix expm1(matrix x)"],
                "exp(x) - 1, accurate for x near 0, elementwise for vectors and matrices", unary_math_sig),
            ("log1p", &["real log1p(real x)", "vector log1p(vector x)", "matrix log1p(matrix x)"],
                "log(1 + x), accurate for x near 0, elementwise for vectors and matrices. NaN for x < -1", unary_math_sig),
            ("log1m", &["real log1m(real x)", "vector log1m(vector x)", "matrix log1m(matrix x)"],
                "log(1 - x), accurate for x near 0, elementwise for vectors and matrices. NaN for x > 1", unary_math_sig),
            ("log1p_exp", &["real log1p_exp(real x)", "vector log1p_exp(vector x)", "matrix log1p_exp(matrix x)"],
                "log(1 + exp(x)) (softplus) without overflow: x + log1p(exp(-x)) for x > 0, \
                 elementwise for vectors and matrices", unary_math_sig),
            ("log1m_exp", &["real log1m_exp(real x)", "vector log1m_exp(vector x)", "matrix log1m_exp(matrix x)"],
                "log(1 - exp(x)) for x <= 0, accurate at both ends (log(-expm1(x)) near 0, \
                 log1p(-exp(x)) below -log 2), elementwise for vectors and matrices. NaN for x > 0, -inf at 0", unary_math_sig),
            ("inv_logit", &["real inv_logit(real x)", "vector inv_logit(vector x)", "matrix inv_logit(matrix x)"],
                "1 / (1 + exp(-x)) without overflow for large |x|, elementwise for vectors and matrices", unary_math_sig),
            ("logit", &["real logit(real p)", "vector logit(vector p)", "matrix logit(matrix p)"],
                "log(p / (1 - p)), computed as log(p) - log1m(p), elementwise for vectors and matrices. \
                 NaN outside [0, 1]", unary_math_sig),
            ("log_inv_logit", &["real log_inv_logit(real x)", "vector log_inv_logit(vector x)", "matrix log_inv_logit(matrix x)"],
                "log(inv_logit(x)) = -log1p_exp(-x), finite for very negative x, elementwise for vectors and matrices",
                unary_math_sig),
            ("log1m_inv_logit", &["real log1m_inv_logit(real x)", "vector log1m_inv_logit(vector x)", "matrix log1m_inv_logit(matrix x)"],
                "log(1 - inv_logit(x)) = -log1p_exp(x), finite for very positive x, elementwise for vectors and matrices",
                unary_math_sig),
            ("tanh", &["real tanh(real x)", "vector tanh(vector x)", "matrix tanh(matrix x)"],
                "hyperbolic tangent, elementwise for vectors and matrices", unary_math_sig),
            // ---- elementwise, two arguments (a real broadcasts) ------------
            ("fmin", &["real fmin(real x, real y)", "vector fmin(real|vector x, vector y)",
                       "vector fmin(vector x, real y)"],
                "the smaller of x and y, elementwise; a NaN argument is ignored", binary_math_sig),
            ("fmax", &["real fmax(real x, real y)", "vector fmax(real|vector x, vector y)",
                       "vector fmax(vector x, real y)"],
                "the larger of x and y, elementwise; a NaN argument is ignored", binary_math_sig),
            ("log_diff_exp", &["real log_diff_exp(real a, real b)",
                               "vector log_diff_exp(real|vector a, vector b)",
                               "vector log_diff_exp(vector a, real b)"],
                "log(exp(a) - exp(b)) for a >= b, as a + log1m_exp(b - a), elementwise. \
                 -inf when a == b, NaN when b > a", binary_math_sig),
            // ---- reductions --------------------------------------------------
            ("log_sum_exp", &["real log_sum_exp(real a, real b)", "real log_sum_exp(vector x)", "real log_sum_exp(matrix x)"],
                "log(exp(a) + exp(b)), or log(sum(exp(x))), shifted by the maximum so it never \
                 overflows; -inf for an empty vector or all -inf", log_sum_exp_sig),
            ("max", &["real max(real a, real b)", "real max(vector x)", "real max(matrix x)"],
                "the larger of a and b, or the largest element (-inf for an empty vector)", min_max_sig),
            ("min", &["real min(real a, real b)", "real min(vector x)", "real min(matrix x)"],
                "the smaller of a and b, or the smallest element (inf for an empty vector)", min_max_sig),
            ("mean", &["real mean(vector x)", "real mean(matrix x)"],
                "sum(x) / size; NaN for an empty vector", reduce_sig),
            ("dot_self", &["real dot_self(vector x)"],
                "sum of x[i]^2", reduce_sig),
            ("norm2", &["real norm2(vector x)"],
                "Euclidean norm sqrt(dot_self(x)), scaled by max |x[i]| so it neither \
                 overflows nor underflows", reduce_sig),
            ("squared_distance", &["real squared_distance(vector a, vector b)"],
                "sum of (a[i] - b[i])^2", two_vectors_sig),
            // ---- vector to vector --------------------------------------------
            ("softmax", &["vector softmax(vector x)"],
                "exp(x) / sum(exp(x)), shifted by max(x) so it never overflows", vector_map_sig),
            ("log_softmax", &["vector log_softmax(vector x)"],
                "x - log_sum_exp(x), finite where softmax would underflow to 0", vector_map_sig),
            // ---- checks --------------------------------------------------------
            ("is_inf", &["int is_inf(real x)"],
                "1 if x is +inf or -inf, else 0", predicate_sig),
            ("is_nan", &["int is_nan(real x)"],
                "1 if x is NaN, else 0. A rejected or failed density evaluation can give NaN: \
                 test before using it", predicate_sig),
            // ---- matrices ----------------------------------------------------
            // A function cannot change its argument, so the `set_` forms
            // return a new matrix: `m = set_col(m, j, v);`.
            ("rep_matrix", &["matrix[r, c] rep_matrix(real x, int r, int c)"],
                "matrix[r, c] with every element x", rep_matrix_sig),
            ("rows", &["int rows(matrix m)", "int rows(vector v)"],
                "number of rows of m; the size of a vector", rows_sig),
            ("cols", &["int cols(matrix m)", "int cols(vector v)"],
                "number of columns of m; 1 for a vector", cols_sig),
            ("col", &["vector col(matrix m, int j)"],
                "column j of m, as a vector of rows(m) elements", col_sig),
            ("row", &["vector row(matrix m, int i)"],
                "row i of m, as a vector of cols(m) elements (there is no row_vector type)", row_sig),
            ("set_col", &["matrix set_col(matrix m, int j, vector v)"],
                "a copy of m with column j replaced by v, which has rows(m) elements. \
                 Assign it back: `m = set_col(m, j, v);`", set_col_sig),
            ("set_row", &["matrix set_row(matrix m, int i, vector v)"],
                "a copy of m with row i replaced by v, which has cols(m) elements. \
                 Assign it back: `m = set_row(m, i, v);`", set_row_sig),
            // ---- constants ---------------------------------------------------
            ("pi", &["real pi()"], "π", constant_sig),
            ("e", &["real e()"], "Euler's number, exp(1)", constant_sig),
            ("negative_infinity", &["real negative_infinity()"],
                "-inf. As propose()'s log_correction it rejects the proposal", constant_sig),
            ("positive_infinity", &["real positive_infinity()"], "+inf", constant_sig),
        ];
        for &(name, signatures, doc, sig) in pure {
            entries.push(Entry {
                name,
                signatures,
                doc,
                rng: "none",
                needs_chain: false,
                kind: Kind::Function {
                    sig,
                    terminal: false,
                },
            });
        }

        stdlib::push(&mut entries);

        Registry {
            entries,
            population: population_entries(),
            batches: batch_entries(),
        }
    }
}

/// JAX step 9: what a `uses batches` kernel reads instead of the full
/// target.
fn batch_entries() -> Vec<Entry> {
    vec![
        Entry {
            name: "log_density_grad_batch",
            signatures: &["tuple(real, vector[dim]) log_density_grad_batch(vector[dim] x)"],
            doc: LOG_DENSITY_GRAD_BATCH_DOC,
            rng: "none",
            needs_chain: true,
            kind: Kind::Function {
                sig: |a, _, d| {
                    expect(
                        a,
                        &[Ty::Vector(dim_size(d))],
                        "log_density_grad_batch(vector[dim] x)",
                    )?;
                    Ok(Ty::Tuple(vec![Ty::Real, Ty::Vector(dim_size(d))]))
                },
                terminal: false,
            },
        },
        Entry {
            name: "data_size",
            signatures: &["int data_size"],
            doc: DATA_SIZE_DOC,
            rng: "none",
            needs_chain: false,
            kind: Kind::Value { ty: |_| Ty::Int },
        },
        Entry {
            name: "batch_size",
            signatures: &["int batch_size"],
            doc: BATCH_SIZE_DOC,
            rng: "none",
            needs_chain: false,
            kind: Kind::Value { ty: |_| Ty::Int },
        },
    ]
}

const LOG_DENSITY_GRAD_BATCH_DOC: &str = "\
**Batch kernels only** (`kernel name : jax uses batches { ... }`, JAX \
backend). The target's log density at `x` and its gradient, *estimated* on \
this step's batch of the data and scaled to the whole data set: \
`log_prior(x) + (data_size / batch_size) * log_likelihood(x | batch)`, \
plus the log Jacobian. Unbiased for the full log density and gradient.

- **One batch per step**: every call in a step uses the same batch, so two \
points can be compared on it; the next step draws a fresh one: `batch_size` \
observations drawn uniformly *with* replacement (O(batch_size), where \
without replacement would cost a shuffle of all the data every step). With \
`batch_size = data_size` the batch is the whole data and the estimate exact. \
The batch is drawn from the step's own key, apart from the kernel's random \
numbers, which keep their order.
- `lp` and `grad` in such a kernel are the estimates the last step passed \
on (`move(x)` after `log_density_grad_batch(x)` passes them), on that \
step's batch. A chain also starts on a batch: at the first step they are \
the estimates at the starting point, on a batch of its own, and in \
`init { }` every call reads that batch. Nothing evaluates the full data.
- The full-data built-ins (`log_density`, `log_density_grad`, Hessians, \
`leapfrog`) and `propose` are not available in a batch kernel: an accept \
test on noisy densities is not a valid Metropolis-Hastings step.";

const DATA_SIZE_DOC: &str = "\
**Batch kernels only.** N, the number of observations in the target's \
`batch(n) { }` data (the length of their first axis). Fixed for the run.";

const BATCH_SIZE_DOC: &str = "\
**Batch kernels only.** n, the observations in each step's batch: the \
target's `batch(n)`, or `--set batch_size=...`. Fixed for the run.";

/// Extensions C2 (E7): what a `uses population` kernel reads besides its
/// own chain. Every value is read-only and refreshed by the runtime before
/// each step of the population block.
fn population_entries() -> Vec<Entry> {
    let value = |name, signature, doc, ty: fn(Option<usize>) -> Ty| Entry {
        name,
        signatures: signature,
        doc,
        rng: "none",
        needs_chain: true,
        kind: Kind::Value { ty },
    };
    vec![
        value(
            "others",
            &["matrix[dim, n_others] others"],
            OTHERS_DOC,
            |d| Ty::Matrix(dim_size(d), Size::Unknown),
        ),
        value(
            "others_lp",
            &["vector[n_others] others_lp"],
            OTHERS_LP_DOC,
            |_| Ty::Vector(Size::Unknown),
        ),
        value("n_others", &["int n_others"], N_OTHERS_DOC, |_| Ty::Int),
        value(
            "shared_archive",
            &["matrix[dim, n_shared_archive] shared_archive"],
            SHARED_ARCHIVE_DOC,
            |d| Ty::Matrix(dim_size(d), Size::Unknown),
        ),
        value(
            "n_shared_archive",
            &["int n_shared_archive"],
            N_SHARED_ARCHIVE_DOC,
            |_| Ty::Int,
        ),
    ]
}

const OTHERS_DOC: &str = "\
**Population kernels only** (`kernel name uses population { ... }`). The \
current positions of the *other half* of this member's population, for this \
block: one column per member, in member order. **Read-only.**

- The population is split into halves A and B. Members of A update reading \
B's positions, frozen for the update; then B updates reading A's new ones \
(split-half updates, E8). A member never sees its own half.
- Columns are the block's coordinates, like `q`.";

const OTHERS_LP_DOC: &str = "\
**Population kernels only.** The log density (`lp`, the whole model's, \
Jacobian included) of each member in `others`, in the same order. \
**Read-only.**";

const N_OTHERS_DOC: &str = "\
**Population kernels only.** The number of columns of `others`: the size of \
the other half of the population (`floor(size / 2)` or `ceil(size / 2)`).";

const SHARED_ARCHIVE_DOC: &str = "\
**Population kernels only.** The population's shared archive of past \
positions for this block (`population { shared_archive { } }`), one column \
per entry, oldest first. **Read-only**: the runtime owns it.

- Seeded with the members' initial positions (`initial`, default \
10 x dim), grown during warmup by every member's position every `thin`-th \
iteration (default 10), at most `max` entries (oldest dropped first).
- **Frozen after warmup**, so every saved draw comes from one fixed kernel.
- No `shared_archive { }` in the sampler: 0 columns.";

const N_SHARED_ARCHIVE_DOC: &str = "\
**Population kernels only.** The number of columns of `shared_archive`; \
constant after warmup.";

fn dim_size(d: Option<usize>) -> Size {
    d.map_or(Size::Unknown, Size::Known)
}

fn dim_vector(d: Option<usize>) -> Ty {
    Ty::Vector(dim_size(d))
}

fn const_size(k: Option<i64>) -> Result<Size, String> {
    match k {
        Some(n) if n < 0 => Err(format!("size must be non-negative, got {n}")),
        Some(n) => Ok(Size::Known(n as usize)),
        None => Ok(Size::Unknown),
    }
}

fn bad_args(sig: &str, got: &[Ty]) -> String {
    let got: Vec<String> = got.iter().map(|t| t.to_string()).collect();
    format!("expected {sig}, got ({})", got.join(", "))
}

/// Exact argument list, with `int` promoting to `real` and agreeing sizes.
fn expect(got: &[Ty], want: &[Ty], sig: &str) -> Result<(), String> {
    if got.len() == want.len() && want.iter().zip(got).all(|(w, g)| w.accepts(g)) {
        Ok(())
    } else {
        Err(bad_args(sig, got))
    }
}

fn unary_math_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    match a {
        [t] if t.is_scalar() => Ok(Ty::Real),
        [Ty::Vector(n)] => Ok(Ty::Vector(*n)),
        [Ty::Matrix(r, c)] => Ok(Ty::Matrix(*r, *c)),
        _ => Err(bad_args("f(real x), f(vector x) or f(matrix x)", a)),
    }
}

/// Two real-or-vector arguments, elementwise: a real broadcasts.
fn binary_math_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    match a {
        [x, y]
            if [x, y]
                .iter()
                .all(|t| t.is_scalar() || matches!(t, Ty::Vector(_))) =>
        {
            broadcast_type(a)
        }
        _ => Err(bad_args("f(real|vector x, real|vector y)", a)),
    }
}

/// `f(vector x)` -> real.
fn reduce_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(_) | Ty::Matrix(..)] => Ok(Ty::Real),
        _ => Err(bad_args("f(vector x) or f(matrix x)", a)),
    }
}

/// `f(real a, real b)` or `f(vector x)` -> real.
fn pair_or_reduce_sig(a: &[Ty]) -> Result<Ty, String> {
    match a {
        [Ty::Vector(_) | Ty::Matrix(..)] => Ok(Ty::Real),
        [x, y] if x.is_scalar() && y.is_scalar() => Ok(Ty::Real),
        _ => Err(bad_args("f(real a, real b), f(vector x) or f(matrix x)", a)),
    }
}

fn log_sum_exp_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    pair_or_reduce_sig(a)
}

fn min_max_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    pair_or_reduce_sig(a)
}

/// `f(vector a, vector b)` of agreeing sizes -> real.
fn two_vectors_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(x), Ty::Vector(y)] if x.agrees(*y) => Ok(Ty::Real),
        [Ty::Vector(x), Ty::Vector(y)] => Err(format!("vector sizes {x} and {y} differ")),
        _ => Err(bad_args("f(vector a, vector b)", a)),
    }
}

/// `f(vector[n] x)` -> vector[n].
fn vector_map_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(n)] => Ok(Ty::Vector(*n)),
        _ => Err(bad_args("f(vector x)", a)),
    }
}

/// `f(real x)` -> int (0 or 1).
fn predicate_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    match a {
        [t] if t.is_scalar() => Ok(Ty::Int),
        _ => Err(bad_args("f(real x)", a)),
    }
}

fn rep_matrix_sig(a: &[Ty], k: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    match a {
        [x, Ty::Int, Ty::Int] if x.is_scalar() => {
            Ok(Ty::Matrix(const_size(k[1])?, const_size(k[2])?))
        }
        _ => Err(bad_args("rep_matrix(real x, int r, int c)", a)),
    }
}

fn rows_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(..)] | [Ty::Vector(_)] => Ok(Ty::Int),
        _ => Err(bad_args("rows(matrix m) or rows(vector v)", a)),
    }
}

fn cols_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(..)] | [Ty::Vector(_)] => Ok(Ty::Int),
        _ => Err(bad_args("cols(matrix m) or cols(vector v)", a)),
    }
}

/// Which line of a matrix `col`/`row`/`set_col`/`set_row` work on.
#[derive(Clone, Copy)]
enum Axis {
    Row,
    Col,
}

impl Axis {
    fn word(self) -> &'static str {
        match self {
            Axis::Row => "row",
            Axis::Col => "column",
        }
    }

    /// For a `matrix[r, c]`: (elements in one line, number of lines).
    fn sizes(self, r: Size, c: Size) -> (Size, Size) {
        match self {
            Axis::Col => (r, c),
            Axis::Row => (c, r),
        }
    }

    /// An index known when checking must be in range; any other is checked
    /// when the kernel runs.
    fn check_index(self, k: Option<i64>, count: Size) -> Result<(), String> {
        match (k, count) {
            (Some(i), Size::Known(n)) if i < 1 || i as usize > n => {
                Err(format!("{} {i} is out of range 1..{n}", self.word()))
            }
            _ => Ok(()),
        }
    }

    /// `col(matrix[r, c] m, int j)` -> vector[r]; `row` -> vector[c].
    fn get_sig(self, sig: &str, a: &[Ty], k: &[Option<i64>]) -> Result<Ty, String> {
        match a {
            [Ty::Matrix(r, c), Ty::Int] => {
                let (len, count) = self.sizes(*r, *c);
                self.check_index(k[1], count)?;
                Ok(Ty::Vector(len))
            }
            _ => Err(bad_args(sig, a)),
        }
    }

    /// `set_col(matrix[r, c] m, int j, vector[r] v)` -> matrix[r, c].
    fn set_sig(self, sig: &str, a: &[Ty], k: &[Option<i64>]) -> Result<Ty, String> {
        match a {
            [Ty::Matrix(r, c), Ty::Int, Ty::Vector(n)] => {
                let (len, count) = self.sizes(*r, *c);
                self.check_index(k[1], count)?;
                if !len.agrees(*n) {
                    return Err(format!(
                        "a {} of this matrix has {len} elements, the vector has {n}",
                        self.word()
                    ));
                }
                Ok(Ty::Matrix(*r, *c))
            }
            _ => Err(bad_args(sig, a)),
        }
    }
}

fn col_sig(a: &[Ty], k: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    Axis::Col.get_sig("col(matrix m, int j)", a, k)
}

fn row_sig(a: &[Ty], k: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    Axis::Row.get_sig("row(matrix m, int i)", a, k)
}

fn set_col_sig(a: &[Ty], k: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    Axis::Col.set_sig("set_col(matrix m, int j, vector v)", a, k)
}

fn set_row_sig(a: &[Ty], k: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    Axis::Row.set_sig("set_row(matrix m, int i, vector v)", a, k)
}

/// `f()` -> real.
fn constant_sig(a: &[Ty], _: &[Option<i64>], _: Option<usize>) -> Result<Ty, String> {
    match a {
        [] => Ok(Ty::Real),
        _ => Err(bad_args("f()", a)),
    }
}

const Q_DOC: &str = "\
The chain's current position: **read-only**, on the **unconstrained** scale \
(a `<lower=0>` parameter appears as its log, and so on, exactly as Stan's \
unconstraining transforms map it).

- Under a block (`block(a, b) : k` in a `.lapsampler`), `q` holds only that \
block's coordinates; the other parameters stay where they are and are part of \
the density.
- Build the proposal in a new variable (`vector[dim] q_new = q;`) and hand it \
to `propose()` or `move()`.
- Changes only between steps: after an accepted `propose()` or a `move()`.";

const LP_DOC: &str = "\
The log density at `q`: **read-only**, already computed, free to read.

- Stan's convention: up to an additive constant (`propto`), on the \
unconstrained scale with the Jacobian of the constraining transforms included. \
Only differences such as `lp_new - lp` mean anything.
- Under a block, the full model's density, with the other blocks at their \
current values.
- `propose()` reads it for the acceptance ratio, so a kernel rarely needs it \
directly.";

const GRAD_DOC: &str = "\
The gradient of `lp` with respect to `q`: **read-only**, `vector[dim]`.

- **Costs a gradient evaluation**, made only if the kernel mentions `grad` at \
all. A kernel that never reads it runs density-only (counted in the CSV's \
`n_logp__`, not `n_grad__`).
- Under a block, the partial derivatives for that block's coordinates only.
- The gradient at a proposal comes from `log_density_grad(q_new)`.";

const IS_WARMUP_DOC: &str = "\
*Experimental (sampler extensions A4).* 1 during warmup, 0 after it.

- Warmup ends once per chain, at the same point for every kernel of a \
combinator, just before the first saved draw.
- A `state` field marked `@warmup` may only be written while this is 1: \
see `@warmup`.";

const ITERATION_DOC: &str = "\
*Experimental (sampler extensions A4).* How many times this kernel has run \
`step { }`, counting the one running now: 1 on the first step, warmup \
included.

- Under `seq(...)` that is the chain's iteration. Under `repeat(k, n)` it \
grows by n per chain iteration, and under `mix(...)`, which runs one kernel \
per iteration, it counts only the steps this kernel was chosen for.
- 0 in `init { }`.";

const APPEND_DOC: &str = "\
*Experimental (sampler extensions A4).* Adds `x` at the end of the growable \
array `a`, so `size(a)` grows by one and `a[size(a)]` is `x`.

- `a` must be a variable the kernel may write: a local, or a `state` field \
(a `@warmup` one only during warmup).
- `x` must have `a`'s element type, sizes included: an `array[] vector[dim]` \
only takes `vector[dim]` values. An `int` appended to an `array[] real` \
becomes a real, as in any assignment.
- If `a` was declared with a capacity (`array[<= N] T`), appending to a full \
array is a run-time error naming the kernel, the array and the capacity.";

const DIM_DOC: &str = "\
The number of coordinates this kernel updates: the size of `q`, `grad` and \
`metric`.

- The whole model's unconstrained dimension, or the block's under \
`block(...) : k`.
- Fixed for a run, so it can size declarations (`vector[dim] z`) and loops \
(`for (i in 1:dim)`), and it is **allowed in tuning defaults** \
(`rep_vector(1, dim)`).";

const METRIC_DOC: &str = "\
The **inverse metric**: **read-only**. A `vector[dim]` (diagonal: a \
per-coordinate variance), or a `matrix[dim, dim]` (dense: a covariance) when \
the kernel tags a `matrix[dim, dim]` with `@adapt(metric)`.

- The kernel's `@adapt(metric)` tuning value if it tags one (same value under \
either name), else all ones.
- Adapted during warmup to the chain's variance, or its covariance for a \
matrix (see `@adapt(metric)`), then frozen.
- Diagonal: scale a proposal by `sqrt(metric)`, as in \
`eps * sqrt(metric) .* std_normal_rng(dim)`. Dense: by its Cholesky factor, \
`eps * cholesky_decompose(metric) * std_normal_rng(dim)`. `leapfrog()` takes \
either as is. *Experimental (dense).*";

const LOG_DENSITY_DOC: &str = "\
The log density at `x`, same convention as `lp` (`propto`, Jacobian, \
unconstrained, other blocks fixed). Density only: no gradient is computed.

- Evaluations are cached by position, so evaluating the point you then \
`propose()` costs nothing extra.
- Returns `-inf` outside the support, for a Stan `reject()` and for a NaN \
density, rather than failing.";

const LOG_DENSITY_GRAD_DOC: &str = "\
The log density and its gradient at `x`, as a tuple:

```lapis
(real lp_new, vector[dim] g_new) = log_density_grad(q_new);
```

- Same convention as `lp` and `grad`; one gradient evaluation, cached by \
position (a following `propose(q_new, ...)` reuses it).
- For a correction that needs the gradient at the proposal: MALA, Barker.";

const LOG_DENSITY_HESSIAN_DOC: &str = "\
*Experimental (extensions A2).* The log density, its gradient and its \
Hessian (second derivatives, symmetric) at `x`:

```lapis
(real lp_x, vector[dim] g, matrix[dim, dim] H) = log_density_hessian(q);
```

- **For small, strongly curved models**, not a general improvement over \
MALA. A Hessian costs about `2 * dim` gradients by default, and turning it \
into a metric (`eigendecompose_sym`, `cholesky_decompose`) costs O(dim^3).
- Same convention as `lp` and `grad`. Under a block, the block's Hessian \
(the other coordinates held fixed).
- By default it is BridgeStan's finite differences of the autodiff \
gradient: about 1e-11 from the exact Hessian, and it works for every model. \
`--hessian autodiff` rebuilds the model with nested autodiff instead. That \
build fails for models whose functions lack forward-mode support (ODE \
integrators, algebra solvers).
- Counted in the `n_hess__` column. The last two positions' Hessians are \
cached, so evaluating at `q` and at a proposal costs one new Hessian per \
step whether the proposal is accepted or not.
- `H` is the Hessian of the log density, so it is negative definite near a \
mode; a metric is `-H`, regularised (e.g. SoftAbs) where it is not positive \
definite. When `lp_x` is `-inf` the gradient and Hessian are unspecified.";

const HESSIAN_VECTOR_DOC: &str = "\
*Experimental (extensions A2).* The log density at `x` and the Hessian at \
`x` times `v`, without forming the Hessian:

```lapis
(real lp_x, vector[dim] hv) = hessian_vector(q, v);
```

- About two gradients by default (finite differences along `v`); \
`--hessian autodiff` uses nested autodiff.
- Counted in `n_hess__`. Under a block, `v` and the product are the \
block's.";

const LEAPFROG_DOC: &str = "\
`steps` leapfrog (velocity Verlet) steps of Hamiltonian dynamics with the \
inverse metric `metric`, a `vector` (diagonal) or a `matrix` (dense); returns \
`(q, p, lp, grad)` at the end.

Each step: `p += eps/2 * grad`, `q += eps * metric .* p` (dense: \
`q += (eps * metric) * p`), then a new gradient and `p += eps/2 * grad`.

- Draw the momentum to match: `p = std_normal_rng(dim) ./ sqrt(metric)`; \
dense: `p = cholesky_decompose(inverse(metric)) * std_normal_rng(dim)`.
- One gradient evaluation per step (plus one at the start, usually cached).
- Stops early, returning `lp = -inf`, if the density stops being finite; \
`propose()` then rejects.";

const PROPOSE_DOC: &str = "\
Metropolis-Hastings accept/reject of `q_new`. Ends the step.

The chain moves to `q_new` with probability `min(1, exp(log_alpha))`, where

```text
log_alpha = lp(q_new) - lp + log_correction
```

`log_correction` is the log proposal ratio `log g(q | q_new) - log g(q_new | q)`: \
0 for a symmetric proposal (random walk), the reverse minus the forward proposal \
log density otherwise (MALA, Barker). A wrong correction biases the chain without \
any error; `laplace sampler test --sbc` is the check that catches it.

- `lp(q_new)` is evaluated by the runtime, density only. If the step already \
evaluated `q_new` (`log_density`, `log_density_grad`), the cached value is reused \
at no cost.
- `lp(q_new) = -inf` (outside the support) or a NaN `log_alpha` is a rejection. \
`negative_infinity()` as the correction rejects on purpose.
- On rejection the chain stays at `q`, with its `lp` and `grad`.
- `min(1, exp(log_alpha))` is the acceptance statistic that `@adapt(step_size)` \
steers toward `target_accept`.
- Every path through `step { }` ends in exactly one `propose()` or `move()`, \
never inside a loop.";

const PRINT_DOC: &str = "\
Writes its arguments to the terminal (stderr), on one line, for debugging a \
kernel: strings as they are, numbers, vectors and matrices as values. \
`print(\"eps = \", eps, \", q = \", q);`. It runs every time it is reached, \
so inside `step { }` that is once per iteration and chain. On the JAX \
backend it is dropped (no host callbacks), with a warning from the checker.";

const STAT_DOC: &str = "\
*Experimental (sampler extensions A3).* Reports a statistic of this step, \
for `@adapt(step_size, stat = \"name\", target = x, increases = true|false)` \
to adapt toward.

- `name` is a string literal: letters, digits and `_`. Only `step { }` may \
call `stat()`. If a step reports the same name twice, the last value counts.
- `stat(\"accept\", a)` is the acceptance probability of a kernel ending in \
`move()`, which does its own accept/reject. It is what \
`target_accept = ...` adapts toward and what `accept_stat__` shows. A kernel \
that calls `propose()` may not report `\"accept\"`: `propose()` already does.
- Any other name: a statistic `>= 0`, adapted on the scale-free error \
`clamp(ln(stat / target), -1, 1)` (sign from `increases`). Not finite \
counts as \"step much too large\"; negative is a run-time error.
- Warmup stops with an error on a step that does not report the statistic \
its tag names.";

const MOVE_DOC: &str = "\
Moves the chain to `q_new` unconditionally. Ends the step.

No accept/reject happens here, so the step itself must leave the target \
invariant: an exact conditional (Gibbs) draw, or a step that does its own \
accept/reject with `uniform_rng` and moves to the winner.

- The runtime evaluates `lp(q_new)` (free if the step already did) and **stops \
the run** if it is not finite: a `move()` outside the support is an error, not a \
rejection. Use `propose()` when `q_new` can leave the support.
- `move()` reports no acceptance statistic of its own. A kernel ending in \
`move()` that tags `@adapt(step_size, target_accept = ...)` must report one \
with `stat(\"accept\", a)` before the `move()` (a check error otherwise), or \
adapt toward another statistic it reports (`stat = \"name\"`).
- Every path through `step { }` ends in exactly one `propose()` or `move()`, \
never inside a loop.";

/// Real for all-scalar arguments; vector of the common size otherwise.
fn broadcast_type(a: &[Ty]) -> Result<Ty, String> {
    let mut size: Option<Size> = None;
    for t in a {
        if let Ty::Vector(n) = t {
            match size {
                Some(s) if !s.agrees(*n) => return Err(format!("vector sizes {s} and {n} differ")),
                Some(s) => size = Some(s.meet(*n)),
                None => size = Some(*n),
            }
        }
    }
    Ok(size.map_or(Ty::Real, Ty::Vector))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `real|vector y` -> the types it allows (sizes such as `[dim]` are
    /// dropped: the rule is checked without a dimension).
    fn alternatives(param: &str) -> Vec<Ty> {
        let ty = param.rsplit_once(' ').map_or(param, |(t, _)| t);
        // `array[] T a`: an array of each alternative for the element.
        if let Some(elem) = ty.strip_prefix("array[] ") {
            return alternatives(&format!("{elem} _"))
                .into_iter()
                .map(|t| Ty::Array(Box::new(t), None))
                .collect();
        }
        // `int|array[] int`: an alternative may itself be an array.
        if let Some((first, rest)) = ty.split_once("|array[] ") {
            let mut alts = alternatives(&format!("{first} _"));
            alts.extend(alternatives(&format!("array[] {rest} _")));
            return alts;
        }
        ty.split('|')
            .map(|t| match t.split('[').next().unwrap() {
                "int" => Ty::Int,
                "real" => Ty::Real,
                "vector" => Ty::Vector(Size::Unknown),
                "matrix" => Ty::Matrix(Size::Unknown, Size::Unknown),
                "string" => Ty::Str,
                // A generic element type: checked at one instance.
                "T" => Ty::Real,
                other => panic!("unknown type `{other}` in a signature"),
            })
            .collect()
    }

    /// `vector[dim]` -> `vector`, to compare a declared type with a checked
    /// one whatever the sizes.
    fn without_sizes(t: &str) -> String {
        let mut out = String::new();
        let mut depth = 0;
        for c in t.chars() {
            match c {
                '[' => depth += 1,
                ']' => depth -= 1,
                _ if depth == 0 => out.push(c),
                _ => {}
            }
        }
        out
    }

    /// Every argument list the alternatives allow.
    fn combinations(params: &[Vec<Ty>]) -> Vec<Vec<Ty>> {
        params.iter().fold(vec![vec![]], |acc, alts| {
            acc.iter()
                .flat_map(|prefix| {
                    alts.iter().map(move |t| {
                        let mut v = prefix.clone();
                        v.push(t.clone());
                        v
                    })
                })
                .collect()
        })
    }

    /// The signatures shown in the editor are the ones the checker
    /// enforces: each one's argument types are accepted, and give its
    /// return type.
    #[test]
    fn every_signature_agrees_with_the_type_rule() {
        for e in Registry::standard().entries() {
            assert!(!e.signatures.is_empty(), "{} has no signature", e.name);
            for sig in e.signatures {
                match &e.kind {
                    Kind::Value { ty } => {
                        let (decl, name) = sig.rsplit_once(' ').unwrap();
                        assert_eq!(name, e.name, "{sig}");
                        assert_eq!(
                            without_sizes(&ty(None).to_string()),
                            without_sizes(decl),
                            "{sig}"
                        );
                    }
                    Kind::Function { sig: rule, .. } => {
                        // `<return type> <name>(...)`; the return type may
                        // have parentheses of its own (`tuple(...)`).
                        let at = sig
                            .find(&format!(" {}(", e.name))
                            .unwrap_or_else(|| panic!("`{sig}` is not `<type> {}(...)`", e.name));
                        let ret = &sig[..at];
                        let open = at + e.name.len() + 1;
                        let inner = &sig[open + 1..sig.len() - 1];
                        // In `y | mu, sigma` the outcome bar separates like a
                        // comma; `real|vector` (no spaces) is one parameter.
                        let params: Vec<Vec<Ty>> = inner
                            .split(", ")
                            .flat_map(|p| p.split(" | "))
                            .filter(|p| !p.is_empty())
                            .map(alternatives)
                            .collect();
                        for args in combinations(&params) {
                            let consts = vec![None; args.len()];
                            let got = rule(&args, &consts, None)
                                .unwrap_or_else(|m| panic!("{sig} with {args:?}: {m}"));
                            assert_eq!(
                                without_sizes(&got.to_string()),
                                without_sizes(ret),
                                "{sig} with {args:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn rule(name: &str) -> SigFn {
        match Registry::standard().get(name).map(|e| &e.kind) {
            Some(Kind::Function { sig, .. }) => *sig,
            _ => panic!("`{name}` is not a function"),
        }
    }

    /// Matrix functions carry sizes through, and catch a wrong-length
    /// vector or an out-of-range constant index when checking.
    #[test]
    fn matrix_type_rules() {
        let m = Ty::Matrix(Size::Known(3), Size::Known(4));
        let k = |xs: &[Option<i64>]| xs.to_vec();
        assert_eq!(
            rule("col")(&[m.clone(), Ty::Int], &k(&[None, None]), None),
            Ok(Ty::Vector(Size::Known(3)))
        );
        assert_eq!(
            rule("row")(&[m.clone(), Ty::Int], &k(&[None, Some(3)]), None),
            Ok(Ty::Vector(Size::Known(4)))
        );
        assert!(
            rule("col")(&[m.clone(), Ty::Int], &k(&[None, Some(5)]), None)
                .unwrap_err()
                .contains("column 5 is out of range 1..4")
        );
        assert!(rule("row")(&[m.clone(), Ty::Int], &k(&[None, Some(0)]), None).is_err());
        assert!(rule("col")(&[m.clone(), Ty::Real], &k(&[None, None]), None).is_err());
        assert_eq!(
            rule("set_col")(
                &[m.clone(), Ty::Int, Ty::Vector(Size::Known(3))],
                &k(&[None, None, None]),
                None
            ),
            Ok(m.clone())
        );
        assert!(rule("set_col")(
            &[m.clone(), Ty::Int, Ty::Vector(Size::Known(4))],
            &k(&[None, None, None]),
            None
        )
        .unwrap_err()
        .contains("a column of this matrix has 3 elements, the vector has 4"));
        assert_eq!(
            rule("set_row")(
                &[m.clone(), Ty::Int, Ty::Vector(Size::Unknown)],
                &k(&[None, None, None]),
                None
            ),
            Ok(m.clone())
        );
        assert_eq!(
            rule("rep_matrix")(
                &[Ty::Int, Ty::Int, Ty::Int],
                &k(&[Some(0), Some(2), None]),
                None
            ),
            Ok(Ty::Matrix(Size::Known(2), Size::Unknown))
        );
        assert_eq!(
            rule("rows")(std::slice::from_ref(&m), &k(&[None]), None),
            Ok(Ty::Int)
        );
        assert!(rule("cols")(&[Ty::Real], &k(&[None]), None).is_err());
    }
}
