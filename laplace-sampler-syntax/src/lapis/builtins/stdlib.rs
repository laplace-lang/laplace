//! The kernel standard library beyond v1: Stan's names and meanings, for
//! the types a kernel has (`int`, `real`, `vector`, `matrix`). One row per
//! function; the implementations are in laplace-sample
//! (`lapis::natives::stdlib`), keyed by the same names.
//!
//! Conventions, shared by every row (`docs/sampler/kernel-functions.md`):
//! - **Elementwise** functions take a real, a vector or a matrix and return
//!   the same shape; `int` promotes to `real`.
//! - **Random numbers** broadcast like `normal_rng`: a vector argument
//!   gives a vector of draws, a real broadcasts. Stan returns arrays there;
//!   a kernel has none, so it gets a vector.
//! - **Densities** (`_lpdf`, `_lpmf`, `_lcdf`, `_lccdf`) are written
//!   `f(y | ...)`, include their constants, and sum over broadcast
//!   elements. An outcome outside the support gives `-inf`; an invalid
//!   parameter (a scale <= 0, a probability outside [0, 1]) is an error.
//! - Integer-valued rounding (`floor`, `round`, ...) returns a `real`, as in
//!   Stan; `to_int` converts.

use super::{
    bad_args, binary_math_sig, broadcast_type, const_size, reduce_sig, unary_math_sig,
    vector_map_sig, Entry, Kind, SigFn,
};
use crate::lapis::types::{Size, Ty};

/// Name, signatures, documentation, RNG use ("none" for none), type rule.
type Row = (
    &'static str,
    &'static [&'static str],
    &'static str,
    &'static str,
    SigFn,
);

/// `f(real x)`, `f(vector x)`, `f(matrix x)`: same shape out.
macro_rules! elementwise {
    ($name:literal, $doc:expr) => {
        (
            $name,
            &[
                concat!("real ", $name, "(real x)"),
                concat!("vector ", $name, "(vector x)"),
                concat!("matrix ", $name, "(matrix x)"),
            ],
            $doc,
            NONE,
            unary_math_sig as SigFn,
        )
    };
}

/// `f(real x, real y)`; either may be a vector, and a real broadcasts.
macro_rules! elementwise2 {
    ($name:literal, $x:literal, $y:literal, $doc:expr) => {
        (
            $name,
            &[
                concat!("real ", $name, "(real ", $x, ", real ", $y, ")"),
                concat!("vector ", $name, "(real|vector ", $x, ", vector ", $y, ")"),
                concat!("vector ", $name, "(vector ", $x, ", real ", $y, ")"),
            ],
            $doc,
            NONE,
            binary_math_sig as SigFn,
        )
    };
}

const NONE: &str = "none";

pub(super) fn push(entries: &mut Vec<Entry>) {
    let rows: &[Row] = &[
        // ---- trigonometric and hyperbolic ------------------------------------
        elementwise!("sin", "sine (x in radians), elementwise"),
        elementwise!("cos", "cosine (x in radians), elementwise"),
        elementwise!("tan", "tangent (x in radians), elementwise"),
        elementwise!("asin", "arcsine, in [-π/2, π/2], elementwise. NaN outside [-1, 1]"),
        elementwise!("acos", "arccosine, in [0, π], elementwise. NaN outside [-1, 1]"),
        elementwise!("atan", "arctangent, in (-π/2, π/2), elementwise"),
        elementwise!("sinh", "hyperbolic sine, elementwise"),
        elementwise!("cosh", "hyperbolic cosine, elementwise"),
        elementwise!("asinh", "inverse hyperbolic sine, elementwise"),
        elementwise!("acosh", "inverse hyperbolic cosine, elementwise. NaN below 1"),
        elementwise!("atanh", "inverse hyperbolic tangent, elementwise. ±inf at ±1, NaN outside"),
        // ---- powers and logarithms -------------------------------------------
        elementwise!("log2", "base-2 logarithm, elementwise"),
        elementwise!("log10", "base-10 logarithm, elementwise"),
        elementwise!("exp2", "2^x, elementwise"),
        elementwise!("cbrt", "cube root (negative for negative x), elementwise"),
        // ---- rounding (a real result, as in Stan; to_int converts) -----------
        elementwise!("floor", "largest integer <= x, as a real, elementwise"),
        elementwise!("ceil", "smallest integer >= x, as a real, elementwise"),
        elementwise!("round", "nearest integer, halves away from zero, as a real, elementwise"),
        elementwise!("trunc", "x rounded toward zero, as a real, elementwise"),
        // ---- special functions -----------------------------------------------
        elementwise!("erf", "error function, elementwise"),
        elementwise!("erfc", "complementary error function 1 - erf(x), accurate for large x, elementwise"),
        elementwise!("Phi", "standard normal CDF, 0.5 * erfc(-x / √2): exactly 0 only below about -38, elementwise"),
        elementwise!("Phi_approx", "logistic approximation of Phi: inv_logit(0.07056 x³ + 1.5976 x), elementwise"),
        elementwise!("inv_Phi", "standard normal quantile (Acklam's approximation plus one Newton step, \
                     about 1e-15 relative), elementwise. -inf at 0, +inf at 1, NaN outside [0, 1]"),
        elementwise!("lgamma", "log |Γ(x)|, elementwise. +inf at 0 and negative integers"),
        elementwise!("tgamma", "Γ(x), elementwise. Overflows to +inf above about 171.6"),
        elementwise!("digamma", "ψ(x) = d/dx log Γ(x), elementwise. NaN at 0 and negative integers"),
        elementwise!("inv_cloglog", "1 - exp(-exp(x)), computed as -expm1(-exp(x)), elementwise"),
        // ---- two arguments ---------------------------------------------------
        elementwise2!("pow", "x", "y", "x^y, elementwise (the same as the `^` operator on reals)"),
        elementwise2!("atan2", "y", "x", "angle of the point (x, y), in (-π, π], elementwise"),
        elementwise2!("hypot", "x", "y", "sqrt(x² + y²) without overflow, elementwise"),
        elementwise2!("fdim", "x", "y", "positive difference max(x - y, 0), elementwise"),
        elementwise2!("fmod", "x", "y", "remainder of x / y, with the sign of x, elementwise"),
        elementwise2!("lbeta", "a", "b", "log B(a, b) = lgamma(a) + lgamma(b) - lgamma(a + b), elementwise"),
        elementwise2!("lchoose", "n", "k", "log of the binomial coefficient, through lgamma: real n and k allowed, elementwise"),
        ("log_mix", &["real log_mix(real theta, real lp1, real lp2)"],
            "log(theta * exp(lp1) + (1 - theta) * exp(lp2)), without overflow. \
             theta outside [0, 1] is an error", NONE, log_mix_sig),
        // ---- integers and conversions ----------------------------------------
        ("to_int", &["int to_int(real x)"],
            "x truncated toward zero, as an int. An error for NaN, ±inf, or a value \
             outside the 64-bit integer range", NONE, real_to_int_sig),
        ("int_step", &["int int_step(real x)"], "1 if x > 0, else 0 (also 0 for NaN)", NONE, real_to_int_sig),
        ("choose", &["int choose(int n, int k)"],
            "binomial coefficient n over k, exact: 0 if k > n, an error if n or k is \
             negative or the result overflows", NONE, choose_sig),
        ("to_vector", &["vector to_vector(matrix m)", "vector to_vector(vector v)", "vector to_vector(real x)"],
            "the elements of m in column-major order (as Stan); a vector unchanged; a real as a \
             vector of one", NONE, to_vector_sig),
        ("to_matrix", &["matrix[r, c] to_matrix(vector v, int r, int c)", "matrix to_matrix(vector v)",
                        "matrix to_matrix(matrix m, int r, int c)"],
            "v filled into r rows and c columns in column-major order (as Stan); one column if no \
             sizes are given. A matrix is reshaped the same way. r * c must equal the number of elements",
            NONE, to_matrix_sig),
        ("select", &["real select(real c, real a, real b)", "vector select(real c, vector a, vector b)",
                      "matrix select(real c, matrix a, matrix b)",
                      "vector select(vector c, real|vector a, real|vector b)",
                      "matrix select(matrix c, real|matrix a, real|matrix b)"],
            "elementwise if: where c is nonzero (NaN counts as nonzero, as in `if`), a, else b. \
             A real c picks all of a or all of b; a vector or matrix c picks element by element, \
             and a real a or b stands for every element. Both a and b are computed, so a NaN or \
             an infinity in the unpicked one is harmless (`select(l, l ./ tanh(k * l), 1 / k)`)",
            NONE, select_sig),
        ("size", &["int size(vector v)", "int size(matrix m)", "int size(array[] T a)"],
            "number of elements (rows * cols for a matrix); for a growable array, its \
             length", NONE, size_or_length_sig),
        ("num_elements", &["int num_elements(vector v)", "int num_elements(matrix m)"],
            "number of elements (rows * cols for a matrix)", NONE, size_sig),
        // ---- reductions --------------------------------------------------------
        ("prod", &["real prod(vector x)", "real prod(matrix x)"], "product of the elements (1 if empty)", NONE, reduce_sig),
        ("variance", &["real variance(vector x)", "real variance(matrix x)"],
            "sample variance, divided by n - 1 (as Stan). An error for fewer than 2 elements", NONE, reduce_sig),
        ("sd", &["real sd(vector x)", "real sd(matrix x)"],
            "sample standard deviation, sqrt(variance(x)). An error for fewer than 2 elements", NONE, reduce_sig),
        ("norm1", &["real norm1(vector x)"], "sum of |x[i]|", NONE, reduce_sig),
        ("distance", &["real distance(vector a, vector b)"], "Euclidean distance, sqrt(squared_distance(a, b))", NONE, two_vectors_real_sig),
        // ---- building and reshaping vectors --------------------------------------
        ("zeros_vector", &["vector[n] zeros_vector(int n)"], "n zeros", NONE, sized_vector_sig),
        ("ones_vector", &["vector[n] ones_vector(int n)"], "n ones", NONE, sized_vector_sig),
        ("linspaced_vector", &["vector[n] linspaced_vector(int n, real lo, real hi)"],
            "n evenly spaced values from lo to hi, both included (hi alone if n = 1)", NONE, linspaced_sig),
        ("one_hot_vector", &["vector[n] one_hot_vector(int n, int k)"],
            "n zeros with a 1 at position k (1 <= k <= n)", NONE, one_hot_sig),
        ("head", &["vector[n] head(vector v, int n)"], "the first n elements of v", NONE, head_tail_sig),
        ("tail", &["vector[n] tail(vector v, int n)"], "the last n elements of v", NONE, head_tail_sig),
        ("segment", &["vector[n] segment(vector v, int i, int n)"],
            "n elements of v starting at position i", NONE, segment_sig),
        ("append_row", &["vector append_row(real|vector a, vector b)", "vector append_row(vector a, real b)",
                         "matrix append_row(matrix a, matrix b)"],
            "a stacked on top of b: vectors (or a real and a vector) into a longer vector, matrices \
             with the same number of columns into a taller matrix", NONE, append_row_sig),
        ("append_col", &["matrix append_col(matrix|vector a, matrix|vector b)"],
            "b to the right of a, as columns: the two need the same number of rows (a vector is one column)",
            NONE, append_col_sig),
        ("reverse", &["vector reverse(vector v)"], "the elements in reverse order", NONE, vector_map_sig),
        ("sort_asc", &["vector sort_asc(vector v)"], "the elements in ascending order (NaN is an error)", NONE, vector_map_sig),
        ("sort_desc", &["vector sort_desc(vector v)"], "the elements in descending order (NaN is an error)", NONE, vector_map_sig),
        ("cumulative_sum", &["vector cumulative_sum(vector v)"], "running sums: element i is v[1] + ... + v[i]", NONE, vector_map_sig),
        // ---- matrices and linear algebra -----------------------------------------
        ("identity_matrix", &["matrix[n, n] identity_matrix(int n)"], "the n x n identity", NONE, identity_sig),
        ("diag_matrix", &["matrix diag_matrix(vector v)"], "square matrix with v on the diagonal, zeros elsewhere", NONE, diag_matrix_sig),
        ("diagonal", &["vector diagonal(matrix m)"], "the diagonal of m (min(rows, cols) elements)", NONE, diagonal_sig),
        ("trace", &["real trace(matrix m)"], "sum of the diagonal", NONE, matrix_to_real_sig),
        ("determinant", &["real determinant(matrix m)"], "determinant of a square matrix (through LU)", NONE, square_to_real_sig),
        ("log_determinant", &["real log_determinant(matrix m)"],
            "log |det(m)| of a square matrix, without overflow (through LU)", NONE, square_to_real_sig),
        ("inverse", &["matrix inverse(matrix m)"], "inverse of a square matrix. An error if it is singular", NONE, square_sig),
        ("cholesky_decompose", &["matrix cholesky_decompose(matrix m)"],
            "lower-triangular L with L * L' = m. An error unless m is symmetric positive definite", NONE, square_sig),
        ("eigenvalues_sym", &["vector eigenvalues_sym(matrix m)"],
            "eigenvalues of a symmetric matrix, ascending (as Stan)", NONE, eigenvalues_sig),
        ("eigenvectors_sym", &["matrix eigenvectors_sym(matrix m)"],
            "eigenvectors of a symmetric matrix as columns, in the order of eigenvalues_sym; each is \
             signed so that its largest-magnitude component (the first, on a tie) is positive, so the \
             result depends on the matrix alone, not on the backend (with a repeated eigenvalue the \
             vectors are still not unique)", NONE, square_sig),
        ("eigendecompose_sym", &["tuple(matrix, vector) eigendecompose_sym(matrix m)"],
            "eigenvectors (as columns) and eigenvalues (ascending) of a symmetric matrix in one call, \
             as Stan: the same values as eigenvectors_sym (signs included) and eigenvalues_sym", NONE,
            eigendecompose_sig),
        ("crossprod", &["matrix crossprod(matrix m)", "matrix crossprod(matrix A, matrix B)"],
            "m' * m; with two arguments A' * B (a laplace extension: Stan's is unary), without \
             forming the transpose", NONE, crossprod_sig),
        ("tcrossprod", &["matrix tcrossprod(matrix m)", "matrix tcrossprod(matrix A, matrix B)"],
            "m * m'; with two arguments A * B' (a laplace extension: Stan's is unary), without \
             forming the transpose", NONE, tcrossprod2_sig),
        // ---- stacks of matrices (S10) ----------------------------------------
        ("batch_multiply", &["array[] matrix batch_multiply(array[] matrix A, array[] matrix B)",
                             "array[] matrix batch_multiply(array[] matrix A, matrix W)",
                             "array[] matrix batch_multiply(matrix W, array[] matrix B)",
                             "array[] vector batch_multiply(array[] matrix A, array[] vector x)"],
            "a product per array element: A[i] * B[i], A[i] * W, W * B[i] or A[i] * x[i], \
             with W shared by all of them. Two arrays must be equally long. The result is as \
             long as the first array. On JAX this is one batched product (not in Stan, where it \
             is a loop)", NONE, batch_multiply_sig),
        ("batch_crossprod", &["array[] matrix batch_crossprod(array[] matrix A, array[] matrix B)"],
            "A[i]' * B[i] for each element, without forming the transposes. The arrays must be \
             equally long. On JAX this is one batched product (not in Stan, where it is a loop)",
            NONE, batch_crossprod_sig),
        ("batch_transpose", &["array[] matrix batch_transpose(array[] matrix A)"],
            "A[i]' for each element (not in Stan, where it is a loop)", NONE, batch_transpose_sig),
        ("multiply_lower_tri_self_transpose", &["matrix multiply_lower_tri_self_transpose(matrix L)"],
            "L * L', reading only the lower triangle of L (as Stan)", NONE, tcrossprod_sig),
        ("quad_form", &["real quad_form(matrix A, vector v)"], "v' * A * v", NONE, quad_form_sig),
        ("mdivide_left", &["vector mdivide_left(matrix A, vector b)", "matrix mdivide_left(matrix A, matrix B)"],
            "the solution x of A * x = b (through LU). An error if A is singular", NONE, mdivide_sig),
        ("mdivide_left_tri_low", &["vector mdivide_left_tri_low(matrix L, vector b)",
                                   "matrix mdivide_left_tri_low(matrix L, matrix B)"],
            "the solution x of L * x = b for lower-triangular L, by forward substitution (only the \
             lower triangle is read)", NONE, mdivide_sig),
        ("mdivide_left_spd", &["vector mdivide_left_spd(matrix A, vector b)", "matrix mdivide_left_spd(matrix A, matrix B)"],
            "the solution x of A * x = b for symmetric positive-definite A (through Cholesky)", NONE, mdivide_sig),
        // ---- random numbers: continuous, broadcasting ------------------------------
        ("exponential_rng", &["real exponential_rng(real beta)", "vector exponential_rng(vector beta)"],
            "exponential draws with rate beta (mean 1 / beta)", "one rand_distr::Exp1 draw per element, in index order", rng1_sig),
        ("gamma_rng", &["real gamma_rng(real alpha, real beta)", "vector gamma_rng(vector alpha, vector beta)"],
            "gamma draws with shape alpha and rate beta (as Stan: mean alpha / beta)",
            "rand_distr::Gamma per element, in index order: a variable number of normals and uniforms", rng2_sig),
        ("beta_rng", &["real beta_rng(real a, real b)", "vector beta_rng(vector a, vector b)"],
            "beta draws on (0, 1)", "rand_distr::Beta per element, in index order: a variable number of uniforms", rng2_sig),
        ("lognormal_rng", &["real lognormal_rng(real mu, real sigma)", "vector lognormal_rng(vector mu, vector sigma)"],
            "exp(mu + sigma * z) with z ~ N(0, 1)", "one normal draw (rand_distr::StandardNormal) per element, in index order", rng2_sig),
        ("cauchy_rng", &["real cauchy_rng(real mu, real sigma)", "vector cauchy_rng(vector mu, vector sigma)"],
            "Cauchy draws, location mu and scale sigma: mu + sigma * tan(π (u - 1/2))",
            "one uniform per element, in index order", rng2_sig),
        ("double_exponential_rng", &["real double_exponential_rng(real mu, real sigma)",
                                     "vector double_exponential_rng(vector mu, vector sigma)"],
            "Laplace (double exponential) draws, location mu and scale sigma, by inverting the CDF",
            "one uniform per element, in index order", rng2_sig),
        ("student_t_rng", &["real student_t_rng(real nu, real mu, real sigma)",
                            "vector student_t_rng(vector nu, vector mu, vector sigma)"],
            "Student-t draws with nu degrees of freedom: mu + sigma * t",
            "rand_distr::StudentT per element, in index order: a variable number of normals and uniforms", rng3_sig),
        ("chi_square_rng", &["real chi_square_rng(real nu)", "vector chi_square_rng(vector nu)"],
            "chi-square draws with nu degrees of freedom", "rand_distr::Gamma(nu / 2, 2) per element, in index order", rng1_sig),
        // ---- random numbers: discrete (one int) --------------------------------------
        ("bernoulli_rng", &["int bernoulli_rng(real theta)"], "1 with probability theta, else 0", "one uniform", bern_rng_sig),
        ("bernoulli_logit_rng", &["int bernoulli_logit_rng(real alpha)"],
            "1 with probability inv_logit(alpha), else 0", "one uniform", bern_rng_sig),
        ("binomial_rng", &["int binomial_rng(int N, real theta)"], "successes in N trials of probability theta",
            "rand_distr::Binomial: a variable number of uniforms", binomial_rng_sig),
        ("poisson_rng", &["int poisson_rng(real lambda)"], "Poisson draw with mean lambda (lambda < 2^30)",
            "rand_distr::Poisson: a variable number of uniforms", bern_rng_sig),
        ("poisson_log_rng", &["int poisson_log_rng(real alpha)"], "Poisson draw with mean exp(alpha)",
            "rand_distr::Poisson: a variable number of uniforms", bern_rng_sig),
        ("categorical_rng", &["int categorical_rng(vector theta)"],
            "k in 1..size(theta) with probability theta[k]. theta must be non-negative and sum to 1 \
             (within 1e-8)", "one uniform, inverted through the cumulative sum", categorical_rng_sig),
        ("categorical_logit_rng", &["int categorical_logit_rng(vector beta)"],
            "k with probability softmax(beta)[k]: no need to normalize",
            "one uniform, inverted through the cumulative sum", categorical_rng_sig),
        ("discrete_range_rng", &["int discrete_range_rng(int lower, int upper)"],
            "an integer uniform on lower..upper, both included", "one uniform", discrete_range_rng_sig),
        // ---- random numbers: multivariate --------------------------------------------
        ("multi_normal_rng", &["vector multi_normal_rng(vector mu, matrix Sigma)"],
            "a draw from N(mu, Sigma): mu + L * z with L = cholesky_decompose(Sigma)",
            "size(mu) normal draws (rand_distr::StandardNormal), in index order", multi_normal_sig),
        ("multi_normal_cholesky_rng", &["vector multi_normal_cholesky_rng(vector mu, matrix L)"],
            "a draw from N(mu, L * L'): mu + L * z (only the lower triangle of L is read)",
            "size(mu) normal draws (rand_distr::StandardNormal), in index order", multi_normal_sig),
        ("dirichlet_rng", &["vector dirichlet_rng(vector alpha)"],
            "a simplex: independent gamma(alpha[k], 1) draws, normalized",
            "rand_distr::Gamma per element, in index order", vector_map_sig),
        // ---- densities ----------------------------------------------------------------
        ("exponential_lpdf", &["real exponential_lpdf(real|vector y | real|vector beta)"],
            "log beta - beta * y, summed; -inf for y < 0", NONE, dens2_sig),
        ("gamma_lpdf", &["real gamma_lpdf(real|vector y | real|vector alpha, real|vector beta)"],
            "gamma (shape alpha, rate beta) log density, summed; -inf for y < 0", NONE, dens3_sig),
        ("beta_lpdf", &["real beta_lpdf(real|vector y | real|vector a, real|vector b)"],
            "beta log density, summed; -inf outside [0, 1]", NONE, dens3_sig),
        ("lognormal_lpdf", &["real lognormal_lpdf(real|vector y | real|vector mu, real|vector sigma)"],
            "lognormal log density, summed; -inf for y <= 0", NONE, dens3_sig),
        ("cauchy_lpdf", &["real cauchy_lpdf(real|vector y | real|vector mu, real|vector sigma)"],
            "Cauchy log density, summed", NONE, dens3_sig),
        ("double_exponential_lpdf", &["real double_exponential_lpdf(real|vector y | real|vector mu, real|vector sigma)"],
            "Laplace log density -log(2 sigma) - |y - mu| / sigma, summed", NONE, dens3_sig),
        ("student_t_lpdf", &["real student_t_lpdf(real|vector y | real|vector nu, real|vector mu, real|vector sigma)"],
            "Student-t log density, summed", NONE, dens4_sig),
        ("uniform_lpdf", &["real uniform_lpdf(real|vector y | real|vector a, real|vector b)"],
            "-log(b - a) inside [a, b], -inf outside, summed. An error unless a < b", NONE, dens3_sig),
        ("logistic_lpdf", &["real logistic_lpdf(real|vector y | real|vector mu, real|vector sigma)"],
            "logistic log density, summed", NONE, dens3_sig),
        ("multi_normal_lpdf", &["real multi_normal_lpdf(vector y | vector mu, matrix Sigma)"],
            "multivariate normal log density (through Cholesky). An error unless Sigma is symmetric \
             positive definite", NONE, multi_normal_lpdf_sig),
        ("multi_normal_cholesky_lpdf", &["real multi_normal_cholesky_lpdf(vector y | vector mu, matrix L)"],
            "multivariate normal log density with covariance L * L'", NONE, multi_normal_lpdf_sig),
        ("normal_lcdf", &["real normal_lcdf(real|vector y | real|vector mu, real|vector sigma)"],
            "log P(Y <= y) for Y ~ N(mu, sigma), summed: accurate far into the lower tail", NONE, dens3_sig),
        ("normal_lccdf", &["real normal_lccdf(real|vector y | real|vector mu, real|vector sigma)"],
            "log P(Y > y) for Y ~ N(mu, sigma), summed: accurate far into the upper tail", NONE, dens3_sig),
        ("std_normal_lcdf", &["real std_normal_lcdf(real|vector y)"], "log Phi(y), summed", NONE, dens1_sig),
        ("std_normal_lccdf", &["real std_normal_lccdf(real|vector y)"], "log(1 - Phi(y)), summed", NONE, dens1_sig),
        ("bernoulli_lpmf", &["real bernoulli_lpmf(int|array[] int y | real|vector theta)"],
            "log theta for y = 1, log(1 - theta) for y = 0, -inf otherwise; summed", NONE, pmf1_sig),
        ("bernoulli_logit_lpmf", &["real bernoulli_logit_lpmf(int|array[] int y | real|vector alpha)"],
            "bernoulli_lpmf(y | inv_logit(alpha)), without overflow; summed", NONE, pmf1_sig),
        ("poisson_lpmf", &["real poisson_lpmf(int|array[] int n | real|vector lambda)"],
            "n log lambda - lambda - lgamma(n + 1), summed; -inf for n < 0", NONE, pmf1_sig),
        ("poisson_log_lpmf", &["real poisson_log_lpmf(int|array[] int n | real|vector alpha)"],
            "poisson_lpmf(n | exp(alpha)), without overflow; summed", NONE, pmf1_sig),
        ("binomial_lpmf", &["real binomial_lpmf(int|array[] int n | int|array[] int N, real|vector theta)"],
            "binomial log probability, summed; -inf unless 0 <= n <= N", NONE, pmf2_sig),
        ("binomial_logit_lpmf", &["real binomial_logit_lpmf(int|array[] int n | int|array[] int N, real|vector alpha)"],
            "binomial_lpmf(n | N, inv_logit(alpha)), without overflow; summed", NONE, pmf2_sig),
        ("beta_binomial_lpmf", &["real beta_binomial_lpmf(int|array[] int n | int|array[] int N, real|vector a, real|vector b)"],
            "lchoose(N, n) + lbeta(n + a, N - n + b) - lbeta(a, b), summed; -inf unless 0 <= n <= N",
            NONE, pmf3_sig),
        ("neg_binomial_2_lpmf", &["real neg_binomial_2_lpmf(int|array[] int n | real|vector mu, real|vector phi)"],
            "negative binomial with mean mu and precision phi (variance mu + mu² / phi), summed; \
             -inf for n < 0", NONE, pmf1_2_sig),
        ("neg_binomial_2_log_lpmf", &["real neg_binomial_2_log_lpmf(int|array[] int n | real|vector eta, real|vector phi)"],
            "neg_binomial_2_lpmf(n | exp(eta), phi), without overflow; summed", NONE, pmf1_2_sig),
        ("categorical_lpmf", &["real categorical_lpmf(int|array[] int k | vector theta)"],
            "log theta[k], summed; -inf for k outside 1..size(theta)", NONE, categorical_lpmf_sig),
        ("categorical_logit_lpmf", &["real categorical_logit_lpmf(int|array[] int k | vector beta)"],
            "beta[k] - log_sum_exp(beta), summed; -inf for k outside 1..size(beta)", NONE, categorical_lpmf_sig),
        ("ordered_logistic_lpmf", &["real ordered_logistic_lpmf(int|array[] int k | real|vector eta, vector c)"],
            "log(inv_logit(eta - c[k - 1]) - inv_logit(eta - c[k])) for k in 1..size(c) + 1, with \
             c[0] = -inf and c[size(c) + 1] = inf; summed. An error unless the cutpoints c increase",
            NONE, ordered_logistic_sig),
        ("dirichlet_lpdf", &["real dirichlet_lpdf(vector theta | vector alpha)"],
            "Dirichlet log density of a simplex theta. An error unless theta sums to 1", NONE,
            two_vectors_real_sig),
        ("lkj_corr_cholesky_lpdf", &["real lkj_corr_cholesky_lpdf(matrix L | real eta)"],
            "LKJ log density of the correlation matrix L * L', as a density on its Cholesky factor \
             L (a cholesky_factor_corr parameter); reads L's diagonal only. eta = 1 is uniform over \
             correlation matrices", NONE, lkj_corr_cholesky_sig),
        // ---- densities added for targets (JAX step 6) ------------------------------
        ("inv_gamma_lpdf", &["real inv_gamma_lpdf(real|vector y | real|vector alpha, real|vector beta)"],
            "inverse gamma (shape alpha, scale beta) log density, summed; -inf for y <= 0", NONE, dens3_sig),
        ("weibull_lpdf", &["real weibull_lpdf(real|vector y | real|vector alpha, real|vector sigma)"],
            "Weibull (shape alpha, scale sigma) log density, summed; -inf for y < 0", NONE, dens3_sig),
        ("chi_square_lpdf", &["real chi_square_lpdf(real|vector y | real|vector nu)"],
            "chi-square log density, summed; -inf for y < 0", NONE, dens2_sig),
        ("inv_chi_square_lpdf", &["real inv_chi_square_lpdf(real|vector y | real|vector nu)"],
            "inverse chi-square log density, summed; -inf for y <= 0", NONE, dens2_sig),
        ("scaled_inv_chi_square_lpdf", &["real scaled_inv_chi_square_lpdf(real|vector y | real|vector nu, real|vector s)"],
            "scaled inverse chi-square log density, summed; -inf for y <= 0", NONE, dens3_sig),
        ("gumbel_lpdf", &["real gumbel_lpdf(real|vector y | real|vector mu, real|vector beta)"],
            "Gumbel (location mu, scale beta) log density, summed", NONE, dens3_sig),
        ("pareto_lpdf", &["real pareto_lpdf(real|vector y | real|vector y_min, real|vector alpha)"],
            "Pareto log density, summed; -inf for y < y_min", NONE, dens3_sig),
        ("skew_normal_lpdf", &["real skew_normal_lpdf(real|vector y | real|vector xi, real|vector omega, real|vector alpha)"],
            "skew normal (location xi, scale omega, shape alpha) log density, summed; the \
             log Phi term is accurate far into the tail", NONE, dens4_sig),
        // ---- Gaussian-process covariances (JAX step 6) -----------------------------
        ("gp_exp_quad_cov", &["matrix gp_exp_quad_cov(array[] real|vector x, real sigma, real l)",
                              "matrix gp_exp_quad_cov(array[] real x1, array[] real x2, real sigma, real l)",
                              "matrix gp_exp_quad_cov(array[] vector x1, array[] vector x2, real sigma, real l)"],
            "squared exponential covariance sigma² exp(-|xi - xj|² / (2 l²)) between the points \
             (reals or vectors); with two arrays, rows are x1 and columns x2", NONE, gp2_sig),
        ("gp_matern32_cov", &["matrix gp_matern32_cov(array[] real|vector x, real sigma, real l)",
                              "matrix gp_matern32_cov(array[] real x1, array[] real x2, real sigma, real l)",
                              "matrix gp_matern32_cov(array[] vector x1, array[] vector x2, real sigma, real l)"],
            "Matérn 3/2 covariance sigma² (1 + √3 d / l) exp(-√3 d / l), d the Euclidean distance", NONE, gp2_sig),
        ("gp_matern52_cov", &["matrix gp_matern52_cov(array[] real|vector x, real sigma, real l)",
                              "matrix gp_matern52_cov(array[] real x1, array[] real x2, real sigma, real l)",
                              "matrix gp_matern52_cov(array[] vector x1, array[] vector x2, real sigma, real l)"],
            "Matérn 5/2 covariance sigma² (1 + √5 d / l + 5 d² / (3 l²)) exp(-√5 d / l)", NONE, gp2_sig),
        ("gp_exponential_cov", &["matrix gp_exponential_cov(array[] real|vector x, real sigma, real l)",
                                 "matrix gp_exponential_cov(array[] real x1, array[] real x2, real sigma, real l)",
                                 "matrix gp_exponential_cov(array[] vector x1, array[] vector x2, real sigma, real l)"],
            "exponential (Matérn 1/2) covariance sigma² exp(-d / l)", NONE, gp2_sig),
        ("gp_periodic_cov", &["matrix gp_periodic_cov(array[] real|vector x, real sigma, real l, real p)",
                              "matrix gp_periodic_cov(array[] real x1, array[] real x2, real sigma, real l, real p)",
                              "matrix gp_periodic_cov(array[] vector x1, array[] vector x2, real sigma, real l, real p)"],
            "periodic covariance sigma² exp(-2 sin²(π d / p) / l²), period p", NONE, gp3_sig),
        ("gp_dot_prod_cov", &["matrix gp_dot_prod_cov(array[] real|vector x, real sigma)",
                              "matrix gp_dot_prod_cov(array[] real x1, array[] real x2, real sigma)",
                              "matrix gp_dot_prod_cov(array[] vector x1, array[] vector x2, real sigma)"],
            "dot-product covariance sigma² + xi · xj (sigma >= 0)", NONE, gp1_sig),
        // ---- more linear algebra (JAX step 6) ---------------------------------------
        ("add_diag", &["matrix add_diag(matrix m, real|vector d)"],
            "m with d added to its diagonal (a real to every diagonal element)", NONE, add_diag_sig),
        ("diag_pre_multiply", &["matrix diag_pre_multiply(vector v, matrix m)"],
            "diag_matrix(v) * m, without forming the diagonal matrix", NONE, diag_pre_sig),
        ("diag_post_multiply", &["matrix diag_post_multiply(matrix m, vector v)"],
            "m * diag_matrix(v), without forming the diagonal matrix", NONE, diag_post_sig),
        ("quad_form_diag", &["matrix quad_form_diag(matrix m, vector v)"],
            "diag_matrix(v) * m * diag_matrix(v): a correlation matrix to a covariance", NONE, quad_form_diag_sig),
        ("quad_form_sym", &["real quad_form_sym(matrix A, vector v)"],
            "v' * A * v for a symmetric A. An error unless A is symmetric", NONE, quad_form_sig),
        ("trace_quad_form", &["real trace_quad_form(matrix A, matrix B)"],
            "trace(B' * A * B)", NONE, trace_quad_form_sig),
        ("mdivide_right", &["matrix mdivide_right(matrix B, matrix A)"],
            "B * inverse(A), through LU. An error if A is singular", NONE, mdivide_right_sig),
        ("mdivide_right_tri_low", &["matrix mdivide_right_tri_low(matrix B, matrix L)"],
            "B * inverse(L) for lower-triangular L (only the lower triangle is read)", NONE, mdivide_right_sig),
        ("mdivide_right_spd", &["matrix mdivide_right_spd(matrix B, matrix A)"],
            "B * inverse(A) for symmetric positive-definite A (through Cholesky)", NONE, mdivide_right_sig),
        ("log_determinant_spd", &["real log_determinant_spd(matrix A)"],
            "log det(A) of a symmetric positive-definite A, through Cholesky", NONE, square_to_real_sig),
        ("inverse_spd", &["matrix inverse_spd(matrix A)"],
            "inverse of a symmetric positive-definite A, through Cholesky", NONE, square_sig),
        ("chol2inv", &["matrix chol2inv(matrix L)"],
            "inverse(L * L') from its Cholesky factor L (only the lower triangle is read)", NONE, square_sig),
        ("rows_dot_product", &["vector rows_dot_product(matrix a, matrix b)"],
            "element i is the dot product of row i of a and row i of b", NONE, rows_dot_product_sig),
        ("rows_dot_self", &["vector rows_dot_self(matrix m)"],
            "element i is the sum of squares of row i", NONE, rows_dot_self_sig),
        ("symmetrize_from_lower_tri", &["matrix symmetrize_from_lower_tri(matrix m)"],
            "the symmetric matrix with m's lower triangle", NONE, square_sig),
    ];
    for &(name, signatures, doc, rng, sig) in rows {
        entries.push(Entry {
            name,
            signatures,
            doc,
            rng,
            needs_chain: rng != NONE,
            kind: Kind::Function {
                sig,
                terminal: false,
            },
        });
    }
}

// ---- type rules ---------------------------------------------------------------------

type Consts<'a> = &'a [Option<i64>];

fn scalar_or_vector(t: &Ty) -> bool {
    t.is_scalar() || matches!(t, Ty::Vector(_))
}

/// `n` scalar-or-vector arguments of agreeing sizes: their broadcast type.
fn broadcast_n(a: &[Ty], n: usize, sig: &str) -> Result<Ty, String> {
    if a.len() != n || !a.iter().all(scalar_or_vector) {
        return Err(bad_args(sig, a));
    }
    broadcast_type(a)
}

fn add_sizes(a: Size, b: Size) -> Size {
    match (a, b) {
        (Size::Known(x), Size::Known(y)) => Size::Known(x + y),
        _ => Size::Unknown,
    }
}

fn mul_sizes(a: Size, b: Size) -> Size {
    match (a, b) {
        (Size::Known(x), Size::Known(y)) => Size::Known(x * y),
        _ => Size::Unknown,
    }
}

/// The sizes of a square matrix, or an error naming the function's shape.
fn square(r: Size, c: Size) -> Result<Size, String> {
    if r.agrees(c) {
        Ok(r.meet(c))
    } else {
        Err(format!("needs a square matrix, got {r} x {c}"))
    }
}

fn log_mix_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [x, y, z] if x.is_scalar() && y.is_scalar() && z.is_scalar() => Ok(Ty::Real),
        _ => Err(bad_args("log_mix(real theta, real lp1, real lp2)", a)),
    }
}

fn real_to_int_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [t] if t.is_scalar() => Ok(Ty::Int),
        _ => Err(bad_args("f(real x)", a)),
    }
}

fn choose_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Int, Ty::Int] => Ok(Ty::Int),
        _ => Err(bad_args("choose(int n, int k)", a)),
    }
}

fn to_vector_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c)] => Ok(Ty::Vector(mul_sizes(*r, *c))),
        [Ty::Vector(n)] => Ok(Ty::Vector(*n)),
        [t] if t.is_scalar() => Ok(Ty::Vector(Size::Known(1))),
        _ => Err(bad_args(
            "to_vector(matrix m), to_vector(vector v) or to_vector(real x)",
            a,
        )),
    }
}

fn to_matrix_sig(a: &[Ty], k: Consts, _: Option<usize>) -> Result<Ty, String> {
    let count = match a {
        [Ty::Vector(n)] => return Ok(Ty::Matrix(*n, Size::Known(1))),
        [Ty::Vector(n), Ty::Int, Ty::Int] => *n,
        [Ty::Matrix(r, c), Ty::Int, Ty::Int] => mul_sizes(*r, *c),
        _ => {
            return Err(bad_args(
                "to_matrix(vector v), to_matrix(vector v, int r, int c) or to_matrix(matrix m, int r, int c)",
                a,
            ))
        }
    };
    let (r, c) = (const_size(k[1])?, const_size(k[2])?);
    if let (Size::Known(n), Size::Known(r), Size::Known(c)) = (count, r, c) {
        if r * c != n {
            return Err(format!(
                "{r} x {c} is {} elements, the input has {n}",
                r * c
            ));
        }
    }
    Ok(Ty::Matrix(r, c))
}

fn size_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(_) | Ty::Matrix(..)] => Ok(Ty::Int),
        _ => Err(bad_args("f(vector v) or f(matrix m)", a)),
    }
}

fn select_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    let num = |t: &Ty| t.is_scalar();
    match a {
        // A real condition: one of two values of the same shape.
        [c, x, y] if num(c) => match (x, y) {
            (x, y) if num(x) && num(y) => Ok(Ty::Real),
            (Ty::Vector(n), Ty::Vector(m)) if n.agrees(*m) => Ok(Ty::Vector(n.meet(*m))),
            (Ty::Matrix(r, c), Ty::Matrix(s, d)) if r.agrees(*s) && c.agrees(*d) => {
                Ok(Ty::Matrix(r.meet(*s), c.meet(*d)))
            }
            _ => Err(format!(
                "select(c, a, b) with a real c: a and b must have the same shape, got {x} and {y}"
            )),
        },
        // Elementwise: a and b are the condition's shape, or reals.
        [Ty::Vector(n), x, y] => {
            for t in [x, y] {
                match t {
                    t if num(t) => {}
                    Ty::Vector(m) if m.agrees(*n) => {}
                    t => return Err(format!("select(c, a, b) with c a vector[{n}]: a and b must be reals or vectors of its size, got {t}")),
                }
            }
            Ok(Ty::Vector(*n))
        }
        [Ty::Matrix(r, c), x, y] => {
            for t in [x, y] {
                match t {
                    t if num(t) => {}
                    Ty::Matrix(s, d) if s.agrees(*r) && d.agrees(*c) => {}
                    t => return Err(format!("select(c, a, b) with c a matrix[{r}, {c}]: a and b must be reals or matrices of its shape, got {t}")),
                }
            }
            Ok(Ty::Matrix(*r, *c))
        }
        _ => Err(bad_args("select(real|vector|matrix c, a, b)", a)),
    }
}

fn size_or_length_sig(a: &[Ty], k: Consts, d: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Array(..)] => Ok(Ty::Int),
        [Ty::Vector(_) | Ty::Matrix(..)] => size_sig(a, k, d),
        _ => Err(bad_args(
            "size(vector v), size(matrix m) or size(array[] T a)",
            a,
        )),
    }
}

fn two_vectors_real_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(x), Ty::Vector(y)] if x.agrees(*y) => Ok(Ty::Real),
        [Ty::Vector(x), Ty::Vector(y)] => Err(format!("vector sizes {x} and {y} differ")),
        _ => Err(bad_args("f(vector a, vector b)", a)),
    }
}

fn sized_vector_sig(a: &[Ty], k: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Int] => Ok(Ty::Vector(const_size(k[0])?)),
        _ => Err(bad_args("f(int n)", a)),
    }
}

fn linspaced_sig(a: &[Ty], k: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Int, x, y] if x.is_scalar() && y.is_scalar() => Ok(Ty::Vector(const_size(k[0])?)),
        _ => Err(bad_args("linspaced_vector(int n, real lo, real hi)", a)),
    }
}

fn one_hot_sig(a: &[Ty], k: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Int, Ty::Int] => {
            if let (Some(n), Some(i)) = (k[0], k[1]) {
                if i < 1 || i > n {
                    return Err(format!("position {i} is out of range 1..{n}"));
                }
            }
            Ok(Ty::Vector(const_size(k[0])?))
        }
        _ => Err(bad_args("one_hot_vector(int n, int k)", a)),
    }
}

fn head_tail_sig(a: &[Ty], k: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(len), Ty::Int] => {
            let n = const_size(k[1])?;
            if let (Size::Known(n), Size::Known(len)) = (n, *len) {
                if n > len {
                    return Err(format!("{n} elements asked for, the vector has {len}"));
                }
            }
            Ok(Ty::Vector(n))
        }
        _ => Err(bad_args("f(vector v, int n)", a)),
    }
}

fn segment_sig(a: &[Ty], k: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(len), Ty::Int, Ty::Int] => {
            let n = const_size(k[2])?;
            if let (Some(i), Size::Known(n), Size::Known(len)) = (k[1], n, *len) {
                if i < 1 || (i as usize) + n > len + 1 {
                    return Err(format!(
                        "{n} elements from position {i} do not fit in a vector of {len}"
                    ));
                }
            }
            Ok(Ty::Vector(n))
        }
        _ => Err(bad_args("segment(vector v, int i, int n)", a)),
    }
}

fn append_row_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    let len = |t: &Ty| match t {
        Ty::Vector(n) => Some(*n),
        t if t.is_scalar() => Some(Size::Known(1)),
        _ => None,
    };
    match a {
        [Ty::Matrix(r1, c1), Ty::Matrix(r2, c2)] => {
            if !c1.agrees(*c2) {
                return Err(format!("the matrices have {c1} and {c2} columns"));
            }
            Ok(Ty::Matrix(add_sizes(*r1, *r2), c1.meet(*c2)))
        }
        [x, y] if !(x.is_scalar() && y.is_scalar()) => match (len(x), len(y)) {
            (Some(n), Some(m)) => Ok(Ty::Vector(add_sizes(n, m))),
            _ => Err(bad_args(
                "append_row(real|vector a, real|vector b) or append_row(matrix a, matrix b)",
                a,
            )),
        },
        _ => Err(bad_args(
            "append_row(real|vector a, real|vector b) or append_row(matrix a, matrix b)",
            a,
        )),
    }
}

fn append_col_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    let shape = |t: &Ty| match t {
        Ty::Matrix(r, c) => Some((*r, *c)),
        Ty::Vector(n) => Some((*n, Size::Known(1))),
        _ => None,
    };
    match a {
        [x, y] => match (shape(x), shape(y)) {
            (Some((r1, c1)), Some((r2, c2))) => {
                if !r1.agrees(r2) {
                    return Err(format!("the two have {r1} and {r2} rows"));
                }
                Ok(Ty::Matrix(r1.meet(r2), add_sizes(c1, c2)))
            }
            _ => Err(bad_args("append_col(matrix|vector a, matrix|vector b)", a)),
        },
        _ => Err(bad_args("append_col(matrix|vector a, matrix|vector b)", a)),
    }
}

fn identity_sig(a: &[Ty], k: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Int] => {
            let n = const_size(k[0])?;
            Ok(Ty::Matrix(n, n))
        }
        _ => Err(bad_args("identity_matrix(int n)", a)),
    }
}

fn diag_matrix_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(n)] => Ok(Ty::Matrix(*n, *n)),
        _ => Err(bad_args("diag_matrix(vector v)", a)),
    }
}

fn diagonal_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c)] => Ok(Ty::Vector(match (r, c) {
            (Size::Known(r), Size::Known(c)) => Size::Known((*r).min(*c)),
            _ => Size::Unknown,
        })),
        _ => Err(bad_args("diagonal(matrix m)", a)),
    }
}

fn matrix_to_real_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(..)] => Ok(Ty::Real),
        _ => Err(bad_args("f(matrix m)", a)),
    }
}

fn square_to_real_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c)] => square(*r, *c).map(|_| Ty::Real),
        _ => Err(bad_args("f(matrix m)", a)),
    }
}

fn square_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c)] => square(*r, *c).map(|n| Ty::Matrix(n, n)),
        _ => Err(bad_args("f(matrix m)", a)),
    }
}

fn eigenvalues_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c)] => square(*r, *c).map(Ty::Vector),
        _ => Err(bad_args("eigenvalues_sym(matrix m)", a)),
    }
}

fn eigendecompose_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c)] => {
            square(*r, *c).map(|n| Ty::Tuple(vec![Ty::Matrix(n, n), Ty::Vector(n)]))
        }
        _ => Err(bad_args("eigendecompose_sym(matrix m)", a)),
    }
}

fn crossprod_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(_, c)] => Ok(Ty::Matrix(*c, *c)),
        // S9: A' * B.
        [Ty::Matrix(r, c), Ty::Matrix(r2, c2)] => {
            if !r.agrees(*r2) {
                return Err(format!(
                    "crossprod(A, B) is A' * B, so A and B need as many rows: {r} and {r2}"
                ));
            }
            Ok(Ty::Matrix(*c, *c2))
        }
        _ => Err(bad_args(
            "crossprod(matrix m) or crossprod(matrix A, matrix B)",
            a,
        )),
    }
}

/// The element type of an `array[] T`; anything else is itself, shared by
/// every element (S10).
fn element(t: &Ty) -> (&Ty, bool) {
    match t {
        Ty::Array(e, _) => (e, true),
        t => (t, false),
    }
}

fn array_of(t: Ty) -> Ty {
    Ty::Array(Box::new(t), None)
}

/// S10: `A[i] * B[i]`, one side possibly a matrix shared by all. The
/// checker does not know an array's length, so that the two agree is
/// checked when it runs.
fn batch_multiply_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    if let [x, y] = a {
        let ((ex, ax), (ey, ay)) = (element(x), element(y));
        let (out, inner) = match (ex, ey) {
            (Ty::Matrix(r, c), Ty::Matrix(r2, c2)) if ax || ay => (Ty::Matrix(*r, *c2), (*c, *r2)),
            (Ty::Matrix(r, c), Ty::Vector(n)) if ax && ay => (Ty::Vector(*r), (*c, *n)),
            _ => return Err(bad_args(BATCH_MULTIPLY, a)),
        };
        if !inner.0.agrees(inner.1) {
            return Err(format!(
                "each product is {ex} * {ey}, so the left side needs as many columns as the \
                 right has rows: {} and {}",
                inner.0, inner.1
            ));
        }
        return Ok(array_of(out));
    }
    Err(bad_args(BATCH_MULTIPLY, a))
}

const BATCH_MULTIPLY: &str = "batch_multiply(array[] matrix A, array[] matrix B), one of them \
                              possibly a plain matrix, or batch_multiply(array[] matrix A, \
                              array[] vector x)";

/// S10: `A[i]' * B[i]`.
fn batch_crossprod_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    if let [Ty::Array(x, _), Ty::Array(y, _)] = a {
        if let (Ty::Matrix(r, c), Ty::Matrix(r2, c2)) = (x.as_ref(), y.as_ref()) {
            if !r.agrees(*r2) {
                return Err(format!(
                    "each product is A[i]' * B[i], so A's and B's matrices need as many rows: \
                     {r} and {r2}"
                ));
            }
            return Ok(array_of(Ty::Matrix(*c, *c2)));
        }
    }
    Err(bad_args(
        "batch_crossprod(array[] matrix A, array[] matrix B)",
        a,
    ))
}

fn batch_transpose_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    if let [Ty::Array(x, _)] = a {
        if let Ty::Matrix(r, c) = x.as_ref() {
            return Ok(array_of(Ty::Matrix(*c, *r)));
        }
    }
    Err(bad_args("batch_transpose(array[] matrix A)", a))
}

/// S9: `tcrossprod(m)` or `tcrossprod(A, B)` = `A * B'`.
fn tcrossprod2_sig(a: &[Ty], k: Consts, d: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c), Ty::Matrix(r2, c2)] => {
            if !c.agrees(*c2) {
                return Err(format!(
                    "tcrossprod(A, B) is A * B', so A and B need as many columns: {c} and {c2}"
                ));
            }
            Ok(Ty::Matrix(*r, *r2))
        }
        [_] => tcrossprod_sig(a, k, d),
        _ => Err(bad_args(
            "tcrossprod(matrix m) or tcrossprod(matrix A, matrix B)",
            a,
        )),
    }
}

fn tcrossprod_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, _)] => Ok(Ty::Matrix(*r, *r)),
        _ => Err(bad_args("f(matrix m)", a)),
    }
}

fn quad_form_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c), Ty::Vector(n)] => {
            let s = square(*r, *c)?;
            if !s.agrees(*n) {
                return Err(format!("a {s} x {s} matrix with a vector of {n}"));
            }
            Ok(Ty::Real)
        }
        _ => Err(bad_args("quad_form(matrix A, vector v)", a)),
    }
}

fn mdivide_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    let (r, c, b) = match a {
        [Ty::Matrix(r, c), b @ (Ty::Vector(_) | Ty::Matrix(..))] => (*r, *c, b),
        _ => {
            return Err(bad_args(
                "f(matrix A, vector b) or f(matrix A, matrix B)",
                a,
            ))
        }
    };
    let s = square(r, c)?;
    let rows = match b {
        Ty::Vector(n) => *n,
        Ty::Matrix(n, _) => *n,
        _ => unreachable!(),
    };
    if !s.agrees(rows) {
        return Err(format!(
            "a {s} x {s} matrix with a right-hand side of {rows} rows"
        ));
    }
    Ok(b.clone())
}

fn rng1_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    broadcast_n(a, 1, "f(real|vector x)")
}

fn rng2_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    broadcast_n(a, 2, "f(real|vector a, real|vector b)")
}

fn rng3_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    broadcast_n(a, 3, "f(real|vector a, real|vector b, real|vector c)")
}

fn bern_rng_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [t] if t.is_scalar() => Ok(Ty::Int),
        _ => Err(bad_args("f(real x)", a)),
    }
}

fn binomial_rng_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Int, t] if t.is_scalar() => Ok(Ty::Int),
        _ => Err(bad_args("binomial_rng(int N, real theta)", a)),
    }
}

fn categorical_rng_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(_)] => Ok(Ty::Int),
        _ => Err(bad_args("f(vector theta)", a)),
    }
}

fn discrete_range_rng_sig(a: &[Ty], k: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Int, Ty::Int] => {
            if let (Some(lo), Some(hi)) = (k[0], k[1]) {
                if lo > hi {
                    return Err(format!("lower {lo} is above upper {hi}"));
                }
            }
            Ok(Ty::Int)
        }
        _ => Err(bad_args("discrete_range_rng(int lower, int upper)", a)),
    }
}

fn multi_normal_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(n), Ty::Matrix(r, c)] => {
            let s = square(*r, *c)?;
            if !s.agrees(*n) {
                return Err(format!("mu has {n} elements, the matrix is {s} x {s}"));
            }
            Ok(Ty::Vector(n.meet(s)))
        }
        _ => Err(bad_args("f(vector mu, matrix Sigma)", a)),
    }
}

fn multi_normal_lpdf_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(y), mu @ Ty::Vector(_), m @ Ty::Matrix(..)] => {
            let Ty::Vector(n) = multi_normal_sig(&[mu.clone(), m.clone()], &[None, None], None)?
            else {
                unreachable!()
            };
            if !y.agrees(n) {
                return Err(format!("y has {y} elements, mu {n}"));
            }
            Ok(Ty::Real)
        }
        _ => Err(bad_args("f(vector y | vector mu, matrix Sigma)", a)),
    }
}

fn dens1_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    broadcast_n(a, 1, "f(real|vector y)").map(|_| Ty::Real)
}

fn dens2_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    broadcast_n(a, 2, "f(real|vector y | real|vector a)").map(|_| Ty::Real)
}

fn dens3_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    broadcast_n(a, 3, "f(real|vector y | real|vector a, real|vector b)").map(|_| Ty::Real)
}

fn dens4_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    broadcast_n(
        a,
        4,
        "f(real|vector y | real|vector a, real|vector b, real|vector c)",
    )
    .map(|_| Ty::Real)
}

fn int_or_ints(t: &Ty) -> bool {
    matches!(t, Ty::Int) || matches!(t, Ty::Array(e, _) if **e == Ty::Int)
}

/// `ints` outcomes (`int` or `array[] int`), then `reals` real-or-vector
/// parameters of agreeing sizes.
fn pmf_sig(a: &[Ty], ints: usize, reals: usize, sig: &str) -> Result<Ty, String> {
    if a.len() != ints + reals
        || !a[..ints].iter().all(int_or_ints)
        || !a[ints..].iter().all(scalar_or_vector)
    {
        return Err(bad_args(sig, a));
    }
    broadcast_type(&a[ints..]).map(|_| Ty::Real)
}

fn pmf1_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    pmf_sig(a, 1, 1, "f(int|array[] int y | real|vector theta)")
}

fn pmf1_2_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    pmf_sig(
        a,
        1,
        2,
        "f(int|array[] int n | real|vector a, real|vector b)",
    )
}

fn pmf2_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    pmf_sig(
        a,
        2,
        1,
        "f(int|array[] int n | int|array[] int N, real|vector theta)",
    )
}

fn pmf3_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    pmf_sig(
        a,
        2,
        2,
        "f(int|array[] int n | int|array[] int N, real|vector a, real|vector b)",
    )
}

fn categorical_lpmf_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [k, Ty::Vector(_)] if int_or_ints(k) => Ok(Ty::Real),
        _ => Err(bad_args("f(int|array[] int k | vector theta)", a)),
    }
}

/// `array[] real` or `array[] vector`: the points of a GP covariance.
fn points(t: &Ty) -> Option<&Ty> {
    match t {
        Ty::Array(e, _) if matches!(**e, Ty::Real | Ty::Vector(_)) => Some(e),
        _ => None,
    }
}

fn ordered_logistic_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [k, eta, Ty::Vector(_)] if int_or_ints(k) && scalar_or_vector(eta) => Ok(Ty::Real),
        _ => Err(bad_args(
            "f(int|array[] int k | real|vector eta, vector c)",
            a,
        )),
    }
}

fn lkj_corr_cholesky_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c), eta] if eta.is_scalar() => square(*r, *c).map(|_| Ty::Real),
        _ => Err(bad_args("f(matrix L | real eta)", a)),
    }
}

/// One or two arrays of points, then `reals` real hyperparameters.
fn gp_sig(a: &[Ty], reals: usize, sig: &str) -> Result<Ty, String> {
    let n = a.len();
    if n < reals + 1 || n > reals + 2 || !a[n - reals..].iter().all(Ty::is_scalar) {
        return Err(bad_args(sig, a));
    }
    match &a[..n - reals] {
        [x] if points(x).is_some() => {}
        [x1, x2] => match (points(x1), points(x2)) {
            (Some(Ty::Real), Some(Ty::Real)) => {}
            (Some(Ty::Vector(d1)), Some(Ty::Vector(d2))) if d1.agrees(*d2) => {}
            (Some(Ty::Vector(d1)), Some(Ty::Vector(d2))) => {
                return Err(format!("the points have {d1} and {d2} dimensions"))
            }
            _ => return Err(bad_args(sig, a)),
        },
        _ => return Err(bad_args(sig, a)),
    }
    Ok(Ty::Matrix(Size::Unknown, Size::Unknown))
}

fn gp1_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    gp_sig(
        a,
        1,
        "f(array[] real|vector x, real sigma) or f(x1, x2, real sigma)",
    )
}

fn gp2_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    gp_sig(
        a,
        2,
        "f(array[] real|vector x, real sigma, real l) or f(x1, x2, real sigma, real l)",
    )
}

fn gp3_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    gp_sig(
        a,
        3,
        "f(array[] real|vector x, real sigma, real l, real p) or f(x1, x2, real sigma, real l, real p)",
    )
}

fn add_diag_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c), d] if d.is_scalar() => Ok(Ty::Matrix(*r, *c)),
        [Ty::Matrix(r, c), Ty::Vector(n)] => {
            let s = square(*r, *c)?;
            if !s.agrees(*n) {
                return Err(format!("a {s} x {s} matrix with a diagonal of {n}"));
            }
            Ok(Ty::Matrix(s, s))
        }
        _ => Err(bad_args("add_diag(matrix m, real|vector d)", a)),
    }
}

fn diag_pre_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Vector(n), Ty::Matrix(r, c)] => {
            if !n.agrees(*r) {
                return Err(format!("a vector of {n} with a matrix of {r} rows"));
            }
            Ok(Ty::Matrix(r.meet(*n), *c))
        }
        _ => Err(bad_args("diag_pre_multiply(vector v, matrix m)", a)),
    }
}

fn diag_post_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c), Ty::Vector(n)] => {
            if !n.agrees(*c) {
                return Err(format!("a matrix of {c} columns with a vector of {n}"));
            }
            Ok(Ty::Matrix(*r, c.meet(*n)))
        }
        _ => Err(bad_args("diag_post_multiply(matrix m, vector v)", a)),
    }
}

fn quad_form_diag_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c), Ty::Vector(n)] => {
            let s = square(*r, *c)?;
            if !s.agrees(*n) {
                return Err(format!("a {s} x {s} matrix with a vector of {n}"));
            }
            Ok(Ty::Matrix(s.meet(*n), s.meet(*n)))
        }
        _ => Err(bad_args("quad_form_diag(matrix m, vector v)", a)),
    }
}

fn trace_quad_form_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, c), Ty::Matrix(n, _)] => {
            let s = square(*r, *c)?;
            if !s.agrees(*n) {
                return Err(format!("a {s} x {s} matrix with one of {n} rows"));
            }
            Ok(Ty::Real)
        }
        _ => Err(bad_args("trace_quad_form(matrix A, matrix B)", a)),
    }
}

fn mdivide_right_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(br, bc), Ty::Matrix(r, c)] => {
            let s = square(*r, *c)?;
            if !s.agrees(*bc) {
                return Err(format!(
                    "a left-hand side of {bc} columns with a {s} x {s} matrix"
                ));
            }
            Ok(Ty::Matrix(*br, s.meet(*bc)))
        }
        _ => Err(bad_args("f(matrix B, matrix A)", a)),
    }
}

fn rows_dot_product_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r1, c1), Ty::Matrix(r2, c2)] => {
            if !r1.agrees(*r2) || !c1.agrees(*c2) {
                return Err(format!("the matrices are {r1} x {c1} and {r2} x {c2}"));
            }
            Ok(Ty::Vector(r1.meet(*r2)))
        }
        _ => Err(bad_args("rows_dot_product(matrix a, matrix b)", a)),
    }
}

fn rows_dot_self_sig(a: &[Ty], _: Consts, _: Option<usize>) -> Result<Ty, String> {
    match a {
        [Ty::Matrix(r, _)] => Ok(Ty::Vector(*r)),
        _ => Err(bad_args("rows_dot_self(matrix m)", a)),
    }
}
