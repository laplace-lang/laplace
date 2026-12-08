"""The `.lapkernel` built-ins, in JAX, with the kernel language's semantics.

Emitted kernels call them as `_b.<name>(...)`, with the same name and
argument order as in the kernel source. What each one means is documented
once, in the compiler's built-in registry (`laplace sampler doc`, the
editor's hover); the Rust natives in laplace-sample are the reference
implementation, and the tests compare against them.

Conventions:

- Indices are 1-based, as in the kernel source.
- Random built-ins take a key first: `std_normal_rng(key, n)`. The emitted
  code splits a fresh key for every call, in evaluation order.
- Functions that read the target take `logdensity_fn` first.
- Sizes (`rows`, `size`, ...) are Python ints: shapes are fixed for a run.

Where the Rust backend stops a run with an error inside a built-in (a
negative `sigma`, an index out of range), JAX cannot raise under `jit`: the
result is NaN, or the index is clamped. Kernels that pass the checker and
run correctly on the Rust backend never reach those cases.

The list `__all__` is the set of built-ins the JAX backend supports. The
compiler keeps the same list (`lapkernel::jax_emit::LOWERED`), and refuses
a kernel that calls anything else; a test keeps the two in step.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import jax.scipy.special as jss
from jax import lax

from .runtime import GrowArray as _GrowArray

HALF_LN_2PI = 0.9189385332046727417803297364056176398613974736377834128171515404

# ---- the target ---------------------------------------------------------------


def log_density(logdensity_fn, x):
    return logdensity_fn(x)


def log_density_grad(logdensity_fn, x):
    lp, g = jax.value_and_grad(logdensity_fn)(x)
    return lp, g


def log_density_hessian(logdensity_fn, x):
    """Exact (autodiff) Hessian. The Rust backend uses finite differences
    by default, so the two agree to a tolerance, not exactly."""
    lp, g = jax.value_and_grad(logdensity_fn)(x)
    return lp, g, jax.hessian(logdensity_fn)(x)


def hessian_vector(logdensity_fn, x, v):
    lp = logdensity_fn(x)
    _, hv = jax.jvp(jax.grad(logdensity_fn), (x,), (v,))
    return lp, hv


def leapfrog(logdensity_fn, q, p, eps, steps, metric):
    """`steps` leapfrog steps; stops early with lp = -inf when the density
    stops being finite (as the Rust native)."""
    return _leapfrog_steps(logdensity_fn, q, p, eps, steps, metric)[0]


def _leapfrog_steps(logdensity_fn, q, p, eps, steps, metric, lp0=None, g0=None):
    """`leapfrog`, and the number of steps it took. `lp0`/`g0`: the target
    at `q`, when the caller already has it."""
    vg = jax.value_and_grad(logdensity_fn)
    lp, g = vg(q) if g0 is None else (lp0, g0)
    dense = jnp.ndim(metric) == 2
    em = eps * metric if dense else None

    def cond(c):
        k, _, _, _, _, stop = c
        return (k < steps) & (~stop)

    def body(c):
        k, q, p, _, g, _ = c
        p = p + 0.5 * eps * g
        q = q + (em @ p if dense else eps * metric * p)
        lp, g = vg(q)
        bad = ~jnp.isfinite(lp)
        lp = jnp.where(bad, -jnp.inf, lp)
        p = jnp.where(bad, p, p + 0.5 * eps * g)
        return k + 1, q, p, lp, g, bad

    init = (jnp.asarray(0, jnp.int64), q, p, lp, g, jnp.asarray(False))
    k, q, p, lp, g, _ = lax.while_loop(cond, body, init)
    return (q, p, lp, g), k


# ---- random numbers -------------------------------------------------------------


def std_normal_rng(key, n=None):
    if n is None:
        return jax.random.normal(key, dtype=jnp.float64)
    return jax.random.normal(key, (n,), dtype=jnp.float64)


def _shape(*xs):
    return jnp.broadcast_shapes(*(jnp.shape(x) for x in xs))


def normal_rng(key, mu, sigma):
    z = jax.random.normal(key, _shape(mu, sigma), dtype=jnp.float64)
    return mu + sigma * z


def uniform_rng(key, a, b):
    u = jax.random.uniform(key, _shape(a, b), dtype=jnp.float64)
    return a + (b - a) * u


def discrete_range_rng(key, lower, upper):
    return jax.random.randint(key, (), lower, upper + 1, dtype=jnp.int64)


# ---- densities -------------------------------------------------------------------


def normal_lpdf(y, mu, sigma):
    z = (y - mu) / sigma
    return jnp.sum(-0.5 * z * z - jnp.log(sigma) - HALF_LN_2PI * jnp.ones_like(z))


def std_normal_lpdf(y):
    return jnp.sum(-0.5 * y * y - HALF_LN_2PI * jnp.ones_like(y))


# ---- elementwise -----------------------------------------------------------------

exp = jnp.exp
log = jnp.log
sqrt = jnp.sqrt
square = jnp.square
abs = jnp.abs  # noqa: A001  (the kernel language's name)
expm1 = jnp.expm1
log1p = jnp.log1p
tanh = jnp.tanh
sin = jnp.sin
cos = jnp.cos
tan = jnp.tan
asin = jnp.arcsin
acos = jnp.arccos
atan = jnp.arctan
sinh = jnp.sinh
cosh = jnp.cosh
asinh = jnp.arcsinh
acosh = jnp.arccosh
atanh = jnp.arctanh
log2 = jnp.log2
log10 = jnp.log10
exp2 = jnp.exp2
cbrt = jnp.cbrt
floor = jnp.floor
ceil = jnp.ceil
trunc = jnp.trunc
erf = jss.erf
erfc = jss.erfc
lgamma = jss.gammaln
digamma = jss.digamma
inv_Phi = jss.ndtri


def inv(x):
    return 1.0 / x


def inv_sqrt(x):
    return 1.0 / jnp.sqrt(x)


def inv_square(x):
    return 1.0 / (x * x)


def log1m(x):
    return jnp.log1p(-x)


def log1p_exp(x):
    return jnp.logaddexp(0.0, x)


def log1m_exp(x):
    return jnp.log(-jnp.expm1(x))


def inv_logit(x):
    return jax.nn.sigmoid(x)


def logit(p):
    return jnp.log(p / (1.0 - p))


def log_inv_logit(x):
    return jax.nn.log_sigmoid(x)


def log1m_inv_logit(x):
    return jax.nn.log_sigmoid(-x)


def round(x):  # noqa: A001
    """Halves away from zero, as Rust's f64::round (numpy rounds to even)."""
    return jnp.sign(x) * jnp.floor(jnp.abs(x) + 0.5)


def Phi(x):
    return jss.ndtr(x)


def Phi_approx(x):
    return jax.nn.sigmoid(0.07056 * x**3 + 1.5976 * x)


def tgamma(x):
    return jss.gamma(x)


def inv_cloglog(x):
    return 1.0 - jnp.exp(-jnp.exp(x))


def is_inf(x):
    return jnp.isinf(x).astype(jnp.int64)


def is_nan(x):
    return jnp.isnan(x).astype(jnp.int64)


# ---- two arguments -----------------------------------------------------------------

fmin = jnp.fmin
fmax = jnp.fmax
atan2 = jnp.arctan2
hypot = jnp.hypot
fmod = jnp.fmod


def pow(x, y):  # noqa: A001
    return jnp.power(jnp.asarray(x, jnp.float64), y)


def fdim(x, y):
    return jnp.maximum(x - y, 0.0)


def lbeta(a, b):
    return jss.gammaln(a) + jss.gammaln(b) - jss.gammaln(a + b)


def lchoose(n, k):
    return jss.gammaln(n + 1.0) - jss.gammaln(k + 1.0) - jss.gammaln(n - k + 1.0)


def log_diff_exp(a, b):
    return a + jnp.log(-jnp.expm1(b - a))


def log_mix(theta, lp1, lp2):
    return jnp.logaddexp(jnp.log(theta) + lp1, jnp.log1p(-theta) + lp2)


def to_int(x):
    return jnp.trunc(x).astype(jnp.int64)


def int_step(x):
    return (jnp.asarray(x) > 0).astype(jnp.int64)


def choose(n, k):
    r = jnp.round(jnp.exp(lchoose(jnp.asarray(n, jnp.float64), k)))
    return jnp.where((k < 0) | (k > n), 0, r).astype(jnp.int64)


# ---- reductions ----------------------------------------------------------------------


def sum(x):  # noqa: A001
    return jnp.sum(x)


def prod(x):
    return jnp.prod(x)


def mean(x):
    return jnp.mean(x)


def variance(x):
    """The sample variance (divides by n - 1), as in Stan."""
    return jnp.var(x, ddof=1)


def sd(x):
    return jnp.std(x, ddof=1)


def max(a, b=None):  # noqa: A001
    return jnp.max(a) if b is None else jnp.maximum(a, b)


def min(a, b=None):  # noqa: A001
    return jnp.min(a) if b is None else jnp.minimum(a, b)


def log_sum_exp(a, b=None):
    if b is None:
        return jax.scipy.special.logsumexp(a)
    return jnp.logaddexp(a, b)


def dot_product(a, b):
    return jnp.dot(a, b)


def dot_self(x):
    return jnp.dot(x, x)


def norm1(x):
    return jnp.sum(jnp.abs(x))


def norm2(x):
    return jnp.sqrt(jnp.dot(x, x))


def squared_distance(a, b):
    d = a - b
    return jnp.dot(d, d)


def distance(a, b):
    return jnp.sqrt(squared_distance(a, b))


def softmax(x):
    return jax.nn.softmax(x)


def log_softmax(x):
    return jax.nn.log_softmax(x)


# ---- constants --------------------------------------------------------------------------


def pi():
    return jnp.asarray(jnp.pi, jnp.float64)


def e():
    return jnp.asarray(jnp.e, jnp.float64)


def negative_infinity():
    return jnp.asarray(-jnp.inf, jnp.float64)


def positive_infinity():
    return jnp.asarray(jnp.inf, jnp.float64)


# ---- building and reading vectors and matrices -------------------------------------------


def rep_vector(x, n):
    return jnp.full((n,), x, dtype=jnp.float64)


def rep_matrix(x, r, c):
    return jnp.full((r, c), x, dtype=jnp.float64)


def zeros_vector(n):
    return jnp.zeros((n,), jnp.float64)


def ones_vector(n):
    return jnp.ones((n,), jnp.float64)


def linspaced_vector(n, lo, hi):
    return jnp.linspace(lo, hi, n, dtype=jnp.float64)


def one_hot_vector(n, k):
    return jnp.zeros((n,), jnp.float64).at[k - 1].set(1.0)


def identity_matrix(n):
    return jnp.eye(n, dtype=jnp.float64)


def rows(x) -> int:
    return jnp.shape(x)[0]


def cols(x) -> int:
    return 1 if jnp.ndim(x) == 1 else jnp.shape(x)[1]


def size(x):
    """A vector's or matrix's size (a Python int, fixed for the run), or a
    growable array's current length (traced: it changes as the run goes)."""
    if isinstance(x, _GrowArray):
        return x.n
    return jnp.size(x)


def num_elements(x) -> int:
    return jnp.size(x)


def col(m, j):
    return m[:, j - 1]


def row(m, i):
    return m[i - 1, :]


def set_col(m, j, v):
    return m.at[:, j - 1].set(v)


def set_row(m, i, v):
    return m.at[i - 1, :].set(v)


def head(v, n):
    return v[:n]


def tail(v, n):
    return v[jnp.shape(v)[0] - n :]


def segment(v, i, n):
    return lax.dynamic_slice(v, (i - 1,), (n,))


def append_row(a, b):
    a, b = jnp.atleast_1d(a), jnp.atleast_1d(b)
    return jnp.concatenate([a, b], axis=0)


def append_col(a, b):
    a = a[:, None] if jnp.ndim(a) == 1 else a
    b = b[:, None] if jnp.ndim(b) == 1 else b
    return jnp.concatenate([a, b], axis=1)


def reverse(v):
    return v[::-1]


def sort_asc(v):
    return jnp.sort(v)


def sort_desc(v):
    return jnp.sort(v)[::-1]


def cumulative_sum(v):
    return jnp.cumsum(v)


def to_vector(x):
    """Column-major for a matrix, as in Stan."""
    return jnp.ravel(jnp.atleast_1d(jnp.asarray(x, jnp.float64)), order="F")


def to_matrix(x, r=None, c=None):
    """Column-major, as in Stan. `to_matrix(v)` is a one-column matrix."""
    x = jnp.asarray(x, jnp.float64)
    if r is None:
        return x[:, None] if jnp.ndim(x) == 1 else x
    return jnp.reshape(jnp.ravel(x, order="F"), (r, c), order="F")


def select(c, a, b):
    return jnp.where(jnp.asarray(c) != 0, a, b)


# ---- linear algebra ------------------------------------------------------------------------


def diag_matrix(v):
    return jnp.diag(v)


def diagonal(m):
    return jnp.diagonal(m)


def trace(m):
    return jnp.trace(m)


def determinant(m):
    return jnp.linalg.det(m)


def log_determinant(m):
    """log |det m|."""
    return jnp.linalg.slogdet(m)[1]


def inverse(m):
    return jnp.linalg.inv(m)


def cholesky_decompose(m):
    return jnp.linalg.cholesky(m)


def eigenvalues_sym(m):
    """Ascending."""
    return jnp.linalg.eigh(m)[0]


def eigenvectors_sym(m):
    return jnp.linalg.eigh(m)[1]


def eigendecompose_sym(m):
    """(eigenvectors, eigenvalues), eigenvalues ascending."""
    w, v = jnp.linalg.eigh(m)
    return v, w


def crossprod(m):
    return m.T @ m


def tcrossprod(m):
    return m @ m.T


def multiply_lower_tri_self_transpose(m):
    lo = jnp.tril(m)
    return lo @ lo.T


def quad_form(a, v):
    return v @ a @ v


def mdivide_left(a, b):
    return jnp.linalg.solve(a, b)


def mdivide_left_tri_low(lo, b):
    return jsl.solve_triangular(jnp.tril(lo), b, lower=True)


def mdivide_left_spd(a, b):
    return jsl.cho_solve(jsl.cho_factor(a, lower=True), b)


__all__ = sorted(
    name
    for name, value in list(globals().items())
    if not name.startswith("_")
    and callable(value)
    and name not in {"annotations", "jax", "jnp", "jsl", "jss", "lax"}
)
