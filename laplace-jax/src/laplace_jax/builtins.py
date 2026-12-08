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

    init = (jnp.asarray(0, int), q, p, lp, g, jnp.asarray(False))
    k, q, p, lp, g, _ = lax.while_loop(cond, body, init)
    return (q, p, lp, g), k


# ---- random numbers -------------------------------------------------------------


def std_normal_rng(key, n=None):
    if n is None:
        return jax.random.normal(key, dtype=float)
    return jax.random.normal(key, (n,), dtype=float)


def _shape(*xs):
    return jnp.broadcast_shapes(*(jnp.shape(x) for x in xs))


def normal_rng(key, mu, sigma):
    z = jax.random.normal(key, _shape(mu, sigma), dtype=float)
    return mu + sigma * z


def uniform_rng(key, a, b):
    u = jax.random.uniform(key, _shape(a, b), dtype=float)
    return a + (b - a) * u


def discrete_range_rng(key, lower, upper):
    return jax.random.randint(key, (), lower, upper + 1, dtype=int)


# ---- random numbers: the rest of the standard library -----------------------------
#
# Draw order. The emitter splits a fresh key for every call (`key, k =
# _rt.split(key)`), so a call's draws never depend on another call's. Within
# a call, the draws are listed in each docstring ("JAX draws: ..."); they
# are JAX's own generators, so values never equal the CPU backend's draw
# for draw, only in distribution (conformance tests compare distributions,
# or inject the uniforms / normals the docstring names). An invalid
# argument, an error on the CPU backend, gives NaN here (a clamped argument
# for the int results), as the JAX backend's known differences say.


def _nan_unless(ok, x):
    return jnp.where(ok, x, jnp.nan)


def _bcast(*xs):
    shape = _shape(*xs)
    return shape, [jnp.broadcast_to(jnp.asarray(x, float), shape) for x in xs]


def exponential_rng(key, beta):
    """Rate beta. JAX draws: one standard exponential per element."""
    shape, (beta,) = _bcast(beta)
    e = jax.random.exponential(key, shape, dtype=float)
    return _nan_unless(beta > 0, e / beta)


def gamma_rng(key, alpha, beta):
    """Shape alpha, rate beta. JAX draws: `jax.random.gamma`, one call over
    the broadcast shape (rejection sampling: a variable number of normals
    and uniforms per element)."""
    shape, (alpha, beta) = _bcast(alpha, beta)
    ok = (alpha > 0) & (beta > 0)
    g = jax.random.gamma(key, jnp.where(ok, alpha, 1.0), shape, dtype=float)
    return _nan_unless(ok, g / beta)


def beta_rng(key, a, b):
    """JAX draws: `jax.random.beta`, one call over the broadcast shape."""
    shape, (a, b) = _bcast(a, b)
    ok = (a > 0) & (b > 0)
    x = jax.random.beta(key, jnp.where(ok, a, 1.0), jnp.where(ok, b, 1.0), shape, dtype=float)
    return _nan_unless(ok, x)


def lognormal_rng(key, mu, sigma):
    """exp(mu + sigma z). JAX draws: one standard normal per element."""
    shape, (mu, sigma) = _bcast(mu, sigma)
    z = jax.random.normal(key, shape, dtype=float)
    return _nan_unless(sigma > 0, jnp.exp(mu + sigma * z))


def cauchy_rng(key, mu, sigma):
    """mu + sigma tan(pi (u - 1/2)). JAX draws: one uniform per element."""
    shape, (mu, sigma) = _bcast(mu, sigma)
    u = jax.random.uniform(key, shape, dtype=float)
    return _nan_unless(sigma > 0, mu + sigma * jnp.tan(jnp.pi * (u - 0.5)))


def double_exponential_rng(key, mu, sigma):
    """By inverting the CDF, w = u - 1/2: mu - sigma sign(w) log(1 - 2|w|).
    JAX draws: one uniform per element."""
    shape, (mu, sigma) = _bcast(mu, sigma)
    w = jax.random.uniform(key, shape, dtype=float) - 0.5
    return _nan_unless(sigma > 0, mu - sigma * jnp.sign(w) * jnp.log1p(-2.0 * jnp.abs(w)))


def student_t_rng(key, nu, mu, sigma):
    """mu + sigma t. JAX draws: `jax.random.t`, one call over the broadcast
    shape (a normal and a gamma per element)."""
    shape, (nu, mu, sigma) = _bcast(nu, mu, sigma)
    ok = (nu > 0) & (sigma > 0)
    t = jax.random.t(key, jnp.where(ok, nu, 1.0), shape, dtype=float)
    return _nan_unless(ok, mu + sigma * t)


def chi_square_rng(key, nu):
    """Gamma(nu / 2, rate 1 / 2). JAX draws: as `gamma_rng`."""
    shape, (nu,) = _bcast(nu)
    ok = nu > 0
    g = jax.random.gamma(key, jnp.where(ok, nu / 2.0, 1.0), shape, dtype=float)
    return _nan_unless(ok, 2.0 * g)


def bernoulli_rng(key, theta):
    """1 if u < theta. JAX draws: one uniform."""
    u = jax.random.uniform(key, dtype=float)
    return (u < jnp.clip(theta, 0.0, 1.0)).astype(int)


def bernoulli_logit_rng(key, alpha):
    """1 if u < inv_logit(alpha). JAX draws: one uniform."""
    u = jax.random.uniform(key, dtype=float)
    return (u < jax.nn.sigmoid(alpha)).astype(int)


def binomial_rng(key, n, theta):
    """JAX draws: `jax.random.binomial` (a variable number)."""
    n = jnp.maximum(jnp.asarray(n, float), 0.0)
    x = jax.random.binomial(key, n, jnp.clip(theta, 0.0, 1.0), dtype=float)
    return jnp.round(x).astype(int)


def poisson_rng(key, lam):
    """Mean lambda (below 2^30). JAX draws: `jax.random.poisson` (a
    variable number)."""
    lam = jnp.clip(jnp.asarray(lam, float), 0.0, 2.0**30 - 1)
    return jax.random.poisson(key, lam, dtype=int)


def poisson_log_rng(key, alpha):
    """Mean exp(alpha). JAX draws: as `poisson_rng`."""
    return poisson_rng(key, jnp.exp(alpha))


def _pick(w, u):
    """The 1-based category u falls in through the cumulative sum of w; if
    rounding leaves the total just under u, the last category with any
    weight (Rust's `pick`)."""
    hit = u < jnp.cumsum(w)
    n = w.shape[0]
    last = n - jnp.argmax((w > 0)[::-1]) if n else 0
    last = jnp.where(jnp.any(w > 0), last, n)
    return jnp.where(jnp.any(hit), jnp.argmax(hit) + 1, last).astype(int)


def categorical_rng(key, theta):
    """k with probability theta[k]. JAX draws: one uniform."""
    return _pick(theta, jax.random.uniform(key, dtype=float))


def categorical_logit_rng(key, beta):
    """k with probability softmax(beta)[k]. JAX draws: one uniform."""
    return _pick(jax.nn.softmax(beta), jax.random.uniform(key, dtype=float))


def multi_normal_rng(key, mu, sigma):
    """mu + L z, L = cholesky_decompose(Sigma). JAX draws: size(mu)
    standard normals, in index order."""
    z = jax.random.normal(key, mu.shape, dtype=float)
    return mu + jnp.linalg.cholesky(sigma) @ z


def multi_normal_cholesky_rng(key, mu, l):
    """mu + L z, reading only the lower triangle of L. JAX draws: as
    `multi_normal_rng`."""
    z = jax.random.normal(key, mu.shape, dtype=float)
    return mu + jnp.tril(l) @ z


def dirichlet_rng(key, alpha):
    """Independent gamma(alpha[k], 1) draws, normalized. JAX draws: as
    `gamma_rng` over alpha."""
    ok = jnp.all(alpha > 0)
    g = jax.random.gamma(key, jnp.where(alpha > 0, alpha, 1.0), alpha.shape, dtype=float)
    return _nan_unless(ok, g / jnp.sum(g))


# ---- densities -------------------------------------------------------------------


def normal_lpdf(y, mu, sigma):
    z = (y - mu) / sigma
    return jnp.sum(-0.5 * z * z - jnp.log(sigma) - HALF_LN_2PI * jnp.ones_like(z))


def std_normal_lpdf(y):
    return jnp.sum(-0.5 * y * y - HALF_LN_2PI * jnp.ones_like(y))


# The rest follow the CPU backend's definitions (Stan's, with constants),
# summed over broadcast elements; -inf outside the support, NaN for an
# invalid parameter (an error on the CPU backend).

_LN_PI = 1.1447298858494001741434273513530587116472948129153115715136230714
_LN_2 = 0.6931471805599453094172321214581765680755001343602552541206800094


def _xlogy(c, y):
    """c log y, with 0 log 0 = 0 (and its gradient kept finite)."""
    safe = jnp.where(c == 0, 1.0, y)
    return jnp.where((c == 0) & ~jnp.isnan(y), 0.0, c * jnp.log(safe))


def _xlog1my(c, y):
    """c log(1 - y), with 0 log 0 = 0."""
    safe = jnp.where(c == 0, 0.0, y)
    return jnp.where((c == 0) & ~jnp.isnan(y), 0.0, c * jnp.log1p(-safe))


def _sum_where(ok, inside, x):
    """Sum of `x` where the parameters are valid (`ok`) and the outcome is
    inside the support (`inside`): -inf if any outcome is outside, NaN if
    any parameter is invalid."""
    x = jnp.where(inside, x, -jnp.inf)
    return jnp.where(jnp.all(ok), jnp.sum(x), jnp.nan)


def exponential_lpdf(y, beta):
    shape, (y, beta) = _bcast(y, beta)
    ok = beta > 0
    return _sum_where(ok, y >= 0, jnp.log(jnp.where(ok, beta, 1.0)) - beta * y)


def gamma_lpdf(y, alpha, beta):
    shape, (y, alpha, beta) = _bcast(y, alpha, beta)
    ok = (alpha > 0) & (beta > 0)
    a, b = jnp.where(ok, alpha, 1.0), jnp.where(ok, beta, 1.0)
    inside = y >= 0
    yy = jnp.where(inside, y, 1.0)
    return _sum_where(ok, inside, a * jnp.log(b) - jss.gammaln(a) + _xlogy(a - 1.0, yy) - b * yy)


def beta_lpdf(y, a, b):
    shape, (y, a, b) = _bcast(y, a, b)
    ok = (a > 0) & (b > 0)
    a, b = jnp.where(ok, a, 1.0), jnp.where(ok, b, 1.0)
    inside = (y >= 0) & (y <= 1)
    yy = jnp.where(inside, y, 0.5)
    return _sum_where(ok, inside, _xlogy(a - 1.0, yy) + _xlog1my(b - 1.0, yy) - lbeta(a, b))


def lognormal_lpdf(y, mu, sigma):
    shape, (y, mu, sigma) = _bcast(y, mu, sigma)
    ok = sigma > 0
    s = jnp.where(ok, sigma, 1.0)
    inside = y > 0
    ly = jnp.log(jnp.where(inside, y, 1.0))
    z = (ly - mu) / s
    return _sum_where(ok, inside, -ly - jnp.log(s) - HALF_LN_2PI - 0.5 * z * z)


def cauchy_lpdf(y, mu, sigma):
    shape, (y, mu, sigma) = _bcast(y, mu, sigma)
    ok = sigma > 0
    s = jnp.where(ok, sigma, 1.0)
    z = (y - mu) / s
    return _sum_where(ok, True, -_LN_PI - jnp.log(s) - jnp.log1p(z * z))


def double_exponential_lpdf(y, mu, sigma):
    shape, (y, mu, sigma) = _bcast(y, mu, sigma)
    ok = sigma > 0
    s = jnp.where(ok, sigma, 1.0)
    return _sum_where(ok, True, -_LN_2 - jnp.log(s) - jnp.abs(y - mu) / s)


def student_t_lpdf(y, nu, mu, sigma):
    shape, (y, nu, mu, sigma) = _bcast(y, nu, mu, sigma)
    ok = (nu > 0) & (sigma > 0)
    n, s = jnp.where(ok, nu, 1.0), jnp.where(ok, sigma, 1.0)
    z = (y - mu) / s
    return _sum_where(
        ok, True,
        jss.gammaln((n + 1.0) / 2.0) - jss.gammaln(n / 2.0) - 0.5 * jnp.log(n * jnp.pi)
        - jnp.log(s) - (n + 1.0) / 2.0 * jnp.log1p(z * z / n),
    )


def uniform_lpdf(y, a, b):
    shape, (y, a, b) = _bcast(y, a, b)
    ok = jnp.isfinite(a) & jnp.isfinite(b) & (a < b)
    width = jnp.where(ok, b - a, 1.0)
    return _sum_where(ok, (y >= a) & (y <= b), -jnp.log(width))


def logistic_lpdf(y, mu, sigma):
    shape, (y, mu, sigma) = _bcast(y, mu, sigma)
    ok = sigma > 0
    s = jnp.where(ok, sigma, 1.0)
    z = (y - mu) / s
    return _sum_where(ok, True, -z - jnp.log(s) - 2.0 * log1p_exp(-z))


def _mvn_cholesky_lpdf(y, mu, l):
    d = jnp.diagonal(l)
    ok = jnp.all(d > 0)
    r = jsl.solve_triangular(l, y - mu, lower=True)
    lp = -y.shape[0] * HALF_LN_2PI - jnp.sum(jnp.log(jnp.where(d > 0, d, 1.0))) - 0.5 * r @ r
    return _nan_unless(ok, lp)


def multi_normal_lpdf(y, mu, sigma):
    """Through Cholesky; NaN unless Sigma is symmetric positive definite
    (JAX's Cholesky gives NaN there)."""
    return _mvn_cholesky_lpdf(y, mu, jnp.linalg.cholesky(sigma))


def multi_normal_cholesky_lpdf(y, mu, l):
    return _mvn_cholesky_lpdf(y, mu, jnp.tril(l))


def _log_phi(z):
    """log Phi(z), as the CPU backend: log1p of the upper tail above 0,
    erfc in the middle, the asymptotic series below -37.5."""
    zp = jnp.where(z > 0, z, 0.0)
    upper = jnp.log1p(-0.5 * jss.erfc(zp / jnp.sqrt(2.0)))
    zm = jnp.where((z <= 0) & (z > -37.5), z, -1.0)
    middle = jnp.log(0.5 * jss.erfc(-zm / jnp.sqrt(2.0)))
    zt = jnp.where(z <= -37.5, z, -40.0)
    zt = jnp.where(jnp.isinf(zt), -40.0, zt)
    w = 1.0 / (zt * zt)
    tail = -0.5 * zt * zt - HALF_LN_2PI - jnp.log(-zt) + jnp.log1p(-w + 3.0 * w * w - 15.0 * w ** 3)
    out = jnp.where(z > 0, upper, jnp.where(z > -37.5, middle, tail))
    out = jnp.where(z == -jnp.inf, -jnp.inf, out)
    return jnp.where(jnp.isnan(z), jnp.nan, out)


def normal_lcdf(y, mu, sigma):
    shape, (y, mu, sigma) = _bcast(y, mu, sigma)
    ok = sigma > 0
    return _sum_where(ok, True, _log_phi((y - mu) / jnp.where(ok, sigma, 1.0)))


def normal_lccdf(y, mu, sigma):
    shape, (y, mu, sigma) = _bcast(y, mu, sigma)
    ok = sigma > 0
    return _sum_where(ok, True, _log_phi(-(y - mu) / jnp.where(ok, sigma, 1.0)))


def std_normal_lcdf(y):
    return jnp.sum(_log_phi(jnp.asarray(y, float)))


def std_normal_lccdf(y):
    return jnp.sum(_log_phi(-jnp.asarray(y, float)))


def bernoulli_lpmf(y, theta):
    ok = (theta >= 0) & (theta <= 1)
    t = jnp.where(ok, theta, 0.5)
    lp = jnp.where(y == 1, jnp.log(t), jnp.where(y == 0, jnp.log1p(-t), -jnp.inf))
    return _nan_unless(ok, _real(lp))


def bernoulli_logit_lpmf(y, alpha):
    return _real(jnp.where(y == 1, -log1p_exp(-alpha),
                           jnp.where(y == 0, -log1p_exp(alpha), -jnp.inf)))


def poisson_lpmf(n, lam):
    ok = lam >= 0  # NaN fails too
    lam = jnp.where(ok, lam, 1.0)
    nf = jnp.asarray(n, float)
    lp = _xlogy(nf, lam) - lam - jss.gammaln(jnp.maximum(nf, 0.0) + 1.0)
    return _nan_unless(ok, jnp.where(n < 0, -jnp.inf, lp))


def poisson_log_lpmf(n, alpha):
    nf = jnp.asarray(n, float)
    a = jnp.where(alpha == -jnp.inf, 0.0, alpha)
    lp = nf * a - jnp.exp(a) - jss.gammaln(jnp.maximum(nf, 0.0) + 1.0)
    lp = jnp.where(alpha == -jnp.inf, jnp.where(n == 0, 0.0, -jnp.inf), lp)
    return _real(jnp.where(n < 0, -jnp.inf, lp))


def binomial_lpmf(n, big_n, theta):
    ok = (big_n >= 0) & (theta >= 0) & (theta <= 1)
    t = jnp.where(ok, theta, 0.5)
    nf, bf = jnp.asarray(n, float), jnp.asarray(big_n, float)
    inside = (n >= 0) & (n <= big_n)
    nn = jnp.where(inside, nf, 0.0)
    bb = jnp.where(ok, bf, 0.0)
    lp = lchoose(bb, nn) + _xlogy(nn, t) + _xlog1my(bb - nn, t)
    return _nan_unless(ok, jnp.where(inside, lp, -jnp.inf))


def _simplex_ok(theta):
    return (jnp.all(jnp.isfinite(theta) & (theta >= 0))
            & (jnp.abs(jnp.sum(theta) - 1.0) <= 1e-8))


def categorical_lpmf(k, theta):
    n = theta.shape[0]
    inside = (k >= 1) & (k <= n)
    lp = jnp.log(theta[jnp.clip(k - 1, 0, n - 1)])
    return _nan_unless(_simplex_ok(theta), jnp.where(inside, lp, -jnp.inf))


def categorical_logit_lpmf(k, beta):
    n = beta.shape[0]
    inside = (k >= 1) & (k <= n)
    lp = beta[jnp.clip(k - 1, 0, n - 1)] - jax.scipy.special.logsumexp(beta)
    return jnp.where(inside, lp, -jnp.inf)


def _real(x):
    return jnp.asarray(x, float)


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
    return jnp.isinf(x).astype(int)


def is_nan(x):
    return jnp.isnan(x).astype(int)


# ---- two arguments -----------------------------------------------------------------

fmin = jnp.fmin
fmax = jnp.fmax
atan2 = jnp.arctan2
hypot = jnp.hypot
fmod = jnp.fmod


def pow(x, y):  # noqa: A001
    return jnp.power(jnp.asarray(x, float), y)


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
    return jnp.trunc(x).astype(int)


def int_step(x):
    return (jnp.asarray(x) > 0).astype(int)


def choose(n, k):
    r = jnp.round(jnp.exp(lchoose(jnp.asarray(n, float), k)))
    return jnp.where((k < 0) | (k > n), 0, r).astype(int)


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
    return jnp.asarray(jnp.pi, float)


def e():
    return jnp.asarray(jnp.e, float)


def negative_infinity():
    return jnp.asarray(-jnp.inf, float)


def positive_infinity():
    return jnp.asarray(jnp.inf, float)


# ---- building and reading vectors and matrices -------------------------------------------


def rep_vector(x, n):
    return jnp.full((n,), x, dtype=float)


def rep_matrix(x, r, c):
    return jnp.full((r, c), x, dtype=float)


def zeros_vector(n):
    return jnp.zeros((n,), float)


def ones_vector(n):
    return jnp.ones((n,), float)


def linspaced_vector(n, lo, hi):
    return jnp.linspace(lo, hi, n, dtype=float)


def one_hot_vector(n, k):
    return jnp.zeros((n,), float).at[k - 1].set(1.0)


def identity_matrix(n):
    return jnp.eye(n, dtype=float)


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
    return jnp.ravel(jnp.atleast_1d(jnp.asarray(x, float)), order="F")


def to_matrix(x, r=None, c=None):
    """Column-major, as in Stan. `to_matrix(v)` is a one-column matrix."""
    x = jnp.asarray(x, float)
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


def _signed(v):
    """Each column signed so that its largest-magnitude component (the
    first, on a tie) is positive: the kernel language's convention, so the
    result does not depend on the linear-algebra library."""
    k = jnp.argmax(jnp.abs(v), axis=0)
    s = jnp.where(v[k, jnp.arange(v.shape[1])] < 0, -1.0, 1.0)
    return v * s


def eigenvectors_sym(m):
    return _signed(jnp.linalg.eigh(m)[1])


def eigendecompose_sym(m):
    """(eigenvectors, eigenvalues), eigenvalues ascending, eigenvectors
    signed as `eigenvectors_sym`."""
    w, v = jnp.linalg.eigh(m)
    return _signed(v), w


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
