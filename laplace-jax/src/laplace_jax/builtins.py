"""The `.lapis` built-ins, in JAX, with the kernel language's semantics.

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
compiler keeps the same list (`lapis::jax_emit::LOWERED`), and refuses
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


def _ints(y):
    """An `int` or `array[] int` outcome as `(values, mask)`: a growable
    array's elements past its length are masked out (and replaced by 0, so
    they cannot poison a gradient)."""
    if isinstance(y, _GrowArray):
        mask = jnp.arange(y.buf.shape[0]) < y.n
        return jnp.where(mask, y.buf, 0), mask
    return jnp.asarray(y), True


def _sum_pmf(ok, mask, lp):
    """Sum of the unmasked terms; NaN if any parameter is invalid."""
    lp = jnp.where(mask, lp, 0.0)
    return jnp.where(jnp.all(ok), jnp.sum(lp), jnp.nan)


def bernoulli_lpmf(y, theta):
    y, mask = _ints(y)
    ok = (theta >= 0) & (theta <= 1)
    t = jnp.where(ok, theta, 0.5)
    lp = jnp.where(y == 1, jnp.log(t), jnp.where(y == 0, jnp.log1p(-t), -jnp.inf))
    return _sum_pmf(ok, mask, lp)


def bernoulli_logit_lpmf(y, alpha):
    y, mask = _ints(y)
    lp = jnp.where(y == 1, -log1p_exp(-alpha), jnp.where(y == 0, -log1p_exp(alpha), -jnp.inf))
    return _sum_pmf(True, mask, lp)


def poisson_lpmf(n, lam):
    n, mask = _ints(n)
    ok = lam >= 0  # NaN fails too
    lam = jnp.where(ok, lam, 1.0)
    nf = jnp.asarray(n, float)
    lp = _xlogy(nf, lam) - lam - jss.gammaln(jnp.maximum(nf, 0.0) + 1.0)
    return _sum_pmf(ok, mask, jnp.where(n < 0, -jnp.inf, lp))


def poisson_log_lpmf(n, alpha):
    n, mask = _ints(n)
    nf = jnp.asarray(n, float)
    a = jnp.where(alpha == -jnp.inf, 0.0, alpha)
    lp = nf * a - jnp.exp(a) - jss.gammaln(jnp.maximum(nf, 0.0) + 1.0)
    lp = jnp.where(alpha == -jnp.inf, jnp.where(n == 0, 0.0, -jnp.inf), lp)
    return _sum_pmf(True, mask, jnp.where(n < 0, -jnp.inf, lp))


def _counts(n, big_n):
    """Outcomes and trial counts: values, mask, and (as reals) n, N with
    the outcomes outside 0..N set to 0 (the caller makes them -inf)."""
    n, m1 = _ints(n)
    big_n, m2 = _ints(big_n)
    inside = (n >= 0) & (n <= big_n)
    nf = jnp.where(inside, jnp.asarray(n, float), 0.0)
    bf = jnp.where(big_n >= 0, jnp.asarray(big_n, float), 0.0)
    return m1 & m2, big_n >= 0, inside, nf, bf


def binomial_lpmf(n, big_n, theta):
    mask, ok_n, inside, nf, bf = _counts(n, big_n)
    ok = ok_n & (theta >= 0) & (theta <= 1)
    t = jnp.where(ok, theta, 0.5)
    lp = lchoose(bf, nf) + _xlogy(nf, t) + _xlog1my(bf - nf, t)
    return _sum_pmf(ok, mask, jnp.where(inside, lp, -jnp.inf))


def _xmul(c, x):
    """c x, 0 when c is 0."""
    return jnp.where(c == 0, 0.0, c * jnp.where(c == 0, 0.0, x))


def binomial_logit_lpmf(n, big_n, alpha):
    mask, ok_n, inside, nf, bf = _counts(n, big_n)
    ok = ok_n & ~jnp.isnan(alpha)
    lp = lchoose(bf, nf) - _xmul(nf, log1p_exp(-alpha)) - _xmul(bf - nf, log1p_exp(alpha))
    return _sum_pmf(ok, mask, jnp.where(inside, lp, -jnp.inf))


def beta_binomial_lpmf(n, big_n, a, b):
    mask, ok_n, inside, nf, bf = _counts(n, big_n)
    ok = ok_n & (a > 0) & (b > 0) & jnp.isfinite(a) & jnp.isfinite(b)
    a, b = jnp.where(ok, a, 1.0), jnp.where(ok, b, 1.0)
    lp = lchoose(bf, nf) + lbeta(nf + a, bf - nf + b) - lbeta(a, b)
    return _sum_pmf(ok, mask, jnp.where(inside, lp, -jnp.inf))


def _stirling_rest(x):
    """lgamma(x) - ((x - 1/2) log x - x + log(2 pi) / 2), for x >= 10."""
    w = 1.0 / (x * x)
    return (1.0 / 12.0 + w * (-1.0 / 360.0 + w * (1.0 / 1260.0 + w * (
        -1.0 / 1680.0 + w * (1.0 / 1188.0 - w * 691.0 / 360360.0))))) / x


def _lgamma_diff(a, n):
    """lgamma(a + n) - lgamma(a), without the cancellation a large `a`
    gives: through the Stirling series above 10 (the CPU backend's rule)."""
    big = (a >= 10.0) & (n != 0)
    ab = jnp.where(big, a, 10.0)
    series = ((ab - 0.5) * jnp.log1p(n / ab) + n * jnp.log(ab + n) - n
              + _stirling_rest(ab + n) - _stirling_rest(ab))
    return jnp.where(big, series, jss.gammaln(a + n) - jss.gammaln(a))


def _nb2_lchoose(nf, phi):
    return _lgamma_diff(phi, nf) - jss.gammaln(nf + 1.0)


def neg_binomial_2_lpmf(n, mu, phi):
    n, mask = _ints(n)
    ok = (mu > 0) & (phi > 0) & jnp.isfinite(mu) & jnp.isfinite(phi)
    mu, phi = jnp.where(ok, mu, 1.0), jnp.where(ok, phi, 1.0)
    nf = jnp.where(n >= 0, jnp.asarray(n, float), 0.0)
    lp = (_nb2_lchoose(nf, phi) + _xlogy(nf, mu) - phi * jnp.log1p(mu / phi)
          - _xmul(nf, jnp.log(mu + phi)))
    return _sum_pmf(ok, mask, jnp.where(n < 0, -jnp.inf, lp))


def neg_binomial_2_log_lpmf(n, eta, phi):
    n, mask = _ints(n)
    ok = jnp.isfinite(eta) & (phi > 0) & jnp.isfinite(phi)
    eta, phi = jnp.where(ok, eta, 0.0), jnp.where(ok, phi, 1.0)
    nf = jnp.where(n >= 0, jnp.asarray(n, float), 0.0)
    log_phi = jnp.log(phi)
    log_mu_phi = jnp.logaddexp(eta, log_phi)
    # phi * log(phi / (mu + phi)) as -phi * softplus(eta - log(phi)): the
    # difference of two close logarithms loses digits when phi is large
    # (1.5e-4 relative in float32 at phi ~ 3000).
    lp = (_nb2_lchoose(nf, phi) + nf * eta - phi * jax.nn.softplus(eta - log_phi)
          - nf * log_mu_phi)
    return _sum_pmf(ok, mask, jnp.where(n < 0, -jnp.inf, lp))


def _tolerance(x):
    """How far a checked identity (a sum of 1, symmetry) may be off: Stan's
    1e-8, or in float32, whose rounding is larger than that, 1e-5."""
    return 1e-8 if jnp.result_type(x) == jnp.float64 else 1e-5


def _simplex_ok(theta):
    return (jnp.all(jnp.isfinite(theta) & (theta >= 0))
            & (jnp.abs(jnp.sum(theta) - 1.0) <= _tolerance(theta)))


def _category(k, n):
    """1-based categories: (0-based index clipped into range, inside)."""
    return jnp.clip(k - 1, 0, n - 1), (k >= 1) & (k <= n)


def categorical_lpmf(k, theta):
    k, mask = _ints(k)
    i, inside = _category(k, theta.shape[0])
    lp = jnp.where(inside, jnp.log(theta[i]), -jnp.inf)
    return _sum_pmf(_simplex_ok(theta), mask, lp)


def categorical_logit_lpmf(k, beta):
    k, mask = _ints(k)
    i, inside = _category(k, beta.shape[0])
    lp = jnp.where(inside, beta[i] - jax.scipy.special.logsumexp(beta), -jnp.inf)
    return _sum_pmf(True, mask, lp)


def ordered_logistic_lpmf(k, eta, c):
    """log(inv_logit(eta - c[k-1]) - inv_logit(eta - c[k])), as a product of
    terms that stay accurate in both tails: inv_logit(x) - inv_logit(y) =
    inv_logit(x) inv_logit(-y) (1 - exp(y - x))."""
    k, mask = _ints(k)
    c = jnp.asarray(c, float)
    n = c.shape[0]
    gaps = c[1:] - c[:-1]
    ok = jnp.all(jnp.isfinite(c)) & jnp.all(gaps > 0) & jnp.all(jnp.isfinite(eta))
    if n == 0:  # one category
        lp = jnp.zeros(jnp.broadcast_shapes(jnp.shape(k), jnp.shape(eta)))
        return _sum_pmf(ok, mask, jnp.where(k == 1, lp, -jnp.inf))
    i, inside = _category(k, n + 1)
    # Per category: the cutpoint below and above, and log(1 - exp(-gap)).
    below, above = c[jnp.clip(i - 1, 0, n - 1)], c[jnp.clip(i, 0, n - 1)]
    middle = log1m_exp(-jnp.where(gaps > 0, gaps, 1.0))
    gap = jnp.concatenate([jnp.zeros(1), middle, jnp.zeros(1)])[i]
    lp = (gap - jnp.where(i > 0, log1p_exp(below - eta), 0.0)
          - jnp.where(i < n, log1p_exp(eta - above), 0.0))
    return _sum_pmf(ok, mask, jnp.where(inside, lp, -jnp.inf))


def dirichlet_lpdf(theta, alpha):
    ok = jnp.all((alpha > 0) & jnp.isfinite(alpha))
    a = jnp.where(ok, alpha, 1.0)
    lp = jss.gammaln(jnp.sum(a)) + jnp.sum(_xlogy(a - 1.0, theta) - jss.gammaln(a))
    return _nan_unless(ok & _simplex_ok(theta), lp)


def lkj_corr_cholesky_lpdf(l, eta):
    """With its normalizing constant (Lewandowski, Kurowicka and Joe, 2009),
    as Stan's. Reads the diagonal only."""
    d = jnp.diagonal(l)
    ok = jnp.all(d > 0) & (eta > 0) & jnp.isfinite(eta)
    n = l.shape[0]
    e = jnp.where(ok, eta, 1.0)
    k = jnp.arange(1, n)
    rest = n - 1 - k
    lp = jnp.sum(
        jss.gammaln(e + 0.5 * (n - 1)) - jss.gammaln(e + 0.5 * rest)
        - 0.5 * k * jnp.log(jnp.pi)
        + (rest + 2.0 * e - 2.0) * jnp.log(jnp.where(d > 0, d, 1.0))[1:])
    return _nan_unless(ok, lp)


# ---- densities added for targets (JAX step 6) ------------------------------------


def inv_gamma_lpdf(y, alpha, beta):
    shape, (y, alpha, beta) = _bcast(y, alpha, beta)
    ok = (alpha > 0) & (beta > 0) & jnp.isfinite(alpha) & jnp.isfinite(beta)
    a, b = jnp.where(ok, alpha, 1.0), jnp.where(ok, beta, 1.0)
    inside = y > 0
    yy = jnp.where(inside, y, 1.0)
    return _sum_where(ok, inside, a * jnp.log(b) - jss.gammaln(a) - (a + 1.0) * jnp.log(yy) - b / yy)


def weibull_lpdf(y, alpha, sigma):
    shape, (y, alpha, sigma) = _bcast(y, alpha, sigma)
    ok = (alpha > 0) & (sigma > 0) & jnp.isfinite(alpha) & jnp.isfinite(sigma)
    a, s = jnp.where(ok, alpha, 1.0), jnp.where(ok, sigma, 1.0)
    inside = y >= 0
    r = jnp.where(inside, y, 1.0) / s
    # r ** a with r = 0: 0, and a gradient kept finite.
    pw = jnp.where(r > 0, jnp.exp(a * jnp.log(jnp.where(r > 0, r, 1.0))), 0.0)
    return _sum_where(ok, inside, jnp.log(a) - jnp.log(s) + _xlogy(a - 1.0, r) - pw)


def chi_square_lpdf(y, nu):
    shape, (y, nu) = _bcast(y, nu)
    ok = (nu > 0) & jnp.isfinite(nu)
    h = jnp.where(ok, nu, 1.0) / 2.0
    inside = y >= 0
    yy = jnp.where(inside, y, 1.0)
    return _sum_where(ok, inside, -h * _LN_2 - jss.gammaln(h) + _xlogy(h - 1.0, yy) - yy / 2.0)


def inv_chi_square_lpdf(y, nu):
    shape, (y, nu) = _bcast(y, nu)
    ok = (nu > 0) & jnp.isfinite(nu)
    h = jnp.where(ok, nu, 1.0) / 2.0
    inside = y > 0
    yy = jnp.where(inside, y, 1.0)
    return _sum_where(ok, inside, -h * _LN_2 - jss.gammaln(h) - (h + 1.0) * jnp.log(yy) - 0.5 / yy)


def scaled_inv_chi_square_lpdf(y, nu, s):
    shape, (y, nu, s) = _bcast(y, nu, s)
    ok = (nu > 0) & (s > 0) & jnp.isfinite(nu) & jnp.isfinite(s)
    n, s = jnp.where(ok, nu, 1.0), jnp.where(ok, s, 1.0)
    h = n / 2.0
    inside = y > 0
    yy = jnp.where(inside, y, 1.0)
    return _sum_where(
        ok, inside,
        h * jnp.log(h) - jss.gammaln(h) + n * jnp.log(s) - (h + 1.0) * jnp.log(yy) - h * s * s / yy,
    )


def gumbel_lpdf(y, mu, beta):
    shape, (y, mu, beta) = _bcast(y, mu, beta)
    ok = (beta > 0) & jnp.isfinite(beta)
    b = jnp.where(ok, beta, 1.0)
    z = (y - mu) / b
    return _sum_where(ok, True, -jnp.log(b) - z - jnp.exp(-z))


def pareto_lpdf(y, y_min, alpha):
    shape, (y, y_min, alpha) = _bcast(y, y_min, alpha)
    ok = (y_min > 0) & (alpha > 0) & jnp.isfinite(y_min) & jnp.isfinite(alpha)
    m, a = jnp.where(ok, y_min, 1.0), jnp.where(ok, alpha, 1.0)
    inside = y >= m
    yy = jnp.where(inside, y, m)
    return _sum_where(ok, inside, jnp.log(a) + a * jnp.log(m) - (a + 1.0) * jnp.log(yy))


def skew_normal_lpdf(y, xi, omega, alpha):
    shape, (y, xi, omega, alpha) = _bcast(y, xi, omega, alpha)
    ok = (omega > 0) & jnp.isfinite(omega) & jnp.isfinite(alpha)
    w, al = jnp.where(ok, omega, 1.0), jnp.where(ok, alpha, 0.0)
    z = (y - xi) / w
    return _sum_where(ok, True, _LN_2 - HALF_LN_2PI - jnp.log(w) - 0.5 * z * z + _log_phi(al * z))


# ---- Gaussian-process covariances (JAX step 6) -----------------------------------


def _gp_points(x):
    """The points of a covariance as rows. An `array[] real` or `array[]
    vector` is a growable array; its length sizes the matrix, so it must be
    known when compiling (a target's data always is: it is full)."""
    if not isinstance(x, _GrowArray):
        raise TypeError("a GP covariance takes an array of points")
    buf = x.buf
    if not isinstance(x.n, jax.core.Tracer) and int(x.n) != buf.shape[0]:
        buf = buf[: int(x.n)]
    return buf.reshape(buf.shape[0], -1)


def _gp_args(args, hypers):
    n = len(args) - hypers
    x1 = _gp_points(args[0])
    x2 = _gp_points(args[1]) if n == 2 else x1
    h = args[n:]
    d2 = jnp.sum((x1[:, None, :] - x2[None, :, :]) ** 2, axis=-1)
    ok = jnp.all(~jnp.isnan(x1)) & jnp.all(~jnp.isnan(x2))
    return d2, h, ok


def _distance(d2):
    """sqrt(d2) with a finite gradient at 0 (the diagonal)."""
    pos = d2 > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, d2, 1.0)), 0.0)


def _gp(args, hypers, k):
    d2, h, ok = _gp_args(args, hypers)
    for x in h:
        ok = ok & (x > 0) & jnp.isfinite(x)
    return jnp.where(ok, k(d2, *h), jnp.nan)


def gp_exp_quad_cov(*args):
    return _gp(args, 2, lambda d2, s, l: s * s * jnp.exp(-d2 / (2.0 * l * l)))


def gp_matern32_cov(*args):
    def k(d2, s, l):
        r = jnp.sqrt(3.0) * _distance(d2) / l
        return s * s * (1.0 + r) * jnp.exp(-r)
    return _gp(args, 2, k)


def gp_matern52_cov(*args):
    def k(d2, s, l):
        r = jnp.sqrt(5.0) * _distance(d2) / l
        return s * s * (1.0 + r + r * r / 3.0) * jnp.exp(-r)
    return _gp(args, 2, k)


def gp_exponential_cov(*args):
    return _gp(args, 2, lambda d2, s, l: s * s * jnp.exp(-_distance(d2) / l))


def gp_periodic_cov(*args):
    def k(d2, s, l, p):
        sn = jnp.sin(jnp.pi * _distance(d2) / p)
        return s * s * jnp.exp(-2.0 * sn * sn / (l * l))
    return _gp(args, 3, k)


def gp_dot_prod_cov(*args):
    n = len(args) - 1
    x1 = _gp_points(args[0])
    x2 = _gp_points(args[1]) if n == 2 else x1
    s = args[n]
    ok = (s >= 0) & jnp.isfinite(s) & jnp.all(~jnp.isnan(x1)) & jnp.all(~jnp.isnan(x2))
    return jnp.where(ok, s * s + x1 @ x2.T, jnp.nan)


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
    return jax.nn.sigmoid(jnp.asarray(x, float))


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
    return jss.ndtr(jnp.asarray(x, float))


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


def crossprod(m, b=None):
    """`m' * m`, or (S9) `A' * B`."""
    return m.T @ (m if b is None else b)


def tcrossprod(m, b=None):
    """`m * m'`, or (S9) `A * B'`."""
    return m @ (m if b is None else b).T


# ---- stacks of matrices (S10) ---------------------------------------------------
#
# An `array[] matrix` is one buffer with the array's axis first, so each of
# these is one batched product. Elements past the length are computed too and
# never read. Two arrays may differ in capacity: the result has the first
# one's. Two that differ in length are an error (`_rt.lengths_differ`).


def _like(buf, cap):
    """`buf` with a leading axis of `cap`: cut, or padded with zeros."""
    k = buf.shape[0]
    if k >= cap:
        return buf[:cap]
    return jnp.concatenate([buf, jnp.zeros((cap - k,) + buf.shape[1:], buf.dtype)])


def batch_multiply(a, b):
    """`A[i] * B[i]`, `A[i] * W`, `W * B[i]` or `A[i] * x[i]`."""
    if not isinstance(a, _GrowArray):
        return _GrowArray(a @ b.buf, b.n)
    if not isinstance(b, _GrowArray):
        return _GrowArray(a.buf @ b, a.n)
    y = _like(b.buf, a.buf.shape[0])
    if y.ndim == 2:  # an array of vectors
        return _GrowArray((a.buf @ y[..., None])[..., 0], a.n)
    return _GrowArray(a.buf @ y, a.n)


def batch_crossprod(a, b):
    """`A[i]' * B[i]`."""
    y = _like(b.buf, a.buf.shape[0])
    return _GrowArray(jnp.swapaxes(a.buf, -1, -2) @ y, a.n)


def batch_transpose(a):
    """`A[i]'`."""
    return _GrowArray(jnp.swapaxes(a.buf, -1, -2), a.n)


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



# ---- more linear algebra (JAX step 6) ---------------------------------------------


def add_diag(m, d):
    n = m.shape[0] if m.shape[0] < m.shape[1] else m.shape[1]  # (`min` is the built-in here)
    i = jnp.arange(n)
    return m.at[i, i].add(d)


def diag_pre_multiply(v, m):
    return v[:, None] * m


def diag_post_multiply(m, v):
    return m * v[None, :]


def quad_form_diag(m, v):
    return v[:, None] * m * v[None, :]


def _symmetric_ok(m):
    gap = jnp.abs(m - m.T)
    return jnp.all(gap <= _tolerance(m) * jnp.maximum(jnp.maximum(jnp.abs(m), jnp.abs(m.T)), 1.0))


def quad_form_sym(a, v):
    """NaN unless A is symmetric (the CPU backend's error)."""
    return _nan_unless(_symmetric_ok(a), v @ a @ v)


def trace_quad_form(a, b):
    return jnp.sum(b * (a @ b))


def mdivide_right(b, a):
    return jnp.linalg.solve(a.T, b.T).T


def mdivide_right_tri_low(b, lo):
    return jsl.solve_triangular(jnp.tril(lo).T, b.T, lower=False).T


# The `_spd` functions: NaN unless the matrix is symmetric (the CPU
# backend's error; JAX's Cholesky reads one triangle only) and positive
# definite (JAX's Cholesky gives NaN).


def mdivide_right_spd(b, a):
    x = jsl.cho_solve(jsl.cho_factor(a, lower=True), b.T).T
    return _nan_unless(_symmetric_ok(a), x)


def log_determinant_spd(a):
    ld = 2.0 * jnp.sum(jnp.log(jnp.diagonal(jnp.linalg.cholesky(a))))
    return _nan_unless(_symmetric_ok(a), ld)


def inverse_spd(a):
    c = jsl.cho_factor(a, lower=True)
    x = jsl.cho_solve(c, jnp.eye(a.shape[0], dtype=a.dtype))
    return _nan_unless(_symmetric_ok(a), x)


def chol2inv(lo):
    li = jsl.solve_triangular(jnp.tril(lo), jnp.eye(lo.shape[0], dtype=lo.dtype), lower=True)
    return li.T @ li


def rows_dot_product(a, b):
    return jnp.sum(a * b, axis=1)


def rows_dot_self(m):
    return jnp.sum(m * m, axis=1)


def symmetrize_from_lower_tri(m):
    lo = jnp.tril(m)
    return lo + jnp.tril(m, -1).T

__all__ = sorted(
    name
    for name, value in list(globals().items())
    if not name.startswith("_")
    and callable(value)
    and name not in {"annotations", "jax", "jnp", "jsl", "jss", "lax"}
)
