"""The distribution built-ins (JAX step 3). Values are compared with the CPU
backend's natives from Rust (laplace-sample/tests/jax_builtins.rs); here:
what only JAX has to get right."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import laplace_jax.builtins as b

# Interior points: (function, arguments, which arguments are differentiable).
INTERIOR = [
    (b.exponential_lpdf, (0.5, 2.0), (0, 1)),
    (b.gamma_lpdf, (2.0, 3.0, 0.5), (0, 1, 2)),
    (b.beta_lpdf, (0.3, 2.0, 5.0), (0, 1, 2)),
    (b.lognormal_lpdf, (2.0, 0.3, 1.2), (0, 1, 2)),
    (b.cauchy_lpdf, (3.0, 1.0, 2.0), (0, 1, 2)),
    (b.double_exponential_lpdf, (-2.0, 1.0, 0.5), (0, 1, 2)),
    (b.student_t_lpdf, (1.5, 3.0, 1.0, 2.0), (0, 1, 2, 3)),
    (b.logistic_lpdf, (1.0, 0.5, 2.0), (0, 1, 2)),
    (b.normal_lcdf, (-1.0, 0.0, 1.0), (0, 1, 2)),
    (b.normal_lccdf, (1.0, 0.0, 1.0), (0, 1, 2)),
    (b.std_normal_lcdf, (-45.0,), (0,)),
    (b.std_normal_lccdf, (2.0,), (0,)),
    (b.bernoulli_logit_lpmf, (1, 0.3), (1,)),
    (b.poisson_log_lpmf, (3, 0.5), (1,)),
    # JAX step 6.
    (b.poisson_lpmf, (0, 2.5), (1,)),
    (b.binomial_lpmf, (0, 5, 0.3), (2,)),
    (b.binomial_logit_lpmf, (0, 5, 0.3), (2,)),
    (b.binomial_logit_lpmf, (5, 5, -0.3), (2,)),
    (b.beta_binomial_lpmf, (2, 6, 1.5, 0.5), (2, 3)),
    (b.neg_binomial_2_lpmf, (0, 3.0, 2.0), (1, 2)),
    (b.neg_binomial_2_lpmf, (4, 3.0, 2e4), (1, 2)),
    (b.neg_binomial_2_log_lpmf, (0, 1.1, 2.0), (1, 2)),
    (b.inv_gamma_lpdf, (0.7, 2.0, 1.5), (0, 1, 2)),
    (b.weibull_lpdf, (1.3, 2.0, 1.5), (0, 1, 2)),
    (b.weibull_lpdf, (0.0, 1.0, 1.5), (1, 2)),
    (b.chi_square_lpdf, (0.0, 2.0), (1,)),
    (b.chi_square_lpdf, (1.5, 3.0), (0, 1)),
    (b.inv_chi_square_lpdf, (1.5, 3.0), (0, 1)),
    (b.scaled_inv_chi_square_lpdf, (1.5, 3.0, 0.7), (0, 1, 2)),
    (b.gumbel_lpdf, (1.5, 0.3, 0.7), (0, 1, 2)),
    (b.pareto_lpdf, (1.5, 0.3, 0.7), (0, 1, 2)),
    (b.skew_normal_lpdf, (-30.0, 0.0, 1.0, 5.0), (0, 1, 2, 3)),
    (b.ordered_logistic_lpmf, (1, 0.3, [-1.0, 0.5]), (1,)),
    (b.ordered_logistic_lpmf, (3, -900.0, [-1.0, 0.5]), (1,)),
    (b.lkj_corr_cholesky_lpdf, ([[1.0, 0.0], [0.6, 0.8]], 2.0), (1,)),
]


@pytest.mark.parametrize("f,args,diff", INTERIOR, ids=lambda x: getattr(x, "__name__", ""))
def test_gradients_are_finite_inside_the_support(f, args, diff):
    """Every density is differentiable where it is finite: the `where`
    guards for the support and for invalid parameters must not leak NaN
    into gradients (the targets of step 5 differentiate these)."""
    args = [jnp.asarray(a, float) if i in diff else jnp.asarray(a) for i, a in enumerate(args)]
    for i in diff:
        g = jax.grad(lambda x: f(*args[:i], x, *args[i + 1:]))(args[i])
        assert jnp.isfinite(g), (f.__name__, i, g)


def test_gradients_match_finite_differences():
    f = lambda a: b.gamma_lpdf(2.0, a, 0.5) + b.student_t_lpdf(1.5, a, 1.0, 2.0)
    g = float(jax.grad(f)(3.0))
    h = 1e-6
    assert g == pytest.approx((float(f(3.0 + h)) - float(f(3.0 - h))) / (2 * h), rel=1e-6)


def test_multivariate_gradients():
    y, mu = jnp.array([1.0, 2.0]), jnp.array([0.0, 1.0])
    s = jnp.array([[2.0, 0.5], [0.5, 1.0]])
    g = jax.grad(b.multi_normal_lpdf, argnums=(0, 1, 2))(y, mu, s)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in g)
    lc = jnp.linalg.cholesky(s)
    assert float(b.multi_normal_cholesky_lpdf(y, mu, lc)) == pytest.approx(
        float(b.multi_normal_lpdf(y, mu, s)), rel=1e-13)


def test_gradients_of_the_constrained_densities():
    """Cutpoints, a simplex with a zero under alpha = 1, a Cholesky factor."""
    c = jnp.array([-1.0, 0.5, 2.0])
    for k in range(1, 5):
        g = jax.grad(b.ordered_logistic_lpmf, argnums=(1, 2))(k, 800.0, c)
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in g), k
    total = sum(float(jnp.exp(b.ordered_logistic_lpmf(k, 0.3, c))) for k in range(1, 5))
    assert total == pytest.approx(1.0, abs=1e-14)
    g = jax.grad(b.dirichlet_lpdf, argnums=(0, 1))(jnp.array([0.0, 0.4, 0.6]), jnp.array([1.0, 2.0, 3.0]))
    assert bool(jnp.all(jnp.isfinite(g[0])))
    g = jax.grad(b.lkj_corr_cholesky_lpdf)(jnp.array([[1.0, 0.0], [0.6, 0.8]]), 1.0)
    assert bool(jnp.all(jnp.isfinite(g)))


def test_the_random_numbers_jit_and_vmap_with_the_result_types():
    k = jax.random.key(0)
    assert b.poisson_rng(k, 3.0).dtype == jnp.int64
    assert b.binomial_rng(k, 10, 0.3).dtype == jnp.int64
    assert b.categorical_rng(k, jnp.array([0.2, 0.8])).dtype == jnp.int64
    assert b.gamma_rng(k, jnp.array([1.0, 2.0]), jnp.array([1.0, 1.0])).shape == (2,)
    d = b.dirichlet_rng(k, jnp.array([1.0, 2.0, 3.0]))
    assert float(jnp.sum(d)) == pytest.approx(1.0)
    keys = jax.random.split(k, 8)
    x = jax.jit(jax.vmap(lambda kk: b.student_t_rng(kk, 3.0, 0.0, 1.0)))(keys)
    assert x.shape == (8,)


def test_categorical_falls_back_to_the_last_weighted_category():
    """Rounding can leave the cumulative sum under u: Rust's `pick` then
    takes the last category with any weight, and so does JAX."""
    assert int(b._pick(jnp.array([0.3, 0.6, 0.0]), 0.95)) == 2
    assert int(b._pick(jnp.array([0.3, 0.7]), 0.1)) == 1
    assert int(b._pick(jnp.array([0.0, 0.0]), 0.5)) == 2


def test_invalid_parameters_give_nan():
    assert jnp.isnan(b.gamma_lpdf(1.0, -1.0, 1.0))
    assert jnp.isnan(b.gamma_rng(jax.random.key(0), 0.0, 1.0))
    assert jnp.isnan(b.uniform_lpdf(0.5, 1.0, 0.0))
    assert jnp.isnan(b.categorical_lpmf(1, jnp.array([0.2, 0.2])))
    assert jnp.isnan(b.ordered_logistic_lpmf(1, 0.0, jnp.array([1.0, 1.0])))
    assert jnp.isnan(b.dirichlet_lpdf(jnp.array([0.2, 0.2]), jnp.ones(2)))
    assert jnp.isnan(b.lkj_corr_cholesky_lpdf(jnp.eye(2), 0.0))
    assert np.all(np.isnan(b.multi_normal_lpdf(jnp.zeros(2), jnp.zeros(2),
                                               jnp.array([[1.0, 2.0], [2.0, 1.0]]))))
