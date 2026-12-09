"""The built-ins added for targets (JAX step 6). Values and gradients are
compared with Stan's own (laplace-sample/tests/jax_targets.rs) and with
the CPU backend's natives (jax_builtins.rs); here: what only JAX has to
get right."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import laplace_jax.builtins as b
from laplace_jax.runtime import GrowArray


def _array(xs, capacity=None, dtype=float):
    xs = jnp.asarray(xs, dtype)
    n = xs.shape[0]
    if capacity is not None and capacity > n:
        pad = jnp.full((capacity - n,) + xs.shape[1:], 99, dtype)
        xs = jnp.concatenate([xs, pad])
    return GrowArray(xs, jnp.asarray(n, int))


def test_a_partly_filled_array_of_outcomes_sums_its_elements_only():
    """Elements past a growable array's length are ignored, even inside
    `jit` where the length is traced, and do not reach the gradient."""
    full = _array([1, 0, 1], dtype=int)
    part = _array([1, 0, 1], capacity=5, dtype=int)
    theta = jnp.array([0.2, 0.6, 0.9, 0.5, 0.5])
    want = b.bernoulli_lpmf(full, theta[:3])
    f = jax.jit(lambda t: b.bernoulli_lpmf(part, t))
    np.testing.assert_allclose(f(theta), want, rtol=1e-14)
    g = jax.grad(f)(theta)
    assert bool(jnp.all(jnp.isfinite(g))) and float(g[3]) == 0.0 == float(g[4])
    # The padding (99) is outside every support: masked, it changes nothing.
    cats = _array([1, 2, 1], capacity=5, dtype=int)
    assert np.isfinite(float(b.categorical_logit_lpmf(cats, jnp.array([1.0, 2.0, 3.0]))))
    for fn, args in [
        (b.poisson_log_lpmf, (jnp.zeros(5),)),
        (b.neg_binomial_2_lpmf, (jnp.ones(5), 2.0)),
    ]:
        assert np.isfinite(float(fn(part, *args))), fn.__name__


def test_an_int_outcome_broadcasts_against_vector_parameters():
    np.testing.assert_allclose(
        b.poisson_lpmf(3, jnp.array([1.0, 2.0])),
        b.poisson_lpmf(3, 1.0) + b.poisson_lpmf(3, 2.0), rtol=1e-14)


def test_gp_covariances_differentiate_on_the_diagonal():
    """d = 0 on the diagonal: the distance's square root must not give a
    NaN gradient, for the hyperparameters or the points."""
    x = _array([0.0, 0.4, 1.3])
    for f in [b.gp_matern32_cov, b.gp_matern52_cov, b.gp_exponential_cov]:
        g = jax.grad(lambda s, l: jnp.sum(f(x, s, l)), argnums=(0, 1))(1.2, 0.7)
        assert all(np.isfinite(float(v)) for v in g), f.__name__
        gx = jax.grad(lambda buf: jnp.sum(f(GrowArray(buf, 3), 1.2, 0.7)))(x.buf)
        assert bool(jnp.all(jnp.isfinite(gx))), f.__name__
    g = jax.grad(lambda p: jnp.sum(b.gp_periodic_cov(x, 1.0, 0.8, p)))(2.0)
    assert np.isfinite(float(g))


def test_a_gp_takes_the_length_of_its_points():
    """The covariance is n x n for an array of length n: known when
    compiling (a target's data), so a partly filled array outside `jit`
    is cut to its length."""
    x = _array([0.0, 0.4, 1.3], capacity=5)
    assert b.gp_exp_quad_cov(x, 1.0, 1.0).shape == (3, 3)


def test_cross_covariances_are_rows_by_columns():
    x1, x2 = _array([0.0, 1.0, 2.0]), _array([0.5, 3.0])
    k = b.gp_exp_quad_cov(x1, x2, 1.0, 1.0)
    assert k.shape == (3, 2)
    np.testing.assert_allclose(k[2, 1], np.exp(-0.5), rtol=1e-14)


def test_invalid_hyperparameters_and_matrices_give_nan():
    x = _array([0.0, 1.0])
    assert bool(jnp.all(jnp.isnan(b.gp_exp_quad_cov(x, 1.0, 0.0))))
    assert bool(jnp.all(jnp.isnan(b.gp_dot_prod_cov(x, -1.0))))
    lopsided = jnp.array([[1.0, 0.2], [0.0, 1.0]])
    for f in [b.log_determinant_spd, b.inverse_spd]:
        assert bool(jnp.all(jnp.isnan(f(lopsided)))), f.__name__
    assert np.isnan(float(b.quad_form_sym(lopsided, jnp.ones(2))))


def test_the_linear_algebra_agrees_with_its_definition():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(3, 3))
    s = a @ a.T + 3 * np.eye(3)
    bm = rng.normal(size=(2, 3))
    v = rng.normal(size=3)
    np.testing.assert_allclose(b.mdivide_right(bm, s), bm @ np.linalg.inv(s), rtol=1e-12)
    np.testing.assert_allclose(b.mdivide_right_spd(bm, s), bm @ np.linalg.inv(s), rtol=1e-12)
    lo = np.linalg.cholesky(s)
    np.testing.assert_allclose(b.mdivide_right_tri_low(bm, lo), bm @ np.linalg.inv(lo), rtol=1e-12)
    np.testing.assert_allclose(b.chol2inv(lo), np.linalg.inv(s), rtol=1e-12)
    np.testing.assert_allclose(b.log_determinant_spd(s), np.linalg.slogdet(s)[1], rtol=1e-13)
    np.testing.assert_allclose(b.quad_form_diag(s, v), np.diag(v) @ s @ np.diag(v), rtol=1e-13)
    np.testing.assert_allclose(b.trace_quad_form(s, bm.T), np.trace(bm @ s @ bm.T), rtol=1e-13)
    np.testing.assert_allclose(b.symmetrize_from_lower_tri(a), np.tril(a) + np.tril(a, -1).T)
