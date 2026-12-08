"""The runtime's semantics, where they differ from plain Python/NumPy."""

import jax
import jax.numpy as jnp
import pytest

import laplace_jax
import laplace_jax.builtins as b
import laplace_jax.runtime as rt


def test_x64_is_on():
    assert jnp.asarray(1.0).dtype == jnp.float64


def test_require_checks_major_minor():
    laplace_jax.require(laplace_jax.__version__)
    major, minor, _ = laplace_jax.__version__.split(".")
    laplace_jax.require(f"{major}.{minor}.99")
    with pytest.raises(ImportError, match="pip install"):
        laplace_jax.require(f"{major}.{int(minor) + 1}.0")


@pytest.mark.parametrize("a,b", [(7, 2), (-7, 2), (7, -2), (-7, -2), (6, 3)])
def test_int_division_rounds_toward_zero(a, b):
    want_q = int(a / b)
    want_r = a - b * want_q
    assert rt.idiv(a, b) == want_q and isinstance(rt.idiv(a, b), int)
    assert rt.imod(a, b) == want_r
    assert int(rt.idiv(rt.i64(a), rt.i64(b))) == want_q
    assert int(rt.imod(rt.i64(a), rt.i64(b))) == want_r


def test_mh_accept():
    key = jax.random.key(0)
    acc, p = rt.mh_accept(key, jnp.nan)
    assert not acc and p == 0.0
    acc, p = rt.mh_accept(key, 2.0)
    assert acc and p == 1.0
    acc, p = rt.mh_accept(key, -jnp.inf)
    assert not acc and p == 0.0
    _, p = rt.mh_accept(key, jnp.log(0.25))
    assert abs(p - 0.25) < 1e-15


def test_a_move_to_a_non_finite_point_is_an_error_code():
    def ld(x):
        return jnp.where(x[0] > 10, -jnp.inf, -0.5 * jnp.sum(x * x))

    q = jnp.zeros(2)
    state = rt.KernelState(q, ld(q), jnp.zeros(2), {}, rt.i64(0))
    _, info = rt.finish(
        jax.random.key(1), state, rt.move(jnp.array([11.0, 0.0])), ld,
        iteration=rt.i64(1), fields={}, stats={}, uses_grad=False, evaluated=False,
    )
    assert int(info.error) == 1
    _, info = rt.finish(
        jax.random.key(1), state, rt.move(jnp.array([1.0, 0.0])), ld,
        iteration=rt.i64(1), fields={}, stats={}, uses_grad=False, evaluated=False,
    )
    assert int(info.error) == 0 and bool(info.accepted)


def test_builtins_follow_the_kernel_language():
    v = jnp.array([1.0, 2.0, 3.0, 4.0])
    assert list(b.segment(v, 2, 2)) == [2.0, 3.0]
    assert list(b.head(v, 1)) == [1.0] and list(b.tail(v, 1)) == [4.0]
    assert list(b.one_hot_vector(3, 2)) == [0.0, 1.0, 0.0]
    assert list(b.round(jnp.array([0.5, 1.5, -0.5, 2.4]))) == [1.0, 2.0, -1.0, 2.0]
    m = b.to_matrix(v, 2, 2)  # column-major
    assert m.tolist() == [[1.0, 3.0], [2.0, 4.0]]
    assert list(b.to_vector(m)) == [1.0, 2.0, 3.0, 4.0]
    assert float(b.variance(v)) == pytest.approx(5.0 / 3.0)
    assert b.rows(m) == 2 and isinstance(b.rows(m), int) and b.cols(v) == 1
    assert int(b.to_int(-2.7)) == -2
    assert list(b.col(m, 2)) == [3.0, 4.0] and list(b.row(m, 2)) == [2.0, 4.0]
    w, vec = b.eigendecompose_sym(jnp.array([[2.0, 0.0], [0.0, 1.0]]))
    assert list(vec) == [1.0, 2.0] and w.shape == (2, 2)


def test_leapfrog_stops_where_the_density_is_not_finite():
    def ld(x):
        return jnp.where(x[0] > 1.0, -jnp.inf, -0.5 * jnp.sum(x * x))

    q, p, lp, _ = b.leapfrog(ld, jnp.zeros(2), jnp.array([10.0, 0.0]), 0.1, 20, jnp.ones(2))
    assert lp == -jnp.inf
    assert q[0] < 3.0  # it stopped after crossing, not 20 steps later
