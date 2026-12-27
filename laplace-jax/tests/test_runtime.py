"""The runtime's semantics, where they differ from plain Python/NumPy."""

import jax
import jax.numpy as jnp
import pytest

import laplace_jax
import laplace_jax.builtins as b
import laplace_jax.runtime as rt


def test_x64_is_on():
    assert jnp.asarray(1.0).dtype == jnp.float64


def test_require_checks_the_version():
    laplace_jax.require(laplace_jax.__version__)
    major, minor, _ = laplace_jax.__version__.split(".")
    laplace_jax.require(f"{major}.{minor}.0")
    with pytest.raises(ImportError, match="pip install"):
        laplace_jax.require(f"{major}.{minor}.99")
    with pytest.raises(ImportError, match="pip install"):
        laplace_jax.require(f"{major}.{int(minor) + 1}.0")


@pytest.mark.parametrize("a,b", [(7, 2), (-7, 2), (7, -2), (-7, -2), (6, 3)])
def test_int_division_rounds_toward_zero(a, b):
    want_q = int(a / b)
    want_r = a - b * want_q
    assert rt.idiv(a, b) == want_q and isinstance(rt.idiv(a, b), int)
    assert rt.imod(a, b) == want_r
    assert int(rt.idiv(rt.integer(a), rt.integer(b))) == want_q
    assert int(rt.imod(rt.integer(a), rt.integer(b))) == want_r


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
    state = rt.KernelState(q, ld(q), jnp.zeros(2), {}, rt.integer(0))
    _, info = rt.finish(
        jax.random.key(1), state, rt.move(jnp.array([11.0, 0.0])), ld,
        iteration=rt.integer(1), fields={}, stats={}, uses_grad=False, evaluated=False,
    )
    assert int(info.error) == 1
    _, info = rt.finish(
        jax.random.key(1), state, rt.move(jnp.array([1.0, 0.0])), ld,
        iteration=rt.integer(1), fields={}, stats={}, uses_grad=False, evaluated=False,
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


def test_growable_arrays():
    a = rt.array_empty(3, jnp.zeros(2))
    for v in range(3):
        a, over = rt.array_append(a, jnp.full(2, float(v)))
        assert not over
    assert int(b.size(a)) == 3
    full, over = rt.array_append(a, jnp.ones(2))
    assert over and int(full.n) == 3 and list(rt.array_get(full, 3)) == [2.0, 2.0]
    assert list(rt.array_get(a, 2)) == [1.0, 1.0]
    assert bool(rt.out_of_range(a, 0)) and bool(rt.out_of_range(a, 4))
    assert not bool(rt.out_of_range(a, 3))
    a, _ = rt.array_set(a, 1, jnp.array([7.0, 8.0]))
    assert list(rt.array_get(a, 1)) == [7.0, 8.0]
    # Assignment keeps the destination's capacity.
    small, over = rt.array_assign(rt.array_empty(2, jnp.zeros(2)), a)
    assert over and int(small.n) == 2
    big, over = rt.array_assign(rt.array_empty(5, jnp.zeros(2)), a)
    assert not over and int(big.n) == 3 and big.buf.shape == (5, 2)


def test_nested_arrays_take_the_element_capacity():
    outer = rt.array_empty(2, rt.array_empty(4, rt.real(0)))
    inner = rt.array_empty(1, rt.real(0))
    inner, _ = rt.array_append(inner, 5.0)
    outer, over = rt.array_append(outer, inner)
    assert not over
    got = rt.array_get(outer, 1)
    assert int(got.n) == 1 and got.buf.shape == (4,) and float(rt.array_get(got, 1)) == 5.0
    too_long = rt.array_empty(6, rt.real(0))
    for _ in range(5):
        too_long, _ = rt.array_append(too_long, 1.0)
    _, over = rt.array_append(outer, too_long)
    assert over


def test_the_first_error_is_kept():
    err = rt.no_error()
    err = rt.fail(err, False, 101)
    err = rt.fail(err, True, 102)
    err = rt.fail(err, True, 103)
    assert int(err) == 102


def test_counted_evaluations():
    ld = lambda x: -0.5 * jnp.sum(x * x)
    n = rt.no_counts()
    _, n = rt.counted("log_density", n, ld, jnp.ones(2))
    _, n = rt.counted("log_density_grad", n, ld, jnp.ones(2))
    _, n = rt.counted("log_density_hessian", n, ld, jnp.ones(2))
    assert n.tolist() == [1, 1, 1]
    # leapfrog: one gradient per step, plus one at the start unless given.
    args = (jnp.ones(2), jnp.ones(2), 0.1, 5, jnp.ones(2))
    _, n = rt.counted("leapfrog", rt.no_counts(), ld, *args)
    assert n.tolist() == [6, 0, 0]
    lp0, g0 = jax.value_and_grad(ld)(jnp.ones(2))
    out, n = rt.counted("leapfrog", rt.no_counts(), ld, *args, lp0=lp0, g0=g0)
    assert n.tolist() == [5, 0, 0]
    # The same trajectory either way.
    ref, _ = rt.counted("leapfrog", rt.no_counts(), ld, *args)
    assert all(jnp.allclose(a, b) for a, b in zip(out, ref))
    # Stops where the density stops being finite: fewer steps, fewer counted.
    wall = lambda x: jnp.where(x[0] > 1.15, -jnp.inf, ld(x))
    _, n = rt.counted("leapfrog", rt.no_counts(), wall, *args)
    assert 1 < int(n[0]) < 6


def test_the_hessian_at_q_follows_acceptance():
    ld = lambda x: -0.5 * jnp.sum(x * x)
    q = jnp.zeros(2)
    state = rt.KernelState(q, ld(q), jnp.zeros(2), {"_hess": jnp.eye(2)}, rt.integer(0))
    h1 = 2 * jnp.eye(2)
    for corr, want in ((0.0, h1), (-jnp.inf, jnp.eye(2))):
        t = rt.propose(q + 0.1, corr, lp=ld(q + 0.1), grad=-(q + 0.1), hess=h1)
        new, info = rt.finish(jax.random.key(0), state, t, ld, iteration=rt.integer(1), fields={},
                              stats={}, uses_grad=True, evaluated=True, hess_evaluated=True)
        assert jnp.allclose(new.fields["_hess"], want) and info.counts.tolist() == [0, 0, 0]
    # Not known at the proposal: evaluated there, and counted.
    t = rt.propose(q + 0.1, 0.0, lp=ld(q + 0.1), grad=-(q + 0.1), hess=rt.no_hess(jnp.eye(2)))
    new, info = rt.finish(jax.random.key(0), state, t, ld, iteration=rt.integer(1), fields={},
                          stats={}, uses_grad=True, evaluated=True)
    assert info.counts.tolist() == [0, 0, 1]
    assert jnp.allclose(new.fields["_hess"], -jnp.eye(2))


def test_multiple_indexing_gathers_and_differentiates():
    import numpy as np
    # `v[idx]`, 1-based, from a target's (full) data array.
    idx = rt.GrowArray(jnp.array([3, 1, 3]), 3)
    v = jnp.array([10.0, 20.0, 30.0])
    np.testing.assert_array_equal(rt.multi_get(v, idx), [30.0, 10.0, 30.0])
    assert not bool(rt.multi_out_of_range(v, idx))
    assert bool(rt.multi_out_of_range(v, rt.GrowArray(jnp.array([0, 2]), 2)))
    g = jax.grad(lambda v: jnp.sum(rt.multi_get(v, idx)))(v)
    np.testing.assert_array_equal(g, [1.0, 0.0, 2.0])


# ---- 0.7: fixed-size arrays, slices, `? :` (S6-S8) ----------------------------------


def test_fixed_size_arrays_hold_exactly_their_length():
    a = rt.array_full(3, jnp.zeros(2))
    assert int(a.n) == 3 and rt.capacity(a) == 3
    # A nested array[2] array[4] keeps the inner length too.
    g = rt.array_full(2, rt.array_full(4, 0.0))
    assert int(g.n) == 2 and [int(n) for n in g.buf.n] == [4, 4]
    src = rt.array_full(2, jnp.ones(2))
    _, wrong = rt.array_assign(a, src, exact=True)
    assert bool(wrong)
    _, grew_fine = rt.array_assign(a, src)
    assert not bool(grew_fine)
    _, ok = rt.array_assign(a, rt.array_full(3, jnp.ones(2)), exact=True)
    assert not bool(ok)
    # An element of a nested fixed array: its length is checked too.
    _, wrong = rt.array_set(g, 1, rt.array_full(3, 1.0), exact=True)
    assert bool(wrong)


def test_array_slices_read_and_write():
    a = rt.array_empty(5, 0.0)
    for x in [1.0, 2.0, 3.0, 4.0]:
        a, _ = rt.array_append(a, x)
    s = rt.array_slice(a, 2, 3)
    assert int(s.n) == 2 and list(map(float, s.buf)) == [2.0, 3.0]
    assert not bool(rt.slice_out_of_range(a, 2, 3))
    assert bool(rt.slice_out_of_range(a, 3, 5))  # past size(a) = 4
    assert not bool(rt.slice_out_of_range(a, 5, 4))  # empty: fine anywhere
    b, wrong = rt.array_set_slice(a, 2, 3, rt.array_full(2, 9.0))
    assert not bool(wrong)
    assert list(map(float, b.buf[: int(b.n)])) == [1.0, 9.0, 9.0, 4.0]
    _, wrong = rt.array_set_slice(a, 2, 3, rt.array_full(3, 9.0))
    assert bool(wrong)


def test_where_takes_either_branch_of_any_shape():
    assert float(rt.where(jnp.asarray(True), 1, 2.5)) == 1.0
    v = rt.where(jnp.asarray(False), jnp.zeros(2), jnp.ones(2))
    assert list(map(float, v)) == [1.0, 1.0]
    t = rt.where(jnp.asarray(True), (1.0, jnp.zeros(2)), (2.0, jnp.ones(2)))
    assert float(t[0]) == 1.0 and list(map(float, t[1])) == [0.0, 0.0]


def test_two_argument_crossprod():
    a = jnp.arange(6.0).reshape(3, 2)
    c = jnp.arange(9.0).reshape(3, 3)
    assert jnp.allclose(b.crossprod(a, c), a.T @ c)
    assert jnp.allclose(b.tcrossprod(a, a), a @ a.T)
    assert jnp.allclose(b.crossprod(a), a.T @ a)


def test_batched_products():
    # S10: one batched product each; capacities may differ, the padding past
    # the length never reaches an element, and the result has the first
    # array's length and capacity.
    from laplace_jax import builtins as b
    from laplace_jax import runtime as rt
    key = jax.random.key(0)
    a = jax.random.normal(key, (3, 2, 4))
    c = jax.random.normal(jax.random.fold_in(key, 1), (3, 4, 5))
    x = jax.random.normal(jax.random.fold_in(key, 2), (3, 4))
    pad = jnp.full((2, 4, 5), jnp.nan)
    ga, gc, gx = rt.GrowArray(a, 3), rt.GrowArray(jnp.concatenate([c, pad]), 3), rt.GrowArray(x, 3)
    out = b.batch_multiply(ga, gc)
    assert out.n == 3 and out.buf.shape == (3, 2, 5)
    both = b.batch_crossprod(gc, gc)
    assert both.buf.shape == (5, 5, 5)
    longer = b.batch_multiply(b.batch_transpose(gc), b.batch_transpose(ga))
    assert longer.n == 3 and longer.buf.shape == (5, 5, 2)
    for i in range(3):
        assert jnp.allclose(out.buf[i], a[i] @ c[i])
        assert jnp.allclose(b.batch_multiply(ga, c[0]).buf[i], a[i] @ c[0])
        assert jnp.allclose(b.batch_multiply(c[0].T, gc).buf[i], c[0].T @ c[i])
        assert jnp.allclose(b.batch_multiply(ga, gx).buf[i], a[i] @ x[i])
        assert jnp.allclose(both.buf[i], c[i].T @ c[i])
        assert jnp.allclose(longer.buf[i], c[i].T @ a[i].T)
    assert not bool(rt.lengths_differ(ga, gc))
    assert bool(rt.lengths_differ(ga, rt.GrowArray(c, 2)))


def test_a_fixed_arrays_length_stays_a_python_int():
    # `array[N]`: a target may size things by it and loop over it, which
    # JAX only differentiates with a static bound.
    from laplace_jax import runtime as rt

    def f(q):
        h = rt.array_full(3, rt.real(0.0))
        h = jax.lax.fori_loop(1, 4, lambda i, h: rt.array_set(h, i, i * q)[0], h)
        g, over = rt.array_fit(3, h, exact=True)
        s = rt.array_slice(g, 2, 3)
        for a in (rt.array_full(3, q), g, s):
            assert isinstance(a.n, int)
        return jax.lax.fori_loop(1, s.n + 1, lambda i, t: t + rt.array_get(s, i), 0.0)

    assert float(jax.jit(jax.grad(f))(1.5)) == 5.0
    # Writing outside it changes nothing, with a Python int index too.
    h = rt.array_full(2, rt.real(7.0))
    for i in (0, 3):
        assert bool(rt.out_of_range(h, i))
        assert rt.array_set(h, i, 1.0)[0].buf.tolist() == [7.0, 7.0]
    assert rt.array_set(h, 2, 1.0)[0].buf.tolist() == [7.0, 1.0]
    # A source of another length is still an overflow.
    assert bool(rt.array_fit(2, rt.array_full(3, rt.real(0.0)), exact=True)[1])
    assert bool(rt.array_fit(4, rt.array_full(3, rt.real(0.0)), exact=True)[1])


def test_checks_of_indices_bounds_and_division():
    v, m = jnp.zeros(3), jnp.zeros((2, 3))
    assert rt.outside(v, 3) is False and rt.outside(v, 4) is True and rt.outside(v, 0) is True
    assert rt.outside(m, 2, 3) is False and rt.outside(m, 3, 1) is True
    # A range is inclusive; an empty one is never outside; None: to the end.
    assert rt.outside(v, (2, 3)) is False and rt.outside(v, (2, 4)) is True
    assert rt.outside(v, (5, 4)) is False and rt.outside(v, (2, None)) is False
    assert bool(jax.jit(rt.outside)(v, 4)) and not bool(jax.jit(rt.outside)(v, 1))
    assert not rt.below(v, 0) and rt.below(v, 1) and rt.below(jnp.array([jnp.nan]), 0)
    assert not rt.above(v, 0) and rt.above(v, -1) and rt.above(jnp.nan, 0)
    # A constant zero is reported by the check, not a Python exception.
    assert rt.idiv(3, 0) == 0 and rt.imod(3, 0) == 3 and rt.is_zero(0)
    # A check counts only where its value is used.
    assert rt.all_of(True, False) is False
    assert not rt.all_of(jnp.asarray(False), True) and rt.all_of(jnp.asarray(True), True)
    err = rt.no_error()
    assert rt.fail(err, False, 100) is err and int(rt.fail(err, True, 100)) == 100


def test_builtins_take_integers():
    assert float(b.inv_logit(0)) == 0.5 and float(b.Phi(0)) == 0.5
