"""A `.lapsampler`'s `target { }` (JAX step 5): the transforms, the layout
of the unconstrained vector and the data. The comparison with the same
models in Stan is laplace-sample/tests/jax_targets.rs."""

import math
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import laplace_jax.runtime as rt
from laplace_jax.target import build, constrain


@pytest.mark.parametrize("lower,upper", [(None, None), (0.5, None), (None, 2.0), (-1.0, 3.0)])
def test_the_log_jacobian_is_the_transforms(lower, upper):
    u = jnp.array([-2.3, -0.1, 0.0, 0.7, 4.0])
    x, lj = constrain(u, lower, upper)
    dx = jax.vmap(jax.grad(lambda v: constrain(v[None], lower, upper)[0][0]))(u)
    np.testing.assert_allclose(lj, jnp.sum(jnp.log(jnp.abs(dx))), rtol=1e-12)
    if lower is not None:
        assert bool(jnp.all(x > lower))
    if upper is not None:
        assert bool(jnp.all(x < upper))


def test_far_out_the_bounds_hold_and_the_jacobian_is_finite():
    x, lj = constrain(jnp.array([-800.0, 800.0]), 0.0, 1.0)
    np.testing.assert_array_equal(x, [0.0, 1.0])
    assert np.isfinite(float(jax.grad(lambda u: constrain(u, 0.0, 1.0)[1])(jnp.array([40.0, -40.0]))[0]))


MODULE = '''
import jax.numpy as jnp
import laplace_jax.runtime as _rt

def f(n, m, g, a, B, v):
    # Records what it was given; the value is a function of everything.
    SEEN.append((n, m, g, a, B, v))
    return a + jnp.sum(B * jnp.arange(1.0, 7.0).reshape(2, 3)) + jnp.sum(v) + jnp.sum(m) + g.buf[2]

SEEN = []
TARGET = f
'''


def _config(tmp_path):
    p = tmp_path / "target.py"
    p.write_text(MODULE)
    return {
        "module": str(p),
        "data": {
            "n": {"kind": "int", "value": 3},
            "m": {"kind": "matrix", "value": [[1, 2], ["inf", 4]]},
            "g": {"kind": ["array", "int"], "value": [4, 5, 6]},
        },
        "parameters": [
            {"name": "a", "shape": [], "transform": {"kind": "bounds", "lower": None, "upper": None}},
            {"name": "B", "shape": [2, 3], "transform": {"kind": "bounds", "lower": None, "upper": None}},
            {"name": "v", "shape": [2], "transform": {"kind": "bounds", "lower": 0.0, "upper": None}},
        ],
        "args": [{"data": "n"}, {"data": "m"}, {"data": "g"}, {"param": 0}, {"param": 1}, {"param": 2}],
        "names": ["a", "B.1.1", "B.2.1", "B.1.2", "B.2.2", "B.1.3", "B.2.3", "v.1", "v.2"],
    }


def test_the_unconstrained_vector_is_stans_layout(tmp_path):
    cfg = _config(tmp_path)
    cfg["data"]["m"]["value"] = [[1, 2], [3, 4]]
    fn, names = build(cfg)
    assert names == cfg["names"]
    q = jnp.arange(9.0) / 10
    lp = fn(q)
    module = [m for k, m in sys.modules.items() if k.startswith("laplace_target_")][-1]
    n, m, g, a, B, v = module.SEEN[-1]
    # Ints stay Python ints (they may size things); an int array is a full
    # growable array.
    assert n == 3 and isinstance(n, int)
    assert isinstance(g, rt.GrowArray) and int(g.n) == 3 and g.buf.dtype == jnp.int64
    np.testing.assert_array_equal(m, [[1.0, 2.0], [3.0, 4.0]])
    # A matrix column by column.
    np.testing.assert_allclose(B, [[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    np.testing.assert_allclose(v, np.exp([0.7, 0.8]))
    want = 0.0 + np.sum(np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]]) * np.arange(1, 7).reshape(2, 3))
    want += np.exp(0.7) + np.exp(0.8) + 10 + 6 + (0.7 + 0.8)  # the Jacobian of v
    np.testing.assert_allclose(lp, want, rtol=1e-12)
    # Differentiable, through the transforms.
    g = jax.grad(fn)(q)
    np.testing.assert_allclose(g[7:], np.exp([0.7, 0.8]) + 1, rtol=1e-12)


def test_a_nan_log_density_is_minus_infinity(tmp_path):
    cfg = _config(tmp_path)
    cfg["data"]["m"]["value"] = [[1, 2], ["nan", 4]]
    fn, _ = build(cfg)
    assert float(fn(jnp.zeros(9))) == -math.inf
    # Infinite data stays infinite (here it makes the density +inf).
    cfg["data"]["m"]["value"] = [[1, 2], ["inf", 4]]
    fn, _ = build(cfg)
    assert float(fn(jnp.zeros(9))) == math.inf


def test_the_names_must_match_the_layout(tmp_path):
    cfg = _config(tmp_path)
    cfg["names"] = cfg["names"][:-1]
    with pytest.raises(ValueError, match="8 names for 9 parameters"):
        build(cfg)


BATCHED = '''
import jax.numpy as jnp

def prior(mu):
    return -0.5 * mu ** 2

def lik(X, y, k, mu):
    # Uses the rows of X, the elements of y and the unbatched k, in a sum
    # over the observations: what the N / n scaling assumes.
    return jnp.sum(-0.5 * (y - X[:, 0] * mu) ** 2 + k)

PRIOR = prior
LIKELIHOOD = lik
'''


def _batched(tmp_path, size, n=6):
    p = tmp_path / "batched.py"
    p.write_text(BATCHED)
    rng = np.random.default_rng(0)
    return {
        "module": str(p),
        "data": {
            "N": {"kind": "int", "value": n},
            "k": {"kind": "real", "value": 0.25},
            "X": {"kind": "matrix", "value": rng.normal(size=(n, 2)).tolist()},
            "y": {"kind": "vector", "value": rng.normal(size=n).tolist()},
        },
        "parameters": [{"name": "mu", "shape": [], "transform": {"kind": "bounds", "lower": 0.0, "upper": None}}],
        "args": [{"param": 0}],
        "names": ["mu"],
        "batch": {"size": size, "data_size": n, "vars": ["X", "y"],
                  "likelihood_args": [{"data": "X"}, {"data": "y"}, {"data": "k"}, {"param": 0}]},
    }


def _by_hand(cfg, q, rows):
    X = np.array(cfg["data"]["X"]["value"])[rows]
    y = np.array(cfg["data"]["y"]["value"])[rows]
    mu = np.exp(q)
    lik = np.sum(-0.5 * (y - X[:, 0] * mu) ** 2 + 0.25)
    return -0.5 * mu ** 2, lik, q  # prior, likelihood, log Jacobian


def test_a_batched_target_is_prior_plus_likelihood(tmp_path):
    from laplace_jax.target import BatchedTarget
    cfg = _batched(tmp_path, 2)
    t, names = build(cfg)
    assert isinstance(t, BatchedTarget) and names == ["mu"]
    assert (t.data_size, t.batch_size) == (6, 2)
    q = jnp.array([0.3])
    pr, lik, lj = _by_hand(cfg, 0.3, np.arange(6))
    np.testing.assert_allclose(t(q), pr + lik + lj, rtol=1e-12)
    # The estimate on the batch the key picks: the prior and the Jacobian
    # once, the likelihood scaled by N / n.
    key = jax.random.key(3)
    rows = np.asarray(t.indices(key))
    assert rows.shape == (2,)
    pr, lik, lj = _by_hand(cfg, 0.3, rows)
    fn = t.on_batch(key)
    assert (fn.data_size, fn.batch_size) == (6, 2)
    np.testing.assert_allclose(fn(q), pr + 3 * lik + lj, rtol=1e-12)
    # Differentiable.
    assert np.isfinite(float(jax.grad(fn)(q)[0]))


def test_the_whole_data_as_a_batch_is_exact(tmp_path):
    t, _ = build(_batched(tmp_path, 6))
    q = jnp.array([-0.4])
    for seed in range(3):
        fn = t.on_batch(jax.random.key(seed))
        np.testing.assert_allclose(fn(q), t(q), rtol=1e-14)


def test_the_estimate_is_unbiased(tmp_path):
    # With replacement, each row is drawn n times out of N on average:
    # the mean of the estimate over many batches is the full density.
    t, _ = build(_batched(tmp_path, 2))
    q = jnp.array([0.1])
    keys = jax.random.split(jax.random.key(0), 20000)
    est = jax.vmap(lambda k: t._estimate(q, t.indices(k)))(keys)
    se = float(jnp.std(est)) / np.sqrt(len(keys))
    assert abs(float(jnp.mean(est)) - float(t(q))) < 4 * se


def test_a_data_arrays_length_is_static():
    # `for (n in 1:size(group))` over a data array must have a static bound,
    # or JAX cannot differentiate the loop.
    from laplace_jax.target import _value
    a = _value(["array", "int"], [4, 5, 6])
    assert a.n == 3 and isinstance(a.n, int)

    def f(v):
        return jax.lax.fori_loop(0, a.n, lambda i, s: s + v[a.buf[i] - 4], 0.0)

    np.testing.assert_array_equal(jax.grad(f)(jnp.array([1.0, 2.0, 3.0])), [1.0, 1.0, 1.0])


def test_a_batched_arrays_length_is_static():
    # The batch of an array is as long as the batch, as a Python int: the
    # likelihood may loop over it and still be differentiated.
    from laplace_jax.target import _value, take
    y = _value(["array", "real"], [1.0, 2.0, 3.0])

    @jax.jit
    def grad(q, key):
        idx = jax.random.randint(key, (2,), 0, 3)

        def lp(q):
            d = take(y, idx)
            assert isinstance(d.n, int)
            return jax.lax.fori_loop(0, d.n, lambda i, t: t + q * d.buf[i], 0.0)

        return jax.grad(lp)(q)

    assert np.isfinite(float(grad(1.0, jax.random.key(0))))


# ---- S11: a batch kernel starts on a batch ------------------------------------


def _batch_kernel():
    """`kernel k : jax uses batches` as emitted, reduced to what `init` does:
    `lp` and `grad` at the start, and one more estimate in `init { }`."""
    import types

    from laplace_jax import runtime as rt

    def init(key, position, logdensity_fn, tuning):
        lp, grad = rt.evaluate(logdensity_fn, position, True)
        again, _ = rt.evaluate(logdensity_fn, position, True)
        return rt.KernelState(position, lp, grad, {"again": again}, rt.integer(0)), rt.no_error()

    return types.SimpleNamespace(
        KERNEL="k", SOURCE="k.lapis", USES_BATCHES=True, TUNING=(), STEP_SIZE=None, METRIC=None,
        METRIC_DENSE=False, STEP_OBJECTIVE=None, TARGET_ACCEPT=None, STATS=(),
        tuning_defaults=lambda dim: {}, init=init,
    )


def _start(target, dim=1, chains=3):
    from laplace_jax.run import Runner
    r = Runner(_batch_kernel(), target, chains, dim, seed=4, num_warmup=0, num_draws=1)
    return r.start(np.full((chains, dim), 0.3))[0]


def test_a_batch_kernel_starts_on_a_batch(tmp_path):
    t, _ = build(_batched(tmp_path, 2))

    def full(q):
        raise AssertionError("the full data was read")

    t._full = full
    state = _start(t)
    # The estimate on a batch of 2 rows, one of the 36 possible, with the
    # gradient of the same estimate; `init { }` reads the same batch.
    rows = jnp.array([[i, j] for i in range(6) for j in range(6)])
    q = jnp.array([0.3])
    lps, gs = jax.vmap(lambda r: jax.value_and_grad(lambda q: t._estimate(q, r))(q))(rows)
    for c in range(3):
        k = int(jnp.argmin(jnp.abs(lps - state.lp[c])))
        np.testing.assert_allclose(state.lp[c], lps[k], rtol=1e-12)
        np.testing.assert_allclose(state.grad[c], gs[k], rtol=1e-12)
    np.testing.assert_array_equal(state.fields["again"], state.lp)
    assert len({float(v) for v in state.lp}) > 1  # each chain has its own


def test_the_start_reads_n_observations_not_all():
    from laplace_jax.target import BatchedTarget
    seen = []

    def estimate(q, idx):
        seen.append(idx.shape)
        return -jnp.sum(q ** 2) - jnp.sum(idx) * 0.0

    # The full density overflows; the chain starts all the same.
    t = BatchedTarget(lambda q: jnp.sum(q) * jnp.inf, estimate, 1_000_000, 10)
    state = _start(t)
    assert seen and set(seen) == {(10,)}
    assert np.isfinite(np.asarray(state.lp)).all()


def test_a_start_that_is_not_finite_names_the_batch():
    from laplace_jax.run import ChainError
    from laplace_jax.target import BatchedTarget
    t = BatchedTarget(lambda q: jnp.sum(q), lambda q, idx: -jnp.inf * jnp.sum(q ** 2), 50, 10)
    with pytest.raises(ChainError, match="on a batch of 10 of 50 observations"):
        _start(t)


def test_array_data_is_read_from_its_file(tmp_path):
    """`--data` as `.npz` or `.npy` files: the same values as from JSON."""
    from laplace_jax.target import DataError
    cfg = _config(tmp_path)
    cfg["data"]["m"]["value"] = [[1, 2], [3, 4]]
    q = jnp.arange(9.0) / 10
    want = build(cfg)[0](q)
    m, g = np.array([[1, 2], [3, 4]], dtype=np.float32), np.array([4, 5, 6], dtype=np.int16)
    np.save(tmp_path / "m.npy", np.asfortranarray(m))
    np.savez_compressed(tmp_path / "d.npz", g=g)
    cfg["data"]["m"] = {"kind": "matrix", "file": str(tmp_path / "m.npy"), "key": None,
                        "lower": 1.0, "upper": None}
    cfg["data"]["g"] = {"kind": ["array", "int"], "file": str(tmp_path / "d.npz"), "key": "g",
                        "lower": None, "upper": 6.0}
    fn, _ = build(cfg)
    assert fn(q) == want
    module = [m for k, m in sys.modules.items() if k.startswith("laplace_target_")][-1]
    _, seen_m, seen_g, *_ = module.SEEN[-1]
    assert seen_m.dtype == jnp.float64
    # The length is static, as from JSON.
    assert isinstance(seen_g.n, int) and seen_g.buf.dtype == jnp.int64
    cfg["data"]["m"]["lower"] = 2.5
    with pytest.raises(DataError, match=r"`m`\[1, 1\] is 1.0, below its lower bound 2.5"):
        build(cfg)
    cfg["data"]["m"]["lower"] = None
    cfg["data"]["g"]["upper"] = 4.0
    with pytest.raises(DataError, match=r"`g`\[2\] is 5, above its upper bound 4.0"):
        build(cfg)


@pytest.mark.parametrize("kind,k,free", [
    ("simplex", 5, 4), ("ordered", 4, 4), ("positive_ordered", 4, 4), ("cholesky_factor_corr", 4, 6),
])
def test_the_constrained_types_log_jacobians(kind, k, free):
    """Against the determinant of the autodiff Jacobian of the values that
    determine the rest: a simplex's first K - 1, a factor's lower part."""
    from laplace_jax.target import free_size, parameter
    p = {"shape": [k, k] if "corr" in kind else [k], "transform": {"kind": kind}}
    assert free_size(p) == free
    u = jnp.array([0.4, -1.3, 2.1, 0.2, -0.6, 1.1])[:free]

    def independent(v):
        x = parameter(p, v, [])[0]
        if kind == "cholesky_factor_corr":
            return x[np.tril_indices(k, -1)]
        return x[:free]

    x, lj = parameter(p, u, [])
    np.testing.assert_allclose(lj, jnp.linalg.slogdet(jax.jacobian(independent)(u))[1], rtol=1e-12)
    if kind == "simplex":
        np.testing.assert_allclose(jnp.sum(x), 1.0, rtol=1e-14)
    elif kind == "cholesky_factor_corr":
        np.testing.assert_allclose(jnp.sum(x**2, axis=1), 1.0, rtol=1e-14)
        np.testing.assert_array_equal(jnp.triu(x, 1), 0.0)
    else:
        assert bool(jnp.all(jnp.diff(x) > 0))
    # Far out, finite values and gradients.
    far = 40.0 * jnp.sign(u)
    value, grad = jax.value_and_grad(lambda v: parameter(p, v, [])[1])(far)
    assert np.isfinite(float(value)) and bool(jnp.all(jnp.isfinite(grad)))


def test_offset_and_multiplier_read_earlier_parameters():
    from laplace_jax.target import parameter
    p = {"shape": [2], "transform": {
        "kind": "affine", "offset": ["-", {"param": 0}], "multiplier": ["+", ["*", {"param": 1}, 2.0], 1.0],
    }}
    u = jnp.array([1.0, -1.0])
    x, lj = parameter(p, u, [jnp.array(3.0), jnp.array(0.5)])
    np.testing.assert_allclose(x, [-1.0, -5.0])
    np.testing.assert_allclose(lj, 2 * math.log(2.0))
    # A multiplier that is not positive: no density there.
    for tau in (-0.5, -2.0):
        lj = parameter(p, u, [jnp.array(3.0), jnp.array(tau)])[1]
        assert not np.isfinite(float(lj)) and not float(lj) > 0


def test_data_sent_as_bytes_is_the_data(tmp_path):
    cfg = _batched(tmp_path, 2)
    q = jnp.array([0.3])
    want = float(build(cfg)[0](q))
    data = b""
    for name in ("X", "y"):
        d = cfg["data"][name]
        a = np.array(d["value"], dtype="<f8")
        cfg["data"][name] = {"kind": d["kind"], "at": len(data), "shape": list(a.shape)}
        data += a.tobytes()
    assert float(build(cfg, data)[0](q)) == want


CHECKED = """
import jax.numpy as jnp
import laplace_jax.runtime as _rt

def f(g, b):
    return -jnp.sum((b[g.buf - 1]) ** 2)

def _checked_f(_err, g, b):
    _err = _rt.fail(_err, _rt.multi_out_of_range(b, g), 100)
    return f(g, b), _err

TARGET = f
TARGET_CHECKED = _checked_f
SITES = {100: "m.lapis:2:3: `b`: index out of range"}
"""


def test_a_targets_own_checks_stop_the_run(tmp_path):
    from laplace_jax.run import ChainError, Runner
    from test_replay import _rwm
    p = tmp_path / "target.py"
    p.write_text(CHECKED)

    def target(g):
        return build({
            "module": str(p),
            "data": {"g": {"kind": ["array", "int"], "value": g}},
            "parameters": [{"name": "b", "shape": [2],
                            "transform": {"kind": "bounds", "lower": None, "upper": None}}],
            "args": [{"data": "g"}, {"param": 0}],
            "names": ["b.1", "b.2"],
        })[0]

    def start(g):
        r = Runner(_rwm(), target(g), 3, 2, seed=1, num_warmup=0, num_draws=1)
        return r.start(jnp.ones((3, 2)))

    start([1, 2, 1])
    with pytest.raises(ChainError, match="the target, chain 1: m.lapis:2:3: `b`: index"):
        start([1, 3, 1])
