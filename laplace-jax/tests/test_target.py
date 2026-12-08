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
            {"name": "a", "shape": [], "lower": None, "upper": None},
            {"name": "B", "shape": [2, 3], "lower": None, "upper": None},
            {"name": "v", "shape": [2], "lower": 0.0, "upper": None},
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
