"""float32: an opt-in the kernel declares (`kernel k : jax(float32)`) and the
run asks for (`laplace_jax.use_precision`)."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import laplace_jax
import laplace_jax.runtime as rt
from laplace_jax.run import PrecisionError, random_inits, sample


@pytest.fixture
def float32():
    laplace_jax.use_precision("float32")
    yield
    laplace_jax.use_precision("float64")


def _rwm(precisions):
    """A random-walk kernel of the emitted shape."""

    def tuning_defaults(dim):
        return {"eps": rt.real(0.9)}

    def init(key, position, logdensity_fn, tuning):
        q = rt.real(position)
        lp, grad = rt.evaluate(logdensity_fn, q, False)
        return rt.KernelState(q, lp, grad, {}, rt.integer(0)), rt.no_error()

    def step(key, state, logdensity_fn, tuning, is_warmup):
        key, k = rt.split(key)
        q_new = state.q + tuning["eps"] * jax.random.normal(k, state.q.shape)
        return rt.finish(
            key, state, rt.propose(q_new, 0.0), logdensity_fn,
            iteration=state.iteration + 1, fields={}, stats={},
            uses_grad=False, evaluated=False,
        )

    return types.SimpleNamespace(
        KERNEL="rw", SOURCE="rw.lapis", STEP_SIZE=None, METRIC=None,
        METRIC_DENSE=False, STEP_OBJECTIVE=None, PRECISIONS=precisions,
        tuning_defaults=tuning_defaults, init=init, step=step,
    )


def test_the_default_is_float64():
    assert laplace_jax.precision() == "float64"
    with pytest.raises(ValueError, match="float64, float32"):
        laplace_jax.use_precision("float16")


def test_a_kernel_must_allow_float32(float32):
    with pytest.raises(PrecisionError, match=r"runs in float64 only.*jax\(float32\)"):
        sample(_rwm(("float64",)), lambda x: -0.5 * jnp.sum(x * x), jnp.zeros((2, 2)),
               seed=1, num_warmup=0, num_draws=5, adapt=False)


def test_a_float32_run_is_float32_throughout(float32):
    sd = np.array([1.0, 3.0])  # numpy float64: becomes float32 at trace time
    ld = lambda x: -0.5 * jnp.sum((x / sd) ** 2)
    r = sample(_rwm(("float64", "float32")), ld, random_inits(jax.random.key(0), 256, 2),
               seed=2, num_warmup=200, num_draws=800, adapt=False)
    assert r.draws.dtype == jnp.float32 and r.lp.dtype == jnp.float32
    assert r.counts.dtype == jnp.int32
    d = np.asarray(r.draws).reshape(-1, 2)
    assert np.allclose(d.mean(0), 0, atol=0.15)
    assert np.allclose(d.std(0), sd, rtol=0.1)
    # Back in float64, with a target built after the switch: JAX caches a
    # NumPy array's device copy, in the dtype of its first use.
    laplace_jax.use_precision("float64")
    sd64 = np.array([1.0, 3.0])
    ld64 = lambda x: -0.5 * jnp.sum((x / sd64) ** 2)
    r = sample(_rwm(("float64", "float32")), ld64, random_inits(jax.random.key(0), 4, 2),
               seed=2, num_warmup=0, num_draws=5, adapt=False)
    assert r.draws.dtype == jnp.float64


def test_checked_identities_allow_float32_rounding():
    # A softmax sums to 1 only to rounding, which in float32 is more than
    # Stan's 1e-8: it was refused as "not a simplex" (a density of -inf).
    from laplace_jax import builtins as b
    x = jnp.array([1.307243505790674, 0.991182915671565, -0.22532126354084125], jnp.float32)
    for theta in (jax.nn.softmax(x), jax.nn.softmax(-x), jax.nn.softmax(3 * x)):
        assert np.isfinite(float(b.categorical_lpmf(2, theta)))
    assert not np.isfinite(float(b.categorical_lpmf(2, jnp.array([0.5, 0.4, 0.0], jnp.float32))))
    m = jnp.array([[2.0, 1.0], [1.0 + 2e-7, 3.0]], jnp.float32)
    assert np.isfinite(float(b.log_determinant_spd(m)))
