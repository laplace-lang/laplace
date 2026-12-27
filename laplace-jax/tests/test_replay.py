"""Replayed random numbers and per-chain targets (JAX step 4). The
end-to-end conformance test, the CPU backend's recorded draws replayed in
every compiled kernel, is laplace-sample/tests/jax_conformance.rs."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import laplace_jax
import laplace_jax.builtins as b
import laplace_jax.runtime as rt
from laplace_jax import replay
from laplace_jax.run import sample


def _rwm(draws_in_a_loop: bool = False):
    """A hand-written module of the emitted shape: random-walk Metropolis,
    its random numbers through `rt.split` and `b.*_rng` as emitted code
    calls them (attribute lookups, so replay can stand in for them)."""

    def tuning_defaults(dim):
        return {"eps": rt.real(0.5)}

    def init(key, position, logdensity_fn, tuning):
        q = rt.real(position)
        lp, grad = rt.evaluate(logdensity_fn, q, False)
        return rt.KernelState(q, lp, grad, {}, rt.integer(0)), rt.no_error()

    def step(key, state, logdensity_fn, tuning, is_warmup):
        if draws_in_a_loop:
            # One uniform per coordinate inside a fori_loop, the key carried.
            def body(i, c):
                key, q = c
                key, k = rt.split(key)
                return key, q.at[i].add(tuning["eps"] * (b.uniform_rng(k, -1.0, 1.0)))

            key, q_new = jax.lax.fori_loop(0, state.q.shape[0], body, (key, state.q))
        else:
            key, k = rt.split(key)
            q_new = state.q + tuning["eps"] * b.normal_rng(k, jnp.zeros_like(state.q), 1.0)
        return rt.finish(
            key, state, rt.propose(q_new, 0.0), logdensity_fn,
            iteration=state.iteration + 1, fields={}, stats={},
            uses_grad=False, evaluated=False,
        )

    return types.SimpleNamespace(
        KERNEL="rw", SOURCE="rw.lapis", STEP_SIZE="eps", METRIC=None,
        METRIC_DENSE=False, STEP_OBJECTIVE=rt.Objective("accept", 0.3, False, 1.0),
        tuning_defaults=tuning_defaults, init=init, step=step,
    )


def _ld(x):
    return -0.5 * jnp.sum(x * x)


def test_a_replayed_step_uses_the_tape_exactly():
    q0 = np.array([0.5, -1.0, 2.0])
    z = [0.3, -0.7, 1.1]
    # Step 1 accepts (u tiny), step 2 rejects (u just below 1, uphill).
    tapes = [[z, [1e-300]], [[2.0, 2.0, 2.0], [1 - 1e-16]]]
    out = replay.run(_rwm(), _ld, q0, init_tape=[], step_tapes=tapes)
    q1 = q0 + 0.5 * np.array(z)
    np.testing.assert_array_equal(out[0]["q"], q1)
    np.testing.assert_array_equal(out[1]["q"], q1)  # rejected
    assert [s["draws"] for s in out] == [2, 2]
    lp_prop = -0.5 * np.sum((q1 + 1.0) ** 2)
    assert out[1]["accept_prob"] == pytest.approx(np.exp(lp_prop + 0.5 * np.sum(q1**2)))
    # The random functions are themselves again afterwards.
    assert b.normal_rng.__name__ == "normal_rng" and rt.split.__name__ == "split"


def test_replay_threads_the_key_through_loops():
    q0 = np.zeros(3)
    tape = [[0.2], [-0.4], [0.6], [1e-300]]
    out = replay.run(_rwm(draws_in_a_loop=True), _ld, q0, init_tape=[], step_tapes=[tape])
    np.testing.assert_allclose(out[0]["q"], [0.1, -0.2, 0.3])
    assert out[0]["draws"] == 4


def test_a_per_chain_target_gives_each_chain_its_own():
    means = jnp.array([-3.0, 0.0, 4.0])

    @laplace_jax.per_chain
    def ld(x, chain):
        return -0.5 * jnp.sum((x - means[chain]) ** 2)

    r = sample(_rwm(), ld, jnp.zeros((3, 2)), seed=2, num_warmup=300, num_draws=3000)
    got = np.asarray(r.draws).mean(axis=(1, 2))
    np.testing.assert_allclose(got, means, atol=0.25)


def test_a_padded_block_is_the_same_run():
    """`block` compiles for a fixed number of iterations: however a run is
    cut, its draws and last state are the same, and they are those of the
    exact length (up to rounding: it is another program)."""
    from laplace_jax.run import Runner

    ld = lambda x: -0.5 * jnp.sum(x * x)  # noqa: E731

    def run(lengths, block):
        r = Runner(_rwm(), ld, 2, 2, seed=5, num_warmup=7, num_draws=9)
        carry, at, out = r.start(jnp.zeros((2, 2))), 0, []
        for n in lengths:
            warm = at < 7
            carry, x = r.advance(carry, at, n, record=not warm, block=block)
            at += n
            if not warm:
                out.append(np.asarray(x[0])[:, :n])
        return np.concatenate(out, axis=1), np.asarray(carry[0].q)

    want = run([7, 9], 10)
    for lengths in ([4, 3, 9], [1, 6, 5, 4], [7, 1, 8]):
        for a, b in zip(want, run(lengths, 10)):
            np.testing.assert_array_equal(a, b)
    for other in (run([7, 9], None), run([4, 3, 4, 4, 1], 4)):
        for a, b in zip(want, other):
            np.testing.assert_allclose(a, b, rtol=1e-12)
