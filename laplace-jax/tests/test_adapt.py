"""Warmup adaptation: the pieces, and the errors a step can cause."""

import types

import jax
import jax.numpy as jnp
import pytest

import laplace_jax.adapt as ad
import laplace_jax.runtime as rt
from laplace_jax.run import ChainError, sample


def test_stan_schedule():
    s = ad.stan_schedule(1000)
    assert (s.init_buffer, s.term_buffer, s.window_ends) == (75, 50, (100, 150, 250, 450, 950))
    assert ad.stan_schedule(10).window_ends == ()
    s = ad.stan_schedule(100)  # too short for the defaults: 15% / 75% / 10%
    assert (s.init_buffer, s.term_buffer, s.window_ends) == (15, 10, (90,))


def test_dual_averaging_matches_stans_first_steps():
    da = ad.da_start(1.0)
    da, eps = ad.da_update(da, 0.8 - 0.3)  # target 0.8, accept 0.3
    # x = log(10) - s_bar * sqrt(1) / 0.05, s_bar = 0.5 / 11
    assert float(eps) == pytest.approx(10.0 * jnp.exp(-(0.5 / 11) / 0.05))
    assert float(jnp.exp(da.x_bar)) == pytest.approx(float(eps))


def test_regularised_variance():
    w = ad.welford_start(2, False)
    for x in ([1.0, 2.0], [3.0, 2.0], [5.0, 8.0]):
        w = ad.welford_add(w, jnp.array(x), False)
    var = jnp.array([4.0, 12.0])
    want = 3 / 8 * var + 1e-3 * 5 / 8
    assert jnp.allclose(ad.welford_metric(w, False), want)
    wd = ad.welford_start(2, True)
    for x in ([1.0, 2.0], [3.0, 2.0], [5.0, 8.0]):
        wd = ad.welford_add(wd, jnp.array(x), True)
    assert jnp.allclose(jnp.diag(ad.welford_metric(wd, True)), want)


def _move_kernel(report_accept: bool):
    """A tiny hand-written module of the emitted shape: a move() step."""

    def tuning_defaults(dim):
        return {"eps": rt.real(0.5)}

    def init(key, position, logdensity_fn, tuning):
        q = rt.real(position)
        lp, grad = rt.evaluate(logdensity_fn, q, False)
        return rt.KernelState(q, lp, grad, {}, rt.integer(0)), rt.no_error()

    def step(key, state, logdensity_fn, tuning, is_warmup):
        key, k = rt.split(key)
        q_new = state.q + tuning["eps"] * jax.random.normal(k, state.q.shape)
        return rt.finish(
            key, state, rt.move(q_new), logdensity_fn,
            iteration=state.iteration + 1, fields={},
            stats={"accept": rt.real(0.5)},
            reported={"accept": rt.integer(1 if report_accept else 0)},
            uses_grad=False, evaluated=False,
        )

    return types.SimpleNamespace(
        KERNEL="mv", SOURCE="mv.lapkernel", STEP_SIZE="eps", METRIC=None,
        METRIC_DENSE=False, STEP_OBJECTIVE=rt.Objective("accept", 0.5, False, 1.0),
        tuning_defaults=tuning_defaults, init=init, step=step,
    )


def _ld(x):
    return -0.5 * jnp.sum(x * x)


def test_a_move_step_without_an_acceptance_stops_adaptation():
    with pytest.raises(ChainError, match=r"chain 1, iteration 1 \(warmup\).*no acceptance"):
        sample(_move_kernel(False), _ld, jnp.zeros((2, 3)), seed=1, num_warmup=10, num_draws=5)
    # Without adaptation, or with the statistic reported, it runs.
    sample(_move_kernel(False), _ld, jnp.zeros((2, 3)), seed=1, num_warmup=10, num_draws=5, adapt=False)
    r = sample(_move_kernel(True), _ld, jnp.zeros((2, 3)), seed=1, num_warmup=10, num_draws=5)
    assert r.tuning["eps"].shape == (2,)


def test_target_accept_override():
    k = _move_kernel(True)
    assert ad.adapter_for(k, 0.9).objective == rt.Objective("accept", 0.9, False, 1.0)
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        ad.adapter_for(k, 1.5)
    k.STEP_OBJECTIVE = rt.Objective("energy", 0.1, True, 0.25)
    with pytest.raises(ValueError, match="does not apply"):
        ad.adapter_for(k, 0.8)


def _stat_kernel(value, reported=True):
    """A propose() step reporting `energy = value(eps)`; adapted toward 0.1."""
    k = _move_kernel(True)

    def step(key, state, logdensity_fn, tuning, is_warmup):
        key, kk = rt.split(key)
        q_new = state.q + tuning["eps"] * jax.random.normal(kk, state.q.shape)
        return rt.finish(
            key, state, rt.propose(q_new, 0.0), logdensity_fn,
            iteration=state.iteration + 1, fields={},
            stats={"energy": rt.real(value(tuning["eps"]))},
            reported={"energy": rt.integer(1 if reported else 0)},
            uses_grad=False, evaluated=False,
        )

    k.step = step
    k.STEP_OBJECTIVE = rt.Objective("energy", 0.1, True, 0.25)
    return k


def test_a_statistic_objective_steers_the_step_size():
    # energy = eps^2: the target 0.1 is reached at eps = sqrt(0.1).
    r = sample(_stat_kernel(lambda e: e * e), _ld, jnp.zeros((4, 2)), seed=2,
               num_warmup=2000, num_draws=5)
    assert jnp.allclose(r.tuning["eps"], jnp.sqrt(0.1), rtol=0.1)


@pytest.mark.parametrize("value,reported,msg", [
    (lambda e: e, False, "did not report"),
    (lambda e: -e, True, "negative"),
])
def test_statistic_errors(value, reported, msg):
    with pytest.raises(ChainError, match=msg):
        sample(_stat_kernel(value, reported), _ld, jnp.zeros((2, 2)), seed=1,
               num_warmup=10, num_draws=5)


def test_ess_single_matches_blackjax():
    """BlackJAX's own values (laplace-sample/tests/fixtures/blackjax_ess.json),
    the ones Rust's `ess_single` is pinned to."""
    import json
    import pathlib

    fixture = pathlib.Path(__file__).parents[2] / "laplace-sample/tests/fixtures/blackjax_ess.json"
    cases = json.loads(fixture.read_text())["cases"]
    assert len(cases) >= 10
    for c in cases:
        got = float(ad.ess_single(jnp.asarray(c["x"])))
        assert got == pytest.approx(c["ess"], rel=1e-9), (c["phi"], c["n"])
    assert jnp.isnan(ad.ess_single(jnp.ones(10)))
    assert jnp.isnan(ad.ess_single(jnp.arange(3.0)))


def test_length_from_ess():
    k = jax.random.key(0)
    draws = jax.random.normal(k, (200, 3)).at[:, 2].set(1.0)  # a constant column is skipped
    taus = [200 / float(ad.ess_single(draws[:, j])) for j in range(2)]
    got = float(ad.length_from_ess(draws, 0.5, 0.4))
    assert got == pytest.approx(0.4 * 0.5 * sum(taus) / 2, rel=1e-12)
    assert jnp.isnan(ad.length_from_ess(jnp.ones((50, 2)), 0.5, 0.4))


def test_the_length_stage_is_the_last_tenth_of_warmup():
    assert ad.length_stage(1000, True) == 100 and ad.length_stage(1000, False) == 0
    assert ad.length_stage(25, True) == 3  # 2.5 rounds away from zero, as in Rust
    f = ad.schedule_flags(ad.stan_schedule(900), 1100, 100)
    collect = jnp.flatnonzero(f["collect"])
    assert collect[0] == 900 and collect[-1] == 999 and int(f["row"][950]) == 50
    assert jnp.flatnonzero(f["length_end"]).tolist() == [999]
    assert jnp.flatnonzero(f["last"]).tolist() == [899]
