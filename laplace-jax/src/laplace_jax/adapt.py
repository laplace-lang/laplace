"""Warmup adaptation of `@adapt(step_size)` and `@adapt(metric)` values.

The same algorithm as laplace-sample's `adapt.rs`, per chain, so a kernel
tunes itself the same way on both backends:

- the step size by Stan's dual averaging (same constants), toward the
  acceptance rate or a statistic the step reports;
- the metric from Stan's windowed warmup: an initial buffer, slow windows
  that double in length, a terminal buffer; at the end of each window the
  regularised variance (or covariance, for a `matrix[dim, dim]` metric) of
  that window's positions becomes the metric, and dual averaging restarts;
- at the last warmup iteration the averaged step size is installed. Nothing
  changes after warmup.

The schedule depends only on the number of warmup iterations, so it is
computed here in Python and handed to `lax.scan` as per-iteration flags.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import jax.numpy as jnp
import numpy as np

from .runtime import Objective, integer, real

GAMMA, KAPPA, T0 = 0.05, 0.75, 10.0


# ---- the schedule ----------------------------------------------------------------


class Schedule(NamedTuple):
    warmup: int
    init_buffer: int
    term_buffer: int
    #: The exclusive end of every slow window, increasing.
    window_ends: tuple


def stan_schedule(warmup: int, init: int = 75, term: int = 50, window: int = 25) -> Schedule:
    """Stan's windows, shrunk to 15% / 75% / 10% of warmup when it is too
    short for the defaults; under 20 warmup iterations, no metric windows."""
    if warmup < 20:
        return Schedule(warmup, warmup, 0, ())
    if init + window + term > warmup:
        init = int(0.15 * warmup)
        term = int(0.1 * warmup)
        window = warmup - (init + term)
    end = warmup - term
    ends, start, size = [], init, window
    while start < end:
        stop = start + size
        if stop + 2 * size > end:  # the next window would not fit: stretch
            stop = end
        ends.append(stop)
        start = stop
        size *= 2
    return Schedule(warmup, init, term, tuple(ends))


def schedule_flags(s: Schedule, total: int) -> dict:
    """Per iteration `0..total`: adapting at all, collecting positions for the
    metric, closing a window, and the last warmup iteration."""
    it = np.arange(total)
    return {
        "active": jnp.asarray(it < s.warmup),
        "slow": jnp.asarray((it >= s.init_buffer) & (it < s.warmup - s.term_buffer)),
        "ends": jnp.asarray(np.isin(it + 1, np.array(s.window_ends, dtype=np.int64))),
        "last": jnp.asarray(it + 1 == s.warmup),
    }


# ---- the adapter's state -------------------------------------------------------------


class DualAveraging(NamedTuple):
    mu: Any
    counter: Any
    s_bar: Any
    x_bar: Any


def da_start(step) -> DualAveraging:
    return DualAveraging(jnp.log(10.0 * real(step)), real(0.0), real(0.0), real(0.0))


def da_update(da: DualAveraging, error):
    """One error (positive: the step is too large); the next step size."""
    counter = da.counter + 1.0
    eta = 1.0 / (counter + T0)
    s_bar = (1.0 - eta) * da.s_bar + eta * error
    x = da.mu - s_bar * jnp.sqrt(counter) / GAMMA
    x_eta = counter ** (-KAPPA)
    x_bar = (1.0 - x_eta) * da.x_bar + x_eta * x
    return DualAveraging(da.mu, counter, s_bar, x_bar), jnp.exp(x)


class Welford(NamedTuple):
    n: Any
    mean: Any
    m2: Any  # a vector, or a matrix for a dense metric


def welford_start(dim: int, dense: bool) -> Welford:
    m2 = jnp.zeros((dim, dim)) if dense else jnp.zeros(dim)
    return Welford(real(0.0), jnp.zeros(dim), m2)


def welford_add(w: Welford, x, dense: bool) -> Welford:
    n = w.n + 1.0
    delta = x - w.mean
    mean = w.mean + delta / n
    m2 = w.m2 + (jnp.outer(delta, x - mean) if dense else delta * (x - mean))
    return Welford(n, mean, m2)


def welford_metric(w: Welford, dense: bool):
    """Stan's regularised estimate: `n/(n+5) * var + 1e-3 * 5/(n+5)`."""
    n = w.n
    cov = w.m2 / (n - 1.0)
    if dense:
        cov = 0.5 * (cov + cov.T)
        return cov * (n / (n + 5.0)) + jnp.eye(cov.shape[0]) * (1e-3 * (5.0 / (n + 5.0)))
    return (n / (n + 5.0)) * cov + 1e-3 * (5.0 / (n + 5.0))


class AdaptState(NamedTuple):
    da: DualAveraging
    welford: Welford
    #: The adapted tuning values by name; merged over the fixed ones before
    #: every step.
    values: dict


# ---- the adapter -----------------------------------------------------------------------


class Adapter(NamedTuple):
    """What to adapt, read off an emitted kernel module."""

    step_size: Optional[str]
    metric: Optional[str]
    dense: bool
    objective: Optional[Objective]

    @property
    def any(self) -> bool:
        return self.step_size is not None or self.metric is not None


def adapter_for(kernel, target_accept: Optional[float] = None) -> Adapter:
    """The kernel's adaptation; `target_accept` replaces the acceptance
    target (keeping the tag's gain), as `adapt(k, target_accept = ...)`."""
    objective = kernel.STEP_OBJECTIVE
    if target_accept is not None:
        if not 0.0 < target_accept < 1.0:
            raise ValueError(f"target_accept must be in (0, 1), got {target_accept}")
        if objective is not None and objective.stat != "accept":
            raise ValueError(
                f"target_accept does not apply: {kernel.KERNEL} adapts its step size toward "
                f'stat("{objective.stat}"), not the acceptance rate; its target is set by '
                "the kernel's @adapt(step_size, ...) tag"
            )
        gain = 1.0 if objective is None else objective.gain
        objective = Objective("accept", float(target_accept), False, gain)
    return Adapter(kernel.STEP_SIZE, kernel.METRIC, bool(kernel.METRIC_DENSE), objective)


def start(a: Adapter, tuning: dict, dim: int) -> AdaptState:
    values = {}
    if a.step_size is not None:
        values[a.step_size] = real(tuning[a.step_size])
    if a.metric is not None:
        values[a.metric] = real(tuning[a.metric])
    step = tuning[a.step_size] if a.step_size is not None else 1.0
    return AdaptState(da_start(step), welford_start(dim, a.dense), values)


def _select(flag, new, old):
    import jax

    return jax.tree_util.tree_map(lambda n, o: jnp.where(flag, n, o), new, old)


def update(a: Adapter, s: AdaptState, flags: dict, q, info):
    """After one step: `(next AdaptState, error code)`. Does nothing (and
    reports nothing) outside warmup."""
    da, w, values = s.da, s.welford, dict(s.values)
    error = integer(0)
    if a.step_size is not None:
        o = a.objective
        if o.stat == "accept":
            acc = jnp.where(jnp.isnan(info.accept_prob), 0.0, jnp.clip(info.accept_prob, 0.0, 1.0))
            err = o.gain * (o.target - acc)
            error = jnp.where(info.accept_reported, 0, 2)
        else:
            v = info.stats[o.stat]
            r = jnp.log(jnp.maximum(v, 0.0) / o.target)
            r = jnp.clip(r if o.increases else -r, -1.0, 1.0)
            err = o.gain * jnp.where(jnp.isfinite(v), r, 1.0)
            reported = info.reported[o.stat]
            error = jnp.where(~reported, 3, jnp.where(jnp.isfinite(v) & (v < 0), 4, 0))
        da, step = da_update(da, err)
        values[a.step_size] = step
    if a.metric is not None:
        w = _select(flags["slow"], welford_add(w, q, a.dense), w)
        ends = flags["ends"]
        values[a.metric] = jnp.where(ends, welford_metric(w, a.dense), values[a.metric])
        w = _select(ends, welford_start(q.shape[0], a.dense), w)
        if a.step_size is not None:
            # Stan restarts dual averaging around the current step.
            da = _select(ends, da_start(values[a.step_size]), da)
    if a.step_size is not None:
        values[a.step_size] = jnp.where(flags["last"], jnp.exp(da.x_bar), values[a.step_size])
    new = AdaptState(da, w, values)
    active = flags["active"]
    return _select(active, new, s), jnp.where(active, error, 0).astype(int)
