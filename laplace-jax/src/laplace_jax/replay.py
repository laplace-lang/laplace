"""Replaying recorded random numbers in a compiled kernel (JAX step 4).

The conformance test of the JAX backend (spec, section 10.2): the CPU
backend's interpreter records the random numbers one step draws, the value
each random built-in returned and then a `propose` step's accept uniform;
the compiled step is run on the same numbers and must reach the same state.
That checks the translation exactly, without identical random streams.

How: during replay the key is an integer, the index of the next draw.
`split(k)` gives `(k + 1, k)`, a random built-in called with key `k`
returns tape row `k` (in its own shape and type), and the accept test
reads row `k` of the key `finish` gets. The key is threaded through loops
and branches like a real key, so this works under `jit`, `lax.cond` and
`lax.while_loop`. It relies on the documented draw order: one key per call
that draws, split in program order, and the accept uniform last.
"""

from __future__ import annotations

import contextlib
import math
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from . import builtins as _b
from . import runtime as _rt
from .run import tuning_for

_RNG = tuple(n for n in _b.__all__ if n.endswith("_rng"))


@contextlib.contextmanager
def replaying(tape, stash: list):
    """Inside: random built-ins, `split` and the accept test read `tape`
    (rows of values, padded). `stash` gets how many rows the step used:
    the key `finish` was called with (the draws before the accept test),
    plus one for a `propose` step's accept uniform (`finish` runs the test
    for a `move` too, and ignores it; the CPU backend draws nothing
    there)."""
    real = {n: getattr(_b, n) for n in _RNG}
    real_split, real_mh, real_finish = _rt.split, _rt.mh_accept, _rt.finish

    def row(key):
        return lax.dynamic_index_in_dim(tape, key, axis=0, keepdims=False)

    def drawing(fn):
        def replayed(key, *args, **kwargs):
            out = jax.eval_shape(lambda k: fn(k, *args, **kwargs), jax.random.key(0))
            n = math.prod(out.shape)
            v = row(key)[:n].reshape(out.shape)
            if jnp.issubdtype(out.dtype, jnp.integer):
                v = jnp.round(v)
            return v.astype(out.dtype)

        return replayed

    def mh_accept(key, log_alpha):
        u = row(key)[0]
        nan = jnp.isnan(log_alpha)
        accepted = (~nan) & (jnp.log(u) < log_alpha)
        p = jnp.where(nan, 0.0, jnp.exp(jnp.minimum(log_alpha, 0.0)))
        return accepted, p

    def finish(key, state, t, *args, **kwargs):
        stash.append(key + (t.kind == 1).astype(key.dtype))
        return real_finish(key, state, t, *args, **kwargs)

    try:
        for n, fn in real.items():
            setattr(_b, n, drawing(fn))
        _rt.split = lambda key: (key + 1, key)
        _rt.mh_accept = mh_accept
        _rt.finish = finish
        yield
    finally:
        for n, fn in real.items():
            setattr(_b, n, fn)
        _rt.split, _rt.mh_accept, _rt.finish = real_split, real_mh, real_finish


def _pad(tapes: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    """Tapes (a list of draws, each a list of numbers) as one array
    `(tapes, rows, width)`, NaN-padded."""
    rows = max(1, max((len(t) for t in tapes), default=1))
    width = max(1, max((len(d) for t in tapes for d in t), default=1))
    out = np.full((len(tapes), rows, width), np.nan)
    for i, t in enumerate(tapes):
        for j, d in enumerate(t):
            out[i, j, : len(d)] = d
    return out


def run(
    kernel,
    logdensity_fn: Callable,
    position,
    *,
    init_tape: Sequence[Sequence[float]],
    step_tapes: Sequence[Sequence[Sequence[float]]],
    tuning: dict | None = None,
    is_warmup: int = 0,
):
    """`kernel.init` at `position` on `init_tape`, then one `kernel.step`
    per tape in `step_tapes`, chained, with fixed tuning (no adaptation).
    Each tape is a list of draws, each draw a flat list of numbers.

    Returns, per step, a dict: `q`, `lp`, `accept_prob`, `stats` (name ->
    value), `draws` (how many tape rows the step used) and `error` (the
    step's error code, 0: none)."""
    position = jnp.asarray(position, float)
    dim = position.shape[0]
    tun = tuning_for(kernel, dim, tuning)
    tapes = jnp.asarray(_pad([init_tape, *step_tapes]))

    @jax.jit
    def init(tape):
        stash: list = []
        with replaying(tape, stash):
            state, error = kernel.init(jnp.asarray(0), position, logdensity_fn, tun)
        return state, error

    @jax.jit
    def step(tape, state):
        stash: list = []
        with replaying(tape, stash):
            state, info = kernel.step(jnp.asarray(0), state, logdensity_fn, tun, is_warmup)
        return state, info, stash[0]

    state, error = init(tapes[0])
    if int(error) != 0:
        raise RuntimeError(f"init failed with error code {int(error)}")
    out = []
    for tape in tapes[1:]:
        state, info, used = step(tape, state)
        out.append({
            "q": np.asarray(state.q, dtype=np.float64),
            "lp": float(state.lp),
            "accept_prob": float(info.accept_prob),
            "stats": {k: float(v) for k, v in info.stats.items()},
            "draws": int(used),
            "error": int(info.error),
        })
    return out
