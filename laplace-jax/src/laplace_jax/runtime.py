"""What every emitted kernel step shares.

An emitted module's `step` runs the kernel's own statements, which end in
`propose(...)` or `move(...)`. Those record a `Terminal`; `finish` then does
what the Rust runtime does after the interpreter returns (laplace-sample,
`lapkernel/kernel.rs`): evaluate the target at the new point unless the
kernel already did, run the Metropolis-Hastings test for `propose`, and
build the next `KernelState`.

Errors that the Rust backend raises in the middle of a step (a `move()` to
a point where the density is not finite) cannot be raised inside `jit`.
They are recorded as a code in `StepInfo.error` and raised by the runner
after the run, naming the chain and the iteration (see `ERRORS`).
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax import lax

from ._version import require  # noqa: F401  (emitted modules call _rt.require)

NAN = jnp.nan

#: `StepInfo.error` codes, and what the runner says about them.
ERRORS = {
    1: "move() to a point where the log density is not finite",
    2: "the step reported no acceptance probability, which @adapt(step_size) needs "
    "on every warmup step: a step ending in move() reports one with "
    'stat("accept", a)',
    3: "the step did not report the statistic @adapt(step_size, stat = ...) adapts "
    "toward, which it needs on every warmup step",
    4: "the statistic @adapt(step_size, stat = ...) adapts toward is negative: a "
    "statistic adapted on ln(stat / target) must be >= 0 (report |x| or x^2)",
}


class KernelState(NamedTuple):
    """A chain's state between steps: the position, its log density and
    gradient (zeros if the kernel never reads `grad`), the kernel's own
    `state { }` fields by name, and the number of steps taken."""

    q: Any
    lp: Any
    grad: Any
    fields: dict
    iteration: Any


class StepInfo(NamedTuple):
    """What one step reports. `accept_prob` is the Metropolis-Hastings
    acceptance probability of a `propose()` step, or a `move()` step's own
    `stat("accept", ...)` (NaN if it reports none). `stats` holds every
    statistic the kernel can report, NaN when this step did not set it."""

    accept_prob: Any
    accepted: Any
    stats: dict
    error: Any
    #: Whether the step reported each statistic (a reported NaN is not a
    #: missing one), and whether `accept_prob` is there at all: always for
    #: `propose`, for `move` only with `stat("accept", a)`.
    reported: dict
    accept_reported: Any


class Terminal(NamedTuple):
    """How a step ended. `kind`: 0 not yet, 1 `propose`, 2 `move`. `lp` and
    `grad` are the target at `q` when the kernel evaluated it itself."""

    kind: Any
    q: Any
    corr: Any
    lp: Any
    grad: Any


class Context(NamedTuple):
    """The context values a kernel's functions read (`dim` is a Python int,
    so it can size arrays)."""

    q: Any
    lp: Any
    grad: Any
    dim: int
    metric: Any
    is_warmup: Any
    iteration: Any
    logdensity_fn: Callable


class Objective(NamedTuple):
    """What `@adapt(step_size, ...)` steers toward: `stat` is `"accept"`
    (the acceptance probability) or a statistic the step reports; `increases`
    says it grows with the step size; `gain` scales the dual-averaging
    error."""

    stat: str
    target: float
    increases: bool
    gain: float


class TuningSpec(NamedTuple):
    """A tuning value as declared: its name, its kind (`int`, `real`,
    `vector`, `matrix`) and its `@adapt(...)` tag, if any."""

    name: str
    kind: str
    adapt: Optional[str] = None


# ---- values -------------------------------------------------------------------


def f64(x):
    """A real (or a vector or matrix of reals)."""
    return jnp.asarray(x, dtype=jnp.float64)


def i64(x):
    """An int."""
    return jnp.asarray(x, dtype=jnp.int64)


def static_int(x) -> int:
    """An int that sizes things: a Python int, fixed for the run."""
    return int(x)


def i(b):
    """A comparison or logical result as an int, 1 or 0."""
    return jnp.asarray(b, dtype=jnp.int64)


def truthy(x):
    """A condition: any nonzero value is true."""
    return jnp.asarray(x) != 0


def not_(x):
    return i(jnp.asarray(x) == 0)


def and_(a, b):
    return i(truthy(a) & truthy(b))


def or_(a, b):
    return i(truthy(a) | truthy(b))


def idiv(a, b):
    """Integer division rounding toward zero, as in Stan and Rust (Python's
    `//` rounds down). Python ints stay Python ints, so sizes stay static."""
    if isinstance(a, int) and isinstance(b, int):
        q = abs(a) // abs(b)
        return q if (a >= 0) == (b >= 0) else -q
    return lax.div(i64(a), i64(b))


def imod(a, b):
    """The remainder of `idiv`: it has the sign of `a`."""
    if isinstance(a, int) and isinstance(b, int):
        return a - b * idiv(a, b)
    return lax.rem(i64(a), i64(b))


def split(key):
    """`key, sub = split(key)`: a fresh key for one call that draws."""
    return jax.random.split(key)


# ---- the target -----------------------------------------------------------------


def evaluate(logdensity_fn, x, with_grad: bool):
    """The log density at `x`, and its gradient when the kernel reads one
    (zeros otherwise)."""
    if with_grad:
        return jax.value_and_grad(logdensity_fn)(x)
    return logdensity_fn(x), jnp.zeros_like(x)


# ---- the end of a step ------------------------------------------------------------


def no_terminal(q):
    return Terminal(i64(0), q, f64(0.0), f64(NAN), jnp.zeros_like(q))


def propose(q_new, log_correction, lp=None, grad=None):
    """`propose(q_new, log_correction)`; `lp`/`grad` when the kernel already
    evaluated the target at `q_new`."""
    return Terminal(
        i64(1),
        f64(q_new),
        f64(log_correction),
        f64(NAN) if lp is None else f64(lp),
        jnp.zeros_like(q_new) if grad is None else f64(grad),
    )


def move(q_new, lp=None, grad=None):
    """`move(q_new)`."""
    return Terminal(
        i64(2),
        f64(q_new),
        f64(0.0),
        f64(NAN) if lp is None else f64(lp),
        jnp.zeros_like(q_new) if grad is None else f64(grad),
    )


def mh_accept(key, log_alpha):
    """Accept with probability min(1, exp(log_alpha)); one uniform, always.
    NaN never accepts. As laplace-sample's `mh_accept`."""
    u = jax.random.uniform(key, dtype=jnp.float64)
    nan = jnp.isnan(log_alpha)
    accepted = (~nan) & (jnp.log(u) < log_alpha)
    p = jnp.where(nan, 0.0, jnp.exp(jnp.minimum(log_alpha, 0.0)))
    return accepted, p


def finish(
    key,
    state: KernelState,
    t: Terminal,
    logdensity_fn,
    *,
    iteration,
    fields: dict,
    stats: dict,
    uses_grad: bool,
    evaluated: bool,
    reported: Optional[dict] = None,
):
    """The end of a step: the target at `t.q` (unless `evaluated`: every
    `propose`/`move` in the kernel passed it on), the accept test for
    `propose`, and the next state."""
    if evaluated:
        lp_new, g_new = t.lp, t.grad
    else:
        lp_new, g_new = evaluate(logdensity_fn, t.q, uses_grad)
    is_propose = t.kind == 1
    log_alpha = jnp.where(lp_new == -jnp.inf, -jnp.inf, lp_new - state.lp + t.corr)
    accepted_mh, p_mh = mh_accept(key, log_alpha)
    accepted = jnp.where(is_propose, accepted_mh, True)
    reported = {k: jnp.asarray(v) != 0 for k, v in (reported or {}).items()}
    accept_prob = jnp.where(is_propose, p_mh, stats.get("accept", f64(NAN)))
    accept_reported = is_propose | reported.get("accept", jnp.asarray(False))
    error = jnp.where((~is_propose) & (~jnp.isfinite(lp_new)), 1, 0).astype(jnp.int64)
    new = KernelState(
        q=jnp.where(accepted, t.q, state.q),
        lp=jnp.where(accepted, lp_new, state.lp),
        grad=jnp.where(accepted, g_new, state.grad),
        fields=fields,
        iteration=iteration,
    )
    return new, StepInfo(accept_prob, accepted, stats, error, reported, accept_reported)
