"""What every emitted kernel step shares.

An emitted module's `step` runs the kernel's own statements, which end in
`propose(...)` or `move(...)`. Those record a `Terminal`; `finish` then does
what the Rust runtime does after the interpreter returns (laplace-sample,
`lapis/kernel.rs`): evaluate the target at the new point unless the
kernel already did, run the Metropolis-Hastings test for `propose`, and
build the next `KernelState`.

Errors that the Rust backend raises in the middle of a step (a `move()` to
a point where the density is not finite, an array index out of range)
cannot be raised inside `jit`. They are recorded as a code in
`StepInfo.error` and raised by the runner after the run, naming the chain
and the iteration. Codes below 100 are the runtime's (`ERRORS`); from 100
on they are one place in the kernel each, explained by the emitted
module's `SITES`. The first error in a step is the one kept, as the Rust
backend stops at the first.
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
    #: Evaluations of the target this step really made: gradients
    #: (with their density), density only, Hessians (or Hessian-vector
    #: products), as `int64[3]`.
    counts: Any


class Terminal(NamedTuple):
    """How a step ended. `kind`: 0 not yet, 1 `propose`, 2 `move`. `lp` and
    `grad` are the target at `q` when the kernel evaluated it itself."""

    kind: Any
    q: Any
    corr: Any
    lp: Any
    grad: Any
    #: The Hessian at `q`, for kernels that keep the one at the current
    #: point (NaN when not known); else None.
    hess: Any = None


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

    # JAX step 9: a `uses batches` kernel's batch context.
    @property
    def data_size(self) -> int:
        return self.logdensity_fn.data_size

    @property
    def batch_size(self) -> int:
        return self.logdensity_fn.batch_size


class GrowArray(NamedTuple):
    """A growable array, `array[<= N] T`: a buffer of `N` elements (every
    leaf of `buf` has a leading axis of length `N`, so the elements may be
    vectors, tuples or arrays themselves) and the current length `n`.
    Elements past `n` are never read.

    Where the length is fixed for the run (a target's data, `array[N]`),
    `n` is a Python int, so it can size things and bound a loop that is
    differentiated."""

    buf: Any
    n: Any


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


def real(x):
    """A real (or a vector or matrix of reals)."""
    return jnp.asarray(x, dtype=float)


def integer(x):
    """An int."""
    return jnp.asarray(x, dtype=int)


def static_int(x) -> int:
    """An int that sizes things: a Python int, fixed for the run."""
    return int(x)


def i(b):
    """A comparison or logical result as an int, 1 or 0."""
    return jnp.asarray(b, dtype=int)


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
    `//` rounds down). Python ints stay Python ints, so sizes stay static.
    Dividing by zero is reported by the check before it (`is_zero`)."""
    if isinstance(a, int) and isinstance(b, int):
        if b == 0:
            return 0
        q = abs(a) // abs(b)
        return q if (a >= 0) == (b >= 0) else -q
    return lax.div(integer(a), integer(b))


def imod(a, b):
    """The remainder of `idiv`: it has the sign of `a`."""
    if isinstance(a, int) and isinstance(b, int):
        return a - b * idiv(a, b)
    return lax.rem(integer(a), integer(b))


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


# ---- counting evaluations ----------------------------------------------------------

#: `counts` positions.
GRAD, LOGP, HESS = 0, 1, 2

_COUNTED = {
    "log_density": LOGP,
    "log_density_grad": GRAD,
    "log_density_hessian": HESS,
    "hessian_vector": HESS,
}


def no_counts():
    return jnp.zeros(3, int)


def counted(name: str, n, logdensity_fn, *args, **known):
    """The built-in `name` on the target, and the counts `n` plus what it
    evaluated. `leapfrog` costs one gradient per step it takes (it stops
    early where the density is not finite), and one more at its start
    unless `known` gives the target there (`lp0`, `g0`)."""
    from . import builtins as _b

    if name == "leapfrog":
        out, k = _b._leapfrog_steps(logdensity_fn, *args, **known)
        return out, n.at[GRAD].add(k + (0 if "g0" in known else 1))
    return getattr(_b, name)(logdensity_fn, *args), n.at[_COUNTED[name]].add(1)


# ---- the end of a step ------------------------------------------------------------


def no_hess(like):
    """A Hessian not known: NaN, shaped like `like`."""
    return jnp.full_like(like, NAN)


def no_terminal(q, hess=None):
    return Terminal(integer(0), q, real(0.0), real(NAN), jnp.zeros_like(q),
                    None if hess is None else no_hess(hess))


def propose(q_new, log_correction, lp=None, grad=None, hess=None):
    """`propose(q_new, log_correction)`; `lp`/`grad` (and `hess`) when the
    kernel already evaluated the target at `q_new`."""
    return Terminal(
        integer(1),
        real(q_new),
        real(log_correction),
        real(NAN) if lp is None else real(lp),
        jnp.zeros_like(q_new) if grad is None else real(grad),
        None if hess is None else real(hess),
    )


def move(q_new, lp=None, grad=None, hess=None):
    """`move(q_new)`."""
    return Terminal(
        integer(2),
        real(q_new),
        real(0.0),
        real(NAN) if lp is None else real(lp),
        jnp.zeros_like(q_new) if grad is None else real(grad),
        None if hess is None else real(hess),
    )


def mh_accept(key, log_alpha):
    """Accept with probability min(1, exp(log_alpha)); one uniform, always.
    NaN never accepts. As laplace-sample's `mh_accept`."""
    u = jax.random.uniform(key, dtype=float)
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
    error=None,
    counts=None,
    hess_evaluated: bool = False,
):
    """The end of a step: the target at `t.q` (unless `evaluated`: every
    `propose`/`move` in the kernel passed it on), the accept test for
    `propose`, and the next state. `error` is the code of a failure earlier
    in the step, if any."""
    counts = no_counts() if counts is None else counts
    if evaluated:
        lp_new, g_new = t.lp, t.grad
    else:
        lp_new, g_new = evaluate(logdensity_fn, t.q, uses_grad)
        counts = counts.at[GRAD if uses_grad else LOGP].add(1)
    is_propose = t.kind == 1
    log_alpha = jnp.where(lp_new == -jnp.inf, -jnp.inf, lp_new - state.lp + t.corr)
    accepted_mh, p_mh = mh_accept(key, log_alpha)
    accepted = jnp.where(is_propose, accepted_mh, True)
    reported = {k: jnp.asarray(v) != 0 for k, v in (reported or {}).items()}
    accept_prob = jnp.where(is_propose, p_mh, stats.get("accept", real(NAN)))
    accept_reported = is_propose | reported.get("accept", jnp.asarray(False))
    # An error earlier in the step wins: Rust stops there.
    bad_move = (~is_propose) & (~jnp.isfinite(lp_new))
    error = fail(no_error() if error is None else error, bad_move, 1)
    if t.hess is not None:
        # The kernel keeps the Hessian at the current point (`_hess`).
        if hess_evaluated:
            h_new = t.hess
        else:
            from . import builtins as _b

            _, _, h_new = _b.log_density_hessian(logdensity_fn, t.q)
            counts = counts.at[HESS].add(1)
        fields = {**fields, "_hess": jnp.where(accepted, h_new, state.fields["_hess"])}
    new = KernelState(
        q=jnp.where(accepted, t.q, state.q),
        lp=jnp.where(accepted, lp_new, state.lp),
        grad=jnp.where(accepted, g_new, state.grad),
        fields=fields,
        iteration=iteration,
    )
    return new, StepInfo(accept_prob, accepted, stats, error, reported, accept_reported, counts)


# ---- errors ---------------------------------------------------------------------


def no_error():
    return integer(0)


def fail(err, cond, code: int):
    """`err`, or `code` if `cond` holds and nothing failed before."""
    if cond is False:  # known when compiling: nothing to compute in the run
        return err
    return jnp.where((err == 0) & jnp.asarray(cond), code, err).astype(int)


def all_of(*conds):
    """Do all of `conds` hold? False when one is known not to."""
    if any(c is False for c in conds):
        return False
    out = jnp.asarray(True)
    for c in conds:
        out = out & jnp.asarray(c, bool)
    return out


def outside(x, *idx):
    """Is a 1-based index of the vector or matrix `x` out of range? Each is
    an int or an inclusive range `(lo, hi)` (`hi` None: to the end); an empty
    range never is. A Python bool when all are known when compiling."""
    out = False
    for i, n in zip(idx, jnp.shape(x)):
        lo, hi = i if isinstance(i, tuple) else (i, i)
        hi = n if hi is None else hi
        out = out | ((hi >= lo) & ((lo < 1) | (hi > n)))
    return out


def below(x, bound):
    """Is an element of `x` less than `bound`, or NaN?"""
    return ~jnp.all(jnp.asarray(x) >= bound)


def above(x, bound):
    """Is an element of `x` more than `bound`, or NaN?"""
    return ~jnp.all(jnp.asarray(x) <= bound)


def is_zero(n):
    return n == 0


# ---- growable arrays ---------------------------------------------------------------


def _tree_map(f, *trees):
    return jax.tree_util.tree_map(f, *trees)


def capacity(a: GrowArray) -> int:
    return jax.tree_util.tree_leaves(a.buf)[0].shape[0]


def array_empty(cap: int, elem) -> GrowArray:
    """An empty array of capacity `cap` whose elements look like `elem`."""
    cap = int(cap)
    buf = _tree_map(lambda z: jnp.zeros((cap,) + jnp.shape(z), jnp.result_type(z)), elem)
    return GrowArray(buf, integer(0))


def array_full(n: int, elem) -> GrowArray:
    """S8: `array[N] T`, `N` copies of `elem` (an element that is an array
    keeps its own length)."""
    n = int(n)
    buf = _tree_map(lambda z: jnp.broadcast_to(jnp.asarray(z), (n,) + jnp.shape(z)), elem)
    return GrowArray(buf, n)


def where(c, a, b):
    """S6: `c ? a : b`. Both branches are evaluated (as `select`)."""
    return _tree_map(lambda x, y: jnp.where(c, x, y), a, b)


def _conform(template, x, exact=False):
    """`x` in the shape of `template`: an array element that is an array
    itself takes the template's capacity. `(value, overflowed)`; with
    `exact` (S8, `array[N]`), a different length is an overflow too."""
    if isinstance(template, GrowArray):
        return array_assign(template, x, exact)
    if isinstance(template, tuple) and not hasattr(template, "_fields"):
        parts = [_conform(t, v) for t, v in zip(template, x)]
        over = jnp.asarray(False)
        for _, o in parts:
            over = over | o
        return tuple(p for p, _ in parts), over
    return jnp.asarray(x, jnp.result_type(template)), jnp.asarray(False)


def _first(buf):
    return _tree_map(lambda b: b[0], buf)


def array_append(a: GrowArray, x):
    """`append(a, x)`: `(a', past_capacity)`. Past the capacity, `a` is
    returned unchanged."""
    cap = capacity(a)
    x, over = _conform(_first(a.buf), x)
    ok = a.n < cap
    # `drop` leaves a full buffer as it is, and the others are not copied.
    buf = _tree_map(lambda b, v: b.at[a.n].set(v, mode="drop"), a.buf, x)
    return GrowArray(buf, jnp.where(ok, a.n + 1, a.n)), (~ok) | over


def lengths_differ(a: GrowArray, b: GrowArray):
    """S10: do two arrays taken element by element differ in length?"""
    return jnp.asarray(a.n != b.n)


def out_of_range(a: GrowArray, i):
    """Is the 1-based `i` outside `1..size(a)`?"""
    # An array even when both are Python ints: `~` is used on it.
    return jnp.asarray((i < 1) | (i > a.n))


def array_get(a: GrowArray, i):
    """`a[i]`, 1-based (clamped into the buffer: check `out_of_range`)."""
    j = jnp.clip(i - 1, 0, capacity(a) - 1)
    return _tree_map(lambda b: b[j], a.buf)


def multi_out_of_range(v, idx: GrowArray):
    """`v[idx]` with an array of indices: is any of them outside
    `1..size(v)`? `idx` is a target's data array, so it is full."""
    return jnp.any((idx.buf < 1) | (idx.buf > v.shape[0]))


def multi_get(v, idx: GrowArray):
    """`v[idx]`, 1-based: the elements at those positions, as a vector
    (one gather, with the data array's fixed length)."""
    return v[jnp.clip(idx.buf - 1, 0, v.shape[0] - 1)]


def array_set(a: GrowArray, i, x, exact=False):
    """`a[i] = x`: `(a', overflowed)` (an element array too long for its
    capacity, or with `exact` of another length). An index out of range
    changes nothing: check `out_of_range`."""
    x, over = _conform(_first(a.buf), x, exact)
    inside = ~out_of_range(a, i)
    buf = _tree_map(
        lambda b, v: jnp.where(inside, b.at[jnp.clip(i - 1, 0, b.shape[0] - 1)].set(v), b),
        a.buf, x,
    )
    return GrowArray(buf, a.n), over


def array_assign(dst: GrowArray, src: GrowArray, exact=False):
    """`dst = src`, keeping `dst`'s capacity: `(value, overflowed)`. With
    `exact` (S8, `dst` is `array[N]`), any length but N is an overflow."""
    cd, cs = capacity(dst), capacity(src)
    if cs <= cd:
        buf = _tree_map(lambda d, s_: jnp.zeros_like(d).at[:cs].set(s_), dst.buf, src.buf)
        value, over = GrowArray(buf, integer(src.n)), jnp.asarray(False)
    else:
        buf = _tree_map(lambda d, s_: s_[:cd].astype(d.dtype), dst.buf, src.buf)
        value, over = GrowArray(buf, jnp.minimum(integer(src.n), cd)), src.n > cd
    if exact:
        over = over | (integer(src.n) != cd)
        # Anything else is an error, so the length is known.
        value = GrowArray(value.buf, cd)
    return value, over


def array_fit(cap: int, src: GrowArray, exact=False):
    """A declaration's initial value: `src` in an array of capacity `cap`."""
    return array_assign(array_empty(cap, _first(src.buf)), src, exact)


def _slice_end(a: GrowArray, hi):
    """A range's end: `hi`, or for an open end (`a[lo:]`, only on a
    target's data, which is full) the capacity."""
    return capacity(a) if hi is None else int(hi)


def slice_out_of_range(a: GrowArray, lo, hi):
    """S7: is the 1-based, inclusive `lo:hi` outside `1..size(a)`? An empty
    range (`hi < lo`) never is, as in Stan."""
    end = a.n if hi is None else hi
    return (end >= lo) & ((lo < 1) | (end > a.n))


def array_slice(a: GrowArray, lo, hi):
    """S7: `a[lo:hi]`, a new array of `hi - lo + 1` elements (`lo` and `hi`
    are fixed for the run). Check `slice_out_of_range` first."""
    lo, hi = int(lo), _slice_end(a, hi)
    n = max(hi - lo + 1, 0)
    buf = _tree_map(lambda b: b[lo - 1:hi], a.buf)
    return GrowArray(buf, n)


def array_set_slice(a: GrowArray, lo, hi, src: GrowArray):
    """S7: `a[lo:hi] = src`: `(a', wrong_length)`. `src` must have exactly
    `hi - lo + 1` elements."""
    lo, hi = int(lo), _slice_end(a, hi)
    n = max(hi - lo + 1, 0)
    k = min(capacity(src), n)

    def put(d, s_):
        part = jnp.zeros((n,) + d.shape[1:], d.dtype).at[:k].set(s_[:k].astype(d.dtype))
        return d.at[lo - 1:hi].set(part)

    buf = _tree_map(put, a.buf, src.buf)
    return GrowArray(buf, a.n), integer(src.n) != n
