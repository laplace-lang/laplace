"""Running chains of an emitted kernel: many at once, with `vmap`.

`sample` takes an emitted kernel module, a JAX log density and starting
points, and returns the draws. Runs use the precision `laplace_jax.use_precision` set (float64 unless a
kernel that allows float32 asks for it). Every chain runs `num_warmup + num_draws`
steps inside one `lax.scan`; the chains are one `vmap`, so the whole run is
a single compiled program, which is where a GPU pays off.

Tuning values tagged `@adapt(step_size)` / `@adapt(metric)` are adapted
during warmup, per chain, exactly as on the Rust backend (`adapt.py`);
the rest stay as given. `Result.tuning` holds each chain's final values.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from . import adapt as _adapt
from .runtime import ERRORS


class Result(NamedTuple):
    """The saved draws (after warmup), per chain: positions `(chains, draws,
    dim)`, log densities, acceptance probabilities, and each statistic the
    kernel reports, `(chains, draws)`."""

    draws: Any
    lp: Any
    accept_prob: Any
    stats: dict
    #: Evaluations each iteration really made, `(chains, draws, 3)`:
    #: gradients, density only, Hessians.
    counts: Any
    #: Each chain's tuning values after warmup, by name: adapted ones have a
    #: leading `chains` axis, fixed ones are as given.
    tuning: dict


#: Folded into a step's key, or a chain's init key, for its batch (`uses
#: batches` kernels).
BATCH_KEY = 0xBA7C


#: A batch kernel's starting point has no finite estimate (S11). It comes
#: before the kernel's own errors: they would only follow from it.
BAD_START = -1


class PrecisionError(ValueError):
    """The kernel does not allow the precision asked for."""


class ChainError(RuntimeError):
    """A step failed in a way the Rust backend reports as an error."""


def random_inits(key, chains: int, dim: int, radius: float = 2.0):
    """Starting points drawn uniformly from (-radius, radius), as Stan does
    on the unconstrained scale."""
    return jax.random.uniform(
        key, (chains, dim), minval=-radius, maxval=radius, dtype=float
    )


def tuning_for(kernel: ModuleType, dim: int, overrides: Optional[dict] = None) -> dict:
    """The kernel's tuning defaults for `dim`, with `overrides` (`--set`)
    applied. An `int` tuning value stays a Python int: it may size arrays,
    so it is fixed for the run."""
    tuning = kernel.tuning_defaults(dim)
    for name, value in (overrides or {}).items():
        if name not in tuning:
            known = ", ".join(sorted(tuning)) or "none"
            raise KeyError(f"kernel `{kernel.KERNEL}` has no tuning value `{name}` (it has: {known})")
        old = tuning[name]
        tuning[name] = int(value) if isinstance(old, int) else jnp.asarray(value, float)
    return tuning


class Runner:
    """Chains of `kernel` on `logdensity_fn`, run a stretch of iterations at
    a time, so a caller can copy one stretch off the device while the next
    runs (the CLI does). `sample` is a runner that does it all at once.

    Every chain has its own key, split from `seed`; iteration `i`'s key is
    `fold_in(chain_key, i)`, so how the run is cut into stretches never
    changes a draw. Same seed, same device type and same JAX version give
    the same draws.

    A target marked `per_chain` (`laplace_jax.per_chain`) is called as
    `logdensity_fn(x, chain)`, chain 0..chains-1: each chain can then have
    its own target (SBC runs one replicate per chain, each with its own
    data). Kernels still see a function of `x` only.
    """

    def __init__(
        self,
        kernel: ModuleType,
        logdensity_fn: Callable,
        chains: int,
        dim: int,
        *,
        seed: int,
        num_warmup: int,
        num_draws: int,
        tuning: Optional[dict] = None,
        adapt: bool = True,
        target_accept: Optional[float] = None,
    ):
        from . import precision

        allowed = getattr(kernel, "PRECISIONS", ("float64",))
        if precision() not in allowed:
            raise PrecisionError(
                f"kernel `{kernel.KERNEL}` runs in float64 only; it did not declare that it "
                f"tolerates {precision()} (`kernel {kernel.KERNEL} : jax(float32)`). "
                "help: laplace_jax.use_precision(\"float64\")"
            )
        self.kernel, self.logdensity_fn = kernel, logdensity_fn
        self.per_chain = bool(getattr(logdensity_fn, "laplace_per_chain", False))
        # JAX step 9: a `uses batches` kernel steps on a batch estimate, and
        # (S11) starts on one: nothing evaluates the full data.
        self.batches = bool(getattr(kernel, "USES_BATCHES", False))
        if self.batches and not hasattr(logdensity_fn, "on_batch"):
            raise ValueError(
                f"kernel `{kernel.KERNEL}` uses batches: it needs a batched target (a "
                "`target { }` with `batch(n) { }` data, or a `laplace_jax.target."
                "BatchedTarget`)"
            )
        self.chains, self.dim = chains, dim
        self.seed, self.num_warmup, self.num_draws = seed, num_warmup, num_draws
        self.tun = tuning_for(kernel, dim, tuning)
        adapter = _adapt.adapter_for(kernel, target_accept)
        self.adapter = adapter if adapt else _adapt.Adapter(None, None, False, None)
        # E6: the trajectory length takes the last 10% of warmup; Stan's
        # windows the rest.
        self.stage = _adapt.length_stage(num_warmup, self.adapter.length is not None)
        self.flags = _adapt.schedule_flags(
            _adapt.stan_schedule(num_warmup - self.stage), num_warmup + num_draws, self.stage
        )
        checks = getattr(logdensity_fn, "checks", None)
        self._checks = None if checks is None else jax.jit(jax.vmap(checks))
        self._init = jax.jit(jax.vmap(self._init_one))  # key, position, chain
        self._advance = jax.jit(jax.vmap(self._advance_one, in_axes=(0, None, None, None)),
                                static_argnums=(2, 3))

    # ---- one chain ----

    def _target(self, chain):
        """The chain's log density, a function of `x` only."""
        if not self.per_chain:
            return self.logdensity_fn
        fn = self.logdensity_fn
        return lambda x: fn(x, chain)

    def _init_one(self, key, position, chain):
        k_init, k_run = jax.random.split(key)
        target = self._target(chain)
        if self.batches:
            # S11: `init` is a step of its own, on one batch: `lp` and
            # `grad` start as the estimate every later step has.
            target = target.on_batch(jax.random.fold_in(k_init, BATCH_KEY))
        state, error = self.kernel.init(k_init, position, target, self.tun)
        if self.batches:
            finite = jnp.isfinite(state.lp) & jnp.all(jnp.isfinite(state.grad))
            error = jnp.where(finite, error, BAD_START)
        a_state = _adapt.start(self.adapter, self.tun, self.dim, self.stage)
        return (state, a_state, k_run, chain), error

    def _advance_one(self, carry, xs: dict, record: bool, whole: bool):
        state, a_state, k_run, chain = carry
        tun = self.tun
        target = self._target(chain)

        def body(c, x):
            state, a_state = c
            it, is_warmup, fl = x["it"], x["is_warmup"], x["flags"]
            current = {**tun, **a_state.values}
            k = jax.random.fold_in(k_run, it)
            # A batch kernel's target for this step: one batch, from its
            # own key (the kernel's random numbers keep their order).
            step_target = target.on_batch(jax.random.fold_in(k, BATCH_KEY)) if self.batches \
                else target
            state, info = self.kernel.step(k, state, step_target, current, is_warmup)
            if record:
                a_error = 0  # sampling: the adaptation is over
            else:
                a_state, a_error = _adapt.update(self.adapter, a_state, fl, state.q, info)
            error = jnp.where(info.error != 0, info.error, a_error)
            if record:
                out = (state.q, state.lp, info.accept_prob, info.stats, info.counts, error)
                return (state, a_state), out
            return (state, a_state), error

        def padded(c, x):
            # Past the end of a block the step runs and is thrown away. A
            # `lax.cond` would save it, but costs a GPU more in every step
            # than the few steps at the end of a run are worth.
            new, out = body(c, x)
            pick = lambda a, b: jnp.where(x["live"], a, b)  # noqa: E731
            return jax.tree_util.tree_map(pick, new, c), out

        (state, a_state), out = lax.scan(body if whole else padded, (state, a_state), xs)
        return (state, a_state, k_run, chain), out

    # ---- all chains ----

    def start(self, initial_positions):
        """The chains' first states, at `initial_positions` `(chains, dim)`."""
        keys = jax.random.split(jax.random.key(self.seed), self.chains)
        carry, errors = self._init(keys, jnp.asarray(initial_positions, float),
                                   jnp.arange(self.chains))
        # First: what a wrong index read is no reason for a bad start.
        self.check_target(self.target_errors(carry))
        self._raise_bad_start(errors)
        _raise_init_errors(self.kernel, errors)
        return carry

    def target_errors(self, carry):
        """Per chain, what the target's own checks (an index out of range,
        an integer division by zero) find at its current point; None for a
        target without any. For `check_target`."""
        return None if self._checks is None else self._checks(carry[0].q)

    def check_target(self, errors) -> None:
        """Raise the first error in `target_errors`' output."""
        errors = np.zeros(0, int) if errors is None else np.asarray(errors)
        bad = np.flatnonzero(errors)
        if bad.size:
            chain = int(bad[0])
            raise ChainError(f"the target, chain {chain + 1}: "
                             f"{self.logdensity_fn.sites[int(errors[chain])]}")

    def _raise_bad_start(self, errors) -> None:
        bad = np.flatnonzero(np.asarray(errors) == BAD_START)
        if bad.shape[0]:
            fn = self.logdensity_fn
            raise ChainError(
                f"kernel `{self.kernel.KERNEL}` ({self.kernel.SOURCE}), chain {int(bad[0]) + 1}, "
                "init: the log density or its gradient is not finite at the starting point, on "
                f"a batch of {fn.batch_size} of {fn.data_size} observations. help: start "
                "closer to 0 (--init <radius>), or check the target"
            )

    def advance(self, carry, start: int, length: int, record: bool = True,
                block: Optional[int] = None):
        """Iterations `start .. start + length` (warmup first, then draws,
        counted together). Returns the new carry and, per chain and
        iteration, `(q, lp, accept_prob, stats, counts, error)` (`record`), else only
        the error codes. Dispatches without waiting: call `check` on the
        output when it is needed.

        `block`: run a program for `block >= length` iterations, of which
        the last `block - length` change nothing: ignore their output. The
        numbers of iterations are then inputs of the program, so one
        compiled for a run serves runs of any length."""
        at = start + np.arange(length if block is None else block)
        live = at < start + length
        last = np.minimum(at, start + length - 1)
        xs = {
            "it": last,
            "live": live,
            "is_warmup": (at < self.num_warmup).astype(int),
            "flags": {name: v[last] for name, v in self.flags.items()},
        }
        return self._advance(carry, xs, bool(record), block is None)

    def check(self, errors, start: int) -> None:
        """Raise the first error in a stretch that began at `start`."""
        _raise_errors(self.kernel, errors, self.num_warmup, start)

    def tuning(self, carry) -> dict:
        """Each chain's tuning values now: adapted ones with a `chains` axis."""
        return {**self.tun, **carry[1].values}


def sample(
    kernel: ModuleType,
    logdensity_fn: Callable,
    initial_positions,
    *,
    seed: int,
    num_warmup: int,
    num_draws: int,
    tuning: Optional[dict] = None,
    adapt: bool = True,
    target_accept: Optional[float] = None,
) -> Result:
    """Run `initial_positions.shape[0]` chains of `kernel` on `logdensity_fn`.

    `adapt=False` keeps every tuning value fixed; `target_accept` replaces
    the kernel's acceptance target, as `adapt(k, target_accept = ...)`.
    See `Runner` for the keys.
    """
    initial_positions = jnp.asarray(initial_positions, float)
    chains, dim = initial_positions.shape
    r = Runner(kernel, logdensity_fn, chains, dim, seed=seed, num_warmup=num_warmup,
               num_draws=num_draws, tuning=tuning, adapt=adapt, target_accept=target_accept)
    carry = r.start(initial_positions)
    if num_warmup > 0:
        carry, errors = r.advance(carry, 0, num_warmup, record=False)
        r.check(errors, 0)
    carry, (qs, lps, acc, stats, counts, errors) = r.advance(carry, num_warmup, num_draws)
    r.check(errors, num_warmup)
    r.check_target(r.target_errors(carry))
    return Result(draws=qs, lp=lps, accept_prob=acc, stats=stats, counts=counts,
                  tuning=r.tuning(carry))


def explain(kernel: ModuleType, code: int) -> str:
    """What an error code means: the runtime's, or a place in the kernel."""
    if code >= 100:
        return getattr(kernel, "SITES", {}).get(code, f"error {code}")
    return ERRORS.get(code, f"error {code}")


def _raise_init_errors(kernel: ModuleType, errors) -> None:
    errors = np.asarray(errors)
    bad = np.argwhere(errors != 0)
    if bad.shape[0] == 0:
        return
    chain = int(bad[0][0])
    raise ChainError(
        f"kernel `{kernel.KERNEL}` ({kernel.SOURCE}), chain {chain + 1}, init: "
        f"{explain(kernel, int(errors[chain]))}"
    )


def _raise_errors(kernel: ModuleType, errors, num_warmup: int, start: int = 0) -> None:
    errors = np.asarray(errors)
    bad = np.argwhere(errors != 0)
    if bad.shape[0] == 0:
        return
    chain, k = (int(x) for x in bad[0])
    code = int(errors[chain, k])
    it = start + k
    phase = "warmup" if it < num_warmup else "sampling"
    raise ChainError(
        f"kernel `{kernel.KERNEL}` ({kernel.SOURCE}), chain {chain + 1}, "
        f"iteration {it + 1} ({phase}): {explain(kernel, code)}"
    )
