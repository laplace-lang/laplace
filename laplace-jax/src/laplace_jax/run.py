"""Running chains of an emitted kernel: many at once, with `vmap`.

`sample` takes an emitted kernel module, a JAX log density and starting
points, and returns the draws. Every chain runs `num_warmup + num_draws`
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
    #: Each chain's tuning values after warmup, by name: adapted ones have a
    #: leading `chains` axis, fixed ones are as given.
    tuning: dict


class ChainError(RuntimeError):
    """A step failed in a way the Rust backend reports as an error."""


def random_inits(key, chains: int, dim: int, radius: float = 2.0):
    """Starting points drawn uniformly from (-radius, radius), as Stan does
    on the unconstrained scale."""
    return jax.random.uniform(
        key, (chains, dim), minval=-radius, maxval=radius, dtype=jnp.float64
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
        tuning[name] = int(value) if isinstance(old, int) else jnp.asarray(value, jnp.float64)
    return tuning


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

    Each chain gets its own key, split from `seed`; within a chain, every
    iteration gets its own key, which the step splits further per draw.
    Same seed, same device type and same JAX version give the same draws.

    `adapt=False` keeps every tuning value fixed; `target_accept` replaces
    the kernel's acceptance target, as `adapt(k, target_accept = ...)`.
    """
    initial_positions = jnp.asarray(initial_positions, jnp.float64)
    chains, dim = initial_positions.shape
    tun = tuning_for(kernel, dim, tuning)
    total = num_warmup + num_draws
    adapter = _adapt.adapter_for(kernel, target_accept)
    if not adapt:
        adapter = _adapt.Adapter(None, None, False, None)
    flags = _adapt.schedule_flags(_adapt.stan_schedule(num_warmup), total)

    def one_chain(key, position):
        k_init, k_run = jax.random.split(key)
        state, init_error = kernel.init(k_init, position, logdensity_fn, tun)
        a_state = _adapt.start(adapter, tun, dim)

        def body(carry, xs):
            state, a_state = carry
            it, k, fl = xs
            is_warmup = (it < num_warmup).astype(jnp.int64)
            current = {**tun, **a_state.values}
            state, info = kernel.step(k, state, logdensity_fn, current, is_warmup)
            a_state, a_error = _adapt.update(adapter, a_state, fl, state.q, info)
            error = jnp.where(info.error != 0, info.error, a_error)
            return (state, a_state), (state.q, state.lp, info, error)

        keys = jax.random.split(k_run, total)
        (_, a_state), out = lax.scan(body, (state, a_state), (jnp.arange(total), keys, flags))
        return out, a_state.values, init_error

    keys = jax.random.split(jax.random.key(seed), chains)
    (qs, lps, infos, errors), adapted, init_errors = jax.jit(jax.vmap(one_chain))(
        keys, initial_positions
    )
    _raise_init_errors(kernel, init_errors)
    _raise_errors(kernel, errors, num_warmup)
    keep = slice(num_warmup, total)
    return Result(
        draws=qs[:, keep],
        lp=lps[:, keep],
        accept_prob=infos.accept_prob[:, keep],
        stats={name: v[:, keep] for name, v in infos.stats.items()},
        tuning={**tun, **adapted},
    )


def explain(kernel: ModuleType, code: int) -> str:
    """What an error code means: the runtime's, or a place in the kernel."""
    if code >= 100:
        return getattr(kernel, "SITES", {}).get(code, f"error {code}")
    return ERRORS.get(code, f"error {code}")


def _raise_init_errors(kernel: ModuleType, errors) -> None:
    bad = jnp.argwhere(errors != 0)
    if bad.shape[0] == 0:
        return
    chain = int(bad[0][0])
    raise ChainError(
        f"kernel `{kernel.KERNEL}` ({kernel.SOURCE}), chain {chain + 1}, init: "
        f"{explain(kernel, int(errors[chain]))}"
    )


def _raise_errors(kernel: ModuleType, errors, num_warmup: int) -> None:
    bad = jnp.argwhere(errors != 0)
    if bad.shape[0] == 0:
        return
    chain, it = (int(x) for x in bad[0])
    code = int(errors[chain, it])
    phase = "warmup" if it < num_warmup else "sampling"
    raise ChainError(
        f"kernel `{kernel.KERNEL}` ({kernel.SOURCE}), chain {chain + 1}, "
        f"iteration {it + 1} ({phase}): {explain(kernel, code)}"
    )
