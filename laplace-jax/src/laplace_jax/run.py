"""Running chains of an emitted kernel: many at once, with `vmap`.

`sample` takes an emitted kernel module, a JAX log density and starting
points, and returns the draws. Every chain runs `num_warmup + num_draws`
steps inside one `lax.scan`; the chains are one `vmap`, so the whole run is
a single compiled program, which is where a GPU pays off.

Version 1 of this runner keeps tuning values fixed (the kernel's defaults,
or the ones given). Warmup adaptation of `@adapt(...)` values comes next.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax import lax

from .runtime import ERRORS


class Result(NamedTuple):
    """The saved draws (after warmup), per chain: positions `(chains, draws,
    dim)`, log densities, acceptance probabilities, and each statistic the
    kernel reports, `(chains, draws)`."""

    draws: Any
    lp: Any
    accept_prob: Any
    stats: dict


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
) -> Result:
    """Run `initial_positions.shape[0]` chains of `kernel` on `logdensity_fn`.

    Each chain gets its own key, split from `seed`; within a chain, every
    iteration gets its own key, which the step splits further per draw.
    Same seed, same device type and same JAX version give the same draws.
    """
    initial_positions = jnp.asarray(initial_positions, jnp.float64)
    chains, dim = initial_positions.shape
    tun = tuning_for(kernel, dim, tuning)
    total = num_warmup + num_draws

    def one_chain(key, position):
        k_init, k_run = jax.random.split(key)
        state = kernel.init(k_init, position, logdensity_fn, tun)

        def body(state, xs):
            it, k = xs
            is_warmup = (it < num_warmup).astype(jnp.int64)
            state, info = kernel.step(k, state, logdensity_fn, tun, is_warmup)
            return state, (state.q, state.lp, info)

        keys = jax.random.split(k_run, total)
        _, out = lax.scan(body, state, (jnp.arange(total), keys))
        return out

    keys = jax.random.split(jax.random.key(seed), chains)
    qs, lps, infos = jax.jit(jax.vmap(one_chain))(keys, initial_positions)
    _raise_errors(kernel, infos.error, num_warmup)
    keep = slice(num_warmup, total)
    return Result(
        draws=qs[:, keep],
        lp=lps[:, keep],
        accept_prob=infos.accept_prob[:, keep],
        stats={name: v[:, keep] for name, v in infos.stats.items()},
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
        f"iteration {it + 1} ({phase}): {ERRORS.get(code, f'error {code}')}"
    )
