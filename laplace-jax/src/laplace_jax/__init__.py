"""The JAX runtime for laplace sampler kernels.

`laplace` compiles a `.lapkernel` marked `: jax` to a Python module that
imports this package: `laplace_jax.builtins` holds the kernel language's
built-ins with their laplace semantics, `laplace_jax.runtime` what every
step shares (Metropolis-Hastings, the end of a step), and `laplace_jax.run`
runs chains, many at once with `vmap`.

Importing it turns on JAX's 64-bit mode: MCMC needs double precision.
`use_precision("float32")` is the opt-in for kernels that declare they
tolerate single precision (`kernel k : jax(float32)`); the runtime has no
dtype of its own and follows the mode (`float` / `int` in JAX are the
mode's types).
"""

import jax

jax.config.update("jax_enable_x64", True)

from ._version import __version__, require  # noqa: E402

__all__ = ["__version__", "per_chain", "precision", "require", "use_precision"]

PRECISIONS = ("float64", "float32")


def use_precision(name: str) -> None:
    """Run in `name`, "float64" (the default) or "float32". Set it once,
    before building the target: arrays made before keep their dtype (a
    float64 array in the target makes the computation float64 again), and
    JAX caches the device copy of a NumPy array the first time a traced
    function uses it, so a target whose arrays were used in one precision
    fails to compile in the other. The CLI sets it first thing. With float32, ints are 32-bit as well."""
    if name not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, got `{name}`")
    jax.config.update("jax_enable_x64", name == "float64")


def precision() -> str:
    """The precision runs use now."""
    return "float64" if jax.config.jax_enable_x64 else "float32"


def per_chain(fn):
    """Mark `fn(x, chain)` as a per-chain target: `laplace_jax.run`'s
    runner calls it with the chain's index (0-based), so each chain can
    have its own target, such as SBC's one replicate (and data set) per
    chain. Returns `fn`."""
    fn.laplace_per_chain = True
    return fn
