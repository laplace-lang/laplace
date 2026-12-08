"""The JAX runtime for laplace sampler kernels.

`laplace` compiles a `.lapkernel` marked `: jax` to a Python module that
imports this package: `laplace_jax.builtins` holds the kernel language's
built-ins with their laplace semantics, `laplace_jax.runtime` what every
step shares (Metropolis-Hastings, the end of a step), and `laplace_jax.run`
runs chains, many at once with `vmap`.

Importing it turns on JAX's 64-bit mode: MCMC needs double precision.
"""

import jax

jax.config.update("jax_enable_x64", True)

from ._version import __version__, require  # noqa: E402

__all__ = ["__version__", "require"]
