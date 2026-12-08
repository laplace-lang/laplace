"""A `.lapsampler`'s `target { }` as a JAX log density (JAX step 5).

laplace checks the data against the target's declarations and compiles its
functions to a module (`TARGET` is the log density's function); this
module builds, around it, the log density of the unconstrained vector the
kernels see:

1. split `q` into the parameters, in declaration order (a matrix column by
   column, as Stan holds it);
2. constrain each with Stan's transform and add the log Jacobian:
   `lower`: `a + exp(u)`, Jacobian `u`; `upper`: `b - exp(u)`, Jacobian
   `u`; both: `a + (b - a) inv_logit(u)`, Jacobian
   `log(b - a) + log_inv_logit(u) + log1m_inv_logit(u)`;
3. call the function with the data and the constrained parameters, in the
   order `log_density = f(...)` names them.

So the unconstrained scale, and the log density on it, are the equivalent
Stan model's (up to a constant: neither keeps the `~` constants). JAX
differentiates the whole thing. A NaN log density is -inf, as for every
target.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import runtime as _rt


def _real(x) -> float:
    if isinstance(x, str):
        return float({"inf": "inf", "-inf": "-inf", "nan": "nan"}[x.lower()])
    return float(x)


def _value(kind, v):
    """A data value as the compiled functions take it: an int stays a
    Python int (it may size things or bound a loop), reals are arrays of
    the run's precision, `array[] T` is a full growable array."""
    if kind == "int":
        return int(v)
    if kind == "real":
        return _rt.real(_real(v))
    if kind == "vector":
        return _rt.real(np.array([_real(x) for x in v], dtype=float).reshape(len(v)))
    if kind == "matrix":
        rows = [[_real(x) for x in r] for r in v]
        cols = len(rows[0]) if rows else 0
        return _rt.real(np.array(rows, dtype=float).reshape(len(rows), cols))
    if isinstance(kind, list) and kind[0] == "array":
        elem = kind[1]
        items = [_value(elem, x) for x in v]
        if elem == "int":
            buf = jnp.asarray(np.array(items, dtype=np.int64), dtype=int)
        elif items:
            buf = jnp.stack(items)
        else:  # an empty array: its elements' shape is unknown, and unused
            buf = jnp.zeros((0,), dtype=float)
        return _rt.GrowArray(buf, _rt.integer(len(items)))
    raise ValueError(f"unknown data kind {kind!r}")


def _load_module(path: str):
    p = Path(path)
    spec = importlib.util.spec_from_file_location(f"laplace_target_{p.parent.name}", p)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def constrain(u, lower, upper):
    """`(x, log_jacobian)`: Stan's transform of `u` (elementwise; the
    Jacobian summed)."""
    if lower is None and upper is None:
        return u, jnp.zeros((), u.dtype)
    if upper is None:
        return lower + jnp.exp(u), jnp.sum(u)
    if lower is None:
        return upper - jnp.exp(u), jnp.sum(u)
    x = lower + (upper - lower) * jax.nn.sigmoid(u)
    lj = math.log(upper - lower) - jax.nn.softplus(-u) - jax.nn.softplus(u)
    return x, jnp.sum(lj)


def build(cfg: dict):
    """`cfg` (laplace's `lapkernel_target`) -> `(logdensity_fn, names)`."""
    module = _load_module(cfg["module"])
    fn = module.TARGET
    data = {n: _value(d["kind"], d["value"]) for n, d in cfg["data"].items()}
    params = cfg["parameters"]
    sizes = [math.prod(p["shape"]) for p in params]
    starts = np.concatenate([[0], np.cumsum(sizes)]).astype(int).tolist()
    args = cfg["args"]

    def logdensity(q):
        q = jnp.asarray(q)
        values, lj = [], jnp.zeros((), q.dtype)
        for p, a, n in zip(params, starts, sizes):
            u = q[a : a + n]
            x, j = constrain(u, p["lower"], p["upper"])
            shape = p["shape"]
            if len(shape) == 0:
                x = x[0]
            elif len(shape) == 2:
                # Column by column: Stan's order.
                x = x.reshape(shape[1], shape[0]).T
            values.append(x)
            lj = lj + j
        call = [values[a["param"]] if "param" in a else data[a["data"]] for a in args]
        lp = fn(*call) + lj
        return jnp.where(jnp.isnan(lp), -jnp.inf, lp)

    names = list(cfg["names"])
    if len(names) != starts[-1]:
        raise ValueError(f"{len(names)} names for {starts[-1]} parameters")
    return logdensity, names
