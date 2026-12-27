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
   `offset`, `multiplier`: `m + s u`, Jacobian `log(s)` per element (`m`
   and `s` may read real parameters before it); and Stan's `simplex`,
   `ordered`, `positive_ordered` and `cholesky_factor_corr`;
3. call the function with the data and the constrained parameters, in the
   order `log_density = f(...)` names them.

So the unconstrained scale, and the log density on it, are the equivalent
Stan model's (up to a constant: neither keeps the `~` constants). JAX
differentiates the whole thing. A NaN log density is -inf, as for every
target.

A batched target (JAX step 9: `batch(n) { }` data, `log_prior` and
`log_likelihood`) is a `BatchedTarget`: called on `q` it is the full log
density, `prior + likelihood(all data)`; `on_batch(key)` is the estimate on
one batch, `prior + (N / n) * likelihood(batch)`, which `uses batches`
kernels start on and step with (`laplace_jax.run`).
"""

from __future__ import annotations

import importlib.util
import math
import operator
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
        # A data array is full and its length is fixed for the run: a
        # Python int, so `size(a)` is static and `for (n in 1:size(a))`
        # can be differentiated (JAX cannot through a traced bound).
        return _rt.GrowArray(buf, len(items))
    raise ValueError(f"unknown data kind {kind!r}")


class DataError(ValueError):
    """`--data` does not fit the target's declarations."""


def _array(name: str, d: dict, data: bytes):
    """A data value laplace did not write out as JSON: numbers in `data`
    (`at` bytes in, all checked), or left in its NumPy file (it checked the
    type and shape), an `.npz`'s `key` or an `.npy`, memory-mapped, whose
    bounds are checked here."""
    if "at" in d:
        dtype = "<i8" if d["kind"] == ["array", "int"] else "<f8"
        v = np.frombuffer(data, dtype, math.prod(d["shape"]), d["at"]).reshape(d["shape"])
    elif d["key"] is None:
        v = np.load(d["file"], mmap_mode="r", allow_pickle=False)
    else:
        with np.load(d["file"], allow_pickle=False) as z:
            v = z[d["key"]]
    for bound, word, bad in (
        (d.get("lower"), "below its lower", np.less),
        (d.get("upper"), "above its upper", np.greater),
    ):
        if bound is None or v.size == 0:
            continue
        at = np.argwhere(bad(v, bound))
        if at.size:
            i = tuple(int(k) for k in at[0])
            where = ", ".join(str(k + 1) for k in i)
            raise DataError(
                f"--data: `{name}`[{where}] is {v[i]}, {word} bound {bound}"
            )
    kind = d["kind"]
    if not isinstance(kind, list):
        return _rt.real(v)
    buf = jnp.asarray(v, dtype=int) if kind[1] == "int" else _rt.real(v)
    return _rt.GrowArray(buf, int(v.shape[0]))  # full and fixed, as in `_value`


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


def simplex(u):
    """Stan's simplex, the inverse isometric log-ratio transform: the K - 1
    values are coordinates on an orthonormal basis of the sum-to-zero
    vectors, then softmax."""
    n = jnp.arange(1, u.shape[0] + 1, dtype=u.dtype)
    w = u / jnp.sqrt(n * (n + 1))
    zero = jnp.zeros((1,), u.dtype)
    after = jnp.concatenate([jnp.cumsum(w[::-1])[::-1], zero])  # w_k + ... + w_{K-1}
    z = after - jnp.concatenate([zero, n * w])
    k = z.shape[0]
    return jax.nn.softmax(z), -k * jax.nn.logsumexp(z) + 0.5 * math.log(k)


def ordered(u):
    return jnp.cumsum(jnp.concatenate([u[:1], jnp.exp(u[1:])])), jnp.sum(u[1:])


def positive_ordered(u):
    return jnp.cumsum(jnp.exp(u)), jnp.sum(u)


def cholesky_factor_corr(u, k: int):
    """Stan's Cholesky factor of a k x k correlation matrix: `tanh(u)` are
    the canonical partial correlations, row by row, and each entry is one
    times the length its row has left. Lengths are kept as logs, so the
    gradient is finite far out."""
    at = np.tril_indices(k, -1)
    z = jnp.zeros((k, k), u.dtype).at[at].set(jnp.tanh(u))
    # log(1 - tanh(u)^2)
    s = jnp.zeros((k, k), u.dtype).at[at].set(
        2 * (math.log(2) - u - jax.nn.softplus(-2 * u))
    )
    left = 0.5 * (jnp.cumsum(s, axis=1) - s)  # log length left before column j
    x = jnp.tril(z, -1) * jnp.exp(left) + jnp.diag(jnp.exp(jnp.diagonal(left)))
    return x, jnp.sum(s) + jnp.sum(jnp.tril(left, -1))


def _scalar(e, values):
    """An `offset` or `multiplier`: a number, a parameter before it, or
    `[op, a, b]` of those."""
    if isinstance(e, dict):
        return values[e["param"]]
    if not isinstance(e, list):
        return e
    a = [_scalar(x, values) for x in e[1:]]
    if len(a) == 1:
        return -a[0]
    op = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
    return op[e[0]](*a)


def free_size(p: dict) -> int:
    """How many unconstrained elements parameter `p` has."""
    kind, shape = p["transform"]["kind"], p["shape"]
    if kind == "simplex":
        return shape[0] - 1
    if kind == "cholesky_factor_corr":
        return shape[0] * (shape[0] - 1) // 2
    return math.prod(shape)


def parameter(p: dict, u, values):
    """`(x, log_jacobian)` of parameter `p` from its unconstrained elements
    `u`, in its own shape; `values` are the parameters before it."""
    t, shape = p["transform"], p["shape"]
    kind = t["kind"]
    if kind == "simplex":
        return simplex(u)
    if kind == "ordered":
        return ordered(u)
    if kind == "positive_ordered":
        return positive_ordered(u)
    if kind == "cholesky_factor_corr":
        return cholesky_factor_corr(u, shape[0])
    if kind == "affine":
        x, lj = u, jnp.zeros((), u.dtype)
        if t["multiplier"] is not None:
            s = jnp.asarray(_scalar(t["multiplier"], values), u.dtype)
            # Not positive: log(s) is nan or -inf, and so the log density
            # is -inf, where Stan rejects.
            x, lj = s * x, u.shape[0] * jnp.log(s)
        if t["offset"] is not None:
            x = _scalar(t["offset"], values) + x
    elif kind == "bounds":
        x, lj = constrain(u, t["lower"], t["upper"])
    else:
        raise ValueError(f"unknown transform {kind!r}")
    if len(shape) == 0:
        x = x[0]
    elif len(shape) == 2:
        # Column by column: Stan's order.
        x = x.reshape(shape[1], shape[0]).T
    return x, lj


def take(value, idx):
    """The observations `idx` of batched data: elements of a vector or an
    array, rows of a matrix."""
    if isinstance(value, _rt.GrowArray):
        buf = jax.tree_util.tree_map(lambda b: b[idx], value.buf)
        # As in `_value`: the length is a Python int, so loops over it have
        # a static bound and can be differentiated.
        return _rt.GrowArray(buf, int(idx.shape[0]))
    return value[idx]


class BatchedTarget:
    """A batched target: `self(q)` is the full log density; `on_batch(key)`
    the estimate on a batch of `batch_size` of `data_size` observations,
    drawn uniformly with replacement from `key` (the whole data, in order,
    when `batch_size == data_size`, so the estimate is then exact)."""

    def __init__(self, full, estimate, data_size: int, batch_size: int):
        self._full, self._estimate = full, estimate
        self.data_size, self.batch_size = int(data_size), int(batch_size)

    def __call__(self, q):
        return self._full(q)

    def indices(self, key):
        if self.batch_size == self.data_size:
            return jnp.arange(self.data_size)
        return jax.random.randint(key, (self.batch_size,), 0, self.data_size)

    def on_batch(self, key):
        """The log density estimated on the batch `key` selects: a function
        of `q` with `data_size` and `batch_size`, as the target has."""
        idx = self.indices(key)
        fn = lambda q: self._estimate(q, idx)  # noqa: E731
        fn.data_size, fn.batch_size = self.data_size, self.batch_size
        return fn


def build(cfg: dict, data_bytes: bytes = b""):
    """`cfg` (laplace's `lapis_target`) and the data it refers to ->
    `(logdensity_fn, names)`; the function is a `BatchedTarget` when `cfg`
    has a `batch`. When the target's functions index or divide integers, it
    has `checks`, `q` -> the code of the first error (0: none), and `sites`,
    what each code means."""
    module = _load_module(cfg["module"])
    data = {
        n: _value(d["kind"], d["value"]) if "value" in d else _array(n, d, data_bytes)
        for n, d in cfg["data"].items()
    }
    params = cfg["parameters"]
    sizes = [free_size(p) for p in params]
    starts = np.concatenate([[0], np.cumsum(sizes)]).astype(int).tolist()
    args = cfg["args"]

    def unpack(q):
        q = jnp.asarray(q)
        values, lj = [], jnp.zeros((), q.dtype)
        for p, a, n in zip(params, starts, sizes):
            x, j = parameter(p, q[a : a + n], values)
            values.append(x)
            lj = lj + j
        return values, lj

    def call(fn, fn_args, values, d):
        return fn(*[values[a["param"]] if "param" in a else d[a["data"]] for a in fn_args])

    def with_checks(target, *parts):
        """`target` with the checks of `parts`, `(module constant, args)`."""
        parts = [(getattr(module, n + "_CHECKED", None), a) for n, a in parts]
        parts = [(f, a) for f, a in parts if f is not None]
        if parts:
            def checks(q):
                values, _ = unpack(q)
                err = _rt.no_error()
                for f, a in parts:
                    err = call(lambda *x, f=f, err=err: f(err, *x), a, values, data)[1]
                return err

            target.checks, target.sites = checks, module.SITES
        return target

    def finite(lp):
        return jnp.where(jnp.isnan(lp), -jnp.inf, lp)

    names = list(cfg["names"])
    if len(names) != starts[-1]:
        raise ValueError(f"{len(names)} names for {starts[-1]} parameters")

    batch = cfg.get("batch")
    if batch is None:
        fn = module.TARGET

        def logdensity(q):
            values, lj = unpack(q)
            return finite(call(fn, args, values, data) + lj)

        return with_checks(logdensity, ("TARGET", args)), names

    prior, likelihood = module.PRIOR, module.LIKELIHOOD
    lik_args = batch["likelihood_args"]
    batched = batch["vars"]
    n_all, n = int(batch["data_size"]), int(batch["size"])
    scale = n_all / n

    def full(q):
        values, lj = unpack(q)
        return finite(call(prior, args, values, data) + call(likelihood, lik_args, values, data)
                      + lj)

    def estimate(q, idx):
        values, lj = unpack(q)
        d = {k: (take(v, idx) if k in batched else v) for k, v in data.items()}
        lik = call(likelihood, lik_args, values, d)
        return finite(call(prior, args, values, data) + scale * lik + lj)

    target = BatchedTarget(full, estimate, n_all, n)
    return with_checks(target, ("PRIOR", args), ("LIKELIHOOD", lik_args)), names
