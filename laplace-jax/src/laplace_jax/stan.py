"""Stan models as JAX targets, through BridgeStan (JAX step 4).

For conformance testing: every evaluation leaves JAX for the CPU, so a
Stan model gets no speedup here and the CPU backend is faster (the JAX
backend spec, section 5). laplace compiles the model to a BridgeStan
library, as it does for the CPU backend, and passes its path; this module
loads it with `ctypes` (BridgeStan's C API, no Python package needed).

The target evaluates exactly what the CPU backend's does: the log density
on the unconstrained scale with `propto` and the Jacobian, an evaluation
error or NaN as -inf. Gradients and Hessians are BridgeStan's (its
Hessian is finite differences of the gradient unless the library was
built for autodiff ones), and differentiating the JAX function uses them:
`jax.grad` costs one BridgeStan gradient call, `jax.hessian` one Hessian
call. Batched (`vmap`) evaluations reach the host as one callback and run
one after another there.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_D = ctypes.POINTER(ctypes.c_double)
_ERR = ctypes.POINTER(ctypes.c_char_p)


class StanError(RuntimeError):
    """The library could not be loaded or the model could not be built."""


class StanModel:
    """A compiled Stan model and its data, through BridgeStan's C API."""

    def __init__(self, library: str | Path, data: str | Path | None = None, seed: int = 0):
        try:
            lib = ctypes.CDLL(str(library))
        except OSError as e:
            raise StanError(f"cannot load the BridgeStan library {library}: {e}") from None
        self._lib = lib
        lib.bs_model_construct.restype = ctypes.c_void_p
        lib.bs_model_construct.argtypes = [ctypes.c_char_p, ctypes.c_uint, _ERR]
        lib.bs_model_destruct.argtypes = [ctypes.c_void_p]
        lib.bs_free_error_msg.argtypes = [ctypes.c_char_p]
        lib.bs_name.restype = ctypes.c_char_p
        lib.bs_name.argtypes = [ctypes.c_void_p]
        lib.bs_param_unc_num.argtypes = [ctypes.c_void_p]
        lib.bs_param_unc_names.restype = ctypes.c_char_p
        lib.bs_param_unc_names.argtypes = [ctypes.c_void_p]
        for f in (lib.bs_log_density_gradient, lib.bs_log_density_hessian):
            f.restype = ctypes.c_int
        lib.bs_log_density_gradient.argtypes = [
            ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool, _D, _D, _D, _ERR]
        lib.bs_log_density_hessian.argtypes = [
            ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool, _D, _D, _D, _D, _ERR]

        data_arg = b"" if data is None else str(data).encode()
        err = ctypes.c_char_p()
        m = lib.bs_model_construct(data_arg, ctypes.c_uint(seed & 0xFFFFFFFF), ctypes.byref(err))
        if not m:
            raise StanError(f"cannot build the Stan model: {self._take(err)}")
        self._m = ctypes.c_void_p(m)
        self.name = lib.bs_name(self._m).decode()
        self.dim = int(lib.bs_param_unc_num(self._m))
        names = lib.bs_param_unc_names(self._m).decode()
        self.unc_names = names.split(",") if names else []

    def _take(self, err) -> str:
        if not err.value:
            return "(no message)"
        text = err.value.decode(errors="replace")
        self._lib.bs_free_error_msg(err)
        return text

    def __del__(self):
        m = getattr(self, "_m", None)
        if m is not None:
            self._lib.bs_model_destruct(m)
            self._m = None

    def _point(self, x) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.shape != (self.dim,):
            raise ValueError(f"expected a point of {self.dim} values, got shape {x.shape}")
        return x

    def log_density_gradient(self, x) -> tuple[float, np.ndarray]:
        """(lp, gradient) at one unconstrained point; -inf where Stan throws
        or gives NaN, as the CPU backend. At -inf the gradient is zero:
        the point is rejected anyway, and a NaN there could leak into a
        kernel's arithmetic through `jnp.where`."""
        x = self._point(x)
        lp, g, err = ctypes.c_double(), np.zeros(self.dim), ctypes.c_char_p()
        rc = self._lib.bs_log_density_gradient(
            self._m, True, True, x.ctypes.data_as(_D), ctypes.byref(lp),
            g.ctypes.data_as(_D), ctypes.byref(err))
        if rc != 0:
            self._take(err)
            return -np.inf, np.zeros(self.dim)
        if not lp.value > -np.inf:  # NaN or -inf
            return -np.inf, np.zeros(self.dim)
        return lp.value, g

    def log_density_hessian(self, x) -> tuple[float, np.ndarray, np.ndarray]:
        """(lp, gradient, Hessian) at one point; -inf and zeros on failure."""
        x = self._point(x)
        d = self.dim
        lp, g, h, err = ctypes.c_double(), np.zeros(d), np.zeros(d * d), ctypes.c_char_p()
        rc = self._lib.bs_log_density_hessian(
            self._m, True, True, x.ctypes.data_as(_D), ctypes.byref(lp),
            g.ctypes.data_as(_D), h.ctypes.data_as(_D), ctypes.byref(err))
        if rc != 0 or not lp.value > -np.inf:
            if rc != 0:
                self._take(err)
            return -np.inf, np.zeros(d), np.zeros((d, d))
        return lp.value, g, h.reshape(d, d)

    def logdensity(self):
        """The model's log density as a JAX function of one unconstrained
        vector, differentiable (once and twice) through BridgeStan."""
        return _jax_function([self], per_chain=False)


def per_chain_logdensity(models: list[StanModel]):
    """`fn(x, chain)`: chain `c` evaluates `models[c]` (each with its own
    data, say). Marked with `laplace_jax.per_chain`, so the runner passes
    the chain index; differentiable like `StanModel.logdensity`."""
    dims = {m.dim for m in models}
    if len(dims) != 1:
        raise StanError(f"the models have different dimensions: {sorted(dims)}")
    from . import per_chain

    return per_chain(_jax_function(models, per_chain=True))


def _jax_function(models: list[StanModel], per_chain: bool):
    d = models[0].dim

    def host(with_hessian: bool):
        """Over any leading batch shape; `c` picks the model per point."""

        def run(x, c):
            x = np.asarray(x, dtype=np.float64)
            batch = x.shape[:-1]
            flat = x.reshape(-1, d)
            cs = np.broadcast_to(np.asarray(c), batch).reshape(-1)
            n = flat.shape[0]
            lp, g = np.empty(n), np.empty((n, d))
            h = np.empty((n, d, d)) if with_hessian else None
            for i in range(n):
                m = models[int(cs[i])]
                if with_hessian:
                    lp[i], g[i], h[i] = m.log_density_hessian(flat[i])
                else:
                    lp[i], g[i] = m.log_density_gradient(flat[i])
            out = (lp.reshape(batch), g.reshape(batch + (d,)))
            if with_hessian:
                out += (h.reshape(batch + (d, d)),)
            return out

        return run

    lpg_host, lpgh_host = host(False), host(True)

    def cast(outs, dt):
        # In float32, a double beyond float32's range (a gradient far out
        # in early warmup) becomes inf, as float32 arithmetic would give.
        with np.errstate(over="ignore"):
            return tuple(np.asarray(o, dtype=dt) for o in outs)

    def call(run, x, c, shapes):
        dt = x.dtype
        return jax.pure_callback(
            lambda x, c: cast(run(x, c), dt),
            tuple(jax.ShapeDtypeStruct(x.shape[:-1] + s, dt) for s in shapes),
            x, c, vmap_method="broadcast_all",
        )

    # (lp, grad) as one function, so that its own derivative (for a
    # Hessian) can be given too; the log density's derivative is read off
    # it, so a gradient costs one call. `c` (the model) is an integer: its
    # tangent is float0 and is ignored.
    @jax.custom_jvp
    def lp_grad(x, c):
        return call(lpg_host, x, c, ((), (d,)))

    @lp_grad.defjvp
    def _lp_grad_jvp(primals, tangents):
        (x, c), (t, _) = primals, tangents
        lp, g, h = call(lpgh_host, x, c, ((), (d,), (d, d)))
        return (lp, g), (jnp.dot(g, t), h @ t)

    @jax.custom_jvp
    def logdensity(x, c):
        return lp_grad(x, c)[0]

    @logdensity.defjvp
    def _logdensity_jvp(primals, tangents):
        (x, c), (t, _) = primals, tangents
        lp, g = lp_grad(x, c)
        return lp, jnp.dot(g, t)

    if per_chain:
        return logdensity
    zero = jnp.zeros((), int)
    return lambda x: logdensity(x, zero)
