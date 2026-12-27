"""A model package's tests (JAX step 7): evaluate Lapis functions.

laplace (`laplace test` in a model package, through `laplace sampler
test-models`) reads the package's `tests/*.test.toml`, checks each tested
function under the target rules and compiles it to a module, as for a
`target { }`. It then runs

    python -m laplace_jax.model_test < cases.json

with one JSON object on stdin:

    {"cases": [{"module": "<path>", "args": [{"kind": ..., "value": ...}],
                "gradient": true, "seed": 1}]}

and reads one JSON object back on stdout, a result per case:

    {"cases": [{"value": -3.2, "gradient": {"finite": true,
                "error": 2e-9, "directions": 3}} | {"error": "<text>"}]}

`value` is the function's value (`"-inf"`, `"inf"` or `"nan"` as strings,
JSON having no such numbers). `gradient` (when asked for, and the value is
finite) checks JAX's gradient against central finite differences along
random directions in the space of every real-valued argument (`real`,
`vector`, `matrix`); `error` is the largest difference, scaled as
`|fd - grad . d| / max(1, |grad . d|)`, beyond what rounding in `f`
explains. Ints and arrays are held fixed. Always float64.
"""

from __future__ import annotations

import json
import math
import os
import sys

# Test cases are small: take GPU memory as needed rather than JAX's default
# 75% up front, so several test runs (or a test run beside a sampling run)
# can share one GPU. The user's own setting wins.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from . import runtime as _rt  # noqa: E402
from .target import _load_module, _value  # noqa: E402

#: Finite-difference directions per case.
DIRECTIONS = 3


def _num(x: float):
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def _is_real(kind) -> bool:
    return kind in ("real", "vector", "matrix")


def _gradient(fn, args, kinds, seed: int, f0: float) -> dict:
    """Check `grad fn` against central differences."""
    which = [i for i, k in enumerate(kinds) if _is_real(k)]
    if not which:
        return {"finite": True, "error": 0.0, "directions": 0}
    xs = [jnp.asarray(args[i], dtype=jnp.float64) for i in which]

    def f(*reals):
        call = list(args)
        for i, x in zip(which, reals):
            call[i] = x
        return fn(*call)

    grads = jax.grad(f, argnums=tuple(range(len(xs))))(*xs)
    finite = all(bool(jnp.all(jnp.isfinite(g))) for g in grads)
    if not finite:
        return {"finite": False, "error": None, "directions": 0}
    scale = max([1.0] + [float(jnp.max(jnp.abs(x))) for x in xs if x.size])
    h = 1e-6 * scale
    f_jit = jax.jit(f)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(DIRECTIONS):
        ds = [rng.standard_normal(x.shape) for x in xs]
        norm = math.sqrt(sum(float(np.sum(d * d)) for d in ds)) or 1.0
        ds = [jnp.asarray(d / norm) for d in ds]
        up = float(f_jit(*[x + h * d for x, d in zip(xs, ds)]))
        down = float(f_jit(*[x - h * d for x, d in zip(xs, ds)]))
        fd = (up - down) / (2 * h)
        exact = sum(float(jnp.sum(g * d)) for g, d in zip(grads, ds))
        if not math.isfinite(fd):
            return {"finite": True, "error": None, "directions": DIRECTIONS,
                    "note": "a finite-difference step left the support"}
        # What rounding in f alone can explain: a few ulps of |f| over 2h.
        rounding = 8 * np.finfo(np.float64).eps * max(abs(f0), abs(up), abs(down)) / h
        err = max(0.0, abs(fd - exact) - rounding) / max(1.0, abs(exact))
        worst = max(worst, err)
    return {"finite": True, "error": worst, "directions": DIRECTIONS}


def run_case(case: dict) -> dict:
    try:
        module = _load_module(case["module"])
        fn = module.TARGET
        kinds = [a["kind"] for a in case["args"]]
        args = [_value(a["kind"], a["value"]) for a in case["args"]]
        if hasattr(module, "TARGET_CHECKED"):
            code = int(module.TARGET_CHECKED(_rt.no_error(), *args)[1])
            if code:
                return {"error": module.SITES[code]}
        value = float(fn(*args))
        out = {"value": _num(value)}
        if case.get("gradient") and math.isfinite(value):
            out["gradient"] = _gradient(fn, args, kinds, int(case.get("seed", 1)), value)
        return out
    except Exception as e:  # reported per case; the others still run
        return {"error": f"{type(e).__name__}: {e}"}


def main() -> int:
    cfg = json.loads(sys.stdin.read())
    results = [run_case(c) for c in cfg["cases"]]
    info = {
        "jax_version": jax.__version__,
        "device": jax.devices()[0].platform,
    }
    sys.stdout.write(json.dumps({"cases": results, **info}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
