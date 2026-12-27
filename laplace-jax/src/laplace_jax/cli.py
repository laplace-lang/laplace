"""The process `laplace-sample sample --backend jax` runs:
`python -m laplace_jax.cli`.

It reads one JSON line of settings on stdin, then the target's data (the
line's `data_bytes` bytes: little-endian f64 and i64), samples, and writes frames to
stdout, which laplace-sample turns into the same CmdStan-style CSV files the
Rust backend writes (one writer for both backends, so the format cannot
drift). A frame is one type byte, the payload's length as a little-endian
u64, and the payload:

- `H` (JSON): the target's dimension and column names, the names the kernel
  reports with `stat()`, and the JAX version,
  device and precision, for the CSV header;
- `A` (JSON): each chain's tuning after warmup (the adapted step size and
  metric, and the trajectory length), for CmdStan's adaptation block and
  the `laplace_trajectory_length` line;
- `D` (binary): saved draws: u32 chains, u32 rows, u32 columns, then
  little-endian f64 values in (chain, row, column) order; the columns are
  `lp__`, `accept_stat__`, `n_grad__`, `n_logp__`, `n_hess__`, then what
  the kernel reports with `stat()` (in the order of `H`'s `stats`), then the
  parameters. The counts cover every iteration since the previous saved
  row, so they add up to the run's cost whatever `thin` is (as on the CPU
  backend);
- `E` (JSON): `{"message": ...}`: the run failed;
- `Z`: done.

Output is cut into stretches of iterations. The next stretch is dispatched
to the device before the last one is copied off it, so the device keeps
sampling while laplace-sample writes text.

Anything the target prints goes to stderr: stdout carries only frames.
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
import traceback
from pathlib import Path

import numpy as np

#: The most f64 values one `D` frame holds (64 MiB).
FRAME_VALUES = 1 << 23

#: Iterations per stretch. Run lengths are usually multiples of it: the end
#: of a last, partial stretch is computed and thrown away.
BLOCK = 100


class TargetError(ValueError):
    """`--target` names something that is not a usable log density."""


def _load(path: str, name: str):
    p = Path(path)
    if not p.is_file():
        raise TargetError(f"{path} does not exist")
    spec = importlib.util.spec_from_file_location(name, p)
    module = importlib.util.module_from_spec(spec)
    # The target may import modules beside it.
    sys.path.insert(0, str(p.resolve().parent))
    spec.loader.exec_module(module)
    return module


def load_target(arg: str):
    """`file.py:fn` -> `(fn, param_names)`. The module says the dimension
    with `PARAM_NAMES` (the CSV columns) or `DIM` (columns `q.1`, ...)."""
    path, sep, fn_name = arg.rpartition(":")
    if not sep or not path.endswith(".py") or not fn_name.isidentifier():
        raise TargetError(f"--target expects file.py:function, got `{arg}`")
    module = _load(path, "laplace_target")
    fn = getattr(module, fn_name, None)
    if not callable(fn):
        raise TargetError(f"{path} has no function `{fn_name}`")
    names = getattr(module, "PARAM_NAMES", None)
    dim = getattr(module, "DIM", None)
    if names is not None:
        names = [str(n) for n in names]
        if dim is not None and int(dim) != len(names):
            raise TargetError(
                f"{path}: DIM = {dim} but PARAM_NAMES has {len(names)} names"
            )
    elif dim is not None:
        names = [f"q.{i}" for i in range(1, int(dim) + 1)]
    else:
        raise TargetError(
            f"{path} must say the target's dimension: PARAM_NAMES = [...] (the CSV "
            "columns) or DIM = n"
        )
    if not names:
        raise TargetError(f"{path}: the target has no parameters")
    return fn, names


class Frames:
    def __init__(self, out):
        self.out = out

    def send(self, kind: bytes, payload: bytes) -> None:
        self.out.write(kind + struct.pack("<Q", len(payload)) + payload)
        self.out.flush()

    def json(self, kind: bytes, value) -> None:
        self.send(kind, json.dumps(value).encode())

    def draws(self, block: np.ndarray) -> None:
        c, r, k = block.shape
        data = np.ascontiguousarray(block, dtype="<f8").tobytes()
        self.send(b"D", struct.pack("<III", c, r, k) + data)


def run(cfg: dict, frames: Frames) -> None:
    import jax
    import jax.numpy as jnp

    import laplace_jax
    from .run import Runner, random_inits

    # Before the target is loaded: its arrays take the run's precision.
    laplace_jax.use_precision(cfg.get("precision", "float64"))
    if "stan" in cfg:
        # A Stan model through BridgeStan (conformance testing): laplace
        # compiled it; the draws go back unconstrained and laplace-sample
        # constrains them, as the CPU backend does.
        from .stan import StanModel, per_chain_logdensity

        s = cfg["stan"]
        data, seed = s.get("data"), s.get("seed", 0)
        if isinstance(data, list):
            # One data set (a path or a JSON string) per chain: SBC.
            if len(data) != cfg["chains"]:
                raise TargetError(f"{len(data)} data sets for {cfg['chains']} chains")
            models = [StanModel(s["library"], d, seed) for d in data]
            model, fn = models[0], per_chain_logdensity(models)
        else:
            model = StanModel(s["library"], data, seed)
            fn = model.logdensity()
        if model.dim == 0:
            raise TargetError(f"the Stan model `{model.name}` has no parameters")
        names = model.unc_names
    elif "lapis_target" in cfg:
        # A .lapsampler's target { } (JAX step 5): laplace checked the data
        # and compiled the functions; the draws go back unconstrained.
        from .target import build

        fn, names = build(cfg["lapis_target"], cfg.get("data", b""))
    else:
        fn, names = load_target(cfg["target"])
    dim = len(names)
    kernel = _load(cfg["kernel"], "laplace_kernel")
    device = jax.devices()[0]
    frames.json(b"H", {
        "dim": dim,
        "param_names": names,
        "stats": list(kernel.STATS),
        "jax_version": jax.__version__,
        "runtime_version": laplace_jax.__version__,
        "device": f"{device.platform} ({device.device_kind})",
        "precision": laplace_jax.precision(),
    })

    chains, warmup, draws = cfg["chains"], cfg["warmup"], cfg["draws"]
    thin = cfg.get("thin", 1)
    runner = Runner(
        kernel, fn, chains, dim, seed=cfg["seed"], num_warmup=warmup, num_draws=draws,
        tuning=cfg.get("tuning") or None, adapt=cfg.get("adapt", True),
        target_accept=cfg.get("target_accept"),
    )
    # Inits: Uniform(-R, R) on the unconstrained scale, from their own key.
    inits = random_inits(
        jax.random.fold_in(jax.random.key(cfg["seed"]), 0x1A17), chains, dim,
        cfg.get("init_radius", 2.0),
    )
    carry = runner.start(inits)
    # The most iterations in a stretch. The program is compiled for this
    # many whatever the run's length, so another --draws needs no compiling.
    rows = max(1, min(BLOCK, FRAME_VALUES // (chains * (dim + 5 + len(kernel.STATS)))))

    # Warmup: nothing saved, but errors are found a stretch at a time.
    start = 0
    while start < warmup:
        n = min(rows, warmup - start)
        carry, errors = runner.advance(carry, start, n, record=False, block=rows)
        runner.check(np.asarray(errors)[:, :n], start)
        runner.check_target(runner.target_errors(carry))
        start += n

    values = carry[1].values  # the adapted ones, with a chains axis
    adapted = {}
    length = getattr(kernel, "TRAJECTORY_LENGTH", None)
    for role, name in (("step_size", kernel.STEP_SIZE), ("metric", kernel.METRIC),
                       ("trajectory_length", length[0] if length else None)):
        if name is None:
            adapted[role] = None
        elif name in values:
            adapted[role] = np.asarray(values[name], dtype=np.float64).tolist()
        else:  # not adapted: the same value for every chain
            v = np.asarray(runner.tun[name], dtype=np.float64)
            adapted[role] = np.broadcast_to(v, (chains,) + v.shape).tolist()
    adapted["dense"] = bool(kernel.METRIC_DENSE)
    frames.json(b"A", adapted)

    since = np.zeros((chains, 3))  # counts since the last saved row

    def emit(begin: int, n: int, out, target_errors) -> None:
        nonlocal since
        runner.check_target(target_errors)
        out = jax.tree_util.tree_map(lambda a: np.asarray(a)[:, :n], out)
        qs, lps, acc, stats, counts, errors = out
        runner.check(errors, begin)
        k = np.arange(begin, begin + qs.shape[1]) - warmup
        keep = np.flatnonzero(k % thin == 0)
        # Running totals; a saved row takes what accumulated up to it.
        total = since[:, None, :] + np.cumsum(np.asarray(counts, dtype=np.float64), axis=1)
        if keep.size:
            at = total[:, keep, :]
            before = np.concatenate([np.zeros((chains, 1, 3)), at[:, :-1, :]], axis=1)
            before[:, 0, :] = 0.0
            block = np.concatenate(
                [np.asarray(lps)[:, keep, None], np.asarray(acc)[:, keep, None],
                 at - before, *(np.asarray(stats[s])[:, keep, None] for s in kernel.STATS),
                 np.asarray(qs)[:, keep, :]],
                axis=2,
            )
            frames.draws(block)
            since = total[:, -1, :] - at[:, -1, :]
        else:
            since = total[:, -1, :]

    pending = None
    end = warmup + draws
    while start < end:
        n = min(rows, end - start)
        carry, out = runner.advance(carry, start, n, block=rows)  # dispatched, not waited for
        if pending is not None:
            emit(*pending)  # copies the previous stretch while this one runs
        pending = (start, n, out, runner.target_errors(carry))
        start += n
    if pending is not None:
        emit(*pending)
    # Done, with what the iterations after the last saved row evaluated
    # (gradients, densities, Hessians; summed over chains): no row carries
    # them, and the reference suite counts every iteration.
    frames.json(b"Z", {"unsaved": since.sum(axis=0).tolist()})


def main() -> int:
    # The frames get their own copy of stdout, and stdout itself becomes
    # stderr: nothing the target prints can corrupt them, from Python or
    # from native code (a Stan model's `print` writes to C++'s std::cout).
    sys.stdout.flush()
    frames = Frames(os.fdopen(os.dup(1), "wb"))
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        cfg = json.loads(sys.stdin.buffer.readline())
        cfg["data"] = sys.stdin.buffer.read(cfg.get("data_bytes", 0))
        run(cfg, frames)
        return 0
    except Exception as e:  # noqa: BLE001 - reported to laplace-sample
        from .run import ChainError, PrecisionError
        from .target import DataError

        if isinstance(e, (ChainError, DataError, TargetError, PrecisionError)):
            message = str(e)
        else:
            traceback.print_exc()
            message = f"{type(e).__name__}: {e}"
        try:
            frames.json(b"E", {"message": message})
        except BrokenPipeError:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
