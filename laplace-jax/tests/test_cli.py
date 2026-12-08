"""`python -m laplace_jax.cli`: the target loader and the frames."""

import io
import json
import struct

import numpy as np
import pytest

from laplace_jax.cli import Frames, TargetError, load_target


def _write(tmp_path, body):
    p = tmp_path / "t.py"
    p.write_text("import jax.numpy as jnp\n" + body)
    return str(p)


def test_names_come_from_param_names_or_dim(tmp_path):
    p = _write(tmp_path, "PARAM_NAMES = ['mu', 'tau']\ndef f(x):\n    return -jnp.sum(x * x)\n")
    fn, names = load_target(p + ":f")
    assert names == ["mu", "tau"] and float(fn(jnp_zeros(2))) == 0.0
    p = _write(tmp_path, "DIM = 3\ndef f(x):\n    return -jnp.sum(x * x)\n")
    assert load_target(p + ":f")[1] == ["q.1", "q.2", "q.3"]


def jnp_zeros(n):
    import jax.numpy as jnp

    return jnp.zeros(n)


@pytest.mark.parametrize("body,arg,msg", [
    ("def f(x):\n    return 0.0\n", ":f", "PARAM_NAMES"),
    ("DIM = 2\n", ":g", "no function `g`"),
    ("DIM = 2\nPARAM_NAMES = ['a']\ndef f(x):\n    return 0.0\n", ":f", "DIM = 2 but"),
    ("DIM = 2\ndef f(x):\n    return 0.0\n", "", "file.py:function"),
])
def test_target_errors(tmp_path, body, arg, msg):
    p = _write(tmp_path, body)
    with pytest.raises(TargetError, match=msg):
        load_target(p + arg)


def test_frames():
    buf = io.BytesIO()
    f = Frames(buf)
    f.json(b"H", {"dim": 2})
    f.draws(np.arange(6, dtype=float).reshape(1, 2, 3))
    f.send(b"Z", b"")
    b = buf.getvalue()
    assert b[:1] == b"H"
    n = struct.unpack("<Q", b[1:9])[0]
    assert json.loads(b[9:9 + n]) == {"dim": 2}
    rest = b[9 + n:]
    assert rest[:1] == b"D"
    m = struct.unpack("<Q", rest[1:9])[0]
    payload = rest[9:9 + m]
    assert struct.unpack("<III", payload[:12]) == (1, 2, 3)
    assert list(np.frombuffer(payload[12:], "<f8")) == [0, 1, 2, 3, 4, 5]
    assert rest[9 + m:] == b"Z" + struct.pack("<Q", 0)
