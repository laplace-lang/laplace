"""The runtime's version, and the check an emitted kernel module makes."""

__version__ = "0.7.2"


def _parts(v: str) -> tuple[int, int, int]:
    major, minor, patch = v.split(".")[:3]
    return int(major), int(minor), int(patch)


def require(version: str) -> None:
    """Called by every emitted kernel module with the compiler's version.

    The kernel interface may change between minor versions (0.x), so the
    runtime must have the same MAJOR.MINOR as the compiler that emitted the
    module, and at least its patch version: a newer compiler may use
    functions an older runtime does not have.
    """
    kernel, runtime = _parts(version), _parts(__version__)
    if kernel[:2] != runtime[:2] or kernel[2] > runtime[2]:
        raise ImportError(
            f"this kernel was compiled by laplace {version}, but laplace-jax is "
            f"{__version__}; install the matching runtime: "
            f'pip install "laplace-jax=={version}"'
        )
