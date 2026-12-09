"""The runtime's version, and the check an emitted kernel module makes."""

__version__ = "0.5.0"


def _major_minor(v: str) -> tuple[int, int]:
    parts = v.split(".")
    return int(parts[0]), int(parts[1])


def require(version: str) -> None:
    """Called by every emitted kernel module with the compiler's version.

    The kernel interface may change between minor versions (0.x), so the
    runtime must have the same MAJOR.MINOR as the compiler that emitted the
    module. A different patch version is fine.
    """
    if _major_minor(version) != _major_minor(__version__):
        raise ImportError(
            f"this kernel was compiled by laplace {version}, but laplace-jax is "
            f"{__version__}; install the matching runtime: "
            f'pip install "laplace-jax=={version}"'
        )
