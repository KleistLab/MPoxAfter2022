"""Explicit temporal-network mpox simulation and calibration tools."""

try:
    from ._engine import simulate
except ImportError as error:
    raise ImportError(
        "The C++ engine is not built. Run "
        "`cd codes/explicit_network_simulator && "
        "python3 setup.py build_ext --inplace`."
    ) from error

__all__ = ["simulate"]
