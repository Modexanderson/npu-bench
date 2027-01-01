"""npu-bench: benchmarking toolkit for NPUs and on-device AI accelerators."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("npu-bench")
except PackageNotFoundError:
    # Running from a source checkout without an editable install --
    # there's no installed distribution to read a version from.
    __version__ = "0.0.0+unknown"
