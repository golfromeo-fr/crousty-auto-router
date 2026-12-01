"""Local gateway for Alibaba Model Studio's `auto` router model."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("crousty-auto-router")  # pyproject.toml is the single source
except PackageNotFoundError:  # imported from a source checkout that was never installed
    __version__ = "0.0.0"
