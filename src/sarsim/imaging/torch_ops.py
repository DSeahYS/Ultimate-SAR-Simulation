"""Optional lazy-import boundary for torchsar (Apache-2.0) utilities.

PyTorch and torchsar are intentionally excluded from the core ``sarsim`` runtime
dependencies so the base environment stays lightweight. Callers that want
torchsar-based differentiable SAR helpers can probe availability through this module.
"""

from __future__ import annotations

import importlib
from typing import Any

TORCHSAR_LICENSE = "Apache-2.0"
TORCHSAR_INSTALL_GUIDANCE = (
    "torchsar (Apache-2.0) is not installed. Install it optionally via "
    "`pip install torchsar` in a PyTorch-enabled environment."
)


def is_torchsar_available() -> tuple[bool, str]:
    """Check whether ``torchsar`` (and ``torch``) can be imported cleanly."""
    try:
        importlib.import_module("torch")
    except ImportError:
        return False, TORCHSAR_INSTALL_GUIDANCE
    try:
        mod = importlib.import_module("torchsar")
    except ImportError:
        return False, TORCHSAR_INSTALL_GUIDANCE
    version = str(getattr(mod, "__version__", "unknown"))
    return True, f"torchsar {version} ({TORCHSAR_LICENSE})"


def torchsar_version() -> str | None:
    """Return the installed ``torchsar`` version string, or ``None`` if unavailable."""
    try:
        mod = importlib.import_module("torchsar")
    except ImportError:
        return None
    return str(getattr(mod, "__version__", "unknown"))


def require_torchsar() -> Any:
    """Lazily import and return the ``torchsar`` module or raise ``ImportError``."""
    try:
        importlib.import_module("torch")
        return importlib.import_module("torchsar")
    except ImportError as exc:
        raise ImportError(TORCHSAR_INSTALL_GUIDANCE) from exc


__all__ = [
    "TORCHSAR_INSTALL_GUIDANCE",
    "TORCHSAR_LICENSE",
    "is_torchsar_available",
    "require_torchsar",
    "torchsar_version",
]
