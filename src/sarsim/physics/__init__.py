from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sarsim.physics.analytical import (
    C0,
    EPS0,
    dihedral_rcs_m2,
    flat_plate_rcs_m2,
    fresnel_reflection_sp,
    rcs_to_dbsm,
    trihedral_rcs_m2,
)
from sarsim.physics.optix_probe import has_functional_optix, probe_optix_prerequisites

if TYPE_CHECKING:
    from sarsim.physics.sionna_backend import SceneTriangleSet, SionnaRTBackend

__all__ = [
    "C0",
    "EPS0",
    "SceneTriangleSet",
    "SionnaRTBackend",
    "dihedral_rcs_m2",
    "flat_plate_rcs_m2",
    "fresnel_reflection_sp",
    "has_functional_optix",
    "probe_optix_prerequisites",
    "rcs_to_dbsm",
    "trihedral_rcs_m2",
]


def __getattr__(name: str) -> Any:
    if name in {"SceneTriangleSet", "SionnaRTBackend"}:
        from sarsim.physics import sionna_backend

        return getattr(sionna_backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
