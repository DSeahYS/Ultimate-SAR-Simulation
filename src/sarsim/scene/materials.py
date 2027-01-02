from __future__ import annotations

import math
from dataclasses import dataclass

_EPS0_F_M = 8.854187817e-12


@dataclass(frozen=True, slots=True)
class MaterialProperties:
    id: str
    rel_permittivity_real: float
    rel_permittivity_imag: float
    conductivity_s_m: float
    rms_height_m: float
    correlation_length_m: float
    pec: bool = False

    def __post_init__(self) -> None:
        if self.rel_permittivity_real < 1.0:
            raise ValueError(
                f"rel_permittivity_real must be >= 1.0, got {self.rel_permittivity_real}"
            )
        if self.rel_permittivity_imag < 0.0:
            raise ValueError(
                f"rel_permittivity_imag must be >= 0.0, got {self.rel_permittivity_imag}"
            )
        if self.conductivity_s_m < 0.0:
            raise ValueError(f"conductivity_s_m must be >= 0.0, got {self.conductivity_s_m}")
        if self.rms_height_m < 0.0:
            raise ValueError(f"rms_height_m must be >= 0.0, got {self.rms_height_m}")
        if self.correlation_length_m < 0.0:
            raise ValueError(
                f"correlation_length_m must be >= 0.0, got {self.correlation_length_m}"
            )


DEFAULT_MATERIALS: dict[str, MaterialProperties] = {
    "pec": MaterialProperties(
        id="pec",
        rel_permittivity_real=1.0,
        rel_permittivity_imag=0.0,
        conductivity_s_m=1.0e7,
        rms_height_m=0.0,
        correlation_length_m=1.0,
        pec=True,
    ),
    "concrete": MaterialProperties(
        id="concrete",
        rel_permittivity_real=5.5,
        rel_permittivity_imag=0.6,
        conductivity_s_m=0.05,
        rms_height_m=0.003,
        correlation_length_m=0.05,
    ),
    "asphalt": MaterialProperties(
        id="asphalt",
        rel_permittivity_real=4.2,
        rel_permittivity_imag=0.2,
        conductivity_s_m=0.01,
        rms_height_m=0.002,
        correlation_length_m=0.04,
    ),
    "grass": MaterialProperties(
        id="grass",
        rel_permittivity_real=6.0,
        rel_permittivity_imag=1.2,
        conductivity_s_m=0.08,
        rms_height_m=0.025,
        correlation_length_m=0.15,
    ),
    "gravel": MaterialProperties(
        id="gravel",
        rel_permittivity_real=4.5,
        rel_permittivity_imag=0.3,
        conductivity_s_m=0.02,
        rms_height_m=0.015,
        correlation_length_m=0.08,
    ),
    "dry_soil": MaterialProperties(
        id="dry_soil",
        rel_permittivity_real=3.5,
        rel_permittivity_imag=0.2,
        conductivity_s_m=0.01,
        rms_height_m=0.012,
        correlation_length_m=0.12,
    ),
    "wet_soil": MaterialProperties(
        id="wet_soil",
        rel_permittivity_real=15.0,
        rel_permittivity_imag=4.5,
        conductivity_s_m=0.35,
        rms_height_m=0.012,
        correlation_length_m=0.12,
    ),
    "water_calm": MaterialProperties(
        id="water_calm",
        rel_permittivity_real=55.0,
        rel_permittivity_imag=35.0,
        conductivity_s_m=4.0,
        rms_height_m=0.005,
        correlation_length_m=0.25,
    ),
    "water_choppy": MaterialProperties(
        id="water_choppy",
        rel_permittivity_real=55.0,
        rel_permittivity_imag=35.0,
        conductivity_s_m=4.0,
        rms_height_m=0.04,
        correlation_length_m=0.30,
    ),
    "metal_steel": MaterialProperties(
        id="metal_steel",
        rel_permittivity_real=1.0,
        rel_permittivity_imag=0.0,
        conductivity_s_m=1.4e6,
        rms_height_m=0.0005,
        correlation_length_m=0.05,
    ),
    "brick": MaterialProperties(
        id="brick",
        rel_permittivity_real=4.4,
        rel_permittivity_imag=0.3,
        conductivity_s_m=0.02,
        rms_height_m=0.004,
        correlation_length_m=0.04,
    ),
    "wood": MaterialProperties(
        id="wood",
        rel_permittivity_real=2.1,
        rel_permittivity_imag=0.15,
        conductivity_s_m=0.005,
        rms_height_m=0.002,
        correlation_length_m=0.05,
    ),
}


def get_material(material_id: str) -> MaterialProperties:
    mat = DEFAULT_MATERIALS.get(material_id)
    if mat is None:
        valid = ", ".join(sorted(DEFAULT_MATERIALS))
        raise ValueError(f"Unknown material_id {material_id!r}. Valid materials: {valid}")
    return mat


def effective_complex_permittivity(material: MaterialProperties, freq_hz: float) -> complex:
    if freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be > 0, got {freq_hz}")
    loss = material.rel_permittivity_imag + material.conductivity_s_m / (
        2.0 * math.pi * freq_hz * _EPS0_F_M
    )
    return complex(material.rel_permittivity_real, -loss)
