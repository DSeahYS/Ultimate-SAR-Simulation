from __future__ import annotations

import math
from typing import overload

import numpy as np
from numpy.typing import NDArray

C0: float = 299_792_458.0
EPS0: float = 8.8541878128e-12

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@overload
def rcs_to_dbsm(rcs_m2: float) -> float: ...


@overload
def rcs_to_dbsm(rcs_m2: FloatArray) -> FloatArray: ...


def rcs_to_dbsm(rcs_m2: float | FloatArray) -> float | FloatArray:
    floor = 1.0e-30
    if isinstance(rcs_m2, np.ndarray):
        return np.asarray(10.0 * np.log10(np.maximum(rcs_m2, floor)), dtype=np.float64)
    return float(10.0 * math.log10(max(float(rcs_m2), floor)))


@overload
def flat_plate_rcs_m2(
    a_m: float,
    b_m: float,
    wavelength_m: float,
    theta_rad: float = 0.0,
    phi_rad: float = 0.0,
) -> float: ...


@overload
def flat_plate_rcs_m2(
    a_m: float,
    b_m: float,
    wavelength_m: float,
    theta_rad: FloatArray,
    phi_rad: float | FloatArray = 0.0,
) -> FloatArray: ...


def flat_plate_rcs_m2(
    a_m: float,
    b_m: float,
    wavelength_m: float,
    theta_rad: float | FloatArray = 0.0,
    phi_rad: float | FloatArray = 0.0,
) -> float | FloatArray:
    """Exact physical-optics monostatic RCS of a rectangular PEC plate (a_m x b_m).

    ``theta_rad`` is the incidence angle off normal in the plane spanning ``a_m``
    (azimuth when plate normal points toward boresight), and ``phi_rad`` is the
    orthogonal elevation angle spanning ``b_m``.
    """
    k0 = 2.0 * math.pi / wavelength_m
    peak = 4.0 * math.pi * (a_m * b_m) ** 2 / (wavelength_m**2)
    is_scalar = not isinstance(theta_rad, np.ndarray) and not isinstance(phi_rad, np.ndarray)
    theta = np.asarray(theta_rad, dtype=np.float64)
    phi = np.asarray(phi_rad, dtype=np.float64)
    arg_x = k0 * a_m * np.sin(theta) * np.cos(phi) / np.pi
    arg_y = k0 * b_m * np.sin(phi) / np.pi
    pattern = (np.cos(theta) * np.cos(phi) * np.sinc(arg_x) * np.sinc(arg_y)) ** 2
    rcs = peak * pattern
    if is_scalar:
        return float(rcs)
    return np.asarray(rcs, dtype=np.float64)


def dihedral_rcs_m2(
    a_m: float,
    b_m: float,
    wavelength_m: float,
    aspect_off_boresight_rad: float = 0.0,
) -> float:
    """Monostatic double-bounce PO RCS of a right-angle PEC dihedral (plates a_m x b_m).

    At boresight (45 deg from each face), ``sigma = 8 * pi * (a_m * b_m)^2 / lambda^2``.
    Off boresight within ``|aspect| < pi/4`` in the plane perpendicular to the crease,
    the effective retroreflective aperture width tapers as ``2 * a_m * sin(pi/4 - |aspect|)``.
    """
    eff_angle = 0.25 * math.pi - abs(float(aspect_off_boresight_rad))
    if eff_angle <= 0.0:
        return 0.0
    w_eff = 2.0 * a_m * math.sin(eff_angle)
    return float(4.0 * math.pi * (w_eff * b_m) ** 2 / (wavelength_m**2))


def trihedral_rcs_m2(a_m: float, wavelength_m: float) -> float:
    """Boresight monostatic RCS of a triangular PEC trihedral with inner edge ``a_m``."""
    return float(4.0 * math.pi * (a_m**4) / (3.0 * (wavelength_m**2)))


@overload
def fresnel_reflection_sp(
    cos_theta_i: float,
    eps_rel_real: float,
    eps_rel_imag: float = 0.0,
    conductivity_s_m: float = 0.0,
    freq_hz: float = 10.0e9,
) -> tuple[complex, complex]: ...


@overload
def fresnel_reflection_sp(
    cos_theta_i: FloatArray,
    eps_rel_real: float,
    eps_rel_imag: float = 0.0,
    conductivity_s_m: float = 0.0,
    freq_hz: float = 10.0e9,
) -> tuple[ComplexArray, ComplexArray]: ...


def fresnel_reflection_sp(
    cos_theta_i: float | FloatArray,
    eps_rel_real: float,
    eps_rel_imag: float = 0.0,
    conductivity_s_m: float = 0.0,
    freq_hz: float = 10.0e9,
) -> tuple[complex, complex] | tuple[ComplexArray, ComplexArray]:
    """Complex TE (s) and TM (p) Fresnel reflection coefficients from vacuum.

    Uses ``exp(+j*omega*t)`` convention matching ``sionna.rt.utils``:
    ``eps_c = eps_rel_real - j * (eps_rel_imag + sigma / (2*pi*f*eps_0))``.
    """
    omega = 2.0 * math.pi * freq_hz
    eff_imag = max(0.0, eps_rel_imag) + max(0.0, conductivity_s_m) / (omega * EPS0)
    eps_c = complex(eps_rel_real, -eff_imag)
    is_scalar = not isinstance(cos_theta_i, np.ndarray)
    c = np.clip(np.asarray(cos_theta_i, dtype=np.float64), 0.0, 1.0)
    sin2 = 1.0 - c * c
    root = np.sqrt(eps_c - sin2 + 0j)
    # Passive branch for exp(+j*omega*t): Im(root) <= 0, Re(root) >= 0.
    flip = (root.imag > 0.0) | ((root.imag == 0.0) & (root.real < 0.0))
    root = np.where(flip, -root, root)
    r_s = (c - root) / (c + root)
    r_p = (eps_c * c - root) / (eps_c * c + root)
    if is_scalar:
        return complex(r_s.item()), complex(r_p.item())
    return np.asarray(r_s, dtype=np.complex128), np.asarray(r_p, dtype=np.complex128)
