"""Atmospheric delay screens and solid-Earth-tide displacement for InSAR.

Sign conventions
----------------
All SLC signals follow the ``sarsim`` CPHD/SICD carrier convention
``s(R) = A * exp(-j * 4 * pi * f * R / c)``.

* A positive one-way excess path delay ``delta_r_m > 0`` (e.g. troposphere)
  shifts the signal phase by ``delta_phi_signal_rad = -4 * pi * f * delta_r_m / c``.
* In a repeat-pass interferogram formed as ``ifg = ref * conj(sec)`` where
  ``sec`` experiences ``delta_r_m``, the interferometric phase is
  ``delta_phi_ifgram_rad = +4 * pi * f * delta_r_m / c``.
* Ionospheric plasma induces a phase *advance*
  ``delta_r_phase_m = -40.3 * STEC / f**2 < 0`` and an equal-magnitude
  group *delay* ``delta_r_group_m = +40.3 * STEC / f**2 > 0``.
  Consequently the two-way signal phase shift is
  ``+(4 * pi * 40.3 / c) * STEC / f`` (strictly proportional to ``TEC / f``),
  while ``ref * conj(sec)`` carries ``-(4 * pi * 40.3 / c) * STEC / f`` —
  opposite in sign to non-dispersive tropospheric delay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

C0_MPS = 299_792_458.0
K_IONO_M3_PER_S2 = 40.3
TECU_TO_EL_M2 = 1.0e16
EARTH_RADIUS_M = 6_371_000.0
DEFAULT_IONO_SHELL_HEIGHT_M = 450_000.0

# IERS degree-2 nominal Love and Shida numbers for solid-Earth tides.
LOVE_H2 = 0.6078
SHIDA_L2 = 0.0847
GM_EARTH = 3.986004418e14
GM_MOON = 4.9048695e12
GM_SUN = 1.3271244e20

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex64] | NDArray[np.complex128]


@dataclass(slots=True, frozen=True)
class IonosphericDelayResult:
    stec_el_m2: FloatArray | float
    phase_range_advance_m: FloatArray | float
    group_range_delay_m: FloatArray | float
    signal_phase_rad: FloatArray | float
    ifgram_phase_rad: FloatArray | float


def saastamoinen_zhd_m(
    pressure_hpa: float | FloatArray,
    lat_deg: float | FloatArray,
    height_m: float | FloatArray = 0.0,
) -> FloatArray | float:
    """Compute Saastamoinen zenith hydrostatic delay [m]."""
    lat_rad = np.deg2rad(lat_deg)
    height_km = np.asarray(height_m, dtype=np.float64) * 1.0e-3
    denom = 1.0 - 0.00266 * np.cos(2.0 * lat_rad) - 0.00028 * height_km
    zhd = 0.0022768 * np.asarray(pressure_hpa, dtype=np.float64) / denom
    if np.ndim(zhd) == 0:
        return float(zhd)
    return np.asarray(zhd, dtype=np.float64)


def tropospheric_slant_delay_m(
    zenith_hydrostatic_m: float | FloatArray,
    zenith_wet_m: float | FloatArray,
    incidence_deg: float | FloatArray,
) -> FloatArray | float:
    """Compute positive one-way tropospheric slant path delay [m]."""
    inc = np.asarray(incidence_deg, dtype=np.float64)
    if np.any((inc < 0.0) | (inc >= 89.0)):
        raise ValueError("incidence_deg must lie in [0, 89) degrees")
    mapping = 1.0 / np.cos(np.deg2rad(inc))
    delay = (
        np.asarray(zenith_hydrostatic_m, dtype=np.float64)
        + np.asarray(zenith_wet_m, dtype=np.float64)
    ) * mapping
    if np.ndim(delay) == 0:
        return float(delay)
    return np.asarray(delay, dtype=np.float64)


def ionospheric_thin_shell_mapping(
    incidence_deg: float | FloatArray,
    shell_height_m: float = DEFAULT_IONO_SHELL_HEIGHT_M,
) -> FloatArray | float:
    """Compute thin-shell ionospheric obliquity factor."""
    inc = np.asarray(incidence_deg, dtype=np.float64)
    if np.any((inc < 0.0) | (inc >= 90.0)):
        raise ValueError("incidence_deg must lie in [0, 90) degrees")
    sin_z = (EARTH_RADIUS_M / (EARTH_RADIUS_M + float(shell_height_m))) * np.sin(np.deg2rad(inc))
    factor = 1.0 / np.sqrt(np.maximum(1.0 - sin_z * sin_z, 1.0e-12))
    if np.ndim(factor) == 0:
        return float(factor)
    return np.asarray(factor, dtype=np.float64)


def ionospheric_dispersive_delay(
    vtec_el_m2: float | FloatArray,
    freq_hz: float | FloatArray,
    incidence_deg: float | FloatArray = 0.0,
    *,
    shell_height_m: float = DEFAULT_IONO_SHELL_HEIGHT_M,
) -> IonosphericDelayResult:
    """Compute first-order dispersive ionospheric delay and phase (``~ TEC / f``)."""
    freq = np.asarray(freq_hz, dtype=np.float64)
    if np.any(freq <= 0.0):
        raise ValueError("freq_hz must be strictly positive")
    vtec = np.asarray(vtec_el_m2, dtype=np.float64)
    if np.any(vtec < 0.0):
        raise ValueError("vtec_el_m2 must be non-negative")

    mapping = np.asarray(
        ionospheric_thin_shell_mapping(incidence_deg, shell_height_m=shell_height_m),
        dtype=np.float64,
    )
    stec = vtec * mapping
    phase_range_m = -K_IONO_M3_PER_S2 * stec / (freq * freq)
    group_range_m = +K_IONO_M3_PER_S2 * stec / (freq * freq)
    signal_phase_rad = -(4.0 * math.pi * freq / C0_MPS) * phase_range_m
    ifgram_phase_rad = -signal_phase_rad

    scalar = (
        np.ndim(stec) == 0
        and np.ndim(phase_range_m) == 0
        and np.ndim(signal_phase_rad) == 0
    )
    if scalar:
        return IonosphericDelayResult(
            stec_el_m2=float(stec),
            phase_range_advance_m=float(phase_range_m),
            group_range_delay_m=float(group_range_m),
            signal_phase_rad=float(signal_phase_rad),
            ifgram_phase_rad=float(ifgram_phase_rad),
        )
    return IonosphericDelayResult(
        stec_el_m2=np.asarray(stec, dtype=np.float64),
        phase_range_advance_m=np.asarray(phase_range_m, dtype=np.float64),
        group_range_delay_m=np.asarray(group_range_m, dtype=np.float64),
        signal_phase_rad=np.asarray(signal_phase_rad, dtype=np.float64),
        ifgram_phase_rad=np.asarray(ifgram_phase_rad, dtype=np.float64),
    )


def _julian_date(epoch: datetime) -> float:
    dt = epoch.astimezone(UTC) if epoch.tzinfo is not None else epoch.replace(tzinfo=UTC)
    year = dt.year
    month = dt.month
    day = dt.day + (
        dt.hour + (dt.minute + (dt.second + dt.microsecond * 1.0e-6) / 60.0) / 60.0
    ) / 24.0
    if month <= 2:
        year -= 1
        month += 12
    a = year // 100
    b = 2 - a + a // 4
    return math.floor(365.25 * (year + 4716)) + math.floor(30.6001 * (month + 1)) + day + b - 1524.5


def _gmst_rad(jd: float) -> float:
    t = (jd - 2451545.0) / 36525.0
    gmst_deg = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t * t
        - (t * t * t) / 38710000.0
    )
    return math.radians(gmst_deg % 360.0)


def _eci_to_ecef(vec_eci: FloatArray, jd: float) -> FloatArray:
    th = _gmst_rad(jd)
    c, s = math.cos(th), math.sin(th)
    x = c * float(vec_eci[0]) + s * float(vec_eci[1])
    y = -s * float(vec_eci[0]) + c * float(vec_eci[1])
    z = float(vec_eci[2])
    return np.array([x, y, z], dtype=np.float64)


def _approx_sun_moon_ecef(epoch: datetime) -> tuple[FloatArray, FloatArray]:
    jd = _julian_date(epoch)
    d = jd - 2451545.0
    obliq = math.radians(23.4393 - 3.563e-7 * d)

    # Low-precision geocentric Sun position [m].
    mean_anom_s = math.radians((357.5291 + 0.98560028 * d) % 360.0)
    mean_lon_s = math.radians((280.4665 + 0.98564736 * d) % 360.0)
    ecl_lon_s = mean_lon_s + math.radians(1.9148) * math.sin(mean_anom_s) + math.radians(
        0.0200
    ) * math.sin(2.0 * mean_anom_s)
    r_sun = (1.00014 - 0.01671 * math.cos(mean_anom_s) - 0.00014 * math.cos(2.0 * mean_anom_s)) * (
        1.495978707e11
    )
    sun_eci = np.array(
        [
            r_sun * math.cos(ecl_lon_s),
            r_sun * math.cos(obliq) * math.sin(ecl_lon_s),
            r_sun * math.sin(obliq) * math.sin(ecl_lon_s),
        ],
        dtype=np.float64,
    )

    # Low-precision geocentric Moon position [m].
    l_m = math.radians((218.316 + 13.176396 * d) % 360.0)
    m_m = math.radians((134.963 + 13.064993 * d) % 360.0)
    f_m = math.radians((93.272 + 13.229350 * d) % 360.0)
    ecl_lon_m = l_m + math.radians(6.289) * math.sin(m_m)
    ecl_lat_m = math.radians(5.128) * math.sin(f_m)
    r_moon = (385_001.0 - 20_905.0 * math.cos(m_m)) * 1.0e3
    xm = r_moon * math.cos(ecl_lat_m) * math.cos(ecl_lon_m)
    ym = r_moon * math.cos(ecl_lat_m) * math.sin(ecl_lon_m)
    zm = r_moon * math.sin(ecl_lat_m)
    moon_eci = np.array(
        [
            xm,
            math.cos(obliq) * ym - math.sin(obliq) * zm,
            math.sin(obliq) * ym + math.cos(obliq) * zm,
        ],
        dtype=np.float64,
    )
    return _eci_to_ecef(sun_eci, jd), _eci_to_ecef(moon_eci, jd)


def _body_tide_ecef(
    site_unit: FloatArray,
    body_ecef_m: FloatArray,
    gm_body: float,
    love_h2: float = LOVE_H2,
    shida_l2: float = SHIDA_L2,
) -> FloatArray:
    dist = float(np.linalg.norm(body_ecef_m))
    if dist <= 0.0:
        raise ValueError("body_ecef_m must be non-zero")
    body_unit = body_ecef_m / dist
    cos_psi = float(np.dot(site_unit, body_unit))
    scale = (gm_body / GM_EARTH) * (EARTH_RADIUS_M**4) / (dist**3)
    radial = love_h2 * (1.5 * cos_psi * cos_psi - 0.5)
    tangential = 3.0 * shida_l2 * cos_psi * (body_unit - cos_psi * site_unit)
    return np.asarray(scale * (radial * site_unit + tangential), dtype=np.float64)


def solid_earth_tide_enu_m(
    lat_deg: float,
    lon_deg: float,
    epoch: datetime,
    *,
    sun_ecef_m: FloatArray | None = None,
    moon_ecef_m: FloatArray | None = None,
) -> FloatArray:
    """Compute degree-2 solid-Earth-tide displacement ``[east, north, up]`` [m]."""
    lat = math.radians(float(lat_deg))
    lon = math.radians(float(lon_deg))
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)

    up = np.array([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat], dtype=np.float64)
    east = np.array([-sin_lon, cos_lon, 0.0], dtype=np.float64)
    north = np.array([-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat], dtype=np.float64)

    if sun_ecef_m is None or moon_ecef_m is None:
        auto_sun, auto_moon = _approx_sun_moon_ecef(epoch)
        sun_vec = auto_sun if sun_ecef_m is None else np.asarray(sun_ecef_m, dtype=np.float64)
        moon_vec = auto_moon if moon_ecef_m is None else np.asarray(moon_ecef_m, dtype=np.float64)
    else:
        sun_vec = np.asarray(sun_ecef_m, dtype=np.float64)
        moon_vec = np.asarray(moon_ecef_m, dtype=np.float64)

    disp_ecef = _body_tide_ecef(up, moon_vec, GM_MOON) + _body_tide_ecef(up, sun_vec, GM_SUN)
    return np.array(
        [
            float(np.dot(disp_ecef, east)),
            float(np.dot(disp_ecef, north)),
            float(np.dot(disp_ecef, up)),
        ],
        dtype=np.float64,
    )


def solid_earth_tide_los_m(
    lat_deg: float,
    lon_deg: float,
    epoch: datetime,
    los_enu: FloatArray,
    *,
    sun_ecef_m: FloatArray | None = None,
    moon_ecef_m: FloatArray | None = None,
) -> float:
    """Project solid-Earth-tide displacement [m] onto a unit ENU line-of-sight vector."""
    los = np.asarray(los_enu, dtype=np.float64)
    norm = float(np.linalg.norm(los))
    if norm <= 0.0:
        raise ValueError("los_enu must be non-zero")
    disp_enu = solid_earth_tide_enu_m(
        lat_deg,
        lon_deg,
        epoch,
        sun_ecef_m=sun_ecef_m,
        moon_ecef_m=moon_ecef_m,
    )
    return float(np.dot(disp_enu, los / norm))


def inject_range_delay_phase(
    slc: ComplexArray,
    delta_r_m: float | FloatArray,
    wavelength_m: float,
) -> NDArray[np.complex64]:
    """Apply one-way range delay ``delta_r_m`` to an SLC under ``exp(-j 4 pi R / lambda)``."""
    if wavelength_m <= 0.0:
        raise ValueError("wavelength_m must be strictly positive")
    phase_rad = -(4.0 * math.pi / float(wavelength_m)) * np.asarray(delta_r_m, dtype=np.float64)
    shifted = np.asarray(slc, dtype=np.complex128) * np.exp(1j * phase_rad)
    return np.asarray(shifted, dtype=np.complex64)


def summary_dict(
    *,
    zhd_m: float,
    zwd_m: float,
    vtec_tecu: float,
    freq_hz: float,
    incidence_deg: float,
    lat_deg: float,
    lon_deg: float,
    epoch: datetime,
) -> dict[str, Any]:
    tropo_m = float(tropospheric_slant_delay_m(zhd_m, zwd_m, incidence_deg))
    iono = ionospheric_dispersive_delay(vtec_tecu * TECU_TO_EL_M2, freq_hz, incidence_deg)
    tide = solid_earth_tide_enu_m(lat_deg, lon_deg, epoch)
    return {
        "tropo_slant_delay_m": tropo_m,
        "iono_phase_range_advance_m": float(iono.phase_range_advance_m),
        "iono_group_range_delay_m": float(iono.group_range_delay_m),
        "iono_ifgram_phase_rad": float(iono.ifgram_phase_rad),
        "solid_earth_tide_enu_m": tide.tolist(),
    }


__all__ = [
    "C0_MPS",
    "DEFAULT_IONO_SHELL_HEIGHT_M",
    "EARTH_RADIUS_M",
    "K_IONO_M3_PER_S2",
    "LOVE_H2",
    "SHIDA_L2",
    "TECU_TO_EL_M2",
    "IonosphericDelayResult",
    "inject_range_delay_phase",
    "ionospheric_dispersive_delay",
    "ionospheric_thin_shell_mapping",
    "saastamoinen_zhd_m",
    "solid_earth_tide_enu_m",
    "solid_earth_tide_los_m",
    "summary_dict",
    "tropospheric_slant_delay_m",
]
