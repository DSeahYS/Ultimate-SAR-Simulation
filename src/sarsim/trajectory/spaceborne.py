from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from skyfield.api import EarthSatellite, load
from skyfield.framelib import itrs

from sarsim.contracts.types import PlatformStateTable
from sarsim.schema.scenario import KeplerianElements, ScenarioSpec
from sarsim.trajectory._frames import (
    WGS84_MU,
    WGS84_OMEGA_E,
    build_look_attitude_quaternions,
    ecef_to_geodetic,
    geodetic_to_ecef,
    intersect_ray_wgs84,
)

FloatArray = NDArray[np.float64]


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _datetime_to_julian_date(epoch_utc: datetime, offsets_s: FloatArray) -> FloatArray:
    dt = _ensure_utc(epoch_utc)
    year = dt.year
    month = dt.month
    day = dt.day
    if month <= 2:
        year -= 1
        month += 12
    a_term = year // 100
    b_term = 2 - a_term + (a_term // 4)
    jd_day = (
        np.floor(365.25 * (year + 4716))
        + np.floor(30.6001 * (month + 1))
        + day
        + b_term
        - 1524.5
    )
    frac_day = (
        dt.hour / 24.0 + dt.minute / 1440.0 + (dt.second + dt.microsecond * 1e-6) / 86400.0
    )
    return np.asarray(jd_day + frac_day + offsets_s / 86400.0, dtype=np.float64)


def gmst_rad(epoch_utc: datetime, offsets_s: FloatArray) -> FloatArray:
    """Compute Greenwich Mean Sidereal Time (radians) via IAU-82/Meeus polynomial."""
    jd = _datetime_to_julian_date(epoch_utc, offsets_s)
    t_ut1 = (jd - 2451545.0) / 36525.0
    gmst_deg = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t_ut1 * t_ut1
        - (t_ut1 * t_ut1 * t_ut1) / 38710000.0
    )
    return np.asarray(np.deg2rad(np.mod(gmst_deg, 360.0)), dtype=np.float64)


def _solve_kepler_eccentric_anomaly(mean_anomaly_rad: FloatArray, ecc: float) -> FloatArray:
    if mean_anomaly_rad.size == 0:
        return np.empty(mean_anomaly_rad.shape, dtype=np.float64)
    m_wrapped = np.mod(mean_anomaly_rad, 2.0 * np.pi)
    if ecc == 0.0:
        return np.asarray(m_wrapped, dtype=np.float64)
    ecc_anom = m_wrapped if ecc < 0.8 else np.full_like(m_wrapped, np.pi)
    for _ in range(12):
        f_val = ecc_anom - ecc * np.sin(ecc_anom) - m_wrapped
        fp_val = 1.0 - ecc * np.cos(ecc_anom)
        delta = f_val / fp_val
        ecc_anom = ecc_anom - delta
        if float(np.max(np.abs(delta))) < 1e-13:
            break
    return np.asarray(ecc_anom, dtype=np.float64)


def _kepler_elements_to_eci(
    elements: KeplerianElements,
    offsets_s: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    a_m = elements.semi_major_axis_m
    ecc = elements.eccentricity
    inc = float(np.deg2rad(elements.inclination_deg))
    raan = float(np.deg2rad(elements.raan_deg))
    argp = float(np.deg2rad(elements.arg_perigee_deg))
    m0 = float(np.deg2rad(elements.mean_anomaly_deg))

    mean_motion = float(np.sqrt(WGS84_MU / (a_m**3)))
    m_anom = m0 + mean_motion * offsets_s
    ecc_anom = _solve_kepler_eccentric_anomaly(m_anom, ecc)

    cos_e = np.cos(ecc_anom)
    sin_e = np.sin(ecc_anom)
    sqrt_1me2 = float(np.sqrt(1.0 - ecc * ecc))
    r_mag = a_m * (1.0 - ecc * cos_e)

    x_pf = a_m * (cos_e - ecc)
    y_pf = a_m * sqrt_1me2 * sin_e
    v_scale = np.sqrt(WGS84_MU * a_m) / r_mag
    vx_pf = -v_scale * sin_e
    vy_pf = v_scale * sqrt_1me2 * cos_e

    c_raan, s_raan = float(np.cos(raan)), float(np.sin(raan))
    c_inc, s_inc = float(np.cos(inc)), float(np.sin(inc))
    c_argp, s_argp = float(np.cos(argp)), float(np.sin(argp))

    rot_pf_to_eci = np.array(
        [
            [
                c_raan * c_argp - s_raan * s_argp * c_inc,
                -c_raan * s_argp - s_raan * c_argp * c_inc,
                s_raan * s_inc,
            ],
            [
                s_raan * c_argp + c_raan * s_argp * c_inc,
                -s_raan * s_argp + c_raan * c_argp * c_inc,
                -c_raan * s_inc,
            ],
            [s_argp * s_inc, c_argp * s_inc, c_inc],
        ],
        dtype=np.float64,
    )

    pos_pf = np.stack((x_pf, y_pf, np.zeros_like(x_pf)), axis=1)
    vel_pf = np.stack((vx_pf, vy_pf, np.zeros_like(vx_pf)), axis=1)
    return (
        np.asarray(pos_pf @ rot_pf_to_eci.T, dtype=np.float64),
        np.asarray(vel_pf @ rot_pf_to_eci.T, dtype=np.float64),
    )


def eci_to_ecef(
    pos_eci: FloatArray,
    vel_eci: FloatArray,
    theta_gmst_rad: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    cos_t = np.cos(theta_gmst_rad)
    sin_t = np.sin(theta_gmst_rad)

    x_ecef = cos_t * pos_eci[:, 0] + sin_t * pos_eci[:, 1]
    y_ecef = -sin_t * pos_eci[:, 0] + cos_t * pos_eci[:, 1]
    z_ecef = pos_eci[:, 2]
    pos_ecef = np.stack((x_ecef, y_ecef, z_ecef), axis=1)

    vx_rot = cos_t * vel_eci[:, 0] + sin_t * vel_eci[:, 1]
    vy_rot = -sin_t * vel_eci[:, 0] + cos_t * vel_eci[:, 1]
    vz_rot = vel_eci[:, 2]
    vel_rot = np.stack((vx_rot, vy_rot, vz_rot), axis=1)

    omega = np.array([0.0, 0.0, WGS84_OMEGA_E], dtype=np.float64)
    vel_ecef = vel_rot - np.cross(omega, pos_ecef)
    return (
        np.asarray(pos_ecef, dtype=np.float64),
        np.asarray(vel_ecef, dtype=np.float64),
    )


def ecef_to_eci(
    pos_ecef: FloatArray,
    vel_ecef: FloatArray,
    theta_gmst_rad: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    cos_t = np.cos(theta_gmst_rad)
    sin_t = np.sin(theta_gmst_rad)

    x_eci = cos_t * pos_ecef[:, 0] - sin_t * pos_ecef[:, 1]
    y_eci = sin_t * pos_ecef[:, 0] + cos_t * pos_ecef[:, 1]
    z_eci = pos_ecef[:, 2]
    pos_eci = np.stack((x_eci, y_eci, z_eci), axis=1)

    omega = np.array([0.0, 0.0, WGS84_OMEGA_E], dtype=np.float64)
    vel_rot = vel_ecef + np.cross(omega, pos_ecef)
    vx_eci = cos_t * vel_rot[:, 0] - sin_t * vel_rot[:, 1]
    vy_eci = sin_t * vel_rot[:, 0] + cos_t * vel_rot[:, 1]
    vz_eci = vel_rot[:, 2]
    vel_eci = np.stack((vx_eci, vy_eci, vz_eci), axis=1)
    return (
        np.asarray(pos_eci, dtype=np.float64),
        np.asarray(vel_eci, dtype=np.float64),
    )


def _default_aim_point(
    arp_pos_ecef: FloatArray,
    arp_vel_ecef: FloatArray,
    off_nadir_deg: float,
    look_side: Literal["left", "right"],
    mode: str,
) -> FloatArray:
    n = arp_pos_ecef.shape[0]
    indices = [n // 2] if mode in {"spotlight", "sliding_spotlight"} else list(range(n))

    aims = np.empty((len(indices), 3), dtype=np.float64)
    side_sign = 1.0 if look_side == "right" else -1.0
    angle_rad = float(np.deg2rad(off_nadir_deg))
    for out_i, idx in enumerate(indices):
        pos = arp_pos_ecef[idx]
        if off_nadir_deg == 0.0:
            lat_deg, lon_deg, _ = ecef_to_geodetic(pos)
            aims[out_i] = geodetic_to_ecef(float(lat_deg), float(lon_deg), 0.0)
        else:
            nadir = -pos / np.linalg.norm(pos)
            vel = arp_vel_ecef[idx]
            cross_right = np.cross(nadir, vel)
            cross_right /= np.linalg.norm(cross_right)
            look_dir = np.cos(angle_rad) * nadir + side_sign * np.sin(angle_rad) * cross_right
            look_dir /= np.linalg.norm(look_dir)
            aims[out_i] = intersect_ray_wgs84(pos, look_dir)

    if len(indices) == 1:
        return aims[0]
    return aims


class SpaceborneTrajectoryProvider:
    """Spaceborne SAR trajectory provider supporting offline TLE/SGP4 and analytical Kepler."""

    def __init__(
        self,
        aim_point_ecef: FloatArray | None = None,
        off_nadir_deg: float | None = None,
        look_side: Literal["left", "right"] | None = None,
    ) -> None:
        if off_nadir_deg is not None and (off_nadir_deg < 0.0 or off_nadir_deg >= 89.0):
            raise ValueError(f"off_nadir_deg must be in [0, 89), got {off_nadir_deg}")
        self._aim_point_ecef = (
            np.asarray(aim_point_ecef, dtype=np.float64) if aim_point_ecef is not None else None
        )
        self._off_nadir_deg = off_nadir_deg
        self._look_side = look_side

    def propagate_states(
        self,
        scenario: ScenarioSpec,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        traj = scenario.trajectory
        timestamps = np.arange(traj.pulse_count, dtype=np.float64) / traj.prf_hz
        epoch_utc = _ensure_utc(traj.epoch)

        if traj.type == "spaceborne_tle":
            assert traj.tle_lines is not None
            ts = load.timescale(builtin=True)
            sec = epoch_utc.second + epoch_utc.microsecond * 1e-6 + timestamps
            t_sky = ts.utc(
                epoch_utc.year,
                epoch_utc.month,
                epoch_utc.day,
                epoch_utc.hour,
                epoch_utc.minute,
                sec,
            )
            sat = EarthSatellite(traj.tle_lines[0], traj.tle_lines[1], scenario.name, ts)
            geo = sat.at(t_sky)
            pos_itrs, vel_itrs = geo.frame_xyz_and_velocity(itrs)
            pos_ecef = np.asarray(pos_itrs.m, dtype=np.float64).T
            vel_ecef = np.asarray(vel_itrs.m_per_s, dtype=np.float64).T
            if not (np.all(np.isfinite(pos_ecef)) and np.all(np.isfinite(vel_ecef))):
                raise ValueError(
                    "SGP4 propagation returned non-finite state (invalid or decayed TLE)"
                )
            pos_eci = np.asarray(geo.position.m, dtype=np.float64).T
            vel_eci = np.asarray(geo.velocity.m_per_s, dtype=np.float64).T
            return timestamps, pos_ecef, vel_ecef, pos_eci, vel_eci

        if traj.type == "spaceborne_kepler":
            assert traj.kepler is not None
            pos_eci, vel_eci = _kepler_elements_to_eci(traj.kepler, timestamps)
            theta = gmst_rad(epoch_utc, timestamps)
            pos_ecef, vel_ecef = eci_to_ecef(pos_eci, vel_eci, theta)
            return timestamps, pos_ecef, vel_ecef, pos_eci, vel_eci

        raise ValueError(
            f"SpaceborneTrajectoryProvider cannot handle trajectory type {traj.type!r}"
        )

    def sample(self, scenario: ScenarioSpec) -> PlatformStateTable:
        timestamps, pos_ecef, vel_ecef, _pos_eci, _vel_eci = self.propagate_states(scenario)
        if self._aim_point_ecef is not None:
            aim_point = self._aim_point_ecef.copy()
        elif scenario.trajectory.aim_point_ecef is not None:
            aim_point = np.asarray(scenario.trajectory.aim_point_ecef, dtype=np.float64)
        else:
            off_nadir = (
                self._off_nadir_deg
                if self._off_nadir_deg is not None
                else (
                    scenario.trajectory.off_nadir_deg
                    if scenario.trajectory.off_nadir_deg is not None
                    else 30.0
                )
            )
            look_side: Literal["left", "right"] = (
                self._look_side
                if self._look_side is not None
                else (scenario.trajectory.look_side or "right")
            )
            aim_point = _default_aim_point(
                pos_ecef,
                vel_ecef,
                off_nadir,
                look_side,
                scenario.processing.mode,
            )
        quats = build_look_attitude_quaternions(pos_ecef, vel_ecef, aim_point)
        return PlatformStateTable(
            timestamps_s=timestamps,
            arp_pos_ecef=pos_ecef,
            arp_vel_ecef=vel_ecef,
            attitude_quat=quats,
            aim_point_ecef=aim_point,
        )
