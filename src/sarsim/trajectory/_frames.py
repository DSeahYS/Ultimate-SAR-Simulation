from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_MU = 3.986004418e14
WGS84_OMEGA_E = 7.2921150e-5

FloatArray = NDArray[np.float64]


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> FloatArray:
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    sin_lat = float(np.sin(lat))
    cos_lat = float(np.cos(lat))
    sin_lon = float(np.sin(lon))
    cos_lon = float(np.cos(lon))
    n_rad = WGS84_A / float(np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat))
    x = (n_rad + alt_m) * cos_lat * cos_lon
    y = (n_rad + alt_m) * cos_lat * sin_lon
    z = (n_rad * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def ecef_to_geodetic(ecef_m: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    pts = np.asarray(ecef_m, dtype=np.float64)
    squeeze = pts.ndim == 1
    if squeeze:
        pts = pts[np.newaxis, :]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"ecef_m must have shape (3,) or (N, 3), got {ecef_m.shape}")

    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)

    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    for _ in range(8):
        sin_lat = np.sin(lat)
        n_rad = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        lat_next = np.arctan2(z + WGS84_E2 * n_rad * sin_lat, p)
        if float(np.max(np.abs(lat_next - lat))) < 1e-13:
            lat = lat_next
            break
        lat = lat_next

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    n_rad = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    alt = np.where(
        np.abs(cos_lat) > 1e-6,
        p / np.where(np.abs(cos_lat) > 1e-6, cos_lat, 1.0) - n_rad,
        z / np.where(np.abs(sin_lat) > 1e-6, sin_lat, 1.0) - n_rad * (1.0 - WGS84_E2),
    )

    lat_deg = np.rad2deg(lat)
    lon_deg = np.rad2deg(lon)
    if squeeze:
        return lat_deg[:1].squeeze(0), lon_deg[:1].squeeze(0), alt[:1].squeeze(0)
    return lat_deg, lon_deg, alt


def enu_basis(lat_deg: float, lon_deg: float) -> FloatArray:
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    sin_lat = float(np.sin(lat))
    cos_lat = float(np.cos(lat))
    sin_lon = float(np.sin(lon))
    cos_lon = float(np.cos(lon))
    east = np.array([-sin_lon, cos_lon, 0.0], dtype=np.float64)
    north = np.array([-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat], dtype=np.float64)
    up = np.array([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat], dtype=np.float64)
    return np.column_stack((east, north, up))


def enu_to_ecef(
    enu_m: FloatArray,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float = 0.0,
) -> FloatArray:
    origin = geodetic_to_ecef(origin_lat_deg, origin_lon_deg, origin_alt_m)
    rot = enu_basis(origin_lat_deg, origin_lon_deg)
    pts = np.asarray(enu_m, dtype=np.float64)
    return np.asarray(origin + pts @ rot.T, dtype=np.float64)


def ecef_to_enu(
    ecef_m: FloatArray,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float = 0.0,
) -> FloatArray:
    origin = geodetic_to_ecef(origin_lat_deg, origin_lon_deg, origin_alt_m)
    rot = enu_basis(origin_lat_deg, origin_lon_deg)
    pts = np.asarray(ecef_m, dtype=np.float64)
    return np.asarray((pts - origin) @ rot, dtype=np.float64)


def intersect_ray_wgs84(origin_ecef: FloatArray, direction_unit: FloatArray) -> FloatArray:
    inv_sq = np.array(
        [1.0 / (WGS84_A * WGS84_A), 1.0 / (WGS84_A * WGS84_A), 1.0 / (WGS84_B * WGS84_B)],
        dtype=np.float64,
    )
    a_coef = float(np.sum(direction_unit * direction_unit * inv_sq))
    b_coef = 2.0 * float(np.sum(origin_ecef * direction_unit * inv_sq))
    c_coef = float(np.sum(origin_ecef * origin_ecef * inv_sq)) - 1.0
    disc = b_coef * b_coef - 4.0 * a_coef * c_coef
    if disc < 0.0:
        raise ValueError("Look ray does not intersect the WGS84 ellipsoid")
    sqrt_disc = float(np.sqrt(disc))
    t1 = (-b_coef - sqrt_disc) / (2.0 * a_coef)
    t2 = (-b_coef + sqrt_disc) / (2.0 * a_coef)
    candidates = [t for t in (t1, t2) if t > 0.0]
    if not candidates:
        raise ValueError("Look ray points away from the WGS84 ellipsoid")
    t_hit = min(candidates)
    return np.asarray(origin_ecef + t_hit * direction_unit, dtype=np.float64)


def build_look_attitude_quaternions(
    arp_pos_ecef: FloatArray,
    arp_vel_ecef: FloatArray,
    aim_point_ecef: FloatArray,
) -> FloatArray:
    """Build body-to-ECEF unit quaternions in [w, x, y, z] order.

    Body frame axes:
      +Z_b: boresight pointing from ARP toward aim_point_ecef.
      +X_b: velocity projection orthogonal to +Z_b.
      +Y_b: +Z_b x +X_b (right-handed).
    """
    pos = np.asarray(arp_pos_ecef, dtype=np.float64)
    vel = np.asarray(arp_vel_ecef, dtype=np.float64)
    aim = np.asarray(aim_point_ecef, dtype=np.float64)
    n = pos.shape[0]
    if aim.ndim == 1:
        aim = np.broadcast_to(aim[np.newaxis, :], (n, 3))

    los = aim - pos
    los_norm = np.linalg.norm(los, axis=1, keepdims=True)
    if np.any(los_norm <= 0.0):
        raise ValueError("aim_point_ecef coincides with arp_pos_ecef")
    z_axis = los / los_norm

    vel_norm = np.linalg.norm(vel, axis=1, keepdims=True)
    vel_hat = np.where(vel_norm > 1e-12, vel / np.where(vel_norm > 1e-12, vel_norm, 1.0), 0.0)
    proj = np.sum(vel_hat * z_axis, axis=1, keepdims=True)
    x_raw = vel_hat - proj * z_axis
    x_norm = np.linalg.norm(x_raw, axis=1, keepdims=True)

    fallback = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float64), (n, 1))
    alt_fallback = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (n, 1))
    bad = x_norm[:, 0] < 1e-9
    if np.any(bad):
        ref = np.where(np.abs(z_axis[:, 0:1]) > 0.9, alt_fallback, fallback)
        cand = np.cross(ref, z_axis)
        cand_norm = np.linalg.norm(cand, axis=1, keepdims=True)
        x_raw = np.where(bad[:, np.newaxis], cand, x_raw)
        x_norm = np.where(bad[:, np.newaxis], cand_norm, x_norm)

    x_axis = x_raw / x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis, axis=1, keepdims=True)

    rot_mats = np.stack((x_axis, y_axis, z_axis), axis=2)
    quats = np.asarray(Rotation.from_matrix(rot_mats).as_quat(scalar_first=True), dtype=np.float64)
    sign = np.where(quats[:, 0:1] < 0.0, -1.0, 1.0)
    return np.asarray(quats * sign, dtype=np.float64)


def compute_squint_angle_deg(
    arp_pos_ecef: FloatArray,
    arp_vel_ecef: FloatArray,
    aim_point_ecef: FloatArray,
) -> FloatArray:
    """Return signed squint angle in degrees relative to the zero-Doppler broadside plane.

    0 deg is exact broadside; positive values are squinted forward along velocity.
    """
    pos = np.asarray(arp_pos_ecef, dtype=np.float64)
    vel = np.asarray(arp_vel_ecef, dtype=np.float64)
    aim = np.asarray(aim_point_ecef, dtype=np.float64)

    squeeze = pos.ndim == 1
    if squeeze:
        pos = pos[np.newaxis, :]
        vel = vel[np.newaxis, :]
    if aim.ndim == 1:
        aim = np.broadcast_to(aim[np.newaxis, :], pos.shape)

    los = aim - pos
    los_norm = np.linalg.norm(los, axis=1, keepdims=True)
    vel_norm = np.linalg.norm(vel, axis=1, keepdims=True)
    if np.any(los_norm <= 0.0):
        raise ValueError("aim_point_ecef coincides with arp_pos_ecef")
    if np.any(vel_norm <= 0.0):
        raise ValueError("arp_vel_ecef must be non-zero to compute squint angle")

    u_los = los / los_norm
    u_vel = vel / vel_norm
    cos_look_to_vel = np.clip(np.sum(u_vel * u_los, axis=1), -1.0, 1.0)
    squint_deg = np.rad2deg(np.arcsin(cos_look_to_vel))
    return np.asarray(squint_deg[0] if squeeze else squint_deg, dtype=np.float64)
