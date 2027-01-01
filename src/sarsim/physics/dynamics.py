from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.signal import stft
from scipy.spatial.transform import Rotation

from sarsim.contracts.types import BounceEventTable, PlatformStateTable
from sarsim.physics.analytical import C0
from sarsim.trajectory._frames import ecef_to_geodetic, enu_basis

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _as_vec3(value: FloatArray | tuple[float, float, float] | list[float], name: str) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values")
    return arr.copy()


def _as_vertices(value: FloatArray, name: str) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values")
    return arr.copy()


def _states_arp_to_enu(
    states: PlatformStateTable,
    *,
    origin_lat_deg: float | None = None,
    origin_lon_deg: float | None = None,
    origin_alt_m: float = 0.0,
) -> FloatArray:
    """Convert platform ARP ECEF positions into the local ENU frame anchored at SRP."""
    n_pulses = int(states.timestamps_s.shape[0])
    if origin_lat_deg is not None and origin_lon_deg is not None:
        from sarsim.trajectory._frames import geodetic_to_ecef

        ref_ecef = geodetic_to_ecef(origin_lat_deg, origin_lon_deg, origin_alt_m)
        lat0, lon0 = float(origin_lat_deg), float(origin_lon_deg)
    else:
        aim = np.asarray(states.aim_point_ecef, dtype=np.float64)
        ref_ecef = aim if aim.ndim == 1 else aim[n_pulses // 2]
        lat_arr, lon_arr, _alt_arr = ecef_to_geodetic(ref_ecef)
        lat0, lon0 = float(lat_arr), float(lon_arr)
    rot_enu = enu_basis(lat0, lon0)
    arp = np.asarray(states.arp_pos_ecef, dtype=np.float64)
    return np.asarray((arp - ref_ecef[None, :]) @ rot_enu, dtype=np.float64)


@dataclass(slots=True)
class RigidBodyMotion:
    """Constant-acceleration rigid-body kinematics in local ENU coordinates.

    Orientation evolves under a constant world-frame angular velocity vector
    ``angular_vel_rad_s``:
        ``R(t) = exp([omega]_x * t) @ R_euler_xyz(initial_rpy_rad)``
    so ``v(r, t) = v0 + a * t + omega x (r - p(t))`` is the exact time derivative.
    """

    position_0_enu: FloatArray
    velocity_enu: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    accel_enu: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    angular_vel_rad_s: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    initial_rpy_rad: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def __post_init__(self) -> None:
        self.position_0_enu = _as_vec3(self.position_0_enu, "position_0_enu")
        self.velocity_enu = _as_vec3(self.velocity_enu, "velocity_enu")
        self.accel_enu = _as_vec3(self.accel_enu, "accel_enu")
        self.angular_vel_rad_s = _as_vec3(self.angular_vel_rad_s, "angular_vel_rad_s")
        self.initial_rpy_rad = _as_vec3(self.initial_rpy_rad, "initial_rpy_rad")


@dataclass(slots=True)
class ArticulatedPart:
    """Child rigid scatterer assembly rotating or oscillating about a hinge/spin axis.

    ``vertices`` are specified in the part-local frame relative to the pivot, which
    sits at ``offset_enu`` in the parent target's body frame. Angle evolves as:
        ``theta(t) = initial_angle_rad + 2*pi*f_rot*t + A_osc * sin(2*pi*f_osc*t)``
    """

    vertices: FloatArray
    offset_enu: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    axis: FloatArray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    rotation_rate_hz: float = 0.0
    initial_angle_rad: float = 0.0
    oscillation_amp_rad: float = 0.0
    oscillation_freq_hz: float = 0.0
    faces: IntArray | None = None
    material_id: str = "pec"
    scatter_amp: float = 1.0

    def __post_init__(self) -> None:
        self.vertices = _as_vertices(self.vertices, "vertices")
        self.offset_enu = _as_vec3(self.offset_enu, "offset_enu")
        axis_vec = _as_vec3(self.axis, "axis")
        axis_norm = float(np.linalg.norm(axis_vec))
        if axis_norm <= 0.0:
            raise ValueError("axis must have non-zero length")
        self.axis = axis_vec / axis_norm
        if self.faces is not None:
            faces_arr = np.asarray(self.faces, dtype=np.int64)
            if faces_arr.ndim != 2 or faces_arr.shape[1] != 3:
                raise ValueError(f"faces must have shape (F, 3), got {faces_arr.shape}")
            self.faces = faces_arr.copy()
        if not math.isfinite(self.scatter_amp) or self.scatter_amp < 0.0:
            raise ValueError("scatter_amp must be finite and >= 0")


@dataclass(slots=True)
class DynamicTarget:
    """Rigid target with optional articulated sub-parts (e.g., rotor blades, dish)."""

    name: str
    vertices: FloatArray
    motion: RigidBodyMotion
    faces: IntArray | None = None
    parts: list[ArticulatedPart] = field(default_factory=list)
    material_id: str = "pec"
    scatter_amp: float = 1.0

    def __post_init__(self) -> None:
        self.vertices = _as_vertices(self.vertices, "vertices")
        if self.faces is not None:
            faces_arr = np.asarray(self.faces, dtype=np.int64)
            if faces_arr.ndim != 2 or faces_arr.shape[1] != 3:
                raise ValueError(f"faces must have shape (F, 3), got {faces_arr.shape}")
            self.faces = faces_arr.copy()
        if not math.isfinite(self.scatter_amp) or self.scatter_amp < 0.0:
            raise ValueError("scatter_amp must be finite and >= 0")


def make_rotor_blade_part(
    length_m: float,
    rotation_rate_hz: float,
    *,
    n_scatterers: int = 17,
    offset_enu: FloatArray | tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: FloatArray | tuple[float, float, float] = (0.0, 0.0, 1.0),
    initial_angle_rad: float = 0.0,
    material_id: str = "pec",
    scatter_amp: float = 1.0,
) -> ArticulatedPart:
    """Build a single straight rotor blade discretized into scattering centers along ``+X``."""
    if length_m <= 0.0:
        raise ValueError("length_m must be > 0")
    if n_scatterers < 2:
        raise ValueError("n_scatterers must be >= 2")
    radii = np.linspace(0.0, float(length_m), int(n_scatterers), dtype=np.float64)
    verts = np.column_stack((radii, np.zeros_like(radii), np.zeros_like(radii)))
    return ArticulatedPart(
        vertices=verts,
        offset_enu=np.asarray(offset_enu, dtype=np.float64),
        axis=np.asarray(axis, dtype=np.float64),
        rotation_rate_hz=float(rotation_rate_hz),
        initial_angle_rad=float(initial_angle_rad),
        material_id=material_id,
        scatter_amp=float(scatter_amp),
    )


def part_angle_and_rate(part: ArticulatedPart, t_s: float) -> tuple[float, float]:
    """Return instantaneous hinge angle [rad] and angular rate [rad/s] at time ``t_s``."""
    t = float(t_s)
    omega_spin = 2.0 * math.pi * float(part.rotation_rate_hz)
    omega_osc = 2.0 * math.pi * float(part.oscillation_freq_hz)
    amp = float(part.oscillation_amp_rad)
    angle = float(part.initial_angle_rad) + omega_spin * t + amp * math.sin(omega_osc * t)
    rate = omega_spin + amp * omega_osc * math.cos(omega_osc * t)
    return angle, rate


def _parent_pose(motion: RigidBodyMotion, t_s: float) -> tuple[FloatArray, FloatArray, Rotation]:
    t = float(t_s)
    pos_cm = motion.position_0_enu + motion.velocity_enu * t + 0.5 * motion.accel_enu * (t * t)
    vel_cm = motion.velocity_enu + motion.accel_enu * t
    rot0 = Rotation.from_euler("xyz", motion.initial_rpy_rad)
    rot_t = Rotation.from_rotvec(motion.angular_vel_rad_s * t) * rot0
    return pos_cm, vel_cm, rot_t


def transform_mesh_at_time(
    vertices: FloatArray,
    motion: RigidBodyMotion,
    t_s: float,
) -> tuple[FloatArray, FloatArray]:
    """Transform body-frame ``vertices`` into world ENU positions and velocities at ``t_s``."""
    verts = _as_vertices(vertices, "vertices")
    if verts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    pos_cm, vel_cm, rot_t = _parent_pose(motion, t_s)
    rel_world = np.asarray(rot_t.apply(verts), dtype=np.float64)
    world_pos = pos_cm[None, :] + rel_world
    world_vel = vel_cm[None, :] + np.cross(motion.angular_vel_rad_s[None, :], rel_world)
    return np.asarray(world_pos, dtype=np.float64), np.asarray(world_vel, dtype=np.float64)


def transform_articulated_part_at_time(
    part: ArticulatedPart,
    parent_motion: RigidBodyMotion,
    t_s: float,
) -> tuple[FloatArray, FloatArray]:
    """Transform an articulated child part into world ENU positions and velocities at ``t_s``."""
    if part.vertices.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    angle, rate = part_angle_and_rate(part, t_s)
    rot_part = Rotation.from_rotvec(part.axis * angle)
    rel_part = np.asarray(rot_part.apply(part.vertices), dtype=np.float64)
    omega_part = part.axis * rate
    v_rel_body = np.cross(omega_part[None, :], rel_part)
    pos_body = part.offset_enu[None, :] + rel_part

    pos_cm, vel_cm, rot_parent = _parent_pose(parent_motion, t_s)
    rel_world = np.asarray(rot_parent.apply(pos_body), dtype=np.float64)
    world_pos = pos_cm[None, :] + rel_world
    world_vel = (
        vel_cm[None, :]
        + np.cross(parent_motion.angular_vel_rad_s[None, :], rel_world)
        + np.asarray(rot_parent.apply(v_rel_body), dtype=np.float64)
    )
    return np.asarray(world_pos, dtype=np.float64), np.asarray(world_vel, dtype=np.float64)


def expected_gmti_azimuth_shift_m(
    v_radial_mps: float,
    slant_range_m: float,
    platform_speed_mps: float,
) -> float:
    """Analytical GMTI cross-range shift ``delta_az = -R * v_r / v_p`` [m].

    Positive ``v_radial_mps`` denotes range-opening motion (moving away from radar),
    yielding negative Doppler and shifting the focused signature behind zero-Doppler.
    """
    v_p = float(platform_speed_mps)
    if v_p == 0.0:
        raise ValueError("platform_speed_mps must be non-zero")
    return -float(slant_range_m) * float(v_radial_mps) / v_p


def _empty_bounce_table() -> BounceEventTable:
    return BounceEventTable(
        pulse_idx=np.zeros((0,), dtype=np.int64),
        bounce_order=np.zeros((0,), dtype=np.int64),
        delay_s=np.zeros((0,), dtype=np.float64),
        slant_range_m=np.zeros((0,), dtype=np.float64),
        jones=np.zeros((0, 2, 2), dtype=np.complex128),
        material_id=np.zeros((0,), dtype="<U1"),
        hit_pos_enu=np.zeros((0, 3), dtype=np.float64),
    )


def synthesize_dynamic_bounces(
    targets: list[DynamicTarget],
    states: PlatformStateTable,
    center_freq_hz: float,
    *,
    max_parts_per_pulse: int = 128,
    include_carrier_phase: bool = True,
    origin_lat_deg: float | None = None,
    origin_lon_deg: float | None = None,
    origin_alt_m: float = 0.0,
) -> BounceEventTable:
    """Synthesize per-pulse ``BounceEventTable`` for moving and articulated targets.

    By default (``include_carrier_phase=True``), each event's complex Jones diagonal
    carries the exact instantaneous Doppler-shifted carrier phase
    ``amp * exp(-j * 4 * pi * R(t) / lambda)`` so pulse sums feed straight into
    :func:`compute_micro_doppler_stft`. When passing the table into ``RFChannelEngine``
    (which applies ``exp(-j * 2 * pi * f * delay_s)`` itself), pass
    ``include_carrier_phase=False`` to avoid double-counting carrier phase.
    """
    if center_freq_hz <= 0.0:
        raise ValueError("center_freq_hz must be > 0")
    if max_parts_per_pulse < 1:
        raise ValueError("max_parts_per_pulse must be >= 1")
    n_pulses = int(states.timestamps_s.shape[0])
    if n_pulses == 0 or not targets:
        return _empty_bounce_table()

    wavelength_m = C0 / float(center_freq_hz)
    arp_enu = _states_arp_to_enu(
        states,
        origin_lat_deg=origin_lat_deg,
        origin_lon_deg=origin_lon_deg,
        origin_alt_m=origin_alt_m,
    )
    timestamps = np.asarray(states.timestamps_s, dtype=np.float64)

    all_p: list[NDArray[np.int64]] = []
    all_b: list[NDArray[np.int64]] = []
    all_d: list[FloatArray] = []
    all_r: list[FloatArray] = []
    all_j: list[NDArray[np.complex128]] = []
    all_m: list[NDArray[np.str_]] = []
    all_pos: list[FloatArray] = []

    for p_idx in range(n_pulses):
        t_s = float(timestamps[p_idx])
        pos_chunks: list[FloatArray] = []
        amp_chunks: list[FloatArray] = []
        mat_chunks: list[NDArray[np.str_]] = []

        for target in targets:
            if target.vertices.shape[0] > 0:
                t_pos, _t_vel = transform_mesh_at_time(target.vertices, target.motion, t_s)
                pos_chunks.append(t_pos)
                amp_chunks.append(np.full(t_pos.shape[0], target.scatter_amp, dtype=np.float64))
                mat_chunks.append(np.full(t_pos.shape[0], target.material_id, dtype=object))
            for part in target.parts:
                if part.vertices.shape[0] == 0:
                    continue
                p_pos, _p_vel = transform_articulated_part_at_time(part, target.motion, t_s)
                pos_chunks.append(p_pos)
                amp_chunks.append(np.full(p_pos.shape[0], part.scatter_amp, dtype=np.float64))
                mat_chunks.append(np.full(p_pos.shape[0], part.material_id, dtype=object))

        if not pos_chunks:
            continue

        pos_all = np.vstack(pos_chunks)
        amp_all = np.concatenate(amp_chunks)
        mat_all = np.concatenate(mat_chunks).astype(str)

        if pos_all.shape[0] > max_parts_per_pulse:
            keep = np.linspace(0, pos_all.shape[0] - 1, max_parts_per_pulse, dtype=np.int64)
            pos_all = pos_all[keep]
            amp_all = amp_all[keep]
            mat_all = mat_all[keep]

        n_pts = pos_all.shape[0]
        ranges = np.linalg.norm(pos_all - arp_enu[p_idx : p_idx + 1, :], axis=1)
        delays = (2.0 / C0) * ranges

        if include_carrier_phase:
            # Modulo 1 cycle before multiplying by -2*pi keeps float64 phase accurate at LEO ranges.
            cycles = np.mod((2.0 / wavelength_m) * ranges, 1.0)
            phase = np.exp(-1j * 2.0 * math.pi * cycles)
            scalars = amp_all * phase
        else:
            scalars = amp_all.astype(np.complex128)

        jones = np.zeros((n_pts, 2, 2), dtype=np.complex128)
        jones[:, 0, 0] = scalars
        jones[:, 1, 1] = scalars

        all_p.append(np.full(n_pts, p_idx, dtype=np.int64))
        all_b.append(np.ones(n_pts, dtype=np.int64))
        all_d.append(delays)
        all_r.append(ranges)
        all_j.append(jones)
        all_m.append(mat_all)
        all_pos.append(pos_all)

    if not all_p:
        return _empty_bounce_table()

    return BounceEventTable(
        pulse_idx=np.concatenate(all_p),
        bounce_order=np.concatenate(all_b),
        delay_s=np.concatenate(all_d),
        slant_range_m=np.concatenate(all_r),
        jones=np.concatenate(all_j, axis=0),
        material_id=np.concatenate(all_m),
        hit_pos_enu=np.concatenate(all_pos, axis=0),
    )


def compute_micro_doppler_stft(
    pulse_vector: NDArray[np.complex64] | NDArray[np.complex128],
    prf_hz: float,
    *,
    nperseg: int = 64,
    noverlap: int = 48,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute a centered two-sided micro-Doppler STFT spectrogram in dB.

    Returns ``(freqs_hz, times_s, power_db)`` with ``freqs_hz`` sorted ascending
    over ``[-prf_hz/2, +prf_hz/2)`` and ``power_db.shape == (len(freqs_hz), len(times_s))``.
    """
    sig = np.asarray(pulse_vector, dtype=np.complex128)
    if sig.ndim != 1 or sig.size == 0:
        raise ValueError(f"pulse_vector must be a non-empty 1D array, got shape {sig.shape}")
    if prf_hz <= 0.0:
        raise ValueError("prf_hz must be > 0")
    seg = min(int(nperseg), int(sig.size))
    if seg < 1:
        raise ValueError("nperseg must be >= 1")
    ovl = max(0, min(int(noverlap), seg - 1))

    freqs, times, zxx = stft(
        sig,
        fs=float(prf_hz),
        window="hann",
        nperseg=seg,
        noverlap=ovl,
        return_onesided=False,
        boundary=None,
        padded=False,
    )
    freqs_s = np.fft.fftshift(np.asarray(freqs, dtype=np.float64))
    zxx_s = np.fft.fftshift(np.asarray(zxx, dtype=np.complex128), axes=0)
    power = np.abs(zxx_s) ** 2
    power_db = 10.0 * np.log10(np.maximum(power, 1.0e-20))
    return (
        np.asarray(freqs_s, dtype=np.float64),
        np.asarray(times, dtype=np.float64),
        np.asarray(power_db, dtype=np.float64),
    )


__all__ = [
    "ArticulatedPart",
    "DynamicTarget",
    "RigidBodyMotion",
    "compute_micro_doppler_stft",
    "expected_gmti_azimuth_shift_m",
    "make_rotor_blade_part",
    "part_angle_and_rate",
    "synthesize_dynamic_bounces",
    "transform_articulated_part_at_time",
    "transform_mesh_at_time",
]
