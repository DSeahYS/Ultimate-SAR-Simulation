from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from sarsim.contracts.types import PlatformStateTable
from sarsim.schema.scenario import ScenarioSpec
from sarsim.trajectory._frames import (
    build_look_attitude_quaternions,
    ecef_to_enu,
    ecef_to_geodetic,
    enu_basis,
    enu_to_ecef,
    geodetic_to_ecef,
)

FloatArray = NDArray[np.float64]


def _default_ground_aim(
    arp_pos_ecef: FloatArray,
    arp_vel_ecef: FloatArray,
    mode: str,
    look_side: Literal["left", "right"] = "right",
) -> FloatArray:
    n = arp_pos_ecef.shape[0]
    indices = [n // 2] if mode in {"spotlight", "sliding_spotlight"} else list(range(n))
    aims = np.empty((len(indices), 3), dtype=np.float64)
    side_sign = 1.0 if look_side == "right" else -1.0
    for out_i, idx in enumerate(indices):
        pos = arp_pos_ecef[idx]
        lat_deg, lon_deg, alt_m = ecef_to_geodetic(pos)
        basis = enu_basis(float(lat_deg), float(lon_deg))
        up = basis[:, 2]
        vel = arp_vel_ecef[idx]
        right = np.cross(vel, up)
        right_norm = float(np.linalg.norm(right))
        if right_norm > 1e-9:
            right /= right_norm
            offset = side_sign * right * max(float(alt_m), 100.0)
        else:
            offset = np.zeros(3, dtype=np.float64)
        ground_nadir = geodetic_to_ecef(float(lat_deg), float(lon_deg), 0.0)
        aims[out_i] = ground_nadir + offset
    return aims[0] if len(indices) == 1 else aims


class AirborneSplineTrajectoryProvider:
    """Airborne/UAV trajectory provider backed by scipy.interpolate.CubicSpline."""

    def __init__(self, aim_point_ecef: FloatArray | None = None) -> None:
        self._aim_point_ecef = (
            np.asarray(aim_point_ecef, dtype=np.float64) if aim_point_ecef is not None else None
        )

    def _build_spline(self, scenario: ScenarioSpec) -> tuple[CubicSpline, FloatArray]:
        traj = scenario.trajectory
        if traj.type != "airborne_spline":
            raise ValueError(
                f"AirborneSplineTrajectoryProvider cannot handle trajectory type {traj.type!r}"
            )
        assert traj.waypoints is not None and len(traj.waypoints) >= 2

        t_wp = np.array([wp.time_s for wp in traj.waypoints], dtype=np.float64)
        if np.any(np.diff(t_wp) <= 0.0):
            raise ValueError("Waypoint time_s values must be strictly increasing")
        pos_wp = np.array([wp.position_ecef_m for wp in traj.waypoints], dtype=np.float64)

        v_start = traj.waypoints[0].velocity_ecef_mps
        v_end = traj.waypoints[-1].velocity_ecef_mps
        if v_start is not None and v_end is not None:
            bc_type: str | tuple[tuple[int, FloatArray], tuple[int, FloatArray]] = (
                (1, np.asarray(v_start, dtype=np.float64)),
                (1, np.asarray(v_end, dtype=np.float64)),
            )
        elif len(traj.waypoints) == 2:
            bc_type = "natural"
        else:
            bc_type = "not-a-knot"

        spline = CubicSpline(t_wp, pos_wp, axis=0, bc_type=bc_type)
        timestamps = t_wp[0] + np.arange(traj.pulse_count, dtype=np.float64) / traj.prf_hz
        if timestamps[-1] > t_wp[-1] + 1e-9:
            raise ValueError(
                f"Pulse duration ends at {timestamps[-1]:.6f}s, exceeding last waypoint "
                f"time {t_wp[-1]:.6f}s"
            )
        return spline, timestamps

    def sample_with_acceleration(
        self,
        scenario: ScenarioSpec,
    ) -> tuple[PlatformStateTable, FloatArray]:
        spline, timestamps = self._build_spline(scenario)
        pos_ecef = np.asarray(spline(timestamps, 0), dtype=np.float64)
        vel_ecef = np.asarray(spline(timestamps, 1), dtype=np.float64)
        acc_ecef = np.asarray(spline(timestamps, 2), dtype=np.float64)

        if self._aim_point_ecef is not None:
            aim_point = self._aim_point_ecef.copy()
        elif scenario.trajectory.aim_point_ecef is not None:
            aim_point = np.asarray(scenario.trajectory.aim_point_ecef, dtype=np.float64)
        else:
            aim_point = _default_ground_aim(
                pos_ecef,
                vel_ecef,
                scenario.processing.mode,
                look_side=scenario.trajectory.look_side or "right",
            )

        quats = build_look_attitude_quaternions(pos_ecef, vel_ecef, aim_point)
        table = PlatformStateTable(
            timestamps_s=timestamps,
            arp_pos_ecef=pos_ecef,
            arp_vel_ecef=vel_ecef,
            attitude_quat=quats,
            aim_point_ecef=aim_point,
        )
        return table, acc_ecef

    def sample(self, scenario: ScenarioSpec) -> PlatformStateTable:
        table, _acc = self.sample_with_acceleration(scenario)
        return table


__all__ = [
    "AirborneSplineTrajectoryProvider",
    "ecef_to_enu",
    "ecef_to_geodetic",
    "enu_basis",
    "enu_to_ecef",
    "geodetic_to_ecef",
]
