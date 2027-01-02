from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
ComplexArray = NDArray[np.complex64] | NDArray[np.complex128]


@dataclass(slots=True)
class PlatformStateTable:
    timestamps_s: FloatArray
    arp_pos_ecef: FloatArray
    arp_vel_ecef: FloatArray
    attitude_quat: FloatArray
    aim_point_ecef: FloatArray

    def __post_init__(self) -> None:
        if self.timestamps_s.ndim != 1:
            raise ValueError(f"timestamps_s must be 1D, got shape {self.timestamps_s.shape}")
        n = self.timestamps_s.shape[0]
        if self.arp_pos_ecef.shape != (n, 3):
            raise ValueError(f"arp_pos_ecef must be ({n}, 3), got {self.arp_pos_ecef.shape}")
        if self.arp_vel_ecef.shape != (n, 3):
            raise ValueError(f"arp_vel_ecef must be ({n}, 3), got {self.arp_vel_ecef.shape}")
        if self.attitude_quat.shape != (n, 4):
            raise ValueError(f"attitude_quat must be ({n}, 4), got {self.attitude_quat.shape}")
        if self.aim_point_ecef.shape not in {(3,), (n, 3)}:
            raise ValueError(
                f"aim_point_ecef must be (3,) or ({n}, 3), got {self.aim_point_ecef.shape}"
            )


@dataclass(slots=True)
class BounceEventTable:
    pulse_idx: NDArray[np.integer[Any]]
    bounce_order: NDArray[np.integer[Any]]
    delay_s: FloatArray
    slant_range_m: FloatArray
    jones: ComplexArray
    material_id: NDArray[np.str_] | NDArray[np.integer[Any]]
    hit_pos_enu: FloatArray | None = None

    def __post_init__(self) -> None:
        n = self.pulse_idx.shape[0]
        if self.pulse_idx.ndim != 1:
            raise ValueError(f"pulse_idx must be 1D, got shape {self.pulse_idx.shape}")
        if self.bounce_order.shape != (n,):
            raise ValueError(f"bounce_order must be ({n},), got {self.bounce_order.shape}")
        if n > 0 and int(np.min(self.bounce_order)) < 1:
            raise ValueError("bounce_order values must be >= 1")
        if self.delay_s.shape != (n,):
            raise ValueError(f"delay_s must be ({n},), got {self.delay_s.shape}")
        if self.slant_range_m.shape != (n,):
            raise ValueError(f"slant_range_m must be ({n},), got {self.slant_range_m.shape}")
        if self.jones.shape != (n, 2, 2):
            raise ValueError(f"jones must be ({n}, 2, 2), got {self.jones.shape}")
        if self.material_id.shape != (n,):
            raise ValueError(f"material_id must be ({n},), got {self.material_id.shape}")
        if self.hit_pos_enu is not None and self.hit_pos_enu.shape != (n, 3):
            raise ValueError(f"hit_pos_enu must be ({n}, 3), got {self.hit_pos_enu.shape}")


@dataclass(slots=True)
class ComplexPulseMatrix:
    data: NDArray[np.complex64]
    timestamps_s: FloatArray
    srp_ecef: FloatArray
    fx0_hz: float | FloatArray
    fx_step_hz: float | FloatArray
    arp_pos_ecef: FloatArray
    arp_vel_ecef: FloatArray
    polarization: str = "HH"
    rx_pos_ecef: FloatArray | None = None
    rx_vel_ecef: FloatArray | None = None
    collect_type: Literal["MONOSTATIC", "BISTATIC"] = "MONOSTATIC"
    mode_type: str = "SPOTLIGHT"
    collect_start: datetime | None = None
    nesz_dbsm: float | None = None

    def __post_init__(self) -> None:
        if self.data.ndim != 2:
            raise ValueError(f"data must be 2D [N_pulses, N_samples], got {self.data.shape}")
        if self.data.dtype != np.complex64:
            self.data = np.asarray(self.data, dtype=np.complex64)
        n_pulses = self.data.shape[0]
        if self.timestamps_s.shape != (n_pulses,):
            raise ValueError(
                f"timestamps_s must be ({n_pulses},), got {self.timestamps_s.shape}"
            )
        if self.srp_ecef.shape not in {(3,), (n_pulses, 3)}:
            raise ValueError(
                f"srp_ecef must be (3,) or ({n_pulses}, 3), got {self.srp_ecef.shape}"
            )
        if self.arp_pos_ecef.shape != (n_pulses, 3):
            raise ValueError(
                f"arp_pos_ecef must be ({n_pulses}, 3), got {self.arp_pos_ecef.shape}"
            )
        if self.arp_vel_ecef.shape != (n_pulses, 3):
            raise ValueError(
                f"arp_vel_ecef must be ({n_pulses}, 3), got {self.arp_vel_ecef.shape}"
            )
        if isinstance(self.fx0_hz, np.ndarray) and self.fx0_hz.shape != (n_pulses,):
            raise ValueError(f"fx0_hz array must be ({n_pulses},), got {self.fx0_hz.shape}")
        if isinstance(self.fx_step_hz, np.ndarray) and self.fx_step_hz.shape != (n_pulses,):
            raise ValueError(
                f"fx_step_hz array must be ({n_pulses},), got {self.fx_step_hz.shape}"
            )
        if self.rx_pos_ecef is not None and self.rx_pos_ecef.shape != (n_pulses, 3):
            raise ValueError(
                f"rx_pos_ecef must be ({n_pulses}, 3), got {self.rx_pos_ecef.shape}"
            )
        if self.rx_vel_ecef is not None and self.rx_vel_ecef.shape != (n_pulses, 3):
            raise ValueError(
                f"rx_vel_ecef must be ({n_pulses}, 3), got {self.rx_vel_ecef.shape}"
            )
