from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from sarsim.contracts.types import BounceEventTable, ComplexPulseMatrix, PlatformStateTable
from sarsim.schema.scenario import Polarization, ScenarioSpec


@runtime_checkable
class TrajectoryProvider(Protocol):
    def sample(self, scenario: ScenarioSpec) -> PlatformStateTable: ...


@runtime_checkable
class RayTracerBackend(Protocol):
    def trace(
        self,
        scenario: ScenarioSpec,
        platform: PlatformStateTable,
    ) -> BounceEventTable: ...


@runtime_checkable
class RFEngineBackend(Protocol):
    def synthesize(
        self,
        scenario: ScenarioSpec,
        platform: PlatformStateTable,
        bounces: BounceEventTable,
        *,
        polarization: Polarization = "HH",
        rx_states: PlatformStateTable | None = None,
    ) -> ComplexPulseMatrix: ...


@runtime_checkable
class ImagerBackend(Protocol):
    def form_image(
        self,
        scenario: ScenarioSpec,
        cphd_path: Path,
        sicd_path: Path,
    ) -> NDArray[np.complex64]: ...
