# Ultimate SAR Simulation

A modular Synthetic Aperture Radar (SAR) simulator standardized on NGA CPHD and SICD formats.

## Architecture

Every stage communicates through typed Python contracts and immutable NGA files so physics, RF, imaging, and InSAR backends stay swappable.

1. Scenario schema, trajectory, and surface-roughening preprocessor (`src/sarsim/schema/`, `src/sarsim/trajectory/`, `src/sarsim/scene/`).
2. GPU electromagnetic ray-tracing core using `sionna-rt` with an optional `PO-SBR-Python` probe (`src/sarsim/physics/`).
3. Clean-room RF waveform, transceiver noise, and CPHD synthesis engine (`src/sarsim/rf/`).
4. GPU image formation via `FastSAR` from CPHD to SICD (`src/sarsim/imaging/`).
5. Optional `ISCE3` InSAR stage in an isolated `conda-forge` environment (`src/sarsim/insar/`).
6. FastAPI backend and React plus Three.js web viewport (`src/sarsim/api/`, `apps/web/`).

## Runtime

The GPU compute stack runs inside WSL2 `Ubuntu-24.04` targeting NVIDIA Blackwell (`sm_120`, RTX 5080). Source files live on Windows for VS Code access, while Python virtual environments, caches, and run outputs live on Linux ext4 (`~/.venvs/sarsim`, `~/sarsim-runs/`).

## Licensing

Core runtime dependencies are MIT and Apache-2.0 only. GPL and commercial-binary repos (`FERS`, `radarsimpy`, `RaySAR`, `AutofocusSAR`, `dsarsim`) are excluded from core imports. Optional `isce3-cuda` carries US EAR99 NLR export-control notices and installs only in a separate `conda-forge` environment.
