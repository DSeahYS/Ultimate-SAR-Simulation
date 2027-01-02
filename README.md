# Ultimate SAR Simulation

A modular, GPU-accelerated Synthetic Aperture Radar (SAR) simulator standardized on **NGA CPHD** and **SICD 1.3.0** formats, built end-to-end across six decoupled layers with an interactive 3D web workbench.

[![CI](https://github.com/DSeahYS/Ultimate-SAR-Simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/DSeahYS/Ultimate-SAR-Simulation/actions/workflows/ci.yml)

![SARSIM Coherent PO-SBR, FastSAR, and ISCE3 Workbench](docs/assets/pr06/ui_run_complete.png)

> **102/102 pytest** (**101** GPU/CPU + **1** ISCE3 CUDA) · **85/85 CPU CI** · **13 Vitest** · **1 Playwright smoke** · **66 live verification captures** · **12.31 s** end-to-end quad-pol run (`0.3 mm` localization, `RNIIRS 6.62`) · **0** GPL packages in core runtime.

---

## Headline Measured Results (RTX 5080, Blackwell `sm_120`, WSL2 `Ubuntu-24.04`)

| Metric | Measured Result | Reference / Target | Stage |
| :--- | :--- | :--- | :--- |
| CPHD & SICD `sarpy` cross-read parity | `0.0` max abs error (`RE32F_IM32F`) | Exact float32 equality | `PR-01` |
| `1024x2048` CPHD + SICD bus roundtrip | `0.92 s` wall (`0.1013 s` in-process) | `< 2.0 s` | `PR-01` |
| 320k-triangle roughening + 4096 `skyfield` pulses | `0.1919 s` median | `< 10.0 s` | `PR-02` |
| `1 m x 1 m` PEC flat plate @ 10 GHz | `41.456 dBsm` (`-0.000 dB` err; max `0.284 dB` > 0 dBsm) | `<= 1.5 dB` | `PR-03` |
| `1 m` PEC dihedral @ 10 GHz | `44.466 dBsm` (`0.000 dB` err; `+46.702 dB` b2-b1) | `<= 2.5 dB` | `PR-03` |
| `1 m` PEC triangular trihedral @ 10 GHz | `36.705 dBsm` (`+0.021 dB` peak; `0.705 dB` in 20° cone) | `<= 2.5 dB` | `PR-03` |
| 45°-rolled dihedral quad-pol reciprocity | `48.805 dB` cross-pol margin; `|HV - VH| = 0.0000 dB` | `< 0.1 dB` | `PR-03` |
| Dr.Jit CUDA BVH ray-tracing throughput | `22.80 pulses/s` median (`3330 MiB` peak VRAM) | `>= 10 pulses/s`, `< 12 GB` | `PR-03` |
| `1024x2048x64` RF + noise + CPHD synthesis | `1.3337 s` wall (`0.2685 s` inner BLAS) | `< 15.0 s` | `PR-04` |
| `1/f` oscillator phase noise slope | `-9.981 dB/dec` (theory `-10.0 dB/dec`) | `[-13, -7] dB/dec` | `PR-04` |
| `FastSAR` Exact Backprojection (`1024x1024`) | **`0.0114 s`** median (`201 MiB` CuPy pool) | `< 15.0 s` | `PR-05` |
| `FastSAR` Polar Format Algorithm (`1024x1024`) | **`0.0326 s`** median (`112 MiB` CuPy pool) | `< 5.0 s` | `PR-05` |
| `FastSAR` Factorized Backprojection (`1024x1024`) | **`0.0371 s`** median (`0.000043 rad` phase RMSE) | `<= 0.15 rad` | `PR-05` |
| E2E trihedral (`sarsim run` -> SICD) | `peak_err = 0.0015 m`; `36.004 dBsm` (`-0.680 dB`) | `< 0.2 m`, `<= 2.5 dB` | `PR-05` |
| `ISCE3` `0.25.23` GPU `Crossmul` on `sm_120` | `cc 12.0` native; `max |gpu - cpu| = 1.92e-6 rad` | CUDA execution | `PR-06` |
| Repeat-pass InSAR interferogram (`ICU` unwrap) | `0.00424 rad` med err (`0.04624 rad` max; `coh 0.9998`) | `< 0.25 rad` | `PR-06` |
| Tropospheric slant-delay roundtrip | `0.0157%` span err (`0.3179%` med rel err) | `< 5%` | `PR-06` |
| FastAPI SICD preview latency (`p50`) | **`3.54 ms`** | `< 300 ms` | `PR-06` |
| Three.js orbit drag (headless SwiftShader) | `60.04 FPS` | `>= 30 FPS` | `PR-06` |

---

## Architecture

Every stage communicates through typed Python contracts (`PlatformStateTable`, `BounceEventTable`, `ComplexPulseMatrix`) and immutable NGA files (`CPHD`, `SICD 1.3.0`) so backends stay independently swappable.

```mermaid
flowchart LR
    A["YAML / JSON ScenarioSpec\n(Pydantic v2)"] --> B["Trajectory & Scene Preprocessor\nskyfield / CubicSpline / rfft2 + Delaunay"]
    B --> C["GPU PO-SBR Physics Core\nsionna-rt + Dr.Jit CUDA BVH (sm_120)"]
    C -->|"BounceEventTable\n(orders 1..5, Jones 2x2)"| D["RF Channel & Noise Engine\nLFM / FMCW / SFCW / PMCW + 1/f + kTBF + RFI"]
    D -->|"NGA CPHD\n(sarkit / sarpy, SGN=-1)"| E["GPU Image Formation\nFastSAR 1.0.1 (BP / FFBP / PFA)"]
    E -->|"NGA SICD 1.3.0\n(sarkit / sarpy)"| F["Optional ISCE3 InSAR Env\nisce3-cuda 0.25.23 (EAR99 NLR)"]
    E --> G["FastAPI + React / Three.js\nInteractive 3D Workbench"]
    C --> G
    D -.->|"optional subprocess"| H["External FERS Binary\n(GPL-2.0, not linked)"]
```

- **Single core virtualenv (`~/.venvs/sarsim`, Python 3.12):** `sarkit 1.12.1`, `sarpy 2.1.2`, `sionna-rt 2.2.1`, `mitsuba 3.9.1`, `drjit 1.5.0`, `fastsar 1.0.1`, `cupy-cuda12x 14.3.0`, `jax 0.12.2` (CUDA 12.9), `skyfield 1.55`, `trimesh 5.2.6`, `tifffile`, `fastapi 0.170.9`, and `numpy 2.6.0` coexist with zero version conflicts.
- **Modular package layout (`v2-02`):** Refactored the former `physics`, `cli`, and `api` monoliths into cohesive modules (post-refactor max `14.1 KB` across refactored modules; `src/sarsim/physics/polarimetry.py`).
- **Isolated optional InSAR env (`~/miniconda3/envs/isce3_env`):** `isce3-cuda 0.25.23` stays isolated via `conda-forge` so HDF5 and CUDA pins never touch the core virtualenv.

---

## Visual Showcase

### v3 Accuracy Remediation, Org-Backed Exploitation & Aerospace Workbench (`v3-01`)

Clean-room implementations referenced from **NGA `sarpy` / `sarkit`**, **ESA SNAP / DLR PolSARpro**, **UK MoD `dstl/sarcastic`**, and **NASA JPL `isce3`**, paired with an aerospace workbench inspired by **Palantir Blueprint**, **NASA OpenMCT**, **Capella Console**, **Umbra Canopy**, and **Rerun**.

| Composite 3D LEO Scene (`leo_spotlight · 5 tris`) | NGA Mangis Density Remap (`amplitude_to_density`) |
| :---: | :---: |
| ![LEO composite 3D scene](docs/assets/v3/ui_leo_composite.png) | ![NGA Density Remap](docs/assets/v3/ui_exploitation_density.png) |
| **NGA Color Subaperture Imaging (CSI RGB)** | **Quad-Pol Pauli RGB + Crosshair Inspector** |
| ![CSI RGB](docs/assets/v3/ui_exploitation_csi.png) | ![Pauli RGB and inspector](docs/assets/v3/ui_exploitation_pauli.png) |
| **Oversampled 1D IPR Cuts (`-13.26 dB` ref)** | |
| ![IPR cuts dual curves](docs/assets/v3/ui_ipr_cuts.png) | |

### `FastSAR 1.0.1` Stack InSAR, Autofocus & RGIQE (`v2-03`)

Native `FastSAR 1.0.1` multi-pass stack coherence/InSAR, phase-gradient autofocus, and RGIQE/RNIIRS quality telemetry exposed via `sarsim` CLI commands.

| Stack InSAR (`4.0 mm` -> `3.991 mm`, `coh 0.9998`) | Autofocus (`3.0 rad` quad -> `-13.24 dB` PSLR) |
| :---: | :---: |
| ![FastSAR stack InSAR](docs/assets/v2/fastsar_stack_insar.png) | ![FastSAR autofocus](docs/assets/v2/fastsar_autofocus.png) |
| **RGIQE Quality Card (RNIIRS `6.63`, `-13.26 dB` PSLR)** | |
| ![FastSAR RGIQE card](docs/assets/v2/fastsar_rgiqe_card.png) | |

---

### Dynamic GMTI, Micro-Doppler, PTD/MEC Diffraction & Correlated Clutter (`v2-04`)

Moving-target kinematics, wedge edge diffraction (`PTD/MEC`), K-distributed correlated clutter, and sea/foliage scattering models.

| Dynamic Micro-Doppler (`2125.0 Hz` vs `2095.85 Hz`, `1.39%` err) | GMTI Azimuth Shift (`-500.0 m`, `0.0 m` err) |
| :---: | :---: |
| ![Dynamic micro-Doppler](docs/assets/v2/dynamic_micro_doppler.png) | ![GMTI azimuth shift](docs/assets/v2/gmti_azimuth_shift.png) |
| **PTD/MEC Wedge Diffraction (symmetry err `5.90e-13`)** | **K-Distributed Clutter (`M2=3.036` vs `3.0`, `1.98x2.97 m`)** |
| ![PTD/MEC wedge](docs/assets/v2/ptd_mec_wedge.png) | ![K-distribution clutter](docs/assets/v2/clutter_k_distribution.png) |
| **Sea (`+6.58 dB` VV-HH) & Foliage (`-58.6 dB` @ `30 m`)** | |
| ![Sea and foliage models](docs/assets/v2/sea_foliage_models.png) | |

---

### ATR Dataset Pipeline & Multi-Format Exporters (`v2-05`)

Deterministic parameter-sweep generator emitting validated SICD products with projected bboxes/masks (`8/8` peak-in-bbox, `0.0183 s` idempotent resume), COCO JSON (`17.0 KB`), and WebDataset `.tar` shards (`1.15 MB`, `32` members).

| ATR Dataset Gallery (`trihedral_1m` & `dihedral_1m`, `train=4 / val=2 / test=2`) |
| :---: |
| ![ATR dataset gallery](docs/assets/v2/atr_dataset_gallery.png) |

### Interactive 3D Workbench & Web UI (`PR-06`)

Built with React, TypeScript, Vite, Three.js, and FastAPI. Dark aerospace layout featuring live 3D aperture geometry, scenario validation, bounce-layer isolation, inferno SICD rendering, and IPR telemetry cards.

| Initial 3D Scene & Flight Spline | Scenario Validation (Green normalized schema) |
| :---: | :---: |
| ![Initial load](docs/assets/pr06/ui_initial_load.png) | ![Edit validate](docs/assets/pr06/ui_edit_validate.png) |
| **Inline Error Guard (`waveform.prf_hz`)** | **90° Camera Orbit (+31.5% pixel delta)** |
| ![Invalid form](docs/assets/pr06/ui_invalid_form.png) | ![Orbit 3D](docs/assets/pr06/ui_orbit_3d.png) |
| **End-to-End Run Complete (17.13 s total)** | **Bounce-Order Isolation (Order 3: 36.01 dBsm)** |
| ![Run complete](docs/assets/pr06/ui_run_complete.png) | ![Bounce toggle](docs/assets/pr06/ui_bounce_toggle.png) |
| **IPR Metrics Telemetry (matches `metrics.json`)** | |
| ![IPR metrics](docs/assets/pr06/ui_ipr_metrics.png) | |

---

### GPU Image Formation & End-to-End SICD Verification (`PR-05`)

Powered by `saulpingerman/FastSAR` (MIT) with CuPy + JAX CUDA on RTX 5080. Exact BP runs in `11.4 ms`, PFA in `32.6 ms`, and FFBP in `37.1 ms` on `1024x1024` grids.

| E2E 1 m Trihedral (`peak_err=1.5 mm`, `-0.68 dB`) | E2E Dihedral + Ground Double-Bounce Layover |
| :---: | :---: |
| ![E2E trihedral](docs/assets/pr05/e2e_trihedral_sicd.png) | ![E2E dihedral](docs/assets/pr05/e2e_dihedral_sicd.png) |
| **Exact BP Point-Target IPR Cuts (`-13.26 dB` PSLR)** | **PFA vs Exact BP (`0.00029 px`, `0.00047 dB`)** |
| ![BP point IPR](docs/assets/pr05/bp_point_ipr.png) | ![PFA vs BP](docs/assets/pr05/pfa_vs_bp.png) |
| **Factorized BP Phase Diff (`0.000043 rad` RMSE)** | **Sliding Spotlight 3-Target Array** |
| ![Factorized BP diff](docs/assets/pr05/factorized_bp_diff.png) | ![Sliding spotlight](docs/assets/pr05/sliding_spotlight_sicd.png) |
| **Stripmap Constant Azimuth Resolution (`<= 1.0%`)** | **1/f Phase Noise IPR Degradation (`+24.6 dB` ISLR)** |
| ![Stripmap](docs/assets/pr05/stripmap_sicd.png) | ![Phase noise IPR](docs/assets/pr05/phase_noise_ipr_degrade.png) |
| **`sarpy` SICD Cross-Read Metadata Overlay** | **`fastsar.doctor` GPU & Reader Status** |
| ![sarpy SICD view](docs/assets/pr05/sarpy_sicd_view.png) | ![FastSAR doctor](docs/assets/pr05/fastsar_doctor.png) |

---

### GPU PO-SBR Ray Tracing & Analytical RCS Benchmarks (`PR-03`)

Pure Dr.Jit CUDA BVH ray tracer (with `sionna-rt` Fresnel physics) tracing per-pulse full-polarimetric ray tubes across bounce orders `1..5`. Built natively for RTX 5080 (`sm_120`) after discovering stock WSL2's `libnvoptix.so.1` stub lacks `optixQueryFunctionTable`.

| 1 m × 1 m PEC Flat Plate (`-0.000 dB` peak err) | 1 m PEC Dihedral (`+46.7 dB` b2 over b1) |
| :---: | :---: |
| ![Flat plate RCS](docs/assets/pr03/flat_plate_rcs.png) | ![Dihedral RCS](docs/assets/pr03/dihedral_rcs.png) |
| **1 m PEC Triangular Trihedral (`+0.021 dB` peak)** | **45°-Rolled Dihedral Quad-Pol (`0.0000 dB` HV-VH)** |
| ![Trihedral RCS](docs/assets/pr03/trihedral_rcs.png) | ![Quad pol dihedral](docs/assets/pr03/quad_pol_dihedral.png) |
| **RaySAR-Style Multi-Bounce Range Decomposition** | **Squint-Angle Self-Occlusion (0° -> 20°)** |
| ![Bounce layers](docs/assets/pr03/bounce_layers.png) | ![Squint occlusion](docs/assets/pr03/squint_occlusion.png) |
| **Dielectric Permittivity Sweep (`0.0001 dB` err)** | **Dr.Jit Blackwell `sm_120` Check** |
| ![Permittivity sweep](docs/assets/pr03/permittivity_sweep.png) | ![DrJit check](docs/assets/pr03/drjit_blackwell_check.png) |
| **64-Pulse VRAM Profile (`3330 MiB` peak)** | **OptiX / `PO-SBR-Python` Probe Result** |
| ![GPU mem trace](docs/assets/pr03/gpu_mem_trace.png) | ![OptiX probe](docs/assets/pr03/optix_probe_result.png) |

---

### ISCE3 Repeat-Pass InSAR & Atmospheric Delays (`PR-06`)

Isolated `isce3-cuda 0.25.23` (`conda-forge`, Apache-2.0, **US EAR99 NLR**) executing `isce3.cuda.signal.Crossmul` directly on RTX 5080 (`cc 12.0`) paired with `isce3.unwrap.ICU`.

| Repeat-Pass Interferogram (`0.0042 rad` med err) | Saastamoinen Tropospheric Slant Delay (`0.0157%` err) |
| :---: | :---: |
| ![InSAR interferogram](docs/assets/pr06/insar_interferogram.png) | ![InSAR tropo delay](docs/assets/pr06/insar_tropo_delay.png) |
| **`isce3.cuda` Blackwell Verification** | |
| ![ISCE3 CUDA check](docs/assets/pr06/isce3_cuda_check.png) | |

---

### RF Waveforms, Transceiver Noise & CPHD Synthesis (`PR-04`)

Clean-room two-level `float64`-anchored NumPy BLAS synthesizer matching NGA CPHD `Global/SGN = -1` natively for `FastSAR`.

| LFM Chirp Range Profile (`0.006 bin` err) | FMCW Beat FFT (2.0 m separation, `0.069%` err) |
| :---: | :---: |
| ![LFM profile](docs/assets/pr04/lfm_range_profile.png) | ![FMCW beat](docs/assets/pr04/fmcw_beat_fft.png) |
| **SFCW Profile (`0.00099 m` err)** | **PMCW 1023-Chip m-Sequence (`28.6 dB` PSLR)** |
| ![SFCW profile](docs/assets/pr04/sfcw_profile.png) | ![PMCW matched](docs/assets/pr04/pmcw_matched.png) |
| **1/f Oscillator Phase Noise (`-9.981 dB/dec`)** | **kTBF Thermal Noise Floor (`-0.014 dB` err)** |
| ![Phase noise PSD](docs/assets/pr04/phase_noise_psd.png) | ![Thermal noise](docs/assets/pr04/thermal_noise_hist.png) |
| **CW RFI Tone Injection (`+0.05 dB` INR err)** | **Bistatic 500 m Delay (`2.59e-18 s` err)** |
| ![RFI spectrum](docs/assets/pr04/rfi_spectrum.png) | ![Bistatic delay](docs/assets/pr04/bistatic_delay.png) |
| **GPU-Traced Trihedral CPHD Spectrum** | **Isolated FERS Subprocess Guard (no GPL linked)** |
| ![Trihedral CPHD](docs/assets/pr04/trihedral_cphd_spectrum.png) | ![FERS guard](docs/assets/pr04/fers_missing_binary.png) |

---

### Trajectories, Orbits & Surface-Roughening Preprocessor (`PR-02`)

Offline `skyfield` SGP4 TLE propagation, analytical two-body Kepler orbits, `CubicSpline` UAV banking paths, GeoTIFF DEM ingestion via `tifffile`, and deterministic `rfft2`/Delaunay surface roughening inspired by `dstl/sarcastic`'s `materialise`.

| Offline ISS-Like LEO Orbit (`skyfield`) | 53° Circular Keplerian Orbit |
| :---: | :---: |
| ![LEO orbit](docs/assets/pr02/leo_orbit.png) | ![Kepler orbit](docs/assets/pr02/kepler_orbit.png) |
| **Curved UAV Cubic Spline Kinematics** | **Broadside vs ±15° Squint Geometry** |
| ![UAV spline](docs/assets/pr02/uav_spline.png) | ![Squint geometry](docs/assets/pr02/squint_geometry.png) |
| **Grass Surface Roughening (`0.91%` RMS err)** | **Deterministic Seed 42 (`0.0 m` diff)** |
| ![Roughen grass](docs/assets/pr02/roughen_grass.png) | ![Roughen determinism](docs/assets/pr02/roughen_determinism.png) |
| **Water Surface Normals (100% `+Z`)** | **1 m Trihedral Orthogonality (`0.0` dot product)** |
| ![Water normals](docs/assets/pr02/roughen_water_normals.png) | ![Trihedral normals](docs/assets/pr02/trihedral_normals.png) |
| **32-Bit GeoTIFF DEM Mesh (`0.0 m` elev err)** | **Unknown Material Guard (lists valid IDs)** |
| ![DEM mesh](docs/assets/pr02/dem_mesh.png) | ![Invalid material](docs/assets/pr02/invalid_material.png) |

---

### Universal NGA CPHD & SICD 1.3.0 Data Bus (`PR-01`)

Pydantic v2 `ScenarioSpec` validation at the CLI/API boundary with `sarkit 1.12.1` read/write/XSD validation and `sarpy 2.1.2` cross-reader parity.

| CPHD Phase History Roundtrip (`64x128`, `0.0` err) | SICD 1.3.0 Complex Roundtrip (`256x256`, `0.0` err) |
| :---: | :---: |
| ![CPHD roundtrip](docs/assets/pr01/cphd_roundtrip.png) | ![SICD roundtrip](docs/assets/pr01/sicd_roundtrip.png) |

---

## Quickstart (WSL2 `Ubuntu-24.04`)

```bash
# 1. Bootstrap Python 3.12 virtualenv on Linux ext4
bash scripts/bootstrap_wsl.sh
source ~/.venvs/sarsim/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 2. Verify GPU, physics, imaging, and NGA bus
sarsim doctor
python scripts/check_licenses.py

# 3. Run end-to-end trihedral simulation (PO-SBR -> RF -> CPHD -> FastSAR -> SICD)
sarsim run --scenario fixtures/scenarios/trihedral_spotlight.yaml --out ~/sarsim-runs/demo

# 4. Optional: install isolated ISCE3 CUDA env (Apache-2.0, US EAR99 NLR)
bash scripts/bootstrap_isce3.sh

# 5. Launch the interactive 3D workbench
uvicorn sarsim.api.app:app --port 8000 &
npm --prefix apps/web install
npm --prefix apps/web run dev -- --port 5173
```

Open `http://localhost:5173`, pick a preset, tweak frequency/bandwidth/squint/PRF, toggle bounce layers `Order 1`–`Order 3`, and inspect calibrated SICD imagery and IPR metrics live.

### Docker & DevContainer Quickstart

The multi-stage [`Dockerfile`](Dockerfile) builds on `nvidia/cuda:12.9.1-runtime-ubuntu24.04` (matching `uv.lock`'s Blackwell `sm_120` CUDA 12.9 runtime), installs `uv 0.14.0` and Node.js 22, pre-builds `apps/web/dist`, runs as non-root user `sarsim`, and exposes `HEALTHCHECK` on `http://127.0.0.1:8000/api/health`. Optional `isce3-cuda` (US EAR99 NLR) remains isolated outside the default image.

```bash
# Start the GPU-enabled FastAPI server on port 8000
docker compose up --build sarsim

# Start the API plus optional Vite dev server profile on port 5173
docker compose --profile dev up --build
```

For VS Code / Dev Containers, open the repository and reopen in container using [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) (`--gpus=all`, ports `8000`/`5173`, Python/Ruff/ESLint extensions, `postCreateCommand: "sarsim doctor"`).

---

## CI & Verification Gates

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on pushes to `main` and every pull request:
- **`python-cpu`:** `uv sync --frozen --extra api --extra dev`, `ruff check src tests scripts`, `mypy src`, `scripts/check_licenses.py`, and `pytest -m "not gpu and not isce3"` (**85/85 CPU CI**).
- **`web`:** `npm --prefix apps/web ci`, `npm --prefix apps/web run build`, and `npm --prefix apps/web test` (**13 Vitest** unit tests).

Local full-stack checks (including RTX 5080 GPU and optional `isce3_env` tests):

```bash
ruff check src tests scripts
mypy src
python scripts/check_licenses.py
pytest -m "not gpu and not isce3"
pytest tests/
npm --prefix apps/web run build
npm --prefix apps/web test
npm --prefix apps/web run test:e2e
```

Current status: **102/102 pytest** (**101** GPU/CPU + **1** ISCE3 CUDA) · **85/85 CPU CI** · **13 Vitest** · **1 Playwright smoke** (including live `isce3.cuda.signal.Crossmul` + `ICU` execution on RTX 5080).

---

## Repository Hygiene

See [`docs/REPO_HYGIENE.md`](docs/REPO_HYGIENE.md) for why existing `docs/assets/` PNGs remain plain git blobs, how `.gitattributes` configures opt-in Git LFS strictly for future heavy binary fixtures (`*.glb`, `*.gltf`, `*.ply`, `*.cphd`, `*.crsd`, `*.sicd`, `*.sidd`, `*.tar`, `*.zarr`), and migration commands if assets move to LFS or GitHub Releases later.

---

## Known Caveats

- **WSL2 OptiX stub:** Stock WSL2 `/usr/lib/wsl/lib/libnvoptix.so.1` lacks `optixQueryFunctionTable`. `SionnaRTBackend` automatically executes our pure Dr.Jit CUDA BVH ray tracer on RTX 5080 `sm_120`, and `optix_probe.py` reports `SKIPPED_WITH_REASON` for `PO-SBR-Python` / `rtxpy` until native Linux or Windows OptiX SDK + `nvcc` are installed.
- **`FastSAR` `nvcc` notice:** When `CUDA_PATH` is unset, the float32 FFBP final stage runs on CUDA cores rather than tensor cores (`37.1 ms` on `1024x1024`).
- **`sarpy` deprecation warnings:** `sarpy 2.1.2` logs deprecation warnings pointing to `sarkit`, which is already our primary reader/writer.
- **Tauri desktop wrapper:** Deferred until `cargo` and `rustc` are installed; `apps/web/` is ready to wrap directly.

---

## Licensing & Export Control

| Layer / Package | License | Integration |
| :--- | :--- | :--- |
| Core runtime (`sarkit`, `sarpy`, `skyfield`, `trimesh`, `tifffile`, `pydantic`, `numpy`, `scipy`, `matplotlib`) | MIT / Apache-2.0 / BSD / PSF-2.0 / MPL-2.0 | Audited via `scripts/check_licenses.py` (32/32 OK) |
| `[physics]` (`sionna-rt`, `mitsuba`, `drjit`) | Apache-2.0 / BSD | Optional extra in `~/.venvs/sarsim` |
| `[imaging]` (`fastsar`, `jax`, `cupy-cuda12x`) | MIT / Apache-2.0 | Optional extra in `~/.venvs/sarsim` |
| `[api]` (`fastapi`, `uvicorn`, `httpx`) | MIT / BSD | Optional extra in `~/.venvs/sarsim` |
| `isce3-cuda` (`~/miniconda3/envs/isce3_env`) | Apache-2.0 (**US EAR99 NLR**) | Isolated `conda-forge` environment only |
| `stpaine/FERS` | GPL-2.0 | Optional external subprocess (`fers_adapter.py`); zero GPL code in repo |
| `radarsimpy`, `AutofocusSAR`, `RaySAR`, `dsarsim`, `sarcastic` | GPL / commercial-binary / archived | Excluded from core dependencies |

---

## Stacked Branch Chain

| Branch | Summary |
| :--- | :--- |
| `pr-01-foundation` | WSL2 bootstrap, `ScenarioSpec`, typed contracts, `sarkit`/`sarpy` CPHD & SICD bus |
| `pr-02-trajectory-scene` | Offline `skyfield` orbits, UAV splines, `rfft2`/Delaunay surface roughening, GeoTIFF DEMs |
| `pr-03-physics-raytracer` | Dr.Jit CUDA BVH PO-SBR ray tracer (`sm_120`), analytical RCS benchmarks, OptiX probe |
| `pr-04-rf-cphd-engine` | LFM/FMCW/SFCW/PMCW waveforms, `1/f`/kTBF/RFI noise, BLAS CPHD engine, FERS adapter |
| `pr-05-fastsar-imaging` | `FastSAR` GPU BP/FFBP/PFA, IPR & calibrated RCS metrics, `sarsim run` E2E CLI |
| `pr-06-insar-ui` | Isolated `isce3-cuda` InSAR bridge, FastAPI backend, React/Three.js 3D workbench |
| `pr-07-readme-showcase` | 52 committed showcase assets under `docs/assets/` and full visual `README.md` |
| `v2-01-ci-frontend-tests` | GitHub Actions CPU CI, pytest markers, Vitest (6), and Playwright smoke (1) |
| `v2-02-refactor-monoliths` | Split `physics`, `cli`, and `api` monoliths into cohesive modules (max `14.1 KB`) |
| `v2-03-fastsar-v1-features` | Native `FastSAR 1.0.1` `process_stack`, autofocus, and RGIQE/RNIIRS telemetry |
| `v2-04-dynamic-diffraction-clutter` | GMTI micro-Doppler dynamics, PTD/MEC wedge diffraction, K-dist clutter, sea/foliage |
| `v2-05-atr-dataset-pipeline` | Deterministic ATR sweep generator with COCO JSON and WebDataset exporters |
| `v2-06-cuda-docker-lfs` | CUDA 12.9 Dockerfile, Compose, DevContainer, LFS policy, and v2 README showcase |
