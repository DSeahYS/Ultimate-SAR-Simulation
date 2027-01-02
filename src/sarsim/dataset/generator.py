"""Deterministic ATR parameter-sweep generator with resumable JSONL manifests."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sarsim.dataset.projector import (
    GridMetadata,
    grid_meta_from_fastsar_meta,
    project_bbox_xywh,
    rasterize_mesh_mask,
)
from sarsim.imaging.metrics import compute_coherent_gain
from sarsim.physics.clutter import ClutterConfig, apply_clutter_to_image
from sarsim.scene.loader import load_scene_mesh
from sarsim.schema.scenario import (
    AntennaSpec,
    Polarization,
    ProcessingSpec,
    RFSpec,
    ScenarioSpec,
    SceneAsset,
    SceneSpec,
    TrajectorySpec,
    TransformSpec,
    WaveformSpec,
    Waypoint,
    load_scenario,
)
from sarsim.trajectory._frames import enu_basis, geodetic_to_ecef

DatasetSplit = Literal["train", "val", "test"]
ImagingAlgorithm = Literal["bp", "factorized_bp", "pfa"]
CollectionMode = Literal["spotlight", "sliding_spotlight", "stripmap", "burst"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetTargetSpec(_StrictModel):
    label: str = Field(min_length=1)
    category_id: int = Field(ge=1)
    mesh_path: Path
    material_id: str = Field(default="pec", min_length=1)
    transform: TransformSpec = Field(default_factory=TransformSpec)


def _default_pols() -> list[Polarization]:
    return ["HH"]


def _default_snrs() -> list[float | None]:
    return [None]


class DatasetSweepConfig(_StrictModel):
    """Pydantic v2 configuration for deterministic ATR sweep dataset generation."""

    name: str = Field(min_length=1)
    base_scenario_path: Path | None = None
    targets: list[DatasetTargetSpec] = Field(default_factory=list)
    azimuths_deg: list[float] = Field(min_length=1)
    depressions_deg: list[float] = Field(min_length=1)
    polarizations: list[Polarization] = Field(default_factory=_default_pols, min_length=1)
    snr_db_levels: list[float | None] = Field(default_factory=_default_snrs, min_length=1)
    seed: int = 0
    grid_size: tuple[int, int] = (128, 128)
    pixel_spacing_m: tuple[float, float] = (0.1, 0.1)
    algorithm: ImagingAlgorithm = "bp"
    mode: CollectionMode = "spotlight"
    center_freq_hz: float = Field(default=10.0e9, gt=0)
    bandwidth_hz: float = Field(default=300.0e6, gt=0)
    slant_range_m: float = Field(default=2000.0, gt=0)
    aperture_deg: float = Field(default=3.0, gt=0, lt=90)
    pulse_count: int = Field(default=64, gt=1)
    num_samples: int = Field(default=128, gt=1)
    prf_hz: float = Field(default=64.0, gt=0)
    max_bounces: int = Field(default=5, ge=1)
    rays_per_lambda: float = Field(default=3.0, gt=0)
    max_rays: int = Field(default=120_000, ge=1)
    range_bin_m: float = Field(default=0.05, gt=0)
    enable_thermal_noise: bool = False
    window: bool = False
    backend: str = "auto"
    require_gpu: bool = False
    pad_px: float = Field(default=2.0, ge=0.0)
    db_range: float = Field(default=45.0, ge=10.0, le=100.0)
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)
    origin_llh: tuple[float, float, float] = (37.0, -122.0, 0.0)
    clutter: dict[str, Any] | None = None
    keep_cphd: bool = False

    @field_validator("depressions_deg")
    @classmethod
    def _valid_depressions(cls, value: list[float]) -> list[float]:
        for dep in value:
            if not (0.0 < float(dep) < 90.0):
                raise ValueError(f"depression angle must be in (0, 90), got {dep}")
        return value

    @field_validator("grid_size")
    @classmethod
    def _positive_grid(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError("grid_size entries must be positive")
        return value

    @field_validator("pixel_spacing_m")
    @classmethod
    def _positive_spacing(cls, value: tuple[float, float]) -> tuple[float, float]:
        if value[0] <= 0.0 or value[1] <= 0.0:
            raise ValueError("pixel_spacing_m entries must be positive")
        return value

    @field_validator("split_ratios")
    @classmethod
    def _valid_split_ratios(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(r < 0.0 for r in value) or sum(value) <= 0.0:
            raise ValueError("split_ratios must be non-negative and sum to > 0")
        return value

    @model_validator(mode="after")
    def _has_source(self) -> DatasetSweepConfig:
        if not self.targets and self.base_scenario_path is None:
            raise ValueError("Either 'targets' or 'base_scenario_path' must be provided")
        return self


@dataclass(slots=True)
class DatasetSampleRecord:
    """Single generated ATR chip entry persisted in ``manifest.jsonl``."""

    sample_id: str
    split: DatasetSplit
    label: str
    category_id: int
    azimuth_deg: float
    depression_deg: float
    pol: str
    snr_db: float | None
    freq_hz: float
    bandwidth_hz: float
    sicd_path: str
    png_path: str
    complex_npy_path: str
    mask_path: str
    bbox_xywh: tuple[float, float, float, float]
    peak_inside_bbox: bool
    peak_rc: tuple[int, int]
    image_shape: tuple[int, int] = (128, 128)
    pixel_spacing_m: tuple[float, float] = (0.1, 0.1)
    mask_area_px: int = 0
    algorithm: str = "bp"
    peak_amp: float = 0.0
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["bbox_xywh"] = [float(v) for v in self.bbox_xywh]
        raw["peak_rc"] = [int(v) for v in self.peak_rc]
        raw["image_shape"] = [int(v) for v in self.image_shape]
        raw["pixel_spacing_m"] = [float(v) for v in self.pixel_spacing_m]
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetSampleRecord:
        bbox = data["bbox_xywh"]
        peak = data["peak_rc"]
        shape = data.get("image_shape", (128, 128))
        spacing = data.get("pixel_spacing_m", (0.1, 0.1))
        return cls(
            sample_id=str(data["sample_id"]),
            split=data["split"],
            label=str(data["label"]),
            category_id=int(data["category_id"]),
            azimuth_deg=float(data["azimuth_deg"]),
            depression_deg=float(data["depression_deg"]),
            pol=str(data["pol"]),
            snr_db=None if data.get("snr_db") is None else float(data["snr_db"]),
            freq_hz=float(data["freq_hz"]),
            bandwidth_hz=float(data["bandwidth_hz"]),
            sicd_path=str(data["sicd_path"]),
            png_path=str(data["png_path"]),
            complex_npy_path=str(data["complex_npy_path"]),
            mask_path=str(data["mask_path"]),
            bbox_xywh=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            peak_inside_bbox=bool(data["peak_inside_bbox"]),
            peak_rc=(int(peak[0]), int(peak[1])),
            image_shape=(int(shape[0]), int(shape[1])),
            pixel_spacing_m=(float(spacing[0]), float(spacing[1])),
            mask_area_px=int(data.get("mask_area_px", 0)),
            algorithm=str(data.get("algorithm", "bp")),
            peak_amp=float(data.get("peak_amp", 0.0)),
            seed=int(data.get("seed", 0)),
        )


@dataclass(slots=True)
class RenderedSample:
    """Intermediate rendered chip returned by a sweep renderer."""

    image_complex: NDArray[np.complex64]
    grid_meta: GridMetadata
    vertices_enu: NDArray[np.float64]
    faces: NDArray[np.int64]
    freq_hz: float
    bandwidth_hz: float
    row_ss_m: float
    col_ss_m: float
    algorithm: str


SampleRenderer = Callable[
    [DatasetSweepConfig, DatasetTargetSpec, float, float, Polarization, float | None, int, Path],
    RenderedSample,
]


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "target"


def _fmt_angle(angle_deg: float) -> str:
    sign = "m" if angle_deg < 0.0 else ""
    return f"{sign}{abs(angle_deg):05.1f}".replace(".", "p")


def _make_sample_id(
    label: str,
    az_deg: float,
    dep_deg: float,
    pol: str,
    snr_db: float | None,
) -> str:
    snr_tag = (
        "clean"
        if snr_db is None
        else f"{snr_db:+.1f}".replace("+", "p").replace("-", "m").replace(".", "d")
    )
    return (
        f"{_slugify(label)}_az{_fmt_angle(az_deg)}"
        f"_dep{_fmt_angle(dep_deg)}_{pol.upper()}_snr{snr_tag}"
    )


def _sample_seed(base_seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{sample_id}".encode()).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def assign_split(
    sample_id: str,
    *,
    seed: int = 0,
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> DatasetSplit:
    """Deterministically assign ``train | val | test`` via SHA-256 of ``(seed, sample_id)``."""
    total = float(sum(split_ratios))
    r_train = float(split_ratios[0]) / total
    r_val = float(split_ratios[1]) / total
    digest = hashlib.sha256(f"{seed}:split:{sample_id}".encode()).digest()
    u = int.from_bytes(digest[:8], byteorder="big", signed=False) / float(1 << 64)
    if u < r_train:
        return "train"
    if u < r_train + r_val:
        return "val"
    return "test"


def load_sweep_config(path: Path) -> DatasetSweepConfig:
    """Load and validate a YAML/JSON ``DatasetSweepConfig``, resolving relative paths."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Sweep config not found: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    suffix = cfg_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        raw = yaml.safe_load(text)
    elif suffix == ".json":
        raw = json.loads(text)
    else:
        raise ValueError(f"Unsupported config extension {suffix!r}; expected .yaml, .yml, or .json")

    cfg = DatasetSweepConfig.model_validate(raw)
    base_dir = cfg_path.resolve().parent

    def _resolve(p: Path) -> Path:
        return p if p.is_absolute() else (base_dir / p).resolve()

    resolved_base = _resolve(cfg.base_scenario_path) if cfg.base_scenario_path is not None else None
    resolved_targets = [
        t.model_copy(update={"mesh_path": _resolve(t.mesh_path)}) for t in cfg.targets
    ]
    return cfg.model_copy(
        update={"base_scenario_path": resolved_base, "targets": resolved_targets}
    )


def _apply_transform(verts: NDArray[np.float64], transform: TransformSpec) -> NDArray[np.float64]:
    from scipy.spatial.transform import Rotation

    out = np.asarray(verts, dtype=np.float64).copy()
    if isinstance(transform.scale, (int, float)):
        out *= float(transform.scale)
    else:
        out *= np.asarray(transform.scale, dtype=np.float64)[np.newaxis, :]
    rx, ry, rz = transform.rotation_deg
    if rx != 0.0 or ry != 0.0 or rz != 0.0:
        out = np.asarray(
            Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).apply(out), dtype=np.float64
        )
    out += np.asarray(transform.translation_m, dtype=np.float64)[np.newaxis, :]
    return out


def _resolve_targets(
    config: DatasetSweepConfig,
    base_scenario: ScenarioSpec | None,
) -> list[DatasetTargetSpec]:
    if config.targets:
        return list(config.targets)
    assert base_scenario is not None
    targets: list[DatasetTargetSpec] = []
    for idx, asset in enumerate(base_scenario.scene.assets, start=1):
        targets.append(
            DatasetTargetSpec(
                label=asset.path.stem,
                category_id=idx,
                mesh_path=asset.path,
                material_id=asset.material_id,
                transform=asset.transform,
            )
        )
    if not targets:
        raise ValueError("base_scenario_path contains no scene assets to sweep")
    return targets


def _build_pass_geometry(
    origin_llh: tuple[float, float, float],
    azimuth_deg: float,
    depression_deg: float,
    slant_range_m: float,
    aperture_deg: float,
    pulse_count: int,
    prf_hz: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[Waypoint]]:
    """Build exact straight-line spotlight pass waypoints centered at ``origin_llh``."""
    lat0, lon0, alt0 = origin_llh
    scp_ecf = geodetic_to_ecef(lat0, lon0, alt0)
    rot_enu_to_ecef = enu_basis(lat0, lon0)

    az = math.radians(azimuth_deg)
    dep = math.radians(depression_deg)
    u_los_enu = np.array(
        [math.cos(dep) * math.cos(az), math.cos(dep) * math.sin(az), math.sin(dep)],
        dtype=np.float64,
    )
    # u_row points away from radar; u_col = up x u_row keeps right-handed ground plane.
    u_row_enu = np.array([-math.cos(az), -math.sin(az), 0.0], dtype=np.float64)
    u_col_enu = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), u_row_enu)

    collect_dur_s = max(float(pulse_count - 1) / float(prf_hz), 1.0e-3)
    half_arc_m = 0.5 * slant_range_m * math.radians(aperture_deg)
    speed_mps = (2.0 * half_arc_m) / collect_dur_s
    vel_ecef = (speed_mps * u_col_enu) @ rot_enu_to_ecef.T
    arp_mid_enu = slant_range_m * u_los_enu

    waypoints: list[Waypoint] = []
    for t_s, s_m in ((0.0, -half_arc_m), (0.5 * collect_dur_s, 0.0), (collect_dur_s, half_arc_m)):
        pos_enu = arp_mid_enu + s_m * u_col_enu
        pos_ecef = scp_ecf + pos_enu @ rot_enu_to_ecef.T
        waypoints.append(
            Waypoint(
                time_s=float(t_s),
                position_ecef_m=(float(pos_ecef[0]), float(pos_ecef[1]), float(pos_ecef[2])),
                velocity_ecef_mps=(float(vel_ecef[0]), float(vel_ecef[1]), float(vel_ecef[2])),
            )
        )
    return scp_ecf, arp_mid_enu, waypoints


@lru_cache(maxsize=2)
def _inferno_lut() -> NDArray[np.uint8]:
    cmap = matplotlib.colormaps["inferno"]
    rgba = cmap(np.linspace(0.0, 1.0, 256))
    return np.asarray(np.clip(np.round(rgba[:, :3] * 255.0), 0, 255), dtype=np.uint8)


def render_magnitude_png(
    img_complex: NDArray[np.complex64] | NDArray[np.complex128],
    out_path: Path,
    *,
    db_range: float = 45.0,
) -> Path:
    """Save a uint8 inferno dB magnitude preview PNG matching ``sarsim.api.preview``."""
    mag = np.abs(img_complex)
    peak = float(np.max(mag)) if mag.size > 0 else 0.0
    if peak <= 0.0:
        idx_u8 = np.zeros(mag.shape, dtype=np.uint8)
    else:
        db = 20.0 * np.log10(np.maximum(mag, peak * 1.0e-6) / peak)
        norm = np.clip((db + db_range) / db_range, 0.0, 1.0)
        idx_u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
    rgb = _inferno_lut()[idx_u8]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(out_path, format="PNG")
    return out_path


def _save_mask_png(mask: NDArray[np.uint8], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis = ((np.asarray(mask) > 0).astype(np.uint8)) * 255
    Image.fromarray(vis, mode="L").save(out_path, format="PNG")
    return out_path


def _load_manifest_records(manifest_path: Path) -> dict[str, DatasetSampleRecord]:
    completed: dict[str, DatasetSampleRecord] = {}
    if not manifest_path.is_file():
        return completed
    raw_lines = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid_lines: list[str] = []
    truncated_tail = False
    for idx, raw in enumerate(raw_lines):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            if idx == len(raw_lines) - 1:
                warnings.warn(
                    f"Ignoring truncated final line in {manifest_path}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                truncated_tail = True
                break
            raise
        valid_lines.append(raw)
        rec = DatasetSampleRecord.from_dict(payload)
        required = (rec.sicd_path, rec.png_path, rec.complex_npy_path, rec.mask_path)
        if all(Path(p).is_file() for p in required):
            completed[rec.sample_id] = rec
    if truncated_tail:
        content = ("\n".join(valid_lines) + "\n") if valid_lines else ""
        tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, manifest_path)
    return completed


def apply_clutter_scaled(
    image: NDArray[np.complex64] | NDArray[np.complex128],
    clutter_cfg: ClutterConfig,
    *,
    coherent_gain: float,
    row_ss_m: float,
    col_ss_m: float,
) -> NDArray[np.complex64]:
    """Add clutter scaled by ``coherent_gain * sqrt(row_ss_m * col_ss_m)``."""
    scale = float(coherent_gain) * math.sqrt(float(row_ss_m) * float(col_ss_m))
    if scale <= 0.0 or not math.isfinite(scale):
        raise ValueError(f"Clutter amplitude scale must be finite and > 0, got {scale}")
    arr = np.asarray(image, dtype=np.complex64)
    clutter = apply_clutter_to_image(np.zeros_like(arr), clutter_cfg)
    return np.asarray(arr + (clutter * scale).astype(np.complex64), dtype=np.complex64)


class _GpuPipelineRunner:
    """Lazy reusable GPU PO-SBR -> RF -> CPHD -> FastSAR -> SICD runner."""

    def __init__(self, config: DatasetSweepConfig, base_scenario: ScenarioSpec | None) -> None:
        self.config = config
        self.base_scenario = base_scenario
        self._tracer: Any | None = None
        self._imager: Any | None = None

    def _ensure_backends(self) -> tuple[Any, Any]:
        if self._tracer is None:
            from sarsim.physics.sionna_backend import SionnaRTBackend

            self._tracer = SionnaRTBackend(
                max_bounces=int(self.config.max_bounces),
                rays_per_lambda=float(self.config.rays_per_lambda),
                max_rays=int(self.config.max_rays),
                range_bin_m=float(self.config.range_bin_m),
            )
        if self._imager is None:
            from sarsim.imaging.fastsar_backend import FastSARBackend

            self._imager = FastSARBackend(
                algorithm=self.config.algorithm,
                mode=self.config.mode,
                backend=str(self.config.backend),
                window=bool(self.config.window),
                require_gpu=bool(self.config.require_gpu),
            )
        return self._tracer, self._imager

    def render(
        self,
        config: DatasetSweepConfig,
        target: DatasetTargetSpec,
        az_deg: float,
        dep_deg: float,
        pol: Polarization,
        snr_db: float | None,
        seed: int,
        sicd_path: Path,
    ) -> RenderedSample:
        from datetime import UTC, datetime

        from sarsim.io.cphd_bus import validate_cphd, write_cphd
        from sarsim.io.sicd_bus import write_sicd
        from sarsim.rf.channel import RFChannelEngine
        from sarsim.trajectory.airborne import AirborneSplineTrajectoryProvider

        tracer, imager = self._ensure_backends()
        base = self.base_scenario
        override_fc = "center_freq_hz" in config.model_fields_set
        override_bw = "bandwidth_hz" in config.model_fields_set
        fc = (
            float(base.waveform.center_freq_hz)
            if base is not None and not override_fc
            else float(config.center_freq_hz)
        )
        bw = (
            float(base.waveform.bandwidth_hz)
            if base is not None and not override_bw
            else float(config.bandwidth_hz)
        )
        pulse_dur = (
            float(base.waveform.pulse_duration_s)
            if base is not None
            else max(float(config.num_samples) / max(bw * 1.25, 1.0), 1.0e-6)
        )
        sample_rate = max(float(config.num_samples) / pulse_dur, bw * 1.1)

        scp_ecf, arp_mid_enu, waypoints = _build_pass_geometry(
            config.origin_llh,
            az_deg,
            dep_deg,
            config.slant_range_m,
            config.aperture_deg,
            config.pulse_count,
            config.prf_hz,
        )
        epoch = base.trajectory.epoch if base is not None else datetime(2026, 1, 1, tzinfo=UTC)
        antenna = (
            base.antenna
            if base is not None
            else AntennaSpec(
                gain_db=25.0,
                beamwidth_az_deg=15.0,
                beamwidth_el_deg=15.0,
                polarizations=[pol],
            )
        )
        rf = base.rf if base is not None else RFSpec(noise_figure_db=5.0, temp_k=290.0)
        materials = dict(base.scene.materials) if base is not None else {}

        scenario = ScenarioSpec(
            name=f"{config.name}_{_slugify(target.label)}",
            trajectory=TrajectorySpec(
                type="airborne_spline",
                epoch=epoch,
                waypoints=waypoints,
                pulse_count=config.pulse_count,
                prf_hz=config.prf_hz,
            ),
            waveform=WaveformSpec(
                type="lfm",
                center_freq_hz=fc,
                bandwidth_hz=bw,
                pulse_duration_s=pulse_dur,
                prf_hz=config.prf_hz,
                sample_rate_hz=sample_rate,
            ),
            antenna=antenna.model_copy(update={"polarizations": [pol]}),
            rf=rf,
            scene=SceneSpec(
                assets=[
                    SceneAsset(
                        path=target.mesh_path,
                        material_id=target.material_id,
                        transform=target.transform,
                    )
                ],
                materials=materials,
            ),
            processing=ProcessingSpec(
                mode=config.mode,
                algorithm=config.algorithm,
                grid_size=config.grid_size,
                pixel_spacing_m=config.pixel_spacing_m,
            ),
        )

        platform = AirborneSplineTrajectoryProvider(aim_point_ecef=scp_ecf).sample(scenario)
        bounces = tracer.trace(scenario, platform)
        rf_engine = RFChannelEngine(
            num_samples=config.num_samples,
            seed=seed,
            enable_thermal_noise=(snr_db is None and config.enable_thermal_noise),
        )
        pulses = rf_engine.synthesize(scenario, platform, bounces, polarization=pol)

        if snr_db is not None:
            sig_power = float(np.mean(np.abs(pulses.data) ** 2))
            if sig_power > 0.0:
                n_coh = float(pulses.data.shape[0] * pulses.data.shape[1])
                noise_power = sig_power * n_coh * (10.0 ** (-float(snr_db) / 10.0))
                std_iq = math.sqrt(0.5 * noise_power)
                rng = np.random.default_rng(seed)
                noise = (
                    rng.normal(0.0, std_iq, size=pulses.data.shape)
                    + 1j * rng.normal(0.0, std_iq, size=pulses.data.shape)
                ).astype(np.complex64)
                pulses.data = np.asarray(pulses.data + noise, dtype=np.complex64)

        cphd_path = sicd_path.parent.parent / "cphd" / f"{sicd_path.stem}.cphd"
        cphd_path.parent.mkdir(parents=True, exist_ok=True)
        write_cphd(
            cphd_path,
            pulses,
            collection_id=sicd_path.stem.upper()[:24],
            tx_pol=pol[0],
            rx_pol=pol[1],
        )
        cphd_errors = validate_cphd(cphd_path)
        if cphd_errors:
            raise RuntimeError(f"CPHD validation failed for {sicd_path.stem}: {cphd_errors}")

        img_sicd, img_meta = imager.form_image_with_meta(
            scenario,
            cphd_path,
            sicd_path,
            grid_size=config.grid_size,
            pixel_spacing_m=config.pixel_spacing_m,
        )
        if not config.keep_cphd and cphd_path.is_file():
            cphd_path.unlink()

        if config.clutter is not None:
            clutter_kwargs = dict(config.clutter)
            clutter_kwargs.setdefault("seed", seed)
            row_ss_m = float(img_meta["row_ss_m"])
            col_ss_m = float(img_meta["col_ss_m"])
            clutter_kwargs.setdefault("pixel_spacing_m", 0.5 * (row_ss_m + col_ss_m))
            clutter_kwargs.setdefault("freq_hz", fc)
            clutter_kwargs.setdefault("incidence_deg", max(1.0, min(89.0, 90.0 - dep_deg)))
            raw_gain = img_meta.get("coherent_gain")
            coherent_gain = (
                float(raw_gain)
                if raw_gain is not None
                else compute_coherent_gain(
                    config.pulse_count, config.num_samples, window=bool(config.window)
                )
            )
            img_sicd = apply_clutter_scaled(
                img_sicd,
                ClutterConfig(**clutter_kwargs),
                coherent_gain=coherent_gain,
                row_ss_m=row_ss_m,
                col_ss_m=col_ss_m,
            )
            # Rewrite SICD so on-disk complex pixels stay identical to .npy and .png.
            mid = platform.arp_pos_ecef.shape[0] // 2
            algo = str(img_meta["algorithm"])
            scp_ecf_arr = np.asarray(img_meta["scp_ecf"], dtype=np.float64)
            if img_meta.get("aperture_angle_rad") is not None:
                aperture_angle_rad = float(img_meta["aperture_angle_rad"])
            elif platform.arp_pos_ecef.shape[0] >= 2:
                los0 = platform.arp_pos_ecef[0] - scp_ecf_arr
                los1 = platform.arp_pos_ecef[-1] - scp_ecf_arr
                n0 = float(np.linalg.norm(los0))
                n1 = float(np.linalg.norm(los1))
                aperture_angle_rad = (
                    float(np.arccos(np.clip(float(np.dot(los0 / n0, los1 / n1)), -1.0, 1.0)))
                    if (n0 > 0.0 and n1 > 0.0)
                    else 0.0
                )
            else:
                aperture_angle_rad = 0.0
            sicd_meta: dict[str, Any] = {
                "collector_name": "SARSIM",
                "core_name": sicd_path.stem.upper()[:24],
                "mode_type": str(img_meta["sicd_mode_type"]),
                "image_form_algo": "PFA" if algo == "pfa" else "OTHER",
                "collect_start": epoch,
                "scp_ecf": scp_ecf_arr,
                "arp_pos_ecf": platform.arp_pos_ecef[mid],
                "arp_vel_ecf": platform.arp_vel_ecef[mid],
                "arp_pos_history_ecf": platform.arp_pos_ecef,
                "tx_time_s": platform.timestamps_s,
                "window": bool(config.window),
                "t_start_proc": 0.0,
                "aperture_angle_rad": aperture_angle_rad,
                "row_ss_m": row_ss_m,
                "col_ss_m": col_ss_m,
                "center_freq_hz": float(img_meta["center_freq_hz"]),
                "bandwidth_hz": float(img_meta["bandwidth_hz"]),
                "tx_pol": pol[0],
                "rx_pol": pol[1],
                "collect_duration_s": float(
                    max(platform.timestamps_s[-1] - platform.timestamps_s[0], 1.0e-6)
                ),
            }
            if img_meta.get("u_row_ecf") is not None:
                sicd_meta["u_row_ecf"] = np.asarray(img_meta["u_row_ecf"], dtype=np.float64)
            if img_meta.get("u_col_ecf") is not None:
                sicd_meta["u_col_ecf"] = np.asarray(img_meta["u_col_ecf"], dtype=np.float64)
            write_sicd(sicd_path, img_sicd, meta=sicd_meta)

        mesh = load_scene_mesh(target.mesh_path)
        verts_enu = _apply_transform(mesh.vertices, target.transform)
        grid_meta = grid_meta_from_fastsar_meta(img_meta, arp_pos_enu=arp_mid_enu, plane="ground")
        return RenderedSample(
            image_complex=np.asarray(img_sicd, dtype=np.complex64),
            grid_meta=grid_meta,
            vertices_enu=verts_enu,
            faces=np.asarray(mesh.faces, dtype=np.int64),
            freq_hz=float(img_meta["center_freq_hz"]),
            bandwidth_hz=float(img_meta["bandwidth_hz"]),
            row_ss_m=float(img_meta["row_ss_m"]),
            col_ss_m=float(img_meta["col_ss_m"]),
            algorithm=str(img_meta["algorithm"]),
        )


def generate_atr_dataset(
    config: DatasetSweepConfig,
    out_dir: Path,
    *,
    resume: bool = True,
    sample_renderer: SampleRenderer | None = None,
) -> list[DatasetSampleRecord]:
    """Generate a deterministic, resumable ATR dataset shard under ``out_dir``.

    Writes ``manifest.jsonl`` incrementally after every sample so re-running with
    ``resume=True`` skips completed ``sample_id`` entries without initializing the GPU.
    """
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    sicd_dir = out_root / "sicd"
    png_dir = out_root / "png"
    complex_dir = out_root / "complex"
    mask_dir = out_root / "masks"
    manifest_path = out_root / "manifest.jsonl"

    base_scenario = (
        load_scenario(config.base_scenario_path, check_paths=True)
        if config.base_scenario_path is not None
        else None
    )
    targets = _resolve_targets(config, base_scenario)

    existing = _load_manifest_records(manifest_path) if resume else {}
    if not resume and manifest_path.exists():
        manifest_path.unlink()

    records: list[DatasetSampleRecord] = []
    runner: _GpuPipelineRunner | None = None

    sweep_items: list[tuple[DatasetTargetSpec, float, float, Polarization, float | None]] = [
        (target, float(az), float(dep), pol, None if snr is None else float(snr))
        for target in targets
        for az in config.azimuths_deg
        for dep in config.depressions_deg
        for pol in config.polarizations
        for snr in config.snr_db_levels
    ]

    for target, az_deg, dep_deg, pol, snr_db in sweep_items:
        sample_id = _make_sample_id(target.label, az_deg, dep_deg, pol, snr_db)
        if resume and sample_id in existing:
            records.append(existing[sample_id])
            continue

        for d in (sicd_dir, png_dir, complex_dir, mask_dir):
            d.mkdir(parents=True, exist_ok=True)

        seed = _sample_seed(config.seed, sample_id)
        split = assign_split(sample_id, seed=config.seed, split_ratios=config.split_ratios)
        sicd_path = sicd_dir / f"{sample_id}.sicd"
        png_path = png_dir / f"{sample_id}.png"
        complex_path = complex_dir / f"{sample_id}.npy"
        mask_path = mask_dir / f"{sample_id}.png"

        if sample_renderer is not None:
            rendered = sample_renderer(
                config, target, az_deg, dep_deg, pol, snr_db, seed, sicd_path
            )
        else:
            if runner is None:
                runner = _GpuPipelineRunner(config, base_scenario)
            rendered = runner.render(config, target, az_deg, dep_deg, pol, snr_db, seed, sicd_path)

        img = np.asarray(rendered.image_complex, dtype=np.complex64)
        np.save(complex_path, img, allow_pickle=False)
        render_magnitude_png(img, png_path, db_range=config.db_range)
        mask = rasterize_mesh_mask(rendered.vertices_enu, rendered.faces, rendered.grid_meta)
        _save_mask_png(mask, mask_path)
        bbox = project_bbox_xywh(
            rendered.vertices_enu, rendered.grid_meta, pad_px=config.pad_px
        )

        mag = np.abs(img)
        peak_r_np, peak_c_np = np.unravel_index(int(np.argmax(mag)), mag.shape)
        peak_r, peak_c = int(peak_r_np), int(peak_c_np)
        peak_amp = float(mag[peak_r, peak_c])
        x0, y0, bw_px, bh_px = bbox
        peak_inside = bool(
            (x0 <= float(peak_c) <= x0 + bw_px) and (y0 <= float(peak_r) <= y0 + bh_px)
        )

        rec = DatasetSampleRecord(
            sample_id=sample_id,
            split=split,
            label=target.label,
            category_id=int(target.category_id),
            azimuth_deg=az_deg,
            depression_deg=dep_deg,
            pol=str(pol),
            snr_db=snr_db,
            freq_hz=rendered.freq_hz,
            bandwidth_hz=rendered.bandwidth_hz,
            sicd_path=str(sicd_path),
            png_path=str(png_path),
            complex_npy_path=str(complex_path),
            mask_path=str(mask_path),
            bbox_xywh=bbox,
            peak_inside_bbox=peak_inside,
            peak_rc=(peak_r, peak_c),
            image_shape=(int(img.shape[0]), int(img.shape[1])),
            pixel_spacing_m=(rendered.row_ss_m, rendered.col_ss_m),
            mask_area_px=int(np.sum(mask > 0)),
            algorithm=rendered.algorithm,
            peak_amp=peak_amp,
            seed=seed,
        )
        with manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec.to_dict()) + "\n")
            fh.flush()
        existing[sample_id] = rec
        records.append(rec)

    if not manifest_path.exists():
        manifest_path.write_text("", encoding="utf-8")
    return records


__all__ = [
    "CollectionMode",
    "DatasetSampleRecord",
    "DatasetSplit",
    "DatasetSweepConfig",
    "DatasetTargetSpec",
    "ImagingAlgorithm",
    "RenderedSample",
    "SampleRenderer",
    "assign_split",
    "generate_atr_dataset",
    "load_sweep_config",
    "render_magnitude_png",
]
