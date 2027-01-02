from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

Polarization = Literal["HH", "HV", "VH", "VV"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class KeplerianElements(_StrictModel):
    semi_major_axis_m: float = Field(gt=0)
    eccentricity: float = Field(ge=0, lt=1)
    inclination_deg: float = Field(ge=0, le=180)
    raan_deg: float = Field(ge=0, lt=360)
    arg_perigee_deg: float = Field(ge=0, lt=360)
    mean_anomaly_deg: float = Field(ge=0, lt=360)


class Waypoint(_StrictModel):
    time_s: float
    position_ecef_m: tuple[float, float, float]
    velocity_ecef_mps: tuple[float, float, float] | None = None


class TrajectorySpec(_StrictModel):
    type: Literal["spaceborne_tle", "spaceborne_kepler", "airborne_spline"]
    epoch: datetime
    tle_lines: tuple[str, str] | None = None
    kepler: KeplerianElements | None = None
    waypoints: list[Waypoint] | None = None
    pulse_count: int = Field(gt=0)
    prf_hz: float = Field(gt=0)
    look_side: Literal["left", "right"] | None = None
    off_nadir_deg: float | None = Field(default=None, ge=0.0, lt=89.0)
    aim_point_ecef: tuple[float, float, float] | None = None

    @model_validator(mode="after")
    def _check_mode_fields(self) -> TrajectorySpec:
        if self.type == "spaceborne_tle" and self.tle_lines is None:
            raise ValueError("tle_lines is required when type is 'spaceborne_tle'")
        if self.type == "spaceborne_tle" and self.tle_lines is not None:
            line1, line2 = self.tle_lines
            if not line1.strip() or not line2.strip():
                raise ValueError("tle_lines entries must be non-empty")
        if self.type == "spaceborne_kepler" and self.kepler is None:
            raise ValueError("kepler is required when type is 'spaceborne_kepler'")
        if self.type == "airborne_spline":
            if self.waypoints is None or len(self.waypoints) < 2:
                raise ValueError("at least 2 waypoints are required when type is 'airborne_spline'")
            for prev, curr in zip(self.waypoints, self.waypoints[1:], strict=False):
                if curr.time_s <= prev.time_s:
                    raise ValueError("waypoint time_s values must be strictly increasing")
        return self


class WaveformSpec(_StrictModel):
    type: Literal["lfm", "fmcw", "sfcw", "pmcw"]
    center_freq_hz: float = Field(gt=0)
    bandwidth_hz: float = Field(gt=0)
    pulse_duration_s: float = Field(gt=0)
    prf_hz: float = Field(gt=0)
    sample_rate_hz: float = Field(gt=0)
    tx_power_w: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _check_waveform_bounds(self) -> WaveformSpec:
        if self.bandwidth_hz >= 2.0 * self.center_freq_hz:
            raise ValueError("bandwidth_hz must be less than 2 * center_freq_hz")
        if self.pulse_duration_s * self.prf_hz > 1.0:
            raise ValueError("pulse_duration_s * prf_hz must be <= 1.0")
        return self


class AntennaSpec(_StrictModel):
    gain_db: float
    beamwidth_az_deg: float = Field(gt=0)
    beamwidth_el_deg: float = Field(gt=0)
    polarizations: list[Polarization] = Field(min_length=1)


class PhaseNoiseSpec(_StrictModel):
    enabled: bool = False
    dbc_hz_1khz: float = -90.0
    corner_hz: float = Field(default=1e4, gt=0)


class RfiToneSpec(_StrictModel):
    freq_hz: float = Field(gt=0)
    power_dbw: float
    bandwidth_hz: float = Field(default=0.0, ge=0)


class RFSpec(_StrictModel):
    noise_figure_db: float = Field(ge=0)
    temp_k: float = Field(gt=0)
    phase_noise: PhaseNoiseSpec = Field(default_factory=PhaseNoiseSpec)
    rfi_tones: list[RfiToneSpec] = Field(default_factory=list)


class TransformSpec(_StrictModel):
    translation_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: float | tuple[float, float, float] = 1.0

    @field_validator("scale")
    @classmethod
    def _positive_scale(
        cls,
        value: float | tuple[float, float, float],
    ) -> float | tuple[float, float, float]:
        if isinstance(value, tuple):
            if any(v <= 0.0 for v in value):
                raise ValueError("scale entries must be positive")
        elif value <= 0.0:
            raise ValueError("scale must be positive")
        return value


class SceneAsset(_StrictModel):
    path: Path
    material_id: str = Field(min_length=1)
    transform: TransformSpec = Field(default_factory=TransformSpec)


class SceneSpec(_StrictModel):
    assets: list[SceneAsset] = Field(default_factory=list)
    dem_path: Path | None = None
    materials: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ProcessingSpec(_StrictModel):
    mode: Literal["spotlight", "sliding_spotlight", "stripmap", "burst"]
    algorithm: Literal["bp", "factorized_bp", "pfa"]
    grid_size: tuple[int, int]
    pixel_spacing_m: tuple[float, float]

    @field_validator("grid_size")
    @classmethod
    def _positive_grid(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError("grid_size entries must be positive")
        return value

    @field_validator("pixel_spacing_m")
    @classmethod
    def _positive_spacing(cls, value: tuple[float, float]) -> tuple[float, float]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError("pixel_spacing_m entries must be positive")
        return value


class ScenarioSpec(_StrictModel):
    name: str = Field(min_length=1)
    trajectory: TrajectorySpec
    waveform: WaveformSpec
    antenna: AntennaSpec
    rf: RFSpec
    scene: SceneSpec
    processing: ProcessingSpec

    @model_validator(mode="after")
    def _check_prf_consistency(self) -> ScenarioSpec:
        traj_prf = self.trajectory.prf_hz
        wf_prf = self.waveform.prf_hz
        tol = 1e-6 * max(traj_prf, wf_prf, 1.0)
        if abs(traj_prf - wf_prf) > tol:
            raise ValueError(
                f"trajectory.prf_hz ({traj_prf}) must match waveform.prf_hz ({wf_prf})"
            )
        return self


class ScenarioValidationError(ValueError):
    def __init__(self, errors: list[tuple[str, str]]) -> None:
        self.errors = errors
        lines = [f"{field}: {msg}" for field, msg in errors]
        super().__init__("; ".join(lines))


def _resolve_path(raw: Path, base_dir: Path) -> Path:
    return raw if raw.is_absolute() else (base_dir / raw).resolve()


def _check_raw_scene_paths(raw: Any, base_dir: Path) -> list[tuple[str, str]]:
    if not isinstance(raw, dict):
        return []
    scene = raw.get("scene")
    if not isinstance(scene, dict):
        return []
    missing: list[tuple[str, str]] = []
    assets = scene.get("assets")
    if isinstance(assets, list):
        for idx, asset in enumerate(assets):
            if isinstance(asset, dict) and isinstance(asset.get("path"), str):
                candidate = _resolve_path(Path(asset["path"]), base_dir)
                if not candidate.exists():
                    missing.append((f"scene.assets.{idx}.path", f"file not found: {candidate}"))
    dem_path = scene.get("dem_path")
    if isinstance(dem_path, str):
        candidate = _resolve_path(Path(dem_path), base_dir)
        if not candidate.exists():
            missing.append(("scene.dem_path", f"file not found: {candidate}"))
    return missing


def load_scenario(path: Path, check_paths: bool = True) -> ScenarioSpec:
    scenario_path = Path(path)
    if not scenario_path.exists():
        raise ScenarioValidationError([("scenario", f"file not found: {scenario_path}")])

    text = scenario_path.read_text(encoding="utf-8")
    suffix = scenario_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        raw = yaml.safe_load(text)
    elif suffix == ".json":
        raw = json.loads(text)
    else:
        raise ScenarioValidationError(
            [("scenario", f"unsupported extension '{suffix}'; expected .yaml, .yml, or .json")]
        )

    base_dir = scenario_path.resolve().parent
    errors: list[tuple[str, str]] = []
    spec: ScenarioSpec | None = None
    try:
        spec = ScenarioSpec.model_validate(raw)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err["loc"]) or "scenario"
            errors.append((loc, err["msg"]))
        if check_paths:
            errors.extend(_check_raw_scene_paths(raw, base_dir))
        raise ScenarioValidationError(errors) from exc

    if check_paths:
        for idx, asset in enumerate(spec.scene.assets):
            resolved = _resolve_path(asset.path, base_dir)
            if not resolved.exists():
                errors.append((f"scene.assets.{idx}.path", f"file not found: {resolved}"))
        if spec.scene.dem_path is not None:
            resolved_dem = _resolve_path(spec.scene.dem_path, base_dir)
            if not resolved_dem.exists():
                errors.append(("scene.dem_path", f"file not found: {resolved_dem}"))
        if errors:
            raise ScenarioValidationError(errors)

    resolved_assets = [
        asset.model_copy(update={"path": _resolve_path(asset.path, base_dir)})
        for asset in spec.scene.assets
    ]
    resolved_dem_path = (
        _resolve_path(spec.scene.dem_path, base_dir) if spec.scene.dem_path is not None else None
    )
    return spec.model_copy(
        update={
            "scene": spec.scene.model_copy(
                update={"assets": resolved_assets, "dem_path": resolved_dem_path}
            )
        }
    )
