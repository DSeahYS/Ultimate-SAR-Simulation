from __future__ import annotations

import json
import math
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from fastapi import HTTPException
from pydantic import ValidationError

from sarsim.schema.scenario import ScenarioSpec, ScenarioValidationError, load_scenario
from sarsim.trajectory.airborne import AirborneSplineTrajectoryProvider
from sarsim.trajectory.spaceborne import SpaceborneTrajectoryProvider

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "fixtures"
SCENARIOS_DIR = FIXTURES_DIR / "scenarios"
BENCHMARKS_DIR = FIXTURES_DIR / "benchmarks"
SCENES_DIR = FIXTURES_DIR / "scenes"
DEFAULT_RUNS_DIR = Path.home() / "sarsim-runs" / "api"

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SCENE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def runs_root() -> Path:
    override = os.environ.get("SARSIM_API_RUNS_DIR")
    return Path(override) if override else DEFAULT_RUNS_DIR


def validate_run_id(run_id: str) -> Path:
    if not _RUN_ID_RE.fullmatch(run_id) or ".." in run_id:
        raise HTTPException(status_code=400, detail=f"Invalid run_id: {run_id!r}")
    root = runs_root().resolve()
    candidate = (root / run_id).resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(status_code=400, detail=f"Invalid run_id path: {run_id!r}")
    return candidate


def resolve_scene_file(name: str) -> Path:
    if (
        not name
        or "/" in name
        or "\\" in name
        or ".." in name
        or "\x00" in name
        or name.startswith(".")
        or not _SCENE_NAME_RE.fullmatch(name)
    ):
        raise HTTPException(status_code=400, detail=f"Invalid scene name: {name!r}")

    search_dirs = (BENCHMARKS_DIR.resolve(), SCENES_DIR.resolve())
    candidates: list[str] = [name]
    if "." not in name:
        candidates.extend([f"{name}.obj", f"{name}.ply", f"{name}.glb", f"{name}.gltf"])

    for directory in search_dirs:
        if not directory.exists():
            continue
        for fname in candidates:
            target = (directory / fname).resolve()
            if not target.is_relative_to(directory):
                raise HTTPException(status_code=400, detail=f"Path traversal rejected: {name!r}")
            if target.is_file():
                return target
    raise HTTPException(status_code=404, detail=f"Scene not found: {name!r}")


def load_preset_scenario(preset_id: str) -> Any:
    if not _SCENE_NAME_RE.fullmatch(preset_id) or ".." in preset_id:
        raise HTTPException(status_code=400, detail=f"Invalid preset: {preset_id!r}")
    preset_path = (SCENARIOS_DIR / f"{preset_id}.yaml").resolve()
    if not preset_path.is_relative_to(SCENARIOS_DIR.resolve()) or not preset_path.is_file():
        raise HTTPException(status_code=404, detail=f"Preset not found: {preset_id!r}")
    return yaml.safe_load(preset_path.read_text(encoding="utf-8"))


def resolve_raw_scenario_paths(raw: Any, base_dir: Path) -> Any:
    if not isinstance(raw, dict):
        return raw
    copied = dict(raw)
    scene = copied.get("scene")
    if isinstance(scene, dict):
        scene_copy = dict(scene)
        assets = scene_copy.get("assets")
        if isinstance(assets, list):
            resolved_assets: list[Any] = []
            for asset in assets:
                if isinstance(asset, dict) and isinstance(asset.get("path"), str):
                    p = Path(asset["path"])
                    resolved = p if p.is_absolute() else (base_dir / p).resolve()
                    a_copy = dict(asset)
                    a_copy["path"] = str(resolved)
                    resolved_assets.append(a_copy)
                else:
                    resolved_assets.append(asset)
            scene_copy["assets"] = resolved_assets
        dem = scene_copy.get("dem_path")
        if isinstance(dem, str):
            p_dem = Path(dem)
            scene_copy["dem_path"] = str(
                p_dem if p_dem.is_absolute() else (base_dir / p_dem).resolve()
            )
        copied["scene"] = scene_copy
    return copied


def validate_raw_scenario(
    raw: Any,
    *,
    base_dir: Path = SCENARIOS_DIR,
    check_paths: bool = False,
) -> tuple[ScenarioSpec | None, list[dict[str, str]]]:
    errors: list[dict[str, str]] = []
    if not isinstance(raw, dict):
        return None, [{"field": "scenario", "message": "scenario payload must be a mapping"}]

    candidate = resolve_raw_scenario_paths(raw, base_dir)
    try:
        spec = ScenarioSpec.model_validate(candidate)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err["loc"]) or "scenario"
            errors.append({"field": loc, "message": err["msg"]})
        return None, errors

    if check_paths:
        for idx, asset in enumerate(spec.scene.assets):
            resolved = asset.path if asset.path.is_absolute() else (base_dir / asset.path).resolve()
            if not resolved.exists():
                errors.append(
                    {"field": f"scene.assets.{idx}.path", "message": f"file not found: {resolved}"}
                )
        if spec.scene.dem_path is not None:
            resolved_dem = (
                spec.scene.dem_path
                if spec.scene.dem_path.is_absolute()
                else (base_dir / spec.scene.dem_path).resolve()
            )
            if not resolved_dem.exists():
                errors.append(
                    {"field": "scene.dem_path", "message": f"file not found: {resolved_dem}"}
                )
        if errors:
            return None, errors
    return spec, []


def compute_trajectory_preview_enu(spec: ScenarioSpec) -> dict[str, Any]:
    """Compute compact local ENU flight spline points and look vectors for Three.js."""
    try:
        if spec.trajectory.type in {"spaceborne_tle", "spaceborne_kepler"}:
            table = SpaceborneTrajectoryProvider().sample(spec)
        else:
            table = AirborneSplineTrajectoryProvider().sample(spec)
    except Exception:
        return {"points_enu": [], "look_vectors_enu": [], "squint_deg": 0.0, "slant_range_m": 0.0}

    from sarsim.trajectory._frames import ecef_to_enu, ecef_to_geodetic

    aim = table.aim_point_ecef if table.aim_point_ecef.ndim == 1 else table.aim_point_ecef[0]
    lat, lon, alt = ecef_to_geodetic(aim[None, :])
    origin_llh = (float(lat[0]), float(lon[0]), float(alt[0]))
    arp_enu = ecef_to_enu(table.arp_pos_ecef, origin_llh[0], origin_llh[1], origin_llh[2])
    vel_enu = ecef_to_enu(
        aim[None, :] + table.arp_vel_ecef, origin_llh[0], origin_llh[1], origin_llh[2]
    )

    mid = arp_enu.shape[0] // 2
    los_mid = -arp_enu[mid]
    slant_range_m = float(np.linalg.norm(los_mid))
    v_mid = vel_enu[mid]
    v_norm = float(np.linalg.norm(v_mid))
    if slant_range_m > 0.0 and v_norm > 0.0:
        cos_theta = float(np.clip(np.dot(v_mid / v_norm, los_mid / slant_range_m), -1.0, 1.0))
        squint_deg = float(90.0 - math.degrees(math.acos(cos_theta)))
    else:
        squint_deg = 0.0

    scale = 4.5 / slant_range_m if slant_range_m > 0.0 else 1.0
    n_pts = arp_enu.shape[0]
    idxs = np.linspace(0, n_pts - 1, min(n_pts, 25), dtype=int)
    scaled_pts = (arp_enu[idxs] * scale).tolist()
    look_idxs = [0, n_pts // 2, n_pts - 1]
    looks = [
        {"from": (arp_enu[i] * scale).tolist(), "to": [0.0, 0.0, 0.0]}
        for i in look_idxs
        if 0 <= i < n_pts
    ]
    return {
        "points_enu": scaled_pts,
        "look_vectors_enu": looks,
        "squint_deg": round(squint_deg, 2),
        "slant_range_m": round(slant_range_m, 2),
    }


def list_scenario_presets() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not SCENARIOS_DIR.exists():
        return items
    for ypath in sorted(SCENARIOS_DIR.glob("*.yaml")):
        try:
            spec = load_scenario(ypath, check_paths=False)
        except ScenarioValidationError:
            continue
        raw_text = ypath.read_text(encoding="utf-8")
        raw_dict = yaml.safe_load(raw_text)
        asset_name = (
            Path(spec.scene.assets[0].path).name if spec.scene.assets else "flat_ground.obj"
        )
        preview = compute_trajectory_preview_enu(spec)
        items.append(
            {
                "id": ypath.stem,
                "name": spec.name,
                "filename": ypath.name,
                "trajectory_type": spec.trajectory.type,
                "mode": spec.processing.mode,
                "algorithm": spec.processing.algorithm,
                "center_freq_ghz": round(spec.waveform.center_freq_hz / 1.0e9, 4),
                "bandwidth_mhz": round(spec.waveform.bandwidth_hz / 1.0e6, 3),
                "prf_hz": float(spec.waveform.prf_hz),
                "pulse_count": int(spec.trajectory.pulse_count),
                "grid_size": list(spec.processing.grid_size),
                "pixel_spacing_m": list(spec.processing.pixel_spacing_m),
                "primary_asset": asset_name,
                "squint_deg": preview["squint_deg"],
                "slant_range_m": preview["slant_range_m"],
                "trajectory_preview": preview,
                "spec": raw_dict,
            }
        )
    return items


def init_run_dir(spec: ScenarioSpec, options: dict[str, Any]) -> tuple[str, Path]:
    run_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = runs_root().resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    scenario_dump = spec.model_dump(mode="json")
    (run_dir / "scenario.json").write_text(json.dumps(scenario_dump, indent=2), encoding="utf-8")
    if options:
        (run_dir / "run_options.json").write_text(json.dumps(options, indent=2), encoding="utf-8")

    initial_status: dict[str, Any] = {
        "run_id": run_id,
        "state": "queued",
        "started_at": datetime.now(UTC).isoformat(),
        "updated_at": datetime.now(UTC).isoformat(),
        "elapsed_s": 0.0,
        "stage_timings_s": {},
        "bounce_counts": {},
        "error": None,
    }
    (run_dir / "status.json").write_text(json.dumps(initial_status, indent=2), encoding="utf-8")
    return run_id, run_dir


def load_run_state(run_id: str, run_dir: Path) -> dict[str, Any]:
    status_path = run_dir / "status.json"
    metrics_path = run_dir / "metrics.json"
    status: dict[str, Any] = (
        json.loads(status_path.read_text(encoding="utf-8"))
        if status_path.is_file()
        else {"run_id": run_id, "state": "queued", "elapsed_s": 0.0, "error": None}
    )
    metrics: dict[str, Any] | None = None
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    elapsed_s = float(status.get("elapsed_s", 0.0))
    if status.get("state") in {"queued", "trace", "rf", "imaging"} and status.get("started_at"):
        try:
            started = datetime.fromisoformat(str(status["started_at"]))
            elapsed_s = max(0.0, (datetime.now(UTC) - started).total_seconds())
        except ValueError:
            pass

    bounce_counts = status.get("bounce_counts") or (
        metrics.get("trace", {}).get("bounce_counts", {}) if metrics else {}
    )
    return {
        "run_id": run_id,
        "state": status.get("state", "queued"),
        "elapsed_s": round(elapsed_s, 3),
        "stage_timings_s": status.get("stage_timings_s", {}),
        "bounce_counts": bounce_counts,
        "metrics": metrics,
        "error": status.get("error"),
        "has_sicd_preview": (run_dir / "image.sicd").is_file(),
        "has_bounce_layers": (run_dir / "bounces.npz").is_file(),
    }


def load_run_polarization(run_dir: Path) -> str:
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file():
        try:
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            return str(m.get("polarization", "HH"))
        except Exception:
            pass
    return "HH"
