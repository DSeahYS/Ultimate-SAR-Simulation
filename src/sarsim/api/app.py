"""FastAPI server exposing sarsim health, presets, scenes, runs, and previews."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import uuid
from collections import OrderedDict
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image
from pydantic import ValidationError

from sarsim.cli import (
    OPTIONAL_BACKENDS,
    _probe_drjit_cuda,
    _probe_fastsar_cuda,
    _probe_gpu,
    _probe_jax_cuda,
    _probe_module,
    _probe_optix,
)
from sarsim.insar.isce3_bridge import probe_isce3
from sarsim.io.sicd_bus import read_sicd
from sarsim.scene.loader import load_scene_mesh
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
_ALLOWED_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
_PREVIEW_CACHE_MAX = 16
_PREVIEW_CACHE: OrderedDict[tuple[str, str, int, float], bytes] = OrderedDict()


@lru_cache(maxsize=4)
def _build_lut(colormap: str) -> np.ndarray:
    if colormap == "gray":
        ramp = np.arange(256, dtype=np.uint8)
        return np.stack([ramp, ramp, ramp], axis=1)
    if colormap == "inferno":
        import matplotlib

        cmap = matplotlib.colormaps["inferno"]
        rgba = cmap(np.linspace(0.0, 1.0, 256))
        rgb = np.clip(np.round(rgba[:, :3] * 255.0), 0, 255).astype(np.uint8)
        return np.asarray(rgb, dtype=np.uint8)
    raise ValueError(f"Unsupported colormap {colormap!r}; expected 'inferno' or 'gray'")


def _runs_root() -> Path:
    override = os.environ.get("SARSIM_API_RUNS_DIR")
    return Path(override) if override else DEFAULT_RUNS_DIR


def _validate_run_id(run_id: str) -> Path:
    if not _RUN_ID_RE.fullmatch(run_id) or ".." in run_id:
        raise HTTPException(status_code=400, detail=f"Invalid run_id: {run_id!r}")
    root = _runs_root().resolve()
    candidate = (root / run_id).resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(status_code=400, detail=f"Invalid run_id path: {run_id!r}")
    return candidate


def _resolve_scene_file(name: str) -> Path:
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


def _resolve_raw_scenario_paths(raw: Any, base_dir: Path) -> Any:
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


def _validate_raw_scenario(
    raw: Any,
    *,
    base_dir: Path = SCENARIOS_DIR,
    check_paths: bool = False,
) -> tuple[ScenarioSpec | None, list[dict[str, str]]]:
    errors: list[dict[str, str]] = []
    if not isinstance(raw, dict):
        return None, [{"field": "scenario", "message": "scenario payload must be a mapping"}]

    candidate = _resolve_raw_scenario_paths(raw, base_dir)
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


def _compute_trajectory_preview_enu(spec: ScenarioSpec) -> dict[str, Any]:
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

    # Normalize the displayed orbit arc into a ~4.5 m radius around the local target mesh
    # while keeping exact azimuth/elevation/squint angles so Three.js camera stays balanced.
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


def _health_payload_cached() -> dict[str, Any]:
    return _collect_health_payload()


@lru_cache(maxsize=1)
def _collect_health_payload() -> dict[str, Any]:
    import platform

    backends = {pkg: _probe_module(pkg) for pkg in ("sarkit", "sarpy", *OPTIONAL_BACKENDS)}
    backends["drjit_cuda"] = _probe_drjit_cuda()
    backends["optix"] = _probe_optix()
    backends["fastsar_cuda"] = _probe_fastsar_cuda()
    backends["jax_cuda"] = _probe_jax_cuda()
    isce3_info = probe_isce3()
    if isce3_info.get("available"):
        backends["isce3"] = str(isce3_info.get("version"))
    return {
        "status": "ok",
        "python": platform.python_version(),
        "executable": sys.executable,
        "gpu": _probe_gpu(),
        "backends": backends,
        "isce3_env": isce3_info,
    }


def render_sicd_preview_png(
    run_dir: Path,
    *,
    colormap: str = "inferno",
    size: int = 1024,
    db_range: float = 45.0,
) -> bytes:
    """Render and cache a uint8 dB PNG preview of ``run_dir / 'image.sicd'``."""
    sicd_path = run_dir / "image.sicd"
    if not sicd_path.is_file():
        raise FileNotFoundError(f"SICD image not found in {run_dir}")

    cmap_key = colormap.lower()
    if cmap_key not in {"inferno", "gray"}:
        raise ValueError(f"Unsupported colormap {colormap!r}")
    clamped_size = 0 if size == 0 else max(64, min(int(size), 1024))
    clamped_db = max(10.0, min(float(db_range), 100.0))

    cache_key = (str(run_dir.resolve()), cmap_key, clamped_size, round(clamped_db, 1))
    cached_mem = _PREVIEW_CACHE.get(cache_key)
    if cached_mem is not None:
        _PREVIEW_CACHE.move_to_end(cache_key)
        return cached_mem

    disk_name = f"preview_{cmap_key}_{clamped_size}_{int(round(clamped_db))}.png"
    disk_path = run_dir / disk_name
    if disk_path.is_file() and disk_path.stat().st_mtime >= sicd_path.stat().st_mtime:
        data = disk_path.read_bytes()
        _PREVIEW_CACHE[cache_key] = data
        if len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX:
            _PREVIEW_CACHE.popitem(last=False)
        return data

    img_complex, _ = read_sicd(sicd_path)
    mag = np.abs(img_complex)
    peak = float(np.max(mag)) if mag.size > 0 else 0.0
    if peak <= 0.0:
        idx_u8 = np.zeros(mag.shape, dtype=np.uint8)
    else:
        db = 20.0 * np.log10(np.maximum(mag, peak * 1.0e-6) / peak)
        norm = np.clip((db + clamped_db) / clamped_db, 0.0, 1.0)
        idx_u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)

    lut = _build_lut(cmap_key)
    rgb = lut[idx_u8]
    pil_img = Image.fromarray(rgb, mode="RGB")
    if clamped_size > 0 and (pil_img.width != clamped_size or pil_img.height != clamped_size):
        pil_img = pil_img.resize((clamped_size, clamped_size), resample=Image.Resampling.NEAREST)

    import io

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=1)
    png_bytes = buf.getvalue()

    try:
        tmp_png = disk_path.with_suffix(".png.tmp")
        tmp_png.write_bytes(png_bytes)
        os.replace(tmp_png, disk_path)
    except OSError:
        pass

    _PREVIEW_CACHE[cache_key] = png_bytes
    if len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX:
        _PREVIEW_CACHE.popitem(last=False)
    return png_bytes


def compute_bounce_layers(
    run_dir: Path,
    *,
    polarization: str = "HH",
    num_bins: int = 128,
) -> dict[str, Any]:
    """Compute and cache isolated bounce-order 1, 2, 3 range profiles from ``bounces.npz``."""
    bounces_path = run_dir / "bounces.npz"
    if not bounces_path.is_file():
        raise FileNotFoundError(f"Bounce table not found in {run_dir}")

    cache_path = run_dir / "bounce_layers.json"
    if cache_path.is_file() and cache_path.stat().st_mtime >= bounces_path.stat().st_mtime:
        cached: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached

    npz = np.load(bounces_path)
    pulse_idx = np.asarray(npz["pulse_idx"], dtype=np.int64)
    bounce_order = np.asarray(npz["bounce_order"], dtype=np.int64)
    slant_range_m = np.asarray(npz["slant_range_m"], dtype=np.float64)
    jones = np.asarray(npz["jones"], dtype=np.complex128)

    pol_map = {"HH": (0, 0), "HV": (0, 1), "VH": (1, 0), "VV": (1, 1)}
    r_idx, c_idx = pol_map.get(polarization.upper(), (0, 0))
    amp = jones[:, r_idx, c_idx] if jones.ndim == 3 else np.zeros(pulse_idx.shape[0], dtype=complex)

    traj_path = run_dir / "trajectory.npz"
    if traj_path.is_file() and pulse_idx.size > 0:
        tnpz = np.load(traj_path)
        arp = np.asarray(tnpz["arp_pos_ecef"], dtype=np.float64)
        aim = np.asarray(tnpz["aim_point_ecef"], dtype=np.float64)
        if aim.ndim == 1:
            r_ref_pulse = np.linalg.norm(arp - aim[None, :], axis=1)
        else:
            r_ref_pulse = np.linalg.norm(arp - aim, axis=1)
        n_pulses = int(arp.shape[0])
        r_rel = slant_range_m - r_ref_pulse[np.clip(pulse_idx, 0, n_pulses - 1)]
    elif pulse_idx.size > 0:
        n_pulses = int(np.max(pulse_idx)) + 1
        r_rel = slant_range_m - float(np.median(slant_range_m))
    else:
        n_pulses = 1
        r_rel = np.zeros(0, dtype=np.float64)

    if r_rel.size > 0:
        r_min = float(np.min(r_rel)) - 0.15
        r_max = float(np.max(r_rel)) + 0.15
        if r_max - r_min < 0.5:
            mid = 0.5 * (r_min + r_max)
            r_min, r_max = mid - 0.5, mid + 0.5
    else:
        r_min, r_max = -1.0, 1.0

    edges = np.linspace(r_min, r_max, num_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    layers: dict[str, dict[str, Any]] = {}
    global_max_lin = 1.0e-12
    raw_lin: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}

    for order in (1, 2, 3):
        mask = bounce_order == order
        cnt = int(np.sum(mask))
        counts[order] = cnt
        if cnt == 0:
            profile_lin = np.zeros(num_bins, dtype=np.float64)
        else:
            p_ord = pulse_idx[mask]
            r_ord = r_rel[mask]
            a_ord = amp[mask]
            b_ord = np.clip(np.searchsorted(edges, r_ord, side="right") - 1, 0, num_bins - 1)
            # Coherent sum within each (pulse, range bin), then mean power across pulses.
            spec_re = np.zeros((n_pulses, num_bins), dtype=np.float64)
            spec_im = np.zeros((n_pulses, num_bins), dtype=np.float64)
            np.add.at(spec_re, (p_ord, b_ord), a_ord.real)
            np.add.at(spec_im, (p_ord, b_ord), a_ord.imag)
            power_pb = spec_re * spec_re + spec_im * spec_im
            profile_lin = np.mean(power_pb, axis=0)
        raw_lin[order] = profile_lin
        if profile_lin.size > 0:
            global_max_lin = max(global_max_lin, float(np.max(profile_lin)))

    for order in (1, 2, 3):
        prof_lin = raw_lin[order]
        peak_lin = float(np.max(prof_lin)) if prof_lin.size > 0 else 0.0
        peak_idx = int(np.argmax(prof_lin)) if prof_lin.size > 0 else 0
        peak_dbsm = float(10.0 * math.log10(max(peak_lin, 1.0e-12)))
        prof_dbsm = [float(10.0 * math.log10(max(v, 1.0e-12))) for v in prof_lin]
        layers[str(order)] = {
            "order": order,
            "event_count": counts[order],
            "peak_power_lin": round(peak_lin, 6),
            "peak_power_dbsm": round(peak_dbsm, 3),
            "peak_range_m": round(float(centers[peak_idx]), 4),
            "power_lin": [float(round(v, 8)) for v in prof_lin],
            "power_dbsm": [float(round(v, 3)) for v in prof_dbsm],
        }

    payload: dict[str, Any] = {
        "polarization": polarization.upper(),
        "num_pulses": n_pulses,
        "global_peak_dbsm": round(float(10.0 * math.log10(global_max_lin)), 3),
        "range_axis_m": [float(round(x, 4)) for x in centers],
        "layers": layers,
    }
    try:
        tmp = cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, cache_path)
    except OSError:
        pass
    return payload


def create_app() -> FastAPI:
    app = FastAPI(title="Ultimate SAR Simulator API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ALLOWED_CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def get_health(refresh: bool = Query(default=False)) -> dict[str, Any]:
        if refresh:
            _collect_health_payload.cache_clear()
        return _health_payload_cached()

    @app.get("/api/scenarios")
    def list_scenarios() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        if SCENARIOS_DIR.exists():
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
                preview = _compute_trajectory_preview_enu(spec)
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
        return {"scenarios": items}

    @app.get("/api/scenes/{name}")
    def get_scene(name: str) -> dict[str, Any]:
        scene_path = _resolve_scene_file(name)
        try:
            loaded = load_scene_mesh(scene_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to load scene: {exc}") from exc

        center = 0.5 * (loaded.bounds_min + loaded.bounds_max)
        extent = loaded.bounds_max - loaded.bounds_min
        radius = float(0.5 * np.linalg.norm(extent))
        return {
            "name": scene_path.name,
            "stem": scene_path.stem,
            "vertex_count": int(loaded.vertices.shape[0]),
            "face_count": int(loaded.faces.shape[0]),
            "vertices": np.round(loaded.vertices, 6).tolist(),
            "faces": loaded.faces.astype(int).tolist(),
            "normals": np.round(loaded.normals, 6).tolist(),
            "bounds_min": np.round(loaded.bounds_min, 6).tolist(),
            "bounds_max": np.round(loaded.bounds_max, 6).tolist(),
            "center": np.round(center, 6).tolist(),
            "radius": round(radius, 6),
        }

    @app.post("/api/scenarios/validate")
    async def validate_scenario_endpoint(request: Request) -> JSONResponse:
        content_type = request.headers.get("content-type", "").lower()
        check_paths = False
        raw_payload: Any
        if "yaml" in content_type or "text/plain" in content_type:
            body_text = (await request.body()).decode("utf-8", errors="replace")
            try:
                raw_payload = yaml.safe_load(body_text)
            except yaml.YAMLError as exc:
                return JSONResponse(
                    status_code=422,
                    content={
                        "valid": False,
                        "errors": [{"field": "scenario", "message": f"YAML parse error: {exc}"}],
                    },
                )
        else:
            try:
                body_json = await request.json()
            except Exception as exc:
                return JSONResponse(
                    status_code=422,
                    content={
                        "valid": False,
                        "errors": [{"field": "scenario", "message": f"JSON parse error: {exc}"}],
                    },
                )
            if isinstance(body_json, dict) and "yaml" in body_json:
                try:
                    raw_payload = yaml.safe_load(str(body_json["yaml"]))
                except yaml.YAMLError as exc:
                    return JSONResponse(
                        status_code=422,
                        content={
                            "valid": False,
                            "errors": [
                                {"field": "scenario", "message": f"YAML parse error: {exc}"}
                            ],
                        },
                    )
                check_paths = bool(body_json.get("check_paths", False))
            elif isinstance(body_json, dict) and "scenario" in body_json:
                raw_payload = body_json["scenario"]
                check_paths = bool(body_json.get("check_paths", False))
            else:
                raw_payload = body_json

        spec, errors = _validate_raw_scenario(
            raw_payload, base_dir=SCENARIOS_DIR, check_paths=check_paths
        )
        if spec is None or errors:
            return JSONResponse(status_code=422, content={"valid": False, "errors": errors})

        normalized = spec.model_dump(mode="json")
        return JSONResponse(
            status_code=200,
            content={"valid": True, "scenario": normalized},
        )

    @app.post("/api/runs", status_code=202)
    async def create_run(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")

        options: dict[str, Any] = {}
        if isinstance(body.get("options"), dict):
            options = dict(body["options"])

        if "scenario" in body and isinstance(body["scenario"], dict):
            raw_scenario = body["scenario"]
        elif "preset" in body and isinstance(body["preset"], str):
            preset_id = body["preset"]
            if not _SCENE_NAME_RE.fullmatch(preset_id) or ".." in preset_id:
                raise HTTPException(status_code=400, detail=f"Invalid preset: {preset_id!r}")
            preset_path = (SCENARIOS_DIR / f"{preset_id}.yaml").resolve()
            if not preset_path.is_relative_to(SCENARIOS_DIR.resolve()) or not preset_path.is_file():
                raise HTTPException(status_code=404, detail=f"Preset not found: {preset_id!r}")
            raw_scenario = yaml.safe_load(preset_path.read_text(encoding="utf-8"))
        else:
            raw_scenario = body

        spec, errors = _validate_raw_scenario(
            raw_scenario, base_dir=SCENARIOS_DIR, check_paths=True
        )
        if spec is None or errors:
            return JSONResponse(status_code=422, content={"valid": False, "errors": errors})

        run_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        run_dir = _runs_root().resolve() / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        scenario_dump = spec.model_dump(mode="json")
        (run_dir / "scenario.json").write_text(
            json.dumps(scenario_dump, indent=2), encoding="utf-8"
        )
        if options:
            (run_dir / "run_options.json").write_text(
                json.dumps(options, indent=2), encoding="utf-8"
            )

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

        child_env = os.environ.copy()
        child_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        subprocess.Popen(
            [sys.executable, "-m", "sarsim.api._runner", "--run-dir", str(run_dir)],
            env=child_env,
            cwd=str(REPO_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return JSONResponse(
            status_code=202,
            content={"run_id": run_id, "state": "queued", "run_dir": str(run_dir)},
        )

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run_dir = _validate_run_id(run_id)
        if not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id!r}")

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

    @app.get("/api/runs/{run_id}/sicd-preview")
    def get_sicd_preview(
        run_id: str,
        colormap: str = Query(default="inferno"),
        size: int = Query(default=1024),
        db_range: float = Query(default=45.0),
    ) -> Response:
        run_dir = _validate_run_id(run_id)
        if not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id!r}")
        if not (run_dir / "image.sicd").is_file():
            raise HTTPException(status_code=404, detail="SICD preview not ready")
        try:
            png_bytes = render_sicd_preview_png(
                run_dir, colormap=colormap, size=size, db_range=db_range
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/runs/{run_id}/bounce-layers")
    def get_bounce_layers(run_id: str) -> dict[str, Any]:
        run_dir = _validate_run_id(run_id)
        if not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id!r}")
        if not (run_dir / "bounces.npz").is_file():
            raise HTTPException(status_code=404, detail="Bounce data not ready")
        pol = "HH"
        metrics_path = run_dir / "metrics.json"
        if metrics_path.is_file():
            try:
                m = json.loads(metrics_path.read_text(encoding="utf-8"))
                pol = str(m.get("polarization", "HH"))
            except Exception:
                pass
        return compute_bounce_layers(run_dir, polarization=pol)

    return app


app = create_app()
__all__ = ["app", "compute_bounce_layers", "create_app", "render_sicd_preview_png"]
