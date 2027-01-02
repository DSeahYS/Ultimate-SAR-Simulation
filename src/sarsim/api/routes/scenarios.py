from __future__ import annotations

from typing import Any

import numpy as np
import yaml
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from sarsim.api.store import (
    SCENARIOS_DIR,
    build_composite_scene_mesh,
    list_scenario_presets,
    resolve_scene_file,
    validate_raw_scenario,
)
from sarsim.scene.loader import load_scene_mesh

router = APIRouter()


@router.get("/api/scenarios")
def list_scenarios() -> dict[str, Any]:
    return {"scenarios": list_scenario_presets()}


@router.get("/api/scenarios/{preset_id}/scene-mesh")
def get_scenario_scene_mesh(
    preset_id: str,
    max_faces: int = Query(default=60_000, ge=1, le=200_000),
) -> dict[str, Any]:
    try:
        return build_composite_scene_mesh(preset_id, max_faces=max_faces)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to build scene mesh: {exc}") from exc


@router.get("/api/scenes/{name}")
def get_scene(name: str) -> dict[str, Any]:
    scene_path = resolve_scene_file(name)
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


@router.post("/api/scenarios/validate")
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
                        "errors": [{"field": "scenario", "message": f"YAML parse error: {exc}"}],
                    },
                )
            check_paths = bool(body_json.get("check_paths", False))
        elif isinstance(body_json, dict) and "scenario" in body_json:
            raw_payload = body_json["scenario"]
            check_paths = bool(body_json.get("check_paths", False))
        elif isinstance(body_json, dict) and "check_paths" in body_json:
            check_paths = bool(body_json["check_paths"])
            raw_payload = {k: v for k, v in body_json.items() if k != "check_paths"}
        else:
            raw_payload = body_json

    spec, errors = validate_raw_scenario(
        raw_payload, base_dir=SCENARIOS_DIR, check_paths=check_paths
    )
    if spec is None or errors:
        return JSONResponse(status_code=422, content={"valid": False, "errors": errors})

    normalized = spec.model_dump(mode="json")
    return JSONResponse(status_code=200, content={"valid": True, "scenario": normalized})
