from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response

from sarsim.api.preview import compute_bounce_layers, render_sicd_preview_png
from sarsim.api.store import (
    REPO_ROOT,
    SCENARIOS_DIR,
    init_run_dir,
    load_preset_scenario,
    load_run_polarization,
    load_run_state,
    validate_raw_scenario,
    validate_run_id,
)

router = APIRouter()


@router.post("/api/runs", status_code=202)
async def create_run(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")

    options: dict[str, Any] = dict(body["options"]) if isinstance(body.get("options"), dict) else {}

    if "scenario" in body and isinstance(body["scenario"], dict):
        raw_scenario = body["scenario"]
    elif "preset" in body and isinstance(body["preset"], str):
        raw_scenario = load_preset_scenario(body["preset"])
    else:
        raw_scenario = body

    spec, errors = validate_raw_scenario(raw_scenario, base_dir=SCENARIOS_DIR, check_paths=True)
    if spec is None or errors:
        return JSONResponse(status_code=422, content={"valid": False, "errors": errors})

    run_id, run_dir = init_run_dir(spec, options)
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


@router.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    run_dir = validate_run_id(run_id)
    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id!r}")
    return load_run_state(run_id, run_dir)


@router.get("/api/runs/{run_id}/sicd-preview")
def get_sicd_preview(
    run_id: str,
    colormap: str = Query(default="inferno"),
    size: int = Query(default=1024),
    db_range: float = Query(default=45.0),
) -> Response:
    run_dir = validate_run_id(run_id)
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


@router.get("/api/runs/{run_id}/bounce-layers")
def get_bounce_layers(run_id: str) -> dict[str, Any]:
    run_dir = validate_run_id(run_id)
    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id!r}")
    if not (run_dir / "bounces.npz").is_file():
        raise HTTPException(status_code=404, detail="Bounce data not ready")
    return compute_bounce_layers(run_dir, polarization=load_run_polarization(run_dir))
