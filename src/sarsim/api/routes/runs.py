from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response

from sarsim.api.preview import (
    compute_bounce_layers,
    compute_sicd_inspection_grid,
    render_sicd_preview_with_meta,
)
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
_IN_PROGRESS_STATES = frozenset({"queued", "trace", "rf", "imaging"})


def _ensure_sicd_ready(run_dir: Path, detail: str) -> None:
    status_path = run_dir / "status.json"
    if status_path.is_file():
        try:
            state = json.loads(status_path.read_text(encoding="utf-8")).get("state")
        except (OSError, json.JSONDecodeError):
            state = "queued"
        if state in _IN_PROGRESS_STATES:
            raise HTTPException(status_code=404, detail=detail)
    if not (run_dir / "image.sicd").is_file():
        raise HTTPException(status_code=404, detail=detail)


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
    stderr_log = run_dir / "runner_stderr.log"
    with stderr_log.open("wb") as stderr_fh:
        subprocess.Popen(
            [sys.executable, "-m", "sarsim.api._runner", "--run-dir", str(run_dir)],
            env=child_env,
            cwd=str(REPO_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=stderr_fh,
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
    _ensure_sicd_ready(run_dir, "SICD preview not ready")
    try:
        png_bytes, stats = render_sicd_preview_with_meta(
            run_dir, colormap=colormap, size=size, db_range=db_range
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "Cache-Control": "public, max-age=3600",
            "X-Min-Db": str(stats["min_db"]),
            "X-Max-Db": str(stats["max_db"]),
            "X-Peak-Dbsm": "" if stats["peak_dbsm"] is None else str(stats["peak_dbsm"]),
            "X-Shape": f"{stats['shape'][0]}x{stats['shape'][1]}",
            "X-Preview-Mode": str(stats["mode"]),
        },
    )


@router.get("/api/runs/{run_id}/sicd-grid")
def get_sicd_grid(
    run_id: str,
    max_dim: int = Query(default=256, ge=16, le=512),
) -> dict[str, Any]:
    run_dir = validate_run_id(run_id)
    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id!r}")
    _ensure_sicd_ready(run_dir, "SICD grid not ready")
    return compute_sicd_inspection_grid(run_dir, max_dim=max_dim)


@router.get("/api/runs/{run_id}/bounce-layers")
def get_bounce_layers(run_id: str) -> dict[str, Any]:
    run_dir = validate_run_id(run_id)
    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id!r}")
    if not (run_dir / "bounces.npz").is_file():
        raise HTTPException(status_code=404, detail="Bounce data not ready")
    return compute_bounce_layers(run_dir, polarization=load_run_polarization(run_dir))
