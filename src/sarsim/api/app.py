"""FastAPI server exposing sarsim health, presets, scenes, runs, and previews."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from sarsim.api.preview import compute_bounce_layers, render_sicd_preview_png
from sarsim.api.routes import health_router, runs_router, scenarios_router
from sarsim.api.store import SCENARIOS_DIR

_ALLOWED_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def create_app() -> FastAPI:
    app = FastAPI(title="Ultimate SAR Simulator API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ALLOWED_CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Min-Db", "X-Max-Db", "X-Peak-Dbsm", "X-Shape", "X-Preview-Mode"],
    )
    app.include_router(health_router)
    app.include_router(scenarios_router)
    app.include_router(runs_router)
    return app


app = create_app()

__all__ = [
    "SCENARIOS_DIR",
    "app",
    "compute_bounce_layers",
    "create_app",
    "render_sicd_preview_png",
]
