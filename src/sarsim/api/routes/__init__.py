"""FastAPI route modules for the sarsim web API."""

from sarsim.api.routes.health import router as health_router
from sarsim.api.routes.runs import router as runs_router
from sarsim.api.routes.scenarios import router as scenarios_router

__all__ = ["health_router", "runs_router", "scenarios_router"]
