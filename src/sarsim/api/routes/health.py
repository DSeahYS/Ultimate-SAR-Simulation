from __future__ import annotations

import platform
import sys
import threading
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Query

from sarsim.commands.doctor import (
    OPTIONAL_BACKENDS,
    _probe_drjit_cuda,
    _probe_fastsar_cuda,
    _probe_gpu,
    _probe_jax_cuda,
    _probe_module,
    _probe_optix,
)
from sarsim.insar.isce3_bridge import probe_isce3

router = APIRouter()
_HEALTH_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _collect_health_payload() -> dict[str, Any]:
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


def _health_payload_cached() -> dict[str, Any]:
    return _collect_health_payload()


@router.get("/api/health")
def get_health(refresh: bool = Query(default=False)) -> dict[str, Any]:
    with _HEALTH_LOCK:
        if refresh:
            _collect_health_payload.cache_clear()
        return _health_payload_cached()
