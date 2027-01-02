from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
from typing import Any

OPTIONAL_BACKENDS = ("sionna.rt", "mitsuba", "drjit", "fastsar", "isce3")


def _probe_module(module_name: str) -> str:
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return "NOT_INSTALLED"
    return str(getattr(mod, "__version__", "INSTALLED"))


def _probe_gpu() -> str:
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi is None:
        return "NOT_FOUND"
    proc = subprocess.run(
        [nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return f"ERROR ({proc.stderr.strip() or proc.returncode})"
    return proc.stdout.strip() or "UNKNOWN"


def _probe_drjit_cuda() -> str:
    try:
        import drjit as dr
    except ImportError:
        return "NOT_INSTALLED"
    if dr.has_backend(dr.JitBackend.CUDA):
        return "AVAILABLE"
    return "UNAVAILABLE"


def _probe_optix() -> str:
    try:
        from sarsim.physics.optix_probe import has_functional_optix
    except ImportError:
        return "NOT_INSTALLED"
    ok, detail = has_functional_optix()
    return f"AVAILABLE ({detail})" if ok else f"UNAVAILABLE ({detail})"


def _probe_fastsar_cuda() -> str:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    try:
        import cupy
        import fastsar
    except ImportError as exc:
        return f"NOT_INSTALLED ({exc.name})"
    except Exception as exc:
        return f"UNAVAILABLE ({type(exc).__name__}: {exc})"
    try:
        count = int(cupy.cuda.runtime.getDeviceCount())
        if count < 1:
            return "UNAVAILABLE (no CUDA devices)"
        props = cupy.cuda.runtime.getDeviceProperties(0)
        raw_name = props["name"]
        name = (
            raw_name.decode("utf-8", errors="replace")
            if isinstance(raw_name, bytes)
            else str(raw_name)
        )
        fs_ver = str(getattr(fastsar, "__version__", "installed"))
        return f"AVAILABLE ({name}, CuPy {cupy.__version__}, FastSAR {fs_ver})"
    except Exception as exc:
        return f"UNAVAILABLE ({type(exc).__name__}: {exc})"


def _probe_isce3_env() -> str:
    try:
        from sarsim.insar.isce3_bridge import probe_isce3
    except ImportError:
        return "NOT_INSTALLED"
    info = probe_isce3()
    if info.get("available"):
        ver = info.get("version", "unknown")
        cuda_tag = "cuda" if info.get("cuda_usable") else "cpu"
        return f"AVAILABLE (isce3 {ver}, {cuda_tag}, {info.get('python_path')})"
    return f"UNAVAILABLE ({info.get('error', 'unknown error')})"


def _probe_jax_cuda() -> str:
    try:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
    except ImportError:
        return "NOT_INSTALLED"
    try:
        gpus = [str(d) for d in jax.devices() if d.platform == "gpu"]
        if gpus:
            return f"AVAILABLE ({', '.join(gpus)}, JAX {jax.__version__})"
        return f"UNAVAILABLE (CPU only, JAX {jax.__version__})"
    except Exception as exc:
        return f"UNAVAILABLE ({type(exc).__name__}: {exc})"


def cmd_doctor(_args: argparse.Namespace | None = None) -> int:
    print(f"python: {platform.python_version()} ({sys.executable})")
    print(f"gpu: {_probe_gpu()}")
    for pkg in ("sarkit", "sarpy"):
        print(f"{pkg}: {_probe_module(pkg)}")
    for opt in OPTIONAL_BACKENDS:
        print(f"{opt}: {_probe_module(opt)}")
    print(f"drjit_cuda: {_probe_drjit_cuda()}")
    print(f"optix: {_probe_optix()}")
    print(f"fastsar_cuda: {_probe_fastsar_cuda()}")
    print(f"isce3_env: {_probe_isce3_env()}")
    print(f"jax_cuda: {_probe_jax_cuda()}")
    return 0


def register_doctor_parser(sub: argparse._SubParsersAction[Any]) -> None:
    sub.add_parser("doctor", help="Inspect runtime environment and optional backends")
