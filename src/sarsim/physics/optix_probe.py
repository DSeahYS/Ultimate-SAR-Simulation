from __future__ import annotations

import ctypes
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def has_functional_optix() -> tuple[bool, str]:
    """Check whether a real OptiX runtime library exporting optixQueryFunctionTable exists."""
    candidates: list[str] = []
    env_path = os.environ.get("DRJIT_LIBOPTIX_PATH")
    if env_path:
        candidates.append(env_path)
    if sys.platform == "win32":
        system_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        candidates.extend(
            [
                str(Path(system_root) / "System32" / "nvoptix.dll"),
                "nvoptix.dll",
            ]
        )
        not_found_msg = "nvoptix.dll not found"
    else:
        candidates.extend(
            [
                "/usr/lib/wsl/lib/libnvoptix.so.1",
                "/usr/lib/x86_64-linux-gnu/libnvoptix.so.1",
                "libnvoptix.so.1",
            ]
        )
        not_found_msg = "libnvoptix.so.1 not found"
    tried: list[str] = []
    for cand in candidates:
        if Path(cand).is_absolute() and not Path(cand).exists():
            continue
        tried.append(cand)
        try:
            lib = ctypes.CDLL(cand)
        except OSError as exc:
            tried[-1] = f"{cand} ({exc})"
            continue
        if hasattr(lib, "optixQueryFunctionTable"):
            return True, cand
        tried[-1] = f"{cand} (missing optixQueryFunctionTable)"
    return False, "; ".join(tried) if tried else not_found_msg


def _run_cmd(cmd: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)
    out = (proc.stdout or "").strip() or (proc.stderr or "").strip()
    return proc.returncode, out


def _find_optix_headers() -> list[str]:
    roots: list[Path] = []
    for env_key in ("OPTIX_PATH", "OPTIX_ROOT", "OptiX_INSTALL_DIR"):
        val = os.environ.get(env_key)
        if val:
            roots.append(Path(val))
    roots.extend([Path("/usr/include"), Path("/usr/local/include"), Path("/opt"), Path.home()])
    found: list[str] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        direct = root / "optix.h"
        if direct.exists() and str(direct) not in seen:
            found.append(str(direct))
            seen.add(str(direct))
        inc_direct = root / "include" / "optix.h"
        if inc_direct.exists() and str(inc_direct) not in seen:
            found.append(str(inc_direct))
            seen.add(str(inc_direct))
        if root in {Path("/opt"), Path.home()}:
            for child in root.glob("*OptiX*"):
                hdr = child / "include" / "optix.h"
                if hdr.exists() and str(hdr) not in seen:
                    found.append(str(hdr))
                    seen.add(str(hdr))
    return found


def probe_optix_prerequisites() -> dict[str, Any]:
    """Probe host prerequisites for pingpongballz/PO-SBR-Python and pingpongballz/rtxpy.

    Never downloads proprietary NVIDIA OptiX SDKs or attempts compiling forks.
    """
    reasons: list[str] = []
    checks: dict[str, Any] = {}

    gpu_name = "UNKNOWN"
    compute_cap = "UNKNOWN"
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi is None:
        reasons.append("nvidia-smi not found on PATH")
        checks["nvidia_smi"] = {"ok": False, "detail": "not found"}
    else:
        rc, out = _run_cmd(
            [nvsmi, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"]
        )
        if rc == 0 and out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            gpu_name = parts[0] if len(parts) > 0 else "UNKNOWN"
            compute_cap = parts[1] if len(parts) > 1 else "UNKNOWN"
            driver = parts[2] if len(parts) > 2 else "UNKNOWN"
            checks["nvidia_smi"] = {
                "ok": True,
                "gpu": gpu_name,
                "compute_cap": compute_cap,
                "driver": driver,
            }
        else:
            reasons.append(f"nvidia-smi failed: {out}")
            checks["nvidia_smi"] = {"ok": False, "detail": out}

    # Check toolchain required to build rtxpy / PO-SBR CUDA/OptiX extensions.
    nvcc = shutil.which("nvcc")
    nvcc_version = ""
    sm120_ok = False
    if nvcc is None:
        reasons.append("nvcc (CUDA Toolkit) not found; required to compile rtxpy OptiX kernels")
        checks["nvcc"] = {"ok": False, "detail": "not found"}
    else:
        rc, out = _run_cmd([nvcc, "--version"])
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if rc == 0 and m:
            major, minor = int(m.group(1)), int(m.group(2))
            nvcc_version = f"{major}.{minor}"
            sm120_ok = (major, minor) >= (12, 8)
            checks["nvcc"] = {"ok": True, "path": nvcc, "version": nvcc_version, "sm_120": sm120_ok}
            if compute_cap == "12.0" and not sm120_ok:
                reasons.append(
                    f"CUDA Toolkit {nvcc_version} lacks native sm_120 (RTX 5080 requires >= 12.8)"
                )
        else:
            reasons.append(f"nvcc version query failed: {out}")
            checks["nvcc"] = {"ok": False, "detail": out}

    for tool, purpose in (
        ("g++", "host C++ compiler for rtxpy extension build"),
        ("cmake", "build generator for rtxpy / OptiX C++ bindings"),
    ):
        found_path = shutil.which(tool)
        if found_path is None:
            reasons.append(f"{tool} not found ({purpose})")
            checks[tool] = {"ok": False, "detail": "not found"}
        else:
            rc, out = _run_cmd([found_path, "--version"])
            first = out.splitlines()[0] if out else found_path
            checks[tool] = {"ok": rc == 0, "path": found_path, "version": first}
            if rc != 0:
                reasons.append(f"{tool} returned exit {rc}: {first}")

    optix_headers = _find_optix_headers()
    if not optix_headers:
        reasons.append(
            "OptiX SDK headers (optix.h) not found; proprietary SDK download is intentionally "
            "skipped (required for pingpongballz/rtxpy)"
        )
        checks["optix_sdk_headers"] = {"ok": False, "paths": []}
    else:
        checks["optix_sdk_headers"] = {"ok": True, "paths": optix_headers}

    optix_rt_ok, optix_rt_detail = has_functional_optix()
    checks["optix_runtime"] = {"ok": optix_rt_ok, "detail": optix_rt_detail}
    if not optix_rt_ok:
        reasons.append(
            f"Functional OptiX runtime unavailable in WSL2 ({optix_rt_detail}); "
            "WSL2 default libnvoptix.so.1 stub lacks optixQueryFunctionTable"
        )

    py_deps: dict[str, bool] = {}
    for mod in ("rtxpy", "cupy", "numba"):
        installed = importlib.util.find_spec(mod) is not None
        py_deps[mod] = installed
        if mod == "rtxpy" and not installed:
            reasons.append("Python package 'rtxpy' not installed")
    checks["python_packages"] = py_deps

    status = "PASS" if not reasons else "SKIPPED_WITH_REASON"
    return {
        "status": status,
        "gpu": gpu_name,
        "compute_cap": compute_cap,
        "checks": checks,
        "reasons": reasons,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(probe_optix_prerequisites(), indent=2))
