"""Subprocess bridge to ISCE3 (Apache-2.0, US EAR99 NLR) in an isolated conda-forge env.

``isce3`` is NEVER imported into ``~/.venvs/sarsim`` so HDF5/CUDA library pins
remain strictly isolated inside ``~/miniconda3/envs/isce3_env``.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ISCE3_EXPORT_CONTROL_NOTICE = (
    "ISCE3 (Apache-2.0) is classified as US EAR99 NLR (No License Required for most "
    "destinations). Verify applicable US export-control regulations before redistribution."
)
DEFAULT_ISCE3_PYTHON = Path.home() / "miniconda3" / "envs" / "isce3_env" / "bin" / "python"

ComplexArray = NDArray[np.complex64] | NDArray[np.complex128]
FloatArray = NDArray[np.float64]


class Isce3UnavailableError(RuntimeError):
    """Raised when the isolated ISCE3 conda-forge environment is missing or unusable."""


@dataclass(slots=True, frozen=True)
class InsarResult:
    interferogram: NDArray[np.complex64]
    coherence: NDArray[np.float32]
    wrapped_phase_rad: NDArray[np.float32]
    unwrapped_phase_rad: NDArray[np.float32]
    range_delay_m: NDArray[np.float32]
    metadata: dict[str, Any]


_PROBE_CODE = r"""
import json
import sys
out = {"available": False, "version": None, "has_cuda": False, "cuda_usable": False, "error": None}
try:
    import isce3
    out["available"] = True
    out["version"] = str(getattr(isce3, "__version__", "unknown"))
    out["has_cuda"] = bool(hasattr(isce3, "cuda"))
    if out["has_cuda"]:
        try:
            dev_mod = getattr(isce3.cuda, "core", None)
            if dev_mod is not None and hasattr(dev_mod, "Device"):
                dev = dev_mod.Device(0)
                out["cuda_usable"] = True
                out["cuda_device"] = str(dev.name) if hasattr(dev, "name") else str(dev)
            else:
                out["cuda_usable"] = False
                out["cuda_error"] = "isce3.cuda.core.Device unavailable"
        except Exception as exc:
            out["cuda_usable"] = False
            out["cuda_error"] = f"{type(exc).__name__}: {exc}"
except Exception as exc:
    out["error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(out))
"""

_WORKER_CODE = r"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import isce3
from osgeo import gdal

work_dir = Path(sys.argv[1])
wavelength_m = float(sys.argv[2])
rg_looks = int(sys.argv[3])
az_looks = int(sys.argv[4])

ref = np.load(work_dir / "ref_slc.npy").astype(np.complex64)
sec = np.load(work_dir / "sec_slc.npy").astype(np.complex64)
if ref.shape != sec.shape or ref.ndim != 2:
    raise ValueError(f"Expected matching 2D SLCs, got {ref.shape} vs {sec.shape}")

rows, cols = ref.shape
if rows < az_looks or cols < rg_looks:
    raise ValueError(
        f"SLC shape ({rows}, {cols}) is smaller than looks ({az_looks}, {rg_looks})"
    )
gdal.UseExceptions()

def write_envi(path: Path, arr: np.ndarray, gdal_dtype: int) -> None:
    drv = gdal.GetDriverByName("ENVI")
    ds = drv.Create(str(path), arr.shape[1], arr.shape[0], 1, gdal_dtype)
    ds.GetRasterBand(1).WriteArray(arr)
    ds.FlushCache()
    ds = None

ref_path = work_dir / "ref.slc"
sec_path = work_dir / "sec.slc"
ifg_path = work_dir / "ifg.int"
coh_path = work_dir / "coh.cor"
unw_path = work_dir / "unw.unw"
ccl_path = work_dir / "ccl.ccl"

write_envi(ref_path, ref, gdal.GDT_CFloat32)
write_envi(sec_path, sec, gdal.GDT_CFloat32)

ref_r = isce3.io.Raster(str(ref_path))
sec_r = isce3.io.Raster(str(sec_path))

out_rows = max(rows // az_looks, 1)
out_cols = max(cols // rg_looks, 1)
if rg_looks > 1 or az_looks > 1:
    # Crop input to integer multiple of looks when Crossmul requires aligned shape.
    crop_rows = out_rows * az_looks
    crop_cols = out_cols * rg_looks
    if crop_rows != rows or crop_cols != cols:
        ref = ref[:crop_rows, :crop_cols]
        sec = sec[:crop_rows, :crop_cols]
        write_envi(ref_path, ref, gdal.GDT_CFloat32)
        write_envi(sec_path, sec, gdal.GDT_CFloat32)
        ref_r = isce3.io.Raster(str(ref_path))
        sec_r = isce3.io.Raster(str(sec_path))
        rows, cols = crop_rows, crop_cols

ifg_r = isce3.io.Raster(str(ifg_path), out_cols, out_rows, 1, gdal.GDT_CFloat32, "ENVI")
coh_r = isce3.io.Raster(str(coh_path), out_cols, out_rows, 1, gdal.GDT_Float32, "ENVI")

crossmul_used = None
cuda_used = False
cuda_err = None
if (
    hasattr(isce3, "cuda")
    and hasattr(isce3.cuda, "signal")
    and hasattr(isce3.cuda.signal, "Crossmul")
):
    try:
        crossmul_gpu = isce3.cuda.signal.Crossmul()
        if hasattr(crossmul_gpu, "range_looks"):
            crossmul_gpu.range_looks = rg_looks
        if hasattr(crossmul_gpu, "az_looks"):
            crossmul_gpu.az_looks = az_looks
        crossmul_gpu.crossmul(ref_r, sec_r, ifg_r, coh_r)
        crossmul_used = "isce3.cuda.signal.Crossmul"
        cuda_used = True
    except Exception as exc:
        cuda_err = f"{type(exc).__name__}: {exc}"

if not cuda_used:
    crossmul = isce3.signal.Crossmul()
    if hasattr(crossmul, "range_looks"):
        crossmul.range_looks = rg_looks
    if hasattr(crossmul, "az_looks"):
        crossmul.az_looks = az_looks
    crossmul.crossmul(ref_r, sec_r, ifg_r, coh_r)
    crossmul_used = (
        f"isce3.signal.Crossmul (CUDA fallback: {cuda_err})"
        if cuda_err
        else "isce3.signal.Crossmul"
    )

del ifg_r, coh_r

ifg_ds = gdal.Open(str(ifg_path))
ifg = np.asarray(ifg_ds.GetRasterBand(1).ReadAsArray(), dtype=np.complex64)
ifg_ds = None

coh_ds = gdal.Open(str(coh_path))
coh = np.asarray(coh_ds.GetRasterBand(1).ReadAsArray(), dtype=np.float32)
coh_ds = None

wrapped = np.angle(ifg).astype(np.float32)

unwrap_used = None
unw = None
# Prefer ISCE3 ICU unwrapper; fall back to ISCE3 Phass if ICU unavailable or errors on tiny grid.
if hasattr(isce3, "unwrap") and hasattr(isce3.unwrap, "ICU"):
    try:
        icu = isce3.unwrap.ICU()
        overlap = max(1, min(out_rows // 8, 16))
        if hasattr(icu, "buffer_lines"):
            icu.buffer_lines = min(max(out_rows, overlap + 16), 2048)
        if hasattr(icu, "overlap_lines"):
            icu.overlap_lines = overlap
        if hasattr(icu, "use_phase_grad_neut"):
            icu.use_phase_grad_neut = False
        if hasattr(icu, "use_intensity_neut"):
            icu.use_intensity_neut = False
        if hasattr(icu, "min_cc_area"):
            icu.min_cc_area = 1
        ifg_in = isce3.io.Raster(str(ifg_path))
        coh_in = isce3.io.Raster(str(coh_path))
        unw_out = isce3.io.Raster(str(unw_path), out_cols, out_rows, 1, gdal.GDT_Float32, "ENVI")
        ccl_out = isce3.io.Raster(str(ccl_path), out_cols, out_rows, 1, gdal.GDT_Int32, "ENVI")
        icu.unwrap(unw_out, ccl_out, ifg_in, coh_in)
        del unw_out, ccl_out, ifg_in, coh_in
        unw_ds = gdal.Open(str(unw_path))
        unw = np.asarray(unw_ds.GetRasterBand(1).ReadAsArray(), dtype=np.float32)
        unw_ds = None
        unwrap_used = "isce3.unwrap.ICU"
    except Exception as exc:
        icu_err = f"{type(exc).__name__}: {exc}"
else:
    icu_err = "isce3.unwrap.ICU not available"

if unw is None and hasattr(isce3, "unwrap") and hasattr(isce3.unwrap, "Phass"):
    phass = isce3.unwrap.Phass()
    phase_path = work_dir / "phase.flt"
    write_envi(phase_path, wrapped, gdal.GDT_Float32)
    ph_in = isce3.io.Raster(str(phase_path))
    coh_in = isce3.io.Raster(str(coh_path))
    unw_out = isce3.io.Raster(str(unw_path), out_cols, out_rows, 1, gdal.GDT_Float32, "ENVI")
    ccl_out = isce3.io.Raster(str(ccl_path), out_cols, out_rows, 1, gdal.GDT_Int32, "ENVI")
    phass.unwrap(ph_in, coh_in, unw_out, ccl_out)
    del unw_out, ccl_out, ph_in, coh_in
    unw_ds = gdal.Open(str(unw_path))
    unw = np.asarray(unw_ds.GetRasterBand(1).ReadAsArray(), dtype=np.float32)
    unw_ds = None
    unwrap_used = f"isce3.unwrap.Phass (ICU fallback: {icu_err})"

if unw is None:
    raise RuntimeError(f"No ISCE3 phase unwrapper succeeded (ICU error: {icu_err})")

range_delay_m = (unw * (wavelength_m / (4.0 * math.pi))).astype(np.float32)

ccl_ds = gdal.Open(str(ccl_path))
ccl = np.asarray(ccl_ds.GetRasterBand(1).ReadAsArray(), dtype=np.int32)
ccl_ds = None
valid_unw = (ccl != 0) & np.isfinite(unw)
valid_delay = (ccl != 0) & np.isfinite(range_delay_m)
unw_median = float(np.median(unw[valid_unw])) if np.any(valid_unw) else float("nan")
delay_median = float(np.median(range_delay_m[valid_delay])) if np.any(valid_delay) else float("nan")

np.save(work_dir / "interferogram.npy", ifg)
np.save(work_dir / "coherence.npy", coh)
np.save(work_dir / "wrapped_phase.npy", wrapped)
np.save(work_dir / "unwrapped_phase.npy", unw)
np.save(work_dir / "range_delay_m.npy", range_delay_m)

meta = {
    "isce3_version": str(getattr(isce3, "__version__", "unknown")),
    "has_cuda": bool(hasattr(isce3, "cuda")),
    "cuda_used": cuda_used,
    "crossmul": crossmul_used,
    "unwrapper": unwrap_used,
    "shape": [int(out_rows), int(out_cols)],
    "range_looks": rg_looks,
    "azimuth_looks": az_looks,
    "wavelength_m": wavelength_m,
    "coherence_mean": float(np.nanmean(coh)),
    "wrapped_phase_mean_rad": float(np.angle(np.nanmean(np.exp(1j * wrapped)))),
    "unwrapped_phase_median_rad": unw_median,
    "range_delay_median_m": delay_median,
}
(work_dir / "result.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(json.dumps(meta))
"""


def probe_isce3(python_path: Path | None = None, timeout_s: float = 30.0) -> dict[str, Any]:
    """Probe the isolated ``isce3_env`` Python interpreter without importing ``isce3`` locally."""
    py = Path(python_path) if python_path is not None else DEFAULT_ISCE3_PYTHON
    if not py.exists():
        return {
            "available": False,
            "version": None,
            "has_cuda": False,
            "cuda_usable": False,
            "python_path": str(py),
            "export_control": "US EAR99 NLR",
            "export_control_notice": ISCE3_EXPORT_CONTROL_NOTICE,
            "error": (
                f"ISCE3 python not found at {py}. "
                "Run scripts/bootstrap_isce3.sh to install isolated conda-forge isce3_env."
            ),
        }
    try:
        proc = subprocess.run(
            [str(py), "-c", _PROBE_CODE],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "available": False,
            "version": None,
            "has_cuda": False,
            "cuda_usable": False,
            "python_path": str(py),
            "export_control": "US EAR99 NLR",
            "export_control_notice": ISCE3_EXPORT_CONTROL_NOTICE,
            "error": f"ISCE3 probe timed out after {timeout_s}s",
        }
    if proc.returncode != 0:
        return {
            "available": False,
            "version": None,
            "has_cuda": False,
            "cuda_usable": False,
            "python_path": str(py),
            "export_control": "US EAR99 NLR",
            "export_control_notice": ISCE3_EXPORT_CONTROL_NOTICE,
            "error": proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}",
        }
    try:
        data: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {
            "available": False,
            "version": None,
            "has_cuda": False,
            "cuda_usable": False,
            "python_path": str(py),
            "export_control": "US EAR99 NLR",
            "export_control_notice": ISCE3_EXPORT_CONTROL_NOTICE,
            "error": f"Failed to parse probe JSON: {exc}; stdout={proc.stdout!r}",
        }
    data["python_path"] = str(py)
    data["export_control"] = "US EAR99 NLR"
    data["export_control_notice"] = ISCE3_EXPORT_CONTROL_NOTICE
    return data


def run_repeat_pass_insar(
    ref_slc: ComplexArray,
    sec_slc: ComplexArray,
    wavelength_m: float,
    *,
    range_looks: int = 1,
    azimuth_looks: int = 1,
    python_path: Path | None = None,
    work_dir: Path | None = None,
    timeout_s: float = 120.0,
) -> InsarResult:
    """Run repeat-pass interferogram, coherence, and unwrapping inside ``isce3_env``."""
    if wavelength_m <= 0.0:
        raise ValueError("wavelength_m must be strictly positive")
    if range_looks < 1 or azimuth_looks < 1:
        raise ValueError("range_looks and azimuth_looks must be >= 1")
    ref = np.asarray(ref_slc, dtype=np.complex64)
    sec = np.asarray(sec_slc, dtype=np.complex64)
    if ref.shape != sec.shape or ref.ndim != 2:
        raise ValueError(f"Expected matching 2D SLC arrays, got {ref.shape} and {sec.shape}")
    if ref.shape[0] < azimuth_looks or ref.shape[1] < range_looks:
        raise ValueError(
            f"SLC shape {ref.shape} is smaller than looks ({azimuth_looks}, {range_looks})"
        )

    py = Path(python_path) if python_path is not None else DEFAULT_ISCE3_PYTHON
    if not py.exists():
        raise Isce3UnavailableError(
            f"ISCE3 environment python not found at {py}. Run scripts/bootstrap_isce3.sh. "
            f"Notice: {ISCE3_EXPORT_CONTROL_NOTICE}"
        )

    def _exec(target_dir: Path) -> InsarResult:
        target_dir.mkdir(parents=True, exist_ok=True)
        np.save(target_dir / "ref_slc.npy", ref)
        np.save(target_dir / "sec_slc.npy", sec)
        proc = subprocess.run(
            [
                str(py),
                "-c",
                _WORKER_CODE,
                str(target_dir),
                repr(float(wavelength_m)),
                str(int(range_looks)),
                str(int(azimuth_looks)),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "ISCE3 subprocess failed "
                f"(exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        meta: dict[str, Any] = json.loads((target_dir / "result.json").read_text(encoding="utf-8"))
        meta["export_control"] = "US EAR99 NLR"
        meta["export_control_notice"] = ISCE3_EXPORT_CONTROL_NOTICE
        return InsarResult(
            interferogram=np.asarray(np.load(target_dir / "interferogram.npy"), dtype=np.complex64),
            coherence=np.asarray(np.load(target_dir / "coherence.npy"), dtype=np.float32),
            wrapped_phase_rad=np.asarray(
                np.load(target_dir / "wrapped_phase.npy"), dtype=np.float32
            ),
            unwrapped_phase_rad=np.asarray(
                np.load(target_dir / "unwrapped_phase.npy"), dtype=np.float32
            ),
            range_delay_m=np.asarray(np.load(target_dir / "range_delay_m.npy"), dtype=np.float32),
            metadata=meta,
        )

    if work_dir is not None:
        return _exec(Path(work_dir))
    with tempfile.TemporaryDirectory(prefix="sarsim_isce3_") as tmp:
        return _exec(Path(tmp))


__all__ = [
    "DEFAULT_ISCE3_PYTHON",
    "ISCE3_EXPORT_CONTROL_NOTICE",
    "InsarResult",
    "Isce3UnavailableError",
    "probe_isce3",
    "run_repeat_pass_insar",
]
