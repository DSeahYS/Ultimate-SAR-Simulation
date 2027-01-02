"""FastSAR (MIT) GPU/CPU image formation backend conforming to ``ImagerBackend``."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import sarkit.wgs84 as wgs84
from numpy.typing import NDArray

from sarsim.imaging.metrics import compute_coherent_gain
from sarsim.io.sicd_bus import read_sicd, validate_sicd, write_sicd
from sarsim.schema.scenario import ScenarioSpec

CollectionMode = Literal["spotlight", "sliding_spotlight", "stripmap", "burst"]
ImagingAlgorithm = Literal["bp", "factorized_bp", "pfa"]
FloatArray = NDArray[np.float64]

_ALGO_MAP: dict[ImagingAlgorithm, str] = {
    "bp": "bp",
    "factorized_bp": "ffbp",
    "pfa": "pfa",
}

_SICD_MODE_MAP: dict[CollectionMode, str] = {
    "spotlight": "SPOTLIGHT",
    "sliding_spotlight": "DYNAMIC STRIPMAP",
    "stripmap": "STRIPMAP",
    "burst": "DYNAMIC STRIPMAP",
}

_SICD_ALGO_MAP: dict[ImagingAlgorithm, str] = {
    "bp": "OTHER",
    "factorized_bp": "OTHER",
    "pfa": "PFA",
}


def _unit(vec: FloatArray) -> FloatArray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        raise ValueError("Cannot normalize zero vector")
    return np.asarray(vec / norm, dtype=np.float64)


def compute_ground_axes(
    scp_ecf: FloatArray,
    arp_pos_ecf: FloatArray,
    arp_vel_ecef: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Compute orthonormal ground-plane ``(u_row, u_col)`` matching ``sicd_bus.py``.

    ``u_row`` points along ground range away from the radar; ``u_col`` is orthogonal
    to ``u_row`` and local WGS-84 up, aligned with ``arp_vel_ecef``.
    """
    scp_llh = np.asarray(wgs84.cartesian_to_geodetic(scp_ecf), dtype=np.float64)
    up = np.asarray(wgs84.up(scp_llh), dtype=np.float64)
    los_from_arp = scp_ecf - arp_pos_ecf
    row_proj = los_from_arp - float(np.dot(los_from_arp, up)) * up
    u_row = _unit(row_proj)
    u_col = _unit(np.cross(up, u_row))
    if float(np.dot(u_col, arp_vel_ecef)) < 0.0:
        u_col = -u_col
    return u_row, u_col


def _ensure_nv_env() -> None:
    """Ensure JAX does not preallocate shared GPU memory on RTX 5080."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _probe_cuda_ready() -> tuple[bool, str]:
    try:
        import cupy

        count = int(cupy.cuda.runtime.getDeviceCount())
        if count < 1:
            return False, "no CUDA devices reported by CuPy"
        props = cupy.cuda.runtime.getDeviceProperties(0)
        raw_name = props["name"]
        name = (
            raw_name.decode("utf-8", errors="replace")
            if isinstance(raw_name, bytes)
            else str(raw_name)
        )
        return True, f"{name} (CuPy {cupy.__version__})"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _resolve_backend(backend: str, require_gpu: bool) -> str:
    if backend == "cuda" or require_gpu:
        ok, detail = _probe_cuda_ready()
        if not ok:
            raise RuntimeError(
                f"CUDA backend required for FastSAR image formation, but unavailable: {detail}"
            )
        return "cuda"
    if backend == "auto":
        ok, _ = _probe_cuda_ready()
        return "cuda" if ok else "cpu"
    return backend


def _split_pol(pol: str | None) -> tuple[str, str]:
    if not pol:
        return "H", "H"
    cleaned = pol.replace(":", "").strip().upper()
    if len(cleaned) >= 2:
        return cleaned[0], cleaned[1]
    return cleaned[0], cleaned[0]


def _estimate_mid_velocity_ecf(
    meta: dict[str, Any],
    ant_ecf: FloatArray,
    tx_time: FloatArray,
) -> FloatArray:
    mid = ant_ecf.shape[0] // 2
    if ant_ecf.shape[0] >= 3 and mid - 1 >= 0 and mid + 1 < ant_ecf.shape[0]:
        dt = float(tx_time[mid + 1] - tx_time[mid - 1])
        if dt > 0.0:
            return np.asarray((ant_ecf[mid + 1] - ant_ecf[mid - 1]) / dt, dtype=np.float64)
    if ant_ecf.shape[0] >= 2:
        dt = float(tx_time[-1] - tx_time[0])
        if dt > 0.0:
            return np.asarray((ant_ecf[-1] - ant_ecf[0]) / dt, dtype=np.float64)
    if "R" in meta and ant_ecf.shape[0] > mid:
        rot = np.asarray(meta["R"], dtype=np.float64)
        return np.asarray(rot.T @ np.array([1.0, 0.0, 0.0], dtype=np.float64), dtype=np.float64)
    return np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _read_cphd_summary(cphd_path: Path) -> dict[str, Any]:
    import sarkit.cphd as skc

    with cphd_path.open("rb") as fh:
        reader = skc.Reader(fh)  # type: ignore[no-untyped-call]
        xmltree = reader.metadata.xmltree
        reader.done()  # type: ignore[no-untyped-call]
    ref_ch = xmltree.findtext("./{*}Channel/{*}RefChId")
    n_pulses: int | None = None
    n_samples: int | None = None
    for chan in xmltree.findall("./{*}Data/{*}Channel"):
        cid = chan.findtext("./{*}Identifier")
        if ref_ch is None or cid == ref_ch:
            nv = chan.findtext("./{*}NumVectors")
            ns = chan.findtext("./{*}NumSamples")
            if nv is not None and ns is not None:
                n_pulses, n_samples = int(nv), int(ns)
                break
    fx_min_s = xmltree.findtext("./{*}Global/{*}FxBand/{*}FxMin")
    fx_max_s = xmltree.findtext("./{*}Global/{*}FxBand/{*}FxMax")
    center_freq_hz: float | None = None
    bandwidth_hz: float | None = None
    if fx_min_s is not None and fx_max_s is not None:
        fx_min = float(fx_min_s)
        fx_max = float(fx_max_s)
        bandwidth_hz = float(fx_max - fx_min)
        center_freq_hz = float(0.5 * (fx_min + fx_max))
    return {
        "cphd_shape": (
            [n_pulses, n_samples] if n_pulses is not None and n_samples is not None else None
        ),
        "center_freq_hz": center_freq_hz,
        "bandwidth_hz": bandwidth_hz,
        "n_pulses": n_pulses,
        "n_samples": n_samples,
    }


class FastSARBackend:
    """Image formation engine wrapping ``saulpingerman/FastSAR`` (MIT).

    Reads validated NGA CPHD 1.1.0 phase history directly (``SGN = -1`` matches
    FastSAR's internal convention with zero extra conjugation), runs exact
    backprojection (``bp``), factorized backprojection (``factorized_bp``), or
    Polar Format Algorithm (``pfa``) across ``spotlight``, ``sliding_spotlight``,
    ``stripmap``, and ``burst`` modes, and writes validated NGA SICD 1.3.0 output.
    """

    def __init__(
        self,
        *,
        algorithm: ImagingAlgorithm | None = None,
        mode: CollectionMode | None = None,
        backend: str = "auto",
        window: bool = False,
        require_gpu: bool = False,
        pfa_subimages: str | int | tuple[int, int] | None = None,
        pfa_support: str = "union",
        bp_interp: str = "cubic",
        bp_upsample: int | None = None,
        ffbp_precision: str = "float32",
        validate_output: bool = True,
    ) -> None:
        if algorithm is not None and algorithm not in _ALGO_MAP:
            raise ValueError(
                f"Unsupported algorithm {algorithm!r}; expected one of {tuple(_ALGO_MAP)}"
            )
        if mode is not None and mode not in _SICD_MODE_MAP:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {tuple(_SICD_MODE_MAP)}")

        self.algorithm = algorithm
        self.mode = mode
        self.backend = backend
        self.window = bool(window)
        self.require_gpu = bool(require_gpu)
        self.pfa_subimages = pfa_subimages
        self.pfa_support = pfa_support
        self.bp_interp = bp_interp
        self.bp_upsample = bp_upsample
        self.ffbp_precision = ffbp_precision
        self.validate_output = bool(validate_output)
        self.last_metadata: dict[str, Any] = {}

    def form_image_with_meta(
        self,
        scenario: ScenarioSpec | None,
        cphd_path: Path,
        sicd_path: Path,
        *,
        algorithm: ImagingAlgorithm | None = None,
        mode: CollectionMode | None = None,
        grid_size: tuple[int, int] | None = None,
        pixel_spacing_m: tuple[float, float] | None = None,
        window: bool | None = None,
        e1_local: FloatArray | None = None,
        e2_local: FloatArray | None = None,
        center_local: FloatArray | None = None,
        pulses: tuple[int, int] | None = None,
        dem: str | Path | float | Callable[[Any, Any], Any] | None = None,
        geoid: float | None = None,
    ) -> tuple[NDArray[np.complex64], dict[str, Any]]:
        """Read ``cphd_path``, form complex image, write validated ``sicd_path``, return both.

        ``fastsar.form_image`` does not accept ``dem``; when ``dem`` is supplied this
        method forwards directly to ``fastsar.process_cphd(..., dem=dem, geoid=geoid)``
        which runs ``fastsar.terrain.focus`` natively on ground-plane spotlight axes.
        """
        _ensure_nv_env()
        import fastsar
        import fastsar.io as fio

        resolved_backend = _resolve_backend(self.backend, self.require_gpu)

        algo: ImagingAlgorithm
        if algorithm is not None:
            algo = algorithm
        elif self.algorithm is not None:
            algo = self.algorithm
        elif scenario is not None:
            algo = scenario.processing.algorithm
        else:
            algo = "bp"
        if algo not in _ALGO_MAP:
            raise ValueError(f"Unsupported algorithm {algo!r}")

        coll_mode: CollectionMode
        if mode is not None:
            coll_mode = mode
        elif self.mode is not None:
            coll_mode = self.mode
        elif scenario is not None:
            coll_mode = scenario.processing.mode
        else:
            coll_mode = "spotlight"
        if coll_mode not in _SICD_MODE_MAP:
            raise ValueError(f"Unsupported mode {coll_mode!r}")

        if grid_size is not None:
            n_rows, n_cols = int(grid_size[0]), int(grid_size[1])
        elif scenario is not None:
            n_rows = int(scenario.processing.grid_size[0])
            n_cols = int(scenario.processing.grid_size[1])
        else:
            n_rows, n_cols = 256, 256

        if pixel_spacing_m is not None:
            row_ss, col_ss = float(pixel_spacing_m[0]), float(pixel_spacing_m[1])
        elif scenario is not None:
            row_ss, col_ss = (
                float(scenario.processing.pixel_spacing_m[0]),
                float(scenario.processing.pixel_spacing_m[1]),
            )
        else:
            row_ss, col_ss = 0.5, 0.5

        use_window = self.window if window is None else bool(window)

        if dem is not None:
            if algo == "pfa":
                raise ValueError(
                    "dem= forwards to fastsar.process_cphd terrain focusing, "
                    "which does not support algorithm='pfa'"
                )
            if (
                e1_local is not None
                or e2_local is not None
                or center_local is not None
                or pulses is not None
            ):
                raise ValueError(
                    "dem= uses fastsar.process_cphd LOS ground axes; omit "
                    "e1_local, e2_local, center_local, and pulses"
                )
            t0_dem = time.perf_counter()
            out_path = Path(sicd_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pc_out = fastsar.process_cphd(
                str(Path(cphd_path)),
                str(out_path),
                product="sicd",
                plane="ground",
                autofocus=False,
                weighting="taylor" if use_window else "uniform",
                spacing=(col_ss, row_ss),
                extent=(float(n_cols) * col_ss, float(n_rows) * row_ss),
                mode="exact" if algo == "bp" else "auto",
                backend=resolved_backend,
                precision=self.ffbp_precision,
                dem=dem,
                geoid=geoid,
            )
            sicd_errors_dem: list[str] = validate_sicd(out_path) if self.validate_output else []
            if sicd_errors_dem:
                raise RuntimeError(f"Generated SICD failed validation: {sicd_errors_dem}")
            img_dem, dem_meta = read_sicd(out_path)
            t1_dem = time.perf_counter()
            terrain_raw = pc_out.get("terrain")
            terrain_info = (
                {
                    str(k): (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in terrain_raw.items()
                }
                if isinstance(terrain_raw, dict)
                else None
            )
            cphd_info = _read_cphd_summary(Path(cphd_path))
            dem_coh_gain: float | None = None
            if cphd_info["n_pulses"] is not None and cphd_info["n_samples"] is not None:
                dem_coh_gain = compute_coherent_gain(
                    cphd_info["n_pulses"], cphd_info["n_samples"], window=use_window
                )
            dem_result_meta: dict[str, Any] = {
                "sicd_path": str(out_path),
                "cphd_path": str(cphd_path),
                "fastsar_api": "process_cphd",
                "algorithm": algo,
                "mode": coll_mode,
                "sicd_mode_type": _SICD_MODE_MAP[coll_mode],
                "backend": resolved_backend,
                "window": use_window,
                "cphd_shape": cphd_info["cphd_shape"],
                "sicd_shape": [int(img_dem.shape[0]), int(img_dem.shape[1])],
                "row_ss_m": float(dem_meta["row_ss_m"]),
                "col_ss_m": float(dem_meta["col_ss_m"]),
                "center_freq_hz": cphd_info["center_freq_hz"],
                "bandwidth_hz": cphd_info["bandwidth_hz"],
                "coherent_gain": dem_coh_gain,
                "terrain": terrain_info,
                "sicd_errors": sicd_errors_dem,
                "timing_s": {"total": round(t1_dem - t0_dem, 4)},
            }
            self.last_metadata = dem_result_meta
            return img_dem, dem_result_meta

        t0 = time.perf_counter()
        read_kwargs: dict[str, Any] = {"meta": True}
        if pulses is not None:
            read_kwargs["pulses"] = pulses
        col, fs_meta = fio.read_cphd(str(Path(cphd_path)), **read_kwargs)
        t_read = time.perf_counter()

        sig = col["S"]
        ant = np.asarray(col["ant"], dtype=np.float64)
        fmin = float(col["fmin"])
        df = float(col["df"])
        n_pulses, n_samples = int(sig.shape[0]), int(sig.shape[1])
        ref = np.asarray(fs_meta["ref"], dtype=np.float64)
        rot_ecf_to_local = np.asarray(fs_meta["R"], dtype=np.float64)
        scp_ecf = np.asarray(fs_meta["origin"], dtype=np.float64)
        tx_time = np.asarray(fs_meta["tx_time"], dtype=np.float64)
        tx_local = np.asarray(fs_meta["tx"], dtype=np.float64)
        ant_ecf = scp_ecf[None, :] + tx_local @ rot_ecf_to_local

        mid = n_pulses // 2
        arp_pos_mid = np.asarray(ant_ecf[mid], dtype=np.float64)
        arp_vel_mid = _estimate_mid_velocity_ecf(fs_meta, ant_ecf, tx_time)
        if n_pulses >= 2:
            u0 = _unit(ant_ecf[0] - scp_ecf)
            u1 = _unit(ant_ecf[-1] - scp_ecf)
            aperture_angle_rad = float(np.arccos(np.clip(float(np.dot(u0, u1)), -1.0, 1.0)))
        else:
            aperture_angle_rad = 0.0

        if e1_local is not None and e2_local is not None:
            e1 = _unit(np.asarray(e1_local, dtype=np.float64))
            e2 = _unit(np.asarray(e2_local, dtype=np.float64))
            u_col_ecf = _unit(np.asarray(rot_ecf_to_local.T @ e1, dtype=np.float64))
            u_row_ecf = _unit(np.asarray(rot_ecf_to_local.T @ e2, dtype=np.float64))
        else:
            u_row_ecf, u_col_ecf = compute_ground_axes(scp_ecf, arp_pos_mid, arp_vel_mid)
            e1 = _unit(np.asarray(rot_ecf_to_local @ u_col_ecf, dtype=np.float64))
            e2 = _unit(np.asarray(rot_ecf_to_local @ u_row_ecf, dtype=np.float64))

        # Re-orthogonalize e2 against e1 to avoid floating-point drift from ECF transforms.
        e2 = _unit(e2 - float(np.dot(e1, e2)) * e1)

        fs_algo = _ALGO_MAP[algo]
        form_kwargs: dict[str, Any] = {
            "algorithm": fs_algo,
            "backend": resolved_backend,
            "window": use_window,
            "ref": ref,
        }
        if fs_algo == "bp":
            form_kwargs["interp"] = self.bp_interp
            if self.bp_upsample is not None:
                form_kwargs["upsample"] = self.bp_upsample
            if center_local is not None:
                form_kwargs["center"] = np.asarray(center_local, dtype=np.float64)
            elif n_cols % 2 == 1 or n_rows % 2 == 1:
                # Shift center so SCPPixel = [n_rows // 2, n_cols // 2] lies at exact origin.
                dx = float(n_cols // 2) - 0.5 * float(n_cols)
                dy = float(n_rows // 2) - 0.5 * float(n_rows)
                form_kwargs["center"] = -(dx * col_ss * e1 + dy * row_ss * e2)
        elif fs_algo == "pfa":
            form_kwargs["pfa_support"] = self.pfa_support
            if self.pfa_subimages is not None:
                form_kwargs["pfa_subimages"] = self.pfa_subimages
        elif fs_algo == "ffbp":
            form_kwargs["precision"] = self.ffbp_precision

        t_form_0 = time.perf_counter()
        img_fs = fastsar.form_image(
            sig,
            ant,
            fmin,
            df,
            n_cols,
            n_rows,
            col_ss,
            row_ss,
            e1,
            e2,
            **form_kwargs,
        )
        t_form_1 = time.perf_counter()

        # FastSAR returns [nx, ny] = [col/az, row/range]; SICD layout is [row=range, col=az].
        img_sicd = np.ascontiguousarray(np.asarray(img_fs, dtype=np.complex64).T)

        bandwidth_hz = float(df * max(n_samples - 1, 1))
        center_freq_hz = float(fmin + 0.5 * bandwidth_hz)
        collect_dur = float(max(tx_time[-1] - tx_time[0], 1.0e-6)) if n_pulses >= 2 else 1.0e-6
        tx_pol, rx_pol = _split_pol(str(fs_meta.get("polarization", "HH")))
        collector = str(fs_meta.get("collector") or "SARSIM")
        core_name = str(
            fs_meta.get("core_name")
            or (scenario.name.upper()[:24] if scenario is not None else "SARSIM_IMG")
        )
        collect_start = fs_meta.get("start")
        if collect_start is None and scenario is not None:
            collect_start = scenario.trajectory.epoch
        elif isinstance(collect_start, str):
            collect_start = datetime.fromisoformat(collect_start.replace("Z", "+00:00"))

        sicd_meta: dict[str, Any] = {
            "collector_name": collector,
            "core_name": core_name,
            "mode_type": _SICD_MODE_MAP[coll_mode],
            "image_form_algo": _SICD_ALGO_MAP[algo],
            "scp_ecf": scp_ecf,
            "arp_pos_ecf": arp_pos_mid,
            "arp_vel_ecf": arp_vel_mid,
            "u_row_ecf": u_row_ecf,
            "u_col_ecf": u_col_ecf,
            "arp_pos_history_ecf": ant_ecf,
            "tx_time_s": tx_time,
            "aperture_angle_rad": aperture_angle_rad,
            "window": use_window,
            "t_start_proc": 0.0,
            "row_ss_m": row_ss,
            "col_ss_m": col_ss,
            "center_freq_hz": center_freq_hz,
            "bandwidth_hz": bandwidth_hz,
            "tx_pol": tx_pol,
            "rx_pol": rx_pol,
            "collect_duration_s": collect_dur,
        }
        if collect_start is not None:
            sicd_meta["collect_start"] = collect_start

        out_path = Path(sicd_path)
        write_sicd(out_path, img_sicd, meta=sicd_meta)
        t_write = time.perf_counter()

        sicd_errors: list[str] = validate_sicd(out_path) if self.validate_output else []
        if sicd_errors:
            raise RuntimeError(f"Generated SICD failed validation: {sicd_errors}")

        coherent_gain = compute_coherent_gain(n_pulses, n_samples, window=use_window)
        result_meta: dict[str, Any] = {
            "sicd_path": str(out_path),
            "cphd_path": str(cphd_path),
            "algorithm": algo,
            "fastsar_algorithm": fs_algo,
            "mode": coll_mode,
            "sicd_mode_type": _SICD_MODE_MAP[coll_mode],
            "backend": resolved_backend,
            "window": use_window,
            "fixed_ref": bool(fs_meta.get("fixed_ref", True)),
            "cphd_shape": [n_pulses, n_samples],
            "sicd_shape": [n_rows, n_cols],
            "row_ss_m": row_ss,
            "col_ss_m": col_ss,
            "center_freq_hz": center_freq_hz,
            "bandwidth_hz": bandwidth_hz,
            "coherent_gain": coherent_gain,
            "scp_ecf": scp_ecf.tolist(),
            "u_row_ecf": u_row_ecf.tolist(),
            "u_col_ecf": u_col_ecf.tolist(),
            "e1_local": e1.tolist(),
            "e2_local": e2.tolist(),
            "rotation_ecf_to_local": rot_ecf_to_local.tolist(),
            "sicd_errors": sicd_errors,
            "timing_s": {
                "read_cphd": round(t_read - t0, 4),
                "form_image": round(t_form_1 - t_form_0, 4),
                "write_sicd": round(t_write - t_form_1, 4),
                "total": round(t_write - t0, 4),
            },
        }
        self.last_metadata = result_meta
        return img_sicd, result_meta

    def form_image(
        self,
        scenario: ScenarioSpec,
        cphd_path: Path,
        sicd_path: Path,
    ) -> NDArray[np.complex64]:
        """Form validated SICD image from CPHD (conforms to ``ImagerBackend``)."""
        img_sicd, _ = self.form_image_with_meta(scenario, cphd_path, sicd_path)
        return img_sicd


__all__ = [
    "CollectionMode",
    "FastSARBackend",
    "ImagingAlgorithm",
    "compute_ground_axes",
]
