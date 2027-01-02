from __future__ import annotations

import io
import json
import math
import os
import tempfile
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sarsim.imaging.exploitation import (
    compute_color_subaperture_image,
    compute_pauli_rgb,
    nga_density_remap,
)
from sarsim.io.sicd_bus import C0_MPS, read_sicd

_SUPPORTED_COLORMAPS = frozenset(
    {"inferno", "gray", "viridis", "cividis", "density", "csi", "pauli"}
)
_PREVIEW_CACHE_MAX = 16
_PREVIEW_LOCK = threading.Lock()
_PREVIEW_CACHE: OrderedDict[tuple[str, str, int, float], tuple[float, bytes, dict[str, Any]]] = (
    OrderedDict()
)


def _clean_float(x: float, ndigits: int) -> float:
    val = float(x)
    if not math.isfinite(val):
        return 0.0
    rounded = round(val, ndigits)
    return 0.0 if rounded == 0.0 else rounded


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
        os.replace(tmp_path, target)
    except OSError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _load_coherent_gain(run_dir: Path) -> float | None:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        return None
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    imaging = metrics.get("imaging")
    raw = imaging.get("coherent_gain") if isinstance(imaging, dict) else None
    if raw is None:
        raw = metrics.get("coherent_gain")
    if raw is None:
        return None
    gain = float(raw)
    return gain if math.isfinite(gain) and gain > 0.0 else None


def _load_center_freq_hz(run_dir: Path) -> float:
    for fname, keys in (
        ("scenario.json", ("waveform", "center_freq_hz")),
        ("metrics.json", ("imaging", "center_freq_hz")),
    ):
        path = run_dir / fname
        if not path.is_file():
            continue
        try:
            obj: Any = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for key in keys:
            if not isinstance(obj, dict):
                obj = None
                break
            obj = obj.get(key)
        if obj is not None:
            fc = float(obj)
            if math.isfinite(fc) and fc > 0.0:
                return fc
    return 0.0


@lru_cache(maxsize=8)
def _build_lut(colormap: str) -> np.ndarray:
    if colormap == "gray":
        ramp = np.arange(256, dtype=np.uint8)
        return np.stack([ramp, ramp, ramp], axis=1)
    if colormap in {"inferno", "viridis", "cividis"}:
        import matplotlib

        cmap = matplotlib.colormaps[colormap]
        rgba = cmap(np.linspace(0.0, 1.0, 256))
        rgb = np.clip(np.round(rgba[:, :3] * 255.0), 0, 255).astype(np.uint8)
        return np.asarray(rgb, dtype=np.uint8)
    raise ValueError(f"Unsupported colormap {colormap!r}")


def _preview_source_mtime(run_dir: Path, cmap_key: str) -> float:
    sicd_path = run_dir / "image.sicd"
    mtime = sicd_path.stat().st_mtime
    if cmap_key == "pauli":
        hv_path = run_dir / "image_hv.sicd"
        vv_path = run_dir / "image_vv.sicd"
        if not hv_path.is_file() or not vv_path.is_file():
            raise ValueError("Pauli RGB requires a Quad-Pol run")
        mtime = max(mtime, hv_path.stat().st_mtime, vv_path.stat().st_mtime)
    return mtime


def render_sicd_preview_with_meta(
    run_dir: Path,
    *,
    colormap: str = "inferno",
    size: int = 1024,
    db_range: float = 45.0,
) -> tuple[bytes, dict[str, Any]]:
    """Render and cache a uint8 dB PNG preview and metadata dict of ``run_dir / 'image.sicd'``."""
    sicd_path = run_dir / "image.sicd"
    if not sicd_path.is_file():
        raise FileNotFoundError(f"SICD image not found in {run_dir}")

    cmap_key = colormap.lower()
    if cmap_key not in _SUPPORTED_COLORMAPS:
        raise ValueError(f"Unsupported colormap {colormap!r}")
    clamped_size = 0 if size == 0 else max(64, min(int(size), 1024))
    clamped_db = max(10.0, min(float(db_range), 100.0))
    source_mtime = _preview_source_mtime(run_dir, cmap_key)
    coherent_gain = _load_coherent_gain(run_dir)

    cache_key = (str(run_dir.resolve()), cmap_key, clamped_size, round(clamped_db, 1))
    with _PREVIEW_LOCK:
        cached_mem = _PREVIEW_CACHE.get(cache_key)
        if cached_mem is not None:
            cached_mtime, cached_bytes, cached_stats = cached_mem
            needs_dbsm_refresh = cached_stats.get("peak_dbsm") is None and coherent_gain is not None
            if cached_mtime == source_mtime and not needs_dbsm_refresh:
                _PREVIEW_CACHE.move_to_end(cache_key)
                return cached_bytes, dict(cached_stats)

    disk_stem = f"preview_{cmap_key}_{clamped_size}_{int(round(clamped_db))}"
    disk_path = run_dir / f"{disk_stem}.png"
    disk_meta_path = run_dir / f"{disk_stem}.json"
    if (
        disk_path.is_file()
        and disk_meta_path.is_file()
        and disk_path.stat().st_mtime >= source_mtime
        and disk_meta_path.stat().st_mtime >= source_mtime
    ):
        try:
            disk_stats = json.loads(disk_meta_path.read_text(encoding="utf-8"))
            needs_dbsm_refresh = disk_stats.get("peak_dbsm") is None and coherent_gain is not None
            if isinstance(disk_stats, dict) and not needs_dbsm_refresh:
                data = disk_path.read_bytes()
                with _PREVIEW_LOCK:
                    _PREVIEW_CACHE[cache_key] = (source_mtime, data, dict(disk_stats))
                    _PREVIEW_CACHE.move_to_end(cache_key)
                    while len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX:
                        _PREVIEW_CACHE.popitem(last=False)
                return data, dict(disk_stats)
        except (OSError, json.JSONDecodeError):
            pass

    img_complex, sicd_meta = read_sicd(sicd_path)
    mag_raw = np.abs(img_complex)
    finite_mask = np.isfinite(mag_raw)
    mag = np.where(finite_mask, mag_raw, 0.0)
    peak = float(np.nanmax(mag)) if mag.size > 0 and bool(np.any(finite_mask)) else 0.0
    if not math.isfinite(peak):
        peak = 0.0

    if cmap_key == "pauli":
        img_hv, _ = read_sicd(run_dir / "image_hv.sicd")
        img_vv, _ = read_sicd(run_dir / "image_vv.sicd")
        rgb = compute_pauli_rgb(img_complex, img_hv, img_vv, db_range=clamped_db)
    elif cmap_key == "csi":
        rgb = compute_color_subaperture_image(img_complex, db_range=clamped_db)
    elif cmap_key == "density":
        dens = nga_density_remap(mag)
        rgb = np.stack([dens, dens, dens], axis=-1)
    else:
        if peak <= 0.0:
            idx_u8 = np.zeros(mag.shape, dtype=np.uint8)
        else:
            db = 20.0 * np.log10(np.maximum(mag, peak * 1.0e-6) / peak)
            norm = np.clip((db + clamped_db) / clamped_db, 0.0, 1.0)
            idx_u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
        rgb = _build_lut(cmap_key)[idx_u8]

    n_rows, n_cols = int(img_complex.shape[0]), int(img_complex.shape[1])
    pil_img = Image.fromarray(rgb, mode="RGB")
    if clamped_size > 0:
        row_ss = float(sicd_meta.get("row_ss_m") or 0.0)
        col_ss = float(sicd_meta.get("col_ss_m") or 0.0)
        if row_ss > 0.0 and col_ss > 0.0 and math.isfinite(row_ss) and math.isfinite(col_ss):
            phys_h = n_rows * row_ss
            phys_w = n_cols * col_ss
        else:
            phys_h = float(n_rows)
            phys_w = float(n_cols)
        max_phys = max(phys_h, phys_w)
        if max_phys > 0.0:
            scale = float(clamped_size) / max_phys
            target_h = max(1, int(round(phys_h * scale)))
            target_w = max(1, int(round(phys_w * scale)))
            if pil_img.width != target_w or pil_img.height != target_h:
                pil_img = pil_img.resize((target_w, target_h), resample=Image.Resampling.NEAREST)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=1)
    png_bytes = buf.getvalue()

    peak_dbsm: float | None = None
    if coherent_gain is not None and peak > 0.0:
        peak_dbsm = _clean_float(20.0 * math.log10(peak / coherent_gain), 3)

    stats: dict[str, Any] = {
        "peak_amp": peak,
        "peak_dbsm": peak_dbsm,
        "min_db": _clean_float(-clamped_db, 1),
        "max_db": 0.0,
        "shape": [n_rows, n_cols],
        "mode": cmap_key,
    }

    _atomic_write_bytes(disk_path, png_bytes)
    _atomic_write_bytes(disk_meta_path, json.dumps(stats).encode("utf-8"))

    with _PREVIEW_LOCK:
        _PREVIEW_CACHE[cache_key] = (source_mtime, png_bytes, dict(stats))
        _PREVIEW_CACHE.move_to_end(cache_key)
        while len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX:
            _PREVIEW_CACHE.popitem(last=False)
    return png_bytes, stats


def render_sicd_preview_png(
    run_dir: Path,
    *,
    colormap: str = "inferno",
    size: int = 1024,
    db_range: float = 45.0,
) -> bytes:
    """Render and cache a uint8 dB PNG preview of ``run_dir / 'image.sicd'``."""
    png_bytes, _ = render_sicd_preview_with_meta(
        run_dir, colormap=colormap, size=size, db_range=db_range
    )
    return png_bytes


def compute_sicd_inspection_grid(
    run_dir: Path,
    *,
    max_dim: int = 256,
) -> dict[str, Any]:
    """Build a compact peak-preserving integer dB grid for cursor hover inspection."""
    sicd_path = run_dir / "image.sicd"
    if not sicd_path.is_file():
        raise FileNotFoundError(f"SICD image not found in {run_dir}")

    cap = max(1, int(max_dim))
    img_complex, sicd_meta = read_sicd(sicd_path)
    n_rows, n_cols = int(img_complex.shape[0]), int(img_complex.shape[1])
    mag_raw = np.abs(img_complex)
    finite_mask = np.isfinite(mag_raw)
    mag = np.where(finite_mask, mag_raw, 0.0)
    peak = float(np.nanmax(mag)) if mag.size > 0 and bool(np.any(finite_mask)) else 0.0
    if not math.isfinite(peak):
        peak = 0.0

    stride = max(1, math.ceil(max(n_rows, n_cols) / cap)) if mag.size > 0 else 1
    if stride > 1:
        g_r = math.ceil(n_rows / stride)
        g_c = math.ceil(n_cols / stride)
        pad_r = g_r * stride - n_rows
        pad_c = g_c * stride - n_cols
        padded = np.pad(mag, ((0, pad_r), (0, pad_c)), mode="constant", constant_values=0.0)
        grid_mag = padded.reshape(g_r, stride, g_c, stride).max(axis=(1, 3))
    else:
        g_r, g_c = n_rows, n_cols
        grid_mag = mag

    if peak <= 0.0:
        db_rel_x10 = [-1000] * int(g_r * g_c)
    else:
        db_rel = 20.0 * np.log10(np.maximum(grid_mag, peak * 1.0e-5) / peak)
        db_rel_clamped = np.clip(db_rel, -100.0, 0.0)
        db_rel_x10 = np.rint(db_rel_clamped * 10.0).astype(np.int64).ravel().tolist()

    coherent_gain = _load_coherent_gain(run_dir)
    peak_dbsm: float | None = None
    if coherent_gain is not None and peak > 0.0:
        peak_dbsm = _clean_float(20.0 * math.log10(peak / coherent_gain), 3)

    return {
        "shape": [n_rows, n_cols],
        "grid_shape": [int(g_r), int(g_c)],
        "row_ss_m": float(sicd_meta.get("row_ss_m") or 0.0),
        "col_ss_m": float(sicd_meta.get("col_ss_m") or 0.0),
        "scp_row": int(n_rows // 2),
        "scp_col": int(n_cols // 2),
        "peak_amp": peak,
        "peak_dbsm": peak_dbsm,
        "coherent_gain": coherent_gain,
        "db_rel_x10": db_rel_x10,
    }


def compute_bounce_layers(
    run_dir: Path,
    *,
    polarization: str = "HH",
    num_bins: int = 128,
) -> dict[str, Any]:
    """Compute and cache isolated bounce-order 1, 2, 3 range profiles from ``bounces.npz``."""
    bounces_path = run_dir / "bounces.npz"
    if not bounces_path.is_file():
        raise FileNotFoundError(f"Bounce table not found in {run_dir}")

    pol_upper = polarization.upper()
    n_bins = int(num_bins)
    if n_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")

    cache_path = run_dir / f"bounce_layers_{pol_upper}_{n_bins}.json"
    traj_path = run_dir / "trajectory.npz"
    source_mtime = bounces_path.stat().st_mtime
    if traj_path.is_file():
        source_mtime = max(source_mtime, traj_path.stat().st_mtime)
    if cache_path.is_file() and cache_path.stat().st_mtime >= source_mtime:
        try:
            cached: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("polarization") == pol_upper
                and len(cached.get("range_axis_m", [])) == n_bins
            ):
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    with np.load(bounces_path) as npz:
        pulse_idx = np.asarray(npz["pulse_idx"], dtype=np.int64)
        bounce_order = np.asarray(npz["bounce_order"], dtype=np.int64)
        slant_range_m = np.asarray(npz["slant_range_m"], dtype=np.float64)
        jones = np.asarray(npz["jones"], dtype=np.complex128)
        delay_s = (
            np.asarray(npz["delay_s"], dtype=np.float64) if "delay_s" in npz.files else None
        )

    pol_map = {"HH": (0, 0), "HV": (0, 1), "VH": (1, 0), "VV": (1, 1)}
    r_idx, c_idx = pol_map.get(pol_upper, (0, 0))
    amp = (
        jones[:, r_idx, c_idx].copy()
        if jones.ndim == 3
        else np.zeros(pulse_idx.shape[0], dtype=np.complex128)
    )

    r_ref_pulse: np.ndarray | None = None
    if traj_path.is_file() and pulse_idx.size > 0:
        with np.load(traj_path) as tnpz:
            arp = np.asarray(tnpz["arp_pos_ecef"], dtype=np.float64)
            aim = np.asarray(tnpz["aim_point_ecef"], dtype=np.float64)
        if aim.ndim == 1:
            r_ref_pulse = np.linalg.norm(arp - aim[None, :], axis=1)
        else:
            r_ref_pulse = np.linalg.norm(arp - aim, axis=1)
        n_pulses = int(arp.shape[0])
        p_clipped = np.clip(pulse_idx, 0, n_pulses - 1)
        r_rel = slant_range_m - r_ref_pulse[p_clipped]
    elif pulse_idx.size > 0:
        n_pulses = int(np.max(pulse_idx)) + 1
        p_clipped = np.clip(pulse_idx, 0, n_pulses - 1)
        r_rel = slant_range_m - float(np.median(slant_range_m))
    else:
        n_pulses = 1
        p_clipped = np.zeros(0, dtype=np.int64)
        r_rel = np.zeros(0, dtype=np.float64)

    center_freq_hz = _load_center_freq_hz(run_dir)
    if delay_s is not None and center_freq_hz > 0.0 and pulse_idx.size > 0:
        if r_ref_pulse is not None:
            delay_srp_s = (2.0 * r_ref_pulse[p_clipped]) / C0_MPS
        else:
            delay_srp_s = np.full(delay_s.shape, float(np.median(delay_s)), dtype=np.float64)
        phase_rad = -2.0 * math.pi * center_freq_hz * (delay_s - delay_srp_s)
        amp = amp * np.exp(1j * phase_rad)

    if r_rel.size > 0:
        r_min = float(np.min(r_rel)) - 0.15
        r_max = float(np.max(r_rel)) + 0.15
        if r_max - r_min < 0.5:
            mid = 0.5 * (r_min + r_max)
            r_min, r_max = mid - 0.5, mid + 0.5
    else:
        r_min, r_max = -1.0, 1.0

    edges = np.linspace(r_min, r_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    layers: dict[str, dict[str, Any]] = {}
    global_max_lin = 1.0e-12
    raw_lin: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}

    for order in (1, 2, 3):
        mask = bounce_order == order
        cnt = int(np.sum(mask))
        counts[order] = cnt
        if cnt == 0:
            profile_lin = np.zeros(n_bins, dtype=np.float64)
        else:
            p_ord = p_clipped[mask]
            r_ord = r_rel[mask]
            a_ord = amp[mask]
            b_ord = np.clip(np.searchsorted(edges, r_ord, side="right") - 1, 0, n_bins - 1)
            spec_re = np.zeros((n_pulses, n_bins), dtype=np.float64)
            spec_im = np.zeros((n_pulses, n_bins), dtype=np.float64)
            np.add.at(spec_re, (p_ord, b_ord), a_ord.real)
            np.add.at(spec_im, (p_ord, b_ord), a_ord.imag)
            power_pb = spec_re * spec_re + spec_im * spec_im
            profile_lin = np.mean(power_pb, axis=0)
        raw_lin[order] = profile_lin
        if profile_lin.size > 0:
            global_max_lin = max(global_max_lin, float(np.max(profile_lin)))

    for order in (1, 2, 3):
        prof_lin = raw_lin[order]
        peak_lin = float(np.max(prof_lin)) if prof_lin.size > 0 else 0.0
        peak_idx = int(np.argmax(prof_lin)) if prof_lin.size > 0 else 0
        peak_dbsm = float(10.0 * math.log10(max(peak_lin, 1.0e-12)))
        prof_dbsm = [float(10.0 * math.log10(max(v, 1.0e-12))) for v in prof_lin]
        peak_range_m = 0.0 if counts[order] == 0 else _clean_float(float(centers[peak_idx]), 4)
        layers[str(order)] = {
            "order": order,
            "event_count": counts[order],
            "peak_power_lin": _clean_float(peak_lin, 6),
            "peak_power_dbsm": _clean_float(peak_dbsm, 3),
            "peak_range_m": peak_range_m,
            "power_lin": [_clean_float(v, 8) for v in prof_lin],
            "power_dbsm": [_clean_float(v, 3) for v in prof_dbsm],
        }

    payload: dict[str, Any] = {
        "polarization": pol_upper,
        "num_pulses": n_pulses,
        "global_peak_dbsm": _clean_float(10.0 * math.log10(global_max_lin), 3),
        "range_axis_m": [_clean_float(x, 4) for x in centers],
        "layers": layers,
    }
    _atomic_write_bytes(cache_path, json.dumps(payload).encode("utf-8"))
    return payload
