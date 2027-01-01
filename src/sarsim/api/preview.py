from __future__ import annotations

import io
import json
import math
import os
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sarsim.io.sicd_bus import read_sicd

_PREVIEW_CACHE_MAX = 16
_PREVIEW_CACHE: OrderedDict[tuple[str, str, int, float], bytes] = OrderedDict()


@lru_cache(maxsize=4)
def _build_lut(colormap: str) -> np.ndarray:
    if colormap == "gray":
        ramp = np.arange(256, dtype=np.uint8)
        return np.stack([ramp, ramp, ramp], axis=1)
    if colormap == "inferno":
        import matplotlib

        cmap = matplotlib.colormaps["inferno"]
        rgba = cmap(np.linspace(0.0, 1.0, 256))
        rgb = np.clip(np.round(rgba[:, :3] * 255.0), 0, 255).astype(np.uint8)
        return np.asarray(rgb, dtype=np.uint8)
    raise ValueError(f"Unsupported colormap {colormap!r}; expected 'inferno' or 'gray'")


def render_sicd_preview_png(
    run_dir: Path,
    *,
    colormap: str = "inferno",
    size: int = 1024,
    db_range: float = 45.0,
) -> bytes:
    """Render and cache a uint8 dB PNG preview of ``run_dir / 'image.sicd'``."""
    sicd_path = run_dir / "image.sicd"
    if not sicd_path.is_file():
        raise FileNotFoundError(f"SICD image not found in {run_dir}")

    cmap_key = colormap.lower()
    if cmap_key not in {"inferno", "gray"}:
        raise ValueError(f"Unsupported colormap {colormap!r}")
    clamped_size = 0 if size == 0 else max(64, min(int(size), 1024))
    clamped_db = max(10.0, min(float(db_range), 100.0))

    cache_key = (str(run_dir.resolve()), cmap_key, clamped_size, round(clamped_db, 1))
    cached_mem = _PREVIEW_CACHE.get(cache_key)
    if cached_mem is not None:
        _PREVIEW_CACHE.move_to_end(cache_key)
        return cached_mem

    disk_name = f"preview_{cmap_key}_{clamped_size}_{int(round(clamped_db))}.png"
    disk_path = run_dir / disk_name
    if disk_path.is_file() and disk_path.stat().st_mtime >= sicd_path.stat().st_mtime:
        data = disk_path.read_bytes()
        _PREVIEW_CACHE[cache_key] = data
        if len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX:
            _PREVIEW_CACHE.popitem(last=False)
        return data

    img_complex, _ = read_sicd(sicd_path)
    mag = np.abs(img_complex)
    peak = float(np.max(mag)) if mag.size > 0 else 0.0
    if peak <= 0.0:
        idx_u8 = np.zeros(mag.shape, dtype=np.uint8)
    else:
        db = 20.0 * np.log10(np.maximum(mag, peak * 1.0e-6) / peak)
        norm = np.clip((db + clamped_db) / clamped_db, 0.0, 1.0)
        idx_u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)

    lut = _build_lut(cmap_key)
    rgb = lut[idx_u8]
    pil_img = Image.fromarray(rgb, mode="RGB")
    if clamped_size > 0 and (pil_img.width != clamped_size or pil_img.height != clamped_size):
        pil_img = pil_img.resize((clamped_size, clamped_size), resample=Image.Resampling.NEAREST)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=1)
    png_bytes = buf.getvalue()

    try:
        tmp_png = disk_path.with_suffix(".png.tmp")
        tmp_png.write_bytes(png_bytes)
        os.replace(tmp_png, disk_path)
    except OSError:
        pass

    _PREVIEW_CACHE[cache_key] = png_bytes
    if len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX:
        _PREVIEW_CACHE.popitem(last=False)
    return png_bytes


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

    cache_path = run_dir / "bounce_layers.json"
    if cache_path.is_file() and cache_path.stat().st_mtime >= bounces_path.stat().st_mtime:
        cached: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached

    npz = np.load(bounces_path)
    pulse_idx = np.asarray(npz["pulse_idx"], dtype=np.int64)
    bounce_order = np.asarray(npz["bounce_order"], dtype=np.int64)
    slant_range_m = np.asarray(npz["slant_range_m"], dtype=np.float64)
    jones = np.asarray(npz["jones"], dtype=np.complex128)

    pol_map = {"HH": (0, 0), "HV": (0, 1), "VH": (1, 0), "VV": (1, 1)}
    r_idx, c_idx = pol_map.get(polarization.upper(), (0, 0))
    amp = jones[:, r_idx, c_idx] if jones.ndim == 3 else np.zeros(pulse_idx.shape[0], dtype=complex)

    traj_path = run_dir / "trajectory.npz"
    if traj_path.is_file() and pulse_idx.size > 0:
        tnpz = np.load(traj_path)
        arp = np.asarray(tnpz["arp_pos_ecef"], dtype=np.float64)
        aim = np.asarray(tnpz["aim_point_ecef"], dtype=np.float64)
        if aim.ndim == 1:
            r_ref_pulse = np.linalg.norm(arp - aim[None, :], axis=1)
        else:
            r_ref_pulse = np.linalg.norm(arp - aim, axis=1)
        n_pulses = int(arp.shape[0])
        r_rel = slant_range_m - r_ref_pulse[np.clip(pulse_idx, 0, n_pulses - 1)]
    elif pulse_idx.size > 0:
        n_pulses = int(np.max(pulse_idx)) + 1
        r_rel = slant_range_m - float(np.median(slant_range_m))
    else:
        n_pulses = 1
        r_rel = np.zeros(0, dtype=np.float64)

    if r_rel.size > 0:
        r_min = float(np.min(r_rel)) - 0.15
        r_max = float(np.max(r_rel)) + 0.15
        if r_max - r_min < 0.5:
            mid = 0.5 * (r_min + r_max)
            r_min, r_max = mid - 0.5, mid + 0.5
    else:
        r_min, r_max = -1.0, 1.0

    edges = np.linspace(r_min, r_max, num_bins + 1)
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
            profile_lin = np.zeros(num_bins, dtype=np.float64)
        else:
            p_ord = pulse_idx[mask]
            r_ord = r_rel[mask]
            a_ord = amp[mask]
            b_ord = np.clip(np.searchsorted(edges, r_ord, side="right") - 1, 0, num_bins - 1)
            # Coherent sum within each (pulse, range bin), then mean power across pulses.
            spec_re = np.zeros((n_pulses, num_bins), dtype=np.float64)
            spec_im = np.zeros((n_pulses, num_bins), dtype=np.float64)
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
        layers[str(order)] = {
            "order": order,
            "event_count": counts[order],
            "peak_power_lin": round(peak_lin, 6),
            "peak_power_dbsm": round(peak_dbsm, 3),
            "peak_range_m": round(float(centers[peak_idx]), 4),
            "power_lin": [float(round(v, 8)) for v in prof_lin],
            "power_dbsm": [float(round(v, 3)) for v in prof_dbsm],
        }

    payload: dict[str, Any] = {
        "polarization": polarization.upper(),
        "num_pulses": n_pulses,
        "global_peak_dbsm": round(float(10.0 * math.log10(global_max_lin)), 3),
        "range_axis_m": [float(round(x, 4)) for x in centers],
        "layers": layers,
    }
    try:
        tmp = cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, cache_path)
    except OSError:
        pass
    return payload
