"""Native FastSAR 1.0.1 stack/InSAR, autofocus, and RGIQE wrappers."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from sarsim.imaging.fastsar_backend import (
    _ensure_nv_env,
    _estimate_mid_velocity_ecf,
    _resolve_backend,
    _split_pol,
    _unit,
    compute_ground_axes,
)
from sarsim.imaging.metrics import measure_ipr
from sarsim.io.sicd_bus import validate_sicd, write_sicd

StackProduct = Literal["mean", "coherence", "change", "interferogram", "coherent_sum"]
AutofocusMode = Literal[
    "pga_cphd",
    "quadratic",
    "pga",
    "spatially_variant",
    "spatially_variant_pga",
]
DemInput = str | Path | float | Callable[[Any, Any], Any]

_STACK_PRODUCTS: tuple[StackProduct, ...] = (
    "mean",
    "coherence",
    "change",
    "interferogram",
    "coherent_sum",
)
_PAIR_PRODUCTS: frozenset[str] = frozenset({"coherence", "change", "interferogram", "coherent_sum"})
_SIDD_PRODUCTS: frozenset[str] = frozenset({"mean", "coherent_sum"})
_AUTOFOCUS_MODES: tuple[AutofocusMode, ...] = (
    "pga_cphd",
    "quadratic",
    "pga",
    "spatially_variant",
    "spatially_variant_pga",
)


def _to_json_safe(value: Any) -> Any:
    """Convert numpy/path/datetime structures into strict JSON-serializable values."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _to_json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [_to_json_safe(x) for x in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(x) for x in value]
    return str(value)


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _image_metrics(img: NDArray[Any]) -> tuple[float, float, float, float]:
    """Return ``(peak_amp, sharpness, entropy, contrast)`` for a complex 2D image."""
    power = np.abs(np.asarray(img, dtype=np.complex128)) ** 2
    peak_amp = float(np.sqrt(np.max(power))) if power.size else 0.0
    total = float(np.sum(power))
    if total <= 0.0:
        return peak_amp, 0.0, 0.0, 0.0
    sharpness = float(np.sum(power * power) / (total * total))
    prob = power / total
    nz = prob[prob > 0.0]
    entropy = float(-np.sum(nz * np.log(nz)))
    mean_p = float(np.mean(power))
    contrast = float(np.std(power) / mean_p) if mean_p > 0.0 else 0.0
    return peak_amp, sharpness, entropy, contrast


def _validate_cphd_inputs(
    paths: Sequence[str | Path],
    *,
    product: str,
    reference: int,
    dem: DemInput | None,
) -> list[Path]:
    if product not in _STACK_PRODUCTS:
        raise ValueError(
            f"Unsupported stack product {product!r}; expected one of {_STACK_PRODUCTS}"
        )
    resolved = [Path(p) for p in paths]
    if len(resolved) < 2:
        raise ValueError(f"process_stack requires at least 2 CPHD files, got {len(resolved)}")
    if product in _PAIR_PRODUCTS and len(resolved) != 2:
        raise ValueError(f"product={product!r} requires exactly 2 CPHD files, got {len(resolved)}")
    if not 0 <= reference < len(resolved):
        raise ValueError(f"reference index {reference} out of range for {len(resolved)} inputs")
    if dem is not None and product != "interferogram":
        raise ValueError(
            "dem= in fastsar.process_stack is only supported for product='interferogram'"
        )
    for path in resolved:
        if not path.is_file():
            raise FileNotFoundError(f"CPHD file not found: {path}")
    return resolved


@dataclass(slots=True, frozen=True)
class StackResult:
    """Result metadata and output paths for ``fastsar.process_stack``."""

    product: StackProduct
    out_dir: str
    output_path: str
    metadata_path: str
    num_inputs: int
    image_shape: tuple[int, int]
    spacing_m: tuple[float, float]
    coherence_mean: float | None = None
    coherence_median: float | None = None
    coherence_p90: float | None = None
    phase_std_rad: float | None = None
    phase_offset_rad: float | None = None
    wavelength_m: float | None = None
    displacement_per_radian_m: float | None = None
    height_of_ambiguity_m: float | None = None
    topography_removed: bool = False
    looks: float | None = None
    baseline: dict[str, Any] | None = None
    registrations: list[dict[str, Any]] | None = None
    timing_s: dict[str, float] | None = None
    notes: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(asdict(self))  # type: ignore[no-any-return]


@dataclass(slots=True, frozen=True)
class AutofocusResult:
    """Result metadata, phase-error estimate, and before/after focus metrics."""

    cphd_path: str
    out_sicd_path: str
    metrics_path: str | None
    mode: AutofocusMode
    rounds: int
    backend: str
    image_shape: tuple[int, int]
    row_ss_m: float
    col_ss_m: float
    phase_error_rad: list[float] | None
    phase_error_rms_rad: float
    phase_error_max_abs_rad: float
    peak_before: float
    peak_after: float
    sharpness_before: float
    sharpness_after: float
    entropy_before: float
    entropy_after: float
    contrast_before: float
    contrast_after: float
    islr_2d_before_db: float | None
    islr_2d_after_db: float | None
    pslr_before_db: float | None
    pslr_after_db: float | None
    sicd_errors: list[str]
    timing_s: dict[str, float]
    info: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(asdict(self))  # type: ignore[no-any-return]


@dataclass(slots=True, frozen=True)
class QualityReport:
    """Structured RGIQE/RNIIRS and image-quality metrics from ``fastsar.rgiqe``."""

    source: str
    image_shape: tuple[int, int]
    row_ss_m: float
    col_ss_m: float
    bandwidth_area_cpm2: float
    slope_ang_deg: float
    polarization: str
    sigma0_ref_db: float
    snr_db: float
    snr_source: str
    information_density: float
    predicted_rniirs: float
    contrast: float
    entropy: float
    sharpness: float
    peak_amp: float
    point_target: dict[str, float | None] | None
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return _to_json_safe(asdict(self))  # type: ignore[no-any-return]


def run_process_stack(
    cphd_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    product: StackProduct = "mean",
    dem: DemInput | None = None,
    geoid: float | None = None,
    register: str | None = "fourier",
    troposphere: str = "auto",
    spacing: float | tuple[float, float] | None = None,
    extent: float | tuple[float, float] | None = None,
    backend: str = "auto",
    precision: str = "float32",
    window: int = 7,
    weighting: str = "taylor",
    reference: int = 0,
    equalize: str | None = "mean",
    weights: Sequence[float] | None = None,
    aperture: Any = "auto",
    max_shift: int = 64,
    range_gate: bool = True,
    channel: int = 0,
) -> StackResult:
    """Run ``fastsar.process_stack`` directly on a multi-pass CPHD stack.

    For ``mean`` and ``coherent_sum``, FastSAR writes a SIDD NITF natively.
    For ``coherence``, ``change``, and ``interferogram``, FastSAR runs with
    ``output=None`` and this wrapper persists float32 TIFFs via ``tifffile``
    (avoiding FastSAR's optional ``rasterio`` dependency).
    """
    paths = _validate_cphd_inputs(cphd_paths, product=product, reference=reference, dem=dem)
    _ensure_nv_env()

    import fastsar
    import fastsar.terrain as fterrain

    resolved_backend = _resolve_backend(backend, False)
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    dem_fn = fterrain.as_dem(dem, geoid=geoid) if dem is not None else None
    str_paths = [str(p) for p in paths]
    writes_sidd = product in _SIDD_PRODUCTS
    out_file = out_path_dir / (f"{product}.nitf" if writes_sidd else f"{product}.tif")

    res = fastsar.process_stack(
        str_paths,
        output=str(out_file) if writes_sidd else None,
        product=product,
        reference=reference,
        spacing=spacing,
        extent=extent,
        register=register,
        equalize=equalize,
        weights=list(weights) if weights is not None else None,
        window=window,
        weighting=weighting,
        aperture=aperture,
        dem=dem_fn,
        backend=resolved_backend,
        precision=precision,
        max_shift=max_shift,
        range_gate=range_gate,
        channel=channel,
        troposphere=troposphere,
    )

    img_dtype = np.complex64 if product == "coherent_sum" else np.float32
    img = np.asarray(res["image"], dtype=img_dtype)
    if not writes_sidd:
        import tifffile

        if product == "interferogram":
            coh = np.asarray(res["coherence"], dtype=np.float32)
            tifffile.imwrite(str(out_file), np.stack([img, coh], axis=0))
        elif product == "change":
            coh = np.asarray(res["coherence"], dtype=np.float32)
            tifffile.imwrite(str(out_file), np.stack([coh, img], axis=0))
        else:
            tifffile.imwrite(str(out_file), img)

    metadata_path = out_path_dir / "metadata.json"
    result = StackResult(
        product=product,
        out_dir=str(out_path_dir),
        output_path=str(out_file),
        metadata_path=str(metadata_path),
        num_inputs=len(paths),
        image_shape=(int(img.shape[0]), int(img.shape[1])),
        spacing_m=(float(res["spx"]), float(res["spy"])),
        coherence_mean=_opt_float(res.get("mean")),
        coherence_median=_opt_float(res.get("median")),
        coherence_p90=_opt_float(res.get("p90")),
        phase_std_rad=_opt_float(res.get("phase_std")),
        phase_offset_rad=_opt_float(res.get("phase_offset")),
        wavelength_m=_opt_float(res.get("wavelength")),
        displacement_per_radian_m=_opt_float(res.get("displacement_per_radian")),
        height_of_ambiguity_m=_opt_float(res.get("height_of_ambiguity")),
        topography_removed=bool(res.get("topography", False)),
        looks=_opt_float(res.get("looks")),
        baseline=_to_json_safe(res.get("baseline")),
        registrations=_to_json_safe(res.get("registrations")),
        timing_s=_to_json_safe(res.get("timing")),
        notes=[str(n) for n in res.get("notes", [])],
    )
    metadata_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


def _safe_ipr_summary(
    img_sicd: NDArray[np.complex64],
    row_ss: float,
    col_ss: float,
) -> tuple[float | None, float | None]:
    try:
        ipr = measure_ipr(img_sicd, row_ss, col_ss, half_window=24, oversample=8)
    except ValueError:
        return None, None
    return _opt_float(ipr.islr_2d_db), _opt_float(ipr.pslr_db)


def run_autofocus(
    cphd_path: str | Path,
    out_sicd_path: str | Path,
    *,
    mode: AutofocusMode = "pga_cphd",
    rounds: int = 2,
    grid_size: tuple[int, int] | None = None,
    pixel_spacing_m: tuple[float, float] | None = None,
    window: bool = False,
    backend: str = "auto",
    precision: str = "float32",
    pga_kwargs: dict[str, Any] | None = None,
    metrics_json: str | Path | None = None,
    validate_output: bool = True,
) -> AutofocusResult:
    """Autofocus a CPHD using ``fastsar.autofocus`` and write a validated SICD."""
    in_path = Path(cphd_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"CPHD file not found: {in_path}")
    if mode not in _AUTOFOCUS_MODES:
        raise ValueError(f"Unsupported autofocus mode {mode!r}; expected one of {_AUTOFOCUS_MODES}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")

    _ensure_nv_env()
    import fastsar
    import fastsar.autofocus as faf
    import fastsar.io as fio

    t0 = time.perf_counter()
    resolved_backend = _resolve_backend(backend, False)
    col, fs_meta = fio.read_cphd(str(in_path), meta=True)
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
    u_row_ecf, u_col_ecf = compute_ground_axes(scp_ecf, arp_pos_mid, arp_vel_mid)
    e1 = np.asarray(rot_ecf_to_local @ u_col_ecf, dtype=np.float64)
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.asarray(rot_ecf_to_local @ u_row_ecf, dtype=np.float64)
    e2 = e2 - float(np.dot(e1, e2)) * e1
    e2 = e2 / float(np.linalg.norm(e2))

    n_rows, n_cols = (int(grid_size[0]), int(grid_size[1])) if grid_size is not None else (256, 256)
    row_ss, col_ss = (
        (float(pixel_spacing_m[0]), float(pixel_spacing_m[1]))
        if pixel_spacing_m is not None
        else (0.25, 0.25)
    )

    t_un0 = time.perf_counter()
    img_un_fs = fastsar.form_image(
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
        algorithm="ffbp",
        backend=resolved_backend,
        precision=precision,
        window=window,
        ref=ref,
    )
    t_un1 = time.perf_counter()

    info: dict[str, Any]
    phi_p: NDArray[np.float64] | None = None
    if mode == "pga_cphd":
        img_af_fs, phi_arr = faf.autofocus(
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
            rounds=rounds,
            pga_kwargs=pga_kwargs,
            backend=resolved_backend,
            precision=precision,
            window=window,
            ref=ref,
        )
        phi_p = np.asarray(phi_arr, dtype=np.float64)
        info = {"mode": "pga_cphd", "applied": True, "rounds": int(rounds)}
    else:
        psi = np.asarray(
            faf.deramp_phase(ant, fmin, df, n_samples, n_cols, n_rows, col_ss, row_ss, e1, e2),
            dtype=np.float64,
        )
        deramped = np.asarray(img_un_fs, dtype=np.complex64) * np.exp(-1j * psi).astype(
            np.complex64
        )
        af_deramped, raw_info = faf.image_autofocus(deramped, mode, **(pga_kwargs or {}))
        img_af_fs = np.asarray(af_deramped, dtype=np.complex64) * np.exp(1j * psi).astype(
            np.complex64
        )
        info = _to_json_safe(raw_info)
        if "phi" in raw_info and raw_info["phi"] is not None:
            phi_p = np.asarray(raw_info["phi"], dtype=np.float64)
    t_af1 = time.perf_counter()

    img_un_sicd = np.ascontiguousarray(np.asarray(img_un_fs, dtype=np.complex64).T)
    img_af_sicd = np.ascontiguousarray(np.asarray(img_af_fs, dtype=np.complex64).T)

    bandwidth_hz = float(df * max(n_samples - 1, 1))
    center_freq_hz = float(fmin + 0.5 * bandwidth_hz)
    collect_dur = float(max(tx_time[-1] - tx_time[0], 1.0e-6)) if n_pulses >= 2 else 1.0e-6
    tx_pol, rx_pol = _split_pol(str(fs_meta.get("polarization", "HH")))
    sicd_meta: dict[str, Any] = {
        "collector_name": str(fs_meta.get("collector") or "SARSIM"),
        "core_name": str(fs_meta.get("core_name") or "SARSIM_AF"),
        "mode_type": "SPOTLIGHT",
        "image_form_algo": "OTHER",
        "scp_ecf": scp_ecf,
        "arp_pos_ecf": arp_pos_mid,
        "arp_vel_ecf": arp_vel_mid,
        "u_row_ecf": u_row_ecf,
        "u_col_ecf": u_col_ecf,
        "arp_pos_history_ecf": ant_ecf,
        "tx_time_s": tx_time,
        "aperture_angle_rad": aperture_angle_rad,
        "window": window,
        "t_start_proc": 0.0,
        "az_autofocus": "SV" if mode.startswith("spatially_variant") else "GLOBAL",
        "row_ss_m": row_ss,
        "col_ss_m": col_ss,
        "center_freq_hz": center_freq_hz,
        "bandwidth_hz": bandwidth_hz,
        "tx_pol": tx_pol,
        "rx_pol": rx_pol,
        "collect_duration_s": collect_dur,
    }
    collect_start = fs_meta.get("start")
    if isinstance(collect_start, str):
        sicd_meta["collect_start"] = datetime.fromisoformat(collect_start.replace("Z", "+00:00"))
    elif collect_start is not None:
        sicd_meta["collect_start"] = collect_start

    out_path = Path(out_sicd_path)
    write_sicd(out_path, img_af_sicd, meta=sicd_meta)
    sicd_errors = validate_sicd(out_path) if validate_output else []
    if sicd_errors:
        raise RuntimeError(f"Autofocused SICD failed validation: {sicd_errors}")
    t_write = time.perf_counter()

    peak_b, sharp_b, ent_b, ctr_b = _image_metrics(img_un_sicd)
    peak_a, sharp_a, ent_a, ctr_a = _image_metrics(img_af_sicd)
    islr_b, pslr_b = _safe_ipr_summary(img_un_sicd, row_ss, col_ss)
    islr_a, pslr_a = _safe_ipr_summary(img_af_sicd, row_ss, col_ss)

    if phi_p is not None and phi_p.size:
        phi_list = [float(x) for x in phi_p.tolist()]
        phi_rms = float(np.sqrt(np.mean(phi_p * phi_p)))
        phi_max = float(np.max(np.abs(phi_p)))
    else:
        phi_list = None
        phi_rms = 0.0
        phi_max = 0.0

    result = AutofocusResult(
        cphd_path=str(in_path),
        out_sicd_path=str(out_path),
        metrics_path=str(metrics_json) if metrics_json is not None else None,
        mode=mode,
        rounds=int(rounds),
        backend=resolved_backend,
        image_shape=(n_rows, n_cols),
        row_ss_m=row_ss,
        col_ss_m=col_ss,
        phase_error_rad=phi_list,
        phase_error_rms_rad=phi_rms,
        phase_error_max_abs_rad=phi_max,
        peak_before=peak_b,
        peak_after=peak_a,
        sharpness_before=sharp_b,
        sharpness_after=sharp_a,
        entropy_before=ent_b,
        entropy_after=ent_a,
        contrast_before=ctr_b,
        contrast_after=ctr_a,
        islr_2d_before_db=islr_b,
        islr_2d_after_db=islr_a,
        pslr_before_db=pslr_b,
        pslr_after_db=pslr_a,
        sicd_errors=sicd_errors,
        timing_s={
            "read_cphd": round(t_read - t0, 4),
            "baseline_form": round(t_un1 - t_un0, 4),
            "autofocus": round(t_af1 - t_un1, 4),
            "write_sicd": round(t_write - t_af1, 4),
            "total": round(t_write - t0, 4),
        },
        info=info,
    )
    if metrics_json is not None:
        mpath = Path(metrics_json)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


def _estimate_image_snr_linear(img: NDArray[Any]) -> float:
    """Estimate effective SNR from high-percentile vs median pixel power."""
    power = np.abs(np.asarray(img, dtype=np.complex128)) ** 2
    if power.size < 16:
        return 1.0
    med = float(np.median(power))
    if med <= 0.0:
        nz = power[power > 0.0]
        if nz.size == 0:
            return 0.0
        med = float(np.median(nz))
    k = max(1, int(math.ceil(0.001 * float(power.size))))
    top_mean = float(np.mean(np.partition(power.ravel(), -k)[-k:]))
    return max(top_mean / max(med, 1.0e-30) - 1.0, 1.0e-6)


def _extract_xml_text(xmltree: Any, path: str) -> str | None:
    parts = [f"{{*}}{seg}" for seg in path.split("/")]
    elem = xmltree.find("./" + "/".join(parts))
    return str(elem.text) if elem is not None and elem.text is not None else None


def _eval_xml_poly_scp(xmltree: Any, path: str) -> float | None:
    parts = [f"{{*}}{seg}" for seg in path.split("/")]
    poly = xmltree.find("./" + "/".join(parts))
    if poly is None:
        return None
    coefs = poly.findall("./{*}Coef")
    if not coefs:
        return None
    total = 0.0
    matched = False
    for coef in coefs:
        if coef.text is None:
            continue
        exp1 = int(coef.attrib.get("exponent1", "0"))
        exp2 = int(coef.attrib.get("exponent2", "0"))
        if exp1 == 0 and exp2 == 0:
            total += float(coef.text)
            matched = True
    return total if matched else None


def estimate_rgiqe(
    sicd_or_image: str | Path | NDArray[Any],
    *,
    row_ss_m: float | None = None,
    col_ss_m: float | None = None,
    slope_ang_deg: float | None = None,
    row_imp_resp_bw: float | None = None,
    col_imp_resp_bw: float | None = None,
    polarization: str | None = None,
    snr_db: float | None = None,
    cphd_path: str | Path | None = None,
    compute_point_target: bool = True,
) -> QualityReport:
    """Compute RGIQE / RNIIRS metrics using ``fastsar.rgiqe`` and ``fastsar.quality``."""
    notes: list[str] = []
    source: str
    img: NDArray[np.complex64]
    noise_poly_db: float | None = None
    noise_level_type = "ABSOLUTE"
    sigma_zero_sf: float | None = None

    if isinstance(sicd_or_image, (str, Path)):
        sicd_path = Path(sicd_or_image)
        if not sicd_path.is_file():
            raise FileNotFoundError(f"SICD file not found: {sicd_path}")
        source = str(sicd_path)
        import sarkit.sicd as sks

        with sicd_path.open("rb") as fh:
            reader = sks.NitfReader(fh)  # type: ignore[no-untyped-call]
            img = np.asarray(reader.read_image(), dtype=np.complex64)
            xmltree = reader.metadata.xmltree
            reader.done()  # type: ignore[no-untyped-call]

        if row_ss_m is None:
            txt = _extract_xml_text(xmltree, "Grid/Row/SS")
            row_ss_m = float(txt) if txt is not None else 1.0
        if col_ss_m is None:
            txt = _extract_xml_text(xmltree, "Grid/Col/SS")
            col_ss_m = float(txt) if txt is not None else 1.0
        if row_imp_resp_bw is None:
            txt = _extract_xml_text(xmltree, "Grid/Row/ImpRespBW")
            row_imp_resp_bw = float(txt) if txt is not None else 0.8 / max(row_ss_m, 1.0e-12)
        if col_imp_resp_bw is None:
            txt = _extract_xml_text(xmltree, "Grid/Col/ImpRespBW")
            col_imp_resp_bw = float(txt) if txt is not None else 0.8 / max(col_ss_m, 1.0e-12)
        if slope_ang_deg is None:
            txt = _extract_xml_text(xmltree, "SCPCOA/SlopeAng")
            slope_ang_deg = float(txt) if txt is not None else 0.0
        if polarization is None:
            polarization = (
                _extract_xml_text(xmltree, "ImageFormation/TxRcvPolarizationProc") or "H:H"
            )
        noise_type_txt = _extract_xml_text(xmltree, "Radiometric/NoiseLevel/NoiseLevelType")
        if noise_type_txt is not None:
            noise_level_type = noise_type_txt.strip().upper()
        noise_poly_db = _eval_xml_poly_scp(xmltree, "Radiometric/NoiseLevel/NoisePoly")
        sigma_zero_sf = _eval_xml_poly_scp(xmltree, "Radiometric/SigmaZeroSFPoly")
    else:
        arr = np.asarray(sicd_or_image, dtype=np.complex64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Expected non-empty 2D complex image, got shape {arr.shape}")
        img = arr
        source = "ndarray"
        row_ss_m = float(1.0 if row_ss_m is None else row_ss_m)
        col_ss_m = float(1.0 if col_ss_m is None else col_ss_m)
        if row_ss_m <= 0.0 or col_ss_m <= 0.0:
            raise ValueError("row_ss_m and col_ss_m must be strictly positive")
        row_imp_resp_bw = float(
            0.8 / row_ss_m if row_imp_resp_bw is None else row_imp_resp_bw
        )
        col_imp_resp_bw = float(
            0.8 / col_ss_m if col_imp_resp_bw is None else col_imp_resp_bw
        )
        slope_ang_deg = float(0.0 if slope_ang_deg is None else slope_ang_deg)
        polarization = polarization or "H:H"
        notes.append("Bare ndarray supplied; bandwidth/slope defaulted when unspecified.")

    _ensure_nv_env()
    import fastsar.quality as fqual
    import fastsar.rgiqe as frgiqe

    pol_clean = polarization.replace(":", "").strip().upper()
    is_cross_pol = len(pol_clean) >= 2 and pol_clean[0] != pol_clean[1]
    sigma0_ref_db = -6.02 if is_cross_pol else 0.0
    bw_area = abs(
        float(row_imp_resp_bw)
        * float(col_imp_resp_bw)
        * math.cos(math.radians(float(slope_ang_deg)))
    )
    if bw_area <= 0.0:
        raise ValueError(f"Computed non-positive bandwidth area: {bw_area}")

    if snr_db is not None:
        snr_linear = float(10.0 ** (float(snr_db) / 10.0))
        snr_source = "argument"
    elif cphd_path is not None:
        import fastsar.io as fio

        cphd_file = Path(cphd_path)
        if not cphd_file.is_file():
            raise FileNotFoundError(f"CPHD file not found: {cphd_file}")
        col, cphd_meta = fio.read_cphd(str(cphd_file), meta=True)
        rad = frgiqe.Radiometry(str(cphd_file), cphd_meta, sigma0_db=sigma0_ref_db)
        ref_pt = getattr(rad, "ref_point", None)
        pts = (
            np.asarray(ref_pt, dtype=np.float64).reshape(1, 3)
            if ref_pt is not None
            else np.zeros((1, 3), dtype=np.float64)
        )
        snr_linear = float(
            np.asarray(rad.snr(pts, bw_area, samples=int(col["S"].shape[1]))).ravel()[0]
        )
        snr_source = f"cphd:{rad.level_source}"
        notes.extend(str(n) for n in getattr(rad, "notes", []))
    elif noise_poly_db is not None and noise_level_type == "ABSOLUTE":
        noise_power = float(10.0 ** (noise_poly_db / 10.0))
        sig_power = float(np.mean(np.abs(img.astype(np.complex128)) ** 2))
        if sigma_zero_sf is not None and sigma_zero_sf > 0.0:
            sig_power *= sigma_zero_sf
            noise_power *= sigma_zero_sf
        snr_linear = max(sig_power / max(noise_power, 1.0e-30) - 1.0, 1.0e-6)
        snr_source = "sicd_radiometric"
    else:
        snr_linear = _estimate_image_snr_linear(img)
        snr_source = "image_estimated_p999_over_median"
        if noise_poly_db is not None and noise_level_type != "ABSOLUTE":
            notes.append(
                f"SICD NoiseLevelType={noise_level_type!r} is not ABSOLUTE; "
                "SNR estimated from image power (mean of top 0.1% pixels / median - 1)."
            )
        else:
            notes.append(
                "SNR estimated from image power (mean of top 0.1% pixels / median - 1) "
                "because no Radiometric noise block or snr_db was provided."
            )

    snr_db_val = float(10.0 * math.log10(max(snr_linear, 1.0e-30)))
    info_density = float(bw_area * math.log2(1.0 + max(snr_linear, 0.0)))
    pred_rniirs = float(frgiqe.snr_to_rniirs(bw_area, max(snr_linear, 0.0)))
    peak_amp, sharpness, entropy, contrast = _image_metrics(img)

    pt_summary: dict[str, float | None] | None = None
    if compute_point_target and min(img.shape) >= 16:
        # fastsar.quality.point_target expects [azimuth, range]; SICD is [row=range, col=az].
        img_az_rg = np.ascontiguousarray(img.T)
        flat_peak = int(np.argmax(np.abs(img_az_rg)))
        pk_i, pk_j = (int(x) for x in np.unravel_index(flat_peak, img_az_rg.shape))
        half = min(32, pk_i, pk_j, img_az_rg.shape[0] - 1 - pk_i, img_az_rg.shape[1] - 1 - pk_j)
        if half >= 4:
            raw_pt = fqual.point_target(
                img_az_rg,
                (pk_i, pk_j),
                d_az=float(col_ss_m),
                d_rg=float(row_ss_m),
                half=half,
                up=16,
            )
            pt_summary = {k: _opt_float(v) for k, v in raw_pt.items()}

    return QualityReport(
        source=source,
        image_shape=(int(img.shape[0]), int(img.shape[1])),
        row_ss_m=float(row_ss_m),
        col_ss_m=float(col_ss_m),
        bandwidth_area_cpm2=bw_area,
        slope_ang_deg=float(slope_ang_deg),
        polarization=polarization,
        sigma0_ref_db=sigma0_ref_db,
        snr_db=snr_db_val,
        snr_source=snr_source,
        information_density=info_density,
        predicted_rniirs=pred_rniirs,
        contrast=contrast,
        entropy=entropy,
        sharpness=sharpness,
        peak_amp=peak_amp,
        point_target=pt_summary,
        notes=notes,
    )


__all__ = [
    "AutofocusMode",
    "AutofocusResult",
    "DemInput",
    "QualityReport",
    "StackProduct",
    "StackResult",
    "estimate_rgiqe",
    "run_autofocus",
    "run_process_stack",
]
