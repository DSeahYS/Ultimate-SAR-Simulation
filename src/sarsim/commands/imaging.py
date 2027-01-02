from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from sarsim.io.cphd_bus import validate_cphd, write_cphd
from sarsim.rf.channel import RFChannelEngine
from sarsim.schema.scenario import ScenarioValidationError, load_scenario
from sarsim.trajectory.airborne import AirborneSplineTrajectoryProvider
from sarsim.trajectory.spaceborne import SpaceborneTrajectoryProvider


def _parse_grid_and_spacing(
    args: argparse.Namespace,
) -> tuple[tuple[int, int] | None, tuple[float, float] | None] | None:
    grid_size: tuple[int, int] | None = None
    if args.grid_rows is not None and args.grid_cols is not None:
        grid_size = (int(args.grid_rows), int(args.grid_cols))
    elif args.grid_rows is not None or args.grid_cols is not None:
        print("ERROR: --grid-rows and --grid-cols must be supplied together", file=sys.stderr)
        return None

    pixel_spacing: tuple[float, float] | None = None
    if args.row_ss is not None and args.col_ss is not None:
        pixel_spacing = (float(args.row_ss), float(args.col_ss))
    elif args.row_ss is not None or args.col_ss is not None:
        print("ERROR: --row-ss and --col-ss must be supplied together", file=sys.stderr)
        return None
    return grid_size, pixel_spacing


def _sanitize_nonfinite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, dict):
        return {k: _sanitize_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_nonfinite(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_nonfinite(v) for v in obj]
    return obj


def cmd_form_image(args: argparse.Namespace) -> int:
    from sarsim.imaging.fastsar_backend import FastSARBackend

    scenario = None
    if args.scenario is not None:
        try:
            scenario = load_scenario(Path(args.scenario), check_paths=False)
        except ScenarioValidationError as exc:
            for field, msg in exc.errors:
                print(f"ERROR {field}: {msg}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    parsed = _parse_grid_and_spacing(args)
    if parsed is None:
        return 1
    grid_size, pixel_spacing = parsed

    try:
        imager = FastSARBackend(
            algorithm=args.algorithm,
            mode=args.mode,
            backend=str(args.backend),
            window=bool(args.window),
            require_gpu=bool(args.require_gpu),
        )
        _img, img_meta = imager.form_image_with_meta(
            scenario,
            Path(args.cphd),
            Path(args.out),
            grid_size=grid_size,
            pixel_spacing_m=pixel_spacing,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(img_meta, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from sarsim.imaging.fastsar_backend import FastSARBackend
    from sarsim.imaging.metrics import measure_ipr
    from sarsim.physics.sionna_backend import SionnaRTBackend

    try:
        spec = load_scenario(Path(args.scenario), check_paths=True)
    except ScenarioValidationError as exc:
        for field, msg in exc.errors:
            print(f"ERROR {field}: {msg}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenario_json = out_dir / "scenario.json"
    trajectory_npz = out_dir / "trajectory.npz"
    bounces_npz = out_dir / "bounces.npz"
    cphd_path = out_dir / "phase_history.cphd"
    sicd_path = out_dir / "image.sicd"
    metrics_json = out_dir / "metrics.json"

    t_start = time.perf_counter()
    scenario_json.write_text(json.dumps(spec.model_dump(mode="json"), indent=2), encoding="utf-8")

    # Stage 1: trajectory propagation.
    if spec.trajectory.type in {"spaceborne_tle", "spaceborne_kepler"}:
        platform_table = SpaceborneTrajectoryProvider().sample(spec)
    elif spec.trajectory.type == "airborne_spline":
        platform_table = AirborneSplineTrajectoryProvider().sample(spec)
    else:
        print(f"ERROR trajectory.type: unsupported {spec.trajectory.type!r}", file=sys.stderr)
        return 1
    np.savez(
        trajectory_npz,
        timestamps_s=platform_table.timestamps_s,
        arp_pos_ecef=platform_table.arp_pos_ecef,
        arp_vel_ecef=platform_table.arp_vel_ecef,
        attitude_quat=platform_table.attitude_quat,
        aim_point_ecef=platform_table.aim_point_ecef,
    )
    t_traj = time.perf_counter()

    # Stage 2: GPU PO-SBR ray tracing.
    tracer = SionnaRTBackend(
        max_bounces=int(args.max_bounces),
        rays_per_lambda=float(args.rays_per_lambda),
        max_rays=int(args.max_rays),
        range_bin_m=float(args.range_bin_m),
    )
    bounces = tracer.trace(spec, platform_table)
    hit_pos = (
        bounces.hit_pos_enu
        if bounces.hit_pos_enu is not None
        else np.zeros((bounces.pulse_idx.shape[0], 3), dtype=np.float64)
    )
    np.savez(
        bounces_npz,
        pulse_idx=bounces.pulse_idx,
        bounce_order=bounces.bounce_order,
        delay_s=bounces.delay_s,
        slant_range_m=bounces.slant_range_m,
        jones=bounces.jones,
        material_id=bounces.material_id,
        hit_pos_enu=hit_pos,
    )
    t_trace = time.perf_counter()

    # Stage 3: RF phase-history synthesis and NGA CPHD serialization.
    pol = str(args.polarization or spec.antenna.polarizations[0])
    rf_engine = RFChannelEngine(
        num_samples=args.samples,
        seed=int(args.seed),
        enable_thermal_noise=not bool(args.no_thermal_noise),
    )
    pulses = rf_engine.synthesize(spec, platform_table, bounces, polarization=pol)  # type: ignore[arg-type]
    write_cphd(
        cphd_path,
        pulses,
        collection_id=spec.name.upper()[:24],
        tx_pol=pol[0],
        rx_pol=pol[1],
    )
    cphd_errors = validate_cphd(cphd_path)
    if cphd_errors:
        print(f"ERROR CPHD validation failed: {cphd_errors}", file=sys.stderr)
        return 1
    t_rf = time.perf_counter()

    # Stage 4: FastSAR image formation, NGA SICD validation, and IPR metrics.
    parsed = _parse_grid_and_spacing(args)
    if parsed is None:
        return 1
    grid_size, pixel_spacing = parsed

    imager = FastSARBackend(
        algorithm=args.algorithm,
        mode=args.mode,
        backend=str(args.backend),
        window=bool(args.window),
        require_gpu=bool(args.require_gpu),
    )
    img_sicd, img_meta = imager.form_image_with_meta(
        spec,
        cphd_path,
        sicd_path,
        grid_size=grid_size,
        pixel_spacing_m=pixel_spacing,
    )
    t_end = time.perf_counter()

    ipr = measure_ipr(
        img_sicd,
        float(img_meta["row_ss_m"]),
        float(img_meta["col_ss_m"]),
        coherent_gain=float(img_meta["coherent_gain"]),
        expected_rcs_dbsm=args.expected_rcs_dbsm,
    )
    bounce_counts = {
        str(int(k)): int(np.sum(bounces.bounce_order == k))
        for k in np.unique(bounces.bounce_order)
    }
    payload: dict[str, Any] = {
        "scenario": spec.name,
        "polarization": pol,
        "artifacts": {
            "scenario_json": str(scenario_json),
            "trajectory_npz": str(trajectory_npz),
            "bounces_npz": str(bounces_npz),
            "phase_history_cphd": str(cphd_path),
            "image_sicd": str(sicd_path),
            "metrics_json": str(metrics_json),
        },
        "trace": {
            "variant": tracer.variant,
            "backend_used": tracer.backend_used,
            "event_count": int(bounces.pulse_idx.shape[0]),
            "bounce_counts": bounce_counts,
        },
        "cphd": {
            "shape": list(pulses.data.shape),
            "errors": cphd_errors,
        },
        "imaging": img_meta,
        "ipr": ipr.to_dict(),
        "timing_s": {
            "trajectory": round(t_traj - t_start, 4),
            "trace": round(t_trace - t_traj, 4),
            "rf_cphd": round(t_rf - t_trace, 4),
            "imaging_sicd": round(t_end - t_rf, 4),
            "total": round(t_end - t_start, 4),
        },
    }
    payload = _sanitize_nonfinite(payload)
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    metrics_json.write_text(serialized, encoding="utf-8")
    print(serialized)
    return 0


def _parse_dem_arg(raw: str | None) -> str | float | None:
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return raw


def cmd_process_stack(args: argparse.Namespace) -> int:
    from sarsim.imaging.stack import run_process_stack

    try:
        reg = None if args.register == "none" else str(args.register)
        extent: tuple[float, float] | None = None
        if args.extent is not None:
            extent = (float(args.extent[0]), float(args.extent[1]))
        res = run_process_stack(
            [Path(p) for p in args.cphds],
            Path(args.out),
            product=args.product,
            dem=_parse_dem_arg(args.dem),
            geoid=args.geoid,
            register=reg,
            troposphere=str(args.troposphere),
            spacing=args.spacing,
            extent=extent,
            backend=str(args.backend),
            precision=str(args.precision),
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def cmd_autofocus(args: argparse.Namespace) -> int:
    from sarsim.imaging.stack import run_autofocus

    parsed = _parse_grid_and_spacing(args)
    if parsed is None:
        return 1
    grid_size, pixel_spacing = parsed

    try:
        res = run_autofocus(
            Path(args.cphd),
            Path(args.out),
            mode=args.mode,
            rounds=int(args.rounds),
            grid_size=grid_size,
            pixel_spacing_m=pixel_spacing,
            window=bool(args.window),
            backend=str(args.backend),
            precision=str(args.precision),
            metrics_json=Path(args.metrics_json) if args.metrics_json is not None else None,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def cmd_quality(args: argparse.Namespace) -> int:
    from sarsim.imaging.stack import estimate_rgiqe

    try:
        report = estimate_rgiqe(
            Path(args.sicd),
            snr_db=args.snr_db,
            cphd_path=Path(args.cphd) if args.cphd is not None else None,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"source: {report.source}")
        print(f"shape: {report.image_shape[0]}x{report.image_shape[1]}")
        print(f"bandwidth_area_cpm2: {report.bandwidth_area_cpm2:.4f}")
        print(f"snr_db: {report.snr_db:.2f} ({report.snr_source})")
        print(f"information_density: {report.information_density:.4f}")
        print(f"predicted_rniirs: {report.predicted_rniirs:.3f}")
        print(
            f"contrast={report.contrast:.3f} entropy={report.entropy:.3f} "
            f"sharpness={report.sharpness:.6f}"
        )
    return 0


def cmd_exploit(args: argparse.Namespace) -> int:
    from PIL import Image

    from sarsim.imaging.exploitation import (
        compute_coherent_change_detection,
        compute_color_subaperture_image,
        compute_pauli_rgb,
        nga_density_remap,
    )
    from sarsim.io.sicd_bus import read_sicd

    try:
        sicd_path = Path(args.sicd)
        mode = str(args.mode)
        out_path = (
            Path(args.out)
            if args.out is not None
            else sicd_path.with_suffix(f".{mode}.png")
        )
        slc, _ = read_sicd(sicd_path)
        summary: dict[str, Any]
        if mode == "density":
            png_arr = nga_density_remap(slc)
            summary = {
                "mode": mode,
                "input": str(sicd_path),
                "output": str(out_path),
                "shape": list(png_arr.shape),
                "min": int(np.min(png_arr)) if png_arr.size else 0,
                "max": int(np.max(png_arr)) if png_arr.size else 0,
                "mean": round(float(np.mean(png_arr)), 3) if png_arr.size else 0.0,
            }
        elif mode == "csi":
            png_arr = compute_color_subaperture_image(slc, db_range=float(args.db_range))
            summary = {
                "mode": mode,
                "input": str(sicd_path),
                "output": str(out_path),
                "shape": list(png_arr.shape),
                "db_range": float(args.db_range),
                "channel_means": [
                    round(float(np.mean(png_arr[:, :, c])), 3) if png_arr.size else 0.0
                    for c in range(3)
                ],
            }
        elif mode == "pauli":
            if args.sicd_hv is None or args.sicd_vv is None:
                raise ValueError("--sicd-hv and --sicd-vv are required for --mode pauli")
            hv_path = Path(args.sicd_hv)
            vv_path = Path(args.sicd_vv)
            hv, _ = read_sicd(hv_path)
            vv, _ = read_sicd(vv_path)
            vh = None
            inputs = [str(sicd_path), str(hv_path), str(vv_path)]
            if args.sicd_vh is not None:
                vh_path = Path(args.sicd_vh)
                vh, _ = read_sicd(vh_path)
                inputs.append(str(vh_path))
            png_arr = compute_pauli_rgb(slc, hv, vv, db_range=float(args.db_range), vh=vh)
            summary = {
                "mode": mode,
                "inputs": inputs,
                "output": str(out_path),
                "shape": list(png_arr.shape),
                "db_range": float(args.db_range),
                "channel_means": [
                    round(float(np.mean(png_arr[:, :, c])), 3) if png_arr.size else 0.0
                    for c in range(3)
                ],
            }
        elif mode == "ccd":
            if args.sicd_sec is None:
                raise ValueError("--sicd-sec is required for --mode ccd")
            sec_path = Path(args.sicd_sec)
            slc_sec, _ = read_sicd(sec_path)
            coh, phase = compute_coherent_change_detection(
                slc, slc_sec, window_size=int(args.window_size)
            )
            png_arr = np.clip(np.round(coh * 255.0), 0.0, 255.0).astype(np.uint8)
            summary = {
                "mode": mode,
                "inputs": [str(sicd_path), str(sec_path)],
                "output": str(out_path),
                "shape": list(png_arr.shape),
                "window_size": int(args.window_size),
                "coherence_mean": round(float(np.mean(coh)), 4) if coh.size else 0.0,
                "coherence_median": round(float(np.median(coh)), 4) if coh.size else 0.0,
                "phase_mean_rad": (
                    round(
                        math.atan2(
                            float(np.mean(np.sin(phase))),
                            float(np.mean(np.cos(phase))),
                        ),
                        4,
                    )
                    if phase.size
                    else 0.0
                ),
            }
        else:
            raise ValueError(f"Unsupported exploit mode: {mode!r}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(png_arr).save(out_path)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


def register_imaging_parsers(sub: argparse._SubParsersAction[Any]) -> None:
    p_img = sub.add_parser("form-image", help="Form validated NGA SICD image from CPHD via FastSAR")
    p_img.add_argument("--cphd", required=True, help="Input .cphd file path")
    p_img.add_argument("--out", required=True, help="Output .sicd file path")
    p_img.add_argument("--scenario", default=None, help="Optional scenario YAML/JSON file")
    p_img.add_argument(
        "--algorithm",
        choices=("bp", "factorized_bp", "pfa"),
        default=None,
        help="Image formation algorithm override",
    )
    p_img.add_argument(
        "--mode",
        choices=("spotlight", "sliding_spotlight", "stripmap", "burst"),
        default=None,
        help="Collection mode metadata mapping override",
    )
    p_img.add_argument("--grid-rows", type=int, default=None, help="Output grid rows (range)")
    p_img.add_argument("--grid-cols", type=int, default=None, help="Output grid cols (azimuth)")
    p_img.add_argument("--row-ss", type=float, default=None, help="Row spacing [m]")
    p_img.add_argument("--col-ss", type=float, default=None, help="Column spacing [m]")
    p_img.add_argument("--window", action="store_true", help="Apply Taylor windowing")
    p_img.add_argument("--backend", default="auto", help="FastSAR backend (auto|cuda|cpu|jax)")
    p_img.add_argument(
        "--require-gpu", action="store_true", help="Fail instead of falling back to CPU"
    )

    p_run = sub.add_parser("run", help="Execute full 4-stage end-to-end SAR simulation pipeline")
    p_run.add_argument("--scenario", required=True, help="Path to scenario YAML/JSON file")
    p_run.add_argument("--out", required=True, help="Output directory for all stage artifacts")
    p_run.add_argument(
        "--polarization",
        choices=("HH", "HV", "VH", "VV"),
        default=None,
        help="Polarization override (defaults to first antenna polarization)",
    )
    p_run.add_argument("--samples", type=int, default=None, help="CPHD frequency sample count")
    p_run.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    p_run.add_argument("--max-bounces", type=int, default=5, help="Maximum ray bounce order")
    p_run.add_argument(
        "--rays-per-lambda", type=float, default=4.0, help="Ray spacing in rays per wavelength"
    )
    p_run.add_argument("--max-rays", type=int, default=250_000, help="Ray count cap per pulse")
    p_run.add_argument(
        "--range-bin-m", type=float, default=0.05, help="Coherent slant-range bin width [m]"
    )
    p_run.add_argument("--no-thermal-noise", action="store_true", help="Disable thermal noise")
    p_run.add_argument(
        "--algorithm",
        choices=("bp", "factorized_bp", "pfa"),
        default=None,
        help="Image formation algorithm override",
    )
    p_run.add_argument(
        "--mode",
        choices=("spotlight", "sliding_spotlight", "stripmap", "burst"),
        default=None,
        help="Collection mode override",
    )
    p_run.add_argument("--grid-rows", type=int, default=None, help="Output grid rows (range)")
    p_run.add_argument("--grid-cols", type=int, default=None, help="Output grid cols (azimuth)")
    p_run.add_argument("--row-ss", type=float, default=None, help="Row spacing [m]")
    p_run.add_argument("--col-ss", type=float, default=None, help="Column spacing [m]")
    p_run.add_argument("--window", action="store_true", help="Apply Taylor windowing")
    p_run.add_argument("--backend", default="auto", help="FastSAR backend (auto|cuda|cpu|jax)")
    p_run.add_argument(
        "--require-gpu", action="store_true", help="Fail instead of falling back to CPU"
    )
    p_run.add_argument(
        "--expected-rcs-dbsm",
        type=float,
        default=None,
        help="Optional analytical reference RCS [dBsm] for metrics.json error reporting",
    )

    p_stk = sub.add_parser(
        "process-stack",
        help="Process multi-pass CPHD stack via native FastSAR 1.0.1 process_stack",
    )
    p_stk.add_argument("--cphds", nargs="+", required=True, help="Two or more input .cphd paths")
    p_stk.add_argument("--out", required=True, help="Output directory for stack product artifacts")
    p_stk.add_argument(
        "--product",
        choices=("mean", "coherence", "change", "interferogram", "coherent_sum"),
        default="mean",
        help="Stack product type",
    )
    p_stk.add_argument(
        "--dem",
        default=None,
        help="Optional DEM GeoTIFF path or constant ellipsoid height [m] (interferogram only)",
    )
    p_stk.add_argument(
        "--geoid",
        type=float,
        default=None,
        help="Optional geoid undulation [m] added to DEM heights",
    )
    p_stk.add_argument("--spacing", type=float, default=None, help="Output pixel spacing [m]")
    p_stk.add_argument(
        "--extent",
        type=float,
        nargs=2,
        default=None,
        metavar=("X_M", "Y_M"),
        help="Optional scene extent [m] (across, along LOS)",
    )
    p_stk.add_argument(
        "--register",
        choices=("fourier", "reform", "none"),
        default="fourier",
        help="Co-registration method",
    )
    p_stk.add_argument(
        "--troposphere",
        default="auto",
        help="Troposphere correction mode forwarded to FastSAR",
    )
    p_stk.add_argument("--backend", default="auto", help="FastSAR backend (auto|cuda|cpu|jax)")
    p_stk.add_argument(
        "--precision",
        choices=("float32", "float64"),
        default="float32",
        help="FastSAR formation precision",
    )

    p_af = sub.add_parser(
        "autofocus",
        help="Run native FastSAR 1.0.1 autofocus on a CPHD and write a validated SICD",
    )
    p_af.add_argument("--cphd", required=True, help="Input .cphd file path")
    p_af.add_argument("--out", required=True, help="Output focused .sicd file path")
    p_af.add_argument("--metrics-json", default=None, help="Optional JSON path for focus metrics")
    p_af.add_argument(
        "--mode",
        choices=("pga_cphd", "quadratic", "pga", "spatially_variant", "spatially_variant_pga"),
        default="pga_cphd",
        help="Autofocus mode",
    )
    p_af.add_argument("--rounds", type=int, default=2, help="Number of PGA CPHD rounds")
    p_af.add_argument("--grid-rows", type=int, default=None, help="Output grid rows (range)")
    p_af.add_argument("--grid-cols", type=int, default=None, help="Output grid cols (azimuth)")
    p_af.add_argument("--row-ss", type=float, default=None, help="Row spacing [m]")
    p_af.add_argument("--col-ss", type=float, default=None, help="Column spacing [m]")
    p_af.add_argument("--window", action="store_true", help="Apply Taylor windowing")
    p_af.add_argument("--backend", default="auto", help="FastSAR backend (auto|cuda|cpu|jax)")
    p_af.add_argument(
        "--precision",
        choices=("float32", "float64"),
        default="float32",
        help="FastSAR formation precision",
    )

    p_q = sub.add_parser(
        "quality",
        help="Compute RGIQE / RNIIRS quality telemetry on a SICD via FastSAR 1.0.1",
    )
    p_q.add_argument("--sicd", required=True, help="Input .sicd file path")
    p_q.add_argument("--snr-db", type=float, default=None, help="Optional explicit SNR [dB]")
    p_q.add_argument("--cphd", default=None, help="Optional source .cphd for Radiometry SNR")
    p_q.add_argument("--json", action="store_true", help="Emit JSON report")

    p_exp = sub.add_parser(
        "exploit",
        help="Render SAR exploitation PNGs (density, CSI, Pauli, CCD) from SICD inputs",
    )
    p_exp.add_argument("--sicd", required=True, help="Primary input .sicd path (HH for pauli)")
    p_exp.add_argument(
        "--mode",
        required=True,
        choices=("density", "csi", "pauli", "ccd"),
        help="Exploitation product mode",
    )
    p_exp.add_argument("--sicd-hv", default=None, help="HV .sicd path (required for pauli)")
    p_exp.add_argument("--sicd-vv", default=None, help="VV .sicd path (required for pauli)")
    p_exp.add_argument("--sicd-vh", default=None, help="Optional VH .sicd path for pauli")
    p_exp.add_argument("--sicd-sec", default=None, help="Secondary .sicd path (required for ccd)")
    p_exp.add_argument("--db-range", type=float, default=45.0, help="Display dynamic range [dB]")
    p_exp.add_argument("--window-size", type=int, default=5, help="CCD boxcar window size [px]")
    p_exp.add_argument("--out", default=None, help="Output PNG path")
