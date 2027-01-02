"""Isolated subprocess runner for FastAPI simulation jobs.

Executes the 4-stage ``sarsim`` pipeline (trajectory -> trace -> rf -> imaging)
with ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` and atomically updates
``status.json`` between stages so ``GET /api/runs/{run_id}`` reports live state.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _infer_expected_rcs_dbsm(scenario_assets: list[Any], freq_hz: float) -> float | None:
    from sarsim.physics.analytical import (
        C0,
        dihedral_rcs_m2,
        flat_plate_rcs_m2,
        rcs_to_dbsm,
        trihedral_rcs_m2,
    )

    if len(scenario_assets) != 1:
        return None
    asset_name = Path(scenario_assets[0].path).name.lower()
    wl = C0 / freq_hz
    if asset_name == "trihedral_1m.obj":
        return float(rcs_to_dbsm(trihedral_rcs_m2(1.0, wl)))
    if asset_name == "dihedral_1m.obj":
        return float(rcs_to_dbsm(dihedral_rcs_m2(1.0, 1.0, wl)))
    if asset_name == "flat_plate_1m.obj":
        return float(rcs_to_dbsm(flat_plate_rcs_m2(1.0, 1.0, wl)))
    return None


def _sanitize_float(value: Any, ndigits: int | None = None) -> float | None:
    if value is None:
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    if ndigits is not None:
        f = round(f, ndigits)
    return 0.0 if f == 0.0 else f


def _downsample_cut(
    axis: np.ndarray,
    db: np.ndarray,
    max_pts: int = 161,
) -> tuple[list[float | None], list[float | None]]:
    n = int(axis.shape[0])
    if n <= max_pts:
        return (
            [_sanitize_float(x, 5) for x in axis],
            [_sanitize_float(y, 3) for y in db],
        )
    peak_idx = int(np.argmin(np.abs(axis)))
    idxs = np.unique(
        np.concatenate([np.linspace(0, n - 1, max_pts - 1, dtype=int), np.array([peak_idx])])
    )
    return (
        [_sanitize_float(x, 5) for x in axis[idxs]],
        [_sanitize_float(y, 3) for y in db[idxs]],
    )


def _compute_geometry_summary(
    platform_table: Any,
    *,
    center_freq_hz: float,
    bandwidth_hz: float,
) -> dict[str, float | None]:
    from sarsim.physics.analytical import C0
    from sarsim.trajectory._frames import ecef_to_geodetic, enu_basis

    arp_all = np.asarray(platform_table.arp_pos_ecef, dtype=np.float64)
    vel_all = np.asarray(platform_table.arp_vel_ecef, dtype=np.float64)
    aim_raw = np.asarray(platform_table.aim_point_ecef, dtype=np.float64)
    mid = arp_all.shape[0] // 2
    arp_mid = arp_all[mid]
    vel_mid = vel_all[mid]
    aim_mid = aim_raw if aim_raw.ndim == 1 else aim_raw[mid]

    aim_lat, aim_lon, _aim_alt = ecef_to_geodetic(aim_mid)
    up_aim = enu_basis(float(aim_lat), float(aim_lon))[:, 2]
    vec_to_arp = arp_mid - aim_mid
    slant_range_m = float(np.linalg.norm(vec_to_arp))
    if slant_range_m > 0.0:
        u_to_arp = vec_to_arp / slant_range_m
        grazing_rad = math.asin(float(np.clip(np.dot(u_to_arp, up_aim), -1.0, 1.0)))
        grazing_deg = math.degrees(grazing_rad)
        incidence_deg = 90.0 - grazing_deg
    else:
        grazing_rad = 0.0
        grazing_deg = 0.0
        incidence_deg = 90.0

    los_mid = -vec_to_arp
    v_norm = float(np.linalg.norm(vel_mid))
    if slant_range_m > 0.0 and v_norm > 0.0:
        cos_theta = float(np.clip(np.dot(vel_mid / v_norm, los_mid / slant_range_m), -1.0, 1.0))
        squint_deg = 90.0 - math.degrees(math.acos(cos_theta))
    else:
        squint_deg = 0.0

    if arp_all.shape[0] >= 2:
        u0 = arp_all[0] - aim_mid
        u1 = arp_all[-1] - aim_mid
        n0, n1 = float(np.linalg.norm(u0)), float(np.linalg.norm(u1))
        if n0 > 0.0 and n1 > 0.0:
            aperture_angle_rad = math.acos(float(np.clip(np.dot(u0 / n0, u1 / n1), -1.0, 1.0)))
        else:
            aperture_angle_rad = 0.0
    else:
        aperture_angle_rad = 0.0

    wl_m = C0 / max(center_freq_hz, 1.0e-6)
    theo_rg_res_m = (0.886 * C0) / (
        2.0 * max(bandwidth_hz, 1.0e-6) * max(math.cos(grazing_rad), 1.0e-6)
    )
    theo_az_res_m = (0.886 * wl_m) / (2.0 * max(aperture_angle_rad, 1.0e-6))
    return {
        "grazing_deg": _sanitize_float(grazing_deg, 3),
        "incidence_deg": _sanitize_float(incidence_deg, 3),
        "squint_deg": _sanitize_float(squint_deg, 3),
        "slant_range_m": _sanitize_float(slant_range_m, 3),
        "theoretical_range_res_m": _sanitize_float(theo_rg_res_m, 5),
        "theoretical_az_res_m": _sanitize_float(theo_az_res_m, 5),
    }


def _run_job(run_dir: Path) -> int:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from sarsim.api.app import compute_bounce_layers, render_sicd_preview_png
    from sarsim.imaging.fastsar_backend import FastSARBackend
    from sarsim.imaging.metrics import extract_ipr_cuts, measure_ipr
    from sarsim.imaging.stack import estimate_rgiqe, run_autofocus
    from sarsim.io.cphd_bus import validate_cphd, write_cphd
    from sarsim.io.sicd_bus import read_sicd
    from sarsim.physics.sionna_backend import SionnaRTBackend
    from sarsim.rf.channel import RFChannelEngine
    from sarsim.schema.scenario import load_scenario
    from sarsim.trajectory.airborne import AirborneSplineTrajectoryProvider
    from sarsim.trajectory.spaceborne import SpaceborneTrajectoryProvider

    scenario_path = run_dir / "scenario.json"
    options_path = run_dir / "run_options.json"
    status_path = run_dir / "status.json"
    trajectory_npz = run_dir / "trajectory.npz"
    bounces_npz = run_dir / "bounces.npz"
    cphd_path = run_dir / "phase_history.cphd"
    sicd_path = run_dir / "image.sicd"
    metrics_path = run_dir / "metrics.json"

    options: dict[str, Any] = (
        json.loads(options_path.read_text(encoding="utf-8")) if options_path.exists() else {}
    )

    t0 = time.perf_counter()
    started_at = _utc_now()
    timings: dict[str, float] = {}
    bounce_counts: dict[str, int] = {}

    def set_status(state: str, error: str | None = None, elapsed_s: float | None = None) -> None:
        payload: dict[str, Any] = {
            "run_id": run_dir.name,
            "state": state,
            "started_at": started_at,
            "updated_at": _utc_now(),
            "elapsed_s": round(time.perf_counter() - t0, 4) if elapsed_s is None else elapsed_s,
            "stage_timings_s": timings,
            "bounce_counts": bounce_counts,
            "error": error,
        }
        _atomic_write_json(status_path, payload)

    try:
        spec = load_scenario(scenario_path, check_paths=True)

        # Stage 1: trajectory + PO-SBR trace.
        set_status("trace")
        t_traj0 = time.perf_counter()
        if spec.trajectory.type in {"spaceborne_tle", "spaceborne_kepler"}:
            platform_table = SpaceborneTrajectoryProvider().sample(spec)
        elif spec.trajectory.type == "airborne_spline":
            platform_table = AirborneSplineTrajectoryProvider().sample(spec)
        else:
            raise ValueError(f"Unsupported trajectory type: {spec.trajectory.type!r}")
        np.savez(
            trajectory_npz,
            timestamps_s=platform_table.timestamps_s,
            arp_pos_ecef=platform_table.arp_pos_ecef,
            arp_vel_ecef=platform_table.arp_vel_ecef,
            attitude_quat=platform_table.attitude_quat,
            aim_point_ecef=platform_table.aim_point_ecef,
        )
        t_traj1 = time.perf_counter()
        timings["trajectory"] = round(t_traj1 - t_traj0, 4)

        tracer = SionnaRTBackend(
            max_bounces=int(options.get("max_bounces", 5)),
            rays_per_lambda=float(options.get("rays_per_lambda", 4.0)),
            max_rays=int(options.get("max_rays", 250_000)),
            range_bin_m=float(options.get("range_bin_m", 0.05)),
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
        bounce_counts = {
            str(int(k)): int(np.sum(bounces.bounce_order == k))
            for k in np.unique(bounces.bounce_order)
        }
        t_trace1 = time.perf_counter()
        timings["trace"] = round(t_trace1 - t_traj1, 4)

        # Stage 2: RF synthesis + CPHD serialization.
        set_status("rf")
        pol = str(options.get("polarization") or spec.antenna.polarizations[0]).upper()
        quad_pol = bool(options.get("quad_pol", False))
        autofocus_enabled = bool(options.get("autofocus", False))
        samples_opt = options.get("samples")
        num_samples = int(samples_opt) if samples_opt is not None else None
        rf_engine = RFChannelEngine(
            num_samples=num_samples,
            seed=int(options.get("seed", 0)),
            enable_thermal_noise=bool(options.get("thermal_noise", True)),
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
            raise RuntimeError(f"CPHD validation failed: {cphd_errors}")
        t_rf1 = time.perf_counter()
        timings["rf_cphd"] = round(t_rf1 - t_trace1, 4)

        # Stage 3: FastSAR image formation + optional quad-pol/autofocus + SICD + IPR metrics.
        set_status("imaging")
        use_window = bool(options.get("window", False))
        imager_backend = str(options.get("backend", "auto"))
        imager = FastSARBackend(
            algorithm=options.get("algorithm") or spec.processing.algorithm,
            mode=options.get("mode") or spec.processing.mode,
            backend=imager_backend,
            window=use_window,
            require_gpu=bool(options.get("require_gpu", False)),
        )
        img_sicd, img_meta = imager.form_image_with_meta(spec, cphd_path, sicd_path)
        t_img1 = time.perf_counter()
        timings["imaging_sicd"] = round(t_img1 - t_rf1, 4)

        artifacts: dict[str, str] = {
            "scenario_json": str(scenario_path),
            "trajectory_npz": str(trajectory_npz),
            "bounces_npz": str(bounces_npz),
            "phase_history_cphd": str(cphd_path),
            "image_sicd": str(sicd_path),
            "metrics_json": str(metrics_path),
        }

        if quad_pol:
            t_qp0 = time.perf_counter()
            for aux_pol in ("HV", "VV"):
                aux_key = aux_pol.lower()
                aux_cphd = run_dir / f"phase_history_{aux_key}.cphd"
                aux_sicd = run_dir / f"image_{aux_key}.sicd"
                aux_pulses = rf_engine.synthesize(
                    spec, platform_table, bounces, polarization=aux_pol
                )
                write_cphd(
                    aux_cphd,
                    aux_pulses,
                    collection_id=spec.name.upper()[:24],
                    tx_pol=aux_pol[0],
                    rx_pol=aux_pol[1],
                )
                aux_errors = validate_cphd(aux_cphd)
                if aux_errors:
                    raise RuntimeError(f"CPHD validation failed for {aux_pol}: {aux_errors}")
                imager.form_image_with_meta(spec, aux_cphd, aux_sicd)
                artifacts[f"phase_history_{aux_key}_cphd"] = str(aux_cphd)
                artifacts[f"image_{aux_key}_sicd"] = str(aux_sicd)
            timings["quad_pol"] = round(time.perf_counter() - t_qp0, 4)

        autofocus_summary: dict[str, float | None] | None = None
        if autofocus_enabled:
            t_af0 = time.perf_counter()
            af_res = run_autofocus(
                cphd_path,
                sicd_path,
                mode="pga_cphd",
                grid_size=(int(spec.processing.grid_size[0]), int(spec.processing.grid_size[1])),
                pixel_spacing_m=(
                    float(spec.processing.pixel_spacing_m[0]),
                    float(spec.processing.pixel_spacing_m[1]),
                ),
                window=use_window,
                backend=imager_backend,
            )
            img_sicd, _ = read_sicd(sicd_path)
            autofocus_summary = {
                "phase_error_rms_rad": _sanitize_float(af_res.phase_error_rms_rad, 6),
                "pslr_before_db": _sanitize_float(af_res.pslr_before_db, 4),
                "pslr_after_db": _sanitize_float(af_res.pslr_after_db, 4),
                "sharpness_before": _sanitize_float(af_res.sharpness_before, 8),
                "sharpness_after": _sanitize_float(af_res.sharpness_after, 8),
            }
            timings["autofocus"] = round(time.perf_counter() - t_af0, 4)

        expected_rcs = options.get("expected_rcs_dbsm")
        if expected_rcs is None:
            expected_rcs = _infer_expected_rcs_dbsm(
                spec.scene.assets, float(spec.waveform.center_freq_hz)
            )
        row_ss_m = float(img_meta["row_ss_m"])
        col_ss_m = float(img_meta["col_ss_m"])
        ipr = measure_ipr(
            img_sicd,
            row_ss_m,
            col_ss_m,
            coherent_gain=float(img_meta["coherent_gain"]),
            expected_rcs_dbsm=float(expected_rcs) if expected_rcs is not None else None,
        )
        ipr_dict = ipr.to_dict()
        for key, val in list(ipr_dict.items()):
            if isinstance(val, float) and not math.isfinite(val):
                ipr_dict[key] = None

        ipr_cuts_summary: dict[str, Any] | None = None
        try:
            cuts = extract_ipr_cuts(
                img_sicd, row_ss_m, col_ss_m, half_window=32, oversample=8
            )
            rg_axis, rg_db = _downsample_cut(cuts.range_axis_m, cuts.range_db)
            az_axis, az_db = _downsample_cut(cuts.az_axis_m, cuts.az_db)
            ipr_cuts_summary = {
                "peak_row": _sanitize_float(cuts.peak_row, 4),
                "peak_col": _sanitize_float(cuts.peak_col, 4),
                "range_axis_m": rg_axis,
                "range_db": rg_db,
                "az_axis_m": az_axis,
                "az_db": az_db,
            }
        except ValueError:
            ipr_cuts_summary = None

        rgiqe_summary: dict[str, float | None] | None = None
        rgiqe_note: str | None = None
        try:
            qrep = estimate_rgiqe(sicd_path, compute_point_target=False)
            rgiqe_summary = {
                "predicted_rniirs": _sanitize_float(qrep.predicted_rniirs, 4),
                "information_density": _sanitize_float(qrep.information_density, 4),
                "snr_db": _sanitize_float(qrep.snr_db, 4),
                "bandwidth_area_cpm2": _sanitize_float(qrep.bandwidth_area_cpm2, 6),
            }
        except Exception as exc:
            rgiqe_summary = None
            rgiqe_note = f"{type(exc).__name__}: {exc}"

        geometry_summary = _compute_geometry_summary(
            platform_table,
            center_freq_hz=float(img_meta.get("center_freq_hz") or spec.waveform.center_freq_hz),
            bandwidth_hz=float(img_meta.get("bandwidth_hz") or spec.waveform.bandwidth_hz),
        )

        metrics_payload: dict[str, Any] = {
            "scenario": spec.name,
            "polarization": pol,
            "quad_pol": quad_pol,
            "artifacts": artifacts,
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
            "ipr": ipr_dict,
            "ipr_cuts": ipr_cuts_summary,
            "rgiqe": rgiqe_summary,
            "geometry": geometry_summary,
            "timing_s": timings,
        }
        if autofocus_summary is not None:
            metrics_payload["autofocus"] = autofocus_summary
        if rgiqe_note is not None:
            metrics_payload["rgiqe_note"] = rgiqe_note
        _atomic_write_json(metrics_path, metrics_payload)

        t_prev0 = time.perf_counter()
        compute_bounce_layers(run_dir, polarization=pol)
        render_sicd_preview_png(run_dir, colormap="inferno", size=1024, db_range=45.0)
        t_end = time.perf_counter()
        timings["preview"] = round(t_end - t_prev0, 4)
        total_elapsed = round(t_end - t0, 4)
        timings["total"] = total_elapsed
        _atomic_write_json(metrics_path, metrics_payload)
        set_status("done", elapsed_s=total_elapsed)
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        tb_path = run_dir / "error.log"
        tb_path.write_text(traceback.format_exc(), encoding="utf-8")
        set_status("error", error=err_msg)
        print(err_msg, file=sys.stderr)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Background worker for sarsim API runs")
    parser.add_argument("--run-dir", required=True, help="Run directory containing scenario.json")
    args = parser.parse_args()
    return _run_job(Path(args.run_dir))


if __name__ == "__main__":
    raise SystemExit(main())
