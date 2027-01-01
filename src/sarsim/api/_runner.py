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


def _run_job(run_dir: Path) -> int:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from sarsim.api.app import compute_bounce_layers, render_sicd_preview_png
    from sarsim.imaging.fastsar_backend import FastSARBackend
    from sarsim.imaging.metrics import measure_ipr
    from sarsim.io.cphd_bus import validate_cphd, write_cphd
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

    def set_status(state: str, error: str | None = None) -> None:
        payload: dict[str, Any] = {
            "run_id": run_dir.name,
            "state": state,
            "started_at": started_at,
            "updated_at": _utc_now(),
            "elapsed_s": round(time.perf_counter() - t0, 4),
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
        pol = str(options.get("polarization") or spec.antenna.polarizations[0])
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

        # Stage 3: FastSAR image formation + SICD + IPR metrics.
        set_status("imaging")
        imager = FastSARBackend(
            algorithm=options.get("algorithm") or spec.processing.algorithm,
            mode=options.get("mode") or spec.processing.mode,
            backend=str(options.get("backend", "auto")),
            window=bool(options.get("window", False)),
            require_gpu=bool(options.get("require_gpu", False)),
        )
        img_sicd, img_meta = imager.form_image_with_meta(spec, cphd_path, sicd_path)
        expected_rcs = options.get("expected_rcs_dbsm")
        if expected_rcs is None:
            expected_rcs = _infer_expected_rcs_dbsm(
                spec.scene.assets, float(spec.waveform.center_freq_hz)
            )
        ipr = measure_ipr(
            img_sicd,
            float(img_meta["row_ss_m"]),
            float(img_meta["col_ss_m"]),
            coherent_gain=float(img_meta["coherent_gain"]),
            expected_rcs_dbsm=float(expected_rcs) if expected_rcs is not None else None,
        )
        ipr_dict = ipr.to_dict()
        for key, val in list(ipr_dict.items()):
            if isinstance(val, float) and not math.isfinite(val):
                ipr_dict[key] = None
        t_img1 = time.perf_counter()
        timings["imaging_sicd"] = round(t_img1 - t_rf1, 4)
        timings["total"] = round(t_img1 - t0, 4)

        metrics_payload: dict[str, Any] = {
            "scenario": spec.name,
            "polarization": pol,
            "artifacts": {
                "scenario_json": str(scenario_path),
                "trajectory_npz": str(trajectory_npz),
                "bounces_npz": str(bounces_npz),
                "phase_history_cphd": str(cphd_path),
                "image_sicd": str(sicd_path),
                "metrics_json": str(metrics_path),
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
            "ipr": ipr_dict,
            "timing_s": timings,
        }
        _atomic_write_json(metrics_path, metrics_payload)

        # Warm preview and bounce-layer caches before marking done.
        compute_bounce_layers(run_dir, polarization=pol)
        render_sicd_preview_png(run_dir, colormap="inferno", size=1024, db_range=45.0)
        set_status("done")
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
