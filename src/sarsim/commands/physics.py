from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from sarsim.contracts.types import PlatformStateTable
from sarsim.scene.loader import load_scene_mesh
from sarsim.scene.materials import get_material
from sarsim.schema.scenario import ScenarioValidationError, load_scenario
from sarsim.trajectory.airborne import AirborneSplineTrajectoryProvider
from sarsim.trajectory.spaceborne import SpaceborneTrajectoryProvider


def cmd_trace(args: argparse.Namespace) -> int:
    from sarsim.physics.sionna_backend import SionnaRTBackend

    try:
        spec = load_scenario(Path(args.scenario), check_paths=True)
    except ScenarioValidationError as exc:
        for field, msg in exc.errors:
            print(f"ERROR {field}: {msg}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        if args.trajectory is not None:
            with np.load(Path(args.trajectory)) as npz:
                platform_table = PlatformStateTable(
                    timestamps_s=np.asarray(npz["timestamps_s"], dtype=np.float64),
                    arp_pos_ecef=np.asarray(npz["arp_pos_ecef"], dtype=np.float64),
                    arp_vel_ecef=np.asarray(npz["arp_vel_ecef"], dtype=np.float64),
                    attitude_quat=np.asarray(npz["attitude_quat"], dtype=np.float64),
                    aim_point_ecef=np.asarray(npz["aim_point_ecef"], dtype=np.float64),
                )
        elif spec.trajectory.type in {"spaceborne_tle", "spaceborne_kepler"}:
            platform_table = SpaceborneTrajectoryProvider().sample(spec)
        elif spec.trajectory.type == "airborne_spline":
            platform_table = AirborneSplineTrajectoryProvider().sample(spec)
        else:
            print(f"ERROR trajectory.type: unsupported {spec.trajectory.type!r}", file=sys.stderr)
            return 1

        t0 = time.perf_counter()
        backend = SionnaRTBackend(
            max_bounces=args.max_bounces,
            rays_per_lambda=args.rays_per_lambda,
            max_rays=args.max_rays,
            range_bin_m=args.range_bin_m,
        )
        bounces = backend.trace(spec, platform_table)
        elapsed_s = time.perf_counter() - t0

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        hit_pos = (
            bounces.hit_pos_enu
            if bounces.hit_pos_enu is not None
            else np.zeros((bounces.pulse_idx.shape[0], 3), dtype=np.float64)
        )
        np.savez(
            out_path,
            pulse_idx=bounces.pulse_idx,
            bounce_order=bounces.bounce_order,
            delay_s=bounces.delay_s,
            slant_range_m=bounces.slant_range_m,
            jones=bounces.jones,
            material_id=bounces.material_id,
            hit_pos_enu=hit_pos,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    bounce_counts = {
        str(int(k)): int(np.sum(bounces.bounce_order == k))
        for k in np.unique(bounces.bounce_order)
    }
    n_pulses = int(platform_table.timestamps_s.shape[0])
    summary = {
        "out": str(out_path),
        "variant": backend.variant,
        "backend_used": backend.backend_used,
        "pulse_count": n_pulses,
        "event_count": int(bounces.pulse_idx.shape[0]),
        "bounce_counts": bounce_counts,
        "elapsed_s": round(elapsed_s, 4),
        "pulses_per_s": round(n_pulses / max(elapsed_s, 1.0e-9), 2),
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_benchmark_rcs(args: argparse.Namespace) -> int:
    from sarsim.physics.analytical import (
        C0,
        dihedral_rcs_m2,
        flat_plate_rcs_m2,
        rcs_to_dbsm,
        trihedral_rcs_m2,
    )
    from sarsim.physics.sionna_backend import (
        SionnaRTBackend,
        build_triangle_set_from_mesh,
        coherent_jones_sum,
    )

    try:
        freq_hz = float(args.freq_ghz) * 1.0e9
        wl = C0 / freq_hz
        pec = get_material("pec")
        bench_dir = Path(__file__).resolve().parents[3] / "fixtures" / "benchmarks"
        targets = ["flat_plate", "dihedral", "trihedral"] if args.target == "all" else [args.target]

        backend = SionnaRTBackend(
            max_bounces=3,
            rays_per_lambda=args.rays_per_lambda,
            max_rays=args.max_rays,
            range_bin_m=0.05,
        )
        specs: dict[str, tuple[str, np.ndarray, np.ndarray, int, float, float]] = {
            "flat_plate": (
                "flat_plate_1m.obj",
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                1,
                flat_plate_rcs_m2(1.0, 1.0, wl),
                1.5,
            ),
            "dihedral": (
                "dihedral_1m.obj",
                np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0),
                np.array([0.25, 0.25, 0.0], dtype=np.float64),
                2,
                dihedral_rcs_m2(1.0, 1.0, wl),
                2.5,
            ),
            "trihedral": (
                "trihedral_1m.obj",
                np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0),
                np.array([0.25, 0.25, 0.25], dtype=np.float64),
                3,
                trihedral_rcs_m2(1.0, wl),
                2.5,
            ),
        }

        results: dict[str, Any] = {}
        all_ok = True
        for name in targets:
            fname, u_hat, center, order, th_m2, tol_db = specs[name]
            mesh = load_scene_mesh(bench_dir / fname)
            scene = build_triangle_set_from_mesh(mesh.vertices, mesh.faces, pec)
            t0 = time.perf_counter()
            bounces = backend.trace_local_scene(
                scene=scene,
                arp_enu=(1000.0 * u_hat + center)[np.newaxis, :],
                freq_hz=freq_hz,
                scene_center=center,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            s_mat = coherent_jones_sum(bounces, freq_hz, pulse_idx=0, bounce_order=order)
            meas_hh = rcs_to_dbsm(float(abs(s_mat[0, 0]) ** 2))
            meas_vv = rcs_to_dbsm(float(abs(s_mat[1, 1]) ** 2))
            th_dbsm = rcs_to_dbsm(th_m2)
            err_hh = meas_hh - th_dbsm
            err_vv = meas_vv - th_dbsm
            ok = abs(err_hh) <= tol_db and abs(err_vv) <= tol_db
            all_ok = all_ok and ok
            results[name] = {
                "bounce_order": order,
                "analytical_dbsm": round(th_dbsm, 3),
                "measured_hh_dbsm": round(meas_hh, 3),
                "measured_vv_dbsm": round(meas_vv, 3),
                "error_hh_db": round(err_hh, 3),
                "error_vv_db": round(err_vv, 3),
                "tolerance_db": tol_db,
                "elapsed_ms": round(elapsed_ms, 2),
                "pass": ok,
            }
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    payload = {
        "variant": backend.variant,
        "backend_used": backend.backend_used,
        "freq_ghz": float(args.freq_ghz),
        "rays_per_lambda": float(args.rays_per_lambda),
        "targets": results,
        "all_pass": all_ok,
    }
    print(json.dumps(payload, indent=2))
    return 0 if all_ok else 1


def register_physics_parsers(sub: argparse._SubParsersAction[Any]) -> None:
    p_trace = sub.add_parser("trace", help="Run GPU PO-SBR ray tracing on a scenario")
    p_trace.add_argument("--scenario", required=True, help="Path to scenario YAML/JSON file")
    p_trace.add_argument("--out", required=True, help="Output .npz path for BounceEventTable")
    p_trace.add_argument(
        "--trajectory",
        default=None,
        help="Optional precomputed trajectory .npz from generate-trajectory",
    )
    p_trace.add_argument("--max-bounces", type=int, default=5, help="Maximum ray bounce order")
    p_trace.add_argument(
        "--rays-per-lambda", type=float, default=4.0, help="Ray spacing in rays per wavelength"
    )
    p_trace.add_argument("--max-rays", type=int, default=250_000, help="Ray count cap per pulse")
    p_trace.add_argument(
        "--range-bin-m", type=float, default=0.05, help="Coherent slant-range bin width [m]"
    )

    p_bench = sub.add_parser("benchmark-rcs", help="Run canonical 1 m analytical RCS benchmarks")
    p_bench.add_argument(
        "--target",
        choices=("flat_plate", "dihedral", "trihedral", "all"),
        default="all",
        help="Benchmark target selector",
    )
    p_bench.add_argument("--freq-ghz", type=float, default=10.0, help="Carrier frequency [GHz]")
    p_bench.add_argument(
        "--rays-per-lambda", type=float, default=5.0, help="Ray spacing in rays per wavelength"
    )
    p_bench.add_argument("--max-rays", type=int, default=250_000, help="Ray count cap per pulse")
