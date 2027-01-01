from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sarkit.wgs84 as wgs84
from sarpy.io.complex.converter import open_complex
from sarpy.io.phase_history.converter import open_phase_history

from sarsim.contracts.types import ComplexPulseMatrix
from sarsim.io.cphd_bus import read_cphd, validate_cphd, write_cphd
from sarsim.io.sicd_bus import read_sicd, validate_sicd, write_sicd
from sarsim.scene.loader import (
    check_outward_normals_z,
    compute_face_normals,
    load_scene_mesh,
    save_mesh_obj,
)
from sarsim.scene.materials import get_material
from sarsim.scene.roughen import roughen_mesh
from sarsim.schema.scenario import ScenarioValidationError, load_scenario
from sarsim.trajectory._frames import ecef_to_geodetic
from sarsim.trajectory.airborne import AirborneSplineTrajectoryProvider
from sarsim.trajectory.spaceborne import SpaceborneTrajectoryProvider

OPTIONAL_BACKENDS = ("sionna.rt", "fastsar", "isce3")


def _probe_module(module_name: str) -> str:
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return "NOT_INSTALLED"
    return str(getattr(mod, "__version__", "INSTALLED"))


def _probe_gpu() -> str:
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi is None:
        return "NOT_FOUND"
    proc = subprocess.run(
        [nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return f"ERROR ({proc.stderr.strip() or proc.returncode})"
    return proc.stdout.strip() or "UNKNOWN"


def _cmd_doctor() -> int:
    print(f"python: {platform.python_version()} ({sys.executable})")
    print(f"gpu: {_probe_gpu()}")
    for pkg in ("sarkit", "sarpy"):
        print(f"{pkg}: {_probe_module(pkg)}")
    for opt in OPTIONAL_BACKENDS:
        print(f"{opt}: {_probe_module(opt)}")
    return 0


def _cmd_validate_scenario(args: argparse.Namespace) -> int:
    try:
        spec = load_scenario(Path(args.scenario), check_paths=not args.no_check_paths)
    except ScenarioValidationError as exc:
        for field, msg in exc.errors:
            print(f"ERROR {field}: {msg}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR scenario: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(spec.model_dump(mode="json"), indent=2))
    return 0


def _make_synthetic_pulses(n_pulses: int, n_samples: int) -> ComplexPulseMatrix:
    srp_llh = np.array([37.0, -122.0, 0.0], dtype=np.float64)
    srp_ecf = np.asarray(wgs84.geodetic_to_cartesian(srp_llh), dtype=np.float64)
    east = np.asarray(wgs84.east(srp_llh), dtype=np.float64)
    north = np.asarray(wgs84.north(srp_llh), dtype=np.float64)
    up = np.asarray(wgs84.up(srp_llh), dtype=np.float64)

    timestamps = np.linspace(0.0, max(n_pulses - 1, 1) * 1e-3, n_pulses, dtype=np.float64)
    los_offset = 10_000.0 * (-np.cos(np.deg2rad(45.0)) * north + np.sin(np.deg2rad(45.0)) * up)
    arp_base = srp_ecf + los_offset
    arp_vel = np.broadcast_to(100.0 * east[np.newaxis, :], (n_pulses, 3)).copy()
    dt = (timestamps - timestamps[n_pulses // 2])[:, np.newaxis]
    arp_pos = arp_base[np.newaxis, :] + dt * arp_vel

    rng = np.random.default_rng(42)
    real = rng.standard_normal((n_pulses, n_samples), dtype=np.float32)
    imag = rng.standard_normal((n_pulses, n_samples), dtype=np.float32)
    data = (real + 1j * imag).astype(np.complex64)

    fx0 = 9.5e9
    fx_step = 150.0e6 / max(n_samples - 1, 1)
    return ComplexPulseMatrix(
        data=data,
        timestamps_s=timestamps,
        srp_ecef=srp_ecf,
        fx0_hz=fx0,
        fx_step_hz=fx_step,
        arp_pos_ecef=arp_pos,
        arp_vel_ecef=arp_vel,
        polarization="HH",
    )


def _cmd_roundtrip_bus(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cphd_path = out_dir / "sample.cphd"
    sicd_path = out_dir / "sample.sicd"

    t0 = time.perf_counter()
    pulses = _make_synthetic_pulses(args.pulses, args.samples)
    write_cphd(cphd_path, pulses)
    t_cphd_w = time.perf_counter()
    cphd_errors = validate_cphd(cphd_path)
    pulses_rt, cphd_meta = read_cphd(cphd_path)
    cphd_reader = open_phase_history(str(cphd_path))
    sp_signal = np.asarray(cphd_reader.read_chip(), dtype=np.complex64)
    sp_pvp = cphd_reader.read_pvp_array(0)
    arp_max_err = float(np.max(np.abs(np.asarray(sp_pvp["TxPos"]) - pulses.arp_pos_ecef)))
    cphd_sig_err = float(np.max(np.abs(pulses_rt.data - pulses.data)))
    cphd_sp_err = float(np.max(np.abs(sp_signal - pulses.data)))
    cphd_reader.close()
    t_cphd_r = time.perf_counter()

    rng = np.random.default_rng(7)
    img_in = (
        rng.standard_normal((args.sicd_rows, args.sicd_cols), dtype=np.float32)
        + 1j * rng.standard_normal((args.sicd_rows, args.sicd_cols), dtype=np.float32)
    ).astype(np.complex64)
    t_sicd_0 = time.perf_counter()
    write_sicd(sicd_path, img_in)
    t_sicd_w = time.perf_counter()
    sicd_errors = validate_sicd(sicd_path)
    img_rt, sicd_meta = read_sicd(sicd_path)
    sicd_reader = open_complex(str(sicd_path))
    sp_img = np.asarray(sicd_reader[:], dtype=np.complex64)
    sicd_reader.close()
    sicd_err = float(np.max(np.abs(img_rt - img_in)))
    sicd_sp_err = float(np.max(np.abs(sp_img - img_in)))
    t_end = time.perf_counter()

    summary: dict[str, Any] = {
        "cphd_path": str(cphd_path),
        "sicd_path": str(sicd_path),
        "cphd_errors": cphd_errors,
        "sicd_errors": sicd_errors,
        "cphd_shape": list(pulses_rt.data.shape),
        "cphd_sarpy_shape": list(sp_signal.shape),
        "cphd_max_err": cphd_sig_err,
        "cphd_sarpy_max_err": cphd_sp_err,
        "cphd_sarpy_arp_max_err": arp_max_err,
        "cphd_channel_id": cphd_meta["channel_id"],
        "sicd_shape": list(img_rt.shape),
        "sicd_max_err": sicd_err,
        "sicd_sarpy_max_err": sicd_sp_err,
        "sicd_pixel_type": sicd_meta["pixel_type"],
        "timing_s": {
            "cphd_write": round(t_cphd_w - t0, 4),
            "cphd_validate_read": round(t_cphd_r - t_cphd_w, 4),
            "sicd_write": round(t_sicd_w - t_sicd_0, 4),
            "sicd_validate_read": round(t_end - t_sicd_w, 4),
            "total": round(t_end - t0, 4),
        },
    }
    if args.timing_json:
        print(json.dumps(summary))
    else:
        print(json.dumps(summary, indent=2))

    ok = (
        not cphd_errors
        and not sicd_errors
        and cphd_sig_err == 0.0
        and cphd_sp_err == 0.0
        and arp_max_err <= 1e-6
        and sicd_err == 0.0
        and sicd_sp_err == 0.0
    )
    return 0 if ok else 1


def _cmd_generate_trajectory(args: argparse.Namespace) -> int:
    try:
        spec = load_scenario(Path(args.scenario), check_paths=False)
    except ScenarioValidationError as exc:
        for field, msg in exc.errors:
            print(f"ERROR {field}: {msg}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {}
    if spec.trajectory.type in {"spaceborne_tle", "spaceborne_kepler"}:
        provider = SpaceborneTrajectoryProvider()
        table = provider.sample(spec)
    elif spec.trajectory.type == "airborne_spline":
        air_provider = AirborneSplineTrajectoryProvider()
        table, acc_ecef = air_provider.sample_with_acceleration(spec)
        arrays["arp_acc_ecef"] = acc_ecef
    else:
        print(f"ERROR trajectory.type: unsupported {spec.trajectory.type!r}", file=sys.stderr)
        return 1

    arrays.update(
        {
            "timestamps_s": table.timestamps_s,
            "arp_pos_ecef": table.arp_pos_ecef,
            "arp_vel_ecef": table.arp_vel_ecef,
            "attitude_quat": table.attitude_quat,
            "aim_point_ecef": table.aim_point_ecef,
        }
    )
    np.savez(out_path, **arrays)

    _, _, alt_m = ecef_to_geodetic(table.arp_pos_ecef)
    speeds = np.linalg.norm(table.arp_vel_ecef, axis=1)
    summary = {
        "out": str(out_path),
        "trajectory_type": spec.trajectory.type,
        "pulse_count": int(table.timestamps_s.shape[0]),
        "alt_min_m": round(float(np.min(alt_m)), 3),
        "alt_max_m": round(float(np.max(alt_m)), 3),
        "speed_min_mps": round(float(np.min(speeds)), 3),
        "speed_max_mps": round(float(np.max(speeds)), 3),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_prepare_scene(args: argparse.Namespace) -> int:
    try:
        material = get_material(args.material)
    except ValueError as exc:
        print(f"ERROR material: {exc}", file=sys.stderr)
        return 1

    in_path = Path(args.input_path)
    try:
        loaded = load_scene_mesh(in_path, dem_spacing_m=args.dem_spacing_m)
    except Exception as exc:
        print(f"ERROR input: {exc}", file=sys.stderr)
        return 1

    verts, faces = roughen_mesh(loaded.vertices, loaded.faces, material, seed=args.seed)
    normals = compute_face_normals(verts, faces)
    all_z_pos, z_pos_frac = check_outward_normals_z(normals)

    out_path_str: str | None = None
    if args.out is not None:
        saved = save_mesh_obj(Path(args.out), verts, faces)
        out_path_str = str(saved)

    z_mean = float(np.mean(verts[:, 2]))
    z_rms = float(np.sqrt(np.mean((verts[:, 2] - z_mean) ** 2)))
    summary = {
        "input": str(in_path),
        "out": out_path_str,
        "material_id": material.id,
        "seed": int(args.seed),
        "vertices": int(verts.shape[0]),
        "faces": int(faces.shape[0]),
        "target_rms_height_m": material.rms_height_m,
        "measured_rms_z_m": round(z_rms, 6),
        "all_normals_z_pos": all_z_pos,
        "normals_z_pos_fraction": round(z_pos_frac, 6),
        "bounds_min": [round(float(x), 6) for x in np.min(verts, axis=0)],
        "bounds_max": [round(float(x), 6) for x in np.max(verts, axis=0)],
    }
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sarsim", description="Ultimate SAR Simulator CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect runtime environment and optional backends")

    p_val = sub.add_parser("validate-scenario", help="Validate a YAML or JSON scenario spec")
    p_val.add_argument("--scenario", required=True, help="Path to scenario YAML/JSON file")
    p_val.add_argument(
        "--no-check-paths",
        action="store_true",
        help="Skip existence checks for scene asset and DEM paths",
    )

    p_rt = sub.add_parser("roundtrip-bus", help="Run CPHD and SICD write/read/validate round-trip")
    p_rt.add_argument("--out", required=True, help="Output directory")
    p_rt.add_argument("--pulses", type=int, default=64, help="Number of CPHD pulses")
    p_rt.add_argument("--samples", type=int, default=128, help="Number of CPHD samples per pulse")
    p_rt.add_argument("--sicd-rows", type=int, default=256, help="Number of SICD rows")
    p_rt.add_argument("--sicd-cols", type=int, default=256, help="Number of SICD columns")
    p_rt.add_argument("--timing-json", action="store_true", help="Emit single-line JSON output")

    p_traj = sub.add_parser("generate-trajectory", help="Propagate scenario trajectory to .npz")
    p_traj.add_argument("--scenario", required=True, help="Path to scenario YAML/JSON file")
    p_traj.add_argument("--out", required=True, help="Output .npz path")

    p_scene = sub.add_parser("prepare-scene", help="Load and roughen a scene mesh or DEM GeoTIFF")
    p_scene.add_argument("--in", dest="input_path", required=True, help="Input mesh or DEM path")
    p_scene.add_argument("--material", required=True, help="Material ID from registry")
    p_scene.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_scene.add_argument("--out", default=None, help="Optional output OBJ path")
    p_scene.add_argument(
        "--dem-spacing-m",
        type=float,
        default=1.0,
        help="Fallback DEM grid spacing in meters when GeoTIFF lacks scale tags",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "validate-scenario":
        return _cmd_validate_scenario(args)
    if args.command == "roundtrip-bus":
        return _cmd_roundtrip_bus(args)
    if args.command == "generate-trajectory":
        return _cmd_generate_trajectory(args)
    if args.command == "prepare-scene":
        return _cmd_prepare_scene(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
