from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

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


def cmd_generate_trajectory(args: argparse.Namespace) -> int:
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


def cmd_prepare_scene(args: argparse.Namespace) -> int:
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


def register_scene_parsers(sub: argparse._SubParsersAction[Any]) -> None:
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
