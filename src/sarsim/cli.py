from __future__ import annotations

import argparse
import importlib
import json
import math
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

from sarsim.contracts.types import BounceEventTable, ComplexPulseMatrix, PlatformStateTable
from sarsim.io.cphd_bus import read_cphd, validate_cphd, write_cphd
from sarsim.io.sicd_bus import read_sicd, validate_sicd, write_sicd
from sarsim.rf.channel import C0_MPS, RFChannelEngine
from sarsim.rf.noise import thermal_noise_power_w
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

OPTIONAL_BACKENDS = ("sionna.rt", "mitsuba", "drjit", "fastsar", "isce3")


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


def _probe_drjit_cuda() -> str:
    try:
        import drjit as dr
    except ImportError:
        return "NOT_INSTALLED"
    if dr.has_backend(dr.JitBackend.CUDA):
        return "AVAILABLE"
    return "UNAVAILABLE"


def _probe_optix() -> str:
    try:
        from sarsim.physics.optix_probe import has_functional_optix
    except ImportError:
        return "NOT_INSTALLED"
    ok, detail = has_functional_optix()
    return f"AVAILABLE ({detail})" if ok else f"UNAVAILABLE ({detail})"


def _probe_fastsar_cuda() -> str:
    try:
        import cupy
    except ImportError:
        return "NOT_INSTALLED"
    try:
        count = int(cupy.cuda.runtime.getDeviceCount())
        if count < 1:
            return "UNAVAILABLE (no CUDA devices)"
        props = cupy.cuda.runtime.getDeviceProperties(0)
        raw_name = props["name"]
        name = (
            raw_name.decode("utf-8", errors="replace")
            if isinstance(raw_name, bytes)
            else str(raw_name)
        )
        return f"AVAILABLE ({name}, CuPy {cupy.__version__})"
    except Exception as exc:
        return f"UNAVAILABLE ({type(exc).__name__}: {exc})"


def _probe_jax_cuda() -> str:
    try:
        import os

        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
    except ImportError:
        return "NOT_INSTALLED"
    try:
        gpus = [str(d) for d in jax.devices() if d.platform == "gpu"]
        if gpus:
            return f"AVAILABLE ({', '.join(gpus)}, JAX {jax.__version__})"
        return f"UNAVAILABLE (CPU only, JAX {jax.__version__})"
    except Exception as exc:
        return f"UNAVAILABLE ({type(exc).__name__}: {exc})"


def _cmd_doctor() -> int:
    print(f"python: {platform.python_version()} ({sys.executable})")
    print(f"gpu: {_probe_gpu()}")
    for pkg in ("sarkit", "sarpy"):
        print(f"{pkg}: {_probe_module(pkg)}")
    for opt in OPTIONAL_BACKENDS:
        print(f"{opt}: {_probe_module(opt)}")
    print(f"drjit_cuda: {_probe_drjit_cuda()}")
    print(f"optix: {_probe_optix()}")
    print(f"fastsar_cuda: {_probe_fastsar_cuda()}")
    print(f"jax_cuda: {_probe_jax_cuda()}")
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


def _cmd_trace(args: argparse.Namespace) -> int:
    from sarsim.physics.sionna_backend import SionnaRTBackend

    try:
        spec = load_scenario(Path(args.scenario), check_paths=True)
    except ScenarioValidationError as exc:
        for field, msg in exc.errors:
            print(f"ERROR {field}: {msg}", file=sys.stderr)
        return 1

    if args.trajectory is not None:
        npz = np.load(Path(args.trajectory))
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


def _cmd_benchmark_rcs(args: argparse.Namespace) -> int:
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

    freq_hz = float(args.freq_ghz) * 1.0e9
    wl = C0 / freq_hz
    pec = get_material("pec")
    bench_dir = Path(__file__).resolve().parents[2] / "fixtures" / "benchmarks"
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


def _load_platform_npz(path: Path) -> PlatformStateTable:
    npz = np.load(path)
    return PlatformStateTable(
        timestamps_s=np.asarray(npz["timestamps_s"], dtype=np.float64),
        arp_pos_ecef=np.asarray(npz["arp_pos_ecef"], dtype=np.float64),
        arp_vel_ecef=np.asarray(npz["arp_vel_ecef"], dtype=np.float64),
        attitude_quat=np.asarray(npz["attitude_quat"], dtype=np.float64),
        aim_point_ecef=np.asarray(npz["aim_point_ecef"], dtype=np.float64),
    )


def _load_bounce_npz(path: Path) -> BounceEventTable:
    npz = np.load(path)
    hit_pos = (
        np.asarray(npz["hit_pos_enu"], dtype=np.float64) if "hit_pos_enu" in npz.files else None
    )
    return BounceEventTable(
        pulse_idx=np.asarray(npz["pulse_idx"], dtype=np.int64),
        bounce_order=np.asarray(npz["bounce_order"], dtype=np.int64),
        delay_s=np.asarray(npz["delay_s"], dtype=np.float64),
        slant_range_m=np.asarray(npz["slant_range_m"], dtype=np.float64),
        jones=np.asarray(npz["jones"], dtype=np.complex128),
        material_id=np.asarray(npz["material_id"]),
        hit_pos_enu=hit_pos,
    )


def _make_benchmark_inputs(
    n_pulses: int,
    n_scatterers: int,
    prf_hz: float,
    seed: int,
) -> tuple[PlatformStateTable, BounceEventTable]:
    srp_llh = np.array([37.0, -122.0, 0.0], dtype=np.float64)
    srp_ecf = np.asarray(wgs84.geodetic_to_cartesian(srp_llh), dtype=np.float64)
    east = np.asarray(wgs84.east(srp_llh), dtype=np.float64)
    north = np.asarray(wgs84.north(srp_llh), dtype=np.float64)
    up = np.asarray(wgs84.up(srp_llh), dtype=np.float64)

    ts = np.arange(n_pulses, dtype=np.float64) / prf_hz
    los_offset = 10_000.0 * (-np.cos(np.deg2rad(45.0)) * north + np.sin(np.deg2rad(45.0)) * up)
    arp_base = srp_ecf + los_offset
    arp_vel = np.broadcast_to(100.0 * east[np.newaxis, :], (n_pulses, 3)).copy()
    arp_pos = arp_base[np.newaxis, :] + (ts - ts[n_pulses // 2])[:, np.newaxis] * arp_vel
    platform = PlatformStateTable(
        timestamps_s=ts,
        arp_pos_ecef=arp_pos,
        arp_vel_ecef=arp_vel,
        attitude_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n_pulses, 1)),
        aim_point_ecef=srp_ecf,
    )

    rng = np.random.default_rng(seed)
    n_events = n_pulses * n_scatterers
    p_idx = np.repeat(np.arange(n_pulses, dtype=np.int64), n_scatterers)
    r_srp = np.linalg.norm(arp_pos - srp_ecf[np.newaxis, :], axis=1)
    offsets = rng.uniform(-50.0, 50.0, size=(n_pulses, n_scatterers))
    slant_r = (r_srp[:, np.newaxis] + offsets).ravel()
    delay_s = (2.0 / C0_MPS) * slant_r
    jones = np.zeros((n_events, 2, 2), dtype=np.complex128)
    amp = (
        rng.standard_normal(n_events) + 1j * rng.standard_normal(n_events)
    ) * (1.0e-5 / math.sqrt(2.0))
    jones[:, 0, 0] = amp
    jones[:, 1, 1] = amp
    bounces = BounceEventTable(
        pulse_idx=p_idx,
        bounce_order=np.ones(n_events, dtype=np.int64),
        delay_s=delay_s,
        slant_range_m=slant_r,
        jones=jones,
        material_id=np.full(n_events, "pec"),
    )
    return platform, bounces


def _cmd_synthesize_cphd(args: argparse.Namespace) -> int:
    try:
        spec = load_scenario(Path(args.scenario), check_paths=not args.benchmark)
    except ScenarioValidationError as exc:
        for field, msg in exc.errors:
            print(f"ERROR {field}: {msg}", file=sys.stderr)
        return 1

    if args.benchmark:
        n_pulses = int(args.pulses) if args.pulses is not None else 1024
        n_samples = int(args.samples) if args.samples is not None else 2048
        platform_table, bounces = _make_benchmark_inputs(
            n_pulses=n_pulses,
            n_scatterers=64,
            prf_hz=float(spec.trajectory.prf_hz),
            seed=int(args.seed),
        )
        enable_phase_noise: bool | None = True
        enable_thermal_noise = True
    else:
        n_samples = args.samples
        if args.trajectory is not None:
            platform_table = _load_platform_npz(Path(args.trajectory))
        elif spec.trajectory.type in {"spaceborne_tle", "spaceborne_kepler"}:
            platform_table = SpaceborneTrajectoryProvider().sample(spec)
        elif spec.trajectory.type == "airborne_spline":
            platform_table = AirborneSplineTrajectoryProvider().sample(spec)
        else:
            print(f"ERROR trajectory.type: unsupported {spec.trajectory.type!r}", file=sys.stderr)
            return 1

        if args.bounce_table is not None:
            bounces = _load_bounce_npz(Path(args.bounce_table))
        else:
            from sarsim.physics.sionna_backend import SionnaRTBackend

            bounces = SionnaRTBackend().trace(spec, platform_table)
        enable_phase_noise = None
        enable_thermal_noise = True

    out_path = Path(args.out)
    pol = str(args.polarization)
    engine = RFChannelEngine(
        num_samples=n_samples,
        seed=int(args.seed),
        enable_thermal_noise=enable_thermal_noise,
        enable_phase_noise=enable_phase_noise,
    )
    t0 = time.perf_counter()
    pulses = engine.synthesize(spec, platform_table, bounces, polarization=pol)  # type: ignore[arg-type]
    t_synth = time.perf_counter()
    write_cphd(
        out_path,
        pulses,
        collection_id=spec.name.upper()[:24],
        tx_pol=pol[0],
        rx_pol=pol[1],
    )
    t_end = time.perf_counter()

    p_noise = thermal_noise_power_w(
        bandwidth_hz=float(spec.waveform.bandwidth_hz),
        temp_k=float(spec.rf.temp_k),
        noise_figure_db=float(spec.rf.noise_figure_db),
    )
    summary = {
        "out": str(out_path),
        "scenario": spec.name,
        "waveform": spec.waveform.type,
        "polarization": pol,
        "shape": list(pulses.data.shape),
        "event_count": int(bounces.pulse_idx.shape[0]),
        "thermal_noise_power_w": p_noise,
        "phase_noise_enabled": (
            True if enable_phase_noise is True else bool(spec.rf.phase_noise.enabled)
        ),
        "timing_s": {
            "synthesize": round(t_synth - t0, 4),
            "write_cphd": round(t_end - t_synth, 4),
            "total": round(t_end - t0, 4),
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_form_image(args: argparse.Namespace) -> int:
    from sarsim.imaging.fastsar_backend import FastSARBackend

    scenario = None
    if args.scenario is not None:
        try:
            scenario = load_scenario(Path(args.scenario), check_paths=False)
        except ScenarioValidationError as exc:
            for field, msg in exc.errors:
                print(f"ERROR {field}: {msg}", file=sys.stderr)
            return 1

    grid_size: tuple[int, int] | None = None
    if args.grid_rows is not None and args.grid_cols is not None:
        grid_size = (int(args.grid_rows), int(args.grid_cols))
    elif args.grid_rows is not None or args.grid_cols is not None:
        print("ERROR: --grid-rows and --grid-cols must be supplied together", file=sys.stderr)
        return 1

    pixel_spacing: tuple[float, float] | None = None
    if args.row_ss is not None and args.col_ss is not None:
        pixel_spacing = (float(args.row_ss), float(args.col_ss))
    elif args.row_ss is not None or args.col_ss is not None:
        print("ERROR: --row-ss and --col-ss must be supplied together", file=sys.stderr)
        return 1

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
    print(json.dumps(img_meta, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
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
    grid_size: tuple[int, int] | None = None
    if args.grid_rows is not None and args.grid_cols is not None:
        grid_size = (int(args.grid_rows), int(args.grid_cols))
    elif args.grid_rows is not None or args.grid_cols is not None:
        print("ERROR: --grid-rows and --grid-cols must be supplied together", file=sys.stderr)
        return 1
    pixel_spacing: tuple[float, float] | None = None
    if args.row_ss is not None and args.col_ss is not None:
        pixel_spacing = (float(args.row_ss), float(args.col_ss))
    elif args.row_ss is not None or args.col_ss is not None:
        print("ERROR: --row-ss and --col-ss must be supplied together", file=sys.stderr)
        return 1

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
    metrics_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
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

    p_synth = sub.add_parser(
        "synthesize-cphd", help="Synthesize CPHD phase history from scenario and bounce events"
    )
    p_synth.add_argument("--scenario", required=True, help="Path to scenario YAML/JSON file")
    p_synth.add_argument("--out", required=True, help="Output .cphd file path")
    p_synth.add_argument(
        "--bounce-table", default=None, help="Optional precomputed BounceEventTable .npz"
    )
    p_synth.add_argument(
        "--trajectory", default=None, help="Optional precomputed PlatformStateTable .npz"
    )
    p_synth.add_argument(
        "--polarization",
        choices=("HH", "HV", "VH", "VV"),
        default="HH",
        help="Polarization channel to synthesize",
    )
    p_synth.add_argument(
        "--pulses", type=int, default=None, help="Pulse count override (benchmark)"
    )
    p_synth.add_argument("--samples", type=int, default=None, help="Sample count override")
    p_synth.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    p_synth.add_argument(
        "--benchmark",
        action="store_true",
        help="Run 1024x2048x64 synthetic RF + noise + CPHD write benchmark",
    )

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
    if args.command == "trace":
        return _cmd_trace(args)
    if args.command == "benchmark-rcs":
        return _cmd_benchmark_rcs(args)
    if args.command == "synthesize-cphd":
        return _cmd_synthesize_cphd(args)
    if args.command == "form-image":
        return _cmd_form_image(args)
    if args.command == "run":
        return _cmd_run(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
