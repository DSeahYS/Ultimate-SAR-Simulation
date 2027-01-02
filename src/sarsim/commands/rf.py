from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sarkit.wgs84 as wgs84

from sarsim.contracts.types import BounceEventTable, PlatformStateTable
from sarsim.io.cphd_bus import validate_cphd, write_cphd
from sarsim.rf.channel import C0_MPS, RFChannelEngine
from sarsim.rf.noise import thermal_noise_power_w
from sarsim.schema.scenario import ScenarioValidationError, load_scenario
from sarsim.trajectory.airborne import AirborneSplineTrajectoryProvider
from sarsim.trajectory.spaceborne import SpaceborneTrajectoryProvider


def _load_platform_npz(path: Path) -> PlatformStateTable:
    with np.load(path) as npz:
        return PlatformStateTable(
            timestamps_s=np.asarray(npz["timestamps_s"], dtype=np.float64),
            arp_pos_ecef=np.asarray(npz["arp_pos_ecef"], dtype=np.float64),
            arp_vel_ecef=np.asarray(npz["arp_vel_ecef"], dtype=np.float64),
            attitude_quat=np.asarray(npz["attitude_quat"], dtype=np.float64),
            aim_point_ecef=np.asarray(npz["aim_point_ecef"], dtype=np.float64),
        )


def _load_bounce_npz(path: Path) -> BounceEventTable:
    with np.load(path) as npz:
        hit_pos = (
            np.asarray(npz["hit_pos_enu"], dtype=np.float64)
            if "hit_pos_enu" in npz.files
            else None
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


def cmd_synthesize_cphd(args: argparse.Namespace) -> int:
    try:
        spec = load_scenario(Path(args.scenario), check_paths=not args.benchmark)
    except ScenarioValidationError as exc:
        for field, msg in exc.errors:
            print(f"ERROR {field}: {msg}", file=sys.stderr)
        return 1

    if args.pulses is not None and not args.benchmark:
        print("ERROR: --pulses is only supported with --benchmark", file=sys.stderr)
        return 1

    enable_thermal_noise = not bool(args.no_thermal_noise)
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
    cphd_errors = validate_cphd(out_path)
    if cphd_errors:
        print(f"ERROR CPHD validation failed: {cphd_errors}", file=sys.stderr)
        return 1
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
        "thermal_noise_enabled": enable_thermal_noise,
        "thermal_noise_power_w": p_noise,
        "phase_noise_enabled": (
            True if enable_phase_noise is True else bool(spec.rf.phase_noise.enabled)
        ),
        "cphd_errors": cphd_errors,
        "timing_s": {
            "synthesize": round(t_synth - t0, 4),
            "write_cphd": round(t_end - t_synth, 4),
            "total": round(t_end - t0, 4),
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


def register_rf_parsers(sub: argparse._SubParsersAction[Any]) -> None:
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
    p_synth.add_argument("--no-thermal-noise", action="store_true", help="Disable thermal noise")
    p_synth.add_argument(
        "--benchmark",
        action="store_true",
        help="Run 1024x2048x64 synthetic RF + noise + CPHD write benchmark",
    )
