#!/usr/bin/env python3
"""Benchmark FastSAR CPHD -> SICD GPU image formation (PFA, exact BP, optional FFBP)."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import sarkit.wgs84 as wgs84

from sarsim.contracts.types import ComplexPulseMatrix
from sarsim.imaging.fastsar_backend import FastSARBackend, ImagingAlgorithm
from sarsim.io.cphd_bus import write_cphd
from sarsim.rf.channel import C0_MPS


def _query_nvidia_used_mib() -> float:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return 0.0
    return float(proc.stdout.strip().splitlines()[0])


def _make_spotlight_cphd(path: Path, n_pulses: int, n_samples: int) -> Path:
    srp_llh = np.array([37.0, -122.0, 0.0], dtype=np.float64)
    srp_ecf = np.asarray(wgs84.geodetic_to_cartesian(srp_llh), dtype=np.float64)
    east = np.asarray(wgs84.east(srp_llh), dtype=np.float64)
    north = np.asarray(wgs84.north(srp_llh), dtype=np.float64)
    up = np.asarray(wgs84.up(srp_llh), dtype=np.float64)

    fc = 10.0e9
    bw = 300.0e6
    fx0 = fc - 0.5 * bw
    fx_step = bw / max(n_samples - 1, 1)
    freqs = fx0 + np.arange(n_samples, dtype=np.float64) * fx_step

    ts = np.linspace(0.0, 2.0, n_pulses, dtype=np.float64)
    slant = 10_000.0
    graze = math.radians(45.0)
    arp_mid = srp_ecf + slant * (-math.cos(graze) * north + math.sin(graze) * up)
    vel = np.broadcast_to((100.0 * east)[None, :], (n_pulses, 3)).copy()
    arp_pos = arp_mid[None, :] + (ts - ts[n_pulses // 2])[:, None] * vel

    # Three point targets near scene center so outputs are physically meaningful.
    targets = [
        (srp_ecf, 10.0),
        (srp_ecf + 25.0 * east + 15.0 * north, 5.0),
        (srp_ecf - 20.0 * east - 10.0 * north, 3.0),
    ]
    r_srp = np.linalg.norm(arp_pos - srp_ecf[None, :], axis=1)
    sig = np.zeros((n_pulses, n_samples), dtype=np.complex128)
    for tgt_ecf, amp in targets:
        dtau = (2.0 / C0_MPS) * (np.linalg.norm(arp_pos - tgt_ecf[None, :], axis=1) - r_srp)
        phase = -2.0 * math.pi * dtau[:, None] * freqs[None, :]
        sig += amp * np.exp(1j * phase)

    pulses = ComplexPulseMatrix(
        data=sig.astype(np.complex64),
        timestamps_s=ts,
        srp_ecef=srp_ecf,
        fx0_hz=fx0,
        fx_step_hz=fx_step,
        arp_pos_ecef=arp_pos,
        arp_vel_ecef=vel,
        polarization="HH",
    )
    return write_cphd(path, pulses, collection_id="SARSIM_BENCH")


def _bench_algorithm(
    algo: ImagingAlgorithm,
    cphd_path: Path,
    out_sicd: Path,
    grid_size: tuple[int, int],
    pixel_spacing_m: tuple[float, float],
    runs: int,
) -> dict[str, Any]:
    import cupy

    imager = FastSARBackend(
        algorithm=algo,
        mode="spotlight",
        backend="cuda",
        window=False,
        require_gpu=True,
        validate_output=False,
    )
    # Warmup call (JIT/kernel compile + CuPy context init).
    imager.form_image_with_meta(
        None,
        cphd_path,
        out_sicd,
        grid_size=grid_size,
        pixel_spacing_m=pixel_spacing_m,
    )
    cupy.cuda.Device().synchronize()

    pool = cupy.get_default_memory_pool()
    pool.free_all_blocks()
    base_vram_mib = _query_nvidia_used_mib()
    peak_pool_bytes = 0
    peak_total_mib = base_vram_mib

    form_times_s: list[float] = []
    total_times_s: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _img, meta = imager.form_image_with_meta(
            None,
            cphd_path,
            out_sicd,
            grid_size=grid_size,
            pixel_spacing_m=pixel_spacing_m,
        )
        cupy.cuda.Device().synchronize()
        t1 = time.perf_counter()
        form_times_s.append(float(meta["timing_s"]["form_image"]))
        total_times_s.append(float(t1 - t0))
        peak_pool_bytes = max(peak_pool_bytes, int(pool.total_bytes()))
        peak_total_mib = max(peak_total_mib, _query_nvidia_used_mib())

    return {
        "algorithm": algo,
        "runs": runs,
        "form_times_s": [round(t, 4) for t in form_times_s],
        "total_times_s": [round(t, 4) for t in total_times_s],
        "median_form_s": round(float(statistics.median(form_times_s)), 4),
        "median_total_s": round(float(statistics.median(total_times_s)), 4),
        "cupy_pool_peak_mib": round(float(peak_pool_bytes) / (1024.0 * 1024.0), 2),
        "nvidia_peak_used_mib": round(peak_total_mib, 2),
    }


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    parser = argparse.ArgumentParser(description="Benchmark FastSAR RTX 5080 image formation")
    parser.add_argument("--pulses", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--grid", type=int, default=1024)
    parser.add_argument("--pixel-spacing-m", type=float, default=0.5)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--include-ffbp", action="store_true")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    import cupy

    props = cupy.cuda.runtime.getDeviceProperties(0)
    gpu_name = (
        props["name"].decode("utf-8", errors="replace")
        if isinstance(props["name"], bytes)
        else str(props["name"])
    )
    algos: list[ImagingAlgorithm] = ["pfa", "bp"]
    if args.include_ffbp:
        algos.append("factorized_bp")

    with tempfile.TemporaryDirectory() as td:
        cphd_path = Path(td) / "bench.cphd"
        sicd_path = Path(td) / "bench.sicd"
        t_gen0 = time.perf_counter()
        _make_spotlight_cphd(cphd_path, args.pulses, args.samples)
        t_gen = time.perf_counter() - t_gen0

        results: dict[str, Any] = {}
        for algo in algos:
            results[algo] = _bench_algorithm(
                algo,
                cphd_path,
                sicd_path,
                (args.grid, args.grid),
                (args.pixel_spacing_m, args.pixel_spacing_m),
                args.runs,
            )

    peak_vram_mib = max(r["nvidia_peak_used_mib"] for r in results.values())
    payload: dict[str, Any] = {
        "gpu": gpu_name,
        "pulses": args.pulses,
        "samples": args.samples,
        "grid": [args.grid, args.grid],
        "pixel_spacing_m": args.pixel_spacing_m,
        "runs": args.runs,
        "cphd_gen_s": round(t_gen, 4),
        "results": results,
        "peak_vram_mib": round(peak_vram_mib, 2),
        "thresholds": {
            "pfa_median_s": 5.0,
            "bp_median_s": 15.0,
            "peak_vram_mib": 12288.0,
        },
        "pass": (
            results["pfa"]["median_form_s"] < 5.0
            and results["bp"]["median_form_s"] < 15.0
            and peak_vram_mib < 12288.0
        ),
    }
    text = json.dumps(payload, indent=2)
    if args.out_json is not None:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
