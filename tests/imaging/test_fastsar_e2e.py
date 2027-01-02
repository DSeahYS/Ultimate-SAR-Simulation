from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import sarkit.wgs84 as wgs84
from sarpy.io.complex.converter import open_complex

from sarsim.cli import main
from sarsim.contracts.protocols import ImagerBackend
from sarsim.contracts.types import ComplexPulseMatrix
from sarsim.imaging import (
    FastSARBackend,
    compute_calibrated_rcs_dbsm,
    compute_coherent_gain,
    extract_ipr_cuts,
    is_torchsar_available,
    measure_ipr,
    require_torchsar,
    torchsar_version,
)
from sarsim.imaging.metrics import _measure_1d_cut
from sarsim.io.cphd_bus import validate_cphd, write_cphd
from sarsim.io.sicd_bus import read_sicd, validate_sicd
from sarsim.rf.channel import C0_MPS
from sarsim.schema.scenario import load_scenario

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "scenarios"


def _make_point_cphd(
    path: Path,
    *,
    mode: str = "spotlight",
    n_pulses: int = 128,
    n_samples: int = 128,
    targets_enu: list[tuple[float, float, float, float]] | None = None,
    sliding_factor: float = 0.0,
) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a clean monostatic CPHD with local ENU point targets ``(e, n, u, amp)``."""
    srp_llh = np.array([37.0, -122.0, 0.0], dtype=np.float64)
    srp0 = np.asarray(wgs84.geodetic_to_cartesian(srp_llh), dtype=np.float64)
    east = np.asarray(wgs84.east(srp_llh), dtype=np.float64)
    north = np.asarray(wgs84.north(srp_llh), dtype=np.float64)
    up = np.asarray(wgs84.up(srp_llh), dtype=np.float64)

    fc = 10.0e9
    bw = 300.0e6
    fx0 = fc - 0.5 * bw
    fx_step = bw / max(n_samples - 1, 1)
    freqs = fx0 + np.arange(n_samples, dtype=np.float64) * fx_step

    ts = np.linspace(0.0, 1.0, n_pulses, dtype=np.float64)
    t_rel = ts - ts[n_pulses // 2]
    slant = 4_000.0
    graze = math.radians(45.0)
    vel_vec = 100.0 * east
    arp_mid = srp0 + slant * (-math.cos(graze) * north + math.sin(graze) * up)
    arp_pos = arp_mid[None, :] + t_rel[:, None] * vel_vec[None, :]
    arp_vel = np.broadcast_to(vel_vec[None, :], (n_pulses, 3)).copy()

    if sliding_factor != 0.0 or mode in {"sliding_spotlight", "stripmap"}:
        factor = (
            sliding_factor
            if sliding_factor != 0.0
            else (0.5 if mode == "sliding_spotlight" else 1.0)
        )
        srp_arr = srp0[None, :] + (factor * t_rel)[:, None] * vel_vec[None, :]
    else:
        srp_arr = srp0

    tgts = targets_enu if targets_enu is not None else [(0.0, 0.0, 0.0, 1.0)]
    r_srp = np.linalg.norm(arp_pos - (srp_arr if srp_arr.ndim == 2 else srp_arr[None, :]), axis=1)
    sig = np.zeros((n_pulses, n_samples), dtype=np.complex128)
    for e_m, n_m, u_m, amp in tgts:
        tgt_ecf = srp0 + e_m * east + n_m * north + u_m * up
        dtau = (2.0 / C0_MPS) * (np.linalg.norm(arp_pos - tgt_ecf[None, :], axis=1) - r_srp)
        sig += amp * np.exp(-2j * math.pi * dtau[:, None] * freqs[None, :])

    pulses = ComplexPulseMatrix(
        data=sig.astype(np.complex64),
        timestamps_s=ts,
        srp_ecef=srp_arr,
        fx0_hz=fx0,
        fx_step_hz=fx_step,
        arp_pos_ecef=arp_pos,
        arp_vel_ecef=arp_vel,
        polarization="HH",
    )
    write_cphd(path, pulses, collection_id=f"TEST_{mode.upper()[:12]}")
    return path, srp0, east, north


def test_analytical_sinc_ipr_metrics() -> None:
    n = 128
    ss = 0.25
    oversamp_bw = 0.5  # fractional occupied bandwidth -> 3 dB width = 0.886 / (0.5 / ss)
    coords = (np.arange(n, dtype=np.float64) - n // 2) * ss
    amp = 100.0
    s_1d = np.sinc(oversamp_bw * (coords / ss))
    img = (amp * np.outer(s_1d, s_1d)).astype(np.complex64)

    ipr = measure_ipr(
        img,
        ss,
        ss,
        expected_rc=(float(n // 2), float(n // 2)),
        half_window=32,
        oversample=16,
        coherent_gain=10.0,
        expected_rcs_dbsm=20.0,
    )
    expected_res = 0.886 * ss / oversamp_bw
    assert abs(ipr.range_res_m - expected_res) / expected_res < 0.03
    assert abs(ipr.cross_range_res_m - expected_res) / expected_res < 0.03
    assert -13.6 <= ipr.pslr_range_db <= -13.0
    assert -13.6 <= ipr.pslr_az_db <= -13.0
    assert -13.6 <= ipr.pslr_db <= -13.0
    assert ipr.islr_range_db < -9.0
    assert ipr.peak_error_m < 1.0e-3
    assert ipr.rcs_meas_dbsm is not None
    assert ipr.rcs_error_db is not None
    assert abs(ipr.rcs_error_db) < 0.05

    cuts = extract_ipr_cuts(img, ss, ss, half_window=16, oversample=8)
    assert cuts.range_axis_m.shape == cuts.range_db.shape
    assert float(np.max(cuts.range_db)) == pytest.approx(0.0, abs=1.0e-6)
    assert compute_calibrated_rcs_dbsm(1000.0, compute_coherent_gain(10, 10)) == pytest.approx(
        20.0, abs=1.0e-9
    )


def test_measure_1d_cut_truncated_mainlobe_returns_nan() -> None:
    x = np.linspace(-2.0, 2.0, 33, dtype=np.float64)
    power = np.exp(-0.5 * x * x)
    _w, pslr, islr, lo, hi = _measure_1d_cut(power, 16, 0.1)
    assert lo == 0 and hi == power.shape[0] - 1
    assert math.isnan(pslr)
    assert math.isnan(islr)

    power_left_edge = np.exp(-0.5 * np.linspace(0.0, 6.0, 64, dtype=np.float64) ** 2)
    _w2, pslr2, islr2, lo2, _hi2 = _measure_1d_cut(power_left_edge, 0, 0.1)
    assert lo2 == 0
    assert math.isnan(pslr2)
    assert math.isnan(islr2)


def test_non_baseband_wrapped_sinc_ipr_metrics() -> None:
    n = 128
    ss = 0.35
    graze = math.radians(45.0)
    fc = 9.6e9
    bw = 300.0e6
    bw_r_m = (2.0 * bw / C0_MPS) * math.cos(graze)
    bw_c_m = 1.4
    k_ctr_r = (2.0 * fc / C0_MPS) * math.cos(graze)
    coords = (np.arange(n, dtype=np.float64) - n // 2) * ss
    s_r = np.sinc(bw_r_m * coords) * np.exp(-2j * math.pi * k_ctr_r * coords)
    s_c = np.sinc(bw_c_m * coords) * np.exp(2j * math.pi * (0.48 / ss) * coords)
    img = (100.0 * np.outer(s_r, s_c)).astype(np.complex64)

    ipr = measure_ipr(
        img,
        ss,
        ss,
        expected_rc=(float(n // 2), float(n // 2)),
        half_window=32,
        oversample=16,
    )
    expected_res_r = 0.886 / bw_r_m
    assert abs(ipr.range_res_m - expected_res_r) < 0.04
    assert -13.8 <= ipr.pslr_range_db <= -12.7
    assert -13.8 <= ipr.pslr_az_db <= -12.7
    assert ipr.islr_2d_db < -6.0


def test_torch_ops_optional_boundary() -> None:
    ok, msg = is_torchsar_available()
    assert isinstance(ok, bool)
    assert "torchsar" in msg
    if not ok:
        assert torchsar_version() is None
        with pytest.raises(ImportError, match="Apache-2.0"):
            require_torchsar()


@pytest.mark.gpu
def test_fastsar_modes_algorithms_and_sarpy_parity(tmp_path: Path) -> None:
    scenario = load_scenario(SCENARIO_DIR / "trihedral_spotlight.yaml", check_paths=True)
    imager = FastSARBackend(algorithm="bp", mode="spotlight", backend="auto", window=False)
    assert isinstance(imager, ImagerBackend)

    # All three algorithms on spotlight CPHD agree closely and pass SICD + sarpy read.
    cphd_spot, _, _, _ = _make_point_cphd(tmp_path / "spot.cphd", mode="spotlight")
    assert validate_cphd(cphd_spot) == []

    peaks: dict[str, tuple[float, float, float]] = {}
    for algo in ("bp", "factorized_bp", "pfa"):
        sicd_out = tmp_path / f"spot_{algo}.sicd"
        img, meta = imager.form_image_with_meta(
            scenario,
            cphd_spot,
            sicd_out,
            algorithm=algo,  # type: ignore[arg-type]
            mode="spotlight",
            grid_size=(128, 128),
            pixel_spacing_m=(0.25, 0.25),
        )
        assert validate_sicd(sicd_out) == []
        assert meta["sicd_mode_type"] == "SPOTLIGHT"
        rt, rt_meta = read_sicd(sicd_out)
        assert np.max(np.abs(rt - img)) == 0.0
        assert rt_meta["num_rows"] == 128 and rt_meta["num_cols"] == 128

        sp_reader = open_complex(str(sicd_out))
        try:
            sp_img = np.asarray(sp_reader[:], dtype=np.complex64)
            assert np.max(np.abs(sp_img - img)) == 0.0
        finally:
            sp_reader.close()

        ipr = measure_ipr(
            img,
            0.25,
            0.25,
            expected_rc=(64.0, 64.0),
            half_window=24,
            oversample=16,
            coherent_gain=float(meta["coherent_gain"]),
        )
        assert ipr.peak_error_m < 0.05
        assert ipr.pslr_db < -12.0
        assert ipr.rcs_meas_dbsm is not None and abs(ipr.rcs_meas_dbsm) < 0.2
        peaks[algo] = (ipr.peak_row, ipr.peak_col, ipr.rcs_meas_dbsm)

    assert math.hypot(peaks["pfa"][0] - peaks["bp"][0], peaks["pfa"][1] - peaks["bp"][1]) < 0.25
    assert abs(peaks["pfa"][2] - peaks["bp"][2]) < 0.5
    assert abs(peaks["factorized_bp"][2] - peaks["bp"][2]) < 0.5

    # Odd grid_size: bp shifts center so SCPPixel=(64, 64) lands at the target origin.
    for algo in ("bp", "factorized_bp", "pfa"):
        sicd_odd = tmp_path / f"spot_odd_{algo}.sicd"
        img_odd, meta_odd = imager.form_image_with_meta(
            scenario,
            cphd_spot,
            sicd_odd,
            algorithm=algo,  # type: ignore[arg-type]
            mode="spotlight",
            grid_size=(129, 129),
            pixel_spacing_m=(0.25, 0.25),
        )
        assert validate_sicd(sicd_odd) == []
        assert img_odd.shape == (129, 129)
        if algo == "bp":
            ipr_odd = measure_ipr(
                img_odd,
                0.25,
                0.25,
                expected_rc=(64.0, 64.0),
                half_window=24,
                oversample=16,
                coherent_gain=float(meta_odd["coherent_gain"]),
            )
            assert ipr_odd.peak_error_m < 0.05

    # Non-baseband X-band parity with fastsar.quality.point_target at ss=0.35 m.
    import fastsar.quality as fqual

    srp_llh = np.array([37.0, -122.0, 0.0], dtype=np.float64)
    srp0 = np.asarray(wgs84.geodetic_to_cartesian(srp_llh), dtype=np.float64)
    east = np.asarray(wgs84.east(srp_llh), dtype=np.float64)
    north = np.asarray(wgs84.north(srp_llh), dtype=np.float64)
    up = np.asarray(wgs84.up(srp_llh), dtype=np.float64)
    n_p, n_s = 128, 128
    fc_x, bw_x = 9.6e9, 300.0e6
    fx0_x = fc_x - 0.5 * bw_x
    df_x = bw_x / (n_s - 1)
    ts_x = np.linspace(0.0, 1.0, n_p, dtype=np.float64)
    t_rel_x = ts_x - ts_x[n_p // 2]
    vel_x = 100.0 * east
    graze_x = math.radians(45.0)
    arp_mid_x = srp0 + 4_000.0 * (-math.cos(graze_x) * north + math.sin(graze_x) * up)
    arp_pos_x = arp_mid_x[None, :] + t_rel_x[:, None] * vel_x[None, :]
    sig_x = np.ones((n_p, n_s), dtype=np.complex64)
    cphd_x = tmp_path / "xband_ss035.cphd"
    write_cphd(
        cphd_x,
        ComplexPulseMatrix(
            data=sig_x,
            timestamps_s=ts_x,
            srp_ecef=srp0,
            fx0_hz=fx0_x,
            fx_step_hz=df_x,
            arp_pos_ecef=arp_pos_x,
            arp_vel_ecef=np.broadcast_to(vel_x[None, :], (n_p, 3)).copy(),
            polarization="HH",
        ),
        collection_id="XBAND_TEST",
    )
    sicd_x = tmp_path / "xband_ss035.sicd"
    img_x, meta_x = imager.form_image_with_meta(
        scenario,
        cphd_x,
        sicd_x,
        algorithm="bp",
        mode="spotlight",
        grid_size=(128, 128),
        pixel_spacing_m=(0.35, 0.35),
    )
    ipr_x = measure_ipr(
        img_x,
        0.35,
        0.35,
        expected_rc=(64.0, 64.0),
        half_window=24,
        oversample=16,
        coherent_gain=float(meta_x["coherent_gain"]),
    )
    pt_x = fqual.point_target(
        np.ascontiguousarray(img_x.T),
        (64, 64),
        d_az=0.35,
        d_rg=0.35,
        half=24,
        up=16,
    )
    assert abs(ipr_x.range_res_m - float(pt_x["res_rg"])) < 0.03
    assert abs(ipr_x.pslr_range_db - float(pt_x["pslr_rg"])) < 0.4
    assert abs(ipr_x.islr_2d_db - float(pt_x["islr_2d"])) < 0.6
    assert 0.55 < ipr_x.range_res_m < 0.70
    assert -14.0 < ipr_x.pslr_range_db < -12.5
    assert -8.0 < ipr_x.islr_2d_db < -5.5

    # Verify windowed coherent gain matches FastSAR's unnormalized taylor window scaling.
    sicd_win = tmp_path / "spot_win.sicd"
    img_win, meta_win = imager.form_image_with_meta(
        scenario,
        cphd_spot,
        sicd_win,
        algorithm="bp",
        mode="spotlight",
        grid_size=(128, 128),
        pixel_spacing_m=(0.25, 0.25),
        window=True,
    )
    ipr_win = measure_ipr(
        img_win,
        0.25,
        0.25,
        expected_rc=(64.0, 64.0),
        half_window=24,
        oversample=16,
        coherent_gain=float(meta_win["coherent_gain"]),
    )
    assert ipr_win.rcs_meas_dbsm is not None and abs(ipr_win.rcs_meas_dbsm) < 0.2

    # Verify mode mappings for sliding_spotlight, stripmap, and burst.
    expected_mode_types = {
        "sliding_spotlight": "DYNAMIC STRIPMAP",
        "stripmap": "STRIPMAP",
        "burst": "DYNAMIC STRIPMAP",
    }
    for mode, sicd_mode_type in expected_mode_types.items():
        cphd_m, _, _, _ = _make_point_cphd(
            tmp_path / f"{mode}.cphd",
            mode=mode,
            n_pulses=64,
            n_samples=64,
        )
        sicd_m = tmp_path / f"{mode}.sicd"
        _img_m, meta_m = imager.form_image_with_meta(
            scenario,
            cphd_m,
            sicd_m,
            algorithm="bp",
            mode=mode,  # type: ignore[arg-type]
            grid_size=(64, 64),
            pixel_spacing_m=(0.5, 0.5),
        )
        assert validate_sicd(sicd_m) == []
        assert meta_m["sicd_mode_type"] == sicd_mode_type


@pytest.mark.gpu
def test_cli_run_and_form_image_e2e_smoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Build a small fast trihedral scenario copy so unit test stays quick on GPU.
    base_yaml = (SCENARIO_DIR / "trihedral_spotlight.yaml").read_text(encoding="utf-8")
    bench_trihedral = (SCENARIO_DIR.parent / "benchmarks" / "trihedral_1m.obj").resolve()
    fast_yaml = (
        base_yaml.replace("pulse_count: 256", "pulse_count: 64")
        .replace("prf_hz: 128.0", "prf_hz: 32.0")
        .replace("grid_size: [256, 256]", "grid_size: [64, 64]")
        .replace("pixel_spacing_m: [0.1, 0.1]", "pixel_spacing_m: [0.25, 0.25]")
        .replace("../benchmarks/trihedral_1m.obj", str(bench_trihedral))
    )
    sc_path = tmp_path / "fast_trihedral.yaml"
    sc_path.write_text(fast_yaml, encoding="utf-8")

    run_dir = tmp_path / "e2e_run"
    rc = main(
        [
            "run",
            "--scenario",
            str(sc_path),
            "--out",
            str(run_dir),
            "--samples",
            "128",
            "--rays-per-lambda",
            "3.0",
            "--no-thermal-noise",
            "--algorithm",
            "bp",
            "--mode",
            "spotlight",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)

    expected_files = (
        "scenario.json",
        "bounces.npz",
        "phase_history.cphd",
        "image.sicd",
        "metrics.json",
    )
    for fname in expected_files:
        assert (run_dir / fname).exists(), f"Missing artifact {fname}"

    assert validate_cphd(run_dir / "phase_history.cphd") == []
    assert validate_sicd(run_dir / "image.sicd") == []
    assert summary["ipr"]["peak_error_m"] < 0.25
    assert math.isfinite(summary["ipr"]["rcs_meas_dbsm"])

    # Also smoke-test standalone `sarsim form-image` CLI command on the persisted CPHD.
    out_pfa = tmp_path / "pfa_cli.sicd"
    rc2 = main(
        [
            "form-image",
            "--cphd",
            str(run_dir / "phase_history.cphd"),
            "--out",
            str(out_pfa),
            "--scenario",
            str(sc_path),
            "--algorithm",
            "pfa",
            "--mode",
            "spotlight",
        ]
    )
    assert rc2 == 0
    form_meta = json.loads(capsys.readouterr().out)
    assert form_meta["algorithm"] == "pfa"
    assert validate_sicd(out_pfa) == []
