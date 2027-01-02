from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import sarkit.sicd as sks
import sarkit.wgs84 as wgs84
import tifffile

from sarsim.cli import build_parser, main
from sarsim.contracts.types import ComplexPulseMatrix
from sarsim.imaging import (
    AutofocusResult,
    FastSARBackend,
    QualityReport,
    StackResult,
    compute_ground_axes,
    estimate_rgiqe,
    run_autofocus,
    run_process_stack,
)
from sarsim.io.cphd_bus import validate_cphd, write_cphd
from sarsim.io.sicd_bus import validate_sicd
from sarsim.rf.channel import C0_MPS


def _make_synthetic_cphd(
    path: Path,
    targets_enu: list[tuple[float, float, float, float]],
    *,
    n_pulses: int = 128,
    n_samples: int = 128,
    fc_hz: float = 10.0e9,
    bw_hz: float = 300.0e6,
    quad_err_rad: float = 0.0,
    heading_deg: float = 0.0,
) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a clean spotlight CPHD with optional quadratic phase error."""
    srp_llh = np.array([37.0, -122.0, 0.0], dtype=np.float64)
    srp0 = np.asarray(wgs84.geodetic_to_cartesian(srp_llh), dtype=np.float64)
    east = np.asarray(wgs84.east(srp_llh), dtype=np.float64)
    north = np.asarray(wgs84.north(srp_llh), dtype=np.float64)
    up = np.asarray(wgs84.up(srp_llh), dtype=np.float64)

    fx0 = fc_hz - 0.5 * bw_hz
    fx_step = bw_hz / max(n_samples - 1, 1)
    freqs = fx0 + np.arange(n_samples, dtype=np.float64) * fx_step

    ts = np.linspace(0.0, 1.0, n_pulses, dtype=np.float64)
    t_rel = ts - ts[n_pulses // 2]
    slant = 4_000.0
    graze = math.radians(45.0)
    hdg = math.radians(heading_deg)
    along = math.cos(hdg) * east + math.sin(hdg) * north
    right = math.sin(hdg) * east - math.cos(hdg) * north
    vel_vec = 100.0 * along
    arp_mid = srp0 + slant * (math.cos(graze) * right + math.sin(graze) * up)
    arp_pos = arp_mid[None, :] + t_rel[:, None] * vel_vec[None, :]
    arp_vel = np.broadcast_to(vel_vec[None, :], (n_pulses, 3)).copy()

    r_srp = np.linalg.norm(arp_pos - srp0[None, :], axis=1)
    sig = np.zeros((n_pulses, n_samples), dtype=np.complex128)
    for e_m, n_m, u_m, amp in targets_enu:
        tgt_ecf = srp0 + e_m * east + n_m * north + u_m * up
        dtau = (2.0 / C0_MPS) * (np.linalg.norm(arp_pos - tgt_ecf[None, :], axis=1) - r_srp)
        sig += amp * np.exp(-2j * math.pi * dtau[:, None] * freqs[None, :])

    if quad_err_rad != 0.0:
        u = np.linspace(-1.0, 1.0, n_pulses, dtype=np.float64)
        sig *= np.exp(1j * quad_err_rad * (u**2))[:, None]

    pulses = ComplexPulseMatrix(
        data=sig.astype(np.complex64),
        timestamps_s=ts,
        srp_ecef=srp0,
        fx0_hz=fx0,
        fx_step_hz=fx_step,
        arp_pos_ecef=arp_pos,
        arp_vel_ecef=arp_vel,
        polarization="HH",
    )
    write_cphd(path, pulses, collection_id="FASTSAR_V1_TEST")
    return path, srp0, east, north, up


def test_lazy_import_boundary_without_fastsar() -> None:
    """Importing sarsim.imaging and stack wrappers must not import fastsar."""
    code = (
        "import sys; sys.modules['fastsar'] = None; "
        "import sarsim.imaging as img; "
        "import sarsim.cli as cli; "
        "assert hasattr(img, 'run_process_stack'); "
        "assert hasattr(img, 'run_autofocus'); "
        "assert hasattr(img, 'estimate_rgiqe'); "
        "assert cli.build_parser() is not None"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_invalid_inputs_cpu_safe(tmp_path: Path) -> None:
    dummy = tmp_path / "one.cphd"
    dummy.write_bytes(b"placeholder")
    missing = tmp_path / "missing.cphd"

    with pytest.raises(ValueError, match="at least 2 CPHD"):
        run_process_stack([dummy], tmp_path / "out")

    with pytest.raises(ValueError, match="Unsupported stack product"):
        run_process_stack([dummy, dummy], tmp_path / "out", product="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="exactly 2 CPHD"):
        run_process_stack([dummy, dummy, dummy], tmp_path / "out", product="interferogram")

    with pytest.raises(ValueError, match="only supported for product='interferogram'"):
        run_process_stack([dummy, dummy], tmp_path / "out", product="mean", dem=0.0)

    with pytest.raises(FileNotFoundError):
        run_process_stack([dummy, missing], tmp_path / "out", product="mean")

    with pytest.raises(FileNotFoundError):
        run_autofocus(missing, tmp_path / "out.sicd")

    with pytest.raises(ValueError, match="rounds must be >= 1"):
        run_autofocus(dummy, tmp_path / "out.sicd", rounds=0)

    with pytest.raises(ValueError, match="Unsupported autofocus mode"):
        run_autofocus(dummy, tmp_path / "out.sicd", mode="nope")  # type: ignore[arg-type]

    with pytest.raises(FileNotFoundError):
        estimate_rgiqe(tmp_path / "missing.sicd")

    with pytest.raises(ValueError, match="non-empty 2D"):
        estimate_rgiqe(np.zeros((8,), dtype=np.complex64))

    parser = build_parser()
    assert parser.parse_args(["process-stack", "--cphds", "a", "b", "--out", "o"]).product == "mean"
    assert parser.parse_args(["autofocus", "--cphd", "a", "--out", "o"]).mode == "pga_cphd"
    assert parser.parse_args(["quality", "--sicd", "s", "--json"]).json is True


@pytest.mark.gpu
def test_process_stack_mean_coherence_interferogram_and_dem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fc = 10.0e9
    lam = C0_MPS / fc
    disp_los_m = 0.004  # 4 mm motion toward radar -> negative interferogram phase
    graze = math.radians(45.0)
    dn = -disp_los_m * math.cos(graze)
    du = disp_los_m * math.sin(graze)
    expected_phase = -4.0 * math.pi * disp_los_m / lam

    # Keep most scatterers stationary so FastSAR's reference phase offset stays anchored at 0.
    ref_tgts = [
        (float(e), float(n), 0.0, 1.0)
        for e in np.linspace(-10.0, 10.0, 5)
        for n in np.linspace(-10.0, 10.0, 5)
        if not (e == 0.0 and n == 0.0)
    ]
    tgts_a = ref_tgts + [(0.0, 0.0, 0.0, 1.0)]
    tgts_b = ref_tgts + [(0.0, dn, du, 1.0)]

    p1, srp0, east, north, _ = _make_synthetic_cphd(tmp_path / "pass1.cphd", tgts_a, fc_hz=fc)
    p2, *_ = _make_synthetic_cphd(tmp_path / "pass2.cphd", tgts_b, fc_hz=fc)
    assert validate_cphd(p1) == []
    assert validate_cphd(p2) == []

    mean_res = run_process_stack(
        [p1, p2],
        tmp_path / "stack_mean",
        product="mean",
        register=None,
        spacing=0.5,
        extent=(32.0, 32.0),
    )
    assert isinstance(mean_res, StackResult)
    assert Path(mean_res.output_path).is_file()
    assert Path(mean_res.metadata_path).is_file()

    coh_res = run_process_stack(
        [p1, p2],
        tmp_path / "stack_coh",
        product="coherence",
        register=None,
        spacing=0.5,
        extent=(32.0, 32.0),
        window=3,
    )
    assert coh_res.coherence_median is not None and coh_res.coherence_median > 0.9
    coh_arr = tifffile.imread(coh_res.output_path)
    assert coh_arr.ndim == 2 and np.all(np.isfinite(coh_arr))

    ifg_res = run_process_stack(
        [p1, p2],
        tmp_path / "stack_ifg",
        product="interferogram",
        dem=0.0,
        register=None,
        spacing=0.5,
        extent=(32.0, 32.0),
        window=3,
    )
    assert ifg_res.topography_removed is True
    assert ifg_res.displacement_per_radian_m is not None
    assert ifg_res.displacement_per_radian_m < 0.0

    ifg_bands = tifffile.imread(ifg_res.output_path)
    assert ifg_bands.shape[0] == 2
    phase_map, coh_map = ifg_bands[0], ifg_bands[1]
    assert np.all(np.isfinite(phase_map)) and np.all(np.isfinite(coh_map))
    # Displaced target sits at scene center; stationary corner reference is near (-10, -10).
    c0, c1 = phase_map.shape[0] // 2, phase_map.shape[1] // 2
    measured_phase = float(phase_map[c0, c1])
    assert measured_phase < 0.0, f"Expected negative phase toward radar, got {measured_phase}"
    assert abs(measured_phase - expected_phase) < 0.35

    # Verify CLI subcommand `process-stack`.
    cli_out = tmp_path / "cli_coh"
    rc = main(
        [
            "process-stack",
            "--cphds",
            str(p1),
            str(p2),
            "--out",
            str(cli_out),
            "--product",
            "coherence",
            "--register",
            "none",
            "--spacing",
            "0.5",
            "--extent",
            "32",
            "32",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["product"] == "coherence"
    assert (cli_out / "coherence.tif").is_file()

    # Verify native DEM forwarding on FastSARBackend via fastsar.process_cphd.
    dem_sicd = tmp_path / "terrain_dem.sicd"
    imager = FastSARBackend(algorithm="factorized_bp", backend="auto")
    img_dem, meta_dem = imager.form_image_with_meta(
        None,
        p1,
        dem_sicd,
        grid_size=(64, 64),
        pixel_spacing_m=(0.5, 0.5),
        dem=0.0,
    )
    assert meta_dem["fastsar_api"] == "process_cphd"
    assert isinstance(meta_dem["terrain"], dict)
    assert validate_sicd(dem_sicd) == []
    assert img_dem.ndim == 2
    _ = (srp0, east, north)


@pytest.mark.gpu
def test_autofocus_and_rgiqe_on_corrupted_cphd(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p_blur, *_ = _make_synthetic_cphd(
        tmp_path / "blur.cphd",
        [(0.0, 0.0, 0.0, 1.0)],
        n_pulses=128,
        n_samples=128,
        quad_err_rad=3.0,
    )
    sicd_focused = tmp_path / "focused.sicd"
    metrics_json = tmp_path / "af_metrics.json"
    af_res = run_autofocus(
        p_blur,
        sicd_focused,
        rounds=3,
        grid_size=(128, 128),
        pixel_spacing_m=(0.25, 0.25),
        metrics_json=metrics_json,
    )
    assert isinstance(af_res, AutofocusResult)
    assert af_res.sicd_errors == []
    assert validate_sicd(sicd_focused) == []
    assert metrics_json.is_file()
    assert af_res.peak_after > af_res.peak_before * 1.3
    assert af_res.sharpness_after > af_res.sharpness_before * 1.8
    assert af_res.entropy_after < af_res.entropy_before
    if af_res.islr_2d_before_db is not None and af_res.islr_2d_after_db is not None:
        assert af_res.islr_2d_after_db < af_res.islr_2d_before_db
    assert af_res.phase_error_rad is not None
    u = np.linspace(-1.0, 1.0, 128)
    true_phi = 3.0 * (u**2)
    true_phi -= np.polyval(np.polyfit(u, true_phi, 1), u)
    corr = float(np.corrcoef(np.asarray(af_res.phase_error_rad), true_phi)[0, 1])
    assert corr > 0.99

    # Also form unfocused SICD baseline to verify estimate_rgiqe discrimination.
    sicd_unfocused = tmp_path / "unfocused.sicd"
    imager = FastSARBackend(algorithm="factorized_bp", backend="auto")
    imager.form_image_with_meta(
        None,
        p_blur,
        sicd_unfocused,
        grid_size=(128, 128),
        pixel_spacing_m=(0.25, 0.25),
    )

    q_foc = estimate_rgiqe(sicd_focused)
    q_unf = estimate_rgiqe(sicd_unfocused)
    assert isinstance(q_foc, QualityReport)
    assert math.isfinite(q_foc.predicted_rniirs)
    assert math.isfinite(q_unf.predicted_rniirs)
    assert q_foc.predicted_rniirs > q_unf.predicted_rniirs
    assert q_foc.sharpness > q_unf.sharpness
    assert q_foc.point_target is not None

    # Smoke-test CLI `autofocus` and `quality --json`.
    cli_sicd = tmp_path / "cli_af.sicd"
    rc_af = main(
        [
            "autofocus",
            "--cphd",
            str(p_blur),
            "--out",
            str(cli_sicd),
            "--grid-rows",
            "128",
            "--grid-cols",
            "128",
            "--row-ss",
            "0.25",
            "--col-ss",
            "0.25",
            "--rounds",
            "2",
        ]
    )
    assert rc_af == 0
    _ = json.loads(capsys.readouterr().out)
    assert validate_sicd(cli_sicd) == []

    rc_q = main(["quality", "--sicd", str(cli_sicd), "--json"])
    assert rc_q == 0
    q_payload = json.loads(capsys.readouterr().out)
    assert math.isfinite(q_payload["predicted_rniirs"])

    # Verify run_autofocus on non-eastbound trajectory populates accurate ARPPoly & UVectECF.
    p_ne, srp_ne, east_ne, north_ne, up_ne = _make_synthetic_cphd(
        tmp_path / "ne_blur.cphd",
        [(0.0, 0.0, 0.0, 1.0)],
        n_pulses=128,
        n_samples=128,
        quad_err_rad=2.5,
        heading_deg=35.0,
    )
    sicd_ne = tmp_path / "ne_focused.sicd"
    run_autofocus(
        p_ne,
        sicd_ne,
        rounds=2,
        grid_size=(128, 128),
        pixel_spacing_m=(0.25, 0.25),
    )
    assert validate_sicd(sicd_ne) == []
    with sicd_ne.open("rb") as fh:
        reader = sks.NitfReader(fh)  # type: ignore[no-untyped-call]
        xml = reader.metadata.xmltree
        reader.done()  # type: ignore[no-untyped-call]
    hdg = math.radians(35.0)
    along_ne = math.cos(hdg) * east_ne + math.sin(hdg) * north_ne
    right_ne = math.sin(hdg) * east_ne - math.cos(hdg) * north_ne
    vel_ne = 100.0 * along_ne
    arp_mid_ne = srp_ne + 4_000.0 * (
        math.cos(math.radians(45.0)) * right_ne + math.sin(math.radians(45.0)) * up_ne
    )
    exp_row, exp_col = compute_ground_axes(srp_ne, arp_mid_ne, vel_ne)
    u_row_xml = np.array(
        [
            float(xml.findtext(f"./{{*}}Grid/{{*}}Row/{{*}}UVectECF/{{*}}{ax}") or 0.0)
            for ax in "XYZ"
        ]
    )
    u_col_xml = np.array(
        [
            float(xml.findtext(f"./{{*}}Grid/{{*}}Col/{{*}}UVectECF/{{*}}{ax}") or 0.0)
            for ax in "XYZ"
        ]
    )
    assert float(np.linalg.norm(u_row_xml - exp_row)) < 1.0e-5
    assert float(np.linalg.norm(u_col_xml - exp_col)) < 1.0e-5
    assert xml.findtext("./{*}ImageFormation/{*}AzAutofocus") == "GLOBAL"
    arp_poly_el = xml.find("./{*}Position/{*}ARPPoly")
    assert arp_poly_el is not None
    t_mid = float(xml.findtext("./{*}Grid/{*}TimeCOAPoly/{*}Coef") or 0.5)
    for axis_idx, tag in enumerate(("X", "Y", "Z")):
        poly_el = arp_poly_el.find(f"./{{*}}{tag}")
        assert poly_el is not None
        coefs = sorted(
            (int(c.attrib.get("exponent1", "0")), float(c.text or "0.0"))
            for c in poly_el.findall("./{*}Coef")
        )
        max_ord = coefs[-1][0]
        arr = np.zeros(max_ord + 1, dtype=np.float64)
        for ord_i, val in coefs:
            arr[ord_i] = val
        pos_eval = float(np.polynomial.polynomial.polyval(t_mid, arr))
        vel_poly = np.polynomial.polynomial.polyder(arr)
        vel_eval = float(np.polynomial.polynomial.polyval(t_mid, vel_poly))
        assert abs(pos_eval - float(arp_mid_ne[axis_idx])) < 0.05
        assert abs(vel_eval - float(vel_ne[axis_idx])) < 0.05

    # Verify estimate_rgiqe(..., cphd_path=...) calls Radiometry.snr without TypeError.
    try:
        q_cphd = estimate_rgiqe(sicd_focused, cphd_path=p_blur)
    except ValueError as exc:
        # Synthetic CPHDs lack PTRef/antenna pattern; reaching Radiometry confirms no TypeError.
        assert "reference level" in str(exc) or "antenna" in str(exc)
    else:
        assert math.isfinite(q_cphd.snr_db)
        assert q_cphd.snr_source.startswith("cphd:")
