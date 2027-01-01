from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import sarkit.wgs84 as wgs84
import yaml
from sarpy.io.complex.converter import open_complex
from sarpy.io.phase_history.converter import open_phase_history

from sarsim.cli import main
from sarsim.contracts.types import BounceEventTable, ComplexPulseMatrix, PlatformStateTable
from sarsim.io.cphd_bus import read_cphd, validate_cphd, write_cphd
from sarsim.io.sicd_bus import read_sicd, validate_sicd, write_sicd
from sarsim.schema.scenario import ScenarioValidationError, load_scenario


def _base_scenario_dict(asset_path: str) -> dict[str, object]:
    return {
        "name": "spotlight_demo",
        "trajectory": {
            "type": "spaceborne_kepler",
            "epoch": "2026-01-01T00:00:00Z",
            "kepler": {
                "semi_major_axis_m": 6_871_000.0,
                "eccentricity": 0.001,
                "inclination_deg": 97.4,
                "raan_deg": 45.0,
                "arg_perigee_deg": 0.0,
                "mean_anomaly_deg": 10.0,
            },
            "pulse_count": 64,
            "prf_hz": 1000.0,
        },
        "waveform": {
            "type": "lfm",
            "center_freq_hz": 9.6e9,
            "bandwidth_hz": 150.0e6,
            "pulse_duration_s": 20.0e-6,
            "prf_hz": 1000.0,
            "sample_rate_hz": 200.0e6,
        },
        "antenna": {
            "gain_db": 35.0,
            "beamwidth_az_deg": 1.2,
            "beamwidth_el_deg": 2.4,
            "polarizations": ["HH", "VV"],
        },
        "rf": {
            "noise_figure_db": 3.5,
            "temp_k": 290.0,
            "phase_noise": {"enabled": True, "dbc_hz_1khz": -95.0, "corner_hz": 1.0e4},
            "rfi_tones": [{"freq_hz": 9.61e9, "power_dbw": -110.0, "bandwidth_hz": 1.0e4}],
        },
        "scene": {
            "assets": [
                {
                    "path": asset_path,
                    "material_id": "pec",
                    "transform": {"translation_m": [0.0, 0.0, 0.0]},
                }
            ],
            "materials": {"pec": {"sigma_s_m": 1.0e7}},
        },
        "processing": {
            "mode": "spotlight",
            "algorithm": "bp",
            "grid_size": [256, 256],
            "pixel_spacing_m": [0.5, 0.5],
        },
    }


def _make_pulses(n_pulses: int = 64, n_samples: int = 128) -> ComplexPulseMatrix:
    srp_llh = np.array([37.0, -122.0, 0.0], dtype=np.float64)
    srp_ecf = np.asarray(wgs84.geodetic_to_cartesian(srp_llh), dtype=np.float64)
    east = np.asarray(wgs84.east(srp_llh), dtype=np.float64)
    north = np.asarray(wgs84.north(srp_llh), dtype=np.float64)
    up = np.asarray(wgs84.up(srp_llh), dtype=np.float64)
    timestamps = np.linspace(0.0, (n_pulses - 1) * 1e-3, n_pulses, dtype=np.float64)
    los_offset = 10_000.0 * (-np.cos(np.deg2rad(45.0)) * north + np.sin(np.deg2rad(45.0)) * up)
    arp_base = srp_ecf + los_offset
    arp_vel = np.broadcast_to(100.0 * east[np.newaxis, :], (n_pulses, 3)).copy()
    dt = (timestamps - timestamps[n_pulses // 2])[:, np.newaxis]
    arp_pos = arp_base[np.newaxis, :] + dt * arp_vel
    rng = np.random.default_rng(123)
    data = (
        rng.standard_normal((n_pulses, n_samples), dtype=np.float32)
        + 1j * rng.standard_normal((n_pulses, n_samples), dtype=np.float32)
    ).astype(np.complex64)
    return ComplexPulseMatrix(
        data=data,
        timestamps_s=timestamps,
        srp_ecef=srp_ecf,
        fx0_hz=9.5e9,
        fx_step_hz=150.0e6 / (n_samples - 1),
        arp_pos_ecef=arp_pos,
        arp_vel_ecef=arp_vel,
        polarization="HH",
    )


def test_scenario_valid_yaml_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mesh = tmp_path / "target.obj"
    mesh.write_text("# empty mesh\n", encoding="utf-8")
    scenario_file = tmp_path / "valid.yaml"
    scenario_file.write_text(yaml.safe_dump(_base_scenario_dict(mesh.name)), encoding="utf-8")

    spec = load_scenario(scenario_file)
    assert spec.name == "spotlight_demo"
    assert spec.scene.assets[0].path == mesh.resolve()

    rc = main(["validate-scenario", "--scenario", str(scenario_file)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["processing"]["mode"] == "spotlight"


def test_scenario_invalid_reports_both_prf_and_mesh(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _base_scenario_dict("missing_mesh.obj")
    traj = raw["trajectory"]
    assert isinstance(traj, dict)
    traj["prf_hz"] = -250.0
    scenario_file = tmp_path / "invalid.yaml"
    scenario_file.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ScenarioValidationError) as exc_info:
        load_scenario(scenario_file)
    fields = {field for field, _msg in exc_info.value.errors}
    assert "trajectory.prf_hz" in fields
    assert "scene.assets.0.path" in fields

    rc = main(["validate-scenario", "--scenario", str(scenario_file)])
    assert rc != 0
    stderr = capsys.readouterr().err
    assert "trajectory.prf_hz" in stderr
    assert "scene.assets.0.path" in stderr


def test_scenario_invalid_waveform_and_no_check_paths(tmp_path: Path) -> None:
    raw = _base_scenario_dict("nonexistent.obj")
    spec = tmp_path / "unchecked.yaml"
    spec.write_text(yaml.safe_dump(raw), encoding="utf-8")
    loaded = load_scenario(spec, check_paths=False)
    assert loaded.waveform.type == "lfm"

    wf = raw["waveform"]
    assert isinstance(wf, dict)
    wf["type"] = "chirp_invalid"
    bad = tmp_path / "bad_wf.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ScenarioValidationError) as exc_info:
        load_scenario(bad, check_paths=False)
    assert any(field == "waveform.type" for field, _ in exc_info.value.errors)


def test_contract_types_validation() -> None:
    n = 4
    pts = PlatformStateTable(
        timestamps_s=np.linspace(0.0, 0.003, n),
        arp_pos_ecef=np.zeros((n, 3)),
        arp_vel_ecef=np.zeros((n, 3)),
        attitude_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1)),
        aim_point_ecef=np.zeros(3),
    )
    assert pts.arp_pos_ecef.shape == (n, 3)

    bounces = BounceEventTable(
        pulse_idx=np.array([0, 1], dtype=np.int64),
        bounce_order=np.array([1, 2], dtype=np.int64),
        delay_s=np.array([1e-5, 2e-5], dtype=np.float64),
        slant_range_m=np.array([1500.0, 3000.0], dtype=np.float64),
        jones=np.zeros((2, 2, 2), dtype=np.complex64),
        material_id=np.array(["pec", "soil"]),
        hit_pos_enu=np.zeros((2, 3), dtype=np.float64),
    )
    assert bounces.jones.shape == (2, 2, 2)


def test_cphd_roundtrip_and_sarpy_parity(tmp_path: Path) -> None:
    pulses = _make_pulses(n_pulses=64, n_samples=128)
    cphd_path = tmp_path / "test.cphd"
    write_cphd(cphd_path, pulses, collection_id="TEST_CPHD", tx_pol="H", rx_pol="H")

    errors = validate_cphd(cphd_path)
    assert errors == [], f"CPHD validation errors: {errors}"

    rt_pulses, meta = read_cphd(cphd_path)
    assert meta["num_vectors"] == 64
    assert meta["num_samples"] == 128
    assert np.max(np.abs(rt_pulses.data - pulses.data)) == 0.0
    assert np.max(np.abs(rt_pulses.arp_pos_ecef - pulses.arp_pos_ecef)) < 1e-6

    sp_reader = open_phase_history(str(cphd_path))
    try:
        sp_sig = np.asarray(sp_reader.read_chip(), dtype=np.complex64)
        sp_pvp = sp_reader.read_pvp_array(0)
        assert sp_sig.shape == pulses.data.shape
        assert np.max(np.abs(sp_sig - pulses.data)) == 0.0
        assert np.max(np.abs(np.asarray(sp_pvp["TxPos"]) - pulses.arp_pos_ecef)) < 1e-6
    finally:
        sp_reader.close()


def test_sicd_roundtrip_and_sarpy_exact_equality(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    img = (
        rng.standard_normal((128, 128), dtype=np.float32)
        + 1j * rng.standard_normal((128, 128), dtype=np.float32)
    ).astype(np.complex64)
    sicd_path = tmp_path / "test.sicd"
    write_sicd(sicd_path, img, meta={"core_name": "TEST_SICD"})

    errors = validate_sicd(sicd_path)
    assert errors == [], f"SICD validation errors: {errors}"

    rt_img, meta = read_sicd(sicd_path)
    assert meta["pixel_type"] == "RE32F_IM32F"
    assert rt_img.shape == img.shape
    assert np.max(np.abs(rt_img - img)) == 0.0

    sp_reader = open_complex(str(sicd_path))
    try:
        sp_img = np.asarray(sp_reader[:], dtype=np.complex64)
        assert sp_img.shape == img.shape
        assert np.max(np.abs(sp_img - img)) == 0.0
    finally:
        sp_reader.close()


def test_doctor_cli(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["doctor"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sarkit:" in out
    assert "sarpy:" in out
    assert "sionna.rt:" in out
    assert "mitsuba:" in out
    assert "drjit:" in out
    assert "fastsar:" in out
    assert "fastsar_cuda:" in out
    assert "isce3: NOT_INSTALLED" in out
