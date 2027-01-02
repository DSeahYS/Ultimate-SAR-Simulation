from __future__ import annotations

import io
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from sarsim.api.app import SCENARIOS_DIR, create_app
from sarsim.api.preview import (
    compute_bounce_layers,
    compute_sicd_inspection_grid,
    render_sicd_preview_with_meta,
)
from sarsim.api.store import compute_trajectory_preview_enu, resolve_raw_scenario_paths
from sarsim.insar.atmosphere import (
    C0_MPS,
    K_IONO_M3_PER_S2,
    TECU_TO_EL_M2,
    inject_range_delay_phase,
    ionospheric_dispersive_delay,
    saastamoinen_zhd_m,
    solid_earth_tide_enu_m,
    solid_earth_tide_los_m,
    tropospheric_slant_delay_m,
)
from sarsim.insar.isce3_bridge import (
    DEFAULT_ISCE3_PYTHON,
    ISCE3_EXPORT_CONTROL_NOTICE,
    Isce3UnavailableError,
    probe_isce3,
    run_repeat_pass_insar,
)
from sarsim.io.sicd_bus import write_sicd
from sarsim.schema.scenario import ScenarioSpec
from sarsim.trajectory.airborne import AirborneSplineTrajectoryProvider


def test_api_health_scenarios_and_scenes() -> None:
    app = create_app()
    client = TestClient(app)

    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "backends" in body
    assert "isce3_env" in body
    assert body["isce3_env"]["export_control"] == "US EAR99 NLR"

    scen_resp = client.get("/api/scenarios")
    assert scen_resp.status_code == 200
    scenarios = scen_resp.json()["scenarios"]
    ids = {item["id"] for item in scenarios}
    assert "trihedral_spotlight" in ids

    scene_resp = client.get("/api/scenes/trihedral_1m.obj")
    assert scene_resp.status_code == 200
    mesh = scene_resp.json()
    assert mesh["vertex_count"] == 4
    assert mesh["face_count"] == 3

    stem_resp = client.get("/api/scenes/trihedral_1m")
    assert stem_resp.status_code == 200
    assert stem_resp.json()["face_count"] == 3


@pytest.mark.parametrize(
    "bad_name",
    [
        "../pyproject.toml",
        "..%2Fpyproject.toml",
        "..%5Cpyproject.toml",
        ".hidden",
        "nonexistent_scene_xyz.obj",
    ],
)
def test_api_scenes_rejects_traversal_and_missing(bad_name: str) -> None:
    app = create_app()
    client = TestClient(app)
    resp = client.get(f"/api/scenes/{bad_name}")
    assert resp.status_code in {400, 404}


def test_api_validate_valid_and_negative_prf() -> None:
    app = create_app()
    client = TestClient(app)
    raw = yaml.safe_load((SCENARIOS_DIR / "trihedral_spotlight.yaml").read_text(encoding="utf-8"))

    ok_resp = client.post("/api/scenarios/validate", json={"scenario": raw, "check_paths": True})
    assert ok_resp.status_code == 200
    ok_body = ok_resp.json()
    assert ok_body["valid"] is True
    assert ok_body["scenario"]["name"] == "trihedral_spotlight"

    bad = dict(raw)
    bad_waveform = dict(raw["waveform"])
    bad_waveform["prf_hz"] = -50.0
    bad["waveform"] = bad_waveform
    err_resp = client.post("/api/scenarios/validate", json={"scenario": bad, "check_paths": False})
    assert err_resp.status_code == 422
    err_body = err_resp.json()
    assert err_body["valid"] is False
    fields = {e["field"] for e in err_body["errors"]}
    assert "waveform.prf_hz" in fields


def test_atmosphere_sign_conventions_and_dispersion() -> None:
    zhd = float(saastamoinen_zhd_m(1013.25, 37.0, 0.0))
    assert 2.2 < zhd < 2.4

    slant_0 = float(tropospheric_slant_delay_m(zhd, 0.15, 0.0))
    slant_45 = float(tropospheric_slant_delay_m(zhd, 0.15, 45.0))
    assert slant_0 > 0.0
    assert math.isclose(slant_45, slant_0 * math.sqrt(2.0), rel_tol=1e-9)

    vtec = 20.0 * TECU_TO_EL_M2
    f_l = 1.25e9
    f_x = 10.0e9
    iono_l = ionospheric_dispersive_delay(vtec, f_l, incidence_deg=35.0)
    iono_x = ionospheric_dispersive_delay(vtec, f_x, incidence_deg=35.0)

    assert float(iono_l.phase_range_advance_m) < 0.0
    assert float(iono_l.group_range_delay_m) > 0.0
    assert math.isclose(
        float(iono_l.phase_range_advance_m),
        -float(iono_l.group_range_delay_m),
        rel_tol=1e-12,
    )
    assert math.isclose(
        float(iono_l.group_range_delay_m),
        K_IONO_M3_PER_S2 * float(iono_l.stec_el_m2) / (f_l * f_l),
        rel_tol=1e-12,
    )
    # Dispersive carrier phase scales strictly as 1/f and opposes tropospheric delay sign.
    assert math.isclose(
        float(iono_l.ifgram_phase_rad) / float(iono_x.ifgram_phase_rad),
        f_x / f_l,
        rel_tol=1e-9,
    )
    assert float(iono_l.ifgram_phase_rad) < 0.0

    # Verify positive tropospheric delay sign under exp(-j 4 pi R / lambda).
    wl = C0_MPS / 10.0e9
    ref = np.ones((8, 8), dtype=np.complex64)
    delay_m = 0.25 * wl
    sec = inject_range_delay_phase(ref, delay_m, wl)
    ifg = ref * np.conj(sec)
    assert math.isclose(float(np.angle(np.mean(ifg))), math.pi, rel_tol=1e-5)

    # Solid-Earth tide magnitude and projection consistency.
    epoch = datetime(2026, 6, 21, 12, 0, 0, tzinfo=UTC)
    enu = solid_earth_tide_enu_m(37.4, -122.1, epoch)
    assert enu.shape == (3,)
    assert np.all(np.isfinite(enu))
    assert 0.01 < float(np.linalg.norm(enu)) < 0.8
    up_los = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    assert math.isclose(
        solid_earth_tide_los_m(37.4, -122.1, epoch, up_los),
        float(enu[2]),
        rel_tol=1e-12,
    )


def test_isce3_bridge_notice_and_missing_env(tmp_path: Path) -> None:
    assert "EAR99" in ISCE3_EXPORT_CONTROL_NOTICE
    assert "NLR" in ISCE3_EXPORT_CONTROL_NOTICE

    missing_py = tmp_path / "does_not_exist_python"
    probe = probe_isce3(python_path=missing_py)
    assert probe["available"] is False
    assert probe["export_control"] == "US EAR99 NLR"

    ref = np.ones((16, 16), dtype=np.complex64)
    with pytest.raises(Isce3UnavailableError):
        run_repeat_pass_insar(ref, ref, wavelength_m=0.03, python_path=missing_py)

    with pytest.raises(ValueError):
        run_repeat_pass_insar(ref, ref[:, :8], wavelength_m=0.03, python_path=missing_py)


@pytest.mark.isce3
@pytest.mark.skipif(not DEFAULT_ISCE3_PYTHON.exists(), reason="isolated isce3_env not installed")
def test_isce3_bridge_live_repeat_pass_and_tropo() -> None:
    wl = C0_MPS / 10.0e9
    rng = np.random.default_rng(7)
    ref = (
        rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))
    ).astype(np.complex64)

    # Half-wavelength phase deformation (delta_r = 0.25 * lambda -> 2-way phase = pi rad).
    # Use 0.18 * lambda so wrapped angle stays well clear of the +/-pi branch cut.
    delta_r = 0.18 * wl
    expected_rad = 4.0 * math.pi * delta_r / wl
    sec = inject_range_delay_phase(ref, delta_r, wl)
    res = run_repeat_pass_insar(ref, sec, wavelength_m=wl, range_looks=2, azimuth_looks=2)
    assert res.metadata["export_control"] == "US EAR99 NLR"
    assert res.metadata["has_cuda"] is True
    assert float(np.nanmean(res.coherence)) > 0.99
    phase_err = abs(math.atan2(
        math.sin(float(res.metadata["wrapped_phase_mean_rad"]) - expected_rad),
        math.cos(float(res.metadata["wrapped_phase_mean_rad"]) - expected_rad),
    ))
    assert phase_err < 0.1
    assert math.isclose(
        float(res.metadata["range_delay_median_m"]),
        delta_r,
        rel_tol=0.05,
    )


def test_api_composite_scene_mesh_and_preset_fields() -> None:
    app = create_app()
    client = TestClient(app)

    scen_resp = client.get("/api/scenarios")
    assert scen_resp.status_code == 200
    presets = {item["id"]: item for item in scen_resp.json()["scenarios"]}
    leo = presets["leo_spotlight"]
    assert "grazing_deg" in leo
    assert "aim_point_ecef" in leo and len(leo["aim_point_ecef"]) == 3
    assert leo["polarizations"] == ["HH", "VV"]
    assert leo["has_dem"] is False
    assert presets["uav_squinted"]["has_dem"] is True

    mesh_resp = client.get("/api/scenarios/leo_spotlight/scene-mesh")
    assert mesh_resp.status_code == 200
    mesh = mesh_resp.json()
    assert mesh["stem"] == "leo_spotlight"
    assert mesh["face_count"] > 3
    assert mesh["vertex_count"] > 4
    assert len(mesh["material_names"]) >= 2
    assert len(mesh["material_idx"]) == mesh["face_count"]

    raw = yaml.safe_load((SCENARIOS_DIR / "trihedral_spotlight.yaml").read_text(encoding="utf-8"))
    bare = dict(raw)
    bare["check_paths"] = True
    bare_resp = client.post("/api/scenarios/validate", json=bare)
    assert bare_resp.status_code == 200
    assert bare_resp.json()["valid"] is True


def test_bounce_layers_carrier_phase_coherence_and_cache_isolation(tmp_path: Path) -> None:
    fc_hz = 10.0e9
    wl_m = C0_MPS / fc_hz
    r0_m = 1000.0
    # Two equal events separated by lambda/4 one-way (lambda/2 round-trip -> pi rad phase).
    r1_m = r0_m + 0.25 * wl_m
    r2_m = r0_m + 1.0
    (tmp_path / "scenario.json").write_text(
        json.dumps({"waveform": {"center_freq_hz": fc_hz}}),
        encoding="utf-8",
    )
    np.savez(
        tmp_path / "trajectory.npz",
        arp_pos_ecef=np.array([[1000.0, 0.0, 0.0]], dtype=np.float64),
        aim_point_ecef=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )
    jones = np.zeros((3, 2, 2), dtype=np.complex128)
    jones[:2, 0, 0] = 1.0 + 0.0j
    jones[:2, 1, 1] = 2.0 + 0.0j
    jones[2, 0, 0] = 0.5 + 0.0j
    np.savez(
        tmp_path / "bounces.npz",
        pulse_idx=np.array([0, 0, 0], dtype=np.int64),
        bounce_order=np.array([1, 1, 2], dtype=np.int64),
        slant_range_m=np.array([r0_m, r1_m, r2_m], dtype=np.float64),
        delay_s=np.array(
            [2.0 * r0_m / C0_MPS, 2.0 * r1_m / C0_MPS, 2.0 * r2_m / C0_MPS],
            dtype=np.float64,
        ),
        jones=jones,
    )

    hh_64 = compute_bounce_layers(tmp_path, polarization="HH", num_bins=64)
    assert hh_64["polarization"] == "HH"
    assert len(hh_64["range_axis_m"]) == 64
    assert hh_64["layers"]["1"]["peak_power_lin"] < 1.0e-6
    assert hh_64["layers"]["2"]["peak_power_lin"] == pytest.approx(0.25, rel=1e-4)
    assert hh_64["layers"]["3"]["peak_range_m"] == 0.0

    vv_32 = compute_bounce_layers(tmp_path, polarization="VV", num_bins=32)
    assert vv_32["polarization"] == "VV"
    assert len(vv_32["range_axis_m"]) == 32
    assert vv_32["layers"]["1"]["peak_power_lin"] < 1.0e-6
    assert (tmp_path / "bounce_layers_HH_64.json").is_file()
    assert (tmp_path / "bounce_layers_VV_32.json").is_file()


def test_preview_modes_aspect_ratio_grid_and_headers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs_dir = tmp_path / "runs"
    run_id = "test_run_preview"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    monkeypatch.setenv("SARSIM_API_RUNS_DIR", str(runs_dir))

    rng = np.random.default_rng(42)
    img = (rng.standard_normal((128, 256)) + 1j * rng.standard_normal((128, 256))).astype(
        np.complex64
    )
    img[64, 128] = 50.0 + 0.0j
    img[0, 0] = complex(float("nan"), 0.0)
    write_sicd(run_dir / "image.sicd", img, meta={"row_ss_m": 1.0, "col_ss_m": 1.0})
    (run_dir / "metrics.json").write_text(
        json.dumps({"imaging": {"coherent_gain": 10.0}}),
        encoding="utf-8",
    )
    (run_dir / "status.json").write_text(
        json.dumps({"run_id": run_id, "state": "done", "elapsed_s": 0.5}),
        encoding="utf-8",
    )

    for cmap in ("inferno", "gray", "viridis", "cividis", "density", "csi"):
        png_bytes, stats = render_sicd_preview_with_meta(
            run_dir, colormap=cmap, size=256, db_range=40.0
        )
        assert stats["mode"] == cmap
        assert stats["shape"] == [128, 256]
        assert stats["min_db"] == -40.0
        assert stats["max_db"] == 0.0
        assert stats["peak_dbsm"] is not None
        with Image.open(io.BytesIO(png_bytes)) as im:
            assert im.size == (256, 128)

    with pytest.raises(ValueError, match="Quad-Pol"):
        render_sicd_preview_with_meta(run_dir, colormap="pauli", size=256, db_range=40.0)

    grid = compute_sicd_inspection_grid(run_dir, max_dim=128)
    assert grid["shape"] == [128, 256]
    assert grid["grid_shape"] == [64, 128]
    assert len(grid["db_rel_x10"]) == 64 * 128
    assert max(grid["db_rel_x10"]) == 0
    assert min(grid["db_rel_x10"]) >= -1000
    assert grid["coherent_gain"] == 10.0

    app = create_app()
    client = TestClient(app)
    run_state = client.get(f"/api/runs/{run_id}").json()
    assert run_state["has_quad_pol"] is False

    prev_resp = client.get(f"/api/runs/{run_id}/sicd-preview?colormap=viridis&size=256&db_range=40")
    assert prev_resp.status_code == 200
    assert prev_resp.headers["x-preview-mode"] == "viridis"
    assert prev_resp.headers["x-shape"] == "128x256"
    assert prev_resp.headers["x-min-db"] == "-40.0"
    assert prev_resp.headers["x-max-db"] == "0.0"
    assert prev_resp.headers["x-peak-dbsm"] != ""

    grid_resp = client.get(f"/api/runs/{run_id}/sicd-grid?max_dim=128")
    assert grid_resp.status_code == 200
    assert grid_resp.json()["grid_shape"] == [64, 128]

    for in_prog_state in ("queued", "trace", "rf", "imaging"):
        (run_dir / "status.json").write_text(
            json.dumps({"run_id": run_id, "state": in_prog_state, "elapsed_s": 0.2}),
            encoding="utf-8",
        )
        in_prog = client.get(f"/api/runs/{run_id}").json()
        assert in_prog["has_sicd_preview"] is False
        assert in_prog["has_quad_pol"] is False
        assert client.get(f"/api/runs/{run_id}/sicd-preview").status_code == 404
        assert client.get(f"/api/runs/{run_id}/sicd-grid").status_code == 404

    (run_dir / "status.json").unlink()
    assert client.get(f"/api/runs/{run_id}/sicd-preview").status_code == 200
    assert client.get(f"/api/runs/{run_id}/sicd-grid").status_code == 200


def test_squint_wiring_fixed_aim_point_shifted_waypoints() -> None:
    raw = yaml.safe_load((SCENARIOS_DIR / "trihedral_spotlight.yaml").read_text(encoding="utf-8"))
    base_spec = ScenarioSpec.model_validate(resolve_raw_scenario_paths(raw, SCENARIOS_DIR))
    base_preview = compute_trajectory_preview_enu(base_spec)
    aim = base_preview["aim_point_ecef"]
    assert aim is not None

    assert base_spec.trajectory.waypoints is not None
    start_wp = base_spec.trajectory.waypoints[0].position_ecef_m
    end_wp = base_spec.trajectory.waypoints[2].position_ecef_m
    along = np.array(end_wp, dtype=np.float64) - np.array(start_wp, dtype=np.float64)
    along_unit = along / float(np.linalg.norm(along))
    shift = along_unit * 150.0

    shifted_raw = dict(raw)
    shifted_traj = dict(raw["trajectory"])
    shifted_traj["aim_point_ecef"] = aim
    shifted_traj["waypoints"] = [
        {
            "time_s": wp.time_s,
            "position_ecef_m": (np.array(wp.position_ecef_m) + shift).tolist(),
        }
        for wp in base_spec.trajectory.waypoints
    ]
    shifted_raw["trajectory"] = shifted_traj
    shifted_spec = ScenarioSpec.model_validate(
        resolve_raw_scenario_paths(shifted_raw, SCENARIOS_DIR)
    )
    shifted_preview = compute_trajectory_preview_enu(shifted_spec)
    assert abs(shifted_preview["squint_deg"]) > 1.0

    sampled = AirborneSplineTrajectoryProvider().sample(shifted_spec)
    np.testing.assert_allclose(sampled.aim_point_ecef, np.array(aim, dtype=np.float64))
