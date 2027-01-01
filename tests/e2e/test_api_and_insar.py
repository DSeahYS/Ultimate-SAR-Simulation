from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from sarsim.api.app import SCENARIOS_DIR, create_app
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
