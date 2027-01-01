from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sarsim.contracts.types import PlatformStateTable
from sarsim.physics.analytical import C0
from sarsim.physics.clutter import (
    ClutterConfig,
    apply_clutter_to_image,
    foliage_volume_response,
    generate_correlated_clutter,
    k_distribution_pdf,
    sea_bragg_sigma0_dbsm,
)
from sarsim.physics.diffraction import (
    WedgeEdge,
    evaluate_mec_edge_events,
    extract_sharp_edges,
    ufd_edge_coefficients,
)
from sarsim.physics.dynamics import (
    ArticulatedPart,
    DynamicTarget,
    RigidBodyMotion,
    compute_micro_doppler_stft,
    expected_gmti_azimuth_shift_m,
    make_rotor_blade_part,
    part_angle_and_rate,
    synthesize_dynamic_bounces,
    transform_articulated_part_at_time,
    transform_mesh_at_time,
)
from sarsim.scene.loader import load_scene_mesh
from sarsim.trajectory._frames import enu_basis, geodetic_to_ecef

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "fixtures" / "benchmarks"
FREQ_HZ = 10.0e9
WAVELENGTH_M = C0 / FREQ_HZ


def _make_enu_states(
    arp_enu: np.ndarray,
    timestamps_s: np.ndarray,
    *,
    vel_enu: np.ndarray | None = None,
    lat_deg: float = 37.0,
    lon_deg: float = -122.0,
) -> PlatformStateTable:
    origin_ecef = geodetic_to_ecef(lat_deg, lon_deg, 0.0)
    rot_enu = enu_basis(lat_deg, lon_deg)
    arp_ecef = origin_ecef[None, :] + arp_enu @ rot_enu.T
    vel_enu_arr = np.zeros_like(arp_enu) if vel_enu is None else vel_enu
    vel_ecef = vel_enu_arr @ rot_enu.T
    quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (arp_enu.shape[0], 1))
    return PlatformStateTable(
        timestamps_s=timestamps_s,
        arp_pos_ecef=arp_ecef,
        arp_vel_ecef=vel_ecef,
        attitude_quat=quats,
        aim_point_ecef=origin_ecef,
    )


def _cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def test_rigid_body_and_articulated_kinematics() -> None:
    motion = RigidBodyMotion(
        position_0_enu=np.array([1.0, 2.0, 3.0]),
        velocity_enu=np.array([4.0, -1.0, 0.5]),
        accel_enu=np.array([0.2, 0.0, -0.4]),
        angular_vel_rad_s=np.array([0.0, 0.0, 2.0 * math.pi]),
        initial_rpy_rad=np.array([0.0, 0.0, 0.2]),
    )
    verts = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, -1.0]], dtype=np.float64)
    t = 0.37
    dt = 1.0e-6
    pos, vel = transform_mesh_at_time(verts, motion, t)
    pos_p, _ = transform_mesh_at_time(verts, motion, t + dt)
    pos_m, _ = transform_mesh_at_time(verts, motion, t - dt)
    vel_fd = (pos_p - pos_m) / (2.0 * dt)
    assert np.allclose(vel, vel_fd, atol=1.0e-5)

    part = ArticulatedPart(
        vertices=np.array([[1.2, 0.0, 0.0], [0.6, 0.0, 0.0]], dtype=np.float64),
        offset_enu=np.array([0.0, 0.0, 1.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        rotation_rate_hz=2.0,
        oscillation_amp_rad=0.3,
        oscillation_freq_hz=1.5,
    )
    ang, rate = part_angle_and_rate(part, t)
    ang_p, _ = part_angle_and_rate(part, t + dt)
    ang_m, _ = part_angle_and_rate(part, t - dt)
    assert abs(rate - (ang_p - ang_m) / (2.0 * dt)) < 1.0e-5
    assert math.isfinite(ang)

    p_pos, p_vel = transform_articulated_part_at_time(part, motion, t)
    p_pos_p, _ = transform_articulated_part_at_time(part, motion, t + dt)
    p_pos_m, _ = transform_articulated_part_at_time(part, motion, t - dt)
    assert np.allclose(p_vel, (p_pos_p - p_pos_m) / (2.0 * dt), atol=1.0e-4)


def test_gmti_azimuth_shift_formula_and_matched_filter() -> None:
    r0 = 10_000.0
    v_p = 200.0
    v_r = 10.0
    expected_shift = expected_gmti_azimuth_shift_m(v_r, r0, v_p)
    assert expected_shift == pytest.approx(-500.0, rel=1.0e-12)

    with pytest.raises(ValueError, match="non-zero"):
        expected_gmti_azimuth_shift_m(v_r, r0, 0.0)

    n_pulses = 512
    ts = np.linspace(-0.25, 0.25, n_pulses, dtype=np.float64)
    arp_enu = np.column_stack((-np.full(n_pulses, r0), v_p * ts, np.zeros(n_pulses)))
    vel_enu = np.tile(np.array([0.0, v_p, 0.0]), (n_pulses, 1))
    states = _make_enu_states(arp_enu, ts, vel_enu=vel_enu)

    moving = DynamicTarget(
        name="mover",
        vertices=np.zeros((1, 3), dtype=np.float64),
        motion=RigidBodyMotion(
            position_0_enu=np.zeros(3),
            velocity_enu=np.array([v_r, 0.0, 0.0]),
        ),
    )
    bounces = synthesize_dynamic_bounces([moving], states, FREQ_HZ)
    pulse_vec = np.zeros(n_pulses, dtype=np.complex128)
    np.add.at(pulse_vec, bounces.pulse_idx, bounces.jones[:, 0, 0])

    # Cross-range matched filter against stationary hypotheses along Y (azimuth).
    az_grid = np.linspace(-600.0, -400.0, 401, dtype=np.float64)
    hyp_r = np.sqrt(r0**2 + (v_p * ts[:, None] - az_grid[None, :]) ** 2)
    ref_phase = np.exp(1j * 4.0 * math.pi * hyp_r / WAVELENGTH_M)
    profile = np.abs(pulse_vec @ ref_phase)
    peak_az = float(az_grid[int(np.argmax(profile))])
    assert abs(peak_az - expected_shift) <= 1.0


def test_rotor_micro_doppler_peak_matches_theory() -> None:
    blade_len_m = 1.0
    rot_hz = 5.0
    prf_hz = 8000.0
    n_pulses = 2400
    ts = np.arange(n_pulses, dtype=np.float64) / prf_hz
    arp_enu = np.tile(np.array([1000.0, 0.0, 0.0], dtype=np.float64), (n_pulses, 1))
    states = _make_enu_states(arp_enu, ts)

    blade_a = make_rotor_blade_part(blade_len_m, rot_hz, n_scatterers=17, initial_angle_rad=0.0)
    blade_b = make_rotor_blade_part(
        blade_len_m, rot_hz, n_scatterers=17, initial_angle_rad=math.pi
    )
    rotor = DynamicTarget(
        name="heli_rotor",
        vertices=np.zeros((0, 3), dtype=np.float64),
        motion=RigidBodyMotion(position_0_enu=np.zeros(3)),
        parts=[blade_a, blade_b],
    )
    bounces = synthesize_dynamic_bounces([rotor], states, FREQ_HZ, max_parts_per_pulse=64)
    pulse_vec = np.zeros(n_pulses, dtype=np.complex128)
    np.add.at(pulse_vec, bounces.pulse_idx, bounces.jones[:, 0, 0])

    freqs_hz, times_s, power_db = compute_micro_doppler_stft(
        pulse_vec, prf_hz, nperseg=128, noverlap=96
    )
    assert power_db.shape == (freqs_hz.shape[0], times_s.shape[0])
    assert np.all(np.isfinite(power_db))

    v_tip = 2.0 * math.pi * rot_hz * blade_len_m
    f_d_max = 2.0 * v_tip / WAVELENGTH_M

    # Measure maximum positive frequency exceeding -20 dB below peak power.
    threshold = float(np.max(power_db)) - 20.0
    active_freqs = np.abs(freqs_hz[np.any(power_db >= threshold, axis=1)])
    meas_max_hz = float(np.max(active_freqs))
    rel_err = abs(meas_max_hz - f_d_max) / f_d_max
    assert rel_err <= 0.05, f"Measured {meas_max_hz:.1f} Hz vs theory {f_d_max:.1f} Hz"

    # Also confirm exact max_parts_per_pulse capping.
    capped = synthesize_dynamic_bounces([rotor], states, FREQ_HZ, max_parts_per_pulse=10)
    counts = np.bincount(capped.pulse_idx, minlength=n_pulses)
    assert int(np.max(counts)) == 10


def test_extract_sharp_edges_trihedral_and_cube() -> None:
    tri = load_scene_mesh(BENCH_DIR / "trihedral_1m.obj")
    tri_edges = extract_sharp_edges(tri.vertices, tri.faces, dihedral_threshold_deg=45.0)
    assert len(tri_edges) == 6
    n_values = sorted(round(e.n_wedge, 3) for e in tri_edges)
    assert n_values == [1.5, 1.5, 1.5, 2.0, 2.0, 2.0]

    v_cube, f_cube = _cube_mesh()
    cube_edges = extract_sharp_edges(v_cube, f_cube, dihedral_threshold_deg=45.0)
    assert len(cube_edges) == 12
    assert all(abs(e.n_wedge - 1.5) < 1.0e-6 for e in cube_edges)

    # High threshold ignores 90 deg creases on a closed cube.
    assert extract_sharp_edges(v_cube, f_cube, dihedral_threshold_deg=120.0) == []


def test_ufd_edge_coefficients_smooth_and_symmetric() -> None:
    n_wedge = 1.5  # 90 deg PEC wedge (exterior angle 270 deg)
    k_len = 25.0
    angles_deg = np.linspace(0.0, 270.0, 2701, dtype=np.float64)
    angles_rad = np.deg2rad(angles_deg)
    d_s, d_h = ufd_edge_coefficients(angles_rad, angles_rad, n_wedge, k_len)
    assert np.all(np.isfinite(d_s))
    assert np.all(np.isfinite(d_h))

    # Exact backscattering symmetry about wedge bisector (135 deg).
    assert np.allclose(np.abs(d_s), np.abs(d_s[::-1]), atol=1.0e-10)
    assert np.allclose(np.abs(d_h), np.abs(d_h[::-1]), atol=1.0e-10)

    # Exact Dirichlet boundary condition on PEC face (phi=0): D_s = 0, |D_h| > 0.
    ds0, dh0 = ufd_edge_coefficients(0.0, 0.0, n_wedge, k_len)
    assert abs(ds0) < 1.0e-12
    assert abs(dh0) > 0.05

    # Exact finite evaluation right on the reflection boundary (phi = 90 deg).
    ds_rb, dh_rb = ufd_edge_coefficients(math.pi / 2.0, math.pi / 2.0, n_wedge, k_len)
    assert np.isfinite(ds_rb) and np.isfinite(dh_rb)
    ds_l, dh_l = ufd_edge_coefficients(
        math.pi / 2.0 - 1.0e-6, math.pi / 2.0 - 1.0e-6, n_wedge, k_len
    )
    ds_r, dh_r = ufd_edge_coefficients(
        math.pi / 2.0 + 1.0e-6, math.pi / 2.0 + 1.0e-6, n_wedge, k_len
    )
    assert abs(abs(ds_r) - abs(ds_rb)) < 0.01
    assert abs(abs(dh_r) - abs(dh_rb)) < 0.01
    assert abs(abs(ds_l) - abs(ds_rb)) < 0.5
    assert abs(abs(dh_l) - abs(dh_rb)) < 0.5
    assert np.isfinite(ds_l) and np.isfinite(dh_l)

    # Reciprocity D(phi_i, phi_s) == D(phi_s, phi_i).
    ds_ab, dh_ab = ufd_edge_coefficients(0.4, 1.9, n_wedge, k_len)
    ds_ba, dh_ba = ufd_edge_coefficients(1.9, 0.4, n_wedge, k_len)
    assert ds_ab == pytest.approx(ds_ba, abs=1.0e-12)
    assert dh_ab == pytest.approx(dh_ba, abs=1.0e-12)


def test_evaluate_mec_edge_events_polarization_and_reciprocity() -> None:
    # Finite vertical half-plane edge along Z (length 1 m).
    edge = WedgeEdge(
        p0_enu=np.array([0.0, 0.0, -0.5]),
        p1_enu=np.array([0.0, 0.0, 0.5]),
        n1=np.array([0.0, 1.0, 0.0]),
        n2=np.array([0.0, -1.0, 0.0]),
        n_wedge=2.0,
        pec=True,
    )
    # Radar views edge from 45 deg off face 1 in XY plane.
    r0 = 500.0
    ang = math.radians(45.0)
    arp_enu = np.array([[r0 * math.cos(ang), r0 * math.sin(ang), 0.0]], dtype=np.float64)
    states = _make_enu_states(arp_enu, np.array([0.0]))
    events = evaluate_mec_edge_events([edge], states, FREQ_HZ, samples_per_wavelength=2.0)

    assert events.pulse_idx.size > 0
    assert np.all(events.bounce_order == 1)
    assert np.all(np.isfinite(events.jones))
    # Strict monostatic reciprocity: S_hv == S_vh.
    assert np.allclose(events.jones[:, 0, 1], events.jones[:, 1, 0], atol=1.0e-12)
    # Soft (VV, parallel to Z edge) vs Hard (HH, perpendicular to Z edge) contrast.
    s_tot = np.sum(events.jones, axis=0)
    assert abs(s_tot[0, 0]) > 0.0
    assert abs(s_tot[1, 1]) > 0.0
    assert abs(abs(s_tot[0, 0]) - abs(s_tot[1, 1])) > 1.0e-3


def test_clutter_k_distribution_moments_and_autocorrelation() -> None:
    nu = 2.0
    mean_db = -10.0
    mu = 10.0 ** (mean_db / 10.0)
    lx = 2.0
    ly = 3.0
    dx = 0.5
    cfg = ClutterConfig(
        model="k",
        shape_nu=nu,
        mean_sigma0_dbsm=mean_db,
        corr_length_x_m=lx,
        corr_length_y_m=ly,
        pixel_spacing_m=dx,
        seed=42,
    )
    field = generate_correlated_clutter((512, 512), cfg)
    assert field.dtype == np.complex64
    intensity = np.abs(field.astype(np.complex128)) ** 2
    emp_mean = float(np.mean(intensity))
    emp_norm_m2 = float(np.mean(intensity**2)) / (emp_mean**2)
    th_norm_m2 = 2.0 * (1.0 + 1.0 / nu)
    assert abs(emp_mean - mu) / mu < 0.08
    assert abs(emp_norm_m2 - th_norm_m2) / th_norm_m2 < 0.12

    # Analytical K-distribution PDF integrates close to 1.
    grid = np.linspace(1.0e-6, 15.0 * mu, 20_000, dtype=np.float64)
    pdf = k_distribution_pdf(grid, mu, nu)
    assert abs(float(np.trapezoid(pdf, grid)) - 1.0) < 0.02

    # Measure empirical 1/e field correlation length via FFT Wiener-Khinchin.
    z = field.astype(np.complex128)
    acf = np.fft.ifft2(np.abs(np.fft.fft2(z)) ** 2).real
    acf /= acf[0, 0]
    row_x = acf[0, :40]
    col_y = acf[:40, 0]
    lags_m = np.arange(40, dtype=np.float64) * dx
    inv_e = math.exp(-1.0)
    meas_lx = float(np.interp(inv_e, row_x[::-1], lags_m[::-1]))
    meas_ly = float(np.interp(inv_e, col_y[::-1], lags_m[::-1]))
    assert abs(meas_lx - lx) / lx < 0.18
    assert abs(meas_ly - ly) / ly < 0.18

    # Verify other models and apply_clutter_to_image.
    for model_name in ("rayleigh", "gamma", "weibull"):
        m_cfg = ClutterConfig(model=model_name, shape_nu=3.0, mean_sigma0_dbsm=-12.0, seed=7)
        m_field = generate_correlated_clutter((128, 128), m_cfg)
        assert m_field.dtype == np.complex64
        assert np.all(np.isfinite(m_field))
        m_mean = float(np.mean(np.abs(m_field.astype(np.complex128)) ** 2))
        m_target = 10.0 ** (-12.0 / 10.0)
        assert abs(m_mean - m_target) / m_target < 0.2

    clean = np.zeros((128, 128), dtype=np.complex64)
    clean[64, 64] = np.complex64(50.0 * np.exp(1j * 0.7))
    cluttered = apply_clutter_to_image(clean, cfg)
    assert cluttered.dtype == np.complex64
    assert abs(float(np.angle(cluttered[64, 64])) - 0.7) < 0.05


def test_sea_bragg_and_foliage_models() -> None:
    # VV > HH across moderate X-band incidence angles (30..60 deg).
    for inc in (30.0, 40.0, 50.0, 60.0):
        vv = sea_bragg_sigma0_dbsm(8.0, inc, FREQ_HZ, pol="VV")
        hh = sea_bragg_sigma0_dbsm(8.0, inc, FREQ_HZ, pol="HH")
        hv = sea_bragg_sigma0_dbsm(8.0, inc, FREQ_HZ, pol="HV")
        assert vv > hh + 2.0
        assert hh > hv

    # Monotonic increase with wind speed.
    winds = [2.0, 5.0, 8.0, 12.0, 16.0, 20.0]
    vv_vals = [sea_bragg_sigma0_dbsm(w, 40.0, FREQ_HZ, pol="VV") for w in winds]
    hh_vals = [sea_bragg_sigma0_dbsm(w, 40.0, FREQ_HZ, pol="HH") for w in winds]
    assert all(b > a for a, b in zip(vv_vals[:-1], vv_vals[1:], strict=True))
    assert all(b > a for a, b in zip(hh_vals[:-1], hh_vals[1:], strict=True))

    # Foliage volume attenuation & saturation limit.
    inc = 35.0
    atten_db_m = 0.8
    sigma_v_db = -18.0
    alpha = atten_db_m * math.log(10.0) / 10.0
    cos_t = math.cos(math.radians(inc))
    sat_limit = (10.0 ** (sigma_v_db / 10.0)) * cos_t / (2.0 * alpha)

    t0, s0 = foliage_volume_response(0.0, atten_db_m, sigma_v_db, inc)
    t5, s5 = foliage_volume_response(5.0, atten_db_m, sigma_v_db, inc)
    t100, s100 = foliage_volume_response(100.0, atten_db_m, sigma_v_db, inc)
    assert t0 == pytest.approx(1.0, abs=1.0e-12)
    assert s0 == pytest.approx(0.0, abs=1.0e-12)
    assert 0.0 < t100 < t5 < t0
    assert s0 < s5 < s100
    assert abs(s100 - sat_limit) / sat_limit < 1.0e-4

    # Lossless limit: sigma0_vol == sigma_v * depth_m.
    t_lossless, s_lossless = foliage_volume_response(4.0, 0.0, -10.0, inc)
    assert t_lossless == pytest.approx(1.0, abs=1.0e-12)
    assert s_lossless == pytest.approx(0.4, rel=1.0e-10)
