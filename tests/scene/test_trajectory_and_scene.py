from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import tifffile
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from sarsim.cli import main
from sarsim.contracts.protocols import TrajectoryProvider
from sarsim.scene import (
    DEFAULT_MATERIALS,
    check_outward_normals_z,
    compute_face_normals,
    get_material,
    load_scene_mesh,
    roughen_mesh,
    save_mesh_obj,
    validate_trihedral_orthogonality,
)
from sarsim.scene.materials import MaterialProperties, effective_complex_permittivity
from sarsim.schema.scenario import (
    AntennaSpec,
    KeplerianElements,
    ProcessingSpec,
    RFSpec,
    ScenarioSpec,
    SceneSpec,
    TrajectorySpec,
    TransformSpec,
    WaveformSpec,
    Waypoint,
    load_scenario,
)
from sarsim.trajectory import (
    WGS84_A,
    WGS84_OMEGA_E,
    AirborneSplineTrajectoryProvider,
    SpaceborneTrajectoryProvider,
    compute_squint_angle_deg,
    ecef_to_eci,
    ecef_to_enu,
    ecef_to_geodetic,
    enu_basis,
    enu_to_ecef,
    geodetic_to_ecef,
    gmst_rad,
)
from sarsim.trajectory.spaceborne import _solve_kepler_eccentric_anomaly

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "fixtures"


def _kepler_scenario(inclination_deg: float = 53.0, pulse_count: int = 256) -> ScenarioSpec:
    return ScenarioSpec(
        name="kepler_53_test",
        trajectory=TrajectorySpec(
            type="spaceborne_kepler",
            epoch=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
            kepler=KeplerianElements(
                semi_major_axis_m=WGS84_A + 550_000.0,
                eccentricity=0.0,
                inclination_deg=inclination_deg,
                raan_deg=30.0,
                arg_perigee_deg=0.0,
                mean_anomaly_deg=15.0,
            ),
            pulse_count=pulse_count,
            prf_hz=1.0,
        ),
        waveform=WaveformSpec(
            type="lfm",
            center_freq_hz=9.6e9,
            bandwidth_hz=150e6,
            pulse_duration_s=20e-6,
            prf_hz=1.0,
            sample_rate_hz=200e6,
        ),
        antenna=AntennaSpec(
            gain_db=35.0,
            beamwidth_az_deg=1.0,
            beamwidth_el_deg=2.0,
            polarizations=["HH"],
        ),
        rf=RFSpec(noise_figure_db=3.0, temp_k=290.0),
        scene=SceneSpec(),
        processing=ProcessingSpec(
            mode="spotlight",
            algorithm="bp",
            grid_size=(64, 64),
            pixel_spacing_m=(1.0, 1.0),
        ),
    )


def test_protocols_and_wgs84_roundtrip() -> None:
    assert isinstance(SpaceborneTrajectoryProvider(), TrajectoryProvider)
    assert isinstance(AirborneSplineTrajectoryProvider(), TrajectoryProvider)

    lat, lon, alt = 37.4219999, -122.0840575, 1234.5
    ecef = geodetic_to_ecef(lat, lon, alt)
    lat_rt, lon_rt, alt_rt = ecef_to_geodetic(ecef)
    assert abs(float(lat_rt) - lat) < 1e-10
    assert abs(float(lon_rt) - lon) < 1e-10
    assert abs(float(alt_rt) - alt) < 1e-6

    enu_in = np.array([[0.0, 0.0, 0.0], [100.0, -250.0, 42.5], [-50.0, 75.0, 1000.0]])
    ecef_pts = enu_to_ecef(enu_in, lat, lon, alt)
    enu_rt = ecef_to_enu(ecef_pts, lat, lon, alt)
    assert float(np.max(np.abs(enu_rt - enu_in))) < 1e-8


def test_leo_tle_offline_and_attitude() -> None:
    spec = load_scenario(FIXTURES_DIR / "scenarios" / "leo_spotlight.yaml")
    provider = SpaceborneTrajectoryProvider(off_nadir_deg=30.0, look_side="right")
    table = provider.sample(spec)
    _ts, pos_ecef, vel_ecef, pos_eci, vel_eci = provider.propagate_states(spec)

    _, _, alt_m = ecef_to_geodetic(table.arp_pos_ecef)
    assert float(np.min(alt_m)) > 350_000.0
    assert float(np.max(alt_m)) < 450_000.0

    inertial_speed = np.linalg.norm(vel_eci, axis=1)
    assert float(np.min(inertial_speed)) > 7500.0
    assert float(np.max(inertial_speed)) < 7800.0

    # Verify ECEF velocity accounts for Earth rotation (omega x r).
    ecef_speed = np.linalg.norm(vel_ecef, axis=1)
    assert float(np.min(ecef_speed)) > 7100.0
    assert float(np.max(ecef_speed)) < 7600.0
    assert np.all(np.isfinite(pos_eci))

    q_norms = np.linalg.norm(table.attitude_quat, axis=1)
    assert float(np.max(np.abs(q_norms - 1.0))) < 1e-12

    # Check body +Z boresight points exactly at aim_point_ecef.
    rot = Rotation.from_quat(table.attitude_quat, scalar_first=True)
    boresight = rot.apply(np.array([0.0, 0.0, 1.0]))
    los = table.aim_point_ecef[np.newaxis, :] - table.arp_pos_ecef
    los /= np.linalg.norm(los, axis=1, keepdims=True)
    assert float(np.max(np.abs(np.sum(boresight * los, axis=1) - 1.0))) < 1e-12


def test_kepler_orbit_inclination_from_ecef() -> None:
    spec = _kepler_scenario(inclination_deg=53.0, pulse_count=256)
    provider = SpaceborneTrajectoryProvider()
    table = provider.sample(spec)

    theta = gmst_rad(spec.trajectory.epoch, table.timestamps_s)
    pos_eci, vel_eci = ecef_to_eci(table.arp_pos_ecef, table.arp_vel_ecef, theta)
    h_vec = np.cross(pos_eci, vel_eci)
    h_norm = np.linalg.norm(h_vec, axis=1)
    inc_deg = np.rad2deg(np.arccos(np.clip(h_vec[:, 2] / h_norm, -1.0, 1.0)))
    assert float(np.max(np.abs(inc_deg - 53.0))) < 0.05

    omega_cross_r = np.cross(np.array([0.0, 0.0, WGS84_OMEGA_E]), table.arp_pos_ecef)
    v_eci_mag = np.linalg.norm(table.arp_vel_ecef + omega_cross_r, axis=1)
    expected_v = np.sqrt(3.986004418e14 / (WGS84_A + 550_000.0))
    assert float(np.max(np.abs(v_eci_mag - expected_v))) < 1e-3


def test_airborne_spline_curved_and_linear() -> None:
    spec = load_scenario(FIXTURES_DIR / "scenarios" / "uav_squinted.yaml")
    provider = AirborneSplineTrajectoryProvider()
    table, acc = provider.sample_with_acceleration(spec)

    assert np.all(np.isfinite(table.arp_pos_ecef))
    assert np.all(np.isfinite(table.arp_vel_ecef))
    assert np.all(np.isfinite(acc))
    assert table.arp_pos_ecef.shape == (256, 3)

    # Check finite-difference velocity continuity and acceleration consistency.
    dt = float(table.timestamps_s[1] - table.timestamps_s[0])
    vel_fd = np.gradient(table.arp_pos_ecef, dt, axis=0)
    assert float(np.max(np.abs(vel_fd[2:-2] - table.arp_vel_ecef[2:-2]))) < 0.05
    assert float(np.max(np.abs(np.diff(table.arp_vel_ecef, axis=0)))) < 0.25

    # Linear constant-velocity 2-waypoint spline.
    p0 = enu_to_ecef(np.array([0.0, 0.0, 500.0]), 37.0, -122.0, 0.0)
    p1 = enu_to_ecef(np.array([1000.0, 0.0, 500.0]), 37.0, -122.0, 0.0)
    lin_spec = spec.model_copy(
        update={
            "trajectory": TrajectorySpec(
                type="airborne_spline",
                epoch=spec.trajectory.epoch,
                waypoints=[
                    Waypoint(
                        time_s=0.0,
                        position_ecef_m=(float(p0[0]), float(p0[1]), float(p0[2])),
                    ),
                    Waypoint(
                        time_s=10.0,
                        position_ecef_m=(float(p1[0]), float(p1[1]), float(p1[2])),
                    ),
                ],
                pulse_count=101,
                prf_hz=10.0,
            ),
            "waveform": spec.waveform.model_copy(update={"prf_hz": 10.0}),
        }
    )
    lin_table, lin_acc = provider.sample_with_acceleration(lin_spec)
    lin_speeds = np.linalg.norm(lin_table.arp_vel_ecef, axis=1)
    assert float(np.max(np.abs(lin_speeds - 100.0))) < 1e-6
    assert float(np.max(np.abs(lin_acc))) < 1e-6


def test_squint_angle_geometry() -> None:
    lat0, lon0 = 37.0, -122.0
    basis = enu_basis(lat0, lon0)
    east, north, up = basis[:, 0], basis[:, 1], basis[:, 2]
    arp = enu_to_ecef(np.array([0.0, 0.0, 1000.0]), lat0, lon0, 0.0)
    vel = 60.0 * east

    # Broadside target directly north at ground level.
    ground_n = enu_to_ecef(np.array([0.0, 1000.0, 0.0]), lat0, lon0, 0.0)
    assert abs(float(compute_squint_angle_deg(arp, vel, ground_n))) < 0.01

    # Construct +15 deg forward and -15 deg aft targets in the slant plane.
    slant_broadside = ground_n - arp
    slant_range = float(np.linalg.norm(slant_broadside))
    u_broadside = slant_broadside / slant_range
    for target_deg in (15.0, -15.0):
        rad = float(np.deg2rad(target_deg))
        u_los = np.cos(rad) * u_broadside + np.sin(rad) * east
        aim = arp + slant_range * u_los
        measured = float(compute_squint_angle_deg(arp, vel, aim))
        assert abs(measured - target_deg) < 0.01

    # Ensure local up unit vector is unused only via lint safety check.
    assert abs(float(np.dot(up, east))) < 1e-12
    assert abs(float(np.dot(north, east))) < 1e-12


def test_material_registry_and_unknown_error() -> None:
    expected = {
        "pec",
        "concrete",
        "asphalt",
        "grass",
        "gravel",
        "dry_soil",
        "wet_soil",
        "water_calm",
        "water_choppy",
        "metal_steel",
        "brick",
        "wood",
    }
    assert expected.issubset(DEFAULT_MATERIALS.keys())
    with pytest.raises(ValueError, match="grass"):
        get_material("unobtanium")
    try:
        get_material("bad_mat")
    except ValueError as exc:
        for mat_id in expected:
            assert mat_id in str(exc)


def test_roughen_grass_determinism_water_and_delaunay() -> None:
    flat = load_scene_mesh(FIXTURES_DIR / "scenes" / "flat_ground.obj")
    grass = get_material("grass")
    v1, f1 = roughen_mesh(flat.vertices, flat.faces, grass, seed=42)
    v2, f2 = roughen_mesh(flat.vertices, flat.faces, grass, seed=42)

    assert float(np.max(np.abs(v1 - v2))) == 0.0
    assert np.array_equal(f1, f2)

    # XY bounding box preserved.
    assert float(np.max(np.abs(np.min(v1[:, :2], axis=0) - flat.bounds_min[:2]))) < 1e-12
    assert float(np.max(np.abs(np.max(v1[:, :2], axis=0) - flat.bounds_max[:2]))) < 1e-12

    rms_z = float(np.sqrt(np.mean((v1[:, 2] - np.mean(v1[:, 2])) ** 2)))
    rel_err = abs(rms_z - grass.rms_height_m) / grass.rms_height_m
    assert rel_err < 0.15, f"Expected RMS within 15% of {grass.rms_height_m}, got {rms_z}"

    water = get_material("water_calm")
    vw, fw = roughen_mesh(flat.vertices, flat.faces, water, seed=7)
    all_ok, frac = check_outward_normals_z(compute_face_normals(vw, fw))
    assert all_ok and frac == 1.0

    # PEC zero roughness keeps geometry unchanged.
    vp, fp = roughen_mesh(flat.vertices, flat.faces, get_material("pec"), seed=1)
    assert np.array_equal(vp, flat.vertices)
    assert np.array_equal(fp, flat.faces)

    # Non-rectangular single triangle exercises scipy.spatial.Delaunay branch.
    tri_v = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.5, 1.8, 0.0]], dtype=np.float64)
    tri_f = np.array([[0, 1, 2]], dtype=np.int64)
    dv, df = roughen_mesh(tri_v, tri_f, grass, seed=11)
    assert df.shape[0] > 10
    d_ok, d_frac = check_outward_normals_z(compute_face_normals(dv, df))
    assert d_ok and d_frac == 1.0


def test_trihedral_and_dem_loader(tmp_path: Path) -> None:
    tri = load_scene_mesh(FIXTURES_DIR / "scenes" / "trihedral_1m.obj")
    report = validate_trihedral_orthogonality(tri.vertices, tri.faces, tol=1e-5)
    assert report["max_abs_dot"] < 1e-5
    assert report["consistent_inward"] is True

    dem_path = FIXTURES_DIR / "scenes" / "dem_sample.tif"
    dem_mesh = load_scene_mesh(dem_path)
    with tifffile.TiffFile(dem_path) as tif:
        dem_arr = np.asarray(tif.pages[0].asarray(), dtype=np.float64)
    max_elev_err = float(np.max(np.abs(dem_mesh.vertices[:, 2] - dem_arr.ravel())))
    assert max_elev_err < 0.05
    all_ok, frac = check_outward_normals_z(dem_mesh.normals)
    assert all_ok and frac == 1.0

    # OBJ round-trip via save_mesh_obj + load_scene_mesh.
    out_obj = tmp_path / "dem_export.obj"
    save_mesh_obj(out_obj, dem_mesh.vertices, dem_mesh.faces)
    reloaded = load_scene_mesh(out_obj)
    assert reloaded.faces.shape == dem_mesh.faces.shape
    assert float(np.max(np.abs(reloaded.vertices - dem_mesh.vertices))) < 1e-6


def test_cli_generate_trajectory_and_prepare_scene(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    traj_out = tmp_path / "leo.npz"
    rc = main(
        [
            "generate-trajectory",
            "--scenario",
            str(FIXTURES_DIR / "scenarios" / "leo_spotlight.yaml"),
            "--out",
            str(traj_out),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["pulse_count"] == 256
    data = np.load(traj_out)
    assert data["arp_pos_ecef"].shape == (256, 3)

    uav_out = tmp_path / "uav.npz"
    rc = main(
        [
            "generate-trajectory",
            "--scenario",
            str(FIXTURES_DIR / "scenarios" / "uav_squinted.yaml"),
            "--out",
            str(uav_out),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    uav_data = np.load(uav_out)
    assert "arp_acc_ecef" in uav_data
    assert uav_data["arp_acc_ecef"].shape == (256, 3)

    scene_out = tmp_path / "grass.obj"
    rc = main(
        [
            "prepare-scene",
            "--in",
            str(FIXTURES_DIR / "scenes" / "flat_ground.obj"),
            "--material",
            "grass",
            "--seed",
            "42",
            "--out",
            str(scene_out),
        ]
    )
    assert rc == 0
    scene_sum = json.loads(capsys.readouterr().out)
    assert scene_sum["all_normals_z_pos"] is True
    assert scene_out.exists()

    rc_bad = main(
        [
            "prepare-scene",
            "--in",
            str(FIXTURES_DIR / "scenes" / "flat_ground.obj"),
            "--material",
            "not_a_real_material",
        ]
    )
    assert rc_bad != 0
    err = capsys.readouterr().err
    for mat_id in DEFAULT_MATERIALS:
        assert mat_id in err


def test_look_side_starboard_vs_port_sign() -> None:
    leo_spec = load_scenario(FIXTURES_DIR / "scenarios" / "leo_spotlight.yaml")
    right_tbl = SpaceborneTrajectoryProvider(off_nadir_deg=30.0, look_side="right").sample(leo_spec)
    left_tbl = SpaceborneTrajectoryProvider(off_nadir_deg=30.0, look_side="left").sample(leo_spec)
    mid = right_tbl.arp_pos_ecef.shape[0] // 2
    pos = right_tbl.arp_pos_ecef[mid]
    vel = right_tbl.arp_vel_ecef[mid]
    nadir = -pos / np.linalg.norm(pos)
    starboard = np.cross(nadir, vel)
    starboard /= np.linalg.norm(starboard)
    assert float(np.dot(right_tbl.aim_point_ecef - pos, starboard)) > 0.0
    assert float(np.dot(left_tbl.aim_point_ecef - pos, starboard)) < 0.0

    # Airborne: fly north at (37, -122, 1000) -> starboard is east.
    lat0, lon0 = 37.0, -122.0
    basis = enu_basis(lat0, lon0)
    east, north = basis[:, 0], basis[:, 1]
    p0 = enu_to_ecef(np.array([0.0, -100.0, 1000.0]), lat0, lon0, 0.0)
    p1 = enu_to_ecef(np.array([0.0, 100.0, 1000.0]), lat0, lon0, 0.0)
    base_uav = load_scenario(FIXTURES_DIR / "scenarios" / "uav_squinted.yaml")
    wps = [
        Waypoint(time_s=0.0, position_ecef_m=(float(p0[0]), float(p0[1]), float(p0[2]))),
        Waypoint(time_s=2.0, position_ecef_m=(float(p1[0]), float(p1[1]), float(p1[2]))),
    ]
    uav_right = base_uav.model_copy(
        update={
            "trajectory": TrajectorySpec(
                type="airborne_spline",
                epoch=base_uav.trajectory.epoch,
                waypoints=wps,
                pulse_count=101,
                prf_hz=50.0,
                look_side="right",
            )
        }
    )
    uav_left = uav_right.model_copy(
        update={"trajectory": uav_right.trajectory.model_copy(update={"look_side": "left"})}
    )
    air_provider = AirborneSplineTrajectoryProvider()
    r_air = air_provider.sample(uav_right)
    l_air = air_provider.sample(uav_left)
    air_mid = r_air.arp_pos_ecef[r_air.arp_pos_ecef.shape[0] // 2]
    assert float(np.dot(r_air.aim_point_ecef - air_mid, east)) > 900.0
    assert float(np.dot(l_air.aim_point_ecef - air_mid, east)) < -900.0
    assert abs(float(np.dot(r_air.aim_point_ecef - air_mid, north))) < 1e-2


def test_roughen_multitriangle_tilted_plane_watertight() -> None:
    verts = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.6], [0.0, 2.0, 0.6]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    mat = get_material("dry_soil")
    rv1, rf1 = roughen_mesh(verts, faces, mat, seed=17, spacing_m=0.4)
    rv2, rf2 = roughen_mesh(verts, faces, mat, seed=17, spacing_m=0.4)
    assert np.array_equal(rv1, rv2)
    assert np.array_equal(rf1, rf2)

    edge_counts: Counter[tuple[int, int]] = Counter()
    for a, b, c in rf1:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_counts[(u, v) if u < v else (v, u)] += 1

    counts = list(edge_counts.values())
    assert max(counts) == 2
    assert counts.count(2) > 0
    # Verify outer boundary edges lie on the 4-edge perimeter (no interior seam cracks).
    unrough_v, unrough_f = roughen_mesh(verts, faces, get_material("pec"), seed=17, spacing_m=0.4)
    assert np.array_equal(unrough_v, verts)
    assert np.array_equal(unrough_f, faces)
    boundary_edges = [e for e, cnt in edge_counts.items() if cnt == 1]
    assert len(boundary_edges) == 2 * int(np.ceil(2.0 / 0.4)) + 2 * int(
        np.ceil(np.hypot(2.0, 0.6) / 0.4)
    )


def test_dem_utm_recentering_pixel_area_and_nodata(tmp_path: Path) -> None:
    arr = np.arange(16, dtype=np.float64).reshape(4, 4)

    # Large projected UTM coordinates recenter around (0, 0).
    utm_path = tmp_path / "utm_dem.tif"
    tifffile.imwrite(
        utm_path,
        arr,
        extratags=[
            (33550, "d", 3, (10.0, 10.0, 1.0), True),
            (33922, "d", 6, (0.0, 0.0, 0.0, 500_000.0, 4_100_000.0, 0.0), True),
            (34735, "H", 12, (1, 1, 0, 2, 1024, 0, 1, 1, 1025, 0, 1, 1), True),
        ],
    )
    utm_mesh = load_scene_mesh(utm_path)
    bbox_center_xy = 0.5 * (utm_mesh.bounds_min[:2] + utm_mesh.bounds_max[:2])
    assert float(np.max(np.abs(bbox_center_xy))) < 1e-9
    assert abs(float(utm_mesh.bounds_max[0] - utm_mesh.bounds_min[0]) - 30.0) < 1e-9

    # Small projected coordinates with GTRasterTypeGeoKey=1 apply (+0.5*sx, -0.5*sy) shift.
    area_path = tmp_path / "area_dem.tif"
    tifffile.imwrite(
        area_path,
        arr,
        extratags=[
            (33550, "d", 3, (2.0, 4.0, 1.0), True),
            (33922, "d", 6, (0.0, 0.0, 0.0, 10.0, 20.0, 0.0), True),
            (34735, "H", 12, (1, 1, 0, 2, 1024, 0, 1, 1, 1025, 0, 1, 1), True),
        ],
    )
    area_mesh = load_scene_mesh(area_path)
    assert abs(float(area_mesh.vertices[0, 0]) - 11.0) < 1e-9
    assert abs(float(area_mesh.vertices[0, 1]) - 18.0) < 1e-9

    # GDAL_NODATA tag replaces nodata pixels with finite median (and 0.0 if all nodata).
    nodata_arr = np.array([[10.0, 20.0], [30.0, -9999.0]], dtype=np.float32)
    nodata_path = tmp_path / "nodata_dem.tif"
    tifffile.imwrite(
        nodata_path,
        nodata_arr,
        extratags=[(42113, "s", 6, "-9999\x00", True)],
    )
    nodata_mesh = load_scene_mesh(nodata_path)
    assert np.all(np.isfinite(nodata_mesh.vertices[:, 2]))
    assert abs(float(nodata_mesh.vertices[3, 2]) - 20.0) < 1e-9

    all_nodata_path = tmp_path / "all_nodata_dem.tif"
    tifffile.imwrite(
        all_nodata_path,
        np.full((2, 2), -9999.0, dtype=np.float32),
        extratags=[(42113, "s", 6, "-9999\x00", True)],
    )
    all_nodata_mesh = load_scene_mesh(all_nodata_path)
    assert np.all(all_nodata_mesh.vertices[:, 2] == 0.0)

    # GDAL_NODATA encoded as bytes decodes cleanly before numeric parsing.
    bytes_nodata_path = tmp_path / "bytes_nodata_dem.tif"
    tifffile.imwrite(
        bytes_nodata_path,
        nodata_arr,
        extratags=[(42113, "B", 6, b"-9999\x00", True)],
    )
    bytes_nodata_mesh = load_scene_mesh(bytes_nodata_path)
    assert np.all(np.isfinite(bytes_nodata_mesh.vertices[:, 2]))
    assert abs(float(bytes_nodata_mesh.vertices[3, 2]) - 20.0) < 1e-9

    # GTRasterTypeGeoKey=1 without ModelTiepointTag must not apply pixel-is-area shift.
    notie_path = tmp_path / "notie_area_dem.tif"
    tifffile.imwrite(
        notie_path,
        arr,
        extratags=[
            (33550, "d", 3, (2.0, 4.0, 1.0), True),
            (34735, "H", 12, (1, 1, 0, 2, 1024, 0, 1, 1, 1025, 0, 1, 1), True),
        ],
    )
    notie_mesh = load_scene_mesh(notie_path)
    bbox_center_notie = 0.5 * (notie_mesh.bounds_min[:2] + notie_mesh.bounds_max[:2])
    assert float(np.max(np.abs(bbox_center_notie))) < 1e-9


def test_kepler_empty_tle_nonfinite_schema_and_materials() -> None:
    empty = _solve_kepler_eccentric_anomaly(np.empty(0, dtype=np.float64), ecc=0.2)
    assert empty.shape == (0,)
    assert empty.dtype == np.float64

    bad_tle_spec = _kepler_scenario().model_copy(
        update={
            "trajectory": TrajectorySpec(
                type="spaceborne_tle",
                epoch=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
                tle_lines=(
                    "1 00000U 00000A   26001.00000000  .00000000  00000-0  00000-0 0    00",
                    "2 00000   0.0000   0.0000 0000000   0.0000   0.0000  0.00000000    00",
                ),
                pulse_count=4,
                prf_hz=1.0,
            )
        }
    )
    with pytest.raises(ValueError, match="non-finite"):
        SpaceborneTrajectoryProvider().propagate_states(bad_tle_spec)

    spec = _kepler_scenario()
    with pytest.raises(ValidationError, match="prf_hz"):
        ScenarioSpec.model_validate(
            {
                **spec.model_dump(),
                "waveform": spec.waveform.model_copy(update={"prf_hz": 2.0}).model_dump(),
            }
        )
    with pytest.raises(ValidationError, match="strictly increasing"):
        TrajectorySpec(
            type="airborne_spline",
            epoch=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
            waypoints=[
                Waypoint(time_s=1.0, position_ecef_m=(0.0, 0.0, 0.0)),
                Waypoint(time_s=1.0, position_ecef_m=(1.0, 0.0, 0.0)),
            ],
            pulse_count=2,
            prf_hz=1.0,
        )
    with pytest.raises(ValidationError, match="bandwidth_hz"):
        WaveformSpec(
            type="lfm",
            center_freq_hz=1e9,
            bandwidth_hz=2e9,
            pulse_duration_s=1e-6,
            prf_hz=100.0,
            sample_rate_hz=2.5e9,
        )
    with pytest.raises(ValidationError, match="pulse_duration_s"):
        WaveformSpec(
            type="lfm",
            center_freq_hz=1e9,
            bandwidth_hz=1e8,
            pulse_duration_s=0.02,
            prf_hz=100.0,
            sample_rate_hz=2e8,
        )
    with pytest.raises(ValidationError, match="scale"):
        TransformSpec(scale=(1.0, 0.0, 1.0))

    with pytest.raises(ValueError, match="rel_permittivity_real"):
        MaterialProperties(
            id="bad",
            rel_permittivity_real=0.5,
            rel_permittivity_imag=0.0,
            conductivity_s_m=0.0,
            rms_height_m=0.0,
            correlation_length_m=1.0,
        )
    mat = get_material("dry_soil")
    eps_eff = effective_complex_permittivity(mat, 10e9)
    assert eps_eff.real == mat.rel_permittivity_real
    assert eps_eff.imag < -mat.rel_permittivity_imag
