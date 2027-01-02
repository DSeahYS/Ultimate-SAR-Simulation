from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sarsim.cli import main
from sarsim.contracts.protocols import RayTracerBackend
from sarsim.physics.analytical import (
    C0,
    dihedral_rcs_m2,
    flat_plate_rcs_m2,
    fresnel_reflection_sp,
    rcs_to_dbsm,
    trihedral_rcs_m2,
)
from sarsim.physics.optix_probe import probe_optix_prerequisites
from sarsim.scene.loader import load_scene_mesh
from sarsim.scene.materials import MaterialProperties, get_material

if TYPE_CHECKING:
    from sarsim.physics.sionna_backend import SionnaRTBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "fixtures" / "benchmarks"
SCENARIO_DIR = REPO_ROOT / "fixtures" / "scenarios"
FREQ_HZ = 10.0e9
WAVELENGTH_M = C0 / FREQ_HZ


def _box_mesh(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x0, x1 = x_range
    y0, y1 = y_range
    z0, z1 = z_range
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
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


def _subdivide_flat_plate(n_side: int) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-0.5, 0.5, n_side + 1, dtype=np.float64)
    ys = np.linspace(-0.5, 0.5, n_side + 1, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    zz = np.zeros_like(xx)
    verts = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    ir, ic = np.mgrid[0:n_side, 0:n_side]
    stride = n_side + 1
    v00 = (ir * stride + ic).ravel()
    v01 = v00 + 1
    v10 = v00 + stride
    v11 = v10 + 1
    faces = np.vstack(
        (np.column_stack((v00, v01, v11)), np.column_stack((v00, v11, v10)))
    ).astype(np.int64)
    return verts, faces


@pytest.fixture(scope="module")
def gpu_backend() -> SionnaRTBackend:
    from sarsim.physics.sionna_backend import SionnaRTBackend

    return SionnaRTBackend(
        max_bounces=5,
        rays_per_lambda=5.0,
        max_rays=250_000,
        range_bin_m=0.05,
        allow_cpu=False,
    )


def test_analytical_formulas_xband() -> None:
    assert abs(rcs_to_dbsm(flat_plate_rcs_m2(1.0, 1.0, WAVELENGTH_M)) - 41.46) < 0.05
    assert abs(rcs_to_dbsm(dihedral_rcs_m2(1.0, 1.0, WAVELENGTH_M)) - 44.47) < 0.05
    assert abs(rcs_to_dbsm(trihedral_rcs_m2(1.0, WAVELENGTH_M)) - 36.68) < 0.05

    # Null of 1 m flat plate occurs when sin(theta) = lambda / a = 0.03.
    null_theta = math.asin(WAVELENGTH_M / 1.0)
    assert flat_plate_rcs_m2(1.0, 1.0, WAVELENGTH_M, theta_rad=null_theta) < 1.0e-12

    rs3, rp3 = fresnel_reflection_sp(1.0, 3.0, 0.0, 0.0, FREQ_HZ)
    rs20, rp20 = fresnel_reflection_sp(1.0, 20.0, 0.0, 0.0, FREQ_HZ)
    assert abs(rs20) > abs(rs3)
    assert abs(rp20) > abs(rp3)
    assert abs(rs3 + rp3) < 1.0e-12

    # High conductivity approaches PEC (R_s -> -1, R_p -> +1).
    rs_pec, rp_pec = fresnel_reflection_sp(0.7, 1.0, 0.0, 1.0e9, FREQ_HZ)
    assert abs(rs_pec - (-1.0)) < 1.0e-3
    assert abs(rp_pec - 1.0) < 1.0e-3


def test_optix_probe_structure() -> None:
    result = probe_optix_prerequisites()
    assert result["status"] in {"PASS", "SKIPPED_WITH_REASON"}
    assert "checks" in result and "reasons" in result
    assert isinstance(result["reasons"], list)
    if result["status"] == "SKIPPED_WITH_REASON":
        assert len(result["reasons"]) >= 1


@pytest.mark.gpu
def test_protocol_and_gpu_backend(gpu_backend: SionnaRTBackend) -> None:
    assert isinstance(gpu_backend, RayTracerBackend)
    assert gpu_backend.variant.startswith("cuda_")
    assert gpu_backend.backend_used in {"drjit_cuda_bvh", "mitsuba_optix"}


@pytest.mark.gpu
def test_flat_plate_boresight_and_sinc(gpu_backend: SionnaRTBackend) -> None:
    from sarsim.physics.sionna_backend import build_triangle_set_from_mesh, coherent_jones_sum

    mesh = load_scene_mesh(BENCH_DIR / "flat_plate_1m.obj")
    scene = build_triangle_set_from_mesh(mesh.vertices, mesh.faces, get_material("pec"))
    angles_deg = np.array([-15.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 15.0], dtype=np.float64)
    r_m = 1000.0
    arp = np.column_stack(
        (
            r_m * np.sin(np.deg2rad(angles_deg)),
            np.zeros_like(angles_deg),
            r_m * np.cos(np.deg2rad(angles_deg)),
        )
    )
    bounces = gpu_backend.trace_local_scene(scene, arp, FREQ_HZ, scene_center=np.zeros(3))
    th_peak = rcs_to_dbsm(flat_plate_rcs_m2(1.0, 1.0, WAVELENGTH_M))

    s0 = coherent_jones_sum(bounces, FREQ_HZ, pulse_idx=4, bounce_order=1)
    hh0 = rcs_to_dbsm(float(abs(s0[0, 0]) ** 2))
    vv0 = rcs_to_dbsm(float(abs(s0[1, 1]) ** 2))
    assert abs(hh0 - th_peak) <= 1.5
    assert abs(vv0 - th_peak) <= 1.5

    # Off-boresight sidelobes match sinc pattern across both near-normal (<2.5 deg) and far angles.
    for idx in (0, 1, 2, 3, 5, 6, 7, 8):
        th_val = flat_plate_rcs_m2(1.0, 1.0, WAVELENGTH_M, theta_rad=math.radians(angles_deg[idx]))
        s_i = coherent_jones_sum(bounces, FREQ_HZ, pulse_idx=idx, bounce_order=1)
        meas_i = rcs_to_dbsm(float(abs(s_i[0, 0]) ** 2))
        assert meas_i < hh0 - 15.0
        assert abs(meas_i - rcs_to_dbsm(th_val)) <= 1.0


@pytest.mark.gpu
def test_dihedral_double_bounce_and_quad_pol(gpu_backend: SionnaRTBackend) -> None:
    from sarsim.physics.sionna_backend import build_triangle_set_from_mesh, coherent_jones_sum

    mesh = load_scene_mesh(BENCH_DIR / "dihedral_1m.obj")
    pec = get_material("pec")
    u_dh = np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    center = np.array([0.25, 0.25, 0.0], dtype=np.float64)

    scene = build_triangle_set_from_mesh(mesh.vertices, mesh.faces, pec)
    bounces = gpu_backend.trace_local_scene(
        scene, (1000.0 * u_dh + center)[np.newaxis, :], FREQ_HZ, scene_center=center
    )
    s1 = coherent_jones_sum(bounces, FREQ_HZ, pulse_idx=0, bounce_order=1)
    s2 = coherent_jones_sum(bounces, FREQ_HZ, pulse_idx=0, bounce_order=2)
    b1_db = rcs_to_dbsm(float(abs(s1[0, 0]) ** 2))
    b2_hh_db = rcs_to_dbsm(float(abs(s2[0, 0]) ** 2))
    b2_vv_db = rcs_to_dbsm(float(abs(s2[1, 1]) ** 2))
    th_db = rcs_to_dbsm(dihedral_rcs_m2(1.0, 1.0, WAVELENGTH_M))

    assert b2_hh_db - b1_db >= 10.0
    assert abs(b2_hh_db - th_db) <= 2.5
    assert abs(b2_vv_db - th_db) <= 2.5

    # 45 deg roll around boresight: HV and VH dominate HH and VV with strict reciprocity.
    rot45 = Rotation.from_rotvec(math.radians(45.0) * u_dh)
    scene45 = build_triangle_set_from_mesh(rot45.apply(mesh.vertices), mesh.faces, pec)
    center45 = rot45.apply(center)
    b45 = gpu_backend.trace_local_scene(
        scene45, (1000.0 * u_dh + center45)[np.newaxis, :], FREQ_HZ, scene_center=center45
    )
    s45 = coherent_jones_sum(b45, FREQ_HZ, pulse_idx=0)
    hh = rcs_to_dbsm(float(abs(s45[0, 0]) ** 2))
    hv = rcs_to_dbsm(float(abs(s45[0, 1]) ** 2))
    vh = rcs_to_dbsm(float(abs(s45[1, 0]) ** 2))
    vv = rcs_to_dbsm(float(abs(s45[1, 1]) ** 2))
    assert min(hv, vh) - max(hh, vv) >= 10.0
    assert abs(hv - vh) < 0.1


@pytest.mark.gpu
def test_trihedral_central_cone(gpu_backend: SionnaRTBackend) -> None:
    from sarsim.physics.sionna_backend import build_triangle_set_from_mesh, coherent_jones_sum

    mesh = load_scene_mesh(BENCH_DIR / "trihedral_1m.obj")
    scene = build_triangle_set_from_mesh(mesh.vertices, mesh.faces, get_material("pec"))
    center = np.array([0.25, 0.25, 0.25], dtype=np.float64)
    u0 = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
    t1 = np.array([1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    t2 = np.cross(u0, t1)
    offsets = [-10.0, -5.0, 0.0, 5.0, 10.0]
    dirs = [u0 * math.cos(math.radians(a)) + t1 * math.sin(math.radians(a)) for a in offsets]
    dirs += [u0 * math.cos(math.radians(a)) + t2 * math.sin(math.radians(a)) for a in (-10.0, 10.0)]
    arp = np.array([center + 1000.0 * d for d in dirs], dtype=np.float64)
    bounces = gpu_backend.trace_local_scene(scene, arp, FREQ_HZ, scene_center=center)
    th_db = rcs_to_dbsm(trihedral_rcs_m2(1.0, WAVELENGTH_M))

    for p_idx in range(len(dirs)):
        s3 = coherent_jones_sum(bounces, FREQ_HZ, pulse_idx=p_idx, bounce_order=3)
        hh_db = rcs_to_dbsm(float(abs(s3[0, 0]) ** 2))
        assert abs(hh_db - th_db) <= 2.5, f"pulse {p_idx}: {hh_db:.2f} vs {th_db:.2f} dBsm"


@pytest.mark.gpu
def test_bvh_matches_direct_moller_trumbore(gpu_backend: SionnaRTBackend) -> None:
    from sarsim.physics.sionna_backend import build_triangle_set_from_mesh, coherent_jones_sum

    # 10 x 10 grid = 200 triangles > _DIRECT_TRI_THRESHOLD (64), forcing threaded BVH path.
    v_sub, f_sub = _subdivide_flat_plate(10)
    assert f_sub.shape[0] == 200
    pec = get_material("pec")
    mesh_2 = load_scene_mesh(BENCH_DIR / "flat_plate_1m.obj")
    s_bvh = build_triangle_set_from_mesh(v_sub, f_sub, pec)
    s_dir = build_triangle_set_from_mesh(mesh_2.vertices, mesh_2.faces, pec)
    arp = np.array([[0.0, 0.0, 1000.0], [100.0, 0.0, 995.0]], dtype=np.float64)
    b_bvh = gpu_backend.trace_local_scene(s_bvh, arp, FREQ_HZ, scene_center=np.zeros(3))
    b_dir = gpu_backend.trace_local_scene(s_dir, arp, FREQ_HZ, scene_center=np.zeros(3))
    for p_idx in range(2):
        s0 = coherent_jones_sum(b_bvh, FREQ_HZ, pulse_idx=p_idx, bounce_order=1)
        s1 = coherent_jones_sum(b_dir, FREQ_HZ, pulse_idx=p_idx, bounce_order=1)
        d0 = rcs_to_dbsm(float(abs(s0[0, 0]) ** 2))
        d1 = rcs_to_dbsm(float(abs(s1[0, 0]) ** 2))
        assert abs(d0 - d1) < 0.05


@pytest.mark.gpu
def test_squint_occlusion_and_permittivity_sweep(gpu_backend: SionnaRTBackend) -> None:
    from sarsim.physics.sionna_backend import build_triangle_set_from_mesh, coherent_jones_sum

    # Occluder concrete box blocks PEC target box at 20 deg squint, clear at 0 deg squint.
    vb, fb = _box_mesh((-0.3, 0.3), (-0.3, 0.3), (0.0, 0.6))
    va, fa = _box_mesh((0.40, 2.00), (2.10, 3.10), (0.0, 2.6))
    verts = np.vstack((vb, va))
    faces = np.vstack((fb, fa + vb.shape[0]))
    mat_idx = np.concatenate(
        (np.zeros(fb.shape[0], dtype=np.int64), np.ones(fa.shape[0], dtype=np.int64))
    )
    scene = build_triangle_set_from_mesh(
        verts,
        faces,
        material=get_material("pec"),
        material_idx=mat_idx,
        materials=[get_material("pec"), get_material("concrete")],
    )
    el = math.radians(25.0)
    u0 = np.array([0.0, math.cos(el), math.sin(el)], dtype=np.float64)
    az20 = math.radians(20.0)
    u20 = np.array(
        [math.sin(az20) * math.cos(el), math.cos(az20) * math.cos(el), math.sin(el)],
        dtype=np.float64,
    )
    arp = np.array([1000.0 * u0, 1000.0 * u20], dtype=np.float64)
    bounces = gpu_backend.trace_local_scene(scene, arp, FREQ_HZ, scene_center=np.zeros(3))
    pec_p0 = np.sum((bounces.pulse_idx == 0) & (bounces.material_id == "pec"))
    pec_p1 = np.sum((bounces.pulse_idx == 1) & (bounces.material_id == "pec"))
    assert pec_p0 > 0
    assert pec_p1 == 0

    # Permittivity sweep eps_r = 3 -> 20 is strictly monotonic.
    fp = load_scene_mesh(BENCH_DIR / "flat_plate_1m.obj")
    vals: list[float] = []
    for er in (3.0, 8.0, 14.0, 20.0):
        mat = MaterialProperties(
            id=f"eps_{er:.0f}",
            rel_permittivity_real=er,
            rel_permittivity_imag=0.0,
            conductivity_s_m=0.0,
            rms_height_m=0.0,
            correlation_length_m=1.0,
            pec=False,
        )
        dscene = build_triangle_set_from_mesh(fp.vertices, fp.faces, mat)
        bd = gpu_backend.trace_local_scene(
            dscene, np.array([[0.0, 0.0, 1000.0]]), FREQ_HZ, scene_center=np.zeros(3)
        )
        sd = coherent_jones_sum(bd, FREQ_HZ, pulse_idx=0, bounce_order=1)
        vals.append(rcs_to_dbsm(float(abs(sd[0, 0]) ** 2)))
    assert all(b > a for a, b in zip(vals[:-1], vals[1:], strict=True)), f"Not monotonic: {vals}"


@pytest.mark.gpu
def test_bounce_layers_wall_ground_range(gpu_backend: SionnaRTBackend) -> None:
    from sarsim.physics.sionna_backend import build_triangle_set_from_mesh

    # Vertical wall at x=0, flat ground at z=0, wing wall at y=-0.6.
    v_wall = np.array(
        [[0.0, -0.6, 0.0], [0.0, 0.8, 0.0], [0.0, 0.8, 1.2], [0.0, -0.6, 1.2]], dtype=np.float64
    )
    f_wall = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    v_gnd = np.array(
        [[0.0, -0.6, 0.0], [1.4, -0.6, 0.0], [1.4, 0.8, 0.0], [0.0, 0.8, 0.0]], dtype=np.float64
    )
    f_gnd = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    v_wing = np.array(
        [[0.0, -0.6, 0.0], [1.4, -0.6, 0.0], [1.4, -0.6, 1.2], [0.0, -0.6, 1.2]], dtype=np.float64
    )
    f_wing = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
    verts = np.vstack((v_wall, v_gnd, v_wing))
    faces = np.vstack((f_wall, f_gnd + 4, f_wing + 8))
    scene = build_triangle_set_from_mesh(verts, faces, get_material("pec"))

    r0 = 1000.0
    u_hat = np.array([1.0, 0.0, 1.0], dtype=np.float64) / math.sqrt(2.0)
    bounces = gpu_backend.trace_local_scene(
        scene, (r0 * u_hat)[np.newaxis, :], FREQ_HZ, scene_center=np.zeros(3)
    )
    m2 = bounces.bounce_order == 2
    assert np.any(m2)
    pw2 = np.sum(np.abs(bounces.jones[m2]) ** 2, axis=(1, 2))
    peak_r2 = float(bounces.slant_range_m[m2][int(np.argmax(pw2))])
    assert abs(peak_r2 - r0) < 0.06


def test_pol_basis_right_handed_and_zenith() -> None:
    from sarsim.physics.diffraction import _pol_basis as diff_pol_basis
    from sarsim.physics.polarimetry import _pol_basis as pol_pol_basis

    dirs: list[np.ndarray] = [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0),
    ]
    for uz_mag in (0.9985, 0.9995, 1.0):
        xy = math.sqrt(max(1.0 - uz_mag * uz_mag, 0.0))
        for sgn in (1.0, -1.0):
            dirs.append(np.array([xy, 0.0, sgn * uz_mag], dtype=np.float64))
            dirs.append(np.array([0.0, xy, sgn * uz_mag], dtype=np.float64))

    for fn in (pol_pol_basis, diff_pol_basis):
        for u in dirs:
            u_n = u / float(np.linalg.norm(u))
            h, v = fn(u_n)
            assert np.allclose(np.linalg.norm(h), 1.0, atol=1.0e-12)
            assert np.allclose(np.linalg.norm(v), 1.0, atol=1.0e-12)
            assert abs(float(np.dot(h, u_n))) < 1.0e-12
            assert abs(float(np.dot(v, u_n))) < 1.0e-12
            assert abs(float(np.dot(h, v))) < 1.0e-12
            assert np.allclose(np.cross(h, v), -u_n, atol=1.0e-12)


@pytest.mark.gpu
def test_offset_target_ray_launch(gpu_backend: SionnaRTBackend) -> None:
    from sarsim.physics.polarimetry import _pol_basis
    from sarsim.physics.sionna_backend import build_triangle_set_from_mesh, coherent_jones_sum

    mesh = load_scene_mesh(BENCH_DIR / "flat_plate_1m.obj")
    pec = get_material("pec")
    u_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    h_hat, v_hat = _pol_basis(u_hat)
    r_m = 1000.0
    th_peak = rcs_to_dbsm(flat_plate_rcs_m2(1.0, 1.0, WAVELENGTH_M))

    for offset_m in (40.0, -40.0):
        verts = mesh.vertices + np.array([0.0, 0.0, offset_m], dtype=np.float64)
        scene = build_triangle_set_from_mesh(verts, mesh.faces, pec)
        _, _, _, _, d_launch, _ = gpu_backend._make_ray_grid(
            scene, np.zeros(3), u_hat, h_hat, v_hat, WAVELENGTH_M
        )
        assert d_launch == pytest.approx(offset_m + 2.0, abs=1.0e-9)
        if offset_m < 0.0:
            assert d_launch < 0.0

        bounces = gpu_backend.trace_local_scene(
            scene, (r_m * u_hat)[np.newaxis, :], FREQ_HZ, scene_center=np.zeros(3)
        )
        m1 = bounces.bounce_order == 1
        assert np.any(m1)
        pw = np.sum(np.abs(bounces.jones[m1]) ** 2, axis=(1, 2))
        peak_r = float(bounces.slant_range_m[m1][int(np.argmax(pw))])
        assert abs(peak_r - (r_m - offset_m)) < 0.06
        s0 = coherent_jones_sum(bounces, FREQ_HZ, pulse_idx=0, bounce_order=1)
        assert abs(rcs_to_dbsm(float(abs(s0[0, 0]) ** 2)) - th_peak) <= 1.5
        assert abs(rcs_to_dbsm(float(abs(s0[1, 1]) ** 2)) - th_peak) <= 1.5


@pytest.mark.gpu
def test_large_extent_ray_eps_and_transverse_range_bins(gpu_backend: SionnaRTBackend) -> None:
    from sarsim.physics.sionna_backend import build_triangle_set_from_mesh

    # 45 deg tilted mirror (z=y, normal [0,-1,1]/sqrt(2)) reflects -z rays along -y
    # to a vertical mirror at y=-6 m.
    v_diag = np.array(
        [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]],
        dtype=np.float64,
    )
    f_diag = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    v_vert = np.array(
        [[-0.5, -6.0, -0.5], [0.5, -6.0, -0.5], [0.5, -6.0, 0.5], [-0.5, -6.0, 0.5]],
        dtype=np.float64,
    )
    f_vert = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64) + 4
    transverse_scene = build_triangle_set_from_mesh(
        np.vstack((v_diag, v_vert)), np.vstack((f_diag, f_vert)), get_material("pec")
    )
    r0 = 1000.0
    b_tr = gpu_backend.trace_local_scene(
        transverse_scene,
        np.array([[0.0, 0.0, r0]], dtype=np.float64),
        FREQ_HZ,
        scene_center=np.zeros(3),
    )
    m3 = b_tr.bounce_order == 3
    assert np.any(m3)
    pw3 = np.sum(np.abs(b_tr.jones[m3]) ** 2, axis=(1, 2))
    peak_r3 = float(b_tr.slant_range_m[m3][int(np.argmax(pw3))])
    assert abs(peak_r3 - (r0 + 6.0)) < 0.1

    # Compare dihedral double-bounce phase with and without a distant behind-LOS triangle
    # (extent > 1000 m, triggering ray_eps = 1e-3 m and the 65536 range-bin cap).
    mesh = load_scene_mesh(BENCH_DIR / "dihedral_1m.obj")
    pec = get_material("pec")
    u_dh = np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    center = np.array([0.25, 0.25, 0.0], dtype=np.float64)
    small_scene = build_triangle_set_from_mesh(mesh.vertices, mesh.faces, pec)

    far_pt = center - 1000.0 * u_dh
    v_far = np.array(
        [far_pt, far_pt + np.array([0.05, 0.0, 0.0]), far_pt + np.array([0.0, 0.0, 0.05])],
        dtype=np.float64,
    )
    f_far = np.array([[0, 1, 2]], dtype=np.int64) + mesh.vertices.shape[0]
    large_scene = build_triangle_set_from_mesh(
        np.vstack((mesh.vertices, v_far)), np.vstack((mesh.faces, f_far)), pec
    )
    arp = (r0 * u_dh + center)[np.newaxis, :]
    b_small = gpu_backend.trace_local_scene(small_scene, arp, FREQ_HZ, scene_center=center)
    b_large = gpu_backend.trace_local_scene(large_scene, arp, FREQ_HZ, scene_center=center)

    def _ref_hh(bounces: object) -> complex:
        from sarsim.contracts.types import BounceEventTable

        assert isinstance(bounces, BounceEventTable)
        mask = (bounces.pulse_idx == 0) & (bounces.bounce_order == 2)
        assert np.any(mask)
        delays = bounces.delay_s[mask] - (2.0 * r0 / C0)
        return complex(
            np.sum(bounces.jones[mask, 0, 0] * np.exp(-1j * 2.0 * math.pi * FREQ_HZ * delays))
        )

    hh_small = _ref_hh(b_small)
    hh_large = _ref_hh(b_large)
    assert abs(rcs_to_dbsm(abs(hh_small) ** 2) - rcs_to_dbsm(abs(hh_large) ** 2)) < 0.5
    phase_diff = abs(float(np.angle(hh_large / hh_small)))
    assert phase_diff < 0.05


def test_ptd_fringe_finite_and_continuous_near_boundaries() -> None:
    from sarsim.contracts.types import PlatformStateTable
    from sarsim.physics.diffraction import WedgeEdge, evaluate_mec_edge_events
    from sarsim.trajectory._frames import enu_basis, geodetic_to_ecef

    def _make_states(arp_enu: np.ndarray) -> PlatformStateTable:
        origin = geodetic_to_ecef(37.0, -122.0, 0.0)
        rot = enu_basis(37.0, -122.0)
        return PlatformStateTable(
            timestamps_s=np.zeros(arp_enu.shape[0], dtype=np.float64),
            arp_pos_ecef=origin[None, :] + arp_enu @ rot.T,
            arp_vel_ecef=np.zeros_like(arp_enu),
            attitude_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (arp_enu.shape[0], 1)),
            aim_point_ecef=origin,
        )

    for n_wedge, n2 in (
        (1.5, np.array([-1.0, 0.0, 0.0], dtype=np.float64)),
        (2.0, np.array([0.0, -1.0, 0.0], dtype=np.float64)),
    ):
        edge = WedgeEdge(
            p0_enu=np.array([0.0, 0.0, -0.5]),
            p1_enu=np.array([0.0, 0.0, 0.5]),
            n1=np.array([0.0, 1.0, 0.0]),
            n2=n2,
            n_wedge=n_wedge,
            pec=True,
        )
        r0 = 500.0
        phis = np.array([math.pi / 2.0 - 1.0e-5, math.pi / 2.0, math.pi / 2.0 + 1.0e-5])
        arp_enu = np.column_stack((r0 * np.cos(phis), r0 * np.sin(phis), np.zeros_like(phis)))
        states = _make_states(arp_enu)

        ev_kp = evaluate_mec_edge_events([edge], states, FREQ_HZ, samples_per_wavelength=1.0)
        ev_ptd = evaluate_mec_edge_events(
            [edge],
            states,
            FREQ_HZ,
            samples_per_wavelength=1.0,
            include_stationary_phase=False,
            ptd_fringe=True,
        )
        ev_ptd_default = evaluate_mec_edge_events(
            [edge], states, FREQ_HZ, samples_per_wavelength=1.0, ptd_fringe=True
        )
        ev_sp = evaluate_mec_edge_events(
            [edge],
            states,
            FREQ_HZ,
            samples_per_wavelength=1.0,
            include_stationary_phase=True,
            ptd_fringe=True,
        )
        assert np.all(np.isfinite(ev_ptd.jones))
        assert np.all(np.isfinite(ev_sp.jones))
        assert np.allclose(ev_ptd_default.jones, ev_sp.jones, atol=1.0e-12)
        assert np.allclose(ev_sp.jones, ev_ptd.jones * np.exp(0.25j * math.pi), atol=1.0e-12)

        def _pulse_sums(ev: object) -> np.ndarray:
            from sarsim.contracts.types import BounceEventTable

            assert isinstance(ev, BounceEventTable)
            out = np.zeros((3, 2, 2), dtype=np.complex128)
            for p_i in range(3):
                out[p_i] = np.sum(ev.jones[ev.pulse_idx == p_i], axis=0)
            return out

        s_kp = _pulse_sums(ev_kp)
        s_ptd = _pulse_sums(ev_ptd)
        jump_kp = float(np.max(np.abs(s_kp[2] - s_kp[0])))
        jump_ptd_lr = float(np.max(np.abs(s_ptd[2] - s_ptd[0])))
        jump_ptd_mid = float(np.max(np.abs(s_ptd[1] - s_ptd[0])))
        assert jump_kp > 1.0
        assert jump_ptd_lr < 0.01 * jump_kp
        assert jump_ptd_mid < 0.01 * jump_kp


@pytest.mark.gpu
def test_passive_loss_clamp_weakref_cache_and_dem_merge(
    gpu_backend: SionnaRTBackend, tmp_path: Path
) -> None:
    import gc
    import weakref

    from sarsim.physics.sionna_backend import (
        build_scene_triangles,
        build_triangle_set_from_mesh,
        coherent_jones_sum,
    )
    from sarsim.schema.scenario import load_scenario

    fp = load_scene_mesh(BENCH_DIR / "flat_plate_1m.obj")
    lossless_mat = MaterialProperties(
        id="zero_loss",
        rel_permittivity_real=4.0,
        rel_permittivity_imag=0.0,
        conductivity_s_m=0.0,
        rms_height_m=0.0,
        correlation_length_m=1.0,
        pec=False,
    )

    arp = np.array([[0.0, 0.0, 1000.0]], dtype=np.float64)
    s_gain = build_triangle_set_from_mesh(fp.vertices, fp.faces, lossless_mat)
    s_gain.eps_imag[:] = -5.0
    s_gain.conductivity_s_m[:] = -2.0
    s_zero = build_triangle_set_from_mesh(fp.vertices, fp.faces, lossless_mat)
    j_gain = coherent_jones_sum(
        gpu_backend.trace_local_scene(s_gain, arp, FREQ_HZ, scene_center=np.zeros(3)),
        FREQ_HZ,
        pulse_idx=0,
        bounce_order=1,
    )
    ref = weakref.ref(s_gain)
    del s_gain
    gc.collect()
    assert ref() is None

    j_zero = coherent_jones_sum(
        gpu_backend.trace_local_scene(s_zero, arp, FREQ_HZ, scene_center=np.zeros(3)),
        FREQ_HZ,
        pulse_idx=0,
        bounce_order=1,
    )
    assert np.allclose(j_gain, j_zero, atol=1.0e-5)

    dem_obj = tmp_path / "dem.obj"
    dem_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    base = load_scenario(SCENARIO_DIR / "leo_spotlight.yaml")
    base_tris = build_scene_triangles(base)
    with_dem = base.model_copy(
        update={"scene": base.scene.model_copy(update={"dem_path": dem_obj})}
    )
    merged = build_scene_triangles(with_dem)
    assert merged.faces.shape[0] == base_tris.faces.shape[0] + 1
    assert "dry_soil" in merged.material_names


@pytest.mark.gpu
def test_cli_benchmark_rcs_and_trace(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["benchmark-rcs", "--target", "all", "--rays-per-lambda", "4.0"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["all_pass"] is True
    assert report["backend_used"] in {"drjit_cuda_bvh", "mitsuba_optix"}

    # Trace 8 pulses using a lightweight scenario derived from leo_spotlight.yaml.
    traj_npz = tmp_path / "mini_traj.npz"
    n_p = 8
    import sarkit.wgs84 as wgs84

    srp_ecf = np.asarray(wgs84.geodetic_to_cartesian([37.0, -122.0, 0.0]), dtype=np.float64)
    east = np.asarray(wgs84.east([37.0, -122.0, 0.0]), dtype=np.float64)
    north = np.asarray(wgs84.north([37.0, -122.0, 0.0]), dtype=np.float64)
    up = np.asarray(wgs84.up([37.0, -122.0, 0.0]), dtype=np.float64)
    ts = np.linspace(0.0, 0.007, n_p)
    arp_base = srp_ecf + 1000.0 * (east + north + up) / math.sqrt(3.0)
    vel = np.broadcast_to(50.0 * east[None, :], (n_p, 3)).copy()
    arp = arp_base[None, :] + (ts - ts[n_p // 2])[:, None] * vel
    np.savez(
        traj_npz,
        timestamps_s=ts,
        arp_pos_ecef=arp,
        arp_vel_ecef=vel,
        attitude_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n_p, 1)),
        aim_point_ecef=srp_ecf,
    )
    out_npz = tmp_path / "bounces.npz"
    rc2 = main(
        [
            "trace",
            "--scenario",
            str(SCENARIO_DIR / "leo_spotlight.yaml"),
            "--trajectory",
            str(traj_npz),
            "--out",
            str(out_npz),
            "--max-bounces",
            "3",
            "--rays-per-lambda",
            "2.0",
        ]
    )
    assert rc2 == 0
    trace_sum = json.loads(capsys.readouterr().out)
    assert trace_sum["pulse_count"] == n_p
    assert trace_sum["event_count"] > 0
    assert out_npz.exists()
