from __future__ import annotations

import math

import drjit as dr
import mitsuba as mi
import numpy as np

from sarsim.contracts.types import BounceEventTable
from sarsim.physics.analytical import C0
from sarsim.physics.bvh_transport import _intersect_any, _intersect_closest
from sarsim.physics.polarimetry import (
    _accumulate_po_range_bins,
    _c_vec_dot_gpu_real,
    _fresnel_sp_gpu,
    _local_reflection_basis,
    _pol_basis,
    _propagate_reflected_field,
)
from sarsim.physics.scene_compile import (
    _BVH_SENTINEL,
    FloatArray,
    SceneTriangleSet,
    _GpuSceneBuffers,
)


def _make_ray_grid(
    scene: SceneTriangleSet,
    scene_center: FloatArray,
    u_hat: FloatArray,
    h_hat: FloatArray,
    v_hat: FloatArray,
    wavelength_m: float,
    rays_per_lambda: float,
    max_rays: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float, float]:
    bmin, bmax = scene.bounds_min, scene.bounds_max
    corners = np.array(
        [
            [x, y, z]
            for x in (bmin[0], bmax[0])
            for y in (bmin[1], bmax[1])
            for z in (bmin[2], bmax[2])
        ],
        dtype=np.float64,
    )
    rel = corners - scene_center[np.newaxis, :]
    hs = rel @ h_hat
    vs = rel @ v_hat
    us = rel @ u_hat
    h_min, h_max = float(np.min(hs)), float(np.max(hs))
    v_min, v_max = float(np.min(vs)), float(np.max(vs))
    d_launch = float(np.max(us)) + 2.0

    ds = wavelength_m / rays_per_lambda
    w = max(h_max - h_min, ds)
    h = max(v_max - v_min, ds)
    nx = max(1, int(math.ceil(w / ds)))
    ny = max(1, int(math.ceil(h / ds)))
    if nx * ny > max_rays:
        scale = math.sqrt((nx * ny) / float(max_rays))
        nx = max(1, int(math.floor(nx / scale)))
        ny = max(1, int(math.floor(ny / scale)))
    dx = w / float(nx)
    dy = h / float(ny)
    da = dx * dy

    h_coords = h_min + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    v_coords = v_min + (np.arange(ny, dtype=np.float64) + 0.5) * dy
    return h_coords, v_coords, np.array([nx, ny], dtype=np.float64), us, d_launch, da


def _trace_single_pulse(
    bufs: _GpuSceneBuffers,
    scene: SceneTriangleSet,
    pulse_idx: int,
    arp_enu: FloatArray,
    scene_center: FloatArray,
    freq_hz: float,
    *,
    max_bounces: int,
    rays_per_lambda: float,
    max_rays: int,
    range_bin_m: float,
    min_cos_ti: float,
) -> tuple[
    list[int],
    list[int],
    list[float],
    list[float],
    list[np.ndarray],
    list[str],
    list[np.ndarray],
]:
    vec = arp_enu - scene_center
    r0_f64 = float(np.linalg.norm(vec))
    if r0_f64 <= 0.0:
        raise ValueError("Platform position coincides with scene center")
    u_hat = vec / r0_f64
    h_hat, v_hat = _pol_basis(u_hat)
    h_xu = np.cross(h_hat, u_hat)
    v_xu = np.cross(v_hat, u_hat)

    wavelength_m = C0 / freq_hz
    k0 = 2.0 * math.pi / wavelength_m
    omega = 2.0 * math.pi * freq_hz

    h_coords, v_coords, dims, us_corners, d_launch, da = _make_ray_grid(
        scene,
        scene_center,
        u_hat,
        h_hat,
        v_hat,
        wavelength_m,
        rays_per_lambda,
        max_rays,
    )
    nx_grid, ny_grid = int(dims[0]), int(dims[1])
    n_rays = nx_grid * ny_grid
    n_mats = len(scene.material_names)

    # Conservative two-way path-delta binning range around scene center.
    scene_extent = float(np.linalg.norm(scene.bounds_max - scene.bounds_min))
    u_half = max(float(np.max(np.abs(us_corners))), 0.5 * scene_extent, 0.5)
    two_way_bin_m = 2.0 * range_bin_m
    delta_l_min = -2.0 * u_half * max(max_bounces, 2) - 2.0 * range_bin_m
    delta_l_max = 2.0 * u_half * max(max_bounces, 2) + 2.0 * range_bin_m
    n_range_bins = max(1, int(math.ceil((delta_l_max - delta_l_min) / two_way_bin_m)))
    if n_range_bins > 65536:
        two_way_bin_m = (delta_l_max - delta_l_min) / 65536.0
        n_range_bins = 65536
    n_total_bins = n_mats * n_range_bins

    # Launch ray origins directly on GPU via arange.
    h0 = float(h_coords[0])
    v0 = float(v_coords[0])
    dh = float(h_coords[1] - h_coords[0]) if nx_grid > 1 else 0.0
    dv = float(v_coords[1] - v_coords[0]) if ny_grid > 1 else 0.0
    idx = dr.arange(mi.UInt32, n_rays)
    ix = idx % mi.UInt32(nx_grid)
    iy = idx // mi.UInt32(nx_grid)
    hc = h0 + mi.Float(ix) * dh
    vc = v0 + mi.Float(iy) * dv

    base = scene_center + d_launch * u_hat
    rox = float(base[0]) + hc * float(h_hat[0]) + vc * float(v_hat[0])
    roy = float(base[1]) + hc * float(h_hat[1]) + vc * float(v_hat[1])
    roz = float(base[2]) + hc * float(h_hat[2]) + vc * float(v_hat[2])
    rdx = dr.full(mi.Float, float(-u_hat[0]), n_rays)
    rdy = dr.full(mi.Float, float(-u_hat[1]), n_rays)
    rdz = dr.full(mi.Float, float(-u_hat[2]), n_rays)

    # Complex electric fields for H-tx and V-tx polarizations.
    ehx_r = dr.full(mi.Float, float(h_hat[0]), n_rays)
    ehx_i = dr.zeros(mi.Float, n_rays)
    ehy_r = dr.full(mi.Float, float(h_hat[1]), n_rays)
    ehy_i = dr.zeros(mi.Float, n_rays)
    ehz_r = dr.full(mi.Float, float(h_hat[2]), n_rays)
    ehz_i = dr.zeros(mi.Float, n_rays)

    evx_r = dr.full(mi.Float, float(v_hat[0]), n_rays)
    evx_i = dr.zeros(mi.Float, n_rays)
    evy_r = dr.full(mi.Float, float(v_hat[1]), n_rays)
    evy_i = dr.zeros(mi.Float, n_rays)
    evz_r = dr.full(mi.Float, float(v_hat[2]), n_rays)
    evz_i = dr.zeros(mi.Float, n_rays)

    t_sum = dr.zeros(mi.Float, n_rays)
    active = dr.full(mi.Bool, True, n_rays)

    max_coord = float(np.max(np.abs(np.concatenate([scene.bounds_min, scene.bounds_max]))))
    ulp_floor = 4.0 * float(np.finfo(np.float32).eps) * max_coord
    ray_eps = max(min(max(2.0e-5, 1.0e-6 * scene_extent), 1.0e-3), ulp_floor)
    po_coeff = math.sqrt(math.pi) / wavelength_m

    out_p: list[int] = []
    out_b: list[int] = []
    out_d: list[float] = []
    out_r: list[float] = []
    out_j: list[np.ndarray] = []
    out_m: list[str] = []
    out_pos: list[np.ndarray] = []

    for bounce in range(1, max_bounces + 1):
        t_hit, tri_idx = _intersect_closest(bufs, rox, roy, roz, rdx, rdy, rdz, ray_eps, active)
        hit_valid = active & (tri_idx != _BVH_SENTINEL) & (t_hit < 1.0e19)
        if not bool(dr.any(hit_valid)):
            break

        hpx = rox + t_hit * rdx
        hpy = roy + t_hit * rdy
        hpz = roz + t_hit * rdz
        t_sum_hit = t_sum + t_hit

        n_raw_x = dr.gather(mi.Float, bufs.nx, tri_idx, active=hit_valid)
        n_raw_y = dr.gather(mi.Float, bufs.ny, tri_idx, active=hit_valid)
        n_raw_z = dr.gather(mi.Float, bufs.nz, tri_idx, active=hit_valid)
        rd_dot_n = rdx * n_raw_x + rdy * n_raw_y + rdz * n_raw_z
        flip_n = rd_dot_n > 0.0
        nx = dr.select(flip_n, -n_raw_x, n_raw_x)
        ny = dr.select(flip_n, -n_raw_y, n_raw_y)
        nz = dr.select(flip_n, -n_raw_z, n_raw_z)
        cos_ti = dr.clip(-(rdx * nx + rdy * ny + rdz * nz), 1.0e-6, 1.0)

        sx, sy, sz, pix, piy, piz, pox, poy, poz, krx, kry, krz = _local_reflection_basis(
            rdx, rdy, rdz, nx, ny, nz
        )
        m_idx, rs_r, rs_i, rp_r, rp_i = _fresnel_sp_gpu(bufs, tri_idx, cos_ti, omega, hit_valid)

        # Decompose incoming H-tx and V-tx fields into (s, p_in).
        eh_s_r, eh_s_i = _c_vec_dot_gpu_real(ehx_r, ehx_i, ehy_r, ehy_i, ehz_r, ehz_i, sx, sy, sz)
        eh_p_r, eh_p_i = _c_vec_dot_gpu_real(
            ehx_r, ehx_i, ehy_r, ehy_i, ehz_r, ehz_i, pix, piy, piz
        )
        ev_s_r, ev_s_i = _c_vec_dot_gpu_real(evx_r, evx_i, evy_r, evy_i, evz_r, evz_i, sx, sy, sz)
        ev_p_r, ev_p_i = _c_vec_dot_gpu_real(
            evx_r, evx_i, evy_r, evy_i, evz_r, evz_i, pix, piy, piz
        )

        # Visibility test toward radar along +u_hat for PO radiation.
        n_dot_u = nx * float(u_hat[0]) + ny * float(u_hat[1]) + nz * float(u_hat[2])
        sox = hpx + ray_eps * nx
        soy = hpy + ray_eps * ny
        soz = hpz + ray_eps * nz
        sdx = dr.full(mi.Float, float(u_hat[0]), n_rays)
        sdy = dr.full(mi.Float, float(u_hat[1]), n_rays)
        sdz = dr.full(mi.Float, float(u_hat[2]), n_rays)
        cand_vis = hit_valid & (n_dot_u > 1.0e-5)
        blocked = _intersect_any(bufs, sox, soy, soz, sdx, sdy, sdz, ray_eps, 1.0e6, cand_vis)
        emit = cand_vis & (~blocked)

        if bool(dr.any(emit)):
            _accumulate_po_range_bins(
                scene=scene,
                pulse_idx=pulse_idx,
                bounce=bounce,
                r0_f64=r0_f64,
                scene_center=scene_center,
                u_hat=u_hat,
                h_hat=h_hat,
                v_hat=v_hat,
                h_xu=h_xu,
                v_xu=v_xu,
                k0=k0,
                po_coeff=po_coeff,
                da=da,
                min_cos_ti=min_cos_ti,
                d_launch=d_launch,
                delta_l_min=delta_l_min,
                two_way_bin_m=two_way_bin_m,
                n_range_bins=n_range_bins,
                n_total_bins=n_total_bins,
                emit=emit,
                m_idx=m_idx,
                hpx=hpx,
                hpy=hpy,
                hpz=hpz,
                t_sum_hit=t_sum_hit,
                cos_ti=cos_ti,
                nx=nx,
                ny=ny,
                nz=nz,
                sx=sx,
                sy=sy,
                sz=sz,
                pix=pix,
                piy=piy,
                piz=piz,
                eh_s_r=eh_s_r,
                eh_s_i=eh_s_i,
                eh_p_r=eh_p_r,
                eh_p_i=eh_p_i,
                ev_s_r=ev_s_r,
                ev_s_i=ev_s_i,
                ev_p_r=ev_p_r,
                ev_p_i=ev_p_i,
                rs_r=rs_r,
                rs_i=rs_i,
                rp_r=rp_r,
                rp_i=rp_i,
                out_p=out_p,
                out_b=out_b,
                out_d=out_d,
                out_r=out_r,
                out_j=out_j,
                out_m=out_m,
                out_pos=out_pos,
            )

        if bounce == max_bounces:
            break

        # Propagate specular reflected fields to bounce k + 1.
        ehx_r, ehx_i, ehy_r, ehy_i, ehz_r, ehz_i = _propagate_reflected_field(
            rs_r, rs_i, rp_r, rp_i, eh_s_r, eh_s_i, eh_p_r, eh_p_i, sx, sy, sz, pox, poy, poz
        )
        evx_r, evx_i, evy_r, evy_i, evz_r, evz_i = _propagate_reflected_field(
            rs_r, rs_i, rp_r, rp_i, ev_s_r, ev_s_i, ev_p_r, ev_p_i, sx, sy, sz, pox, poy, poz
        )

        rox = hpx + ray_eps * nx
        roy = hpy + ray_eps * ny
        roz = hpz + ray_eps * nz
        rdx = krx
        rdy = kry
        rdz = krz
        t_sum = t_sum_hit + ray_eps * (nx * krx + ny * kry + nz * krz)
        active = hit_valid

    return out_p, out_b, out_d, out_r, out_j, out_m, out_pos


def trace_local_scene_pulses(
    bufs: _GpuSceneBuffers,
    scene: SceneTriangleSet,
    arp_enu: FloatArray,
    freq_hz: float,
    scene_center: FloatArray | None = None,
    *,
    max_bounces: int,
    rays_per_lambda: float,
    max_rays: int,
    range_bin_m: float,
    min_cos_ti: float,
) -> BounceEventTable:
    """Trace all pulses in ``arp_enu`` of shape ``(N, 3)`` into a ``BounceEventTable``."""
    arp = np.asarray(arp_enu, dtype=np.float64)
    if arp.ndim == 1:
        arp = arp[np.newaxis, :]
    if arp.shape[1] != 3:
        raise ValueError(f"arp_enu must have shape (N, 3), got {arp.shape}")

    center = (
        np.asarray(scene_center, dtype=np.float64)
        if scene_center is not None
        else 0.5 * (scene.bounds_min + scene.bounds_max)
    )

    all_p: list[int] = []
    all_b: list[int] = []
    all_d: list[float] = []
    all_r: list[float] = []
    all_j: list[np.ndarray] = []
    all_m: list[str] = []
    all_pos: list[np.ndarray] = []

    for p_idx in range(arp.shape[0]):
        op, ob, od, orng, oj, om, opos = _trace_single_pulse(
            bufs,
            scene,
            p_idx,
            arp[p_idx],
            center,
            freq_hz,
            max_bounces=max_bounces,
            rays_per_lambda=rays_per_lambda,
            max_rays=max_rays,
            range_bin_m=range_bin_m,
            min_cos_ti=min_cos_ti,
        )
        all_p.extend(op)
        all_b.extend(ob)
        all_d.extend(od)
        all_r.extend(orng)
        all_j.extend(oj)
        all_m.extend(om)
        all_pos.extend(opos)

    if not all_p:
        return BounceEventTable(
            pulse_idx=np.zeros((0,), dtype=np.int64),
            bounce_order=np.zeros((0,), dtype=np.int64),
            delay_s=np.zeros((0,), dtype=np.float64),
            slant_range_m=np.zeros((0,), dtype=np.float64),
            jones=np.zeros((0, 2, 2), dtype=np.complex128),
            material_id=np.zeros((0,), dtype="<U1"),
            hit_pos_enu=np.zeros((0, 3), dtype=np.float64),
        )

    return BounceEventTable(
        pulse_idx=np.asarray(all_p, dtype=np.int64),
        bounce_order=np.asarray(all_b, dtype=np.int64),
        delay_s=np.asarray(all_d, dtype=np.float64),
        slant_range_m=np.asarray(all_r, dtype=np.float64),
        jones=np.stack(all_j, axis=0).astype(np.complex128),
        material_id=np.asarray(all_m),
        hit_pos_enu=np.stack(all_pos, axis=0).astype(np.float64),
    )
