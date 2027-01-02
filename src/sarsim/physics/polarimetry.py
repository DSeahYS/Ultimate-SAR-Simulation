from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sarsim.contracts.types import BounceEventTable
from sarsim.physics.analytical import C0, EPS0
from sarsim.physics.scene_compile import FloatArray, SceneTriangleSet, _GpuSceneBuffers

dr: Any
mi: Any
sutils: Any
try:
    import drjit as _dr
    import mitsuba as _mi
    import sionna.rt.utils as _sutils

    dr = _dr
    mi = _mi
    sutils = _sutils
except ImportError:
    dr = None
    mi = None
    sutils = None


def _pol_basis(u_hat: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return right-handed BSA transverse basis (h_hat, v_hat) perpendicular to ``u_hat``."""
    z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(u_hat, z_up))) > 0.999:
        y_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        h_hat = np.cross(y_ref, u_hat)
        h_hat /= float(np.linalg.norm(h_hat))
        v_hat = np.cross(h_hat, u_hat)
        v_hat /= float(np.linalg.norm(v_hat))
        return h_hat, v_hat
    h_hat = np.cross(u_hat, z_up)
    h_hat /= float(np.linalg.norm(h_hat))
    v_hat = np.cross(h_hat, u_hat)
    v_hat /= float(np.linalg.norm(v_hat))
    return h_hat, v_hat


def _c_mul(ar: Any, ai: Any, br: Any, bi: Any) -> tuple[Any, Any]:
    return ar * br - ai * bi, ar * bi + ai * br


def _c_vec_dot_real(
    vxr: Any, vxi: Any, vyr: Any, vyi: Any, vzr: Any, vzi: Any, rx: float, ry: float, rz: float
) -> tuple[Any, Any]:
    return vxr * rx + vyr * ry + vzr * rz, vxi * rx + vyi * ry + vzi * rz


def _c_vec_dot_gpu_real(
    vxr: Any, vxi: Any, vyr: Any, vyi: Any, vzr: Any, vzi: Any, rx: Any, ry: Any, rz: Any
) -> tuple[Any, Any]:
    return vxr * rx + vyr * ry + vzr * rz, vxi * rx + vyi * ry + vzi * rz


def _po_bounce_jones(
    es_r: Any,
    es_i: Any,
    ep_r: Any,
    ep_i: Any,
    rs_r: Any,
    rs_i: Any,
    rp_r: Any,
    rp_i: Any,
    u_nxpx: Any,
    u_nxpy: Any,
    u_nxpz: Any,
    u_nxsx: Any,
    u_nxsy: Any,
    u_nxsz: Any,
    h_hat: FloatArray,
    v_hat: FloatArray,
    h_xu: FloatArray,
    v_xu: FloatArray,
) -> tuple[Any, Any, Any, Any]:
    """Compute Stratton-Chu / PO scattered field projected on (h_hat, v_hat) (up to po_scale)."""
    # TE: eta0 * J = -(1 - R_s) E_s (n x p_in),  M = -(1 + R_s) E_s (n x s)
    omrs_r = 1.0 - rs_r
    omrs_i = -rs_i
    oprs_r = 1.0 + rs_r
    oprs_i = rs_i
    j_te_r, j_te_i = _c_mul(-omrs_r, -omrs_i, es_r, es_i)
    m_te_r, m_te_i = _c_mul(-oprs_r, -oprs_i, es_r, es_i)

    # TM: eta0 * J = +(1 + R_p) E_p (n x s),     M = -(1 - R_p) E_p (n x p_in)
    oprp_r = 1.0 + rp_r
    oprp_i = rp_i
    omrp_r = 1.0 - rp_r
    omrp_i = -rp_i
    j_tm_r, j_tm_i = _c_mul(oprp_r, oprp_i, ep_r, ep_i)
    m_tm_r, m_tm_i = _c_mul(-omrp_r, -omrp_i, ep_r, ep_i)

    ejx_r = j_te_r * u_nxpx + j_tm_r * u_nxsx
    ejx_i = j_te_i * u_nxpx + j_tm_i * u_nxsx
    ejy_r = j_te_r * u_nxpy + j_tm_r * u_nxsy
    ejy_i = j_te_i * u_nxpy + j_tm_i * u_nxsy
    ejz_r = j_te_r * u_nxpz + j_tm_r * u_nxsz
    ejz_i = j_te_i * u_nxpz + j_tm_i * u_nxsz

    mx_r = m_te_r * u_nxsx + m_tm_r * u_nxpx
    mx_i = m_te_i * u_nxsx + m_tm_i * u_nxpx
    my_r = m_te_r * u_nxsy + m_tm_r * u_nxpy
    my_i = m_te_i * u_nxsy + m_tm_i * u_nxpy
    mz_r = m_te_r * u_nxsz + m_tm_r * u_nxpz
    mz_i = m_te_i * u_nxsz + m_tm_i * u_nxpz

    # W(p_rx) = -p_rx . (eta0 * J) + (p_rx x u_hat) . M
    jh_r, jh_i = _c_vec_dot_real(
        ejx_r, ejx_i, ejy_r, ejy_i, ejz_r, ejz_i, float(h_hat[0]), float(h_hat[1]), float(h_hat[2])
    )
    mh_r, mh_i = _c_vec_dot_real(
        mx_r, mx_i, my_r, my_i, mz_r, mz_i, float(h_xu[0]), float(h_xu[1]), float(h_xu[2])
    )
    jv_r, jv_i = _c_vec_dot_real(
        ejx_r, ejx_i, ejy_r, ejy_i, ejz_r, ejz_i, float(v_hat[0]), float(v_hat[1]), float(v_hat[2])
    )
    mv_r, mv_i = _c_vec_dot_real(
        mx_r, mx_i, my_r, my_i, mz_r, mz_i, float(v_xu[0]), float(v_xu[1]), float(v_xu[2])
    )
    return (-jh_r + mh_r), (-jh_i + mh_i), (-jv_r + mv_r), (-jv_i + mv_i)


def _local_reflection_basis(
    rdx: Any, rdy: Any, rdz: Any, nx: Any, ny: Any, nz: Any
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any]:
    """Compute local TE (s), TM (p_in, p_out), and specular direction k_ref."""
    sx_raw = rdy * nz - rdz * ny
    sy_raw = rdz * nx - rdx * nz
    sz_raw = rdx * ny - rdy * nx
    s_norm = dr.sqrt(sx_raw * sx_raw + sy_raw * sy_raw + sz_raw * sz_raw)
    use_alt = s_norm < 1.0e-5
    ax = dr.select(dr.abs(nx) < 0.9, 1.0, 0.0)
    ay = dr.select(dr.abs(nx) < 0.9, 0.0, 1.0)
    alt_x = ny * 0.0 - nz * ay
    alt_y = nz * ax - nx * 0.0
    alt_z = nx * ay - ny * ax
    alt_norm = dr.maximum(dr.sqrt(alt_x * alt_x + alt_y * alt_y + alt_z * alt_z), 1.0e-8)
    inv_s = dr.rcp(dr.maximum(s_norm, 1.0e-8))
    sx = dr.select(use_alt, alt_x / alt_norm, sx_raw * inv_s)
    sy = dr.select(use_alt, alt_y / alt_norm, sy_raw * inv_s)
    sz = dr.select(use_alt, alt_z / alt_norm, sz_raw * inv_s)

    # p_in = s x k_in
    pix = sy * rdz - sz * rdy
    piy = sz * rdx - sx * rdz
    piz = sx * rdy - sy * rdx

    # Specular reflection direction k_ref = k_in - 2 (k_in . n) n
    k_dot_n = rdx * nx + rdy * ny + rdz * nz
    krx = rdx - 2.0 * k_dot_n * nx
    kry = rdy - 2.0 * k_dot_n * ny
    krz = rdz - 2.0 * k_dot_n * nz
    # p_out = s x k_ref
    pox = sy * krz - sz * kry
    poy = sz * krx - sx * krz
    poz = sx * kry - sy * krx
    return sx, sy, sz, pix, piy, piz, pox, poy, poz, krx, kry, krz


def _fresnel_sp_gpu(
    bufs: _GpuSceneBuffers,
    tri_idx: Any,
    cos_ti: Any,
    omega: float,
    hit_valid: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Evaluate Fresnel (R_s, R_p) via ``sionna.rt.utils`` with PEC override."""
    m_idx = dr.gather(mi.UInt32, bufs.mat_idx, tri_idx, active=hit_valid)
    eps_r = dr.gather(mi.Float, bufs.eps_real, m_idx, active=hit_valid)
    eps_i = dr.maximum(dr.gather(mi.Float, bufs.eps_imag, m_idx, active=hit_valid), 0.0)
    sigma = dr.maximum(dr.gather(mi.Float, bufs.conductivity, m_idx, active=hit_valid), 0.0)
    pec_flag = dr.gather(mi.Bool, bufs.is_pec, m_idx, active=hit_valid)

    eff_sigma = sigma + eps_i * (omega * EPS0)
    eta = sutils.complex_relative_permittivity(eps_r, eff_sigma, mi.Float(omega))
    r_te, r_tm = sutils.fresnel_reflection_coefficients_simplified(cos_ti, eta)
    rs_r = dr.select(pec_flag, -1.0, r_te.real)
    rs_i = dr.select(pec_flag, 0.0, r_te.imag)
    rp_r = dr.select(pec_flag, 1.0, r_tm.real)
    rp_i = dr.select(pec_flag, 0.0, r_tm.imag)
    return m_idx, rs_r, rs_i, rp_r, rp_i


def _propagate_reflected_field(
    rs_r: Any,
    rs_i: Any,
    rp_r: Any,
    rp_i: Any,
    es_r: Any,
    es_i: Any,
    ep_r: Any,
    ep_i: Any,
    sx: Any,
    sy: Any,
    sz: Any,
    pox: Any,
    poy: Any,
    poz: Any,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Apply Fresnel s/p reflection Jones matrix and project onto global (x, y, z)."""
    rs_es_r, rs_es_i = _c_mul(rs_r, rs_i, es_r, es_i)
    rp_ep_r, rp_ep_i = _c_mul(rp_r, rp_i, ep_r, ep_i)
    ex_r = rs_es_r * sx + rp_ep_r * pox
    ex_i = rs_es_i * sx + rp_ep_i * pox
    ey_r = rs_es_r * sy + rp_ep_r * poy
    ey_i = rs_es_i * sy + rp_ep_i * poy
    ez_r = rs_es_r * sz + rp_ep_r * poz
    ez_i = rs_es_i * sz + rp_ep_i * poz
    return ex_r, ex_i, ey_r, ey_i, ez_r, ez_i


def _accumulate_po_range_bins(
    *,
    scene: SceneTriangleSet,
    pulse_idx: int,
    bounce: int,
    r0_f64: float,
    scene_center: FloatArray,
    u_hat: FloatArray,
    h_hat: FloatArray,
    v_hat: FloatArray,
    h_xu: FloatArray,
    v_xu: FloatArray,
    k0: float,
    po_coeff: float,
    da: float,
    min_cos_ti: float,
    d_launch: float,
    delta_l_min: float,
    two_way_bin_m: float,
    n_range_bins: int,
    n_total_bins: int,
    emit: Any,
    m_idx: Any,
    hpx: Any,
    hpy: Any,
    hpz: Any,
    t_sum_hit: Any,
    cos_ti: Any,
    nx: Any,
    ny: Any,
    nz: Any,
    sx: Any,
    sy: Any,
    sz: Any,
    pix: Any,
    piy: Any,
    piz: Any,
    eh_s_r: Any,
    eh_s_i: Any,
    eh_p_r: Any,
    eh_p_i: Any,
    ev_s_r: Any,
    ev_s_i: Any,
    ev_p_r: Any,
    ev_p_i: Any,
    rs_r: Any,
    rs_i: Any,
    rp_r: Any,
    rp_i: Any,
    out_p: list[int],
    out_b: list[int],
    out_d: list[float],
    out_r: list[float],
    out_j: list[np.ndarray],
    out_m: list[str],
    out_pos: list[np.ndarray],
) -> None:
    """Apply PO-SBR aperture weighting and coherently accumulate into range bins."""
    # Surface cross products n x p_in and n x s.
    u_nxpx = ny * piz - nz * piy
    u_nxpy = nz * pix - nx * piz
    u_nxpz = nx * piy - ny * pix
    u_nxsx = ny * sz - nz * sy
    u_nxsy = nz * sx - nx * sz
    u_nxsz = nx * sy - ny * sx

    shh_r, shh_i, svh_r, svh_i = _po_bounce_jones(
        eh_s_r, eh_s_i, eh_p_r, eh_p_i, rs_r, rs_i, rp_r, rp_i,
        u_nxpx, u_nxpy, u_nxpz, u_nxsx, u_nxsy, u_nxsz, h_hat, v_hat, h_xu, v_xu,
    )
    shv_r, shv_i, svv_r, svv_i = _po_bounce_jones(
        ev_s_r, ev_s_i, ev_p_r, ev_p_i, rs_r, rs_i, rp_r, rp_i,
        u_nxpx, u_nxpy, u_nxpz, u_nxsx, u_nxsy, u_nxsz, h_hat, v_hat, h_xu, v_xu,
    )

    # Local two-way path delta relative to scene_center (float32-safe at LEO ranges).
    rel_u = (
        (hpx - float(scene_center[0])) * float(u_hat[0])
        + (hpy - float(scene_center[1])) * float(u_hat[1])
        + (hpz - float(scene_center[2])) * float(u_hat[2])
    )
    delta_l = (t_sum_hit - d_launch) - rel_u
    inv_two_way_bin = 1.0 / two_way_bin_m
    f_bin = dr.floor((delta_l - delta_l_min) * inv_two_way_bin)
    rbin = dr.clip(mi.Int32(f_bin), 0, n_range_bins - 1)
    rbin_u = mi.UInt32(rbin)
    delta_l_bin = (mi.Float(rbin_u) + 0.5) * two_way_bin_m + delta_l_min

    # Multiply by j * po_amp * exp(-j * k0 * (delta_l - delta_l_bin)).
    ds_patch = da / dr.maximum(cos_ti, min_cos_ti)
    amp = po_coeff * ds_patch
    phi = -k0 * (delta_l - delta_l_bin)
    sin_p, cos_p = dr.sincos(phi)
    wr = -sin_p * amp
    wi = cos_p * amp

    hh_r, hh_i = _c_mul(shh_r, shh_i, wr, wi)
    hv_r, hv_i = _c_mul(shv_r, shv_i, wr, wi)
    vh_r, vh_i = _c_mul(svh_r, svh_i, wr, wi)
    vv_r, vv_i = _c_mul(svv_r, svv_i, wr, wi)

    pw = (
        hh_r * hh_r + hh_i * hh_i
        + hv_r * hv_r + hv_i * hv_i
        + vh_r * vh_r + vh_i * vh_i
        + vv_r * vv_r + vv_i * vv_i
    )
    bin_key = m_idx * mi.UInt32(n_range_bins) + rbin_u

    acc_hh_r = dr.zeros(mi.Float, n_total_bins)
    acc_hh_i = dr.zeros(mi.Float, n_total_bins)
    acc_hv_r = dr.zeros(mi.Float, n_total_bins)
    acc_hv_i = dr.zeros(mi.Float, n_total_bins)
    acc_vh_r = dr.zeros(mi.Float, n_total_bins)
    acc_vh_i = dr.zeros(mi.Float, n_total_bins)
    acc_vv_r = dr.zeros(mi.Float, n_total_bins)
    acc_vv_i = dr.zeros(mi.Float, n_total_bins)
    acc_pw = dr.zeros(mi.Float, n_total_bins)
    acc_dl = dr.zeros(mi.Float, n_total_bins)
    acc_px = dr.zeros(mi.Float, n_total_bins)
    acc_py = dr.zeros(mi.Float, n_total_bins)
    acc_pz = dr.zeros(mi.Float, n_total_bins)
    acc_cnt = dr.zeros(mi.UInt32, n_total_bins)

    dr.scatter_add(acc_hh_r, hh_r, bin_key, active=emit)
    dr.scatter_add(acc_hh_i, hh_i, bin_key, active=emit)
    dr.scatter_add(acc_hv_r, hv_r, bin_key, active=emit)
    dr.scatter_add(acc_hv_i, hv_i, bin_key, active=emit)
    dr.scatter_add(acc_vh_r, vh_r, bin_key, active=emit)
    dr.scatter_add(acc_vh_i, vh_i, bin_key, active=emit)
    dr.scatter_add(acc_vv_r, vv_r, bin_key, active=emit)
    dr.scatter_add(acc_vv_i, vv_i, bin_key, active=emit)
    dr.scatter_add(acc_pw, pw, bin_key, active=emit)
    dr.scatter_add(acc_dl, pw * delta_l, bin_key, active=emit)
    dr.scatter_add(acc_px, pw * hpx, bin_key, active=emit)
    dr.scatter_add(acc_py, pw * hpy, bin_key, active=emit)
    dr.scatter_add(acc_pz, pw * hpz, bin_key, active=emit)
    dr.scatter_add(acc_cnt, mi.UInt32(1), bin_key, active=emit)

    cnt_np = acc_cnt.numpy()
    nz_idx = np.flatnonzero(cnt_np > 0)
    if nz_idx.size == 0:
        return

    hh_np = acc_hh_r.numpy()[nz_idx] + 1j * acc_hh_i.numpy()[nz_idx]
    hv_np = acc_hv_r.numpy()[nz_idx] + 1j * acc_hv_i.numpy()[nz_idx]
    vh_np = acc_vh_r.numpy()[nz_idx] + 1j * acc_vh_i.numpy()[nz_idx]
    vv_np = acc_vv_r.numpy()[nz_idx] + 1j * acc_vv_i.numpy()[nz_idx]
    pw_np = acc_pw.numpy()[nz_idx]
    dl_np = acc_dl.numpy()[nz_idx]
    px_np = acc_px.numpy()[nz_idx]
    py_np = acc_py.numpy()[nz_idx]
    pz_np = acc_pz.numpy()[nz_idx]

    for i in range(nz_idx.size):
        bk = int(nz_idx[i])
        m_i = bk // n_range_bins
        rb_i = bk % n_range_bins
        dl_bin = (float(rb_i) + 0.5) * two_way_bin_m + delta_l_min
        pw_val = float(pw_np[i])
        if pw_val > 0.0:
            dl_mean = float(dl_np[i]) / pw_val
            pos_mean = (
                np.array(
                    [float(px_np[i]), float(py_np[i]), float(pz_np[i])],
                    dtype=np.float64,
                )
                / pw_val
            )
        else:
            dl_mean = dl_bin
            pos_mean = scene_center.copy()

        # Shift complex phase from dl_bin to dl_mean so RF synthesis stays exact.
        phase_shift = complex(np.exp(1j * k0 * (dl_mean - dl_bin)))
        jones = np.array(
            [
                [hh_np[i] * phase_shift, hv_np[i] * phase_shift],
                [vh_np[i] * phase_shift, vv_np[i] * phase_shift],
            ],
            dtype=np.complex128,
        )
        if not np.all(np.isfinite(jones)) or np.max(np.abs(jones)) <= 0.0:
            continue
        two_way_m = 2.0 * r0_f64 + dl_mean
        out_p.append(pulse_idx)
        out_b.append(bounce)
        out_d.append(two_way_m / C0)
        out_r.append(0.5 * two_way_m)
        out_j.append(jones)
        out_m.append(scene.material_names[m_i])
        out_pos.append(pos_mean)


def coherent_jones_sum(
    bounces: BounceEventTable,
    freq_hz: float,
    pulse_idx: int | None = None,
    bounce_order: int | None = None,
) -> NDArray[np.complex128]:
    """Coherently sum complex 2x2 Jones matrices weighted by ``exp(-j*2*pi*f*delay_s)``."""
    mask = np.ones(bounces.pulse_idx.shape[0], dtype=np.bool_)
    if pulse_idx is not None:
        mask &= bounces.pulse_idx == pulse_idx
    if bounce_order is not None:
        mask &= bounces.bounce_order == bounce_order
    if not np.any(mask):
        return np.zeros((2, 2), dtype=np.complex128)
    delays = bounces.delay_s[mask]
    d_ref = float(np.min(delays))
    phase = np.exp(-1j * 2.0 * math.pi * freq_hz * (delays - d_ref))
    return np.asarray(
        np.sum(bounces.jones[mask] * phase[:, None, None], axis=0), dtype=np.complex128
    )
