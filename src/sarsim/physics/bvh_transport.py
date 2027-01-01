from __future__ import annotations

from typing import Any

import drjit as dr
import mitsuba as mi

from sarsim.physics.optix_probe import has_functional_optix, probe_optix_prerequisites
from sarsim.physics.scene_compile import _BVH_SENTINEL, _GpuSceneBuffers

__all__ = [
    "_aabb_hit",
    "_intersect_any",
    "_intersect_closest",
    "_moller_trumbore_hit",
    "has_functional_optix",
    "probe_optix_prerequisites",
]


def _moller_trumbore_hit(
    bufs: _GpuSceneBuffers,
    tri_idx: Any,
    rox: Any,
    roy: Any,
    roz: Any,
    rdx: Any,
    rdy: Any,
    rdz: Any,
    t_min: float,
    best_t: Any,
    active: Any,
) -> tuple[Any, Any]:
    v0x = dr.gather(mi.Float, bufs.v0x, tri_idx, active=active)
    v0y = dr.gather(mi.Float, bufs.v0y, tri_idx, active=active)
    v0z = dr.gather(mi.Float, bufs.v0z, tri_idx, active=active)
    e1x = dr.gather(mi.Float, bufs.e1x, tri_idx, active=active)
    e1y = dr.gather(mi.Float, bufs.e1y, tri_idx, active=active)
    e1z = dr.gather(mi.Float, bufs.e1z, tri_idx, active=active)
    e2x = dr.gather(mi.Float, bufs.e2x, tri_idx, active=active)
    e2y = dr.gather(mi.Float, bufs.e2y, tri_idx, active=active)
    e2z = dr.gather(mi.Float, bufs.e2z, tri_idx, active=active)

    px = rdy * e2z - rdz * e2y
    py = rdz * e2x - rdx * e2z
    pz = rdx * e2y - rdy * e2x
    det = e1x * px + e1y * py + e1z * pz
    ok = active & (dr.abs(det) > 1.0e-10)
    inv_det = dr.select(ok, dr.rcp(dr.select(ok, det, 1.0)), 0.0)

    tx = rox - v0x
    ty = roy - v0y
    tz = roz - v0z
    u = (tx * px + ty * py + tz * pz) * inv_det

    qx = ty * e1z - tz * e1y
    qy = tz * e1x - tx * e1z
    qz = tx * e1y - ty * e1x
    v = (rdx * qx + rdy * qy + rdz * qz) * inv_det
    t = (e2x * qx + e2y * qy + e2z * qz) * inv_det

    eps_bary = 1.0e-6
    hit = ok & (u >= -eps_bary) & (v >= -eps_bary) & (u + v <= 1.0 + eps_bary)
    hit = hit & (t > t_min) & (t < best_t)
    return hit, t


def _aabb_hit(
    bufs: _GpuSceneBuffers,
    node: Any,
    rox: Any,
    roy: Any,
    roz: Any,
    inv_dx: Any,
    inv_dy: Any,
    inv_dz: Any,
    t_min: float,
    best_t: Any,
    active: Any,
) -> Any:
    x0 = (dr.gather(mi.Float, bufs.bmin_x, node, active=active) - rox) * inv_dx
    x1 = (dr.gather(mi.Float, bufs.bmax_x, node, active=active) - rox) * inv_dx
    y0 = (dr.gather(mi.Float, bufs.bmin_y, node, active=active) - roy) * inv_dy
    y1 = (dr.gather(mi.Float, bufs.bmax_y, node, active=active) - roy) * inv_dy
    z0 = (dr.gather(mi.Float, bufs.bmin_z, node, active=active) - roz) * inv_dz
    z1 = (dr.gather(mi.Float, bufs.bmax_z, node, active=active) - roz) * inv_dz

    tmin = dr.maximum(dr.maximum(dr.minimum(x0, x1), dr.minimum(y0, y1)), dr.minimum(z0, z1))
    tmax = dr.minimum(dr.minimum(dr.maximum(x0, x1), dr.maximum(y0, y1)), dr.maximum(z0, z1))
    return active & (tmax >= dr.maximum(tmin, t_min)) & (tmin <= best_t)


def _intersect_closest(
    bufs: _GpuSceneBuffers,
    rox: Any,
    roy: Any,
    roz: Any,
    rdx: Any,
    rdy: Any,
    rdz: Any,
    t_min: float,
    active: Any,
) -> tuple[Any, Any]:
    n = dr.width(rox)
    if bufs.optix_scene is not None:
        rays: Any = mi.Ray3f(
            mi.Point3f(rox + t_min * rdx, roy + t_min * rdy, roz + t_min * rdz),
            mi.Vector3f(rdx, rdy, rdz),
        )
        si = bufs.optix_scene.ray_intersect(rays, active=active)
        hit = active & si.is_valid()
        t_out = dr.select(hit, si.t + t_min, 1.0e20)
        tri_out = dr.select(hit, mi.UInt32(si.prim_index), _BVH_SENTINEL)
        return t_out, tri_out

    best_t = dr.full(mi.Float, 1.0e20, n)
    best_tri = dr.full(mi.UInt32, int(_BVH_SENTINEL), n)

    if not bufs.use_bvh:
        n_tris_u = mi.UInt32(bufs.n_tris)
        ti = dr.zeros(mi.UInt32, n)

        def cond(ti: Any, bt: Any, bi: Any) -> Any:
            return active & (ti < n_tris_u)

        def body(ti: Any, bt: Any, bi: Any) -> tuple[Any, Any, Any]:
            hit, t = _moller_trumbore_hit(
                bufs, ti, rox, roy, roz, rdx, rdy, rdz, t_min, bt, active & (ti < n_tris_u)
            )
            bt = dr.select(hit, t, bt)
            bi = dr.select(hit, ti, bi)
            return ti + 1, bt, bi

        _, best_t, best_tri = dr.while_loop(
            state=(ti, best_t, best_tri), cond=cond, body=body, label="mt_closest"
        )
        return best_t, best_tri

    safe_dx = dr.select(dr.abs(rdx) > 1.0e-12, rdx, dr.select(rdx >= 0.0, 1.0e-12, -1.0e-12))
    safe_dy = dr.select(dr.abs(rdy) > 1.0e-12, rdy, dr.select(rdy >= 0.0, 1.0e-12, -1.0e-12))
    safe_dz = dr.select(dr.abs(rdz) > 1.0e-12, rdz, dr.select(rdz >= 0.0, 1.0e-12, -1.0e-12))
    inv_dx = dr.rcp(safe_dx)
    inv_dy = dr.rcp(safe_dy)
    inv_dz = dr.rcp(safe_dz)
    n_nodes_u = mi.UInt32(bufs.n_nodes)
    node = dr.zeros(mi.UInt32, n)

    def bvh_cond(node: Any, bt: Any, bi: Any) -> Any:
        return active & (node < n_nodes_u)

    def bvh_body(node: Any, bt: Any, bi: Any) -> tuple[Any, Any, Any]:
        alive = active & (node < n_nodes_u)
        box_ok = _aabb_hit(bufs, node, rox, roy, roz, inv_dx, inv_dy, inv_dz, t_min, bt, alive)
        tcnt = dr.gather(mi.UInt32, bufs.tri_count, node, active=box_ok)
        tstart = dr.gather(mi.UInt32, bufs.tri_start, node, active=box_ok)
        is_leaf = box_ok & (tcnt > 0)
        is_internal = box_ok & (tcnt == 0)

        end_tri = tstart + tcnt
        ti = tstart

        def leaf_cond(ti: Any, lbt: Any, lbi: Any) -> Any:
            return is_leaf & (ti < end_tri)

        def leaf_body(ti: Any, lbt: Any, lbi: Any) -> tuple[Any, Any, Any]:
            hit, t = _moller_trumbore_hit(
                bufs, ti, rox, roy, roz, rdx, rdy, rdz, t_min, lbt, is_leaf & (ti < end_tri)
            )
            lbt = dr.select(hit, t, lbt)
            lbi = dr.select(hit, ti, lbi)
            return ti + 1, lbt, lbi

        _, bt, bi = dr.while_loop(
            state=(ti, bt, bi), cond=leaf_cond, body=leaf_body, label="bvh_leaf"
        )
        miss = dr.gather(mi.UInt32, bufs.miss_idx, node, active=alive)
        next_node = dr.select(is_internal, node + 1, miss)
        return next_node, bt, bi

    _, best_t, best_tri = dr.while_loop(
        state=(node, best_t, best_tri), cond=bvh_cond, body=bvh_body, label="bvh_closest"
    )
    return best_t, best_tri


def _intersect_any(
    bufs: _GpuSceneBuffers,
    rox: Any,
    roy: Any,
    roz: Any,
    rdx: Any,
    rdy: Any,
    rdz: Any,
    t_min: float,
    t_max: float,
    active: Any,
) -> Any:
    n = dr.width(rox)
    if bufs.optix_scene is not None:
        rays: Any = mi.Ray3f(
            mi.Point3f(rox + t_min * rdx, roy + t_min * rdy, roz + t_min * rdz),
            mi.Vector3f(rdx, rdy, rdz),
        )
        rays.maxt = dr.full(mi.Float, t_max - t_min, n)
        return active & bufs.optix_scene.ray_test(rays, active=active)

    found = dr.zeros(mi.Bool, n)
    t_cap = dr.full(mi.Float, t_max, n)

    if not bufs.use_bvh:
        n_tris_u = mi.UInt32(bufs.n_tris)
        ti = dr.zeros(mi.UInt32, n)

        def cond(ti: Any, f: Any) -> Any:
            return active & (~f) & (ti < n_tris_u)

        def body(ti: Any, f: Any) -> tuple[Any, Any]:
            hit, _ = _moller_trumbore_hit(
                bufs, ti, rox, roy, roz, rdx, rdy, rdz, t_min, t_cap, active & (~f)
            )
            return ti + 1, f | hit

        _, found = dr.while_loop(state=(ti, found), cond=cond, body=body, label="mt_any")
        return found

    safe_dx = dr.select(dr.abs(rdx) > 1.0e-12, rdx, dr.select(rdx >= 0.0, 1.0e-12, -1.0e-12))
    safe_dy = dr.select(dr.abs(rdy) > 1.0e-12, rdy, dr.select(rdy >= 0.0, 1.0e-12, -1.0e-12))
    safe_dz = dr.select(dr.abs(rdz) > 1.0e-12, rdz, dr.select(rdz >= 0.0, 1.0e-12, -1.0e-12))
    inv_dx = dr.rcp(safe_dx)
    inv_dy = dr.rcp(safe_dy)
    inv_dz = dr.rcp(safe_dz)
    n_nodes_u = mi.UInt32(bufs.n_nodes)
    node = dr.zeros(mi.UInt32, n)

    def bvh_cond(node: Any, f: Any) -> Any:
        return active & (~f) & (node < n_nodes_u)

    def bvh_body(node: Any, f: Any) -> tuple[Any, Any]:
        alive = active & (~f) & (node < n_nodes_u)
        box_ok = _aabb_hit(bufs, node, rox, roy, roz, inv_dx, inv_dy, inv_dz, t_min, t_cap, alive)
        tcnt = dr.gather(mi.UInt32, bufs.tri_count, node, active=box_ok)
        tstart = dr.gather(mi.UInt32, bufs.tri_start, node, active=box_ok)
        is_leaf = box_ok & (tcnt > 0)
        is_internal = box_ok & (tcnt == 0)

        end_tri = tstart + tcnt
        ti = tstart

        def leaf_cond(ti: Any, lf: Any) -> Any:
            return is_leaf & (~lf) & (ti < end_tri)

        def leaf_body(ti: Any, lf: Any) -> tuple[Any, Any]:
            hit, _ = _moller_trumbore_hit(
                bufs, ti, rox, roy, roz, rdx, rdy, rdz, t_min, t_cap, is_leaf & (~lf)
            )
            return ti + 1, lf | hit

        _, f = dr.while_loop(state=(ti, f), cond=leaf_cond, body=leaf_body, label="bvh_any_leaf")
        miss = dr.gather(mi.UInt32, bufs.miss_idx, node, active=alive)
        next_node = dr.select(is_internal, node + 1, miss)
        return next_node, f

    _, found = dr.while_loop(state=(node, found), cond=bvh_cond, body=bvh_body, label="bvh_any")
    return found
