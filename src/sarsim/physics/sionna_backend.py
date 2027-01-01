from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt.utils as sutils
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from sarsim.contracts.types import BounceEventTable, PlatformStateTable
from sarsim.physics.analytical import C0, EPS0
from sarsim.physics.optix_probe import has_functional_optix
from sarsim.scene.loader import compute_face_normals, load_scene_mesh
from sarsim.scene.materials import DEFAULT_MATERIALS, MaterialProperties
from sarsim.schema.scenario import ScenarioSpec, TransformSpec
from sarsim.trajectory._frames import ecef_to_enu, ecef_to_geodetic

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
UInt32Array = NDArray[np.uint32]
Float32Array = NDArray[np.float32]

BackendMode = Literal["auto", "drjit_cuda_bvh", "mitsuba_optix"]

_BVH_SENTINEL = np.uint32(0xFFFFFFFF)
_DIRECT_TRI_THRESHOLD = 64
_BVH_LEAF_SIZE = 4


@dataclass(slots=True)
class SceneTriangleSet:
    vertices: FloatArray
    faces: IntArray
    normals: FloatArray
    material_idx: IntArray
    material_names: list[str]
    eps_real: FloatArray
    eps_imag: FloatArray
    conductivity_s_m: FloatArray
    is_pec: NDArray[np.bool_]
    bounds_min: FloatArray
    bounds_max: FloatArray


@dataclass(slots=True)
class _ThreadedBVH:
    bmin_x: Float32Array
    bmin_y: Float32Array
    bmin_z: Float32Array
    bmax_x: Float32Array
    bmax_y: Float32Array
    bmax_z: Float32Array
    tri_start: UInt32Array
    tri_count: UInt32Array
    miss_idx: UInt32Array
    tri_order: IntArray


@dataclass(slots=True)
class _GpuSceneBuffers:
    n_tris: int
    n_nodes: int
    use_bvh: bool
    v0x: Any
    v0y: Any
    v0z: Any
    e1x: Any
    e1y: Any
    e1z: Any
    e2x: Any
    e2y: Any
    e2z: Any
    nx: Any
    ny: Any
    nz: Any
    mat_idx: Any
    eps_real: Any
    eps_imag: Any
    conductivity: Any
    is_pec: Any
    bmin_x: Any | None = None
    bmin_y: Any | None = None
    bmin_z: Any | None = None
    bmax_x: Any | None = None
    bmax_y: Any | None = None
    bmax_z: Any | None = None
    tri_start: Any | None = None
    tri_count: Any | None = None
    miss_idx: Any | None = None
    optix_scene: Any | None = None


def _ensure_variant(allow_cpu: bool = False) -> str:
    """Ensure a CUDA polarized Mitsuba/Dr.Jit variant is active (no silent CPU fallback)."""
    cur = mi.variant()
    if cur is not None and cur.startswith("cuda_"):
        return cur
    if dr.has_backend(dr.JitBackend.CUDA):
        target = "cuda_ad_mono_polarized"
        try:
            mi.set_variant(target)
            probe = dr.arange(mi.Float, 16)
            dr.eval(probe)
            return target
        except Exception as exc:
            if not allow_cpu:
                raise RuntimeError(
                    f"Failed to initialize CUDA Dr.Jit/Mitsuba variant {target!r}: {exc}"
                ) from exc
    elif not allow_cpu:
        raise RuntimeError(
            "Dr.Jit CUDA backend is unavailable; refusing silent CPU fallback. "
            "Pass allow_cpu=True explicitly to override."
        )
    fallback = "llvm_ad_mono_polarized"
    mi.set_variant(fallback)
    return fallback


def _apply_transform(vertices: FloatArray, transform: TransformSpec) -> FloatArray:
    out = np.asarray(vertices, dtype=np.float64).copy()
    if isinstance(transform.scale, (int, float)):
        out *= float(transform.scale)
    else:
        out *= np.asarray(transform.scale, dtype=np.float64)[np.newaxis, :]
    rx, ry, rz = transform.rotation_deg
    if rx != 0.0 or ry != 0.0 or rz != 0.0:
        rot = Rotation.from_euler("xyz", [rx, ry, rz], degrees=True)
        out = np.asarray(rot.apply(out), dtype=np.float64)
    out += np.asarray(transform.translation_m, dtype=np.float64)[np.newaxis, :]
    return out


def _resolve_material(
    material_id: str,
    overrides: dict[str, dict[str, Any]],
) -> MaterialProperties:
    base = DEFAULT_MATERIALS.get(material_id)
    ov = overrides.get(material_id)
    if base is None and ov is None:
        valid = ", ".join(sorted(DEFAULT_MATERIALS))
        raise ValueError(f"Unknown material_id {material_id!r}. Valid materials: {valid}")
    if base is None:
        assert ov is not None
        return MaterialProperties(
            id=material_id,
            rel_permittivity_real=float(ov.get("rel_permittivity_real", 1.0)),
            rel_permittivity_imag=float(ov.get("rel_permittivity_imag", 0.0)),
            conductivity_s_m=float(ov.get("conductivity_s_m", ov.get("sigma_s_m", 0.0))),
            rms_height_m=float(ov.get("rms_height_m", 0.0)),
            correlation_length_m=float(ov.get("correlation_length_m", 1.0)),
            pec=bool(ov.get("pec", False)),
        )
    if ov is None:
        return base
    return MaterialProperties(
        id=material_id,
        rel_permittivity_real=float(ov.get("rel_permittivity_real", base.rel_permittivity_real)),
        rel_permittivity_imag=float(ov.get("rel_permittivity_imag", base.rel_permittivity_imag)),
        conductivity_s_m=float(
            ov.get("conductivity_s_m", ov.get("sigma_s_m", base.conductivity_s_m))
        ),
        rms_height_m=float(ov.get("rms_height_m", base.rms_height_m)),
        correlation_length_m=float(ov.get("correlation_length_m", base.correlation_length_m)),
        pec=bool(ov.get("pec", base.pec)),
    )


def build_scene_triangles(scenario: ScenarioSpec) -> SceneTriangleSet:
    """Load and merge all scene assets and DEM mesh into a flat triangle set."""
    all_verts: list[FloatArray] = []
    all_faces: list[IntArray] = []
    all_mat_idx: list[IntArray] = []
    mat_names: list[str] = []
    mat_props: list[MaterialProperties] = []
    mat_map: dict[str, int] = {}
    vert_offset = 0

    def _register_material(mat_id: str) -> int:
        if mat_id not in mat_map:
            prop = _resolve_material(mat_id, scenario.scene.materials)
            mat_map[mat_id] = len(mat_names)
            mat_names.append(mat_id)
            mat_props.append(prop)
        return mat_map[mat_id]

    for asset in scenario.scene.assets:
        loaded = load_scene_mesh(asset.path)
        verts = _apply_transform(loaded.vertices, asset.transform)
        faces = loaded.faces + vert_offset
        vert_offset += verts.shape[0]
        m_idx = _register_material(asset.material_id)
        all_verts.append(verts)
        all_faces.append(faces)
        all_mat_idx.append(np.full(faces.shape[0], m_idx, dtype=np.int64))

    if scenario.scene.dem_path is not None and not scenario.scene.assets:
        dem = load_scene_mesh(scenario.scene.dem_path)
        m_idx = _register_material("dry_soil")
        all_verts.append(dem.vertices)
        all_faces.append(dem.faces + vert_offset)
        all_mat_idx.append(np.full(dem.faces.shape[0], m_idx, dtype=np.int64))

    if not all_verts:
        raise ValueError("Scenario scene contains no geometry assets")

    vertices = np.vstack(all_verts).astype(np.float64)
    faces = np.vstack(all_faces).astype(np.int64)
    normals = compute_face_normals(vertices, faces)
    material_idx = np.concatenate(all_mat_idx).astype(np.int64)

    return SceneTriangleSet(
        vertices=vertices,
        faces=faces,
        normals=normals,
        material_idx=material_idx,
        material_names=mat_names,
        eps_real=np.array([m.rel_permittivity_real for m in mat_props], dtype=np.float64),
        eps_imag=np.array([m.rel_permittivity_imag for m in mat_props], dtype=np.float64),
        conductivity_s_m=np.array([m.conductivity_s_m for m in mat_props], dtype=np.float64),
        is_pec=np.array([m.pec for m in mat_props], dtype=np.bool_),
        bounds_min=np.min(vertices, axis=0),
        bounds_max=np.max(vertices, axis=0),
    )


def build_triangle_set_from_mesh(
    vertices: FloatArray,
    faces: IntArray,
    material: MaterialProperties,
    material_idx: NDArray[np.integer[Any]] | None = None,
    materials: list[MaterialProperties] | None = None,
) -> SceneTriangleSet:
    """Build a ``SceneTriangleSet`` directly from in-memory triangle arrays."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    norms = compute_face_normals(verts, tris)
    mats = materials if materials is not None else [material]
    m_idx = (
        np.asarray(material_idx, dtype=np.int64)
        if material_idx is not None
        else np.zeros(tris.shape[0], dtype=np.int64)
    )
    return SceneTriangleSet(
        vertices=verts,
        faces=tris,
        normals=norms,
        material_idx=m_idx,
        material_names=[m.id for m in mats],
        eps_real=np.array([m.rel_permittivity_real for m in mats], dtype=np.float64),
        eps_imag=np.array([m.rel_permittivity_imag for m in mats], dtype=np.float64),
        conductivity_s_m=np.array([m.conductivity_s_m for m in mats], dtype=np.float64),
        is_pec=np.array([m.pec for m in mats], dtype=np.bool_),
        bounds_min=np.min(verts, axis=0),
        bounds_max=np.max(verts, axis=0),
    )


def _build_threaded_bvh(vertices: FloatArray, faces: IntArray) -> _ThreadedBVH:
    """Build a stackless pre-order threaded binary BVH (zero GPU stack required)."""
    n_tris = faces.shape[0]
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)

    order = np.arange(n_tris, dtype=np.int64)
    bmin_list: list[FloatArray] = []
    bmax_list: list[FloatArray] = []
    tstart_list: list[int] = []
    tcount_list: list[int] = []
    miss_list: list[int] = []

    def _emit(start: int, end: int) -> int:
        node_idx = len(bmin_list)
        sub = order[start:end]
        nmin = np.min(tri_min[sub], axis=0)
        nmax = np.max(tri_max[sub], axis=0)
        bmin_list.append(nmin)
        bmax_list.append(nmax)
        tstart_list.append(0)
        tcount_list.append(0)
        miss_list.append(int(_BVH_SENTINEL))

        count = end - start
        if count <= _BVH_LEAF_SIZE:
            tstart_list[node_idx] = start
            tcount_list[node_idx] = count
            return node_idx

        c_sub = centroids[sub]
        ext = np.max(c_sub, axis=0) - np.min(c_sub, axis=0)
        axis = int(np.argmax(ext))
        if ext[axis] <= 1e-12:
            tstart_list[node_idx] = start
            tcount_list[node_idx] = count
            return node_idx

        rel_sort = np.argsort(c_sub[:, axis], kind="mergesort")
        order[start:end] = sub[rel_sort]
        mid = start + count // 2
        left_idx = _emit(start, mid)
        right_idx = _emit(mid, end)
        miss_list[left_idx] = right_idx
        return node_idx

    _emit(0, n_tris)

    # Fix subtree-exit miss pointers cleanly in a single recursive pass.
    n_nodes = len(bmin_list)
    miss_arr = np.full(n_nodes, int(_BVH_SENTINEL), dtype=np.int64)

    def _fix_miss(idx: int, parent_miss: int) -> None:
        miss_arr[idx] = parent_miss
        if tcount_list[idx] == 0:
            left_idx = idx + 1
            right_idx = int(miss_list[left_idx])
            _fix_miss(left_idx, right_idx)
            _fix_miss(right_idx, parent_miss)

    _fix_miss(0, int(_BVH_SENTINEL))

    bmin_np = np.vstack(bmin_list).astype(np.float32)
    bmax_np = np.vstack(bmax_list).astype(np.float32)
    return _ThreadedBVH(
        bmin_x=bmin_np[:, 0],
        bmin_y=bmin_np[:, 1],
        bmin_z=bmin_np[:, 2],
        bmax_x=bmax_np[:, 0],
        bmax_y=bmax_np[:, 1],
        bmax_z=bmax_np[:, 2],
        tri_start=np.array(tstart_list, dtype=np.uint32),
        tri_count=np.array(tcount_list, dtype=np.uint32),
        miss_idx=miss_arr.astype(np.uint32),
        tri_order=order,
    )


def _upload_scene(scene: SceneTriangleSet, use_optix: bool) -> _GpuSceneBuffers:
    n_tris = int(scene.faces.shape[0])
    use_bvh = (not use_optix) and n_tris > _DIRECT_TRI_THRESHOLD
    if use_bvh:
        bvh = _build_threaded_bvh(scene.vertices, scene.faces)
        faces = scene.faces[bvh.tri_order]
        normals = scene.normals[bvh.tri_order]
        mat_idx_np = scene.material_idx[bvh.tri_order]
    else:
        bvh = None
        faces = scene.faces
        normals = scene.normals
        mat_idx_np = scene.material_idx

    v0 = scene.vertices[faces[:, 0]].astype(np.float32)
    v1 = scene.vertices[faces[:, 1]].astype(np.float32)
    v2 = scene.vertices[faces[:, 2]].astype(np.float32)
    e1 = v1 - v0
    e2 = v2 - v0
    n_f32 = normals.astype(np.float32)

    bufs = _GpuSceneBuffers(
        n_tris=n_tris,
        n_nodes=int(bvh.bmin_x.shape[0]) if bvh is not None else 0,
        use_bvh=use_bvh,
        v0x=mi.Float(v0[:, 0]),
        v0y=mi.Float(v0[:, 1]),
        v0z=mi.Float(v0[:, 2]),
        e1x=mi.Float(e1[:, 0]),
        e1y=mi.Float(e1[:, 1]),
        e1z=mi.Float(e1[:, 2]),
        e2x=mi.Float(e2[:, 0]),
        e2y=mi.Float(e2[:, 1]),
        e2z=mi.Float(e2[:, 2]),
        nx=mi.Float(n_f32[:, 0]),
        ny=mi.Float(n_f32[:, 1]),
        nz=mi.Float(n_f32[:, 2]),
        mat_idx=mi.UInt32(mat_idx_np.astype(np.uint32)),
        eps_real=mi.Float(scene.eps_real.astype(np.float32)),
        eps_imag=mi.Float(scene.eps_imag.astype(np.float32)),
        conductivity=mi.Float(scene.conductivity_s_m.astype(np.float32)),
        is_pec=mi.Bool(scene.is_pec.astype(np.bool_)),
    )
    if bvh is not None:
        bufs.bmin_x = mi.Float(bvh.bmin_x)
        bufs.bmin_y = mi.Float(bvh.bmin_y)
        bufs.bmin_z = mi.Float(bvh.bmin_z)
        bufs.bmax_x = mi.Float(bvh.bmax_x)
        bufs.bmax_y = mi.Float(bvh.bmax_y)
        bufs.bmax_z = mi.Float(bvh.bmax_z)
        bufs.tri_start = mi.UInt32(bvh.tri_start)
        bufs.tri_count = mi.UInt32(bvh.tri_count)
        bufs.miss_idx = mi.UInt32(bvh.miss_idx)

    if use_optix:
        mesh = mi.Mesh(
            "sarsim_scene",
            vertex_count=int(scene.vertices.shape[0]),
            face_count=n_tris,
        )
        params = mi.traverse(mesh)
        params["vertex_positions"] = mi.Float(scene.vertices.astype(np.float32).ravel())
        params["faces"] = mi.UInt32(scene.faces.astype(np.uint32).ravel())
        params.update()
        bufs.optix_scene = mi.load_dict({"type": "scene", "mesh": mesh})

    return bufs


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


def _pol_basis(u_hat: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return right-handed BSA transverse basis (h_hat, v_hat) perpendicular to ``u_hat``."""
    z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(u_hat, z_up))) > 0.999:
        y_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        h_hat = np.cross(y_ref, u_hat)
        h_hat /= float(np.linalg.norm(h_hat))
        v_hat = np.cross(u_hat, h_hat)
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


class SionnaRTBackend:
    """GPU PO-SBR full-polarimetric ray-tube integrator on Dr.Jit/Mitsuba 3.

    Automatically uses Mitsuba OptiX ``scene.ray_intersect`` when a functional
    OptiX runtime (exporting ``optixQueryFunctionTable``) is available, and
    otherwise executes a pure Dr.Jit CUDA ray tracer (direct Moller-Trumbore
    for small scenes, stackless threaded BVH for larger meshes) on ``sm_120``.
    Fresnel dielectric reflection coefficients reuse ``sionna.rt.utils``.
    """

    def __init__(
        self,
        max_bounces: int = 5,
        rays_per_lambda: float = 4.0,
        max_rays: int = 250_000,
        range_bin_m: float = 0.05,
        backend_mode: BackendMode = "auto",
        allow_cpu: bool = False,
        min_cos_ti: float = 0.1,
    ) -> None:
        if max_bounces < 1:
            raise ValueError("max_bounces must be >= 1")
        if rays_per_lambda <= 0.0:
            raise ValueError("rays_per_lambda must be > 0")
        if max_rays < 1:
            raise ValueError("max_rays must be >= 1")
        if range_bin_m <= 0.0:
            raise ValueError("range_bin_m must be > 0")

        self.max_bounces = int(max_bounces)
        self.rays_per_lambda = float(rays_per_lambda)
        self.max_rays = int(max_rays)
        self.range_bin_m = float(range_bin_m)
        self.backend_mode: BackendMode = backend_mode
        self.allow_cpu = bool(allow_cpu)
        self.min_cos_ti = float(min_cos_ti)

        self.variant = _ensure_variant(allow_cpu=self.allow_cpu)
        self.optix_available, self.optix_detail = has_functional_optix()
        if backend_mode == "mitsuba_optix":
            if not self.optix_available:
                raise RuntimeError(
                    f"backend_mode='mitsuba_optix' requested, but OptiX unavailable: "
                    f"{self.optix_detail}"
                )
            self.backend_used = "mitsuba_optix"
        elif backend_mode == "drjit_cuda_bvh":
            self.backend_used = "drjit_cuda_bvh"
        else:
            self.backend_used = "mitsuba_optix" if self.optix_available else "drjit_cuda_bvh"

        self._scene_cache_key: int | None = None
        self._gpu_scene: _GpuSceneBuffers | None = None

    def _get_gpu_scene(self, scene: SceneTriangleSet) -> _GpuSceneBuffers:
        key = id(scene)
        if self._gpu_scene is None or self._scene_cache_key != key:
            self._gpu_scene = _upload_scene(scene, use_optix=(self.backend_used == "mitsuba_optix"))
            self._scene_cache_key = key
        return self._gpu_scene

    def _make_ray_grid(
        self,
        scene: SceneTriangleSet,
        scene_center: FloatArray,
        u_hat: FloatArray,
        h_hat: FloatArray,
        v_hat: FloatArray,
        wavelength_m: float,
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
        u_span = float(np.max(us) - np.min(us))
        d_launch = max(u_span, 1.0) + 2.0

        ds = wavelength_m / self.rays_per_lambda
        w = max(h_max - h_min, ds)
        h = max(v_max - v_min, ds)
        nx = max(1, int(math.ceil(w / ds)))
        ny = max(1, int(math.ceil(h / ds)))
        if nx * ny > self.max_rays:
            scale = math.sqrt((nx * ny) / float(self.max_rays))
            nx = max(1, int(math.floor(nx / scale)))
            ny = max(1, int(math.floor(ny / scale)))
        dx = w / float(nx)
        dy = h / float(ny)
        da = dx * dy

        h_coords = h_min + (np.arange(nx, dtype=np.float64) + 0.5) * dx
        v_coords = v_min + (np.arange(ny, dtype=np.float64) + 0.5) * dy
        return h_coords, v_coords, np.array([nx, ny], dtype=np.float64), us, d_launch, da

    def _trace_single_pulse(
        self,
        bufs: _GpuSceneBuffers,
        scene: SceneTriangleSet,
        pulse_idx: int,
        arp_enu: FloatArray,
        scene_center: FloatArray,
        freq_hz: float,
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

        h_coords, v_coords, dims, us_corners, d_launch, da = self._make_ray_grid(
            scene, scene_center, u_hat, h_hat, v_hat, wavelength_m
        )
        nx_grid, ny_grid = int(dims[0]), int(dims[1])
        n_rays = nx_grid * ny_grid
        n_mats = len(scene.material_names)

        # Conservative two-way path-delta binning range around scene center.
        u_half = max(float(np.max(np.abs(us_corners))), 0.5)
        two_way_bin_m = 2.0 * self.range_bin_m
        delta_l_min = -2.0 * u_half * max(self.max_bounces, 2) - 2.0 * self.range_bin_m
        delta_l_max = 2.0 * u_half * max(self.max_bounces, 2) + 2.0 * self.range_bin_m
        n_range_bins = max(1, int(math.ceil((delta_l_max - delta_l_min) / two_way_bin_m)))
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

        scene_extent = float(np.linalg.norm(scene.bounds_max - scene.bounds_min))
        ray_eps = max(2.0e-5, 1.0e-5 * scene_extent)
        po_coeff = math.sqrt(math.pi) / wavelength_m
        inv_two_way_bin = 1.0 / two_way_bin_m

        out_p: list[int] = []
        out_b: list[int] = []
        out_d: list[float] = []
        out_r: list[float] = []
        out_j: list[np.ndarray] = []
        out_m: list[str] = []
        out_pos: list[np.ndarray] = []

        for bounce in range(1, self.max_bounces + 1):
            t_hit, tri_idx = _intersect_closest(
                bufs, rox, roy, roz, rdx, rdy, rdz, ray_eps, active
            )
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

            # Local TE (s) and TM (p_in, p_out) polarization basis.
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

            # Material Fresnel coefficients via sionna.rt.utils (PEC override: R_s=-1, R_p=+1).
            m_idx = dr.gather(mi.UInt32, bufs.mat_idx, tri_idx, active=hit_valid)
            eps_r = dr.gather(mi.Float, bufs.eps_real, m_idx, active=hit_valid)
            eps_i = dr.gather(mi.Float, bufs.eps_imag, m_idx, active=hit_valid)
            sigma = dr.gather(mi.Float, bufs.conductivity, m_idx, active=hit_valid)
            pec_flag = dr.gather(mi.Bool, bufs.is_pec, m_idx, active=hit_valid)

            eff_sigma = sigma + eps_i * (omega * EPS0)
            eta = sutils.complex_relative_permittivity(eps_r, eff_sigma, mi.Float(omega))
            r_te, r_tm = sutils.fresnel_reflection_coefficients_simplified(cos_ti, eta)
            rs_r = dr.select(pec_flag, -1.0, r_te.real)
            rs_i = dr.select(pec_flag, 0.0, r_te.imag)
            rp_r = dr.select(pec_flag, 1.0, r_tm.real)
            rp_i = dr.select(pec_flag, 0.0, r_tm.imag)

            # Decompose incoming H-tx and V-tx fields into (s, p_in).
            eh_s_r, eh_s_i = _c_vec_dot_gpu_real(
                ehx_r, ehx_i, ehy_r, ehy_i, ehz_r, ehz_i, sx, sy, sz
            )
            eh_p_r, eh_p_i = _c_vec_dot_gpu_real(
                ehx_r, ehx_i, ehy_r, ehy_i, ehz_r, ehz_i, pix, piy, piz
            )
            ev_s_r, ev_s_i = _c_vec_dot_gpu_real(
                evx_r, evx_i, evy_r, evy_i, evz_r, evz_i, sx, sy, sz
            )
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
            blocked = _intersect_any(
                bufs, sox, soy, soz, sdx, sdy, sdz, ray_eps, 1.0e6, cand_vis
            )
            emit = cand_vis & (~blocked)

            if bool(dr.any(emit)):
                # Surface cross products n x p_in and n x s.
                u_nxpx = ny * piz - nz * piy
                u_nxpy = nz * pix - nx * piz
                u_nxpz = nx * piy - ny * pix
                u_nxsx = ny * sz - nz * sy
                u_nxsy = nz * sx - nx * sz
                u_nxsz = nx * sy - ny * sx

                shh_r, shh_i, svh_r, svh_i = _po_bounce_jones(
                    eh_s_r,
                    eh_s_i,
                    eh_p_r,
                    eh_p_i,
                    rs_r,
                    rs_i,
                    rp_r,
                    rp_i,
                    u_nxpx,
                    u_nxpy,
                    u_nxpz,
                    u_nxsx,
                    u_nxsy,
                    u_nxsz,
                    h_hat,
                    v_hat,
                    h_xu,
                    v_xu,
                )
                shv_r, shv_i, svv_r, svv_i = _po_bounce_jones(
                    ev_s_r,
                    ev_s_i,
                    ev_p_r,
                    ev_p_i,
                    rs_r,
                    rs_i,
                    rp_r,
                    rp_i,
                    u_nxpx,
                    u_nxpy,
                    u_nxpz,
                    u_nxsx,
                    u_nxsy,
                    u_nxsz,
                    h_hat,
                    v_hat,
                    h_xu,
                    v_xu,
                )

                # Local two-way path delta relative to scene_center (float32-safe at LEO ranges).
                rel_u = (
                    (hpx - float(scene_center[0])) * float(u_hat[0])
                    + (hpy - float(scene_center[1])) * float(u_hat[1])
                    + (hpz - float(scene_center[2])) * float(u_hat[2])
                )
                delta_l = (t_sum_hit - d_launch) - rel_u
                f_bin = dr.floor((delta_l - delta_l_min) * inv_two_way_bin)
                rbin = dr.clip(mi.Int32(f_bin), 0, n_range_bins - 1)
                rbin_u = mi.UInt32(rbin)
                delta_l_bin = (mi.Float(rbin_u) + 0.5) * two_way_bin_m + delta_l_min

                # Multiply by j * po_amp * exp(-j * k0 * (delta_l - delta_l_bin)).
                ds_patch = da / dr.maximum(cos_ti, self.min_cos_ti)
                amp = po_coeff * ds_patch
                phi = -k0 * (delta_l - delta_l_bin)
                sin_p, cos_p = dr.sincos(phi)
                # j * (cos_p + j sin_p) = -sin_p + j cos_p
                wr = -sin_p * amp
                wi = cos_p * amp

                hh_r, hh_i = _c_mul(shh_r, shh_i, wr, wi)
                hv_r, hv_i = _c_mul(shv_r, shv_i, wr, wi)
                vh_r, vh_i = _c_mul(svh_r, svh_i, wr, wi)
                vv_r, vv_i = _c_mul(svv_r, svv_i, wr, wi)

                pw = (
                    hh_r * hh_r
                    + hh_i * hh_i
                    + hv_r * hv_r
                    + hv_i * hv_i
                    + vh_r * vh_r
                    + vh_i * vh_i
                    + vv_r * vv_r
                    + vv_i * vv_i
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
                if nz_idx.size > 0:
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
                            pos_mean = np.array(
                                [float(px_np[i]), float(py_np[i]), float(pz_np[i])],
                                dtype=np.float64,
                            ) / pw_val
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

            if bounce == self.max_bounces:
                break

            # Propagate specular reflected fields to bounce k + 1.
            rhs_r, rhs_i = _c_mul(rs_r, rs_i, eh_s_r, eh_s_i)
            rhp_r, rhp_i = _c_mul(rp_r, rp_i, eh_p_r, eh_p_i)
            ehx_r = rhs_r * sx + rhp_r * pox
            ehx_i = rhs_i * sx + rhp_i * pox
            ehy_r = rhs_r * sy + rhp_r * poy
            ehy_i = rhs_i * sy + rhp_i * poy
            ehz_r = rhs_r * sz + rhp_r * poz
            ehz_i = rhs_i * sz + rhp_i * poz

            rvs_r, rvs_i = _c_mul(rs_r, rs_i, ev_s_r, ev_s_i)
            rvp_r, rvp_i = _c_mul(rp_r, rp_i, ev_p_r, ev_p_i)
            evx_r = rvs_r * sx + rvp_r * pox
            evx_i = rvs_i * sx + rvp_i * pox
            evy_r = rvs_r * sy + rvp_r * poy
            evy_i = rvs_i * sy + rvp_i * poy
            evz_r = rvs_r * sz + rvp_r * poz
            evz_i = rvs_i * sz + rvp_i * poz

            rox = hpx + ray_eps * nx
            roy = hpy + ray_eps * ny
            roz = hpz + ray_eps * nz
            rdx = krx
            rdy = kry
            rdz = krz
            t_sum = t_sum_hit
            active = hit_valid

        return out_p, out_b, out_d, out_r, out_j, out_m, out_pos

    def trace_local_scene(
        self,
        scene: SceneTriangleSet,
        arp_enu: FloatArray,
        freq_hz: float,
        scene_center: FloatArray | None = None,
    ) -> BounceEventTable:
        """Trace a local ENU scene for platform positions ``arp_enu`` of shape ``(N, 3)``."""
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
        bufs = self._get_gpu_scene(scene)

        all_p: list[int] = []
        all_b: list[int] = []
        all_d: list[float] = []
        all_r: list[float] = []
        all_j: list[np.ndarray] = []
        all_m: list[str] = []
        all_pos: list[np.ndarray] = []

        for p_idx in range(arp.shape[0]):
            op, ob, od, orng, oj, om, opos = self._trace_single_pulse(
                bufs, scene, p_idx, arp[p_idx], center, freq_hz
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

    def trace(
        self,
        scenario: ScenarioSpec,
        platform: PlatformStateTable,
    ) -> BounceEventTable:
        """Trace ``scenario`` along ``platform`` (conforms to ``RayTracerBackend``)."""
        scene = build_scene_triangles(scenario)
        if platform.aim_point_ecef.ndim == 1:
            ref_ecef = platform.aim_point_ecef
        else:
            ref_ecef = platform.aim_point_ecef[platform.aim_point_ecef.shape[0] // 2]
        lat0, lon0, alt0 = ecef_to_geodetic(ref_ecef)
        arp_enu = ecef_to_enu(
            platform.arp_pos_ecef,
            float(lat0),
            float(lon0),
            float(alt0),
        )
        return self.trace_local_scene(
            scene=scene,
            arp_enu=arp_enu,
            freq_hz=float(scenario.waveform.center_freq_hz),
            scene_center=np.zeros(3, dtype=np.float64),
        )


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
