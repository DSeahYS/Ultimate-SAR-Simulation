from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from sarsim.scene.loader import compute_face_normals, load_scene_mesh
from sarsim.scene.materials import DEFAULT_MATERIALS, MaterialProperties
from sarsim.schema.scenario import ScenarioSpec, TransformSpec

dr: Any
mi: Any
try:
    import drjit as _dr
    import mitsuba as _mi

    dr = _dr
    mi = _mi
except ImportError:
    dr = None
    mi = None

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
UInt32Array = NDArray[np.uint32]
Float32Array = NDArray[np.float32]

BackendMode = Literal["auto", "drjit_cuda_bvh", "mitsuba_optix"]

_BVH_SENTINEL = np.uint32(0xFFFFFFFF)
_DIRECT_TRI_THRESHOLD = 64
_BVH_LEAF_SIZE = 4


@dataclass(slots=True, weakref_slot=True)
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
    if dr is None or mi is None:
        raise RuntimeError(
            "Optional [physics] dependencies (drjit, mitsuba) are required for GPU ray tracing."
        )
    cur = mi.variant()
    if cur is not None and cur.startswith("cuda_"):
        return str(cur)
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

    if scenario.scene.dem_path is not None:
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
    neg_inf = np.float32(-np.inf)
    pos_inf = np.float32(np.inf)
    bmin_np = np.nextafter(np.nextafter(bmin_np, neg_inf), neg_inf)
    bmax_np = np.nextafter(np.nextafter(bmax_np, pos_inf), pos_inf)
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
    if dr is None or mi is None:
        raise RuntimeError(
            "Optional [physics] dependencies (drjit, mitsuba) are required to upload scenes to GPU."
        )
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
