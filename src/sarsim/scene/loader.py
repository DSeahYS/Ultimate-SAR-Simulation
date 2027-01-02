from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import trimesh
from numpy.typing import NDArray

from sarsim.trajectory._frames import WGS84_A, WGS84_E2

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_MESH_EXTENSIONS = {".obj", ".ply", ".gltf", ".glb"}
_DEM_EXTENSIONS = {".tif", ".tiff"}


@dataclass(slots=True)
class LoadedMesh:
    vertices: FloatArray
    faces: IntArray
    normals: FloatArray
    bounds_min: FloatArray
    bounds_max: FloatArray


def compute_face_normals(vertices: FloatArray, faces: IntArray) -> FloatArray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.asarray(cross / safe, dtype=np.float64)


def check_outward_normals_z(normals: FloatArray, min_z: float = 0.0) -> tuple[bool, float]:
    if normals.shape[0] == 0:
        return False, 0.0
    pos = normals[:, 2] > min_z
    frac = float(np.mean(pos))
    return bool(np.all(pos)), frac


def validate_trihedral_orthogonality(
    vertices: FloatArray,
    faces: IntArray,
    tol: float = 1e-5,
) -> dict[str, Any]:
    normals = compute_face_normals(vertices, faces)
    if normals.shape[0] != 3:
        raise ValueError(f"Expected 3 faces for trihedral reflector, got {normals.shape[0]}")

    dots = {
        "n0_dot_n1": float(np.dot(normals[0], normals[1])),
        "n1_dot_n2": float(np.dot(normals[1], normals[2])),
        "n2_dot_n0": float(np.dot(normals[2], normals[0])),
    }
    max_abs_dot = max(abs(v) for v in dots.values())
    if max_abs_dot >= tol:
        raise ValueError(f"Trihedral faces not orthogonal within {tol}: {dots}")

    mesh_center = np.mean(vertices, axis=0)
    inward_dots: list[float] = []
    for idx, face in enumerate(faces):
        face_center = np.mean(vertices[face], axis=0)
        to_center = mesh_center - face_center
        inward_dots.append(float(np.dot(normals[idx], to_center)))
    consistent_inward = all(d > 0.0 for d in inward_dots)
    return {
        "normals": normals.tolist(),
        "pairwise_dots": dots,
        "max_abs_dot": max_abs_dot,
        "consistent_inward": consistent_inward,
        "inward_dots": inward_dots,
    }


def _dem_to_enu_mesh(path: Path, dem_spacing_m: float) -> LoadedMesh:
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if not isinstance(page, tifffile.TiffPage):
            raise TypeError(f"Expected TiffPage for DEM GeoTIFF, got {type(page)!r}")
        raw_dem = page.asarray()
        dem = np.asarray(raw_dem, dtype=np.float64)
        if dem.ndim != 2:
            raise ValueError(f"DEM GeoTIFF must be 2D, got shape {dem.shape}")

        tags = page.tags
        nodata_tag = tags.get(42113)  # GDAL_NODATA
        if nodata_tag is not None:
            raw_val = nodata_tag.value
            raw_text = (
                raw_val.decode("ascii", errors="ignore")
                if isinstance(raw_val, (bytes, bytearray))
                else str(raw_val)
            )
            raw_nodata = raw_text.strip().rstrip("\x00")
            try:
                parsed_nodata = float(raw_nodata)
            except ValueError:
                parsed_nodata = None
            if parsed_nodata is not None:
                if np.isnan(parsed_nodata):
                    nodata_mask = np.isnan(dem)
                else:
                    if np.issubdtype(raw_dem.dtype, np.floating):
                        typed_nodata = float(np.asarray(parsed_nodata, dtype=raw_dem.dtype))
                    else:
                        typed_nodata = parsed_nodata
                    nodata_mask = np.isclose(dem, typed_nodata, rtol=0.0, atol=1e-12) | (
                        dem == typed_nodata
                    )
                if np.any(nodata_mask):
                    finite_valid = dem[(~nodata_mask) & np.isfinite(dem)]
                    fill_value = float(np.median(finite_valid)) if finite_valid.size > 0 else 0.0
                    dem = np.where(nodata_mask, fill_value, dem)

        if np.any(~np.isfinite(dem)):
            raise ValueError("DEM GeoTIFF contains NaN or Inf elevation values")

        scale_tag = tags.get(33550)  # ModelPixelScaleTag
        tie_tag = tags.get(33922)  # ModelTiepointTag
        geokey_tag = tags.get(34735)  # GeoKeyDirectoryTag

        rows, cols = dem.shape
        if scale_tag is not None:
            sx, sy = float(scale_tag.value[0]), float(scale_tag.value[1])
        else:
            sx, sy = float(dem_spacing_m), float(dem_spacing_m)

        is_geographic = False
        raster_type: int | None = None
        if geokey_tag is not None:
            gk = list(geokey_tag.value)
            # GeoKey entries are quadruplets after the 4-element header.
            for idx in range(4, len(gk) - 3, 4):
                if gk[idx] == 1024 and gk[idx + 3] == 2:
                    is_geographic = True
                elif gk[idx] == 1025:
                    raster_type = int(gk[idx + 3])
        elif scale_tag is not None and abs(sx) < 1e-2 and abs(sy) < 1e-2:
            is_geographic = True

        if tie_tag is not None:
            tv = tie_tag.value
            i0, j0, _k0, x0, y0, z0 = (float(tv[m]) for m in range(6))
        else:
            i0 = (cols - 1) * 0.5
            j0 = (rows - 1) * 0.5
            x0, y0, z0 = 0.0, 0.0, 0.0

        if tie_tag is not None and raster_type == 1:
            x0 += 0.5 * sx
            y0 -= 0.5 * sy

        if is_geographic:
            lat_center_deg = y0 - ((rows - 1) * 0.5 - j0) * sy
            lat0_rad = float(np.deg2rad(lat_center_deg))
            sin_lat = float(np.sin(lat0_rad))
            cos_lat = float(np.cos(lat0_rad))
            w2 = 1.0 - WGS84_E2 * sin_lat * sin_lat
            m_rad = WGS84_A * (1.0 - WGS84_E2) / (w2**1.5)
            n_rad = WGS84_A / float(np.sqrt(w2))
            dx_m = float(np.deg2rad(sx)) * n_rad * cos_lat
            dy_m = float(np.deg2rad(sy)) * m_rad
            origin_x = 0.0
            origin_y = 0.0
        else:
            dx_m = sx
            dy_m = sy
            origin_x = x0
            origin_y = y0

    xs = origin_x + (np.arange(cols, dtype=np.float64) - i0) * dx_m
    ys = origin_y - (np.arange(rows, dtype=np.float64) - j0) * dy_m
    if not is_geographic and (abs(origin_x) > 1e4 or abs(origin_y) > 1e4):
        xs = xs - 0.5 * float(xs[0] + xs[-1])
        ys = ys - 0.5 * float(ys[0] + ys[-1])
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    zz = dem + z0
    vertices = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))

    ir, ic = np.mgrid[0 : rows - 1, 0 : cols - 1]
    v00 = (ir * cols + ic).ravel()
    v01 = v00 + 1
    v10 = v00 + cols
    v11 = v10 + 1
    tri_a = np.column_stack((v00, v10, v11))
    tri_b = np.column_stack((v00, v11, v01))
    faces = np.vstack((tri_a, tri_b)).astype(np.int64)
    normals = compute_face_normals(vertices, faces)
    return LoadedMesh(
        vertices=vertices,
        faces=faces,
        normals=normals,
        bounds_min=np.min(vertices, axis=0),
        bounds_max=np.max(vertices, axis=0),
    )


def load_scene_mesh(path: Path, dem_spacing_m: float = 1.0) -> LoadedMesh:
    mesh_path = Path(path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"Scene file not found: {mesh_path}")
    suffix = mesh_path.suffix.lower()
    if suffix in _DEM_EXTENSIONS:
        return _dem_to_enu_mesh(mesh_path, dem_spacing_m=dem_spacing_m)
    if suffix not in _MESH_EXTENSIONS:
        supported = ", ".join(sorted(_MESH_EXTENSIONS | _DEM_EXTENSIONS))
        raise ValueError(f"Unsupported scene file extension {suffix!r}; supported: {supported}")

    loaded = trimesh.load(mesh_path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError(f"Scene file contains no triangle meshes: {mesh_path}")
        concat = trimesh.util.concatenate(geoms)
        if not isinstance(concat, trimesh.Trimesh):
            raise TypeError(f"Concatenated geometry is not Trimesh: {type(concat)!r}")
        mesh = concat
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise TypeError(f"Unexpected trimesh object type {type(loaded)!r} for {mesh_path}")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = compute_face_normals(vertices, faces)
    return LoadedMesh(
        vertices=vertices,
        faces=faces,
        normals=normals,
        bounds_min=np.min(vertices, axis=0),
        bounds_max=np.max(vertices, axis=0),
    )


def save_mesh_obj(
    path: Path,
    vertices: FloatArray,
    faces: IntArray,
    normals: FloatArray | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)

    lines: list[str] = ["# sarsim mesh\n"]
    lines.extend(f"v {x:.8f} {y:.8f} {z:.8f}\n" for x, y, z in verts)
    if normals is not None:
        norms = np.asarray(normals, dtype=np.float64)
        lines.extend(f"vn {nx:.8f} {ny:.8f} {nz:.8f}\n" for nx, ny, nz in norms)
    f1 = tris + 1
    lines.extend(f"f {a} {b} {c}\n" for a, b, c in f1)

    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(lines)
    return out_path
