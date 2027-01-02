"""Exact 3D ENU mesh projection, rasterization, and COCO mask encoding."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from sarsim.trajectory._frames import ecef_to_geodetic, enu_basis

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
UInt8Array = NDArray[np.uint8]
ProjectionPlane = Literal["ground", "slc"]


def _unit(vec: FloatArray) -> FloatArray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1.0e-15 or not math.isfinite(norm):
        raise ValueError(f"Cannot normalize degenerate vector: {vec!r}")
    return np.asarray(vec / norm, dtype=np.float64)


@dataclass(slots=True, frozen=True)
class GridMetadata:
    """Image grid geometry describing how 3D local coordinates map to ``(row, col)``.

    ``e1`` points along increasing column (azimuth) index and ``e2`` points along
    increasing row (range) index, matching ``FastSARBackend`` and NGA SICD layout.
    ``los_vec`` points from ``center`` *toward* the radar platform in the same frame.
    """

    shape: tuple[int, int]
    row_ss_m: float
    col_ss_m: float
    e1: FloatArray
    e2: FloatArray
    center: FloatArray | None = None
    scp_pixel: tuple[float, float] | None = None
    los_vec: FloatArray | None = None
    grazing_angle_deg: float | None = None
    plane: ProjectionPlane = "ground"

    def __post_init__(self) -> None:
        n_rows, n_cols = int(self.shape[0]), int(self.shape[1])
        if n_rows < 1 or n_cols < 1:
            raise ValueError(f"Grid shape must be positive, got {self.shape}")
        if self.row_ss_m <= 0.0 or self.col_ss_m <= 0.0:
            raise ValueError(
                f"Pixel spacings must be positive, got ({self.row_ss_m}, {self.col_ss_m})"
            )
        if self.plane not in {"ground", "slc"}:
            raise ValueError(f"plane must be 'ground' or 'slc', got {self.plane!r}")
        if self.grazing_angle_deg is not None and not (0.0 < float(self.grazing_angle_deg) < 90.0):
            raise ValueError(
                f"grazing_angle_deg must be in (0, 90), got {self.grazing_angle_deg}"
            )
        object.__setattr__(self, "shape", (n_rows, n_cols))
        object.__setattr__(self, "e1", np.asarray(self.e1, dtype=np.float64).reshape(3))
        object.__setattr__(self, "e2", np.asarray(self.e2, dtype=np.float64).reshape(3))
        if self.center is not None:
            object.__setattr__(
                self, "center", np.asarray(self.center, dtype=np.float64).reshape(3)
            )
        if self.los_vec is not None:
            object.__setattr__(
                self, "los_vec", np.asarray(self.los_vec, dtype=np.float64).reshape(3)
            )


def grid_meta_from_fastsar_meta(
    img_meta: Mapping[str, Any],
    *,
    arp_pos_enu: FloatArray | None = None,
    center_enu: FloatArray | None = None,
    plane: ProjectionPlane = "ground",
    grazing_angle_deg: float | None = None,
) -> GridMetadata:
    """Convert ``FastSARBackend.form_image_with_meta`` metadata into ENU ``GridMetadata``."""
    raw_shape = img_meta.get("sicd_shape") or img_meta.get("shape")
    if raw_shape is None or len(raw_shape) != 2:
        raise ValueError("img_meta must define a 2-element 'sicd_shape' or 'shape'")
    shape = (int(raw_shape[0]), int(raw_shape[1]))
    row_ss = float(img_meta["row_ss_m"])
    col_ss = float(img_meta["col_ss_m"])

    if "scp_ecf" in img_meta and "u_row_ecf" in img_meta and "u_col_ecf" in img_meta:
        scp_ecf = np.asarray(img_meta["scp_ecf"], dtype=np.float64)
        lat0, lon0, _alt0 = ecef_to_geodetic(scp_ecf)
        rot_enu_to_ecef = enu_basis(float(lat0), float(lon0))
        u_col_ecf = np.asarray(img_meta["u_col_ecf"], dtype=np.float64)
        u_row_ecf = np.asarray(img_meta["u_row_ecf"], dtype=np.float64)
        e1 = np.asarray(rot_enu_to_ecef.T @ u_col_ecf, dtype=np.float64)
        e2 = np.asarray(rot_enu_to_ecef.T @ u_row_ecf, dtype=np.float64)
    else:
        e1_raw = img_meta.get("e1", img_meta.get("e1_local"))
        e2_raw = img_meta.get("e2", img_meta.get("e2_local"))
        if e1_raw is None or e2_raw is None:
            raise ValueError(
                "img_meta must supply ('scp_ecf', 'u_row_ecf', 'u_col_ecf') or ('e1', 'e2')"
            )
        e1 = np.asarray(e1_raw, dtype=np.float64)
        e2 = np.asarray(e2_raw, dtype=np.float64)

    center = (
        np.asarray(center_enu, dtype=np.float64)
        if center_enu is not None
        else np.asarray(
            img_meta.get("center", img_meta.get("center_local", (0.0, 0.0, 0.0))),
            dtype=np.float64,
        )
    )
    scp_px_raw = img_meta.get("scp_pixel")
    scp_pixel = (
        (float(scp_px_raw[0]), float(scp_px_raw[1])) if scp_px_raw is not None else None
    )

    los_vec: FloatArray | None = None
    if arp_pos_enu is not None:
        los_vec = _unit(np.asarray(arp_pos_enu, dtype=np.float64).reshape(3) - center)
    elif img_meta.get("los_vec") is not None:
        los_vec = _unit(np.asarray(img_meta["los_vec"], dtype=np.float64).reshape(3))

    g_deg = (
        float(grazing_angle_deg)
        if grazing_angle_deg is not None
        else (
            float(img_meta["grazing_angle_deg"])
            if img_meta.get("grazing_angle_deg") is not None
            else None
        )
    )
    return GridMetadata(
        shape=shape,
        row_ss_m=row_ss,
        col_ss_m=col_ss,
        e1=e1,
        e2=e2,
        center=center,
        scp_pixel=scp_pixel,
        los_vec=los_vec,
        grazing_angle_deg=g_deg,
        plane=plane,
    )


def _coerce_grid_meta(grid_meta: GridMetadata | Mapping[str, Any]) -> GridMetadata:
    if isinstance(grid_meta, GridMetadata):
        return grid_meta
    return grid_meta_from_fastsar_meta(grid_meta)


def _resolve_los(
    meta: GridMetadata,
    e1: FloatArray,
    e2: FloatArray,
    n_plane: FloatArray,
) -> FloatArray | None:
    del e1
    if meta.los_vec is not None:
        return _unit(meta.los_vec)
    if meta.grazing_angle_deg is not None:
        graze_rad = math.radians(float(meta.grazing_angle_deg))
        return _unit(-math.cos(graze_rad) * e2 + math.sin(graze_rad) * n_plane)
    return None


def project_vertices_to_pixels(
    vertices_enu: NDArray[np.floating[Any]] | NDArray[np.integer[Any]],
    grid_meta: GridMetadata | Mapping[str, Any],
) -> FloatArray:
    """Project 3D ENU vertices ``(N, 3)`` onto image pixel coordinates ``(N, 2)`` ``[row, col]``.

    Matches ``FastSARBackend`` / NGA SICD grid conventions where ``SCPPixel`` sits at
    ``(n_rows // 2, n_cols // 2)`` for ``center = (0, 0, 0)``. When ``los_vec`` or
    ``grazing_angle_deg`` is provided:
    - ``plane="ground"`` applies exact iso-range layover shift along range.
    - ``plane="slc"`` projects onto slant-range / cross-range axes.
    """
    meta = _coerce_grid_meta(grid_meta)
    verts = np.asarray(vertices_enu, dtype=np.float64)
    if verts.ndim == 1:
        verts = verts[np.newaxis, :]
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices_enu must have shape (N, 3), got {verts.shape}")
    if verts.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)

    n_rows, n_cols = meta.shape
    center = meta.center if meta.center is not None else np.zeros(3, dtype=np.float64)
    center_row, center_col = (
        meta.scp_pixel if meta.scp_pixel is not None else (float(n_rows // 2), float(n_cols // 2))
    )

    e1 = _unit(meta.e1)
    e2_orth = meta.e2 - float(np.dot(e1, meta.e2)) * e1
    e2 = _unit(e2_orth)
    n_plane = _unit(np.cross(e1, e2))
    if n_plane[2] < 0.0:
        n_plane = -n_plane

    los = _resolve_los(meta, e1, e2, n_plane)
    if los is not None and float(np.dot(n_plane, los)) < 0.0:
        n_plane = -n_plane

    delta = verts - center[np.newaxis, :]

    if meta.plane == "slc":
        if los is None:
            raise ValueError("plane='slc' projection requires los_vec or grazing_angle_deg")
        e_az_raw = e1 - float(np.dot(e1, los)) * los
        e_az = _unit(e_az_raw) if float(np.linalg.norm(e_az_raw)) > 1.0e-9 else e1
        e_sr_raw = -los - float(np.dot(-los, e_az)) * e_az
        e_sr = _unit(e_sr_raw)
        d_col_m = delta @ e_az
        d_row_m = delta @ e_sr
    else:
        d_col_m = delta @ e1
        d_row_m = delta @ e2
        if los is not None:
            h_m = delta @ n_plane
            n_dot_los = float(np.dot(n_plane, los))
            e2_dot_los = float(np.dot(e2, los))
            if abs(e2_dot_los) > 1.0e-6:
                d_row_m = d_row_m + h_m * (n_dot_los / e2_dot_los)
            else:
                los_h = los - n_dot_los * n_plane
                norm_lh = float(np.linalg.norm(los_h))
                if norm_lh > 1.0e-6:
                    shift_dir = -(los_h / norm_lh) * (n_dot_los / norm_lh)
                    d_col_m = d_col_m + h_m * float(np.dot(shift_dir, e1))
                    d_row_m = d_row_m + h_m * float(np.dot(shift_dir, e2))

    rows = center_row + d_row_m / meta.row_ss_m
    cols = center_col + d_col_m / meta.col_ss_m
    return np.column_stack((rows, cols)).astype(np.float64)


def project_bbox_xywh(
    vertices_enu: NDArray[np.floating[Any]] | NDArray[np.integer[Any]],
    grid_meta: GridMetadata | Mapping[str, Any],
    *,
    pad_px: float = 2.0,
) -> tuple[float, float, float, float]:
    """Return clamped COCO bounding box ``(x, y, width, height)`` in pixel coordinates."""
    meta = _coerce_grid_meta(grid_meta)
    n_rows, n_cols = meta.shape
    rc = project_vertices_to_pixels(vertices_enu, meta)
    if rc.shape[0] == 0:
        return (0.0, 0.0, 0.0, 0.0)

    pad = max(0.0, float(pad_px))
    min_r = float(np.min(rc[:, 0]))
    max_r = float(np.max(rc[:, 0]))
    min_c = float(np.min(rc[:, 1]))
    max_c = float(np.max(rc[:, 1]))

    x0 = min(float(n_cols), max(0.0, min_c - pad))
    y0 = min(float(n_rows), max(0.0, min_r - pad))
    x1 = min(float(n_cols), max(0.0, max_c + pad))
    y1 = min(float(n_rows), max(0.0, max_r + pad))
    return (x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0))


def _draw_segment(
    mask: UInt8Array,
    p0: FloatArray,
    p1: FloatArray,
) -> None:
    n_rows, n_cols = mask.shape
    dist = max(abs(float(p1[0] - p0[0])), abs(float(p1[1] - p0[1])))
    steps = max(2, int(math.ceil(dist * 2.0)) + 1)
    t = np.linspace(0.0, 1.0, steps, dtype=np.float64)
    rr = np.rint(p0[0] + t * (p1[0] - p0[0])).astype(np.int64)
    cc = np.rint(p0[1] + t * (p1[1] - p0[1])).astype(np.int64)
    valid = (rr >= 0) & (rr < n_rows) & (cc >= 0) & (cc < n_cols)
    if np.any(valid):
        mask[rr[valid], cc[valid]] = 1


def rasterize_mesh_mask(
    vertices_enu: NDArray[np.floating[Any]] | NDArray[np.integer[Any]],
    faces: NDArray[np.integer[Any]],
    grid_meta: GridMetadata | Mapping[str, Any],
    *,
    front_facing_only: bool = False,
) -> UInt8Array:
    """Rasterize projected mesh triangles into a binary ``uint8`` mask ``{0, 1}``."""
    meta = _coerce_grid_meta(grid_meta)
    n_rows, n_cols = meta.shape
    mask = np.zeros((n_rows, n_cols), dtype=np.uint8)
    tris = np.asarray(faces, dtype=np.int64)
    if tris.size == 0:
        return mask
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {tris.shape}")

    verts = np.asarray(vertices_enu, dtype=np.float64)
    if verts.ndim == 1:
        verts = verts[np.newaxis, :]
    rc = project_vertices_to_pixels(verts, meta)
    if rc.shape[0] == 0:
        return mask

    los_to_radar: FloatArray | None = None
    if front_facing_only:
        e1 = _unit(meta.e1)
        e2 = _unit(meta.e2 - float(np.dot(e1, meta.e2)) * e1)
        n_plane = _unit(np.cross(e1, e2))
        if n_plane[2] < 0.0:
            n_plane = -n_plane
        los_to_radar = _resolve_los(meta, e1, e2, n_plane)

    eps = 1.0e-6
    for i0, i1, i2 in tris:
        ia, ib, ic = int(i0), int(i1), int(i2)
        if los_to_radar is not None:
            v0, v1, v2 = verts[ia], verts[ib], verts[ic]
            normal = np.cross(v1 - v0, v2 - v0)
            if float(np.dot(normal, los_to_radar)) <= 0.0:
                continue
        p0, p1, p2 = rc[ia], rc[ib], rc[ic]
        r0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        r1 = min(n_rows - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        c0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        c1 = min(n_cols - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        if r0 > r1 or c0 > c1:
            continue

        det = (p1[1] - p0[1]) * (p2[0] - p0[0]) - (p1[0] - p0[0]) * (p2[1] - p0[1])
        if abs(float(det)) <= 1.0e-9:
            _draw_segment(mask, p0, p1)
            _draw_segment(mask, p1, p2)
            _draw_segment(mask, p2, p0)
            continue

        rr = np.arange(r0, r1 + 1, dtype=np.float64)[:, np.newaxis]
        cc = np.arange(c0, c1 + 1, dtype=np.float64)[np.newaxis, :]
        inv_det = 1.0 / float(det)
        w1 = ((cc - p0[1]) * (p2[0] - p0[0]) - (rr - p0[0]) * (p2[1] - p0[1])) * inv_det
        w2 = ((p1[1] - p0[1]) * (rr - p0[0]) - (p1[0] - p0[0]) * (cc - p0[1])) * inv_det
        w0 = 1.0 - w1 - w2
        inside = (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)
        if np.any(inside):
            sub = mask[r0 : r1 + 1, c0 : c1 + 1]
            sub[inside] = 1
        else:
            # Sub-pixel triangle: ensure its projected edges remain represented.
            _draw_segment(mask, p0, p1)
            _draw_segment(mask, p1, p2)
            _draw_segment(mask, p2, p0)

    return mask


def mask_to_coco_rle(mask: NDArray[np.integer[Any]] | NDArray[np.bool_]) -> dict[str, Any]:
    """Encode a 2D binary mask as uncompressed COCO RLE ``{'size': [H, W], 'counts': [...]}``."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    flat = (arr > 0).ravel(order="F")
    if flat.size == 0:
        return {"size": [h, w], "counts": []}

    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(boundaries).astype(int).tolist()
    counts = [0, *runs] if bool(flat[0]) else runs
    return {"size": [h, w], "counts": counts}


def coco_rle_to_mask(rle: Mapping[str, Any]) -> UInt8Array:
    """Decode an uncompressed COCO RLE dict back to a ``uint8`` ``{0, 1}`` 2D mask."""
    size = rle["size"]
    if len(size) != 2:
        raise ValueError(f"RLE size must have length 2, got {size!r}")
    h, w = int(size[0]), int(size[1])
    counts = [int(c) for c in rle["counts"]]
    total = h * w
    if sum(counts) != total:
        raise ValueError(f"RLE counts sum {sum(counts)} does not match size {h}x{w}={total}")

    flat = np.zeros(total, dtype=np.uint8)
    pos = 0
    val = 0
    for run in counts:
        if run < 0:
            raise ValueError(f"RLE run length must be non-negative, got {run}")
        if run > 0 and val == 1:
            flat[pos : pos + run] = 1
        pos += run
        val ^= 1
    return flat.reshape((h, w), order="F")


def mask_to_coco_polygon(mask: NDArray[np.integer[Any]] | NDArray[np.bool_]) -> list[list[float]]:
    """Convert a 2D binary mask into a COCO outer convex-hull polygon ``[[x0, y0, ...]]``."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {arr.shape}")
    rows, cols = np.nonzero(arr > 0)
    if rows.size == 0:
        return []
    pts_xy = np.column_stack((cols.astype(np.float64), rows.astype(np.float64)))
    if pts_xy.shape[0] < 3:
        x0, x1 = float(np.min(pts_xy[:, 0])), float(np.max(pts_xy[:, 0]))
        y0, y1 = float(np.min(pts_xy[:, 1])), float(np.max(pts_xy[:, 1]))
        return [[x0 - 0.5, y0 - 0.5, x1 + 0.5, y0 - 0.5, x1 + 0.5, y1 + 0.5, x0 - 0.5, y1 + 0.5]]

    # Check collinearity before ConvexHull to avoid QhullError on 1-pixel-thin targets.
    centered = pts_xy - np.mean(pts_xy, axis=0, keepdims=True)
    if np.linalg.matrix_rank(centered) < 2:
        x0, x1 = float(np.min(pts_xy[:, 0])), float(np.max(pts_xy[:, 0]))
        y0, y1 = float(np.min(pts_xy[:, 1])), float(np.max(pts_xy[:, 1]))
        return [[x0 - 0.5, y0 - 0.5, x1 + 0.5, y0 - 0.5, x1 + 0.5, y1 + 0.5, x0 - 0.5, y1 + 0.5]]

    hull = ConvexHull(pts_xy)
    verts = pts_xy[hull.vertices]
    return [np.round(verts.ravel(), 3).tolist()]


__all__ = [
    "GridMetadata",
    "ProjectionPlane",
    "coco_rle_to_mask",
    "grid_meta_from_fastsar_meta",
    "mask_to_coco_polygon",
    "mask_to_coco_rle",
    "project_bbox_xywh",
    "project_vertices_to_pixels",
    "rasterize_mesh_mask",
]
