from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import Delaunay

from sarsim.scene.materials import MaterialProperties

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_MAX_GRID_AXIS = 4096


def generate_gaussian_height_field(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    rms_height_m: float,
    correlation_length_m: float,
    rng: np.random.Generator,
) -> FloatArray:
    """Synthesize a zero-mean 2D Gaussian-correlated height field of shape (ny, nx)."""
    if rms_height_m == 0.0:
        return np.zeros((ny, nx), dtype=np.float64)
    if correlation_length_m <= 0.0:
        raise ValueError(f"correlation_length_m must be > 0, got {correlation_length_m}")
    if nx < 2 or ny < 2:
        raise ValueError(f"Height field dimensions must be >= 2, got ({ny}, {nx})")

    kx = 2.0 * np.pi * np.fft.rfftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    kx2 = kx[np.newaxis, :] ** 2
    ky2 = ky[:, np.newaxis] ** 2

    lc2 = correlation_length_m * correlation_length_m
    h_filter = np.exp(-0.125 * lc2 * (kx2 + ky2))
    h_filter[0, 0] = 0.0

    white = rng.standard_normal((ny, nx))
    spectrum = np.fft.rfft2(white) * h_filter
    field = np.asarray(np.fft.irfft2(spectrum, s=(ny, nx)), dtype=np.float64)

    weights = np.full(h_filter.shape, 2.0, dtype=np.float64)
    weights[:, 0] = 1.0
    if nx % 2 == 0:
        weights[:, -1] = 1.0
    power = float(np.sum(weights * (h_filter * h_filter))) / float(nx * ny)
    if power <= 0.0:
        return np.zeros((ny, nx), dtype=np.float64)
    field *= rms_height_m / float(np.sqrt(power))
    field -= float(np.mean(field))
    return field


def _compute_face_normals(vertices: FloatArray, faces: IntArray) -> FloatArray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.asarray(cross / safe, dtype=np.float64)


def _detect_flat_xy_rectangle(
    vertices: FloatArray,
    faces: IntArray,
) -> tuple[float, float, float, float, float] | None:
    if faces.shape[0] < 2:
        return None
    z_vals = vertices[:, 2]
    z0 = float(z_vals[0])
    if float(np.max(np.abs(z_vals - z0))) > 1e-9:
        return None

    normals = _compute_face_normals(vertices, faces)
    if not np.all(normals[:, 2] > 1.0 - 1e-6):
        return None

    x_min = float(np.min(vertices[:, 0]))
    x_max = float(np.max(vertices[:, 0]))
    y_min = float(np.min(vertices[:, 1]))
    y_max = float(np.max(vertices[:, 1]))
    rect_area = (x_max - x_min) * (y_max - y_min)
    if rect_area <= 0.0:
        return None

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    mesh_area = 0.5 * float(np.sum(np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)))
    if abs(mesh_area - rect_area) / rect_area > 1e-6:
        return None
    return x_min, x_max, y_min, y_max, z0


def _roughen_flat_xy_rectangle(
    bounds: tuple[float, float, float, float, float],
    material: MaterialProperties,
    spacing_m: float,
    rng: np.random.Generator,
) -> tuple[FloatArray, IntArray]:
    x_min, x_max, y_min, y_max, z0 = bounds
    lx = x_max - x_min
    ly = y_max - y_min
    n_cells_x = max(1, int(np.ceil(lx / spacing_m)))
    n_cells_y = max(1, int(np.ceil(ly / spacing_m)))
    nx = n_cells_x + 1
    ny = n_cells_y + 1
    if nx > _MAX_GRID_AXIS or ny > _MAX_GRID_AXIS:
        raise ValueError(
            f"Requested grid ({nx} x {ny}) exceeds limit {_MAX_GRID_AXIS} per axis; "
            f"increase correlation_length_m or spacing_m"
        )

    xs = np.linspace(x_min, x_max, nx, dtype=np.float64)
    ys = np.linspace(y_min, y_max, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    dx = lx / n_cells_x
    dy = ly / n_cells_y
    heights = generate_gaussian_height_field(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        rms_height_m=material.rms_height_m,
        correlation_length_m=material.correlation_length_m,
        rng=rng,
    )
    zz = z0 + heights
    vertices = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))

    iy, ix = np.mgrid[0:n_cells_y, 0:n_cells_x]
    i00 = (iy * nx + ix).ravel()
    i10 = i00 + 1
    i01 = i00 + nx
    i11 = i01 + 1
    tri_a = np.column_stack((i00, i10, i11))
    tri_b = np.column_stack((i00, i11, i01))
    faces = np.vstack((tri_a, tri_b)).astype(np.int64)
    return vertices, faces


def _triangle_local_frame(
    p0: FloatArray,
    p1: FloatArray,
    p2: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray] | None:
    e1 = p1 - p0
    e1_norm = float(np.linalg.norm(e1))
    if e1_norm < 1e-12:
        return None
    normal = np.cross(e1, p2 - p0)
    n_norm = float(np.linalg.norm(normal))
    if n_norm < 1e-12:
        return None
    u_hat = e1 / e1_norm
    n_hat = normal / n_norm
    v_hat = np.cross(n_hat, u_hat)
    v_hat /= float(np.linalg.norm(v_hat))
    return u_hat, v_hat, n_hat


def _sample_triangle_uv(p1_uv: FloatArray, p2_uv: FloatArray, spacing_m: float) -> FloatArray:
    p0_uv = np.zeros(2, dtype=np.float64)
    max_edge = max(
        float(np.linalg.norm(p1_uv - p0_uv)),
        float(np.linalg.norm(p2_uv - p1_uv)),
        float(np.linalg.norm(p0_uv - p2_uv)),
    )
    n_div = max(1, int(np.ceil(max_edge / spacing_m)))
    if n_div > 256:
        raise ValueError(
            f"Triangle subdivision count ({n_div}) exceeds 256 per edge; "
            f"increase correlation_length_m or spacing_m"
        )
    pts: list[tuple[float, float]] = []
    for i in range(n_div + 1):
        for j in range(n_div + 1 - i):
            u_bary = i / n_div
            v_bary = j / n_div
            pt = u_bary * p1_uv + v_bary * p2_uv
            pts.append((float(pt[0]), float(pt[1])))
    return np.asarray(pts, dtype=np.float64)


def _bilinear_sample(
    field: FloatArray,
    u_vals: FloatArray,
    v_vals: FloatArray,
    u_min: float,
    v_min: float,
    du: float,
    dv: float,
) -> FloatArray:
    ny, nx = field.shape
    fx = np.clip((u_vals - u_min) / du, 0.0, nx - 1.000001)
    fy = np.clip((v_vals - v_min) / dv, 0.0, ny - 1.000001)
    ix = fx.astype(np.int64)
    iy = fy.astype(np.int64)
    tx = fx - ix
    ty = fy - iy
    f00 = field[iy, ix]
    f10 = field[iy, ix + 1]
    f01 = field[iy + 1, ix]
    f11 = field[iy + 1, ix + 1]
    return np.asarray(
        (1.0 - tx) * (1.0 - ty) * f00
        + tx * (1.0 - ty) * f10
        + (1.0 - tx) * ty * f01
        + tx * ty * f11,
        dtype=np.float64,
    )


def _roughen_triangle_delaunay(
    p0: FloatArray,
    p1: FloatArray,
    p2: FloatArray,
    material: MaterialProperties,
    spacing_m: float,
    rng: np.random.Generator,
) -> tuple[FloatArray, IntArray] | None:
    frame = _triangle_local_frame(p0, p1, p2)
    if frame is None:
        return None
    u_hat, v_hat, n_hat = frame
    p1_uv = np.array([float(np.dot(p1 - p0, u_hat)), float(np.dot(p1 - p0, v_hat))])
    p2_uv = np.array([float(np.dot(p2 - p0, u_hat)), float(np.dot(p2 - p0, v_hat))])

    pts_uv = _sample_triangle_uv(p1_uv, p2_uv, spacing_m)
    if pts_uv.shape[0] < 3:
        return None
    if pts_uv.shape[0] == 3:
        simplices = np.array([[0, 1, 2]], dtype=np.int64)
    else:
        tri = Delaunay(pts_uv)
        simplices = np.asarray(tri.simplices, dtype=np.int64)

    # Filter degenerate triangles and enforce CCW winding matching +n_hat.
    a = pts_uv[simplices[:, 0]]
    b = pts_uv[simplices[:, 1]]
    c = pts_uv[simplices[:, 2]]
    signed_area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    keep = np.abs(signed_area2) > 1e-12
    simplices = simplices[keep]
    signed_area2 = signed_area2[keep]
    flip = signed_area2 < 0.0
    if np.any(flip):
        simplices[flip] = simplices[flip][:, [0, 2, 1]]

    u_min = float(np.min(pts_uv[:, 0]))
    u_max = float(np.max(pts_uv[:, 0]))
    v_min = float(np.min(pts_uv[:, 1]))
    v_max = float(np.max(pts_uv[:, 1]))
    grid_step = min(spacing_m, material.correlation_length_m)
    nx = max(4, int(np.ceil((u_max - u_min) / grid_step)) + 1)
    ny = max(4, int(np.ceil((v_max - v_min) / grid_step)) + 1)
    du = max(u_max - u_min, grid_step) / (nx - 1)
    dv = max(v_max - v_min, grid_step) / (ny - 1)

    field = generate_gaussian_height_field(
        nx=nx,
        ny=ny,
        dx=du,
        dy=dv,
        rms_height_m=material.rms_height_m,
        correlation_length_m=material.correlation_length_m,
        rng=rng,
    )
    disp = _bilinear_sample(field, pts_uv[:, 0], pts_uv[:, 1], u_min, v_min, du, dv)

    verts = (
        p0[np.newaxis, :]
        + pts_uv[:, 0:1] * u_hat[np.newaxis, :]
        + pts_uv[:, 1:2] * v_hat[np.newaxis, :]
        + disp[:, np.newaxis] * n_hat[np.newaxis, :]
    )
    return np.asarray(verts, dtype=np.float64), simplices


def roughen_mesh(
    vertices: FloatArray,
    faces: IntArray,
    material: MaterialProperties,
    seed: int = 42,
    spacing_m: float | None = None,
) -> tuple[FloatArray, IntArray]:
    """Subdivide and apply deterministic Gaussian-correlated roughness to a triangle mesh.

    Clean-room Python implementation of constrained Delaunay surface roughening:
    - Axis-aligned flat horizontal rectangular patches use an exact structured grid
      (zero seam cracks, exact XY bounds, guaranteed +Z normals).
    - General 3D triangle facets use scipy.spatial.Delaunay in each triangle's tangent plane.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices must have shape (V, 3), got {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {tris.shape}")

    if material.rms_height_m == 0.0:
        return verts.copy(), tris.copy()

    target_spacing = material.correlation_length_m if spacing_m is None else spacing_m
    if target_spacing <= 0.0:
        raise ValueError(f"spacing_m must be > 0, got {target_spacing}")

    rng = np.random.default_rng(seed)

    rect_bounds = _detect_flat_xy_rectangle(verts, tris)
    if rect_bounds is not None:
        return _roughen_flat_xy_rectangle(rect_bounds, material, target_spacing, rng)

    out_verts: list[FloatArray] = []
    out_faces: list[IntArray] = []
    offset = 0
    for face in tris:
        res = _roughen_triangle_delaunay(
            verts[face[0]],
            verts[face[1]],
            verts[face[2]],
            material=material,
            spacing_m=target_spacing,
            rng=rng,
        )
        if res is None:
            continue
        tri_v, tri_f = res
        out_verts.append(tri_v)
        out_faces.append(tri_f + offset)
        offset += tri_v.shape[0]

    if not out_verts:
        return verts.copy(), tris.copy()
    return np.vstack(out_verts), np.vstack(out_faces)
