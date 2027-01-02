from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sarsim.scene.materials import MaterialProperties

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_MAX_GRID_AXIS = 4096
_MAX_EDGE_DIV = 256
_SPECTRAL_MODES = 256
_EVAL_CHUNK = 4096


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


def _weld_vertices(vertices: FloatArray, decimals: int = 9) -> tuple[FloatArray, IntArray]:
    rounded = np.round(vertices, decimals=decimals)
    rounded = np.where(rounded == 0.0, 0.0, rounded)
    key_map: dict[tuple[float, float, float], int] = {}
    unique_verts: list[FloatArray] = []
    remap = np.empty(vertices.shape[0], dtype=np.int64)
    for idx, (row, key_row) in enumerate(zip(vertices, rounded, strict=False)):
        key = (float(key_row[0]), float(key_row[1]), float(key_row[2]))
        existing = key_map.get(key)
        if existing is None:
            existing = len(unique_verts)
            key_map[key] = existing
            unique_verts.append(row)
        remap[idx] = existing
    return np.asarray(unique_verts, dtype=np.float64), remap


def _compute_vertex_normals(vertices: FloatArray, faces: IntArray) -> FloatArray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_weighted = np.cross(v1 - v0, v2 - v0)
    vert_normals = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vert_normals, faces[:, 0], face_weighted)
    np.add.at(vert_normals, faces[:, 1], face_weighted)
    np.add.at(vert_normals, faces[:, 2], face_weighted)
    norms = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    fallback = np.zeros_like(vert_normals, dtype=np.float64)
    fallback[:, 2] = 1.0
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, vert_normals / safe_norms, fallback)


def _eval_continuous_gaussian_field(
    points: FloatArray,
    rms_height_m: float,
    correlation_length_m: float,
    rng: np.random.Generator,
) -> FloatArray:
    if rms_height_m == 0.0 or points.shape[0] == 0:
        return np.zeros(points.shape[0], dtype=np.float64)
    if correlation_length_m <= 0.0:
        raise ValueError(f"correlation_length_m must be > 0, got {correlation_length_m}")

    sigma_k = float(np.sqrt(2.0)) / correlation_length_m
    wavevecs = rng.normal(loc=0.0, scale=sigma_k, size=(_SPECTRAL_MODES, 3))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=_SPECTRAL_MODES)
    origin = np.mean(points, axis=0)
    scale = rms_height_m * float(np.sqrt(2.0 / _SPECTRAL_MODES))

    disp = np.empty(points.shape[0], dtype=np.float64)
    for start in range(0, points.shape[0], _EVAL_CHUNK):
        stop = min(start + _EVAL_CHUNK, points.shape[0])
        rel = points[start:stop] - origin
        disp[start:stop] = scale * np.sum(np.cos(rel @ wavevecs.T + phases), axis=1)
    disp -= float(np.mean(disp))
    return disp


def _zip_edge_band(
    outer_ids: list[int],
    inner_ids: list[int],
) -> list[tuple[int, int, int]]:
    n_out = len(outer_ids) - 1
    n_in = len(inner_ids) - 1
    tris: list[tuple[int, int, int]] = []
    a = 0
    b = 0
    while a < n_out or b < n_in:
        take_outer = b == n_in or (
            a < n_out and (n_in == 0 or (a + 0.5) / n_out <= (b + 0.5) / n_in)
        )
        if take_outer:
            tris.append((outer_ids[a], outer_ids[a + 1], inner_ids[b]))
            a += 1
        else:
            tris.append((outer_ids[a], inner_ids[b + 1], inner_ids[b]))
            b += 1
    return tris


def _subdivide_watertight_mesh(
    vertices: FloatArray,
    faces: IntArray,
    spacing_m: float,
) -> tuple[FloatArray, IntArray]:
    welded_in, remap = _weld_vertices(vertices)
    valid_faces: list[tuple[int, int, int]] = []
    for f in faces:
        a, b, c = int(remap[f[0]]), int(remap[f[1]]), int(remap[f[2]])
        if a == b or b == c or c == a:
            continue
        p0, p1, p2 = welded_in[a], welded_in[b], welded_in[c]
        if float(np.linalg.norm(np.cross(p1 - p0, p2 - p0))) < 1e-12:
            continue
        valid_faces.append((a, b, c))
    if not valid_faces:
        return vertices.copy(), faces.copy()

    out_verts: list[FloatArray] = [row.copy() for row in welded_in]
    edge_interior_ids: dict[tuple[int, int], list[int]] = {}
    edge_divs: dict[tuple[int, int], int] = {}

    def get_edge_ids(u: int, v: int) -> tuple[list[int], int]:
        key = (u, v) if u < v else (v, u)
        if key not in edge_divs:
            lo, hi = key
            length = float(np.linalg.norm(welded_in[hi] - welded_in[lo]))
            n_div = max(1, int(np.ceil(length / spacing_m)))
            if n_div > _MAX_EDGE_DIV:
                raise ValueError(
                    f"Triangle subdivision count ({n_div}) exceeds {_MAX_EDGE_DIV} per edge; "
                    f"increase correlation_length_m or spacing_m"
                )
            edge_divs[key] = n_div
            mids: list[int] = []
            for k in range(1, n_div):
                pt = welded_in[lo] + (k / n_div) * (welded_in[hi] - welded_in[lo])
                mids.append(len(out_verts))
                out_verts.append(pt)
            edge_interior_ids[key] = mids
        mids = edge_interior_ids[key]
        ordered = mids if u < v else list(reversed(mids))
        return [u, *ordered, v], edge_divs[key]

    out_faces: list[tuple[int, int, int]] = []
    for a, b, c in valid_faces:
        e01, n01 = get_edge_ids(a, b)
        e12, n12 = get_edge_ids(b, c)
        e20, n20 = get_edge_ids(c, a)
        p0, p1, p2 = welded_in[a], welded_in[b], welded_in[c]

        if n01 == 1 and n12 == 1 and n20 == 1:
            out_faces.append((a, b, c))
            continue

        if n01 == n12 == n20:
            n = n01
            grid_ids: dict[tuple[int, int], int] = {
                (0, 0): a,
                (n, 0): b,
                (0, n): c,
            }
            for k in range(1, n):
                grid_ids[(k, 0)] = e01[k]
                grid_ids[(n - k, k)] = e12[k]
                grid_ids[(0, n - k)] = e20[k]
            for i in range(1, n):
                for j in range(1, n - i):
                    pt = p0 + (i / n) * (p1 - p0) + (j / n) * (p2 - p0)
                    grid_ids[(i, j)] = len(out_verts)
                    out_verts.append(pt)
            for i in range(n):
                for j in range(n - i):
                    out_faces.append((grid_ids[(i, j)], grid_ids[(i + 1, j)], grid_ids[(i, j + 1)]))
                    if i + j + 1 < n:
                        out_faces.append(
                            (grid_ids[(i + 1, j)], grid_ids[(i + 1, j + 1)], grid_ids[(i, j + 1)])
                        )
            continue

        n_int = max(3, int(round((n01 + n12 + n20) / 3.0)))
        m = n_int - 3
        if m == 0:
            center_id = len(out_verts)
            out_verts.append((p0 + p1 + p2) / 3.0)
            out_faces.extend(_zip_edge_band(e01, [center_id]))
            out_faces.extend(_zip_edge_band(e12, [center_id]))
            out_faces.extend(_zip_edge_band(e20, [center_id]))
            continue

        inner_ids: dict[tuple[int, int], int] = {}
        for i in range(m + 1):
            for j in range(m + 1 - i):
                pt = p0 + ((1 + i) / n_int) * (p1 - p0) + ((1 + j) / n_int) * (p2 - p0)
                inner_ids[(i, j)] = len(out_verts)
                out_verts.append(pt)
        for i in range(m):
            for j in range(m - i):
                out_faces.append(
                    (inner_ids[(i, j)], inner_ids[(i + 1, j)], inner_ids[(i, j + 1)])
                )
                if i + j + 1 < m:
                    out_faces.append(
                        (inner_ids[(i + 1, j)], inner_ids[(i + 1, j + 1)], inner_ids[(i, j + 1)])
                    )
        in01 = [inner_ids[(i, 0)] for i in range(m + 1)]
        in12 = [inner_ids[(m - j, j)] for j in range(m + 1)]
        in20 = [inner_ids[(0, m - j)] for j in range(m + 1)]
        out_faces.extend(_zip_edge_band(e01, in01))
        out_faces.extend(_zip_edge_band(e12, in12))
        out_faces.extend(_zip_edge_band(e20, in20))

    raw_v = np.asarray(out_verts, dtype=np.float64)
    raw_f = np.asarray(out_faces, dtype=np.int64)
    welded_v, final_remap = _weld_vertices(raw_v)
    final_f = final_remap[raw_f]
    keep = (
        (final_f[:, 0] != final_f[:, 1])
        & (final_f[:, 1] != final_f[:, 2])
        & (final_f[:, 2] != final_f[:, 0])
    )
    return welded_v, final_f[keep]


def roughen_mesh(
    vertices: FloatArray,
    faces: IntArray,
    material: MaterialProperties,
    seed: int = 42,
    spacing_m: float | None = None,
) -> tuple[FloatArray, IntArray]:
    """Subdivide and apply deterministic Gaussian-correlated roughness to a triangle mesh.

    - Axis-aligned flat horizontal rectangular patches use an exact structured grid
      (zero seam cracks, exact XY bounds, guaranteed +Z normals).
    - General 3D triangle meshes use shared-edge watertight subdivision, welded
      vertices with averaged vertex normals, and a single continuous 3D Gaussian
      spectral height field.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices must have shape (V, 3), got {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {tris.shape}")

    if material.rms_height_m == 0.0:
        return verts.copy(), tris.copy()

    if spacing_m is None:
        span = float(np.max(np.max(verts, axis=0) - np.min(verts, axis=0)))
        lc = material.correlation_length_m
        target_spacing = min(lc, max(lc * 0.5, span / 256.0))
    else:
        target_spacing = spacing_m
    if target_spacing <= 0.0:
        raise ValueError(f"spacing_m must be > 0, got {target_spacing}")

    rng = np.random.default_rng(seed)

    rect_bounds = _detect_flat_xy_rectangle(verts, tris)
    if rect_bounds is not None:
        return _roughen_flat_xy_rectangle(rect_bounds, material, target_spacing, rng)

    sub_v, sub_f = _subdivide_watertight_mesh(verts, tris, target_spacing)
    vert_normals = _compute_vertex_normals(sub_v, sub_f)
    disp = _eval_continuous_gaussian_field(
        sub_v,
        rms_height_m=material.rms_height_m,
        correlation_length_m=material.correlation_length_m,
        rng=rng,
    )
    displaced = sub_v + disp[:, np.newaxis] * vert_normals
    return np.asarray(displaced, dtype=np.float64), sub_f
