from __future__ import annotations

import math
from dataclasses import dataclass
from typing import overload

import numpy as np
from numpy.typing import NDArray
from scipy.special import fresnel

from sarsim.contracts.types import BounceEventTable, PlatformStateTable
from sarsim.physics.analytical import C0
from sarsim.physics.dynamics import _empty_bounce_table, _states_arp_to_enu

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
ComplexArray = NDArray[np.complex128]


def _as_unit_vec3(value: FloatArray, name: str) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError(f"{name} must be a finite non-zero vector")
    return np.asarray(arr / norm, dtype=np.float64)


def _pol_basis(u_hat: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Right-handed BSA transverse basis ``(h_hat, v_hat)`` matching ``polarimetry.py``."""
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


@dataclass(slots=True)
class WedgeEdge:
    """Finite straight conducting or impedance wedge edge in local ENU coordinates.

    Exterior wedge angle is ``n_wedge * pi`` with ``n_wedge in (1.0, 2.0]``.
    ``n1`` and ``n2`` are outward unit normals of faces 1 and 2; ``p0_enu -> p1_enu``
    is oriented so ``u1 = n1 x t_hat`` points into face 1 away from the edge.
    """

    p0_enu: FloatArray
    p1_enu: FloatArray
    n1: FloatArray
    n2: FloatArray
    n_wedge: float
    pec: bool = True
    reflection_s: complex = -1.0 + 0.0j
    reflection_p: complex = 1.0 + 0.0j
    material_id: str = "ptd_pec"

    def __post_init__(self) -> None:
        p0 = np.asarray(self.p0_enu, dtype=np.float64)
        p1 = np.asarray(self.p1_enu, dtype=np.float64)
        if p0.shape != (3,) or p1.shape != (3,):
            raise ValueError("p0_enu and p1_enu must have shape (3,)")
        if float(np.linalg.norm(p1 - p0)) <= 0.0:
            raise ValueError("WedgeEdge must have positive length")
        if not (1.0 < float(self.n_wedge) <= 2.0):
            raise ValueError(f"n_wedge must be in (1.0, 2.0], got {self.n_wedge}")
        self.p0_enu = p0.copy()
        self.p1_enu = p1.copy()
        self.n1 = _as_unit_vec3(self.n1, "n1")
        self.n2 = _as_unit_vec3(self.n2, "n2")
        self.n_wedge = float(self.n_wedge)
        if self.pec:
            self.reflection_s = -1.0 + 0.0j
            self.reflection_p = 1.0 + 0.0j

    @property
    def length_m(self) -> float:
        return float(np.linalg.norm(self.p1_enu - self.p0_enu))

    @property
    def tangent(self) -> FloatArray:
        return np.asarray((self.p1_enu - self.p0_enu) / self.length_m, dtype=np.float64)


def extract_sharp_edges(
    vertices: FloatArray,
    faces: IntArray,
    *,
    dihedral_threshold_deg: float = 45.0,
    include_concave: bool = True,
    material_id: str = "ptd_pec",
) -> list[WedgeEdge]:
    """Extract sharp crease and open boundary edges from a triangle mesh.

    Boundary edges (one incident triangle) become knife-edge half-planes with
    ``n_wedge = 2.0``. Two-face edges whose face-normal angle meets or exceeds
    ``dihedral_threshold_deg`` become wedge edges with ``n_wedge = 1 + theta / pi``.
    For concave creases (e.g., thin-sheet trihedral interior corners), outward normals
    are flipped to the exterior convex wedge side when ``include_concave=True``.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices must have shape (V, 3), got {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {tris.shape}")
    if dihedral_threshold_deg < 0.0 or dihedral_threshold_deg > 180.0:
        raise ValueError("dihedral_threshold_deg must be in [0, 180]")

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)

    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for f_idx in range(tris.shape[0]):
        if norms[f_idx] <= 1.0e-12:
            continue
        i0, i1, i2 = int(tris[f_idx, 0]), int(tris[f_idx, 1]), int(tris[f_idx, 2])
        for a, b, opp in ((i0, i1, i2), (i1, i2, i0), (i2, i0, i1)):
            key = (a, b) if a < b else (b, a)
            edge_map.setdefault(key, []).append((f_idx, opp))

    edges: list[WedgeEdge] = []
    for (a, b), incident in edge_map.items():
        p0 = verts[a]
        p1 = verts[b]
        diff = p1 - p0
        length = float(np.linalg.norm(diff))
        if length <= 1.0e-12:
            continue
        t_hat = diff / length
        mid = 0.5 * (p0 + p1)

        if len(incident) == 1:
            f1, opp1 = incident[0]
            n1 = cross[f1] / norms[f1]
            # Orient edge so u1 = n1 x t_hat points into face 1 away from the edge.
            if float(np.dot(np.cross(n1, t_hat), verts[opp1] - mid)) < 0.0:
                p0, p1 = p1, p0
            edges.append(
                WedgeEdge(
                    p0_enu=p0,
                    p1_enu=p1,
                    n1=n1,
                    n2=-n1,
                    n_wedge=2.0,
                    pec=True,
                    material_id=material_id,
                )
            )
            continue

        if len(incident) != 2:
            continue

        (f1, opp1), (f2, opp2) = incident
        n1 = cross[f1] / norms[f1]
        n2 = cross[f2] / norms[f2]
        cos_theta = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
        theta_rad = math.acos(cos_theta)
        theta_deg = math.degrees(theta_rad)
        if theta_deg < dihedral_threshold_deg or theta_rad <= 1.0e-9:
            continue

        is_concave = float(np.dot(n1, verts[opp2] - mid)) > 0.0
        if is_concave:
            if not include_concave:
                continue
            n1 = -n1
            n2 = -n2

        n_wedge = min(2.0, 1.0 + theta_rad / math.pi)
        if n_wedge <= 1.0:
            continue
        if float(np.dot(np.cross(n1, t_hat), verts[opp1] - mid)) < 0.0:
            p0, p1 = p1, p0
        edges.append(
            WedgeEdge(
                p0_enu=p0,
                p1_enu=p1,
                n1=n1,
                n2=n2,
                n_wedge=n_wedge,
                pec=True,
                material_id=material_id,
            )
        )
    return edges


def _fresnel_transition(x: FloatArray) -> ComplexArray:
    """Kouyoumjian-Pathak Fresnel transition function ``F(X)`` for ``exp(+j*omega*t)``.

    Uses ``scipy.special.fresnel`` for ``X <= 100`` and the large-argument asymptotic
    expansion for ``X > 100`` to eliminate catastrophic cancellation at large ``kL``.
    """
    x_pos = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    out = np.zeros(x_pos.shape, dtype=np.complex128)

    large = x_pos > 100.0
    small = ~large

    if np.any(small):
        xs = x_pos[small]
        z = np.sqrt((2.0 / math.pi) * xs)
        s_val, c_val = fresnel(z)
        integral = (0.5 - c_val) - 1j * (0.5 - s_val)
        out[small] = 2.0j * np.sqrt(0.5 * math.pi * xs) * np.exp(1j * xs) * integral

    if np.any(large):
        xl = x_pos[large]
        inv_x = 1.0 / xl
        inv_x2 = inv_x * inv_x
        inv_x3 = inv_x2 * inv_x
        out[large] = 1.0 + 0.5j * inv_x - 0.75 * inv_x2 - 1.875j * inv_x3

    return out


def _kp_term(
    beta: FloatArray,
    sign: float,
    n_wedge: float,
    k_len: FloatArray,
) -> ComplexArray:
    """Evaluate one Kouyoumjian-Pathak ``cot((pi + sign*beta)/(2n)) * F(kL * a^sign)`` term."""
    n_int = np.rint((beta + sign * math.pi) / (2.0 * math.pi * n_wedge))
    half_arg = 0.5 * (2.0 * math.pi * n_wedge * n_int - beta)
    a_param = 2.0 * (np.cos(half_arg) ** 2)

    cot_arg = (math.pi + sign * beta) / (2.0 * n_wedge)
    sin_arg = np.sin(cot_arg)
    cos_arg = np.cos(cot_arg)

    f_val = _fresnel_transition(k_len * a_param)
    near_sb = np.abs(sin_arg) < 1.0e-7

    # Safe division away from shadow/reflection boundaries.
    safe_sin = np.where(near_sb, 1.0, sin_arg)
    regular = (cos_arg / safe_sin) * f_val

    if np.any(near_sb):
        # Exact finite limit across the boundary: +/- n * sqrt(2*pi*kL) * exp(+j*pi/4).
        # Determine side using signed offset epsilon = 2*pi*n*N - beta - sign*pi.
        eps = 2.0 * math.pi * n_wedge * n_int - beta - sign * math.pi
        sgn_side = np.where(eps > 0.0, -sign, sign)
        # On the exact boundary (eps == 0), pick the bisector/lit limit symmetrically.
        sgn = np.where(np.abs(eps) < 1.0e-12, -1.0, sgn_side)
        limit_val = (
            sgn
            * n_wedge
            * np.sqrt(2.0 * math.pi * np.maximum(k_len, 0.0))
            * np.exp(0.25j * math.pi)
        )
        return np.where(near_sb, limit_val, regular)
    return regular


@overload
def ufd_edge_coefficients(
    phi_i: float,
    phi_s: float,
    n_wedge: float,
    k_len: float,
    *,
    reflection_s: complex = -1.0 + 0.0j,
    reflection_p: complex = 1.0 + 0.0j,
) -> tuple[complex, complex]: ...


@overload
def ufd_edge_coefficients(
    phi_i: FloatArray,
    phi_s: FloatArray,
    n_wedge: float,
    k_len: float | FloatArray,
    *,
    reflection_s: complex = -1.0 + 0.0j,
    reflection_p: complex = 1.0 + 0.0j,
) -> tuple[ComplexArray, ComplexArray]: ...


def ufd_edge_coefficients(
    phi_i: float | FloatArray,
    phi_s: float | FloatArray,
    n_wedge: float,
    k_len: float | FloatArray,
    *,
    reflection_s: complex = -1.0 + 0.0j,
    reflection_p: complex = 1.0 + 0.0j,
) -> tuple[complex, complex] | tuple[ComplexArray, ComplexArray]:
    """Kouyoumjian-Pathak uniform wedge diffraction coefficients ``(D_s, D_h)``.

    Uses the exact Fresnel transition function ``F(X)`` so shadow and reflection
    boundaries remain finite and NaN/Inf-free. Angles ``phi_i`` and ``phi_s`` are
    measured in radians from face 1 over ``[0, n_wedge * pi]`` where ``n_wedge in (1, 2]``.
    ``k_len`` is the dimensionless electrical distance parameter ``k * L``.
    """
    n_w = float(n_wedge)
    if not (1.0 <= n_w <= 2.0):
        raise ValueError(f"n_wedge must be in [1.0, 2.0], got {n_wedge}")

    is_scalar = (
        not isinstance(phi_i, np.ndarray)
        and not isinstance(phi_s, np.ndarray)
        and not isinstance(k_len, np.ndarray)
    )
    pi_arr, ps_arr, kl_arr = np.broadcast_arrays(
        np.asarray(phi_i, dtype=np.float64),
        np.asarray(phi_s, dtype=np.float64),
        np.asarray(k_len, dtype=np.float64),
    )
    if np.any(kl_arr < 0.0):
        raise ValueError("k_len must be >= 0")

    if n_w == 1.0:
        zeros = np.zeros(pi_arr.shape, dtype=np.complex128)
        if is_scalar:
            return 0.0j, 0.0j
        return zeros, zeros.copy()

    beta_minus = ps_arr - pi_arr
    beta_plus = ps_arr + pi_arr

    d1 = _kp_term(beta_minus, 1.0, n_w, kl_arr)
    d2 = _kp_term(beta_minus, -1.0, n_w, kl_arr)
    d3 = _kp_term(beta_plus, 1.0, n_w, kl_arr)
    d4 = _kp_term(beta_plus, -1.0, n_w, kl_arr)

    prefactor = -np.exp(-0.25j * math.pi) / (2.0 * n_w * math.sqrt(2.0 * math.pi))
    d_s = prefactor * ((d1 + d2) + complex(reflection_s) * (d3 + d4))
    d_h = prefactor * ((d1 + d2) + complex(reflection_p) * (d3 + d4))

    if is_scalar:
        return complex(d_s.item()), complex(d_h.item())
    return np.asarray(d_s, dtype=np.complex128), np.asarray(d_h, dtype=np.complex128)


def _wedge_basis(edge: WedgeEdge) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``(t_hat, u1_hat, n1)`` oriented so ``phi`` sweeps from face 1 through ``n1``."""
    t_hat = edge.tangent
    n1 = edge.n1
    u1_raw = np.cross(n1, t_hat)
    u1_norm = float(np.linalg.norm(u1_raw))
    if u1_norm <= 1.0e-12:
        raise ValueError("WedgeEdge normal n1 must be orthogonal to edge tangent")
    u1_hat = u1_raw / u1_norm
    # Verify face 2 outward normal lies at phi = (n_wedge - 0.5) * pi when n_wedge < 2.
    if edge.n_wedge < 1.999999:
        expected_cos = math.sin(edge.n_wedge * math.pi)
        if abs(float(np.dot(edge.n2, u1_hat)) - expected_cos) > abs(
            float(np.dot(edge.n2, -u1_hat)) - expected_cos
        ):
            t_hat = -t_hat
            u1_hat = -u1_hat
    return np.asarray(t_hat, dtype=np.float64), np.asarray(u1_hat, dtype=np.float64), n1


def _po_tan_term(beta: FloatArray, k_len: FloatArray) -> ComplexArray:
    half = 0.5 * beta
    cos_h = np.cos(half)
    sin_h = np.sin(half)
    f_val = _fresnel_transition(2.0 * k_len * (cos_h * cos_h))
    near_sb = np.abs(cos_h) < 1.0e-7
    safe_cos = np.where(near_sb, 1.0, cos_h)
    regular = (sin_h / safe_cos) * f_val
    if np.any(near_sb):
        sgn = np.where(
            np.abs(cos_h) < 1.0e-12,
            -1.0,
            np.where(sin_h * cos_h >= 0.0, 1.0, -1.0),
        )
        limit_val = (
            sgn * np.sqrt(2.0 * math.pi * np.maximum(k_len, 0.0)) * np.exp(0.25j * math.pi)
        )
        return np.where(near_sb, limit_val, regular)
    return regular


def _po_edge_coefficients(
    phi_i: float,
    phi_s: float,
    n_wedge: float,
    k_len: float,
    *,
    reflection_s: complex,
    reflection_p: complex,
) -> tuple[complex, complex]:
    prefactor = -np.exp(-0.25j * math.pi) / (2.0 * math.sqrt(2.0 * math.pi))
    d_s = 0.0j
    d_h = 0.0j
    k_arr = np.array([k_len], dtype=np.float64)
    faces = ((phi_i, phi_s),) if not (
        (n_wedge - 1.0) * math.pi < phi_i < n_wedge * math.pi
    ) else (
        ((phi_i, phi_s), (n_wedge * math.pi - phi_i, n_wedge * math.pi - phi_s))
        if 0.0 < phi_i < math.pi
        else ((n_wedge * math.pi - phi_i, n_wedge * math.pi - phi_s),)
    )
    for fi, fs in faces:
        if not (0.0 < fi < math.pi):
            continue
        t_m = complex(_po_tan_term(np.array([fs - fi], dtype=np.float64), k_arr).item())
        t_p = complex(_po_tan_term(np.array([fs + fi], dtype=np.float64), k_arr).item())
        d_s += complex(prefactor) * (t_m + complex(reflection_s) * t_p)
        d_h += complex(prefactor) * (t_m + complex(reflection_p) * t_p)
    return d_s, d_h


def evaluate_mec_edge_events(
    edges: list[WedgeEdge],
    states: PlatformStateTable,
    center_freq_hz: float,
    *,
    samples_per_wavelength: float = 2.0,
    include_stationary_phase: bool | None = None,
    ptd_fringe: bool = False,
    origin_lat_deg: float | None = None,
    origin_lon_deg: float | None = None,
    origin_alt_m: float = 0.0,
) -> BounceEventTable:
    """Integrate Michaeli/Ufimtsev Method of Equivalent Currents (MEC) along finite edges.

    Emits polarimetric single-bounce (``bounce_order = 1``) diffraction events into a
    ``BounceEventTable`` with ``material_id`` identifying each edge. Scattering amplitude
    follows the 3D finite-edge relation ``|S_seg| = sqrt(2) * ds * |D_dimless|`` so
    ``|S|^2`` carries physical RCS units [m^2] matching ``polarimetry.py``.
    """
    if center_freq_hz <= 0.0:
        raise ValueError("center_freq_hz must be > 0")
    if samples_per_wavelength <= 0.0:
        raise ValueError("samples_per_wavelength must be > 0")
    n_pulses = int(states.timestamps_s.shape[0])
    if n_pulses == 0 or not edges:
        return _empty_bounce_table()

    wavelength_m = C0 / float(center_freq_hz)
    k0 = 2.0 * math.pi / wavelength_m
    arp_enu = _states_arp_to_enu(
        states,
        origin_lat_deg=origin_lat_deg,
        origin_lon_deg=origin_lon_deg,
        origin_alt_m=origin_alt_m,
    )

    out_p: list[int] = []
    out_b: list[int] = []
    out_d: list[float] = []
    out_r: list[float] = []
    out_j: list[ComplexArray] = []
    out_m: list[str] = []
    out_pos: list[FloatArray] = []

    sqrt2 = math.sqrt(2.0)
    use_stat_phase = (
        bool(ptd_fringe) if include_stationary_phase is None else bool(include_stationary_phase)
    )
    phase_factor = np.exp(0.25j * math.pi) if use_stat_phase else 1.0 + 0.0j

    for edge in edges:
        t_hat, u1_hat, n1 = _wedge_basis(edge)
        length = edge.length_m
        n_seg = max(1, int(math.ceil(length * samples_per_wavelength / wavelength_m)))
        ds = length / float(n_seg)
        s_coords = (np.arange(n_seg, dtype=np.float64) + 0.5) * ds
        p_origin = (
            edge.p0_enu if float(np.dot(t_hat, edge.p1_enu - edge.p0_enu)) > 0 else edge.p1_enu
        )
        sample_pos = p_origin[None, :] + s_coords[:, None] * t_hat[None, :]
        max_phi = edge.n_wedge * math.pi
        amp_scale = sqrt2 * ds * phase_factor

        for p_idx in range(n_pulses):
            vecs = arp_enu[p_idx : p_idx + 1, :] - sample_pos
            ranges = np.linalg.norm(vecs, axis=1)
            valid_r = ranges > 1.0e-9
            if not np.any(valid_r):
                continue

            for m_idx in np.flatnonzero(valid_r):
                r_m = float(ranges[m_idx])
                u_hat = vecs[m_idx] / r_m
                u_dot_t = float(np.dot(u_hat, t_hat))
                sin_beta = math.sqrt(max(1.0 - u_dot_t * u_dot_t, 0.0))
                if sin_beta < 1.0e-6:
                    continue

                u_perp = u_hat - u_dot_t * t_hat
                u_perp /= sin_beta
                phi = math.atan2(float(np.dot(u_perp, n1)), float(np.dot(u_perp, u1_hat)))
                if phi < 0.0:
                    phi += 2.0 * math.pi
                if phi > max_phi + 1.0e-9:
                    continue
                phi_clamped = min(max(phi, 0.0), max_phi)

                k_len = 0.5 * k0 * r_m * (sin_beta * sin_beta)
                d_s, d_h = ufd_edge_coefficients(
                    phi_clamped,
                    phi_clamped,
                    edge.n_wedge,
                    k_len,
                    reflection_s=edge.reflection_s,
                    reflection_p=edge.reflection_p,
                )
                if ptd_fringe:
                    d_po_s, d_po_h = _po_edge_coefficients(
                        phi_clamped,
                        phi_clamped,
                        edge.n_wedge,
                        k_len,
                        reflection_s=edge.reflection_s,
                        reflection_p=edge.reflection_p,
                    )
                    d_s -= d_po_s
                    d_h -= d_po_h

                e_soft = (t_hat - u_dot_t * u_hat) / sin_beta
                e_hard = np.cross(u_hat, e_soft)
                h_hat, v_hat = _pol_basis(u_hat)
                es_hv = np.array(
                    [float(np.dot(e_soft, h_hat)), float(np.dot(e_soft, v_hat))], dtype=np.float64
                )
                eh_hv = np.array(
                    [float(np.dot(e_hard, h_hat)), float(np.dot(e_hard, v_hat))], dtype=np.float64
                )
                jones = amp_scale * (
                    d_s * np.outer(es_hv, es_hv) + d_h * np.outer(eh_hv, eh_hv)
                )
                if not np.all(np.isfinite(jones)):
                    continue

                out_p.append(p_idx)
                out_b.append(1)
                out_d.append((2.0 / C0) * r_m)
                out_r.append(r_m)
                out_j.append(np.asarray(jones, dtype=np.complex128))
                out_m.append(edge.material_id)
                out_pos.append(sample_pos[m_idx].copy())

    if not out_p:
        return _empty_bounce_table()

    return BounceEventTable(
        pulse_idx=np.asarray(out_p, dtype=np.int64),
        bounce_order=np.asarray(out_b, dtype=np.int64),
        delay_s=np.asarray(out_d, dtype=np.float64),
        slant_range_m=np.asarray(out_r, dtype=np.float64),
        jones=np.stack(out_j, axis=0).astype(np.complex128),
        material_id=np.asarray(out_m),
        hit_pos_enu=np.stack(out_pos, axis=0).astype(np.float64),
    )


__all__ = [
    "WedgeEdge",
    "evaluate_mec_edge_events",
    "extract_sharp_edges",
    "ufd_edge_coefficients",
]
