"""Oversampled 1D/2D impulse response (IPR) metrics and radiometric calibration."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal.windows import taylor

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex64] | NDArray[np.complex128]


@dataclass(slots=True, frozen=True)
class IPRMetrics:
    peak_row: float
    peak_col: float
    peak_amp: float
    peak_error_m: float
    range_res_m: float
    cross_range_res_m: float
    pslr_range_db: float
    pslr_az_db: float
    pslr_db: float
    islr_range_db: float
    islr_az_db: float
    islr_2d_db: float
    rcs_meas_dbsm: float | None = None
    rcs_expected_dbsm: float | None = None
    rcs_error_db: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class IPRProfile:
    peak_row: float
    peak_col: float
    range_axis_m: FloatArray
    range_db: FloatArray
    az_axis_m: FloatArray
    az_db: FloatArray


def compute_coherent_gain(
    num_pulses: int,
    num_samples: int,
    *,
    window: bool = False,
    window_sll_db: float = 35.0,
    window_nbar: int = 4,
) -> float:
    """Return expected complex peak gain of FastSAR image formation for unit scatterer."""
    if num_pulses < 1 or num_samples < 1:
        raise ValueError("num_pulses and num_samples must be >= 1")
    if not window:
        return float(num_pulses * num_samples)
    w_az = np.asarray(
        taylor(num_pulses, nbar=window_nbar, sll=window_sll_db, norm=False), dtype=np.float64
    )
    w_rg = np.asarray(
        taylor(num_samples, nbar=window_nbar, sll=window_sll_db, norm=False), dtype=np.float64
    )
    return float(np.sum(w_az) * np.sum(w_rg))


def compute_calibrated_rcs_dbsm(peak_amp: float, coherent_gain: float) -> float:
    """Convert peak image amplitude to calibrated RCS [dBsm]."""
    if coherent_gain <= 0.0:
        raise ValueError("coherent_gain must be strictly positive")
    sigma_sqrt = max(float(peak_amp), 1.0e-30) / float(coherent_gain)
    return float(20.0 * math.log10(sigma_sqrt))


def upsample_2d(patch: ComplexArray, oversample: int = 16) -> NDArray[np.complex128]:
    """Zero-padded 2D FFT oversampling of a complex image patch."""
    arr = np.asarray(patch, dtype=np.complex128)
    if arr.ndim != 2:
        raise ValueError(f"patch must be 2D, got shape {arr.shape}")
    if oversample < 1:
        raise ValueError("oversample must be >= 1")
    if oversample == 1:
        return arr.copy()
    n_r, n_c = arr.shape
    out_r = n_r * oversample
    out_c = n_c * oversample

    spec_raw = np.fft.fft2(arr)
    p = np.abs(spec_raw) ** 2
    p_r = np.sum(p, axis=1)
    ang_r = 2.0 * np.pi * np.arange(n_r, dtype=np.float64) / float(n_r)
    omega_r = math.atan2(float(np.sum(p_r * np.sin(ang_r))), float(np.sum(p_r * np.cos(ang_r))))
    p_c = np.sum(p, axis=0)
    ang_c = 2.0 * np.pi * np.arange(n_c, dtype=np.float64) / float(n_c)
    omega_c = math.atan2(float(np.sum(p_c * np.sin(ang_c))), float(np.sum(p_c * np.cos(ang_c))))

    r_idx = np.arange(n_r, dtype=np.float64)
    c_idx = np.arange(n_c, dtype=np.float64)
    arr_bb = arr * np.exp(-1j * (omega_r * r_idx[:, None] + omega_c * c_idx[None, :]))
    spec = np.fft.fftshift(np.fft.fft2(arr_bb))

    padded = np.zeros((out_r, out_c), dtype=np.complex128)
    r0 = out_r // 2 - n_r // 2
    c0 = out_c // 2 - n_c // 2
    padded[r0 : r0 + n_r, c0 : c0 + n_c] = spec
    if n_r % 2 == 0:
        padded[r0, c0 : c0 + n_c] *= 0.5
        padded[r0 + n_r, c0 : c0 + n_c] = padded[r0, c0 : c0 + n_c]
    if n_c % 2 == 0:
        r_end = r0 + n_r + (1 if n_r % 2 == 0 else 0)
        padded[r0:r_end, c0] *= 0.5
        padded[r0:r_end, c0 + n_c] = padded[r0:r_end, c0]

    up_bb = np.fft.ifft2(np.fft.ifftshift(padded)) * float(oversample * oversample)
    r_up = np.arange(out_r, dtype=np.float64) / float(oversample)
    c_up = np.arange(out_c, dtype=np.float64) / float(oversample)
    return np.asarray(
        up_bb * np.exp(1j * (omega_r * r_up[:, None] + omega_c * c_up[None, :])),
        dtype=np.complex128,
    )


def _parabolic_offset(y0: float, y1: float, y2: float) -> float:
    denom = y0 - 2.0 * y1 + y2
    if denom == 0.0:
        return 0.0
    return float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))


def _find_half_power_width(power: FloatArray, peak_idx: int, step_m: float) -> float:
    half = 0.5 * float(power[peak_idx])
    left = peak_idx
    while left > 0 and float(power[left]) > half:
        left -= 1
    if float(power[left]) > half:
        return float("nan")
    denom_l = float(power[left + 1] - power[left])
    frac_l = (half - float(power[left])) / denom_l if denom_l != 0.0 else 0.0
    pos_l = float(left) + frac_l

    right = peak_idx
    last = int(power.shape[0]) - 1
    while right < last and float(power[right]) > half:
        right += 1
    if float(power[right]) > half:
        return float("nan")
    denom_r = float(power[right - 1] - power[right])
    frac_r = (float(power[right - 1]) - half) / denom_r if denom_r != 0.0 else 0.0
    pos_r = float(right - 1) + frac_r
    return float((pos_r - pos_l) * step_m)


def _find_mainlobe_bounds(power: FloatArray, peak_idx: int) -> tuple[int, int]:
    last = int(power.shape[0]) - 1
    lo = peak_idx
    while lo > 0 and float(power[lo - 1]) <= float(power[lo]):
        lo -= 1
    hi = peak_idx
    while hi < last and float(power[hi + 1]) <= float(power[hi]):
        hi += 1
    return lo, hi


def _measure_1d_cut(
    power: FloatArray,
    peak_idx: int,
    step_m: float,
) -> tuple[float, float, float, int, int]:
    width_m = _find_half_power_width(power, peak_idx, step_m)
    lo, hi = _find_mainlobe_bounds(power, peak_idx)
    p_peak = max(float(power[peak_idx]), 1.0e-30)
    main_energy = float(np.sum(power[lo : hi + 1]))
    total_energy = float(np.sum(power))
    side_energy = max(0.0, total_energy - main_energy)

    left_side = power[:lo]
    right_side = power[hi + 1 :]
    if lo == 0 or hi == int(power.shape[0]) - 1 or (left_side.size == 0 and right_side.size == 0):
        pslr_db = float("nan")
        islr_db = float("nan")
    else:
        max_side = 0.0
        if left_side.size > 0:
            max_side = max(max_side, float(np.max(left_side)))
        if right_side.size > 0:
            max_side = max(max_side, float(np.max(right_side)))
        pslr_db = float(10.0 * math.log10(max(max_side, 1.0e-30) / p_peak))
        islr_db = float(10.0 * math.log10(max(side_energy, 1.0e-30) / max(main_energy, 1.0e-30)))
    return width_m, pslr_db, islr_db, lo, hi


def _extract_patch(
    image: ComplexArray,
    center_rc: tuple[int, int],
    half_window: int,
) -> tuple[NDArray[np.complex128], int, int]:
    n_rows, n_cols = image.shape
    cr, cc = center_rc
    hw = min(half_window, cr, cc, n_rows - 1 - cr, n_cols - 1 - cc)
    if hw < 4:
        raise ValueError(
            f"Target at ({cr}, {cc}) is too close to edge of image shape {image.shape} "
            f"(available margin={hw} px < 4 px)"
        )
    r0 = cr - hw
    c0 = cc - hw
    patch = np.asarray(image[r0 : cr + hw, c0 : cc + hw], dtype=np.complex128)
    return patch, r0, c0


def measure_ipr(
    image: ComplexArray,
    row_ss_m: float,
    col_ss_m: float,
    *,
    center_rc: tuple[int, int] | None = None,
    expected_rc: tuple[float, float] | None = None,
    half_window: int = 32,
    oversample: int = 16,
    coherent_gain: float | None = None,
    expected_rcs_dbsm: float | None = None,
    search_radius_px: int | None = None,
) -> IPRMetrics:
    """Measure oversampled 2D/1D impulse response metrics on a (row=range, col=az) image."""
    img: NDArray[np.complex128] = np.asarray(image, dtype=np.complex128)
    if img.ndim != 2:
        raise ValueError(f"image must be 2D, got shape {img.shape}")
    if row_ss_m <= 0.0 or col_ss_m <= 0.0:
        raise ValueError("row_ss_m and col_ss_m must be strictly positive")

    n_rows, n_cols = img.shape
    if center_rc is None:
        mag = np.abs(img)
        if expected_rc is not None and search_radius_px is not None:
            er = int(round(expected_rc[0]))
            ec = int(round(expected_rc[1]))
            r_lo = max(0, er - search_radius_px)
            r_hi = min(n_rows, er + search_radius_px + 1)
            c_lo = max(0, ec - search_radius_px)
            c_hi = min(n_cols, ec + search_radius_px + 1)
            win = mag[r_lo:r_hi, c_lo:c_hi]
            sub_idx = np.unravel_index(int(np.argmax(win)), win.shape)
            cr, cc = r_lo + int(sub_idx[0]), c_lo + int(sub_idx[1])
        else:
            idx = np.unravel_index(int(np.argmax(mag)), mag.shape)
            cr, cc = int(idx[0]), int(idx[1])
    else:
        cr, cc = int(center_rc[0]), int(center_rc[1])

    patch, r0, c0 = _extract_patch(img, (cr, cc), half_window)
    up = upsample_2d(patch, oversample=oversample)
    power = np.abs(up) ** 2
    # Guard peak search inside patch (avoid spurious boundary peak if margin is tight).
    pk_r, pk_c = np.unravel_index(int(np.argmax(power)), power.shape)
    pr_i, pc_i = int(pk_r), int(pk_c)

    dr_off = (
        _parabolic_offset(
            float(power[pr_i - 1, pc_i]),
            float(power[pr_i, pc_i]),
            float(power[pr_i + 1, pc_i]),
        )
        if 0 < pr_i < power.shape[0] - 1
        else 0.0
    )
    dc_off = (
        _parabolic_offset(
            float(power[pr_i, pc_i - 1]),
            float(power[pr_i, pc_i]),
            float(power[pr_i, pc_i + 1]),
        )
        if 0 < pc_i < power.shape[1] - 1
        else 0.0
    )

    peak_row = float(r0) + (float(pr_i) + dr_off) / float(oversample)
    peak_col = float(c0) + (float(pc_i) + dc_off) / float(oversample)
    p_peak = float(power[pr_i, pc_i])
    p_est = p_peak
    if 0 < pr_i < power.shape[0] - 1 and 0 < pc_i < power.shape[1] - 1:
        dr_term = -0.25 * (float(power[pr_i - 1, pc_i]) - float(power[pr_i + 1, pc_i])) * dr_off
        dc_term = -0.25 * (float(power[pr_i, pc_i - 1]) - float(power[pr_i, pc_i + 1])) * dc_off
        p_est = float(np.clip(p_peak + dr_term + dc_term, p_peak, 1.1 * p_peak))
    peak_amp = math.sqrt(max(p_est, 0.0))

    step_r = float(row_ss_m) / float(oversample)
    step_c = float(col_ss_m) / float(oversample)
    range_res_m, pslr_rg, islr_rg, r_lo, r_hi = _measure_1d_cut(power[:, pc_i], pr_i, step_r)
    az_res_m, pslr_az, islr_az, c_lo, c_hi = _measure_1d_cut(power[pr_i, :], pc_i, step_c)

    main_2d = float(np.sum(power[r_lo : r_hi + 1, c_lo : c_hi + 1]))
    total_2d = float(np.sum(power))
    islr_2d = float(10.0 * math.log10(max(total_2d - main_2d, 1.0e-30) / max(main_2d, 1.0e-30)))

    finite_pslrs = [v for v in (pslr_rg, pslr_az) if math.isfinite(v)]
    pslr_worst = max(finite_pslrs) if finite_pslrs else float("nan")

    exp_r, exp_c = (
        expected_rc if expected_rc is not None else (float(n_rows // 2), float(n_cols // 2))
    )
    peak_error_m = float(math.hypot((peak_row - exp_r) * row_ss_m, (peak_col - exp_c) * col_ss_m))

    rcs_meas: float | None = None
    rcs_err: float | None = None
    if coherent_gain is not None:
        rcs_meas = compute_calibrated_rcs_dbsm(peak_amp, coherent_gain)
        if expected_rcs_dbsm is not None:
            rcs_err = float(rcs_meas - expected_rcs_dbsm)

    return IPRMetrics(
        peak_row=peak_row,
        peak_col=peak_col,
        peak_amp=peak_amp,
        peak_error_m=peak_error_m,
        range_res_m=range_res_m,
        cross_range_res_m=az_res_m,
        pslr_range_db=pslr_rg,
        pslr_az_db=pslr_az,
        pslr_db=pslr_worst,
        islr_range_db=islr_rg,
        islr_az_db=islr_az,
        islr_2d_db=islr_2d,
        rcs_meas_dbsm=rcs_meas,
        rcs_expected_dbsm=expected_rcs_dbsm,
        rcs_error_db=rcs_err,
    )


def extract_ipr_cuts(
    image: ComplexArray,
    row_ss_m: float,
    col_ss_m: float,
    center_rc: tuple[int, int] | None = None,
    *,
    half_window: int = 32,
    oversample: int = 16,
) -> IPRProfile:
    """Extract normalized oversampled 1D range and cross-range dB cuts around a peak."""
    img: NDArray[np.complex128] = np.asarray(image, dtype=np.complex128)
    if img.ndim != 2:
        raise ValueError(f"image must be 2D, got shape {img.shape}")
    if row_ss_m <= 0.0 or col_ss_m <= 0.0:
        raise ValueError("row_ss_m and col_ss_m must be strictly positive")
    if center_rc is None:
        idx = np.unravel_index(int(np.argmax(np.abs(img))), img.shape)
        cr, cc = int(idx[0]), int(idx[1])
    else:
        cr, cc = int(center_rc[0]), int(center_rc[1])

    patch, r0, c0 = _extract_patch(img, (cr, cc), half_window)
    up = upsample_2d(patch, oversample=oversample)
    power = np.abs(up) ** 2
    pr_i, pc_i = (int(v) for v in np.unravel_index(int(np.argmax(power)), power.shape))
    p_peak = max(float(power[pr_i, pc_i]), 1.0e-30)

    range_axis = (np.arange(up.shape[0], dtype=np.float64) - float(pr_i)) * (
        float(row_ss_m) / float(oversample)
    )
    az_axis = (np.arange(up.shape[1], dtype=np.float64) - float(pc_i)) * (
        float(col_ss_m) / float(oversample)
    )
    range_db = np.asarray(
        10.0 * np.log10(np.maximum(power[:, pc_i], 1.0e-30) / p_peak), dtype=np.float64
    )
    az_db = np.asarray(
        10.0 * np.log10(np.maximum(power[pr_i, :], 1.0e-30) / p_peak), dtype=np.float64
    )
    return IPRProfile(
        peak_row=float(r0) + float(pr_i) / float(oversample),
        peak_col=float(c0) + float(pc_i) / float(oversample),
        range_axis_m=range_axis,
        range_db=range_db,
        az_axis_m=az_axis,
        az_db=az_db,
    )


__all__ = [
    "IPRMetrics",
    "IPRProfile",
    "compute_calibrated_rcs_dbsm",
    "compute_coherent_gain",
    "extract_ipr_cuts",
    "measure_ipr",
    "upsample_2d",
]
