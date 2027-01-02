from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.signal import correlate, windows

C0_MPS = 299_792_458.0

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

# Primitive feedback polynomial exponents (x^n + ... + 1) over GF(2) for maximal m-sequences.
_LFSR_TAPS: dict[int, tuple[int, ...]] = {
    2: (2, 1),
    3: (3, 2),
    4: (4, 3),
    5: (5, 3),
    6: (6, 5),
    7: (7, 6),
    8: (8, 6, 5, 4),
    9: (9, 5),
    10: (10, 3),
    11: (11, 9),
    12: (12, 6, 4, 1),
    13: (13, 4, 3, 1),
    14: (14, 5, 3, 1),
    15: (15, 14),
}


def _make_window(name: str | None, length: int) -> FloatArray:
    if name is None or name == "rect":
        return np.ones(length, dtype=np.float64)
    return np.asarray(windows.get_window(name, length, fftbins=False), dtype=np.float64)


def generate_lfm_chirp(
    bandwidth_hz: float,
    pulse_duration_s: float,
    sample_rate_hz: float,
    *,
    center_offset_hz: float = 0.0,
    up_chirp: bool = True,
) -> tuple[FloatArray, ComplexArray]:
    """Generate a unit-envelope baseband complex LFM chirp centered at ``t = 0``."""
    if bandwidth_hz <= 0.0:
        raise ValueError("bandwidth_hz must be > 0")
    if pulse_duration_s <= 0.0:
        raise ValueError("pulse_duration_s must be > 0")
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be > 0")

    n_samples = max(1, int(round(pulse_duration_s * sample_rate_hz)))
    t_s = (np.arange(n_samples, dtype=np.float64) - 0.5 * (n_samples - 1)) / sample_rate_hz
    rate = (bandwidth_hz if up_chirp else -bandwidth_hz) / pulse_duration_s
    phase_rad = 2.0 * math.pi * (center_offset_hz * t_s + 0.5 * rate * t_s * t_s)
    chirp = np.exp(1j * phase_rad).astype(np.complex128)
    return t_s, chirp


def lfm_matched_filter(
    rx_signal: NDArray[np.complex64] | ComplexArray,
    ref_chirp: ComplexArray,
    *,
    oversample: int = 1,
    window: str | None = None,
) -> tuple[FloatArray, ComplexArray]:
    """Linear matched filter via FFT with optional symmetric zero-padded oversampling.

    Returns ``(lags_samples, profile)`` where lag ``0.0`` corresponds to ``rx[n] == ref[n]``
    and positive lags indicate delayed echoes (``rx[n] == ref[n - lag]``).
    """
    if oversample < 1:
        raise ValueError("oversample must be >= 1")
    rx = np.asarray(rx_signal, dtype=np.complex128)
    ref = np.asarray(ref_chirp, dtype=np.complex128)
    if rx.ndim != 1 or ref.ndim != 1:
        raise ValueError("rx_signal and ref_chirp must be 1D arrays")
    if rx.size == 0 or ref.size == 0:
        raise ValueError("rx_signal and ref_chirp must be non-empty")

    win = _make_window(window, ref.size)
    ref_w = ref * win
    norm = float(np.vdot(ref_w, ref).real)
    if norm <= 0.0:
        raise ValueError("ref_chirp must have non-zero energy")

    n_lin = rx.size + ref.size - 1
    spec = np.fft.fft(rx, n=n_lin) * np.conj(np.fft.fft(ref_w, n=n_lin))
    if oversample == 1:
        raw = np.fft.ifft(spec) / norm
        # Rearrange circular correlation into linear lag order [-(N_ref-1) .. +(N_rx-1)].
        profile = np.concatenate((raw[n_lin - (ref.size - 1) :], raw[: rx.size]))
        lags = np.arange(-(ref.size - 1), rx.size, dtype=np.float64)
        return lags, np.asarray(profile, dtype=np.complex128)

    n_os = n_lin * oversample
    spec_s = np.fft.fftshift(spec)
    pad_left = n_os // 2 - n_lin // 2
    pad_right = n_os - n_lin - pad_left
    spec_os = np.pad(spec_s, (pad_left, pad_right))
    raw_os = np.fft.ifft(np.fft.ifftshift(spec_os)) * (oversample / norm)
    neg_count = (ref.size - 1) * oversample
    pos_count = rx.size * oversample
    profile_os = np.concatenate((raw_os[n_os - neg_count :], raw_os[:pos_count]))
    lags_os = (np.arange(-neg_count, pos_count, dtype=np.float64)) / float(oversample)
    return lags_os, np.asarray(profile_os, dtype=np.complex128)


def fmcw_beat_freq_hz(
    range_m: float | FloatArray,
    bandwidth_hz: float,
    sweep_duration_s: float,
) -> float | FloatArray:
    """Return FMCW beat frequency magnitude ``(B / T) * (2 R / c)`` [Hz]."""
    slope = bandwidth_hz / sweep_duration_s
    return slope * (2.0 * range_m / C0_MPS)


def generate_fmcw_beat(
    center_freq_hz: float,
    bandwidth_hz: float,
    sweep_duration_s: float,
    sample_rate_hz: float,
    *,
    ranges_m: FloatArray | None = None,
    delays_s: FloatArray | None = None,
    amplitudes: ComplexArray | None = None,
    ref_delay_s: float = 0.0,
    include_rvp: bool = True,
) -> tuple[FloatArray, ComplexArray]:
    """Synthesize de-ramped FMCW beat signal matching CPHD ``SGN = -1`` sign convention.

    ``s_beat(t) = sum_m A_m * exp(-j*2*pi*(f0 + slope*t)*dtau_m + j*pi*slope*dtau_m^2)``
    where the quadratic RVP phase term is controlled by ``include_rvp``.
    """
    if center_freq_hz <= 0.0 or bandwidth_hz <= 0.0:
        raise ValueError("center_freq_hz and bandwidth_hz must be > 0")
    if sweep_duration_s <= 0.0 or sample_rate_hz <= 0.0:
        raise ValueError("sweep_duration_s and sample_rate_hz must be > 0")
    if (ranges_m is None) == (delays_s is None):
        raise ValueError("Provide exactly one of ranges_m or delays_s")

    if delays_s is not None:
        tau = np.asarray(delays_s, dtype=np.float64) - float(ref_delay_s)
    else:
        assert ranges_m is not None
        tau = (2.0 / C0_MPS) * np.asarray(ranges_m, dtype=np.float64) - float(ref_delay_s)
    if tau.ndim != 1:
        raise ValueError("ranges_m / delays_s must be 1D")

    if amplitudes is None:
        amps = np.ones(tau.shape[0], dtype=np.complex128)
    else:
        amps = np.asarray(amplitudes, dtype=np.complex128)
        if amps.shape != tau.shape:
            raise ValueError(f"amplitudes shape {amps.shape} must match delays shape {tau.shape}")

    n_samples = max(1, int(round(sweep_duration_s * sample_rate_hz)))
    t_s = np.arange(n_samples, dtype=np.float64) / sample_rate_hz
    f0 = center_freq_hz - 0.5 * bandwidth_hz
    slope = bandwidth_hz / sweep_duration_s
    freqs_hz = f0 + slope * t_s

    beat = np.zeros(n_samples, dtype=np.complex128)
    if tau.size == 0:
        return t_s, beat

    rvp_phase = (math.pi * slope * tau * tau) if include_rvp else np.zeros_like(tau)
    chunk = 64
    for start in range(0, tau.size, chunk):
        stop = min(start + chunk, tau.size)
        tau_c = tau[start:stop]
        a_c = amps[start:stop] * np.exp(1j * rvp_phase[start:stop])
        phase = -2.0 * math.pi * freqs_hz[:, None] * tau_c[None, :]
        beat += np.exp(1j * phase) @ a_c
    return t_s, beat


def generate_sfcw_tones(
    center_freq_hz: float,
    bandwidth_hz: float,
    num_tones: int,
    *,
    ranges_m: FloatArray | None = None,
    delays_s: FloatArray | None = None,
    amplitudes: ComplexArray | None = None,
    ref_delay_s: float = 0.0,
) -> tuple[FloatArray, ComplexArray]:
    """Generate a stepped-frequency discrete tone grid and optional scatterer response."""
    if center_freq_hz <= 0.0 or bandwidth_hz <= 0.0:
        raise ValueError("center_freq_hz and bandwidth_hz must be > 0")
    if num_tones < 2:
        raise ValueError("num_tones must be >= 2")

    f0 = center_freq_hz - 0.5 * bandwidth_hz
    f1 = center_freq_hz + 0.5 * bandwidth_hz
    freqs_hz = np.linspace(f0, f1, num_tones, dtype=np.float64)

    if ranges_m is None and delays_s is None:
        return freqs_hz, np.ones(num_tones, dtype=np.complex128)
    if ranges_m is not None and delays_s is not None:
        raise ValueError("Provide at most one of ranges_m or delays_s")

    if delays_s is not None:
        tau = np.asarray(delays_s, dtype=np.float64) - float(ref_delay_s)
    else:
        assert ranges_m is not None
        tau = (2.0 / C0_MPS) * np.asarray(ranges_m, dtype=np.float64) - float(ref_delay_s)
    if amplitudes is None:
        amps = np.ones(tau.shape[0], dtype=np.complex128)
    else:
        amps = np.asarray(amplitudes, dtype=np.complex128)
        if amps.shape != tau.shape:
            raise ValueError(f"amplitudes shape {amps.shape} must match delays shape {tau.shape}")

    tones = np.zeros(num_tones, dtype=np.complex128)
    if tau.size == 0:
        return freqs_hz, tones

    chunk = 64
    for start in range(0, tau.size, chunk):
        stop = min(start + chunk, tau.size)
        phase = -2.0 * math.pi * freqs_hz[:, None] * tau[None, start:stop]
        tones += np.exp(1j * phase) @ amps[start:stop]
    return freqs_hz, tones


def sfcw_reconstruct_range(
    freqs_hz: FloatArray,
    tones: ComplexArray,
    *,
    oversample: int = 16,
    window: str | None = None,
) -> tuple[FloatArray, ComplexArray]:
    """Reconstruct unambiguous monostatic slant-range profile from uniform SFCW tones."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    sig = np.asarray(tones, dtype=np.complex128)
    if freqs.ndim != 1 or sig.ndim != 1 or freqs.shape != sig.shape:
        raise ValueError("freqs_hz and tones must be 1D arrays of identical shape")
    if freqs.size < 2:
        raise ValueError("At least 2 frequency tones are required")
    if oversample < 1:
        raise ValueError("oversample must be >= 1")

    diffs = np.diff(freqs)
    df = float(np.mean(diffs))
    if df <= 0.0 or not np.allclose(diffs, df, rtol=1e-6, atol=1e-6):
        raise ValueError("freqs_hz must be strictly increasing and uniformly spaced")

    win = _make_window(window, sig.size)
    win_sum = float(np.sum(win))
    n_fft = sig.size * oversample
    # IFFT cancels exp(-j*2*pi*k*df*2R/c) at m / n_fft = df * 2R / c.
    profile = np.fft.ifft(sig * win, n=n_fft) * (float(n_fft) / win_sum)
    ranges_m = np.arange(n_fft, dtype=np.float64) * (C0_MPS / (2.0 * n_fft * df))
    return ranges_m, np.asarray(profile, dtype=np.complex128)


def generate_pmcw_sequence(
    order: int = 10,
    *,
    seed: int = 1,
    samples_per_chip: int = 1,
) -> ComplexArray:
    """Generate a deterministic maximal-length LFSR m-sequence with BPSK coding (+/-1)."""
    taps = _LFSR_TAPS.get(order)
    if taps is None:
        valid = ", ".join(str(k) for k in sorted(_LFSR_TAPS))
        raise ValueError(f"Unsupported LFSR order {order}; supported orders: {valid}")
    if samples_per_chip < 1:
        raise ValueError("samples_per_chip must be >= 1")

    mask = (1 << order) - 1
    state = seed & mask
    if state == 0:
        raise ValueError("seed must be non-zero modulo 2**order")

    length = mask
    chips = np.empty(length, dtype=np.float64)
    for idx in range(length):
        chips[idx] = 1.0 if (state & 1) == 0 else -1.0
        fb = 0
        for tap in taps:
            fb ^= (state >> (order - tap)) & 1
        state = (state >> 1) | (fb << (order - 1))

    if samples_per_chip > 1:
        chips = np.repeat(chips, samples_per_chip)
    return chips.astype(np.complex128)


def pmcw_matched_filter(
    rx_signal: ComplexArray,
    code_seq: ComplexArray,
    *,
    periodic: bool = False,
) -> tuple[NDArray[np.int64], ComplexArray]:
    """Matched-filter a PMCW BPSK sequence in periodic (circular) or linear mode."""
    rx = np.asarray(rx_signal, dtype=np.complex128)
    code = np.asarray(code_seq, dtype=np.complex128)
    if rx.ndim != 1 or code.ndim != 1:
        raise ValueError("rx_signal and code_seq must be 1D arrays")
    norm = float(np.vdot(code, code).real)
    if norm <= 0.0:
        raise ValueError("code_seq must have non-zero energy")

    if periodic:
        if rx.size != code.size:
            raise ValueError("rx_signal and code_seq must have equal length in periodic mode")
        out = np.fft.ifft(np.fft.fft(rx) * np.conj(np.fft.fft(code))) / norm
        lags = np.arange(code.size, dtype=np.int64)
        return lags, np.asarray(out, dtype=np.complex128)

    out_lin = correlate(rx, code, mode="full", method="fft") / norm
    lags_lin = np.arange(-(code.size - 1), rx.size, dtype=np.int64)
    return lags_lin, np.asarray(out_lin, dtype=np.complex128)
