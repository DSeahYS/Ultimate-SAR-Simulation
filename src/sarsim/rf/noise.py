from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

K_BOLTZMANN = 1.380649e-23

FloatArray = NDArray[np.float64]
Complex64Array = NDArray[np.complex64]
Complex128Array = NDArray[np.complex128]


@dataclass(slots=True, frozen=True)
class RfiTone:
    """Narrowband CW (``bandwidth_hz == 0``) or wideband chirp RFI specification."""

    freq_offset_hz: float
    inr_db: float
    bandwidth_hz: float = 0.0
    phase_rad: float = 0.0


def thermal_noise_power_w(
    bandwidth_hz: float,
    temp_k: float = 290.0,
    noise_figure_db: float = 0.0,
) -> float:
    """Return complex baseband thermal noise power ``k_B * T * B * F`` [W]."""
    if bandwidth_hz <= 0.0:
        raise ValueError("bandwidth_hz must be > 0")
    if temp_k <= 0.0:
        raise ValueError("temp_k must be > 0")
    if noise_figure_db < 0.0:
        raise ValueError("noise_figure_db must be >= 0")
    noise_factor = 10.0 ** (noise_figure_db / 10.0)
    return float(K_BOLTZMANN * temp_k * bandwidth_hz * noise_factor)


def generate_flicker_phase_noise(
    n_samples: int,
    sample_rate_hz: float,
    *,
    dbc_hz_1khz: float = -90.0,
    corner_hz: float = 1.0e4,
    batch_size: int = 1,
    seed: int | np.random.Generator | None = None,
) -> FloatArray:
    """Synthesize real-valued ``1/f`` oscillator phase noise [rad] via spectral shaping.

    One-sided PSD follows ``S_phi(f) = 2 * 10^(dbc_hz_1khz / 10) * (1000 / f) * (1 + f / corner)``
    so the flicker region ``f << corner_hz`` has a ``-10 dB/decade`` power PSD slope and flattens
    to a white floor above ``corner_hz``. Returns shape ``(n_samples,)`` when ``batch_size == 1``
    else ``(batch_size, n_samples)``.
    """
    if n_samples < 4:
        raise ValueError("n_samples must be >= 4")
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be > 0")
    if corner_hz <= 0.0:
        raise ValueError("corner_hz must be > 0")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate_hz)
    s0 = 2.0 * (10.0 ** (dbc_hz_1khz / 10.0))

    psd_1s = np.zeros_like(freqs)
    pos = freqs > 0.0
    psd_1s[pos] = s0 * (1000.0 / freqs[pos]) * (1.0 + freqs[pos] / corner_hz)

    # For numpy irfft(X, n=N), E[|X[k]|^2] = 0.5 * fs * N * S_1s(f_k) yields exact one-sided PSD.
    scale = np.sqrt(0.5 * sample_rate_hz * float(n_samples) * psd_1s)
    re = rng.standard_normal((batch_size, freqs.size))
    im = rng.standard_normal((batch_size, freqs.size))
    spec = ((re + 1j * im) * (scale[None, :] / math.sqrt(2.0))).astype(np.complex128)
    spec[:, 0] = 0.0
    if n_samples % 2 == 0:
        spec[:, -1] = (rng.standard_normal(batch_size) * scale[-1]).astype(np.complex128)

    phi = np.fft.irfft(spec, n=n_samples, axis=-1)
    if batch_size == 1:
        return np.asarray(phi[0], dtype=np.float64)
    return np.asarray(phi, dtype=np.float64)


def add_thermal_noise(
    signal: Complex64Array | Complex128Array,
    *,
    bandwidth_hz: float,
    temp_k: float = 290.0,
    noise_figure_db: float = 0.0,
    seed: int | np.random.Generator | None = None,
) -> Complex64Array | Complex128Array:
    """Add complex circular AWGN with total power ``k_B * T * B * F``."""
    p_noise = thermal_noise_power_w(
        bandwidth_hz=bandwidth_hz,
        temp_k=temp_k,
        noise_figure_db=noise_figure_db,
    )
    sigma = math.sqrt(0.5 * p_noise)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    re = rng.standard_normal(signal.shape)
    im = rng.standard_normal(signal.shape)
    noise = sigma * (re + 1j * im)
    out = np.asarray(signal, dtype=np.complex128) + noise
    if signal.dtype == np.complex64:
        return np.asarray(out, dtype=np.complex64)
    return np.asarray(out, dtype=np.complex128)


def inject_rfi_tones(
    signal: Complex64Array | Complex128Array,
    sample_rate_hz: float,
    tones: Sequence[RfiTone],
    *,
    noise_power_w: float,
) -> Complex64Array | Complex128Array:
    """Inject narrowband CW or wideband linear-chirp RFI parameterized by INR [dB].

    Each tone has per-sample power ``P_rfi = noise_power_w * 10**(inr_db / 10)``.
    """
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be > 0")
    if noise_power_w <= 0.0:
        raise ValueError("noise_power_w must be > 0")
    if not tones:
        return signal.copy()

    n_samples = signal.shape[-1]
    t_s = np.arange(n_samples, dtype=np.float64) / sample_rate_hz
    t_dur = float(n_samples) / sample_rate_hz
    t_c = t_s - 0.5 * t_dur
    interference = np.zeros(n_samples, dtype=np.complex128)

    for tone in tones:
        if tone.bandwidth_hz < 0.0:
            raise ValueError("tone.bandwidth_hz must be >= 0")
        amp = math.sqrt(noise_power_w * (10.0 ** (tone.inr_db / 10.0)))
        if tone.bandwidth_hz == 0.0:
            phase = 2.0 * math.pi * tone.freq_offset_hz * t_s + tone.phase_rad
        else:
            slope = tone.bandwidth_hz / max(t_dur, 1.0 / sample_rate_hz)
            phase = (
                2.0 * math.pi * (tone.freq_offset_hz * t_c + 0.5 * slope * t_c * t_c)
                + tone.phase_rad
            )
        interference += amp * np.exp(1j * phase)

    out = np.asarray(signal, dtype=np.complex128) + interference
    if signal.dtype == np.complex64:
        return np.asarray(out, dtype=np.complex64)
    return np.asarray(out, dtype=np.complex128)
