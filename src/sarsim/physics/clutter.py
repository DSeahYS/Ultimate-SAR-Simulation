from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln, kv, ndtr
from scipy.stats import gamma as gamma_dist

from sarsim.physics.analytical import C0, EPS0

FloatArray = NDArray[np.float64]
Complex64Array = NDArray[np.complex64]

ClutterModel = Literal["k", "gamma", "weibull", "rayleigh"]
SeaPol = Literal["VV", "HH", "HV", "VH"]

_VALID_MODELS: set[str] = {"k", "gamma", "weibull", "rayleigh"}
_VALID_POLS: set[str] = {"VV", "HH", "HV", "VH"}
_GRAVITY_MPS2 = 9.80665
_SURFACE_TENSION_OVER_RHO = 7.4e-5


@dataclass(slots=True)
class ClutterConfig:
    """Configuration for spatially correlated complex SAR clutter synthesis."""

    model: ClutterModel = "k"
    shape_nu: float = 2.0
    mean_sigma0_dbsm: float = -15.0
    corr_length_x_m: float = 2.0
    corr_length_y_m: float = 2.0
    pixel_spacing_m: float = 0.5
    wind_speed_mps: float = 8.0
    incidence_deg: float = 40.0
    freq_hz: float = 10.0e9
    foliage_depth_m: float = 0.0
    foliage_attenuation_db_per_m: float = 0.5
    seed: int | None = 0

    def __post_init__(self) -> None:
        if self.model not in _VALID_MODELS:
            raise ValueError(f"model must be one of {sorted(_VALID_MODELS)}, got {self.model!r}")
        if self.shape_nu <= 0.0 or not math.isfinite(self.shape_nu):
            raise ValueError(f"shape_nu must be finite and > 0, got {self.shape_nu}")
        if self.pixel_spacing_m <= 0.0 or not math.isfinite(self.pixel_spacing_m):
            raise ValueError("pixel_spacing_m must be finite and > 0")
        if self.corr_length_x_m < 0.0 or self.corr_length_y_m < 0.0:
            raise ValueError("correlation lengths must be >= 0")
        if not (0.0 < self.incidence_deg < 90.0):
            raise ValueError(f"incidence_deg must be in (0, 90), got {self.incidence_deg}")
        if self.freq_hz <= 0.0:
            raise ValueError("freq_hz must be > 0")
        if self.wind_speed_mps < 0.0:
            raise ValueError("wind_speed_mps must be >= 0")
        if self.foliage_depth_m < 0.0 or self.foliage_attenuation_db_per_m < 0.0:
            raise ValueError("foliage_depth_m and foliage_attenuation_db_per_m must be >= 0")


def _gaussian_filter_rfft2(
    field: FloatArray,
    corr_length_x_m: float,
    corr_length_y_m: float,
    pixel_spacing_m: float,
) -> FloatArray:
    """Filter a real white 2D field to Gaussian autocorrelation ``exp(-(dx/lx)^2 - (dy/ly)^2)``."""
    ny, nx = field.shape
    if corr_length_x_m <= 0.0 and corr_length_y_m <= 0.0:
        std = float(np.std(field))
        return np.asarray(field / std if std > 0.0 else field, dtype=np.float64)

    fy = np.fft.fftfreq(ny, d=pixel_spacing_m)
    fx = np.fft.rfftfreq(nx, d=pixel_spacing_m)
    arg = 0.5 * (math.pi**2) * (
        (fy[:, None] * corr_length_y_m) ** 2 + (fx[None, :] * corr_length_x_m) ** 2
    )
    transfer = np.exp(-arg)
    spec = np.fft.rfft2(field) * transfer
    out = np.asarray(np.fft.irfft2(spec, s=(ny, nx)), dtype=np.float64)
    out -= float(np.mean(out))
    std = float(np.std(out))
    if std > 0.0:
        out /= std
    return out


def k_distribution_pdf(
    intensity: FloatArray,
    mean_intensity: float,
    shape_nu: float,
) -> FloatArray:
    """Analytical K-distribution intensity PDF for unit-look speckle with Gamma(nu) texture.

    Satisfies ``E[I] = mu`` and ``E[I^2] / E[I]^2 = 2 * (1 + 1 / nu)``:
        ``p(I) = (2*nu/(mu*Gamma(nu))) * (nu*I/mu)^((nu-1)/2) * K_{nu-1}(2*sqrt(nu*I/mu))``.
    """
    if mean_intensity <= 0.0:
        raise ValueError("mean_intensity must be > 0")
    if shape_nu <= 0.0:
        raise ValueError("shape_nu must be > 0")
    x = np.asarray(intensity, dtype=np.float64)
    out = np.zeros_like(x, dtype=np.float64)
    pos = x > 0.0
    if np.any(pos):
        scaled = (shape_nu / mean_intensity) * x[pos]
        arg = 2.0 * np.sqrt(scaled)
        log_pref = (
            math.log(2.0 * shape_nu / mean_intensity)
            - gammaln(shape_nu)
            + 0.5 * (shape_nu - 1.0) * np.log(scaled)
        )
        # Compute via log-prefactor * kv to keep moderate/large nu numerically stable.
        bessel = kv(shape_nu - 1.0, arg)
        vals = np.exp(np.clip(log_pref, -700.0, 700.0)) * bessel
        out[pos] = np.where(np.isfinite(vals), vals, 0.0)
    return out


def generate_correlated_clutter(
    shape: tuple[int, int],
    config: ClutterConfig,
) -> Complex64Array:
    """Generate a 2D spatially correlated complex clutter field matching ``config``.

    Uses separable Gaussian ``rfft2`` spectral filtering for circular complex speckle
    and a correlated Gaussian copula for exact marginal texture statistics:
    - ``"k"``: Gamma(nu, 1/nu) texture * unit-variance complex Gaussian speckle
      (``E[I] = mu``, ``E[I^2]/E[I]^2 = 2*(1 + 1/nu)``).
    - ``"rayleigh"``: pure unit-variance complex Gaussian speckle (Exponential intensity).
    - ``"gamma"``: multi-look Gamma(shape=nu, scale=mu/nu) intensity with correlated phase.
    - ``"weibull"``: Weibull amplitude with shape ``c = shape_nu`` scaled to ``E[I] = mu``.
    """
    ny, nx = int(shape[0]), int(shape[1])
    if ny < 1 or nx < 1:
        raise ValueError(f"shape must contain positive dimensions, got {shape}")

    rng = np.random.default_rng(config.seed)
    mu = 10.0 ** (float(config.mean_sigma0_dbsm) / 10.0)

    g_re = _gaussian_filter_rfft2(
        rng.standard_normal((ny, nx)),
        config.corr_length_x_m,
        config.corr_length_y_m,
        config.pixel_spacing_m,
    )
    g_im = _gaussian_filter_rfft2(
        rng.standard_normal((ny, nx)),
        config.corr_length_x_m,
        config.corr_length_y_m,
        config.pixel_spacing_m,
    )
    speckle = (g_re + 1j * g_im) / math.sqrt(2.0)

    if config.model == "rayleigh":
        return np.asarray(math.sqrt(mu) * speckle, dtype=np.complex64)

    # Correlate texture smoothly over 2x the speckle correlation length so short-lag
    # field autocorrelation stays governed by (corr_length_x_m, corr_length_y_m).
    g_tex = _gaussian_filter_rfft2(
        rng.standard_normal((ny, nx)),
        2.0 * config.corr_length_x_m,
        2.0 * config.corr_length_y_m,
        config.pixel_spacing_m,
    )
    u_tex = np.clip(ndtr(g_tex), 1.0e-12, 1.0 - 1.0e-12)
    nu = float(config.shape_nu)

    if config.model == "k":
        tau = np.asarray(gamma_dist.ppf(u_tex, a=nu, scale=1.0 / nu), dtype=np.float64)
        field = np.sqrt(mu * tau) * speckle
        return np.asarray(field, dtype=np.complex64)

    phase = np.exp(1j * np.angle(speckle))
    if config.model == "gamma":
        intensity = np.asarray(gamma_dist.ppf(u_tex, a=nu, scale=mu / nu), dtype=np.float64)
        return np.asarray(np.sqrt(np.maximum(intensity, 0.0)) * phase, dtype=np.complex64)

    # Weibull amplitude distribution with shape c = nu, E[A^2] = mu.
    scale_b = math.sqrt(mu / math.exp(gammaln(1.0 + 2.0 / nu)))
    amp = scale_b * ((-np.log1p(-u_tex)) ** (1.0 / nu))
    return np.asarray(amp * phase, dtype=np.complex64)


def _seawater_permittivity(freq_hz: float) -> complex:
    """Single-Debye seawater relative permittivity (T=20 C, S=35 psu) for ``exp(+j*omega*t)``."""
    omega = 2.0 * math.pi * freq_hz
    eps_inf = 4.9
    eps_s = 72.0
    tau_s = 9.2e-12
    sigma_s_m = 4.5
    return complex(
        eps_inf
        + (eps_s - eps_inf) / (1.0 + 1j * omega * tau_s)
        - 1j * sigma_s_m / (omega * EPS0)
    )


def sea_bragg_sigma0_dbsm(
    wind_speed_mps: float,
    incidence_deg: float,
    freq_hz: float,
    pol: SeaPol = "VV",
) -> float:
    """First-order Bragg ocean surface backscatter ``sigma0`` [dBsm].

    Uses a Debye seawater dielectric model, Valenzuela Bragg scattering coefficients,
    and a Wu drag / short-gravity capillary saturation spectrum scaling monotonically
    with wind speed. At moderate X-band incidence (30-60 deg), ``VV > HH``.
    """
    if pol not in _VALID_POLS:
        raise ValueError(f"pol must be one of {sorted(_VALID_POLS)}, got {pol!r}")
    if wind_speed_mps < 0.0:
        raise ValueError("wind_speed_mps must be >= 0")
    if not (0.0 < incidence_deg < 90.0):
        raise ValueError(f"incidence_deg must be in (0, 90), got {incidence_deg}")
    if freq_hz <= 0.0:
        raise ValueError("freq_hz must be > 0")

    theta = math.radians(float(incidence_deg))
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    k0 = 2.0 * math.pi * float(freq_hz) / C0
    k_bragg = max(2.0 * k0 * sin_t, 1.0e-6)

    eps = _seawater_permittivity(float(freq_hz))
    root = np.sqrt(eps - sin_t * sin_t + 0j)
    if root.imag > 0.0 or (root.imag == 0.0 and root.real < 0.0):
        root = -root

    g_hh = (cos_t - root) / (cos_t + root)
    g_vv = ((eps - 1.0) * (sin_t * sin_t - eps * (1.0 + sin_t * sin_t))) / (
        (eps * cos_t + root) ** 2
    )
    if pol == "VV":
        g_sq = float(abs(g_vv) ** 2)
    elif pol == "HH":
        g_sq = float(abs(g_hh) ** 2)
    else:
        g_sq = float((0.15 * abs(g_hh)) ** 2)

    u10 = max(float(wind_speed_mps), 0.1)
    drag_cd = (0.8 + 0.065 * u10) * 1.0e-3
    u_star = math.sqrt(drag_cd) * u10
    c_phase = math.sqrt(_GRAVITY_MPS2 / k_bragg + _SURFACE_TENSION_OVER_RHO * k_bragg)
    # Capillary/short-gravity curvature spectrum scaled with friction velocity ratio.
    spectrum = 0.004 * ((u_star / c_phase) ** 1.3) / (k_bragg**4)
    sigma0_lin = 16.0 * math.pi * (k0**4) * (cos_t**4) * g_sq * spectrum
    return float(10.0 * math.log10(max(sigma0_lin, 1.0e-30)))


def foliage_volume_response(
    depth_m: float,
    atten_db_per_m: float,
    backscatter_vol_db: float,
    incidence_deg: float,
) -> tuple[float, float]:
    """Compute canopy two-way attenuation and integrated volume backscatter ``sigma0_vol``.

    Uses radiative transfer integration along slant path ``d / cos(theta)``:
        ``T_2way = exp(-2 * alpha * d / cos(theta))``
        ``sigma0_vol = sigma_v * cos(theta) / (2 * alpha) * (1 - exp(-2 * alpha * d / cos(theta)))``
    where ``alpha = atten_db_per_m * ln(10) / 10`` [Np/m, power basis] and
    ``sigma_v = 10^(backscatter_vol_db / 10)`` [m^2 / m^3].

    Returns ``(two_way_atten_linear, sigma0_vol_linear)``.
    """
    if depth_m < 0.0:
        raise ValueError("depth_m must be >= 0")
    if atten_db_per_m < 0.0:
        raise ValueError("atten_db_per_m must be >= 0")
    if not (0.0 <= incidence_deg < 90.0):
        raise ValueError(f"incidence_deg must be in [0, 90), got {incidence_deg}")

    cos_t = math.cos(math.radians(float(incidence_deg)))
    alpha = float(atten_db_per_m) * math.log(10.0) / 10.0
    sigma_v = 10.0 ** (float(backscatter_vol_db) / 10.0)
    tau = 2.0 * alpha * float(depth_m) / cos_t
    two_way_atten = math.exp(-tau)
    if tau <= 1.0e-12:
        sigma0_vol = sigma_v * float(depth_m)
    else:
        sigma0_vol = sigma_v * cos_t / (2.0 * alpha) * (-math.expm1(-tau))
    return float(two_way_atten), float(sigma0_vol)


def apply_clutter_to_image(
    image: NDArray[np.complex64] | NDArray[np.complex128],
    config: ClutterConfig,
) -> Complex64Array:
    """Superpose correlated complex clutter onto a 2D complex SAR image.

    Additive superposition preserves deterministic target phase while producing
    uniform circular phase statistics across background clutter pixels.
    """
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2D, got shape {arr.shape}")
    clutter = generate_correlated_clutter((int(arr.shape[0]), int(arr.shape[1])), config)
    return np.asarray(arr.astype(np.complex64) + clutter, dtype=np.complex64)


__all__ = [
    "ClutterConfig",
    "ClutterModel",
    "SeaPol",
    "apply_clutter_to_image",
    "foliage_volume_response",
    "generate_correlated_clutter",
    "k_distribution_pdf",
    "sea_bragg_sigma0_dbsm",
]
