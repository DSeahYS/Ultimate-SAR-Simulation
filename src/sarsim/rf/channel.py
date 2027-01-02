from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from sarsim.contracts.types import BounceEventTable, ComplexPulseMatrix, PlatformStateTable
from sarsim.rf.noise import (
    RfiTone,
    add_thermal_noise,
    generate_flicker_phase_noise,
    inject_rfi_tones_fx,
    thermal_noise_power_w,
)
from sarsim.rf.waveforms import generate_pmcw_sequence
from sarsim.schema.scenario import Polarization, ScenarioSpec
from sarsim.trajectory._frames import ecef_to_geodetic, enu_basis

C0_MPS = 299_792_458.0

FloatArray = NDArray[np.float64]
Complex128Array = NDArray[np.complex128]
Complex64Array = NDArray[np.complex64]

_POL_INDEX: dict[str, tuple[int, int]] = {
    "HH": (0, 0),
    "HV": (0, 1),
    "VH": (1, 0),
    "VV": (1, 1),
}

_MODE_TYPE_MAP: dict[str, str] = {
    "spotlight": "SPOTLIGHT",
    "sliding_spotlight": "DYNAMIC STRIPMAP",
    "stripmap": "STRIPMAP",
    "burst": "DYNAMIC STRIPMAP",
}

_FREQ_BLOCK_SIZE = 64


def compute_rre_amplitude_scale(
    tx_power_w: float,
    gain_db: float,
    wavelength_m: float,
    r_tx_m: float,
    r_rx_m: float,
) -> float:
    """Return one-way radar range equation amplitude scaling factor [sqrt(W)/m]."""
    if tx_power_w <= 0.0 or wavelength_m <= 0.0 or r_tx_m <= 0.0 or r_rx_m <= 0.0:
        raise ValueError("tx_power_w, wavelength_m, r_tx_m, and r_rx_m must be > 0")
    gain_lin = 10.0 ** (gain_db / 10.0)
    num = math.sqrt(tx_power_w) * gain_lin * wavelength_m
    den = ((4.0 * math.pi) ** 1.5) * r_tx_m * r_rx_m
    return float(num / den)


def compute_monostatic_delay_s(
    platform_pos_ecef: FloatArray,
    target_pos_ecef: FloatArray,
) -> FloatArray:
    """Compute exact float64 monostatic two-way delay ``2 * R / c`` [s]."""
    diff = np.asarray(target_pos_ecef, dtype=np.float64) - np.asarray(
        platform_pos_ecef, dtype=np.float64
    )
    return np.asarray((2.0 / C0_MPS) * np.linalg.norm(diff, axis=-1), dtype=np.float64)


def compute_bistatic_delay_s(
    tx_pos_ecef: FloatArray,
    rx_pos_ecef: FloatArray,
    target_pos_ecef: FloatArray,
) -> FloatArray:
    """Compute exact float64 bistatic propagation delay ``(R_tx + R_rx) / c`` [s]."""
    tgt = np.asarray(target_pos_ecef, dtype=np.float64)
    r_tx = np.linalg.norm(tgt - np.asarray(tx_pos_ecef, dtype=np.float64), axis=-1)
    r_rx = np.linalg.norm(tgt - np.asarray(rx_pos_ecef, dtype=np.float64), axis=-1)
    return np.asarray((r_tx + r_rx) / C0_MPS, dtype=np.float64)


def _broadcast_srp(srp_ecef: FloatArray, n_pulses: int) -> FloatArray:
    srp = np.asarray(srp_ecef, dtype=np.float64)
    if srp.shape == (3,):
        return np.broadcast_to(srp[np.newaxis, :], (n_pulses, 3)).copy()
    return srp


def _synthesize_pulse_spectrum(
    amps: Complex128Array,
    delta_tau_s: FloatArray,
    fx0_hz: float,
    fx_step_hz: float,
    n_samples: int,
    block_indices: FloatArray,
    fine_indices: FloatArray,
    *,
    rvp_slope_hz_per_s: float = 0.0,
) -> Complex128Array:
    """Evaluate ``sum_m A_m * exp(-j*2*pi*(fx0 + k*fx_step)*dtau_m)`` in float64 precision.

    Factoring ``k = b * B + r`` keeps every coarse block anchored in ``float64`` (no drift)
    while reducing trig evaluations by ~``B``x and delegating the sum to BLAS ``matmul``.
    """
    phi0 = -2.0 * math.pi * fx0_hz * delta_tau_s
    if rvp_slope_hz_per_s != 0.0:
        phi0 = phi0 + math.pi * rvp_slope_hz_per_s * delta_tau_s * delta_tau_s
    dphi = -2.0 * math.pi * fx_step_hz * delta_tau_s
    a0 = amps * np.exp(1j * phi0)

    if n_samples <= _FREQ_BLOCK_SIZE:
        fine = np.exp(1j * dphi[:, None] * np.arange(n_samples, dtype=np.float64)[None, :])
        return np.asarray(a0 @ fine, dtype=np.complex128)

    n_blocks = block_indices.shape[0]
    block_size = fine_indices.shape[0]
    coarse_step = block_indices[:, None] * float(block_size)
    a_block = a0[None, :] * np.exp(1j * (coarse_step * dphi[None, :]))
    fine = np.exp(1j * (dphi[:, None] * fine_indices[None, :]))
    # Matrix shape: (n_blocks, M) @ (M, block_size) -> (n_blocks, block_size)
    full = np.asarray(a_block @ fine, dtype=np.complex128).reshape(n_blocks * block_size)
    return full[:n_samples]


class RFChannelEngine:
    """Synthesizes NGA CPHD 1.1.0 compensated phase history (``SGN = -1``) from bounce events.

    Phase sign convention (for PR-05 FastSAR alignment):
        ``S_p(f_k) = sum_m A_m * exp(-1j * 2 * pi * f_k * (delay_m - delay_srp))``
    where ``f_k = fx0_hz + k * fx_step_hz``, ``delay_m = 2 * R_m / c`` (monostatic) or
    ``(R_tx + R_rx) / c`` (bistatic when ``rx_states`` is supplied), and ``delay_m - delay_srp``
    is computed in ``float64`` prior to casting the final pulse matrix to ``complex64``.
    """

    def __init__(
        self,
        *,
        num_samples: int | None = None,
        seed: int | None = 0,
        enable_thermal_noise: bool = True,
        enable_phase_noise: bool | None = None,
        enable_rfi: bool = True,
        include_rvp: bool = False,
        pmcw_order: int = 10,
        pmcw_compress: bool = True,
    ) -> None:
        if num_samples is not None and num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        self.num_samples = num_samples
        self.seed = seed
        self.enable_thermal_noise = bool(enable_thermal_noise)
        self.enable_phase_noise = enable_phase_noise
        self.enable_rfi = bool(enable_rfi)
        self.include_rvp = bool(include_rvp)
        self.pmcw_order = int(pmcw_order)
        self.pmcw_compress = bool(pmcw_compress)

    def _resolve_num_samples(self, scenario: ScenarioSpec) -> int:
        if self.num_samples is not None:
            return self.num_samples
        wf = scenario.waveform
        if wf.type == "pmcw":
            return (1 << self.pmcw_order) - 1
        return max(1, int(round(wf.pulse_duration_s * wf.sample_rate_hz)))

    def synthesize(
        self,
        scenario: ScenarioSpec,
        platform: PlatformStateTable,
        bounces: BounceEventTable,
        *,
        polarization: Polarization = "HH",
        rx_states: PlatformStateTable | None = None,
    ) -> ComplexPulseMatrix:
        """Synthesize a ``ComplexPulseMatrix`` conforming to ``RFEngineBackend``."""
        if polarization not in _POL_INDEX:
            raise ValueError(f"Unsupported polarization {polarization!r}")
        p_row, p_col = _POL_INDEX[polarization]

        n_pulses = int(platform.timestamps_s.shape[0])
        n_samples = self._resolve_num_samples(scenario)
        wf = scenario.waveform
        fc = float(wf.center_freq_hz)
        bw = float(wf.bandwidth_hz)
        fx0 = fc - 0.5 * bw
        fx_step = bw / max(n_samples - 1, 1)

        srp_all = _broadcast_srp(platform.aim_point_ecef, n_pulses)
        tx_pos = np.asarray(platform.arp_pos_ecef, dtype=np.float64)

        if rx_states is not None:
            if rx_states.timestamps_s.shape[0] != n_pulses:
                raise ValueError(
                    f"rx_states pulse count {rx_states.timestamps_s.shape[0]} "
                    f"must match platform pulse count {n_pulses}"
                )
            if bounces.pulse_idx.size > 0 and bounces.hit_pos_enu is None:
                raise ValueError(
                    "bounces.hit_pos_enu is required for bistatic synthesis (rx_states provided)"
                )
            rx_pos = np.asarray(rx_states.arp_pos_ecef, dtype=np.float64)
            delay_srp_s = compute_bistatic_delay_s(tx_pos, rx_pos, srp_all)
        else:
            rx_pos = tx_pos
            delay_srp_s = compute_monostatic_delay_s(tx_pos, srp_all)

        # Compute float64 delay deltas relative to SRP for every bounce event.
        n_events = int(bounces.pulse_idx.shape[0])
        data = np.zeros((n_pulses, n_samples), dtype=np.complex128)
        if n_events > 0:
            p_idx = np.asarray(bounces.pulse_idx, dtype=np.int64)
            if int(np.min(p_idx)) < 0 or int(np.max(p_idx)) >= n_pulses:
                raise ValueError("bounces.pulse_idx contains out-of-bounds pulse index")

            if rx_states is not None:
                b_order = np.asarray(bounces.bounce_order, dtype=np.int64)
                if np.any(b_order > 1):
                    raise ValueError(
                        "Bistatic multi-bounce synthesis requires separate tx/rx path "
                        "decomposition; bounce_order > 1 is unsupported with monostatic "
                        "BounceEventTable"
                    )
                assert bounces.hit_pos_enu is not None
                ref_ecef = srp_all[n_pulses // 2]
                lat0, lon0, _alt0 = ecef_to_geodetic(ref_ecef)
                rot_enu = enu_basis(float(lat0), float(lon0))
                hit_ecef = ref_ecef[None, :] + np.asarray(bounces.hit_pos_enu, dtype=np.float64) @ (
                    rot_enu.T
                )
                r_tx = np.linalg.norm(hit_ecef - tx_pos[p_idx], axis=1)
                r_rx = np.linalg.norm(hit_ecef - rx_pos[p_idx], axis=1)
                delay_m = (r_tx + r_rx) / C0_MPS
            else:
                delay_m = np.asarray(bounces.delay_s, dtype=np.float64)

            delta_tau_all = delay_m - delay_srp_s[p_idx]
            amps_all = np.asarray(bounces.jones[:, p_row, p_col], dtype=np.complex128)

            # Group events by pulse via a single argsort + bincount.
            order = np.argsort(p_idx, kind="mergesort")
            p_sorted = p_idx[order]
            tau_sorted = delta_tau_all[order]
            amp_sorted = amps_all[order]
            counts = np.bincount(p_sorted, minlength=n_pulses)
            starts = np.empty(n_pulses + 1, dtype=np.int64)
            starts[0] = 0
            np.cumsum(counts, out=starts[1:])

            n_blocks = (n_samples + _FREQ_BLOCK_SIZE - 1) // _FREQ_BLOCK_SIZE
            block_indices = np.arange(n_blocks, dtype=np.float64)
            fine_indices = np.arange(_FREQ_BLOCK_SIZE, dtype=np.float64)
            rvp_slope = (
                float(wf.bandwidth_hz / wf.pulse_duration_s)
                if (wf.type == "fmcw" and self.include_rvp and n_samples > 1)
                else 0.0
            )

            for p in range(n_pulses):
                s = int(starts[p])
                e = int(starts[p + 1])
                if s == e:
                    continue
                data[p] = _synthesize_pulse_spectrum(
                    amp_sorted[s:e],
                    tau_sorted[s:e],
                    fx0,
                    fx_step,
                    n_samples,
                    block_indices,
                    fine_indices,
                    rvp_slope_hz_per_s=rvp_slope,
                )

            if wf.type == "pmcw":
                code = generate_pmcw_sequence(order=self.pmcw_order)
                code_fft = np.fft.fftshift(np.fft.fft(code, n=n_samples))
                if self.pmcw_compress:
                    data *= ((np.abs(code_fft) ** 2) / float(code.size + 1))[None, :]
                else:
                    data *= (code_fft / math.sqrt(float(code.size + 1)))[None, :]

        ss = np.random.SeedSequence(self.seed)
        rng_phase, rng_therm, rng_slow, rng_rfi = (np.random.default_rng(s) for s in ss.spawn(4))

        use_phase_noise = (
            scenario.rf.phase_noise.enabled
            if self.enable_phase_noise is None
            else self.enable_phase_noise
        )
        if use_phase_noise:
            if n_samples >= 4:
                phi_noise = generate_flicker_phase_noise(
                    n_samples=n_samples,
                    sample_rate_hz=float(wf.sample_rate_hz),
                    dbc_hz_1khz=float(scenario.rf.phase_noise.dbc_hz_1khz),
                    corner_hz=float(scenario.rf.phase_noise.corner_hz),
                    batch_size=n_pulses,
                    seed=rng_phase,
                )
                data *= np.exp(1j * phi_noise)
            n_slow = max(n_pulses * 4, 256)
            phi_slow_full = generate_flicker_phase_noise(
                n_samples=n_slow,
                sample_rate_hz=float(wf.prf_hz),
                dbc_hz_1khz=float(scenario.rf.phase_noise.dbc_hz_1khz),
                corner_hz=float(scenario.rf.phase_noise.corner_hz),
                batch_size=1,
                seed=rng_slow,
            )
            slow_start = (n_slow - n_pulses) // 2
            phi_slow = phi_slow_full[slow_start : slow_start + n_pulses]
            data *= np.exp(1j * phi_slow[:, None])

        p_noise = thermal_noise_power_w(
            bandwidth_hz=bw,
            temp_k=float(scenario.rf.temp_k),
            noise_figure_db=float(scenario.rf.noise_figure_db),
        )
        if wf.tx_power_w is not None:
            r_tx_med = float(np.median(np.linalg.norm(tx_pos - srp_all, axis=1)))
            r_rx_med = float(np.median(np.linalg.norm(rx_pos - srp_all, axis=1)))
            wl = C0_MPS / fc
            k_rre = compute_rre_amplitude_scale(
                float(wf.tx_power_w),
                float(scenario.antenna.gain_db),
                wl,
                r_tx_med,
                r_rx_med,
            )
            p_noise_eff = p_noise / max(k_rre * k_rre, 1e-60)
            nesz_dbsm: float | None = float(10.0 * math.log10(max(p_noise_eff, 1e-60)))
        else:
            p_noise_eff = p_noise
            nesz_dbsm = None

        if self.enable_thermal_noise:
            if wf.tx_power_w is not None:
                sigma = math.sqrt(0.5 * p_noise_eff)
                data = data + sigma * (
                    rng_therm.standard_normal(data.shape)
                    + 1j * rng_therm.standard_normal(data.shape)
                )
            else:
                data = np.asarray(
                    add_thermal_noise(
                        data,
                        bandwidth_hz=bw,
                        temp_k=float(scenario.rf.temp_k),
                        noise_figure_db=float(scenario.rf.noise_figure_db),
                        seed=rng_therm,
                    ),
                    dtype=np.complex128,
                )

        if self.enable_rfi and scenario.rf.rfi_tones:
            rfi_tones = [
                RfiTone(
                    freq_offset_hz=float(t.freq_hz) - fc,
                    inr_db=10.0 * math.log10((10.0 ** (float(t.power_dbw) / 10.0)) / p_noise),
                    bandwidth_hz=float(t.bandwidth_hz),
                )
                for t in scenario.rf.rfi_tones
            ]
            data = np.asarray(
                inject_rfi_tones_fx(
                    data,
                    fx0_hz=fx0,
                    fx_step_hz=fx_step,
                    center_freq_hz=fc,
                    timestamps_s=np.asarray(platform.timestamps_s, dtype=np.float64),
                    tones=rfi_tones,
                    noise_power_w=p_noise_eff,
                    seed=rng_rfi,
                ),
                dtype=np.complex128,
            )

        srp_out: FloatArray = srp_all[0] if np.allclose(srp_all, srp_all[0]) else srp_all
        collect_type: Literal["MONOSTATIC", "BISTATIC"] = (
            "BISTATIC" if rx_states is not None else "MONOSTATIC"
        )
        return ComplexPulseMatrix(
            data=data.astype(np.complex64),
            timestamps_s=np.asarray(platform.timestamps_s, dtype=np.float64),
            srp_ecef=srp_out,
            fx0_hz=fx0,
            fx_step_hz=fx_step,
            arp_pos_ecef=tx_pos,
            arp_vel_ecef=np.asarray(platform.arp_vel_ecef, dtype=np.float64),
            polarization=polarization,
            rx_pos_ecef=rx_pos if rx_states is not None else None,
            rx_vel_ecef=(
                np.asarray(rx_states.arp_vel_ecef, dtype=np.float64)
                if rx_states is not None
                else None
            ),
            collect_type=collect_type,
            mode_type=_MODE_TYPE_MAP[scenario.processing.mode],
            collect_start=scenario.trajectory.epoch,
            nesz_dbsm=nesz_dbsm,
        )
