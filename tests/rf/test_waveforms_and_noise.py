from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import sarkit.wgs84 as wgs84
from sarpy.io.phase_history.converter import open_phase_history
from scipy.signal import welch

from sarsim.cli import main
from sarsim.contracts.protocols import RFEngineBackend
from sarsim.contracts.types import BounceEventTable, PlatformStateTable
from sarsim.io.cphd_bus import read_cphd, validate_cphd, write_cphd
from sarsim.plugins.fers_adapter import (
    FERS_INSTALL_GUIDANCE,
    build_fers_scenario_xml,
    check_fers_available,
    run_fers_subprocess,
)
from sarsim.plugins.fers_adapter import main as fers_main
from sarsim.rf.channel import (
    C0_MPS,
    RFChannelEngine,
    compute_bistatic_delay_s,
    compute_monostatic_delay_s,
    compute_rre_amplitude_scale,
)
from sarsim.rf.noise import (
    K_BOLTZMANN,
    RfiTone,
    add_thermal_noise,
    generate_flicker_phase_noise,
    inject_rfi_tones,
    inject_rfi_tones_fx,
    thermal_noise_power_w,
)
from sarsim.rf.waveforms import (
    fmcw_beat_freq_hz,
    generate_fmcw_beat,
    generate_lfm_chirp,
    generate_pmcw_sequence,
    generate_sfcw_tones,
    lfm_matched_filter,
    pmcw_matched_filter,
    sfcw_reconstruct_range,
)
from sarsim.schema.scenario import ScenarioSpec, load_scenario
from sarsim.trajectory._frames import enu_basis

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "scenarios"


def _load_trihedral_scenario() -> ScenarioSpec:
    return load_scenario(SCENARIO_DIR / "trihedral_spotlight.yaml", check_paths=True)


def _make_simple_platform(
    n_pulses: int = 16,
    *,
    rx_offset_east_m: float = 0.0,
) -> PlatformStateTable:
    srp_llh = np.array([37.0, -122.0, 0.0], dtype=np.float64)
    srp_ecf = np.asarray(wgs84.geodetic_to_cartesian(srp_llh), dtype=np.float64)
    east = np.asarray(wgs84.east(srp_llh), dtype=np.float64)
    north = np.asarray(wgs84.north(srp_llh), dtype=np.float64)
    up = np.asarray(wgs84.up(srp_llh), dtype=np.float64)
    ts = np.arange(n_pulses, dtype=np.float64) / 128.0
    los = 1000.0 * (east + north + up) / math.sqrt(3.0)
    vel = np.broadcast_to(50.0 * ((north - east) / math.sqrt(2.0))[None, :], (n_pulses, 3)).copy()
    dt = (ts - ts[n_pulses // 2])[:, None]
    pos = (srp_ecf + los + rx_offset_east_m * east)[None, :] + dt * vel
    return PlatformStateTable(
        timestamps_s=ts,
        arp_pos_ecef=pos,
        arp_vel_ecef=vel,
        attitude_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n_pulses, 1)),
        aim_point_ecef=srp_ecf,
    )


def test_lfm_chirp_phase_bandwidth_and_compression() -> None:
    bw = 150.0e6
    dur = 10.0e-6
    fs = 200.0e6
    _, chirp = generate_lfm_chirp(bw, dur, fs)

    # Constant unit envelope and continuous instantaneous frequency within [-B/2, +B/2].
    assert np.allclose(np.abs(chirp), 1.0, atol=1e-12)
    phase = np.unwrap(np.angle(chirp))
    inst_freq = np.diff(phase) * fs / (2.0 * math.pi)
    assert np.max(np.abs(inst_freq)) <= 0.5 * bw + 1e-3

    # Exact fractional delay peak accuracy < 0.05 range bins.
    delay_bins = 27.35
    delay_s = delay_bins / fs
    rate = bw / dur
    t_rx = (np.arange(chirp.size + 128, dtype=np.float64) - 0.5 * (chirp.size - 1)) / fs
    t_shift = t_rx - delay_s
    valid = np.abs(t_shift) <= 0.5 * dur
    rx = np.zeros_like(t_rx, dtype=np.complex128)
    rx[valid] = np.exp(1j * math.pi * rate * t_shift[valid] ** 2)

    lags, prof = lfm_matched_filter(rx, chirp, oversample=32)
    peak_lag = float(lags[int(np.argmax(np.abs(prof)))])
    assert abs(peak_lag - delay_bins) < 0.05


def test_fmcw_beat_two_targets_and_rvp() -> None:
    fc = 10.0e9
    bw = 300.0e6
    t_sweep = 100.0e-6
    fs = 20.0e6
    ranges = np.array([100.0, 102.0], dtype=np.float64)

    _, beat_no_rvp = generate_fmcw_beat(
        fc, bw, t_sweep, fs, ranges_m=ranges, include_rvp=False
    )
    _, beat_rvp = generate_fmcw_beat(
        fc, bw, t_sweep, fs, ranges_m=ranges, include_rvp=True
    )
    assert not np.allclose(beat_no_rvp, beat_rvp)

    n_fft = beat_rvp.size * 16
    spec = np.abs(np.fft.fftshift(np.fft.fft(beat_rvp * np.hanning(beat_rvp.size), n=n_fft)))
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs))
    # Beat frequencies are negative under CPHD SGN=-1 convention; take magnitude via -freqs.
    pos_mask = -freqs > 0.0
    f_pos = -freqs[pos_mask]
    mag = spec[pos_mask]
    order = np.argsort(f_pos)
    f_pos = f_pos[order]
    mag = mag[order]

    f_exp = fmcw_beat_freq_hz(ranges, bw, t_sweep)
    assert isinstance(f_exp, np.ndarray)
    df_exp = float(f_exp[1] - f_exp[0])
    # Measure peaks within local search windows around each expected beat frequency.
    f0_meas = float(f_pos[np.abs(f_pos - f_exp[0]) < 0.4 * df_exp][
        int(np.argmax(mag[np.abs(f_pos - f_exp[0]) < 0.4 * df_exp]))
    ])
    f1_meas = float(f_pos[np.abs(f_pos - f_exp[1]) < 0.4 * df_exp][
        int(np.argmax(mag[np.abs(f_pos - f_exp[1]) < 0.4 * df_exp]))
    ])
    assert abs((f1_meas - f0_meas) - df_exp) / df_exp < 0.01


def test_sfcw_unambiguous_range_reconstruction() -> None:
    target_range_m = 37.42
    freqs, tones = generate_sfcw_tones(
        center_freq_hz=10.0e9,
        bandwidth_hz=300.0e6,
        num_tones=256,
        ranges_m=np.array([target_range_m], dtype=np.float64),
    )
    ranges_m, profile = sfcw_reconstruct_range(freqs, tones, oversample=16)
    peak_range_m = float(ranges_m[int(np.argmax(np.abs(profile)))])
    assert abs(peak_range_m - target_range_m) < 0.05


def test_pmcw_m_sequence_properties_and_sidelobes() -> None:
    code = generate_pmcw_sequence(order=10, seed=1)
    assert code.shape == (1023,)
    assert np.allclose(np.abs(code), 1.0)
    assert abs(float(np.sum(code.real)) - (-1.0)) < 1e-12

    # Periodic autocorrelation sidelobes are all exactly -1 / 1023 (-60.2 dB).
    _, per = pmcw_matched_filter(code, code, periodic=True)
    assert abs(abs(per[0]) - 1.0) < 1e-12
    assert np.max(np.abs(per[1:])) < (1.0 / 1023.0) + 1e-12

    # Aperiodic linear matched filter mainlobe-to-sidelobe ratio > 15 dB.
    lags, lin = pmcw_matched_filter(code, code, periodic=False)
    mag = np.abs(lin)
    peak_idx = int(np.argmax(mag))
    assert int(lags[peak_idx]) == 0
    sidelobes = np.delete(mag, peak_idx)
    pslr_db = 20.0 * math.log10(float(mag[peak_idx]) / float(np.max(sidelobes)))
    assert pslr_db > 15.0


def test_flicker_phase_noise_psd_slope() -> None:
    fs = 1.0e5
    n_samples = 16384
    phi = generate_flicker_phase_noise(
        n_samples=n_samples,
        sample_rate_hz=fs,
        dbc_hz_1khz=-90.0,
        corner_hz=1.0e9,
        batch_size=64,
        seed=7,
    )
    assert phi.shape == (64, n_samples)
    f_psd, pxx = welch(phi, fs=fs, nperseg=4096, axis=-1)
    pxx_mean = np.mean(pxx, axis=0)
    band = (f_psd >= 200.0) & (f_psd <= 20_000.0)
    slope, _ = np.polyfit(np.log10(f_psd[band]), 10.0 * np.log10(pxx_mean[band]), 1)
    assert -13.0 <= float(slope) <= -7.0, f"Unexpected 1/f slope: {slope:.2f} dB/dec"


def test_thermal_noise_power_and_rfi_inr() -> None:
    bw = 100.0e6
    temp_k = 290.0
    nf_db = 5.0
    expected_w = K_BOLTZMANN * temp_k * bw * (10.0 ** (nf_db / 10.0))
    assert math.isclose(thermal_noise_power_w(bw, temp_k, nf_db), expected_w, rel_tol=1e-12)

    empty = np.zeros((256, 1024), dtype=np.complex128)
    noisy = add_thermal_noise(empty, bandwidth_hz=bw, temp_k=temp_k, noise_figure_db=nf_db, seed=11)
    meas_w = float(np.mean(np.abs(noisy) ** 2))
    err_db = abs(10.0 * math.log10(meas_w / expected_w))
    assert err_db < 0.5

    # CW RFI at +20 MHz offset (exact DFT bin center for fs=200 MHz, N=1000).
    fs = 200.0e6
    n = 1000
    f_off = 20.0e6
    req_inr_db = 15.0
    sig_n = add_thermal_noise(
        np.zeros(n, dtype=np.complex128),
        bandwidth_hz=bw,
        temp_k=temp_k,
        noise_figure_db=nf_db,
        seed=3,
    )
    rfi_only = inject_rfi_tones(
        np.zeros(n, dtype=np.complex128),
        sample_rate_hz=fs,
        tones=[RfiTone(freq_offset_hz=f_off, inr_db=req_inr_db)],
        noise_power_w=expected_w,
    )
    meas_inr_time_db = 10.0 * math.log10(float(np.mean(np.abs(rfi_only) ** 2)) / expected_w)
    assert abs(meas_inr_time_db - req_inr_db) < 1e-9

    # Also verify FFT peak exceeds noise floor by requested INR + coherent gain 10*log10(N).
    combo = sig_n + rfi_only
    psd = (np.abs(np.fft.fftshift(np.fft.fft(combo))) ** 2) / float(n)
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs))
    peak_idx = int(np.argmax(psd))
    assert abs(float(freqs[peak_idx]) - f_off) < 1.0
    floor_w = float(np.mean(np.delete(psd, peak_idx)))
    fft_gain_db = 10.0 * math.log10(float(n))
    meas_inr_fft_db = 10.0 * math.log10(float(psd[peak_idx]) / floor_w) - fft_gain_db
    assert abs(meas_inr_fft_db - req_inr_db) < 1.0

    # Wideband chirp RFI power matches requested INR exactly.
    wb = inject_rfi_tones(
        np.zeros(n, dtype=np.complex128),
        sample_rate_hz=fs,
        tones=[RfiTone(freq_offset_hz=-10.0e6, inr_db=12.0, bandwidth_hz=40.0e6)],
        noise_power_w=expected_w,
    )
    assert abs(10.0 * math.log10(float(np.mean(np.abs(wb) ** 2)) / expected_w) - 12.0) < 1e-9


def test_bistatic_delay_and_cphd_sign_convention() -> None:
    spec = _load_trihedral_scenario()
    tx_plat = _make_simple_platform(n_pulses=8, rx_offset_east_m=0.0)
    rx_plat = _make_simple_platform(n_pulses=8, rx_offset_east_m=500.0)
    srp = tx_plat.aim_point_ecef
    ref_llh = np.array([37.0, -122.0, 0.0], dtype=np.float64)
    rot_enu = enu_basis(float(ref_llh[0]), float(ref_llh[1]))
    tgt_enu = np.array([12.0, -7.5, 3.0], dtype=np.float64)
    tgt_ecef = srp + tgt_enu @ rot_enu.T

    d_mono = compute_monostatic_delay_s(tx_plat.arp_pos_ecef, tgt_ecef)
    d_bi = compute_bistatic_delay_s(tx_plat.arp_pos_ecef, rx_plat.arp_pos_ecef, tgt_ecef)
    d_bi_ref = (
        np.linalg.norm(tgt_ecef - tx_plat.arp_pos_ecef, axis=1)
        + np.linalg.norm(tgt_ecef - rx_plat.arp_pos_ecef, axis=1)
    ) / C0_MPS
    assert float(np.max(np.abs(d_bi - d_bi_ref))) < 1e-11
    assert np.all(np.abs(d_bi - d_mono) > 1e-8)

    # Synthesize bistatic response noiselessly and verify exact delay delta from phase slope.
    n_p = 8
    jones = np.zeros((n_p, 2, 2), dtype=np.complex128)
    jones[:, 0, 0] = 1.0
    bounces = BounceEventTable(
        pulse_idx=np.arange(n_p, dtype=np.int64),
        bounce_order=np.ones(n_p, dtype=np.int64),
        delay_s=d_mono,
        slant_range_m=0.5 * C0_MPS * d_mono,
        jones=jones,
        material_id=np.full(n_p, "pec"),
        hit_pos_enu=np.broadcast_to(tgt_enu[None, :], (n_p, 3)).copy(),
    )
    engine = RFChannelEngine(
        num_samples=512,
        enable_thermal_noise=False,
        enable_phase_noise=False,
        enable_rfi=False,
    )
    assert isinstance(engine, RFEngineBackend)

    pulses_bi = engine.synthesize(spec, tx_plat, bounces, rx_states=rx_plat)
    d_srp_bi = compute_bistatic_delay_s(tx_plat.arp_pos_ecef, rx_plat.arp_pos_ecef, srp)
    expected_dtau = d_bi - d_srp_bi
    assert isinstance(pulses_bi.fx_step_hz, float)
    for p in range(n_p):
        phase = np.unwrap(np.angle(pulses_bi.data[p].astype(np.complex128)))
        dphi_df = float(np.polyfit(np.arange(512) * pulses_bi.fx_step_hz, phase, 1)[0])
        # CPHD SGN = -1: d(angle)/df = -2 * pi * (delay_m - delay_srp).
        meas_dtau = -dphi_df / (2.0 * math.pi)
        assert abs(meas_dtau - float(expected_dtau[p])) < 1e-11


def test_cphd_roundtrip_and_sarpy_parity(tmp_path: Path) -> None:
    spec = _load_trihedral_scenario()
    plat = _make_simple_platform(n_pulses=16)
    r_srp = np.linalg.norm(plat.arp_pos_ecef - plat.aim_point_ecef[None, :], axis=1)
    dr = 10.0
    jones = np.zeros((16, 2, 2), dtype=np.complex128)
    jones[:, 0, 0] = 1.0
    bounces = BounceEventTable(
        pulse_idx=np.arange(16, dtype=np.int64),
        bounce_order=np.ones(16, dtype=np.int64),
        delay_s=(2.0 / C0_MPS) * (r_srp + dr),
        slant_range_m=r_srp + dr,
        jones=jones,
        material_id=np.full(16, "pec"),
    )
    engine = RFChannelEngine(
        num_samples=256,
        enable_thermal_noise=False,
        enable_phase_noise=False,
        enable_rfi=False,
    )
    pulses = engine.synthesize(spec, plat, bounces, polarization="HH")
    cphd_path = tmp_path / "synth.cphd"
    write_cphd(cphd_path, pulses, collection_id="PR04_TEST")
    assert validate_cphd(cphd_path) == []

    rt, _ = read_cphd(cphd_path)
    assert np.max(np.abs(rt.data - pulses.data)) == 0.0
    assert isinstance(rt.fx_step_hz, float)

    # Single-target IFFT peak lands at exact slant-range offset +10.0 m.
    n_os = 4096
    prof = np.abs(np.fft.ifft(rt.data[0].astype(np.complex128), n=n_os))
    r_axis = np.arange(n_os, dtype=np.float64) * (C0_MPS / (2.0 * n_os * rt.fx_step_hz))
    peak_r = float(r_axis[int(np.argmax(prof))])
    assert abs(peak_r - dr) < 0.05

    reader = open_phase_history(str(cphd_path))
    try:
        sp_sig = np.asarray(reader.read_chip(), dtype=np.complex64)
        assert np.max(np.abs(sp_sig - pulses.data)) == 0.0
    finally:
        reader.close()


def test_rf_engine_waveform_modes_and_cli_benchmark(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _load_trihedral_scenario()
    plat = _make_simple_platform(n_pulses=4)
    r_srp = np.linalg.norm(plat.arp_pos_ecef - plat.aim_point_ecef[None, :], axis=1)
    jones = np.zeros((4, 2, 2), dtype=np.complex128)
    jones[:, 0, 0] = 1.0
    bounces = BounceEventTable(
        pulse_idx=np.arange(4, dtype=np.int64),
        bounce_order=np.ones(4, dtype=np.int64),
        delay_s=(2.0 / C0_MPS) * (r_srp + 5.0),
        slant_range_m=r_srp + 5.0,
        jones=jones,
        material_id=np.full(4, "pec"),
    )
    for wf_type in ("lfm", "fmcw", "sfcw", "pmcw"):
        wf = base.waveform.model_copy(update={"type": wf_type})
        sc = base.model_copy(update={"waveform": wf})
        eng = RFChannelEngine(
            num_samples=128 if wf_type != "pmcw" else 1023,
            enable_thermal_noise=False,
            enable_phase_noise=False,
            enable_rfi=False,
            include_rvp=(wf_type == "fmcw"),
        )
        pm = eng.synthesize(sc, plat, bounces)
        assert pm.data.dtype == np.complex64
        assert np.all(np.isfinite(pm.data))
        assert float(np.max(np.abs(pm.data))) > 0.0

    # CLI synthesize-cphd --benchmark smoke test (small shape for unit test speed).
    out_cphd = tmp_path / "bench.cphd"
    rc = main(
        [
            "synthesize-cphd",
            "--scenario",
            str(SCENARIO_DIR / "trihedral_spotlight.yaml"),
            "--out",
            str(out_cphd),
            "--pulses",
            "32",
            "--samples",
            "64",
            "--benchmark",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["shape"] == [32, 64]
    assert summary["phase_noise_enabled"] is True
    assert validate_cphd(out_cphd) == []


def test_fers_adapter_missing_binary_guidance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _load_trihedral_scenario()
    xml_text = build_fers_scenario_xml(spec)
    assert "<simulation" in xml_text and "hdf5=\"true\"" in xml_text

    ok, msg = check_fers_available("sarsim_nonexistent_fers_bin")
    assert ok is False
    assert "stpaine/FERS" in msg
    assert msg == FERS_INSTALL_GUIDANCE

    with pytest.raises(FileNotFoundError, match="stpaine/FERS"):
        run_fers_subprocess(spec, tmp_path / "fers_out", binary="sarsim_nonexistent_fers_bin")

    rc = fers_main(
        [
            "--scenario",
            str(SCENARIO_DIR / "trihedral_spotlight.yaml"),
            "--out",
            str(tmp_path / "fers_out"),
            "--binary",
            "sarsim_nonexistent_fers_bin",
        ]
    )
    assert rc != 0
    err = capsys.readouterr().err
    assert "stpaine/FERS" in err


def test_lfm_matched_filter_zero_phase_odd_nlin_even_oversample() -> None:
    bw = 100.0e6
    dur = 1.28e-6
    fs = 100.0e6
    _, chirp = generate_lfm_chirp(bw, dur, fs)
    assert (chirp.size + chirp.size - 1) % 2 == 1

    lags, prof = lfm_matched_filter(chirp, chirp, oversample=4)
    zero_idx = int(np.argmin(np.abs(lags)))
    assert lags[zero_idx] == 0.0
    assert abs(prof[zero_idx] - 1.0) < 1e-10
    assert abs(float(np.angle(prof[zero_idx]))) < 1e-10
    for offset in (1, 2, 3, 4, 7, 13):
        lhs = prof[zero_idx - offset]
        rhs = prof[zero_idx + offset]
        assert abs(lhs - np.conj(rhs)) < 1e-10


def test_inject_rfi_tones_fx_exact_bin_and_parseval() -> None:
    n_pulses = 16
    n_samples = 256
    fx0_hz = 9.5e9
    fx_step_hz = 1.0e6
    fc_hz = fx0_hz + 128.0 * fx_step_hz
    ts = np.arange(n_pulses, dtype=np.float64) / 1000.0
    noise_w = 1.0e-12
    inr_db = 20.0
    bin_target = 100
    f_tone = fx0_hz + bin_target * fx_step_hz
    tone = RfiTone(freq_offset_hz=f_tone - fc_hz, inr_db=inr_db, phase_rad=0.37)

    out = inject_rfi_tones_fx(
        np.zeros((n_pulses, n_samples), dtype=np.complex128),
        fx0_hz=fx0_hz,
        fx_step_hz=fx_step_hz,
        center_freq_hz=fc_hz,
        timestamps_s=ts,
        tones=[tone],
        noise_power_w=noise_w,
        seed=5,
    )
    mag = np.abs(out)
    assert np.all(mag[:, bin_target] > 0.0)
    assert float(np.max(np.delete(mag, bin_target, axis=1))) == 0.0

    p_expected = noise_w * (10.0 ** (inr_db / 10.0))
    p_meas = float(np.mean(np.abs(out) ** 2))
    assert math.isclose(p_meas, p_expected, rel_tol=1e-12)

    expected_wave = math.sqrt(p_expected * n_samples) * np.exp(
        1j * (2.0 * math.pi * f_tone * ts + tone.phase_rad)
    )
    assert np.allclose(out[:, bin_target], expected_wave, rtol=1e-12, atol=1e-18)

    range_prof = np.abs(np.fft.ifft(out[0], n=n_samples))
    assert np.allclose(range_prof, range_prof[0], rtol=1e-12)

    nb_tone = RfiTone(freq_offset_hz=0.0, inr_db=10.0, bandwidth_hz=20.0 * fx_step_hz)
    nb_out = inject_rfi_tones_fx(
        np.zeros((128, n_samples), dtype=np.complex128),
        fx0_hz=fx0_hz,
        fx_step_hz=fx_step_hz,
        center_freq_hz=fc_hz,
        timestamps_s=np.arange(128, dtype=np.float64) / 1000.0,
        tones=[nb_tone],
        noise_power_w=noise_w,
        seed=19,
    )
    nb_power = float(np.mean(np.abs(nb_out) ** 2))
    nb_expected = noise_w * (10.0 ** (10.0 / 10.0))
    assert abs(10.0 * math.log10(nb_power / nb_expected)) < 0.5


def test_pmcw_fx_compression_focuses_single_peak() -> None:
    base = _load_trihedral_scenario()
    wf = base.waveform.model_copy(update={"type": "pmcw"})
    sc = base.model_copy(update={"waveform": wf})
    plat = _make_simple_platform(n_pulses=4)
    r_srp = np.linalg.norm(plat.arp_pos_ecef - plat.aim_point_ecef[None, :], axis=1)
    dr = 10.0
    jones = np.zeros((4, 2, 2), dtype=np.complex128)
    jones[:, 0, 0] = 1.0
    bounces = BounceEventTable(
        pulse_idx=np.arange(4, dtype=np.int64),
        bounce_order=np.ones(4, dtype=np.int64),
        delay_s=(2.0 / C0_MPS) * (r_srp + dr),
        slant_range_m=r_srp + dr,
        jones=jones,
        material_id=np.full(4, "pec"),
    )

    eng_comp = RFChannelEngine(
        num_samples=1023,
        enable_thermal_noise=False,
        enable_phase_noise=False,
        enable_rfi=False,
        pmcw_compress=True,
    )
    eng_raw = RFChannelEngine(
        num_samples=1023,
        enable_thermal_noise=False,
        enable_phase_noise=False,
        enable_rfi=False,
        pmcw_compress=False,
    )
    pm_comp = eng_comp.synthesize(sc, plat, bounces)
    pm_raw = eng_raw.synthesize(sc, plat, bounces)
    assert not np.allclose(pm_comp.data, pm_raw.data)
    assert isinstance(pm_comp.fx_step_hz, float)

    n_os = 4096
    prof = np.abs(np.fft.ifft(pm_comp.data[0].astype(np.complex128), n=n_os))
    r_axis = np.arange(n_os, dtype=np.float64) * (C0_MPS / (2.0 * n_os * pm_comp.fx_step_hz))
    peak_idx = int(np.argmax(prof))
    assert abs(float(r_axis[peak_idx]) - dr) < 0.1
    far_mask = np.abs(r_axis - dr) > 5.0
    pslr_db = 20.0 * math.log10(float(prof[peak_idx]) / float(np.max(prof[far_mask])))
    assert pslr_db > 12.0


def test_bistatic_multibounce_guard_raises() -> None:
    spec = _load_trihedral_scenario()
    tx_plat = _make_simple_platform(n_pulses=4, rx_offset_east_m=0.0)
    rx_plat = _make_simple_platform(n_pulses=4, rx_offset_east_m=400.0)
    jones = np.zeros((4, 2, 2), dtype=np.complex128)
    jones[:, 0, 0] = 1.0
    bounces = BounceEventTable(
        pulse_idx=np.arange(4, dtype=np.int64),
        bounce_order=np.array([1, 2, 1, 1], dtype=np.int64),
        delay_s=np.full(4, 1e-5, dtype=np.float64),
        slant_range_m=np.full(4, 1500.0, dtype=np.float64),
        jones=jones,
        material_id=np.full(4, "pec"),
        hit_pos_enu=np.zeros((4, 3), dtype=np.float64),
    )
    eng = RFChannelEngine(
        num_samples=64,
        enable_thermal_noise=False,
        enable_phase_noise=False,
        enable_rfi=False,
    )
    with pytest.raises(ValueError, match="bounce_order > 1"):
        eng.synthesize(spec, tx_plat, bounces, rx_states=rx_plat)


def test_rre_calibrated_noise_scaling() -> None:
    base = _load_trihedral_scenario()
    tx_power_w = 1000.0
    wf = base.waveform.model_copy(update={"tx_power_w": tx_power_w})
    sc = base.model_copy(update={"waveform": wf})
    plat = _make_simple_platform(n_pulses=64)
    empty = BounceEventTable(
        pulse_idx=np.zeros(0, dtype=np.int64),
        bounce_order=np.zeros(0, dtype=np.int64),
        delay_s=np.zeros(0, dtype=np.float64),
        slant_range_m=np.zeros(0, dtype=np.float64),
        jones=np.zeros((0, 2, 2), dtype=np.complex128),
        material_id=np.zeros(0, dtype=np.str_),
    )
    eng = RFChannelEngine(
        num_samples=512,
        seed=17,
        enable_thermal_noise=True,
        enable_phase_noise=False,
        enable_rfi=False,
    )
    pm = eng.synthesize(sc, plat, empty)

    p_noise = thermal_noise_power_w(
        bandwidth_hz=float(wf.bandwidth_hz),
        temp_k=float(sc.rf.temp_k),
        noise_figure_db=float(sc.rf.noise_figure_db),
    )
    r_med = float(
        np.median(np.linalg.norm(plat.arp_pos_ecef - plat.aim_point_ecef[None, :], axis=1))
    )
    k_rre = compute_rre_amplitude_scale(
        tx_power_w,
        float(sc.antenna.gain_db),
        C0_MPS / float(wf.center_freq_hz),
        r_med,
        r_med,
    )
    p_eff_exp = p_noise / (k_rre * k_rre)
    nesz_exp = 10.0 * math.log10(p_eff_exp)
    assert pm.nesz_dbsm is not None
    assert math.isclose(pm.nesz_dbsm, nesz_exp, abs_tol=1e-9)

    p_meas = float(np.mean(np.abs(pm.data.astype(np.complex128)) ** 2))
    assert abs(10.0 * math.log10(p_meas / p_eff_exp)) < 0.5


def test_fmcw_rf_engine_rvp_uses_physical_chirp_slope() -> None:
    base = _load_trihedral_scenario()
    bw = 150.0e6
    dur = 20.0e-6
    wf = base.waveform.model_copy(
        update={
            "type": "fmcw",
            "bandwidth_hz": bw,
            "pulse_duration_s": dur,
            "sample_rate_hz": 200.0e6,
        }
    )
    sc = base.model_copy(update={"waveform": wf})
    plat = _make_simple_platform(n_pulses=1)
    r_srp = float(np.linalg.norm(plat.arp_pos_ecef[0] - plat.aim_point_ecef))
    dtau = 2.0 * 10.0 / C0_MPS
    jones = np.zeros((1, 2, 2), dtype=np.complex128)
    jones[0, 0, 0] = 1.0
    bounces = BounceEventTable(
        pulse_idx=np.array([0], dtype=np.int64),
        bounce_order=np.array([1], dtype=np.int64),
        delay_s=np.array([(2.0 / C0_MPS) * r_srp + dtau], dtype=np.float64),
        slant_range_m=np.array([r_srp + 10.0], dtype=np.float64),
        jones=jones,
        material_id=np.array(["pec"]),
    )
    pm_no = RFChannelEngine(
        num_samples=64,
        enable_thermal_noise=False,
        enable_phase_noise=False,
        enable_rfi=False,
        include_rvp=False,
    ).synthesize(sc, plat, bounces)
    pm_rvp = RFChannelEngine(
        num_samples=64,
        enable_thermal_noise=False,
        enable_phase_noise=False,
        enable_rfi=False,
        include_rvp=True,
    ).synthesize(sc, plat, bounces)
    expected_rvp_phase = math.pi * (bw / dur) * dtau * dtau
    measured_delta = float(np.angle(pm_rvp.data[0, 0] / pm_no.data[0, 0]))
    assert math.isclose(measured_delta, expected_rvp_phase, abs_tol=1e-4)
