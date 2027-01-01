import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ScenarioForm } from "../ScenarioForm";
import { SicdViewer } from "../SicdViewer";
import type {
  BounceLayersResponse,
  RunStatusResponse,
  ScenarioPreset,
  ValidationState,
} from "../../types";

const MOCK_PRESET: ScenarioPreset = {
  id: "trihedral_spotlight",
  name: "Trihedral Spotlight",
  filename: "trihedral_spotlight.yaml",
  trajectory_type: "airborne_spline",
  mode: "spotlight",
  algorithm: "bp",
  center_freq_ghz: 10,
  bandwidth_mhz: 300,
  prf_hz: 128,
  pulse_count: 256,
  grid_size: [256, 256],
  pixel_spacing_m: [0.1, 0.1],
  primary_asset: "trihedral_1m.obj",
  squint_deg: 0,
  slant_range_m: 4000,
  trajectory_preview: {
    points_enu: [
      [-1, 4, 2],
      [0, 4, 2],
      [1, 4, 2],
    ],
    look_vectors_enu: [{ from: [0, 4, 2], to: [0, 0, 0] }],
    squint_deg: 0,
    slant_range_m: 4000,
  },
  spec: {
    name: "trihedral_spotlight",
    trajectory: { type: "airborne_spline", prf_hz: 128 },
    waveform: {
      type: "lfm",
      center_freq_hz: 10e9,
      bandwidth_hz: 300e6,
      pulse_duration_s: 1e-6,
      prf_hz: 128,
      sample_rate_hz: 400e6,
    },
    antenna: {},
    rf: {},
    scene: {
      assets: [{ path: "trihedral_1m.obj", material_id: "pec" }],
    },
    processing: {
      mode: "spotlight",
      algorithm: "bp",
      grid_size: [256, 256],
      pixel_spacing_m: [0.1, 0.1],
    },
  },
};

function renderScenarioForm(validation: ValidationState, onValidate = vi.fn()) {
  return render(
    <ScenarioForm
      presets={[MOCK_PRESET]}
      selectedPresetId={MOCK_PRESET.id}
      onSelectPreset={vi.fn()}
      freqGhz="10"
      onChangeFreqGhz={vi.fn()}
      bandwidthMhz="300"
      onChangeBandwidthMhz={vi.fn()}
      squintDeg="0"
      onChangeSquintDeg={vi.fn()}
      prfHz="128"
      onChangePrfHz={vi.fn()}
      algorithm="bp"
      onChangeAlgorithm={vi.fn()}
      validation={validation}
      onValidate={onValidate}
      onRun={vi.fn()}
      runStatus={null}
      visitedStages={[]}
      isStartingRun={false}
      presetMeta={MOCK_PRESET}
    />,
  );
}

const COMPLETED_RUN: RunStatusResponse = {
  run_id: "run-001",
  state: "done",
  elapsed_s: 1.25,
  stage_timings_s: { trace: 0.4, rf_cphd: 0.25, imaging_sicd: 0.55, total: 1.25 },
  bounce_counts: { "1": 120, "2": 80, "3": 45 },
  error: null,
  has_sicd_preview: true,
  has_bounce_layers: true,
  metrics: {
    scenario: "trihedral_spotlight",
    polarization: "HH",
    trace: {
      variant: "cuda_ad_mono_polarized",
      backend_used: "drjit_cuda_bvh",
      event_count: 245,
      bounce_counts: { "1": 120, "2": 80, "3": 45 },
    },
    cphd: { shape: [256, 256], errors: [] },
    imaging: {
      algorithm: "bp",
      mode: "spotlight",
      sicd_mode_type: "SPOTLIGHT",
      backend: "cuda",
      sicd_shape: [256, 256],
      row_ss_m: 0.1,
      col_ss_m: 0.1,
      coherent_gain: 100,
    },
    ipr: {
      peak_row: 128,
      peak_col: 128,
      peak_amp: 1000,
      peak_error_m: 0.023,
      range_res_m: 0.6234,
      cross_range_res_m: 0.5812,
      pslr_range_db: -13.244,
      pslr_az_db: -13.512,
      pslr_db: -13.244,
      islr_range_db: -10.12,
      islr_az_db: -10.45,
      islr_2d_db: -7.89,
      rcs_meas_dbsm: 36.001,
      rcs_expected_dbsm: 36.68,
      rcs_error_db: -0.679,
    },
    timing_s: { trace: 0.4, rf_cphd: 0.25, imaging_sicd: 0.55, total: 1.25 },
  },
};

const MOCK_BOUNCE_LAYERS: BounceLayersResponse = {
  polarization: "HH",
  num_pulses: 64,
  global_peak_dbsm: 36.0,
  range_axis_m: [-0.5, 0.0, 0.5],
  layers: {
    "1": {
      order: 1,
      event_count: 120,
      peak_power_lin: 17.14,
      peak_power_dbsm: 12.34,
      peak_range_m: -0.5,
      power_lin: [17.14, 1.0, 0.5],
      power_dbsm: [12.34, 0.0, -3.01],
    },
    "2": {
      order: 2,
      event_count: 80,
      peak_power_lin: 285.76,
      peak_power_dbsm: 24.56,
      peak_range_m: 0.0,
      power_lin: [10.0, 285.76, 5.0],
      power_dbsm: [10.0, 24.56, 6.99],
    },
    "3": {
      order: 3,
      event_count: 45,
      peak_power_lin: 3981.07,
      peak_power_dbsm: 36.0,
      peak_range_m: 0.5,
      power_lin: [20.0, 100.0, 3981.07],
      power_dbsm: [13.01, 20.0, 36.0],
    },
  },
};

describe("ScenarioForm", () => {
  it("renders controls and triggers onValidate callback", () => {
    const onValidate = vi.fn();
    renderScenarioForm({ kind: "idle" }, onValidate);

    expect(screen.getByTestId("preset-select")).toHaveValue("trihedral_spotlight");
    expect(screen.getByTestId("input-freq")).toHaveValue(10);
    expect(screen.getByTestId("input-bw")).toHaveValue(300);
    expect(screen.getByTestId("input-squint")).toHaveValue(0);
    expect(screen.getByTestId("input-prf")).toHaveValue(128);
    expect(screen.getByTestId("algo-bp")).toBeInTheDocument();
    expect(screen.getByTestId("algo-factorized_bp")).toBeInTheDocument();
    expect(screen.getByTestId("algo-pfa")).toBeInTheDocument();
    expect(screen.getByTestId("run-btn")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("validate-btn"));
    expect(onValidate).toHaveBeenCalledTimes(1);
  });

  it("displays green validated banner when schema validation passes", () => {
    renderScenarioForm({
      kind: "valid",
      scenario: {
        name: "trihedral_spotlight",
        waveform: MOCK_PRESET.spec.waveform,
        processing: MOCK_PRESET.spec.processing,
      },
    });

    const banner = screen.getByTestId("validation-valid");
    expect(banner).toHaveClass("banner-valid");
    expect(banner).toHaveTextContent("VALIDATED · SCHEMA OK");
    expect(banner).toHaveTextContent("200");
  });

  it("displays inline red error naming waveform.prf_hz on invalid PRF", () => {
    renderScenarioForm({
      kind: "invalid",
      errors: [{ field: "waveform.prf_hz", message: "Input should be greater than 0" }],
    });

    const invalidBanner = screen.getByTestId("validation-invalid");
    expect(invalidBanner).toHaveClass("banner-invalid");
    expect(invalidBanner).toHaveTextContent("422");

    expect(screen.getByTestId("input-prf")).toHaveClass("input-error");
    const prfError = screen.getByTestId("error-prf");
    expect(prfError).toHaveClass("field-error-text");
    expect(prfError).toHaveTextContent("waveform.prf_hz");
    expect(prfError).toHaveTextContent("Input should be greater than 0");
  });
});

describe("SicdViewer", () => {
  it("renders placeholder before simulation run", () => {
    render(<SicdViewer runId={null} runStatus={null} bounceLayers={null} />);

    expect(screen.getByText("AWAITING SIMULATION RUN")).toBeInTheDocument();
    expect(screen.queryByTestId("sicd-preview-img")).not.toBeInTheDocument();
    expect(screen.getByTestId("bounce-peak-readout")).toHaveTextContent("NO ACTIVE LAYER");
    expect(screen.getByTestId("metric-range-res")).toHaveTextContent("—");
    expect(screen.getByTestId("metric-pslr")).toHaveTextContent("—");
    expect(screen.getByTestId("metric-rcs")).toHaveTextContent("—");
  });

  it("renders formatted IPR metrics to 2 decimal places", () => {
    render(
      <SicdViewer
        runId="run-001"
        runStatus={COMPLETED_RUN}
        bounceLayers={MOCK_BOUNCE_LAYERS}
      />,
    );

    expect(screen.getByTestId("sicd-preview-img")).toBeInTheDocument();
    expect(screen.getByTestId("metric-range-res")).toHaveTextContent("0.62");
    expect(screen.getByTestId("metric-pslr")).toHaveTextContent("-13.24");
    expect(screen.getByTestId("metric-rcs")).toHaveTextContent("36.00");
  });

  it("toggles bounce orders and updates displayed PEAK O* readout", () => {
    render(
      <SicdViewer
        runId="run-001"
        runStatus={COMPLETED_RUN}
        bounceLayers={MOCK_BOUNCE_LAYERS}
      />,
    );

    const readout = screen.getByTestId("bounce-peak-readout");
    const toggle1 = screen.getByTestId("bounce-toggle-1");
    const toggle2 = screen.getByTestId("bounce-toggle-2");
    const toggle3 = screen.getByTestId("bounce-toggle-3");

    expect(toggle1).toHaveTextContent("Order 1");
    expect(toggle2).toHaveTextContent("Order 2");
    expect(toggle3).toHaveTextContent("Order 3");
    expect(readout).toHaveTextContent("PEAK O3: 36.00 dBsm @ 0.50 m");

    fireEvent.click(toggle3);
    expect(toggle3).toHaveAttribute("aria-pressed", "false");
    expect(readout).toHaveTextContent("PEAK O2: 24.56 dBsm @ 0.00 m");

    fireEvent.click(toggle2);
    expect(toggle2).toHaveAttribute("aria-pressed", "false");
    expect(readout).toHaveTextContent("PEAK O1: 12.34 dBsm @ -0.50 m");

    fireEvent.click(toggle1);
    expect(toggle1).toHaveAttribute("aria-pressed", "false");
    expect(readout).toHaveTextContent("NO ACTIVE LAYER");

    fireEvent.click(toggle2);
    expect(toggle2).toHaveAttribute("aria-pressed", "true");
    expect(readout).toHaveTextContent("PEAK O2: 24.56 dBsm @ 0.00 m");
  });
});
