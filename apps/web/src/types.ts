export type ImagingAlgorithm = "bp" | "factorized_bp" | "pfa";
export type RunStage = "queued" | "trace" | "rf" | "imaging" | "done" | "error";
export type BounceOrder = 1 | 2 | 3;

export interface LookVectorPreview {
  from: [number, number, number];
  to: [number, number, number];
}

export interface TrajectoryPreview {
  points_enu: [number, number, number][];
  look_vectors_enu: LookVectorPreview[];
  squint_deg: number;
  slant_range_m: number;
}

export interface ScenarioSpecJson {
  name: string;
  trajectory: Record<string, unknown>;
  waveform: {
    type: string;
    center_freq_hz: number;
    bandwidth_hz: number;
    pulse_duration_s: number;
    prf_hz: number;
    sample_rate_hz: number;
  };
  antenna: Record<string, unknown>;
  rf: Record<string, unknown>;
  scene: {
    assets: { path: string; material_id: string; transform?: Record<string, unknown> }[];
    dem_path?: string | null;
    materials?: Record<string, unknown>;
  };
  processing: {
    mode: string;
    algorithm: ImagingAlgorithm;
    grid_size: [number, number];
    pixel_spacing_m: [number, number];
  };
}

export interface ScenarioPreset {
  id: string;
  name: string;
  filename: string;
  trajectory_type: string;
  mode: string;
  algorithm: ImagingAlgorithm;
  center_freq_ghz: number;
  bandwidth_mhz: number;
  prf_hz: number;
  pulse_count: number;
  grid_size: [number, number];
  pixel_spacing_m: [number, number];
  primary_asset: string;
  squint_deg: number;
  slant_range_m: number;
  trajectory_preview: TrajectoryPreview;
  spec: ScenarioSpecJson;
}

export interface SceneMeshData {
  name: string;
  stem: string;
  vertex_count: number;
  face_count: number;
  vertices: [number, number, number][];
  faces: [number, number, number][];
  normals: [number, number, number][];
  bounds_min: [number, number, number];
  bounds_max: [number, number, number];
  center: [number, number, number];
  radius: number;
}

export interface ValidationFieldError {
  field: string;
  message: string;
}

export type ValidationState =
  | { kind: "idle" }
  | { kind: "checking" }
  | { kind: "valid"; scenario: Record<string, unknown> }
  | { kind: "invalid"; errors: ValidationFieldError[] };

export interface IPRMetrics {
  peak_row: number;
  peak_col: number;
  peak_amp: number;
  peak_error_m: number;
  range_res_m: number;
  cross_range_res_m: number;
  pslr_range_db: number;
  pslr_az_db: number;
  pslr_db: number;
  islr_range_db: number;
  islr_az_db: number;
  islr_2d_db: number;
  rcs_meas_dbsm: number | null;
  rcs_expected_dbsm: number | null;
  rcs_error_db: number | null;
}

export interface RunMetrics {
  scenario: string;
  polarization: string;
  trace: {
    variant: string;
    backend_used: string;
    event_count: number;
    bounce_counts: Record<string, number>;
  };
  cphd: {
    shape: [number, number];
    errors: string[];
  };
  imaging: {
    algorithm: string;
    mode: string;
    sicd_mode_type: string;
    backend: string;
    sicd_shape: [number, number];
    row_ss_m: number;
    col_ss_m: number;
    coherent_gain: number;
  };
  ipr: IPRMetrics;
  timing_s: Record<string, number>;
}

export interface RunStatusResponse {
  run_id: string;
  state: RunStage;
  elapsed_s: number;
  stage_timings_s: Record<string, number>;
  bounce_counts: Record<string, number>;
  metrics: RunMetrics | null;
  error: string | null;
  has_sicd_preview: boolean;
  has_bounce_layers: boolean;
}

export interface BounceLayerSeries {
  order: BounceOrder;
  event_count: number;
  peak_power_lin: number;
  peak_power_dbsm: number;
  peak_range_m: number;
  power_lin: number[];
  power_dbsm: number[];
}

export interface BounceLayersResponse {
  polarization: string;
  num_pulses: number;
  global_peak_dbsm: number;
  range_axis_m: number[];
  layers: Record<string, BounceLayerSeries>;
}

export interface HealthInfo {
  status: string;
  python: string;
  gpu: string;
  backends: Record<string, string>;
  isce3_env: {
    available: boolean;
    version: string | null;
    has_cuda: boolean;
    cuda_usable: boolean;
    export_control: string;
  };
}
