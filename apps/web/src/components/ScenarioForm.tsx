import type {
  ImagingAlgorithm,
  RunStage,
  RunStatusResponse,
  ScenarioPreset,
  ValidationFieldError,
  ValidationState,
} from "../types";

interface ScenarioFormProps {
  presets: ScenarioPreset[];
  selectedPresetId: string;
  onSelectPreset: (id: string) => void;
  freqGhz: string;
  onChangeFreqGhz: (v: string) => void;
  bandwidthMhz: string;
  onChangeBandwidthMhz: (v: string) => void;
  squintDeg: string;
  onChangeSquintDeg: (v: string) => void;
  prfHz: string;
  onChangePrfHz: (v: string) => void;
  algorithm: ImagingAlgorithm;
  onChangeAlgorithm: (v: ImagingAlgorithm) => void;
  validation: ValidationState;
  onValidate: () => void;
  onRun: () => void;
  runStatus: RunStatusResponse | null;
  visitedStages: RunStage[];
  isStartingRun: boolean;
  presetMeta: ScenarioPreset | null;
}

const STAGES: { id: RunStage; label: string }[] = [
  { id: "trace", label: "trace" },
  { id: "rf", label: "rf" },
  { id: "imaging", label: "imaging" },
  { id: "done", label: "done" },
];

const ALGOS: { id: ImagingAlgorithm; label: string }[] = [
  { id: "bp", label: "BP" },
  { id: "factorized_bp", label: "FBP" },
  { id: "pfa", label: "PFA" },
];

function findFieldError(
  errors: ValidationFieldError[],
  candidates: string[],
): ValidationFieldError | undefined {
  return errors.find((e) => candidates.some((c) => e.field === c || e.field.endsWith(c)));
}

function stageClass(stageId: RunStage, runStatus: RunStatusResponse | null, visited: RunStage[]): string {
  if (!runStatus) return "stage-pill";
  if (runStatus.state === "error" && visited.includes(stageId)) {
    const order: RunStage[] = ["trace", "rf", "imaging", "done"];
    const lastIdx = Math.max(...visited.map((v) => order.indexOf(v)), 0);
    if (order.indexOf(stageId) === lastIdx) return "stage-pill error";
  }
  if (runStatus.state === "done") return "stage-pill done";
  if (runStatus.state === stageId) return "stage-pill active";
  const order: RunStage[] = ["queued", "trace", "rf", "imaging", "done"];
  const curIdx = order.indexOf(runStatus.state);
  const stIdx = order.indexOf(stageId);
  if (curIdx > stIdx && stIdx > 0) return "stage-pill done";
  return "stage-pill";
}

export function ScenarioForm({
  presets,
  selectedPresetId,
  onSelectPreset,
  freqGhz,
  onChangeFreqGhz,
  bandwidthMhz,
  onChangeBandwidthMhz,
  squintDeg,
  onChangeSquintDeg,
  prfHz,
  onChangePrfHz,
  algorithm,
  onChangeAlgorithm,
  validation,
  onValidate,
  onRun,
  runStatus,
  visitedStages,
  isStartingRun,
  presetMeta,
}: ScenarioFormProps) {
  const errors = validation.kind === "invalid" ? validation.errors : [];
  const freqErr = findFieldError(errors, ["waveform.center_freq_hz"]);
  const bwErr = findFieldError(errors, ["waveform.bandwidth_hz"]);
  const prfErr = findFieldError(errors, ["waveform.prf_hz", "trajectory.prf_hz"]);
  const algoErr = findFieldError(errors, ["processing.algorithm"]);
  const squintErr = findFieldError(errors, ["trajectory.waypoints"]);

  const matchedFields = new Set(
    [freqErr, bwErr, prfErr, algoErr, squintErr].filter((x): x is ValidationFieldError => Boolean(x)).map((x) => x.field),
  );
  const extraErrors = errors.filter((e) => !matchedFields.has(e.field));

  const isRunning =
    isStartingRun ||
    (runStatus !== null && (runStatus.state === "queued" || runStatus.state === "trace" || runStatus.state === "rf" || runStatus.state === "imaging"));

  const totalEvents = runStatus
    ? Object.values(runStatus.bounce_counts).reduce((acc, v) => acc + v, 0)
    : 0;

  return (
    <section className="panel">
      <div className="panel-header">
        <span className="panel-title">Scenario Controls</span>
        <span className="panel-tag">{presetMeta?.mode ?? "spotlight"}</span>
      </div>
      <div className="panel-body">
        <div className="field-group">
          <label className="field-label" htmlFor="preset-select">
            <span>Preset Scenario</span>
            <span className="field-unit">{presetMeta?.trajectory_type ?? ""}</span>
          </label>
          <select
            id="preset-select"
            className="select-control"
            value={selectedPresetId}
            onChange={(e) => onSelectPreset(e.target.value)}
            data-testid="preset-select"
          >
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} ({p.center_freq_ghz} GHz · {p.bandwidth_mhz} MHz)
              </option>
            ))}
          </select>
        </div>

        <div className="field-grid-2">
          <div className="field-group">
            <label className="field-label" htmlFor="input-freq">
              <span>Center Freq</span>
              <span className="field-unit">GHz</span>
            </label>
            <input
              id="input-freq"
              type="number"
              step="0.1"
              className={`input-control${freqErr ? " input-error" : ""}`}
              value={freqGhz}
              onChange={(e) => onChangeFreqGhz(e.target.value)}
              data-testid="input-freq"
            />
            {freqErr && (
              <div className="field-error-text" data-testid="error-freq">
                {freqErr.field}: {freqErr.message}
              </div>
            )}
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="input-bw">
              <span>Bandwidth</span>
              <span className="field-unit">MHz</span>
            </label>
            <input
              id="input-bw"
              type="number"
              step="10"
              className={`input-control${bwErr ? " input-error" : ""}`}
              value={bandwidthMhz}
              onChange={(e) => onChangeBandwidthMhz(e.target.value)}
              data-testid="input-bw"
            />
            {bwErr && (
              <div className="field-error-text" data-testid="error-bw">
                {bwErr.field}: {bwErr.message}
              </div>
            )}
          </div>
        </div>

        <div className="field-grid-2">
          <div className="field-group">
            <label className="field-label" htmlFor="input-squint">
              <span>Squint Angle</span>
              <span className="field-unit">deg</span>
            </label>
            <input
              id="input-squint"
              type="number"
              step="1"
              className={`input-control${squintErr ? " input-error" : ""}`}
              value={squintDeg}
              onChange={(e) => onChangeSquintDeg(e.target.value)}
              disabled={presetMeta?.trajectory_type !== "airborne_spline"}
              data-testid="input-squint"
            />
            {squintErr && (
              <div className="field-error-text">
                {squintErr.field}: {squintErr.message}
              </div>
            )}
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="input-prf">
              <span>PRF</span>
              <span className="field-unit">Hz</span>
            </label>
            <input
              id="input-prf"
              type="number"
              step="10"
              className={`input-control${prfErr ? " input-error" : ""}`}
              value={prfHz}
              onChange={(e) => onChangePrfHz(e.target.value)}
              data-testid="input-prf"
            />
            {prfErr && (
              <div className="field-error-text" data-testid="error-prf">
                {errors
                  .filter((e) => e.field === "waveform.prf_hz" || e.field === "trajectory.prf_hz")
                  .map((e) => `${e.field}: ${e.message}`)
                  .join(" | ")}
              </div>
            )}
          </div>
        </div>

        <div className="field-group">
          <div className="field-label">
            <span>Imaging Algorithm</span>
            <span className="field-unit">FastSAR CUDA</span>
          </div>
          <div className="algo-pills" role="group" aria-label="Imaging algorithm">
            {ALGOS.map((a) => (
              <button
                key={a.id}
                type="button"
                className={`algo-pill${algorithm === a.id ? " active" : ""}`}
                onClick={() => onChangeAlgorithm(a.id)}
                data-testid={`algo-${a.id}`}
              >
                {a.label}
              </button>
            ))}
          </div>
          {algoErr && (
            <div className="field-error-text">
              {algoErr.field}: {algoErr.message}
            </div>
          )}
        </div>

        <div className="action-row">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={onValidate}
            disabled={validation.kind === "checking"}
            data-testid="validate-btn"
          >
            {validation.kind === "checking" ? "Checking…" : "Validate"}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={onRun}
            disabled={isRunning}
            data-testid="run-btn"
          >
            {isRunning ? "Running…" : "Run Simulation"}
          </button>
        </div>

        {validation.kind === "valid" && (
          <div className="banner banner-valid" data-testid="validation-valid">
            <div className="banner-title">
              <span>VALIDATED · SCHEMA OK</span>
              <span>200</span>
            </div>
            <pre className="normalized-pre">
              {JSON.stringify(
                {
                  name: validation.scenario.name,
                  waveform: validation.scenario.waveform,
                  processing: validation.scenario.processing,
                },
                null,
                2,
              )}
            </pre>
          </div>
        )}

        {validation.kind === "invalid" && (
          <div className="banner banner-invalid" data-testid="validation-invalid">
            <div className="banner-title">
              <span>VALIDATION FAILED ({errors.length})</span>
              <span>422</span>
            </div>
            {extraErrors.length > 0
              ? extraErrors.map((err, i) => (
                  <div key={`${err.field}-${i}`} className="mono" style={{ fontSize: 10 }}>
                    {err.field}: {err.message}
                  </div>
                ))
              : (
                  <div className="mono" style={{ fontSize: 10 }}>
                    {errors.map((e) => e.field).join(", ")}
                  </div>
                )}
          </div>
        )}

        <div className="section-divider">
          <div className="section-label">
            <span>Pipeline Stage</span>
            <span className="mono" style={{ color: runStatus?.state === "done" ? "#6ee7b7" : "#a1a1aa" }}>
              {runStatus ? `${runStatus.state.toUpperCase()} · ${runStatus.elapsed_s.toFixed(2)}s` : "IDLE"}
            </span>
          </div>
          <div className="stage-track" data-testid="stage-track">
            {STAGES.map((st) => (
              <div
                key={st.id}
                className={stageClass(st.id, runStatus, visitedStages)}
                data-testid={`stage-${st.id}`}
              >
                {st.label}
              </div>
            ))}
          </div>
          {runStatus?.error && (
            <div className="banner banner-invalid" data-testid="run-error">
              <div className="banner-title">Run Error</div>
              <div className="mono" style={{ fontSize: 10 }}>{runStatus.error}</div>
            </div>
          )}
        </div>

        <div className="section-divider">
          <div className="section-label">
            <span>Telemetry Summary</span>
            <span className="mono">{presetMeta?.primary_asset ?? "—"}</span>
          </div>
          <div className="telemetry-mini-grid">
            <div className="mini-kv">
              <div className="mini-k">Pulses</div>
              <div className="mini-v">{presetMeta?.pulse_count ?? "—"}</div>
            </div>
            <div className="mini-kv">
              <div className="mini-k">SICD Grid</div>
              <div className="mini-v">
                {presetMeta ? `${presetMeta.grid_size[0]}×${presetMeta.grid_size[1]}` : "—"}
              </div>
            </div>
            <div className="mini-kv">
              <div className="mini-k">Pixel Spacing</div>
              <div className="mini-v">
                {presetMeta ? `${presetMeta.pixel_spacing_m[0]} m` : "—"}
              </div>
            </div>
            <div className="mini-kv">
              <div className="mini-k">Bounce Events</div>
              <div className="mini-v">{runStatus ? totalEvents : "—"}</div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
