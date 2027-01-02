import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiHttpError,
  fetchBounceLayers,
  fetchCompositeSceneMesh,
  fetchHealth,
  fetchRunStatus,
  fetchScenarios,
  fetchSceneMesh,
  startSimulationRun,
  validateScenarioPayload,
} from "./api";
import { ScenarioForm } from "./components/ScenarioForm";
import { SceneViewport } from "./components/SceneViewport";
import { SicdViewer } from "./components/SicdViewer";
import type {
  BounceLayersResponse,
  HealthInfo,
  ImagingAlgorithm,
  PolarizationMode,
  RunStage,
  RunStatusResponse,
  ScenarioPreset,
  SceneMeshData,
  SimulationOptions,
  TrajectoryPreview,
  ValidationState,
} from "./types";

function vecSub(a: [number, number, number], b: [number, number, number]): [number, number, number] {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function vecLen(a: [number, number, number]): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function shiftWaypointsForSquint(
  preset: ScenarioPreset,
  targetSquintDeg: number,
): Record<string, unknown> {
  const baseTraj = structuredClone(preset.spec.trajectory);
  if (preset.trajectory_type !== "airborne_spline") return baseTraj;
  const rawWps = baseTraj.waypoints;
  if (!Array.isArray(rawWps) || rawWps.length < 2) return baseTraj;
  const deltaDeg = targetSquintDeg - preset.squint_deg;
  if (!Number.isFinite(targetSquintDeg) || Math.abs(deltaDeg) < 0.01) return baseTraj;

  const first = rawWps[0] as { position_ecef_m: [number, number, number] };
  const last = rawWps[rawWps.length - 1] as { position_ecef_m: [number, number, number] };
  const diff = vecSub(last.position_ecef_m, first.position_ecef_m);
  const len = vecLen(diff);
  if (len <= 0) return baseTraj;
  const vHat: [number, number, number] = [diff[0] / len, diff[1] / len, diff[2] / len];

  const clampedDeg = Math.max(-60, Math.min(60, targetSquintDeg));
  const rBroadside = preset.slant_range_m * Math.cos((preset.squint_deg * Math.PI) / 180);
  const dNow = preset.slant_range_m * Math.sin((preset.squint_deg * Math.PI) / 180);
  const dNext = rBroadside * Math.tan((clampedDeg * Math.PI) / 180);
  const shift = dNext - dNow;

  baseTraj.waypoints = rawWps.map((wp) => {
    const typed = wp as { time_s: number; position_ecef_m: [number, number, number] };
    return {
      ...typed,
      position_ecef_m: [
        typed.position_ecef_m[0] + shift * vHat[0],
        typed.position_ecef_m[1] + shift * vHat[1],
        typed.position_ecef_m[2] + shift * vHat[2],
      ],
    };
  });
  if (preset.aim_point_ecef) {
    baseTraj.aim_point_ecef = [...preset.aim_point_ecef];
  }
  return baseTraj;
}

function previewForSquint(
  preset: ScenarioPreset | null,
  targetSquintStr: string,
): TrajectoryPreview | null {
  if (!preset) return null;
  const base = preset.trajectory_preview;
  if (targetSquintStr.trim() === "") return base;
  const targetSquintDeg = Number(targetSquintStr);
  if (
    preset.trajectory_type !== "airborne_spline" ||
    !Number.isFinite(targetSquintDeg) ||
    Math.abs(targetSquintDeg - preset.squint_deg) < 0.01 ||
    base.points_enu.length < 2
  ) {
    return base;
  }
  const p0 = base.points_enu[0]!;
  const pN = base.points_enu[base.points_enu.length - 1]!;
  const dVec = vecSub(pN, p0);
  const dLen = vecLen(dVec);
  if (dLen <= 0) return base;
  const vHat: [number, number, number] = [dVec[0] / dLen, dVec[1] / dLen, dVec[2] / dLen];

  const clamped = Math.max(-60, Math.min(60, targetSquintDeg));
  const scale = preset.slant_range_m > 0 ? 4.5 / preset.slant_range_m : 1;
  const rBroad = preset.slant_range_m * Math.cos((preset.squint_deg * Math.PI) / 180);
  const dNow = preset.slant_range_m * Math.sin((preset.squint_deg * Math.PI) / 180);
  const dNext = rBroad * Math.tan((clamped * Math.PI) / 180);
  const shiftPreview = (dNext - dNow) * scale;

  const pts: [number, number, number][] = base.points_enu.map((p) => [
    p[0] + shiftPreview * vHat[0],
    p[1] + shiftPreview * vHat[1],
    p[2] + shiftPreview * vHat[2],
  ]);
  const lookIdxs = [0, Math.floor(pts.length / 2), pts.length - 1];
  const looks = lookIdxs.map((i) => ({
    from: pts[i]!,
    to: [0, 0, 0] as [number, number, number],
  }));
  return {
    points_enu: pts,
    look_vectors_enu: looks,
    squint_deg: clamped,
    slant_range_m: Math.hypot(rBroad, dNext),
    grazing_deg: base.grazing_deg,
    aim_point_ecef: base.aim_point_ecef,
    look_side: base.look_side,
  };
}

export function App() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [presets, setPresets] = useState<ScenarioPreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [sceneMesh, setSceneMesh] = useState<SceneMeshData | null>(null);
  const [sceneMeshError, setSceneMeshError] = useState<string | null>(null);

  const [freqGhz, setFreqGhz] = useState<string>("10");
  const [bandwidthMhz, setBandwidthMhz] = useState<string>("300");
  const [squintDeg, setSquintDeg] = useState<string>("0");
  const [prfHz, setPrfHz] = useState<string>("128");
  const [algorithm, setAlgorithm] = useState<ImagingAlgorithm>("bp");
  const [polarization, setPolarization] = useState<PolarizationMode>("HH");
  const [applyWindow, setApplyWindow] = useState<boolean>(false);
  const [applyAutofocus, setApplyAutofocus] = useState<boolean>(false);

  const [validation, setValidation] = useState<ValidationState>({ kind: "idle" });
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [runStatus, setRunStatus] = useState<RunStatusResponse | null>(null);
  const [visitedStages, setVisitedStages] = useState<RunStage[]>([]);
  const [bounceLayers, setBounceLayers] = useState<BounceLayersResponse | null>(null);
  const [bounceLayersError, setBounceLayersError] = useState<string | null>(null);
  const [isStartingRun, setIsStartingRun] = useState<boolean>(false);
  const [bootError, setBootError] = useState<string | null>(null);

  const pollTimerRef = useRef<number | null>(null);
  const bootReqRef = useRef<number>(0);

  const selectedPreset = useMemo(
    () => presets.find((p) => p.id === selectedPresetId) ?? null,
    [presets, selectedPresetId],
  );

  const applyPresetFields = useCallback((preset: ScenarioPreset) => {
    setFreqGhz(String(preset.center_freq_ghz));
    setBandwidthMhz(String(preset.bandwidth_mhz));
    setSquintDeg(String(preset.squint_deg));
    setPrfHz(String(preset.prf_hz));
    setAlgorithm(preset.algorithm);
    setValidation({ kind: "idle" });
  }, []);

  const loadBootstrap = useCallback(() => {
    const reqId = ++bootReqRef.current;
    setBootError(null);
    Promise.all([fetchHealth(), fetchScenarios()])
      .then(([h, list]) => {
        if (reqId !== bootReqRef.current) return;
        setHealth(h);
        setPresets(list);
        const preferred = list.find((p) => p.id === "trihedral_spotlight") ?? list[0];
        if (preferred) {
          setSelectedPresetId(preferred.id);
          applyPresetFields(preferred);
        }
      })
      .catch((err) => {
        if (reqId !== bootReqRef.current) return;
        setBootError(err instanceof Error ? err.message : "Failed to initialize API connection");
      });
  }, [applyPresetFields]);

  useEffect(() => {
    loadBootstrap();
    return () => {
      bootReqRef.current += 1;
    };
  }, [loadBootstrap]);

  useEffect(() => {
    if (!selectedPreset) return;
    let active = true;
    setSceneMeshError(null);

    fetchCompositeSceneMesh(selectedPreset.id)
      .catch((err) => {
        if (err instanceof ApiHttpError && err.status === 404) {
          return fetchSceneMesh(selectedPreset.primary_asset);
        }
        throw err;
      })
      .then((m) => {
        if (active) {
          setSceneMesh(m);
          setSceneMeshError(null);
        }
      })
      .catch((err) => {
        if (active) {
          setSceneMesh(null);
          setSceneMeshError(err instanceof Error ? err.message : "Failed to load scene mesh");
        }
      });

    return () => {
      active = false;
    };
  }, [selectedPreset]);

  const handleSelectPreset = useCallback(
    (id: string) => {
      setSelectedPresetId(id);
      const found = presets.find((p) => p.id === id);
      if (found) applyPresetFields(found);
    },
    [presets, applyPresetFields],
  );

  const handleChangeFreqGhz = useCallback((v: string) => {
    setFreqGhz(v);
    setValidation({ kind: "idle" });
  }, []);

  const handleChangeBandwidthMhz = useCallback((v: string) => {
    setBandwidthMhz(v);
    setValidation({ kind: "idle" });
  }, []);

  const handleChangeSquintDeg = useCallback((v: string) => {
    setSquintDeg(v);
    setValidation({ kind: "idle" });
  }, []);

  const handleChangePrfHz = useCallback((v: string) => {
    setPrfHz(v);
    setValidation({ kind: "idle" });
  }, []);

  const handleChangeAlgorithm = useCallback((v: ImagingAlgorithm) => {
    setAlgorithm(v);
    setValidation({ kind: "idle" });
  }, []);

  const handleChangePolarization = useCallback((v: PolarizationMode) => {
    setPolarization(v);
    setValidation({ kind: "idle" });
  }, []);

  const handleChangeApplyWindow = useCallback((v: boolean) => {
    setApplyWindow(v);
    setValidation({ kind: "idle" });
  }, []);

  const handleChangeApplyAutofocus = useCallback((v: boolean) => {
    setApplyAutofocus(v);
    setValidation({ kind: "idle" });
  }, []);

  const buildPayload = useCallback((): Record<string, unknown> | null => {
    if (!selectedPreset) return null;
    const base = structuredClone(selectedPreset.spec) as unknown as Record<string, unknown>;
    const freqRaw = freqGhz.trim();
    const bwRaw = bandwidthMhz.trim();
    const prfRaw = prfHz.trim();
    const squintRaw = squintDeg.trim();

    const freqNum = freqRaw === "" ? NaN : Number(freqRaw);
    const bwNum = bwRaw === "" ? NaN : Number(bwRaw);
    const prfNum = prfRaw === "" ? NaN : Number(prfRaw);
    const squintNum = squintRaw === "" ? NaN : Number(squintRaw);

    const waveform = structuredClone(selectedPreset.spec.waveform);
    waveform.center_freq_hz = Number.isFinite(freqNum) ? freqNum * 1e9 : (freqGhz as unknown as number);
    waveform.bandwidth_hz = Number.isFinite(bwNum) ? bwNum * 1e6 : (bandwidthMhz as unknown as number);
    waveform.prf_hz = Number.isFinite(prfNum) ? prfNum : (prfHz as unknown as number);

    const trajectory = shiftWaypointsForSquint(selectedPreset, squintNum);
    trajectory.prf_hz = Number.isFinite(prfNum) ? prfNum : (prfHz as unknown as number);

    if (
      selectedPreset.trajectory_type === "airborne_spline" &&
      Number.isFinite(prfNum) &&
      prfNum > 0 &&
      Math.abs(prfNum - selectedPreset.prf_hz) > 1e-9
    ) {
      const rawWps = trajectory.waypoints;
      let tSpan = selectedPreset.pulse_count / Math.max(selectedPreset.prf_hz, 1);
      if (Array.isArray(rawWps) && rawWps.length >= 2) {
        const t0 = (rawWps[0] as { time_s?: number }).time_s;
        const t1 = (rawWps[rawWps.length - 1] as { time_s?: number }).time_s;
        if (typeof t0 === "number" && typeof t1 === "number" && Number.isFinite(t0) && Number.isFinite(t1) && t1 > t0) {
          tSpan = t1 - t0;
        }
      }
      trajectory.pulse_count = Math.max(8, Math.floor(tSpan * prfNum) + 1);
    }

    const processing = structuredClone(selectedPreset.spec.processing);
    processing.algorithm = algorithm;

    base.waveform = waveform;
    base.trajectory = trajectory;
    base.processing = processing;
    return base;
  }, [selectedPreset, freqGhz, bandwidthMhz, prfHz, squintDeg, algorithm]);

  const handleValidate = useCallback(async () => {
    const payload = buildPayload();
    if (!payload) return;
    setValidation({ kind: "checking" });
    try {
      const result = await validateScenarioPayload(payload);
      if (result.ok) {
        setValidation({ kind: "valid", scenario: result.scenario });
      } else {
        setValidation({ kind: "invalid", errors: result.errors });
      }
    } catch (err) {
      setValidation({
        kind: "invalid",
        errors: [{ field: "scenario", message: err instanceof Error ? err.message : "Network error" }],
      });
    }
  }, [buildPayload]);

  useEffect(() => {
    if (!activeRunId) return;
    let stopped = false;

    const poll = async () => {
      try {
        const st = await fetchRunStatus(activeRunId);
        if (stopped) return;
        setRunStatus(st);
        setVisitedStages((prev) => (prev.includes(st.state) ? prev : [...prev, st.state]));
        if (st.state === "done") {
          if (st.has_bounce_layers) {
            fetchBounceLayers(activeRunId)
              .then((bl) => {
                if (!stopped) {
                  setBounceLayers(bl);
                  setBounceLayersError(null);
                }
              })
              .catch((err) => {
                if (!stopped) {
                  setBounceLayersError(
                    err instanceof Error ? err.message : "Failed to fetch bounce layers",
                  );
                }
              });
          }
          return;
        }
        if (st.state === "error") {
          return;
        }
        pollTimerRef.current = window.setTimeout(poll, 220);
      } catch {
        if (!stopped) {
          pollTimerRef.current = window.setTimeout(poll, 500);
        }
      }
    };

    poll();
    return () => {
      stopped = true;
      if (pollTimerRef.current !== null) {
        window.clearTimeout(pollTimerRef.current);
        pollTimerRef.current = null;
      }
    };
  }, [activeRunId]);

  const handleRun = useCallback(async () => {
    const payload = buildPayload();
    if (!payload) return;
    setIsStartingRun(true);
    setBounceLayers(null);
    setBounceLayersError(null);
    setVisitedStages([]);
    const options: SimulationOptions = {
      polarization: polarization === "QUAD" ? "HH" : polarization,
      quad_pol: polarization === "QUAD",
      window: applyWindow,
      autofocus: applyAutofocus,
    };
    try {
      const res = await startSimulationRun(payload, options);
      if (!res.ok) {
        setValidation({ kind: "invalid", errors: res.errors });
        return;
      }
      setValidation({ kind: "idle" });
      setRunStatus({
        run_id: res.runId,
        state: "queued",
        elapsed_s: 0,
        stage_timings_s: {},
        bounce_counts: {},
        metrics: null,
        error: null,
        has_sicd_preview: false,
        has_bounce_layers: false,
        has_quad_pol: options.quad_pol,
      });
      setActiveRunId(res.runId);
    } catch (err) {
      setValidation({
        kind: "invalid",
        errors: [{ field: "run", message: err instanceof Error ? err.message : "Failed to start run" }],
      });
    } finally {
      setIsStartingRun(false);
    }
  }, [buildPayload, polarization, applyWindow, applyAutofocus]);

  const liveTrajectory = useMemo(
    () => previewForSquint(selectedPreset, squintDeg),
    [selectedPreset, squintDeg],
  );

  const gpuShort = health?.gpu
    ? health.gpu.split(",")[0]?.replace("NVIDIA GeForce ", "") ?? health.gpu
    : "PROBING";
  const isceStatus = health?.isce3_env.available
    ? `ISCE3 ${health.isce3_env.version ?? ""}${health.isce3_env.has_cuda ? " CUDA" : ""}`
    : "ISCE3 OFF";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-title">
            <span className="brand-name">SARSIM</span>
            <span className="brand-sub">Coherent PO-SBR · FastSAR · ISCE3 Workbench</span>
          </div>
        </div>
        <div className="status-strip">
          <div className="status-chip">
            <span className={`status-dot ${health ? "ok" : bootError ? "err" : "warn"}`} />
            <span>API {health ? "ONLINE" : bootError ? "ERROR" : "CONNECTING"}</span>
          </div>
          <div className="status-chip">
            <span
              className={`status-dot ${health?.gpu && !health.gpu.startsWith("NOT") ? "ok" : "warn"}`}
            />
            <span>{gpuShort}</span>
          </div>
          <div className="status-chip" title="ISCE3 (Apache-2.0, US EAR99 NLR)">
            <span className={`status-dot ${health?.isce3_env.available ? "ok" : "warn"}`} />
            <span>{isceStatus} · EAR99</span>
          </div>
        </div>
      </header>

      {bootError && (
        <div className="boot-error-bar" role="alert" data-testid="boot-error-banner">
          <span className="mono">API Bootstrap Error: {bootError}</span>
          <div className="boot-error-actions">
            <button type="button" className="btn-compact" onClick={loadBootstrap}>
              Retry
            </button>
            <button
              type="button"
              className="btn-compact"
              aria-label="Dismiss bootstrap error"
              onClick={() => setBootError(null)}
            >
              ×
            </button>
          </div>
        </div>
      )}

      <main className="workspace-grid">
        <ScenarioForm
          presets={presets}
          selectedPresetId={selectedPresetId}
          onSelectPreset={handleSelectPreset}
          freqGhz={freqGhz}
          onChangeFreqGhz={handleChangeFreqGhz}
          bandwidthMhz={bandwidthMhz}
          onChangeBandwidthMhz={handleChangeBandwidthMhz}
          squintDeg={squintDeg}
          onChangeSquintDeg={handleChangeSquintDeg}
          prfHz={prfHz}
          onChangePrfHz={handleChangePrfHz}
          algorithm={algorithm}
          onChangeAlgorithm={handleChangeAlgorithm}
          polarization={polarization}
          onChangePolarization={handleChangePolarization}
          applyWindow={applyWindow}
          onChangeApplyWindow={handleChangeApplyWindow}
          applyAutofocus={applyAutofocus}
          onChangeApplyAutofocus={handleChangeApplyAutofocus}
          health={health}
          validation={validation}
          onValidate={handleValidate}
          onRun={handleRun}
          runStatus={runStatus}
          visitedStages={visitedStages}
          isStartingRun={isStartingRun}
          presetMeta={selectedPreset}
        />

        <SceneViewport
          mesh={sceneMesh}
          trajectory={liveTrajectory}
          scenarioName={selectedPreset?.name ?? ""}
          squintDeg={liveTrajectory?.squint_deg ?? 0}
          slantRangeM={liveTrajectory?.slant_range_m ?? 0}
          grazingDeg={liveTrajectory?.grazing_deg ?? selectedPreset?.grazing_deg ?? 0}
          meshError={sceneMeshError}
        />

        <SicdViewer
          runId={activeRunId}
          runStatus={runStatus}
          bounceLayers={bounceLayers}
          bounceLayersError={bounceLayersError}
          selectedPolarization={polarization}
        />
      </main>
    </div>
  );
}
