import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  fetchBounceLayers,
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
  RunStage,
  RunStatusResponse,
  ScenarioPreset,
  SceneMeshData,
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
  return baseTraj;
}

function previewForSquint(preset: ScenarioPreset | null, targetSquintDeg: number): TrajectoryPreview | null {
  if (!preset) return null;
  const base = preset.trajectory_preview;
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
  };
}

export function App() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [presets, setPresets] = useState<ScenarioPreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [sceneMesh, setSceneMesh] = useState<SceneMeshData | null>(null);

  const [freqGhz, setFreqGhz] = useState<string>("10");
  const [bandwidthMhz, setBandwidthMhz] = useState<string>("300");
  const [squintDeg, setSquintDeg] = useState<string>("0");
  const [prfHz, setPrfHz] = useState<string>("128");
  const [algorithm, setAlgorithm] = useState<ImagingAlgorithm>("bp");

  const [validation, setValidation] = useState<ValidationState>({ kind: "idle" });
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [runStatus, setRunStatus] = useState<RunStatusResponse | null>(null);
  const [visitedStages, setVisitedStages] = useState<RunStage[]>([]);
  const [bounceLayers, setBounceLayers] = useState<BounceLayersResponse | null>(null);
  const [isStartingRun, setIsStartingRun] = useState<boolean>(false);
  const [bootError, setBootError] = useState<string | null>(null);

  const pollTimerRef = useRef<number | null>(null);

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

  useEffect(() => {
    let active = true;
    Promise.all([fetchHealth(), fetchScenarios()])
      .then(([h, list]) => {
        if (!active) return;
        setHealth(h);
        setPresets(list);
        const preferred = list.find((p) => p.id === "trihedral_spotlight") ?? list[0];
        if (preferred) {
          setSelectedPresetId(preferred.id);
          applyPresetFields(preferred);
        }
      })
      .catch((err) => {
        if (!active) return;
        setBootError(err instanceof Error ? err.message : "Failed to initialize API connection");
      });
    return () => {
      active = false;
    };
  }, [applyPresetFields]);

  useEffect(() => {
    if (!selectedPreset) return;
    let active = true;
    fetchSceneMesh(selectedPreset.primary_asset)
      .then((m) => {
        if (active) setSceneMesh(m);
      })
      .catch(() => {
        if (active) setSceneMesh(null);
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

  const buildPayload = useCallback((): Record<string, unknown> | null => {
    if (!selectedPreset) return null;
    const base = structuredClone(selectedPreset.spec) as unknown as Record<string, unknown>;
    const freqNum = Number(freqGhz);
    const bwNum = Number(bandwidthMhz);
    const prfNum = Number(prfHz);
    const squintNum = Number(squintDeg);

    const waveform = structuredClone(selectedPreset.spec.waveform);
    waveform.center_freq_hz = Number.isFinite(freqNum) ? freqNum * 1e9 : freqGhz as unknown as number;
    waveform.bandwidth_hz = Number.isFinite(bwNum) ? bwNum * 1e6 : bandwidthMhz as unknown as number;
    waveform.prf_hz = Number.isFinite(prfNum) ? prfNum : prfHz as unknown as number;

    const trajectory = shiftWaypointsForSquint(selectedPreset, squintNum);
    trajectory.prf_hz = Number.isFinite(prfNum) ? prfNum : prfHz as unknown as number;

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
                if (!stopped) setBounceLayers(bl);
              })
              .catch(() => undefined);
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
    setVisitedStages([]);
    try {
      const res = await startSimulationRun(payload);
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
  }, [buildPayload]);

  const liveTrajectory = useMemo(
    () => previewForSquint(selectedPreset, Number(squintDeg)),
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
            <span className={`status-dot ${health?.gpu && !health.gpu.startsWith("NOT") ? "ok" : "warn"}`} />
            <span>{gpuShort}</span>
          </div>
          <div className="status-chip" title="ISCE3 (Apache-2.0, US EAR99 NLR)">
            <span className={`status-dot ${health?.isce3_env.available ? "ok" : "warn"}`} />
            <span>{isceStatus} · EAR99</span>
          </div>
        </div>
      </header>

      <main className="workspace-grid">
        <ScenarioForm
          presets={presets}
          selectedPresetId={selectedPresetId}
          onSelectPreset={handleSelectPreset}
          freqGhz={freqGhz}
          onChangeFreqGhz={setFreqGhz}
          bandwidthMhz={bandwidthMhz}
          onChangeBandwidthMhz={setBandwidthMhz}
          squintDeg={squintDeg}
          onChangeSquintDeg={setSquintDeg}
          prfHz={prfHz}
          onChangePrfHz={setPrfHz}
          algorithm={algorithm}
          onChangeAlgorithm={setAlgorithm}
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
        />

        <SicdViewer
          runId={activeRunId}
          runStatus={runStatus}
          bounceLayers={bounceLayers}
        />
      </main>
    </div>
  );
}
