import { useEffect, useMemo, useRef, useState } from "react";
import { fetchSicdGrid } from "../api";
import type {
  BounceLayersResponse,
  BounceOrder,
  RunStatusResponse,
  SicdColorMode,
  SicdGridData,
} from "../types";

interface SicdViewerProps {
  runId: string | null;
  runStatus: RunStatusResponse | null;
  bounceLayers: BounceLayersResponse | null;
  bounceLayersError?: string | null;
  selectedPolarization?: string;
}

const ORDER_COLORS: Record<BounceOrder, string> = {
  1: "#38bdf8",
  2: "#a78bfa",
  3: "#f59e0b",
};

const ORDER_LABELS: Record<BounceOrder, string> = {
  1: "Order 1",
  2: "Order 2",
  3: "Order 3",
};

const COLOR_MODES: { id: SicdColorMode; label: string }[] = [
  { id: "inferno", label: "INFERNO" },
  { id: "gray", label: "GRAY" },
  { id: "density", label: "DENSITY" },
  { id: "csi", label: "CSI" },
  { id: "viridis", label: "VIRIDIS" },
  { id: "pauli", label: "PAULI" },
];

const SEQUENTIAL_MODES = new Set<SicdColorMode>(["inferno", "gray", "viridis", "cividis"]);
const SCALE_CANDIDATES = [0.5, 1, 2, 5, 10, 25, 50];
const ZOOM_LEVELS = [1, 2, 4] as const;

type ZoomLevel = (typeof ZOOM_LEVELS)[number];

interface HoverInfo {
  xPx: number;
  yPx: number;
  originX: number;
  originY: number;
  row: number;
  col: number;
  dRgM: number;
  dAzM: number;
  relDb: number;
  absDbsm: number | null;
}

function cleanZero(v: number): number {
  return Math.abs(v) < 0.005 ? 0 : v;
}

function fmt2(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return cleanZero(value).toFixed(2);
}

function fmtPeakErr(value: number | null | undefined): { text: string; unit: string } {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return { text: "—", unit: "m" };
  }
  const abs = Math.abs(value);
  if (abs < 0.1) {
    const mm = abs * 1000;
    return { text: (mm < 0.05 ? 0 : mm).toFixed(1), unit: "mm" };
  }
  return { text: cleanZero(value).toFixed(2), unit: "m" };
}

function getDrawnImageRect(
  imgEl: HTMLImageElement,
  fallbackAspect: number,
): { left: number; top: number; width: number; height: number } {
  const rect = imgEl.getBoundingClientRect();
  const natRatio =
    imgEl.naturalWidth > 0 && imgEl.naturalHeight > 0
      ? imgEl.naturalWidth / imgEl.naturalHeight
      : fallbackAspect;
  const elRatio = rect.height > 0 ? rect.width / rect.height : 1;
  if (natRatio > elRatio) {
    const width = rect.width;
    const height = width / Math.max(natRatio, 1e-6);
    return { left: rect.left, top: rect.top + (rect.height - height) / 2, width, height };
  }
  const height = rect.height;
  const width = height * natRatio;
  return { left: rect.left + (rect.width - width) / 2, top: rect.top, width, height };
}

function buildSegmentedPath(
  axis: (number | null | undefined)[],
  values: (number | null | undefined)[],
  xOf: (x: number) => number,
  yOf: (y: number) => number,
): string {
  const parts: string[] = [];
  let penDown = false;
  for (let i = 0; i < axis.length; i += 1) {
    const x = axis[i];
    const y = values[i];
    if (
      x === null ||
      x === undefined ||
      !Number.isFinite(x) ||
      y === null ||
      y === undefined ||
      !Number.isFinite(y)
    ) {
      penDown = false;
      continue;
    }
    parts.push(`${penDown ? "L" : "M"}${xOf(x).toFixed(1)},${yOf(y).toFixed(1)}`);
    penDown = true;
  }
  return parts.join(" ");
}

export function SicdViewer({
  runId,
  runStatus,
  bounceLayers,
  bounceLayersError = null,
  selectedPolarization,
}: SicdViewerProps) {
  const [colormap, setColormap] = useState<SicdColorMode>("inferno");
  const [dbRange, setDbRange] = useState<number>(45);
  const [zoom, setZoom] = useState<ZoomLevel>(1);
  const [chartTab, setChartTab] = useState<"bounce" | "ipr">("bounce");
  const [enabledOrders, setEnabledOrders] = useState<Record<BounceOrder, boolean>>({
    1: true,
    2: true,
    3: true,
  });
  const [sicdGrid, setSicdGrid] = useState<SicdGridData | null>(null);
  const [hoverInfo, setHoverInfo] = useState<HoverInfo | null>(null);
  const [imgState, setImgState] = useState<{ url: string; status: "loading" | "loaded" | "error" }>({
    url: "",
    status: "loading",
  });
  const [unzoomedWidthPx, setUnzoomedWidthPx] = useState<number>(270);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const hasQuadPol = Boolean(runStatus?.has_quad_pol);
  const effectiveColormap: SicdColorMode = colormap === "pauli" && !hasQuadPol ? "inferno" : colormap;

  const toggleOrder = (order: BounceOrder) => {
    setEnabledOrders((prev) => ({ ...prev, [order]: !prev[order] }));
  };

  useEffect(() => {
    if (!runId || runStatus?.state !== "done" || typeof fetch !== "function") {
      setSicdGrid(null);
      return;
    }
    let cancelled = false;
    fetchSicdGrid(runId)
      .then((grid) => {
        if (!cancelled) setSicdGrid(grid);
      })
      .catch(() => {
        if (!cancelled) setSicdGrid(null);
      });
    return () => {
      cancelled = true;
    };
  }, [runId, runStatus?.state]);

  const previewUrl =
    runId && runStatus?.has_sicd_preview
      ? `/api/runs/${encodeURIComponent(runId)}/sicd-preview?colormap=${effectiveColormap}&size=1024&db_range=${dbRange}`
      : null;

  const previewStatus =
    !previewUrl
      ? "idle"
      : imgState.url === previewUrl
        ? imgState.status
        : "loading";

  const ipr = runStatus?.metrics?.ipr ?? null;
  const geom = runStatus?.metrics?.geometry ?? null;
  const rgiqe = runStatus?.metrics?.rgiqe ?? null;
  const autofocus = runStatus?.metrics?.autofocus ?? null;
  const iprCuts = runStatus?.metrics?.ipr_cuts ?? null;
  const timing = runStatus?.metrics?.timing_s ?? runStatus?.stage_timings_s ?? {};

  const sicdShape = runStatus?.metrics?.imaging.sicd_shape ?? sicdGrid?.shape ?? null;
  const colSsM = runStatus?.metrics?.imaging.col_ss_m ?? sicdGrid?.col_ss_m ?? 0;

  useEffect(() => {
    const stageEl = stageRef.current;
    if (!stageEl || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const imgEl = imgRef.current;
      const { width, height } = entry.contentRect;
      if (imgEl && imgEl.naturalWidth > 0 && imgEl.naturalHeight > 0 && height > 0) {
        const natRatio = imgEl.naturalWidth / imgEl.naturalHeight;
        const elRatio = width / height;
        setUnzoomedWidthPx(natRatio > elRatio ? width : height * natRatio);
      } else {
        setUnzoomedWidthPx(Math.min(width, height));
      }
    });
    ro.observe(stageEl);
    return () => ro.disconnect();
  }, []);

  const scaleBar = useMemo(() => {
    if (!sicdShape || colSsM <= 0) return null;
    const totalWidthM = sicdShape[1] * colSsM;
    if (!Number.isFinite(totalWidthM) || totalWidthM <= 0) return null;
    const displayW = Math.max(unzoomedWidthPx, 160);
    const pxPerM = (displayW * zoom) / totalWidthM;
    let best = SCALE_CANDIDATES[0] ?? 1;
    let bestDiff = Infinity;
    for (const c of SCALE_CANDIDATES) {
      const px = c * pxPerM;
      if (px >= 26 && px <= 130) {
        const diff = Math.abs(px - 64);
        if (diff < bestDiff) {
          best = c;
          bestDiff = diff;
        }
      }
    }
    if (bestDiff === Infinity) {
      for (const c of SCALE_CANDIDATES) {
        const diff = Math.abs(c * pxPerM - 64);
        if (diff < bestDiff) {
          best = c;
          bestDiff = diff;
        }
      }
    }
    const widthPx = Math.max(22, Math.min(132, best * pxPerM));
    return { meters: best, widthPx };
  }, [sicdShape, colSsM, unzoomedWidthPx, zoom]);

  const handleStageMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const stageEl = stageRef.current;
    const imgEl = imgRef.current;
    if (!stageEl || !imgEl || !sicdGrid) return;

    const stageRect = stageEl.getBoundingClientRect();
    const gH = sicdGrid.grid_shape[0];
    const gW = sicdGrid.grid_shape[1];
    const fullH = sicdGrid.shape[0];
    const fullW = sicdGrid.shape[1];
    if (gH <= 0 || gW <= 0 || fullH <= 0 || fullW <= 0) return;

    const drawn = getDrawnImageRect(imgEl, fullW / fullH);
    if (drawn.width <= 0 || drawn.height <= 0) return;

    const u = (e.clientX - drawn.left) / drawn.width;
    const v = (e.clientY - drawn.top) / drawn.height;
    if (u < 0 || u > 1 || v < 0 || v > 1) {
      setHoverInfo(null);
      return;
    }

    const row = Math.min(fullH - 1, Math.max(0, Math.floor(v * fullH)));
    const col = Math.min(fullW - 1, Math.max(0, Math.floor(u * fullW)));
    const gr = Math.min(gH - 1, Math.max(0, Math.floor(v * gH)));
    const gc = Math.min(gW - 1, Math.max(0, Math.floor(u * gW)));
    const rawRel = sicdGrid.db_rel_x10[gr * gW + gc];
    const relDb = rawRel !== undefined && Number.isFinite(rawRel) ? rawRel / 10 : -99.9;
    const absDbsm =
      sicdGrid.peak_dbsm !== null && Number.isFinite(sicdGrid.peak_dbsm)
        ? sicdGrid.peak_dbsm + relDb
        : null;
    const dRgM = (row - sicdGrid.scp_row) * sicdGrid.row_ss_m;
    const dAzM = (col - sicdGrid.scp_col) * sicdGrid.col_ss_m;

    const originX = Math.min(100, Math.max(0, ((e.clientX - stageRect.left) / Math.max(stageRect.width, 1)) * 100));
    const originY = Math.min(100, Math.max(0, ((e.clientY - stageRect.top) / Math.max(stageRect.height, 1)) * 100));

    setHoverInfo({
      xPx: e.clientX - stageRect.left,
      yPx: e.clientY - stageRect.top,
      originX,
      originY,
      row,
      col,
      dRgM,
      dAzM,
      relDb,
      absDbsm,
    });
  };

  const chartData = useMemo(() => {
    if (!bounceLayers || bounceLayers.range_axis_m.length === 0) return null;
    const axis = bounceLayers.range_axis_m;
    const rMin = axis[0] ?? -1;
    const rMax = axis[axis.length - 1] ?? 1;
    const rSpan = Math.max(rMax - rMin, 1e-6);

    const activeOrders = ([1, 2, 3] as BounceOrder[]).filter((o) => enabledOrders[o]);
    let isolatedPeakDb: number | null = null;
    let isolatedPeakOrder: BounceOrder | null = null;
    let isolatedPeakRangeM: number | null = null;

    const allVals: number[] = [];
    for (const o of activeOrders) {
      const layer = bounceLayers.layers[String(o)];
      if (!layer || layer.event_count === 0) continue;
      if (isolatedPeakDb === null || layer.peak_power_dbsm > isolatedPeakDb) {
        isolatedPeakDb = layer.peak_power_dbsm;
        isolatedPeakOrder = o;
        isolatedPeakRangeM = layer.peak_range_m;
      }
      for (const v of layer.power_dbsm) {
        if (Number.isFinite(v)) allVals.push(v);
      }
    }

    let yMax = 10;
    let yMin = -50;
    if (allVals.length > 0) {
      const maxV = Math.max(...allVals);
      yMax = Math.ceil((maxV + 4) / 5) * 5;
      yMin = Math.max(-120, yMax - 60);
    }
    const ySpan = Math.max(yMax - yMin, 1);

    const width = 420;
    const height = 128;
    const padL = 42;
    const padR = 10;
    const padT = 14;
    const padB = 22;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const xOf = (r: number) => padL + ((r - rMin) / rSpan) * plotW;
    const yOf = (db: number) => padT + (1 - Math.max(0, Math.min(1, (db - yMin) / ySpan))) * plotH;

    const paths = activeOrders
      .map((order) => {
        const layer = bounceLayers.layers[String(order)];
        if (!layer || layer.event_count === 0) return null;
        const coords = layer.power_dbsm.map((v, i) => {
          const r = axis[i] ?? rMin;
          return `${i === 0 ? "M" : "L"}${xOf(r).toFixed(1)},${yOf(v).toFixed(1)}`;
        });
        return {
          order,
          color: ORDER_COLORS[order],
          d: coords.join(" "),
          peakX: xOf(layer.peak_range_m),
          peakY: yOf(layer.peak_power_dbsm),
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    return {
      width,
      height,
      padL,
      padR,
      padT,
      padB,
      plotW,
      plotH,
      rMin,
      rMax,
      yMin,
      yMax,
      scpX: rMin < 0 && rMax > 0 ? xOf(0) : null,
      paths,
      isolatedPeakDb,
      isolatedPeakOrder,
      isolatedPeakRangeM,
    };
  }, [bounceLayers, enabledOrders]);

  const iprChartData = useMemo(() => {
    if (!iprCuts) return null;
    const allX = [...iprCuts.range_axis_m, ...iprCuts.az_axis_m].filter(
      (v): v is number => v !== null && v !== undefined && Number.isFinite(v),
    );
    if (allX.length < 2) return null;
    const xMin = Math.min(...allX);
    const xMax = Math.max(...allX);
    const xSpan = Math.max(xMax - xMin, 1e-6);

    const yMax = 2;
    const yMin = -42;
    const ySpan = yMax - yMin;

    const width = 420;
    const height = 128;
    const padL = 42;
    const padR = 10;
    const padT = 14;
    const padB = 22;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const xOf = (x: number) => padL + ((x - xMin) / xSpan) * plotW;
    const yOf = (db: number) => padT + (1 - Math.max(0, Math.min(1, (db - yMin) / ySpan))) * plotH;

    return {
      width,
      height,
      padL,
      padR,
      padT,
      padB,
      plotW,
      plotH,
      xMin,
      xMax,
      yMin,
      yMax,
      yOf,
      zeroX: xMin < 0 && xMax > 0 ? xOf(0) : null,
      rangePath: buildSegmentedPath(iprCuts.range_axis_m, iprCuts.range_db, xOf, yOf),
      azPath: buildSegmentedPath(iprCuts.az_axis_m, iprCuts.az_db, xOf, yOf),
    };
  }, [iprCuts]);

  const peakErrDisplay = fmtPeakErr(ipr?.peak_error_m);
  const rgbLegend =
    effectiveColormap === "csi"
      ? "CSI: R Early · G Mid · B Late"
      : effectiveColormap === "pauli"
        ? "PAULI: R Even · G Vol · B Odd"
        : effectiveColormap === "density"
          ? "NGA Mangis Density Remap"
          : null;

  const isSequential = SEQUENTIAL_MODES.has(effectiveColormap);
  const displayPol = runStatus?.metrics?.polarization ?? selectedPolarization ?? "—";

  return (
    <section className="panel">
      <div className="panel-header">
        <span className="panel-title">SICD Product &amp; IPR Telemetry</span>
        <span className="panel-tag">
          {runStatus?.metrics?.imaging.algorithm.toUpperCase() ?? "STANDBY"}
        </span>
      </div>
      <div className="panel-body">
        <div className="sicd-controls-bar">
          <div className="sicd-mode-row" role="group" aria-label="Display mode">
            {COLOR_MODES.map((m) => {
              const disabled = m.id === "pauli" && !hasQuadPol;
              return (
                <button
                  key={m.id}
                  type="button"
                  className={`cmap-btn${effectiveColormap === m.id ? " active" : ""}`}
                  aria-pressed={effectiveColormap === m.id}
                  disabled={disabled}
                  title={disabled ? "Run with QUAD polarization to enable Pauli RGB" : undefined}
                  onClick={() => setColormap(m.id)}
                  data-testid={`mode-${m.id}`}
                >
                  {m.label}
                </button>
              );
            })}
          </div>
          <div className="sicd-sub-controls">
            <div className="db-range-wrap">
              <label className="db-range-label" htmlFor="db-range-slider">
                DR
              </label>
              <input
                id="db-range-slider"
                type="range"
                min={25}
                max={75}
                step={1}
                value={dbRange}
                disabled={effectiveColormap === "density"}
                aria-label="Dynamic range in dB"
                title={
                  effectiveColormap === "density"
                    ? "Density remap uses NGA Mangis scaling"
                    : "Adjust dynamic range (25–75 dB)"
                }
                className="range-slider"
                onChange={(e) => setDbRange(Number(e.target.value))}
                data-testid="db-range-slider"
              />
              <span className="db-range-value">{dbRange} dB</span>
            </div>
            <div className="zoom-group" role="group" aria-label="Image zoom level">
              {ZOOM_LEVELS.map((z) => (
                <button
                  key={z}
                  type="button"
                  className={`cmap-btn${zoom === z ? " active" : ""}`}
                  aria-pressed={zoom === z}
                  onClick={() => {
                    setZoom(z);
                    if (z === 1) setHoverInfo(null);
                  }}
                  data-testid={`zoom-${z}x`}
                >
                  {z}×
                </button>
              ))}
            </div>
          </div>
        </div>

        <div
          ref={stageRef}
          className={`sicd-stage${previewUrl && sicdGrid ? " inspectable" : ""}`}
          onMouseMove={previewUrl ? handleStageMouseMove : undefined}
          onMouseLeave={() => setHoverInfo(null)}
          data-testid="sicd-viewer"
        >
          {previewUrl ? (
            <>
              <img
                ref={imgRef}
                src={previewUrl}
                alt="Formed SICD magnitude preview"
                className="sicd-img"
                style={{
                  transform: zoom > 1 ? `scale(${zoom})` : undefined,
                  transformOrigin: hoverInfo && zoom > 1 ? `${hoverInfo.originX}% ${hoverInfo.originY}%` : "50% 50%",
                }}
                onLoad={(e) => {
                  setImgState({ url: previewUrl, status: "loaded" });
                  const stageEl = stageRef.current;
                  const imgEl = e.currentTarget;
                  if (stageEl) {
                    const sr = stageEl.getBoundingClientRect();
                    if (imgEl.naturalWidth > 0 && imgEl.naturalHeight > 0 && sr.height > 0) {
                      const natRatio = imgEl.naturalWidth / imgEl.naturalHeight;
                      const elRatio = sr.width / sr.height;
                      setUnzoomedWidthPx(natRatio > elRatio ? sr.width : sr.height * natRatio);
                    }
                  }
                }}
                onError={() => setImgState({ url: previewUrl, status: "error" })}
                data-testid="sicd-preview-img"
              />

              {previewStatus === "loading" && (
                <div className="sicd-state-badge">LOADING PREVIEW…</div>
              )}
              {previewStatus === "error" && (
                <div className="sicd-state-badge error" role="alert">
                  Failed to load SICD preview
                </div>
              )}

              <div className="sicd-axis-top-left">NEAR RG ↑</div>
              <div className="sicd-axis-bottom-left">FAR RG ↓</div>
              <div className="sicd-axis-bottom-center">AZIMUTH →</div>

              {scaleBar && (
                <div className="sicd-scalebar" aria-label={`Scale bar ${scaleBar.meters} meters`}>
                  <span className="sicd-scalebar-label">{scaleBar.meters} m</span>
                  <div className="sicd-scalebar-rule" style={{ width: `${scaleBar.widthPx.toFixed(0)}px` }} />
                </div>
              )}

              {isSequential ? (
                <div className="sicd-colorbar-wrap" aria-hidden="true">
                  <div className="sicd-colorbar-ticks">
                    <span>0 dB</span>
                    <span>-{(dbRange / 2).toFixed(1)} dB</span>
                    <span>-{dbRange} dB</span>
                  </div>
                  <div className={`sicd-colorbar ${effectiveColormap}`} />
                </div>
              ) : (
                rgbLegend && <div className="sicd-legend-pill">{rgbLegend}</div>
              )}

              {hoverInfo && (
                <>
                  <div className="sicd-crosshair-h" style={{ top: hoverInfo.yPx }} aria-hidden="true" />
                  <div className="sicd-crosshair-v" style={{ left: hoverInfo.xPx }} aria-hidden="true" />
                </>
              )}

              <div className="sicd-overlay-bl">
                {hoverInfo
                  ? `R ${hoverInfo.row} C ${hoverInfo.col} | ΔRG ${hoverInfo.dRgM >= 0 ? "+" : ""}${cleanZero(hoverInfo.dRgM).toFixed(2)} m ΔAZ ${hoverInfo.dAzM >= 0 ? "+" : ""}${cleanZero(hoverInfo.dAzM).toFixed(2)} m | ${cleanZero(hoverInfo.relDb).toFixed(1)} dB${hoverInfo.absDbsm !== null ? ` (${cleanZero(hoverInfo.absDbsm).toFixed(1)} dBsm)` : ""}`
                  : `${dbRange} dB dynamic range · ${
                      sicdShape ? `${sicdShape[0]}×${sicdShape[1]}` : "SICD"
                    } · ${effectiveColormap.toUpperCase()}`}
              </div>
            </>
          ) : (
            <div className="sicd-placeholder">
              <div className="mono" style={{ fontSize: 11, color: "#cbd5e1" }}>
                {runStatus && runStatus.state !== "error" && runStatus.state !== "done"
                  ? `FORMING IMAGE · ${runStatus.state.toUpperCase()}…`
                  : "AWAITING SIMULATION RUN"}
              </div>
              <div style={{ fontSize: 11 }}>
                Click <strong>Run Simulation</strong> to trace PO-SBR bounces, synthesize CPHD, and form a calibrated NGA SICD image.
              </div>
            </div>
          )}
        </div>

        <div className="section-divider">
          <div className="section-label">
            <div className="chart-tabs" role="tablist" aria-label="Diagnostic charts">
              <button
                type="button"
                role="tab"
                aria-selected={chartTab === "bounce"}
                className={`chart-tab${chartTab === "bounce" ? " active" : ""}`}
                onClick={() => setChartTab("bounce")}
                data-testid="tab-bounce-layers"
              >
                BOUNCE LAYERS
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={chartTab === "ipr"}
                className={`chart-tab${chartTab === "ipr" ? " active" : ""}`}
                onClick={() => setChartTab("ipr")}
                data-testid="tab-ipr-cuts"
              >
                IPR CUTS
              </button>
            </div>
            {chartTab === "bounce" && (
              <span className="mono" data-testid="bounce-peak-readout">
                {chartData &&
                chartData.isolatedPeakOrder !== null &&
                chartData.isolatedPeakDb !== null &&
                chartData.isolatedPeakRangeM !== null
                  ? `PEAK O${chartData.isolatedPeakOrder}: ${chartData.isolatedPeakDb.toFixed(2)} dBsm @ ${cleanZero(chartData.isolatedPeakRangeM).toFixed(2)} m`
                  : "NO ACTIVE LAYER"}
              </span>
            )}
          </div>

          {chartTab === "bounce" ? (
            <>
              <div className="bounce-toggles">
                {([1, 2, 3] as BounceOrder[]).map((order) => {
                  const layer = bounceLayers?.layers[String(order)];
                  const active = enabledOrders[order];
                  return (
                    <button
                      key={order}
                      type="button"
                      className={`bounce-toggle${active ? ` active-${order}` : ""}`}
                      onClick={() => toggleOrder(order)}
                      data-testid={`bounce-toggle-${order}`}
                      aria-pressed={active}
                    >
                      <div className="bounce-toggle-top">
                        <span>{ORDER_LABELS[order]}</span>
                        <span>{layer ? `${layer.event_count}` : "—"}</span>
                      </div>
                      <div className="bounce-toggle-val">
                        {layer
                          ? layer.event_count === 0
                            ? "NO RETURNS"
                            : `${layer.peak_power_dbsm.toFixed(2)} dBsm`
                          : "—"}
                      </div>
                    </button>
                  );
                })}
              </div>

              <div className="range-chart-box" data-testid="bounce-chart">
                {bounceLayersError ? (
                  <div
                    className="mono"
                    role="alert"
                    style={{
                      height: 128,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      fontSize: 10,
                      color: "#fecdd3",
                      textAlign: "center",
                      padding: 12,
                    }}
                  >
                    Bounce layers failed: {bounceLayersError}
                  </div>
                ) : chartData ? (
                  <svg
                    viewBox={`0 0 ${chartData.width} ${chartData.height}`}
                    width="100%"
                    height="128"
                    role="img"
                    aria-label="Isolated bounce-order range profile"
                  >
                    <text
                      x={chartData.padL}
                      y={10}
                      fill="#8f9bb3"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      dBsm
                    </text>
                    {[0, 0.5, 1].map((frac) => {
                      const y = chartData.padT + frac * chartData.plotH;
                      const val = chartData.yMax - frac * (chartData.yMax - chartData.yMin);
                      return (
                        <g key={frac}>
                          <line
                            x1={chartData.padL}
                            x2={chartData.width - chartData.padR}
                            y1={y}
                            y2={y}
                            stroke="rgba(148,163,184,0.16)"
                            strokeDasharray="3,3"
                          />
                          <text
                            x={chartData.padL - 5}
                            y={y + 3}
                            fill="#8f9bb3"
                            fontSize="10"
                            fontFamily="JetBrains Mono, monospace"
                            textAnchor="end"
                          >
                            {val.toFixed(0)}
                          </text>
                        </g>
                      );
                    })}
                    {chartData.scpX !== null && (
                      <line
                        x1={chartData.scpX}
                        x2={chartData.scpX}
                        y1={chartData.padT}
                        y2={chartData.padT + chartData.plotH}
                        stroke="rgba(241,245,249,0.35)"
                        strokeDasharray="4,3"
                      />
                    )}
                    {chartData.paths.map((p) => (
                      <g key={p.order}>
                        <path d={p.d} fill="none" stroke={p.color} strokeWidth="1.75" />
                        <circle cx={p.peakX} cy={p.peakY} r="3" fill={p.color} />
                      </g>
                    ))}
                    <text
                      x={chartData.padL}
                      y={chartData.height - 5}
                      fill="#8f9bb3"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {chartData.rMin.toFixed(2)} m
                    </text>
                    <text
                      x={chartData.padL + chartData.plotW / 2}
                      y={chartData.height - 5}
                      fill="#cbd5e1"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                      textAnchor="middle"
                    >
                      Relative Slant Range [m]
                    </text>
                    <text
                      x={chartData.width - chartData.padR}
                      y={chartData.height - 5}
                      fill="#8f9bb3"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                      textAnchor="end"
                    >
                      {chartData.rMax.toFixed(2)} m
                    </text>
                  </svg>
                ) : (
                  <div
                    className="mono"
                    style={{
                      height: 128,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      fontSize: 10,
                      color: "#8f9bb3",
                    }}
                  >
                    Bounce-order range profile renders after run completion
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="range-chart-box" data-testid="ipr-cuts-chart">
              {iprChartData ? (
                <>
                  <div className="chart-legend-row">
                    <span style={{ color: "#22d3ee" }}>━ Range</span>
                    <span style={{ color: "#f59e0b" }}>━ Azimuth</span>
                    <span style={{ color: "#8f9bb3" }}>┄ -3 dB / -13.26 dB</span>
                  </div>
                  <svg
                    viewBox={`0 0 ${iprChartData.width} ${iprChartData.height}`}
                    width="100%"
                    height="128"
                    role="img"
                    aria-label="Impulse response range and azimuth cuts"
                  >
                    <text
                      x={iprChartData.padL}
                      y={10}
                      fill="#8f9bb3"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      dB
                    </text>
                    {[0, -20, -40].map((tick) => {
                      const y = iprChartData.yOf(tick);
                      return (
                        <g key={tick}>
                          <line
                            x1={iprChartData.padL}
                            x2={iprChartData.width - iprChartData.padR}
                            y1={y}
                            y2={y}
                            stroke="rgba(148,163,184,0.14)"
                          />
                          <text
                            x={iprChartData.padL - 5}
                            y={y + 3}
                            fill="#8f9bb3"
                            fontSize="10"
                            fontFamily="JetBrains Mono, monospace"
                            textAnchor="end"
                          >
                            {tick}
                          </text>
                        </g>
                      );
                    })}
                    {[-3, -13.26].map((refDb) => {
                      const y = iprChartData.yOf(refDb);
                      return (
                        <g key={refDb}>
                          <line
                            x1={iprChartData.padL}
                            x2={iprChartData.width - iprChartData.padR}
                            y1={y}
                            y2={y}
                            stroke={refDb === -3 ? "rgba(34,211,238,0.45)" : "rgba(245,158,11,0.5)"}
                            strokeDasharray="4,3"
                          />
                        </g>
                      );
                    })}
                    {iprChartData.zeroX !== null && (
                      <line
                        x1={iprChartData.zeroX}
                        x2={iprChartData.zeroX}
                        y1={iprChartData.padT}
                        y2={iprChartData.padT + iprChartData.plotH}
                        stroke="rgba(241,245,249,0.3)"
                        strokeDasharray="4,3"
                      />
                    )}
                    {iprChartData.rangePath && (
                      <path
                        d={iprChartData.rangePath}
                        fill="none"
                        stroke="#22d3ee"
                        strokeWidth="1.75"
                        data-testid="ipr-range-curve"
                      />
                    )}
                    {iprChartData.azPath && (
                      <path
                        d={iprChartData.azPath}
                        fill="none"
                        stroke="#f59e0b"
                        strokeWidth="1.75"
                        data-testid="ipr-az-curve"
                      />
                    )}
                    <text
                      x={iprChartData.padL}
                      y={iprChartData.height - 5}
                      fill="#8f9bb3"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {iprChartData.xMin.toFixed(2)} m
                    </text>
                    <text
                      x={iprChartData.padL + iprChartData.plotW / 2}
                      y={iprChartData.height - 5}
                      fill="#cbd5e1"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                      textAnchor="middle"
                    >
                      Offset from Peak [m]
                    </text>
                    <text
                      x={iprChartData.width - iprChartData.padR}
                      y={iprChartData.height - 5}
                      fill="#8f9bb3"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                      textAnchor="end"
                    >
                      {iprChartData.xMax.toFixed(2)} m
                    </text>
                  </svg>
                </>
              ) : (
                <div
                  className="mono"
                  style={{
                    height: 128,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontSize: 10,
                    color: "#8f9bb3",
                  }}
                >
                  IPR range/azimuth cuts render after run completion
                </div>
              )}
            </div>
          )}
        </div>

        <div className="section-divider" data-testid="ipr-metrics-panel">
          <div className="section-label">
            <span>Impulse Response (IPR) Metrics</span>
            <span className="mono">{displayPol}</span>
          </div>
          <div className="metrics-grid">
            <div className="metric-card">
              <div className="metric-label">Range Res</div>
              <div className="metric-value" data-testid="metric-range-res">
                {fmt2(ipr?.range_res_m)}
                <span className="metric-unit">m</span>
              </div>
              {geom && (
                <div className="metric-sub" style={{ color: "#cbd5e1" }}>
                  theory {fmt2(geom.theoretical_range_res_m)} m
                </div>
              )}
            </div>
            <div className="metric-card">
              <div className="metric-label">Azimuth Res</div>
              <div className="metric-value" data-testid="metric-az-res">
                {fmt2(ipr?.cross_range_res_m)}
                <span className="metric-unit">m</span>
              </div>
              {geom && (
                <div className="metric-sub" style={{ color: "#cbd5e1" }}>
                  theory {fmt2(geom.theoretical_az_res_m)} m
                </div>
              )}
            </div>
            <div className="metric-card">
              <div className="metric-label">Peak Error</div>
              <div className="metric-value" data-testid="metric-peak-err">
                {peakErrDisplay.text}
                <span className="metric-unit">{peakErrDisplay.unit}</span>
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">PSLR</div>
              <div className="metric-value" data-testid="metric-pslr">
                {fmt2(ipr?.pslr_db)}
                <span className="metric-unit">dB</span>
              </div>
              {ipr && (
                <div className="metric-sub" style={{ color: "#cbd5e1" }}>
                  R {fmt2(ipr.pslr_range_db)} · A {fmt2(ipr.pslr_az_db)}
                </div>
              )}
            </div>
            <div className="metric-card">
              <div className="metric-label">ISLR 2D</div>
              <div className="metric-value" data-testid="metric-islr">
                {fmt2(ipr?.islr_2d_db)}
                <span className="metric-unit">dB</span>
              </div>
              {ipr && (
                <div className="metric-sub" style={{ color: "#cbd5e1" }}>
                  R {fmt2(ipr.islr_range_db)} · A {fmt2(ipr.islr_az_db)}
                </div>
              )}
            </div>
            <div className="metric-card highlight">
              <div className="metric-label">RCS Meas</div>
              <div className="metric-value" data-testid="metric-rcs">
                {fmt2(ipr?.rcs_meas_dbsm)}
                <span className="metric-unit">dBsm</span>
              </div>
              {ipr?.rcs_expected_dbsm !== null && ipr?.rcs_expected_dbsm !== undefined ? (
                <div className="metric-sub" data-testid="metric-rcs-err">
                  exp {fmt2(ipr.rcs_expected_dbsm)}
                  {ipr.rcs_error_db !== null && ipr.rcs_error_db !== undefined
                    ? ` · ${ipr.rcs_error_db >= 0 ? "+" : ""}${fmt2(ipr.rcs_error_db)}`
                    : ""}
                </div>
              ) : (
                ipr?.rcs_error_db !== null &&
                ipr?.rcs_error_db !== undefined && (
                  <div className="metric-sub" data-testid="metric-rcs-err">
                    err {ipr.rcs_error_db >= 0 ? "+" : ""}
                    {fmt2(ipr.rcs_error_db)} dB
                  </div>
                )
              )}
            </div>
          </div>

          <div className="rgiqe-strip" data-testid="rgiqe-geometry-strip">
            <div className="rgiqe-item">
              <span className="rgiqe-k">RNIIRS</span>
              <span className="rgiqe-v">
                {rgiqe?.predicted_rniirs !== null &&
                rgiqe?.predicted_rniirs !== undefined &&
                Number.isFinite(rgiqe.predicted_rniirs)
                  ? rgiqe.predicted_rniirs.toFixed(2)
                  : "—"}
              </span>
            </div>
            <div className="rgiqe-item">
              <span className="rgiqe-k">GRAZE</span>
              <span className="rgiqe-v">
                {geom?.grazing_deg !== null &&
                geom?.grazing_deg !== undefined &&
                Number.isFinite(geom.grazing_deg)
                  ? `${geom.grazing_deg.toFixed(1)}°`
                  : "—"}
              </span>
            </div>
            <div className="rgiqe-item">
              <span className="rgiqe-k">SQUINT</span>
              <span className="rgiqe-v">
                {geom?.squint_deg !== null &&
                geom?.squint_deg !== undefined &&
                Number.isFinite(geom.squint_deg)
                  ? `${cleanZero(geom.squint_deg).toFixed(1)}°`
                  : "—"}
              </span>
            </div>
            <div className="rgiqe-item">
              <span className="rgiqe-k">SNR</span>
              <span className="rgiqe-v">
                {rgiqe?.snr_db !== null &&
                rgiqe?.snr_db !== undefined &&
                Number.isFinite(rgiqe.snr_db)
                  ? `${rgiqe.snr_db.toFixed(1)} dB`
                  : "—"}
              </span>
            </div>
            {autofocus && (
              <div className="rgiqe-item">
                <span className="rgiqe-k">AF RMS</span>
                <span className="rgiqe-v">
                  {autofocus.phase_error_rms_rad !== null &&
                  autofocus.phase_error_rms_rad !== undefined &&
                  Number.isFinite(autofocus.phase_error_rms_rad)
                    ? `${autofocus.phase_error_rms_rad.toFixed(3)} rad`
                    : "—"}
                </span>
              </div>
            )}
          </div>

          <div className="timing-footer">
            <span>TRAJ {fmt2(timing.trajectory)}s</span>
            <span>TRACE {fmt2(timing.trace)}s</span>
            <span>RF {fmt2(timing.rf_cphd)}s</span>
            <span>IMG {fmt2(timing.imaging_sicd)}s</span>
            <span>TOTAL {fmt2(timing.total)}s</span>
          </div>
        </div>
      </div>
    </section>
  );
}
