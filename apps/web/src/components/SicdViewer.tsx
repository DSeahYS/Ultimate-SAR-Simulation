import { useMemo, useState } from "react";
import type { BounceLayersResponse, BounceOrder, RunStatusResponse } from "../types";

interface SicdViewerProps {
  runId: string | null;
  runStatus: RunStatusResponse | null;
  bounceLayers: BounceLayersResponse | null;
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

function fmt2(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(2);
}

export function SicdViewer({ runId, runStatus, bounceLayers }: SicdViewerProps) {
  const [colormap, setColormap] = useState<"inferno" | "gray">("inferno");
  const [enabledOrders, setEnabledOrders] = useState<Record<BounceOrder, boolean>>({
    1: true,
    2: true,
    3: true,
  });

  const toggleOrder = (order: BounceOrder) => {
    setEnabledOrders((prev) => ({ ...prev, [order]: !prev[order] }));
  };

  const previewUrl =
    runId && runStatus?.has_sicd_preview
      ? `/api/runs/${encodeURIComponent(runId)}/sicd-preview?colormap=${colormap}&size=1024&db_range=45`
      : null;

  const ipr = runStatus?.metrics?.ipr ?? null;
  const timing = runStatus?.metrics?.timing_s ?? runStatus?.stage_timings_s ?? {};

  const chartData = useMemo(() => {
    if (!bounceLayers || bounceLayers.range_axis_m.length === 0) return null;
    const axis = bounceLayers.range_axis_m;
    const rMin = axis[0] ?? -1;
    const rMax = axis[axis.length - 1] ?? 1;
    const rSpan = Math.max(rMax - rMin, 1e-6);

    const activeOrders = ([1, 2, 3] as BounceOrder[]).filter((o) => enabledOrders[o]);
    let yMax = -80;
    let yMin = -90;
    let isolatedPeakDb: number | null = null;
    let isolatedPeakOrder: BounceOrder | null = null;
    let isolatedPeakRangeM: number | null = null;

    const allVals: number[] = [];
    for (const o of activeOrders) {
      const layer = bounceLayers.layers[String(o)];
      if (!layer) continue;
      if (isolatedPeakDb === null || layer.peak_power_dbsm > isolatedPeakDb) {
        isolatedPeakDb = layer.peak_power_dbsm;
        isolatedPeakOrder = o;
        isolatedPeakRangeM = layer.peak_range_m;
      }
      for (const v of layer.power_dbsm) {
        if (Number.isFinite(v)) allVals.push(v);
      }
    }

    if (allVals.length > 0) {
      const maxV = Math.max(...allVals);
      yMax = Math.ceil((maxV + 4) / 5) * 5;
      yMin = Math.max(-120, yMax - 60);
    } else {
      yMax = 10;
      yMin = -50;
    }
    const ySpan = Math.max(yMax - yMin, 1);

    const width = 388;
    const height = 112;
    const padL = 34;
    const padR = 8;
    const padT = 8;
    const padB = 20;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const xOf = (r: number) => padL + ((r - rMin) / rSpan) * plotW;
    const yOf = (db: number) => padT + (1 - Math.max(0, Math.min(1, (db - yMin) / ySpan))) * plotH;

    const paths = activeOrders
      .map((order) => {
        const layer = bounceLayers.layers[String(order)];
        if (!layer) return null;
        const coords = layer.power_dbsm.map((v, i) => {
          const r = axis[i] ?? rMin;
          return `${i === 0 ? "M" : "L"}${xOf(r).toFixed(1)},${yOf(v).toFixed(1)}`;
        });
        const peakX = xOf(layer.peak_range_m);
        const peakY = yOf(layer.peak_power_dbsm);
        return {
          order,
          color: ORDER_COLORS[order],
          d: coords.join(" "),
          peakX,
          peakY,
          peakDb: layer.peak_power_dbsm,
          peakRangeM: layer.peak_range_m,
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
      paths,
      isolatedPeakDb,
      isolatedPeakOrder,
      isolatedPeakRangeM,
    };
  }, [bounceLayers, enabledOrders]);

  return (
    <section className="panel">
      <div className="panel-header">
        <span className="panel-title">SICD Product &amp; IPR Telemetry</span>
        <span className="panel-tag">
          {runStatus?.metrics?.imaging.algorithm.toUpperCase() ?? "STANDBY"}
        </span>
      </div>
      <div className="panel-body">
        <div className="sicd-stage" data-testid="sicd-viewer">
          {previewUrl ? (
            <>
              <img
                src={previewUrl}
                alt="Formed SICD magnitude preview"
                className="sicd-img"
                data-testid="sicd-preview-img"
              />
              <div className="sicd-overlay-tl">
                <button
                  type="button"
                  className={`cmap-btn${colormap === "inferno" ? " active" : ""}`}
                  onClick={() => setColormap("inferno")}
                >
                  INFERNO
                </button>
                <button
                  type="button"
                  className={`cmap-btn${colormap === "gray" ? " active" : ""}`}
                  onClick={() => setColormap("gray")}
                >
                  GRAY
                </button>
              </div>
              <div className={`sicd-colorbar ${colormap}`} aria-hidden="true" />
              <div className="sicd-overlay-bl">
                45 dB dynamic range ·{" "}
                {runStatus?.metrics?.imaging.sicd_shape
                  ? `${runStatus.metrics.imaging.sicd_shape[0]}×${runStatus.metrics.imaging.sicd_shape[1]}`
                  : "SICD"}
              </div>
            </>
          ) : (
            <div className="sicd-placeholder">
              <div className="mono" style={{ fontSize: 11, color: "#a1a1aa" }}>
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
            <span>Bounce Layer Range Profile</span>
            <span className="mono" data-testid="bounce-peak-readout">
              {chartData && chartData.isolatedPeakOrder !== null && chartData.isolatedPeakDb !== null
                ? `PEAK O${chartData.isolatedPeakOrder}: ${chartData.isolatedPeakDb.toFixed(2)} dBsm @ ${chartData.isolatedPeakRangeM?.toFixed(2)} m`
                : "NO ACTIVE LAYER"}
            </span>
          </div>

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
                    <span style={{ opacity: 0.78 }}>{layer ? `${layer.event_count}` : "—"}</span>
                  </div>
                  <div className="bounce-toggle-val">
                    {layer ? `${layer.peak_power_dbsm.toFixed(2)} dBsm` : "—"}
                  </div>
                </button>
              );
            })}
          </div>

          <div className="range-chart-box" data-testid="bounce-chart">
            {chartData ? (
              <svg
                viewBox={`0 0 ${chartData.width} ${chartData.height}`}
                width="100%"
                height="112"
                role="img"
                aria-label="Isolated bounce-order range profile"
              >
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
                        stroke="rgba(255,255,255,0.08)"
                        strokeDasharray="3,3"
                      />
                      <text
                        x={chartData.padL - 4}
                        y={y + 3}
                        fill="#71717a"
                        fontSize="8.5"
                        fontFamily="JetBrains Mono, monospace"
                        textAnchor="end"
                      >
                        {val.toFixed(0)}
                      </text>
                    </g>
                  );
                })}
                {chartData.paths.map((p) => (
                  <g key={p.order}>
                    <path d={p.d} fill="none" stroke={p.color} strokeWidth="1.75" />
                    <circle cx={p.peakX} cy={p.peakY} r="3" fill={p.color} />
                  </g>
                ))}
                <text
                  x={chartData.padL}
                  y={chartData.height - 4}
                  fill="#71717a"
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {chartData.rMin.toFixed(2)} m
                </text>
                <text
                  x={chartData.padL + chartData.plotW / 2}
                  y={chartData.height - 4}
                  fill="#a1a1aa"
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                  textAnchor="middle"
                >
                  Relative Slant Range [m]
                </text>
                <text
                  x={chartData.width - chartData.padR}
                  y={chartData.height - 4}
                  fill="#71717a"
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                  textAnchor="end"
                >
                  {chartData.rMax.toFixed(2)} m
                </text>
              </svg>
            ) : (
              <div
                className="mono"
                style={{ height: 112, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 10, color: "#71717a" }}
              >
                Bounce-order range profile renders after run completion
              </div>
            )}
          </div>
        </div>

        <div className="section-divider" data-testid="ipr-metrics-panel">
          <div className="section-label">
            <span>Impulse Response (IPR) Metrics</span>
            <span className="mono">{runStatus?.metrics?.polarization ?? "HH"}</span>
          </div>
          <div className="metrics-grid">
            <div className="metric-card">
              <div className="metric-label">Range Res</div>
              <div className="metric-value" data-testid="metric-range-res">
                {fmt2(ipr?.range_res_m)}
                <span className="metric-unit">m</span>
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Azimuth Res</div>
              <div className="metric-value" data-testid="metric-az-res">
                {fmt2(ipr?.cross_range_res_m)}
                <span className="metric-unit">m</span>
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Peak Error</div>
              <div className="metric-value" data-testid="metric-peak-err">
                {fmt2(ipr?.peak_error_m)}
                <span className="metric-unit">m</span>
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">PSLR</div>
              <div className="metric-value" data-testid="metric-pslr">
                {fmt2(ipr?.pslr_db)}
                <span className="metric-unit">dB</span>
              </div>
              {ipr && (
                <div className="metric-sub" style={{ color: "#a1a1aa" }}>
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
            </div>
            <div className="metric-card highlight">
              <div className="metric-label">RCS Meas</div>
              <div className="metric-value" data-testid="metric-rcs">
                {fmt2(ipr?.rcs_meas_dbsm)}
                <span className="metric-unit">dBsm</span>
              </div>
              {ipr?.rcs_error_db !== null && ipr?.rcs_error_db !== undefined && (
                <div className="metric-sub" data-testid="metric-rcs-err">
                  err {ipr.rcs_error_db >= 0 ? "+" : ""}
                  {fmt2(ipr.rcs_error_db)} dB
                </div>
              )}
            </div>
          </div>

          <div className="timing-footer">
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
