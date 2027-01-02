import type {
  BounceLayersResponse,
  HealthInfo,
  RunStatusResponse,
  ScenarioPreset,
  SceneMeshData,
  SicdGridData,
  SimulationOptions,
  ValidationFieldError,
} from "./types";

export class ApiHttpError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiHttpError";
    this.status = status;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asString(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function asNumber(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

async function parseJsonSafe(res: Response): Promise<unknown> {
  const text = await res.text();
  if (!text.trim()) {
    if (!res.ok) {
      throw new ApiHttpError(res.status, `HTTP ${res.status} ${res.statusText || "Error"}`);
    }
    return null;
  }
  try {
    return JSON.parse(text) as unknown;
  } catch {
    throw new ApiHttpError(
      res.status,
      `HTTP ${res.status} ${res.statusText || "Error"}: unexpected non-JSON response`,
    );
  }
}

function parseFieldErrors(raw: unknown, fallbackStatus?: number): ValidationFieldError[] {
  if (isRecord(raw) && Array.isArray(raw.errors)) {
    const out: ValidationFieldError[] = [];
    for (const item of raw.errors) {
      if (isRecord(item)) {
        out.push({
          field: asString(item.field, "scenario"),
          message: asString(item.message, "Invalid value"),
        });
      }
    }
    if (out.length > 0) return out;
  }
  if (isRecord(raw) && typeof raw.detail === "string" && raw.detail.trim()) {
    return [{ field: "scenario", message: raw.detail }];
  }
  const suffix = fallbackStatus ? ` (HTTP ${fallbackStatus})` : "";
  return [{ field: "scenario", message: `Validation failed${suffix}` }];
}

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch("/api/health");
  if (!res.ok) {
    throw new ApiHttpError(res.status, `Health check failed (${res.status})`);
  }
  const raw = await parseJsonSafe(res);
  if (!isRecord(raw)) {
    throw new Error("Invalid health payload");
  }
  const backendsRaw = isRecord(raw.backends) ? raw.backends : {};
  const backends: Record<string, string> = {};
  for (const [k, v] of Object.entries(backendsRaw)) {
    if (typeof v === "string") {
      backends[k] = v;
    }
  }
  const isceRaw = isRecord(raw.isce3_env) ? raw.isce3_env : {};
  return {
    status: asString(raw.status, "unknown"),
    python: asString(raw.python),
    gpu: asString(raw.gpu, "UNKNOWN"),
    backends,
    isce3_env: {
      available: Boolean(isceRaw.available),
      version: typeof isceRaw.version === "string" ? isceRaw.version : null,
      has_cuda: Boolean(isceRaw.has_cuda),
      cuda_usable: Boolean(isceRaw.cuda_usable),
      export_control: asString(isceRaw.export_control, "US EAR99 NLR"),
    },
  };
}

export async function fetchScenarios(): Promise<ScenarioPreset[]> {
  const res = await fetch("/api/scenarios");
  if (!res.ok) {
    throw new ApiHttpError(res.status, `Failed to load scenarios (${res.status})`);
  }
  const raw = await parseJsonSafe(res);
  if (!isRecord(raw) || !Array.isArray(raw.scenarios)) {
    throw new Error("Invalid scenarios response");
  }
  return raw.scenarios as ScenarioPreset[];
}

export async function fetchSceneMesh(name: string): Promise<SceneMeshData> {
  const res = await fetch(`/api/scenes/${encodeURIComponent(name)}`);
  if (!res.ok) {
    throw new ApiHttpError(res.status, `Failed to load scene '${name}' (${res.status})`);
  }
  const raw = await parseJsonSafe(res);
  if (!isRecord(raw) || !Array.isArray(raw.vertices) || !Array.isArray(raw.faces)) {
    throw new Error("Invalid scene mesh payload");
  }
  return raw as unknown as SceneMeshData;
}

export async function fetchCompositeSceneMesh(presetId: string): Promise<SceneMeshData> {
  const res = await fetch(`/api/scenarios/${encodeURIComponent(presetId)}/scene-mesh`);
  if (!res.ok) {
    throw new ApiHttpError(res.status, `Failed to load composite mesh '${presetId}' (${res.status})`);
  }
  const raw = await parseJsonSafe(res);
  if (!isRecord(raw) || !Array.isArray(raw.vertices) || !Array.isArray(raw.faces)) {
    throw new Error("Invalid composite scene mesh payload");
  }
  return raw as unknown as SceneMeshData;
}

export type ValidateApiResult =
  | { ok: true; scenario: Record<string, unknown> }
  | { ok: false; errors: ValidationFieldError[] };

export async function validateScenarioPayload(
  payload: Record<string, unknown>,
): Promise<ValidateApiResult> {
  const res = await fetch("/api/scenarios/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario: payload, check_paths: true }),
  });
  const raw = await parseJsonSafe(res);
  if (res.ok && isRecord(raw) && raw.valid === true && isRecord(raw.scenario)) {
    return { ok: true, scenario: raw.scenario };
  }
  return { ok: false, errors: parseFieldErrors(raw, res.status) };
}

export type StartRunResult =
  | { ok: true; runId: string }
  | { ok: false; errors: ValidationFieldError[] };

export async function startSimulationRun(
  scenarioPayload: Record<string, unknown>,
  options?: SimulationOptions,
): Promise<StartRunResult> {
  const body = options
    ? { scenario: scenarioPayload, options }
    : { scenario: scenarioPayload };
  const res = await fetch("/api/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const raw = await parseJsonSafe(res);
  if (res.ok && isRecord(raw) && typeof raw.run_id === "string") {
    return { ok: true, runId: raw.run_id };
  }
  return { ok: false, errors: parseFieldErrors(raw, res.status) };
}

export async function fetchRunStatus(runId: string): Promise<RunStatusResponse> {
  const res = await fetch(`/api/runs/${encodeURIComponent(runId)}`);
  if (!res.ok) {
    throw new ApiHttpError(res.status, `Failed to fetch run status (${res.status})`);
  }
  const raw = await parseJsonSafe(res);
  if (!isRecord(raw)) {
    throw new Error("Invalid run status payload");
  }
  return {
    run_id: asString(raw.run_id, runId),
    state: asString(raw.state, "queued") as RunStatusResponse["state"],
    elapsed_s: asNumber(raw.elapsed_s),
    stage_timings_s: isRecord(raw.stage_timings_s)
      ? (raw.stage_timings_s as Record<string, number>)
      : {},
    bounce_counts: isRecord(raw.bounce_counts)
      ? (raw.bounce_counts as Record<string, number>)
      : {},
    metrics: isRecord(raw.metrics) ? (raw.metrics as unknown as RunStatusResponse["metrics"]) : null,
    error: typeof raw.error === "string" ? raw.error : null,
    has_sicd_preview: Boolean(raw.has_sicd_preview),
    has_bounce_layers: Boolean(raw.has_bounce_layers),
    has_quad_pol: Boolean(raw.has_quad_pol),
  };
}

export async function fetchBounceLayers(runId: string): Promise<BounceLayersResponse> {
  const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/bounce-layers`);
  if (!res.ok) {
    throw new ApiHttpError(res.status, `Failed to fetch bounce layers (${res.status})`);
  }
  const raw = await parseJsonSafe(res);
  if (!isRecord(raw) || !isRecord(raw.layers) || !Array.isArray(raw.range_axis_m)) {
    throw new Error("Invalid bounce layers payload");
  }
  return raw as unknown as BounceLayersResponse;
}

export async function fetchSicdGrid(runId: string): Promise<SicdGridData> {
  const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/sicd-grid`);
  if (!res.ok) {
    throw new ApiHttpError(res.status, `Failed to fetch SICD grid (${res.status})`);
  }
  const raw = await parseJsonSafe(res);
  if (
    !isRecord(raw) ||
    !Array.isArray(raw.shape) ||
    !Array.isArray(raw.grid_shape) ||
    !Array.isArray(raw.db_rel_x10)
  ) {
    throw new Error("Invalid SICD grid payload");
  }
  return raw as unknown as SicdGridData;
}
