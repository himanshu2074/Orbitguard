import {
  ActivityItem,
  EsaEncounterResponse,
  EventDetailResponse,
  HealthResponse,
  ManoeuvreOptimizeResult,
  PaginatedEventsResponse,
  PerformanceSummaryResponse,
  PredictionResult,
  ScenarioConstraints,
  ScenarioSummary,
  SimulationResult,
} from "../types/system";

const API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "https://orbitguard-e0sy.onrender.com";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export interface EventQueryParams {
  page?: number;
  page_size?: number;
  search?: string;
  partition?: "" | "train" | "test";
  object_type?: string;
  risk_category?: "" | "Low" | "Moderate" | "High" | "Critical";
  eligible_h2_only?: boolean;
  sort_by?: string;
  sort_dir?: "asc" | "desc";
}

export const apiClient = {
  baseUrl: API_BASE,
  getHealth: () => requestJson<HealthResponse>("/api/health"),
  logActivity: (action_type: string, summary: string, metadata: Record<string, unknown> = {}) =>
    requestJson<ActivityItem>("/api/activity", {
      method: "POST",
      body: JSON.stringify({ action_type, summary, metadata }),
    }),

  listEvents: (params: EventQueryParams = {}) => {
    const qs = new URLSearchParams();
    if (params.page) qs.set("page", String(params.page));
    if (params.page_size) qs.set("page_size", String(params.page_size));
    if (params.search) qs.set("search", params.search);
    if (params.partition) qs.set("partition", params.partition);
    if (params.object_type) qs.set("object_type", params.object_type);
    if (params.risk_category) qs.set("risk_category", params.risk_category);
    if (params.eligible_h2_only) qs.set("eligible_h2_only", "true");
    if (params.sort_by) qs.set("sort_by", params.sort_by);
    if (params.sort_dir) qs.set("sort_dir", params.sort_dir);
    return requestJson<PaginatedEventsResponse>(`/api/events?${qs.toString()}`);
  },
  getEventDetail: (eventUid: string) =>
    requestJson<EventDetailResponse>(`/api/events/${encodeURIComponent(eventUid)}`),

  listModels: () =>
    requestJson<{
      feature_schema_version: string;
      models: Array<{
        model_name: "xgboost" | "lstm" | "transformer";
        available: boolean;
        active_version: string | null;
        versions: string[];
      }>;
    }>("/api/models"),

  predictEvent: (payload: {
    event_uid: string;
    model_name: "xgboost" | "lstm" | "transformer";
    horizon_days: number;
  }) =>
    requestJson<PredictionResult>("/api/predictions", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getPredictionHistory: (limit = 20) =>
    requestJson<
      Array<{
        id: number;
        event_uid: string;
        model_name: string;
        model_version: string;
        horizon_days: number;
        predicted_risk: number;
        actual_final_risk: number | null;
        prediction_error: number | null;
        created_at: string;
      }>
    >(`/api/predictions/history?limit=${limit}`),

  listScenarios: () => requestJson<ScenarioSummary[]>("/api/simulation/scenarios"),
  runSimulation: (payload: { scenario_id: string; include_j2?: boolean }) =>
    requestJson<SimulationResult>("/api/simulation/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getEsaEncounter: (eventUid: string) =>
    requestJson<EsaEncounterResponse>(`/api/simulation/esa-encounter/${encodeURIComponent(eventUid)}`),

  optimizeManoeuvre: (payload: {
    scenario_id: string;
    include_j2?: boolean;
    constraints?: Partial<ScenarioConstraints>;
    weights?: { risk_weight: number; fuel_weight: number; deviation_weight: number };
  }) =>
    requestJson<ManoeuvreOptimizeResult>("/api/manoeuvres/optimize", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getPerformanceSummary: () =>
    requestJson<PerformanceSummaryResponse>("/api/performance/summary"),
  triggerTraining: (models: Array<"xgboost" | "lstm" | "transformer">, epochs = 18) =>
    requestJson<{ job_id: string; status: string; models: string[] }>("/api/models/train", {
      method: "POST",
      body: JSON.stringify({ models, epochs, seed: 42 }),
    }),
  getTrainingStatus: (jobId: string) =>
    requestJson<{
      job_id: string;
      status: "queued" | "running" | "completed" | "failed";
      progress_message: string | null;
      error_message: string | null;
    }>(`/api/models/train/${encodeURIComponent(jobId)}`),
};
