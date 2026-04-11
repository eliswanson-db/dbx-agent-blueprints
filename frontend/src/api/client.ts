/**
 * Typed fetch helpers for AgentBench backend. All paths are proxied to `/api/*`.
 */

const API_BASE = "/api";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...init?.headers,
    },
  });
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`${res.status} ${res.statusText}: ${text}`);
  }
  return res.json() as Promise<T>;
}

// --- Types ---

export type Approach = {
  id: string;
  short_id: string;
  name: string;
  category?: string;
  description?: string;
  teaching_point?: string;
  deployed?: boolean;
};

export type ChatResponse = {
  answer: string;
  approach: string;
  trace_id?: string;
  latency_ms?: number;
  metadata?: Record<string, unknown>;
};

export type BenchmarkJobStatus = {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed" | "not_found";
  progress?: number;
  message?: string;
};

export type BenchmarkResultRow = {
  approach: string;
  tier: string;
  scorer: string;
  score: number;
  run_id: string;
};

export type TraceSummary = {
  trace_id: string;
  name?: string;
  status?: string;
  start_time_ms?: number;
  duration_ms?: number;
};

export type TraceDetail = {
  trace_id: string;
  spans: TraceSpan[];
};

export type TraceSpan = {
  span_id: string;
  name: string;
  attributes?: Record<string, unknown>;
  children?: TraceSpan[];
};

export type EvalQuestion = {
  question_id: string;
  tier: string;
  question: string;
  expected_facts?: string[];
  ground_truth_sql?: string;
  source_tables?: string[];
  difficulty_notes?: string;
  question_style?: string;
  original_template?: string;
};

export type EvalScore = {
  approach: string;
  tier: string;
  scorer: string;
  score: number;
};

export type TraceListFilters = {
  status?: string;
  approach?: string;
  max_results?: number;
};

// --- API ---

export function fetchApproaches(): Promise<Approach[]> {
  return apiFetch<Approach[]>("/approaches");
}

export function sendChat(
  approach: string,
  question: string,
): Promise<ChatResponse> {
  return apiFetch<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify({ approach, question }),
  });
}

export function runBenchmark(
  approaches: string[],
  datasetVersion: string,
  tiers?: string[],
): Promise<BenchmarkJobStatus> {
  return apiFetch<BenchmarkJobStatus>("/benchmark/run", {
    method: "POST",
    body: JSON.stringify({ approaches, dataset_version: datasetVersion, tiers }),
  });
}

export function getBenchmarkStatus(jobId: string): Promise<BenchmarkJobStatus> {
  return apiFetch<BenchmarkJobStatus>(`/benchmark/status/${encodeURIComponent(jobId)}`);
}

export function getBenchmarkResults(
  runId?: string,
): Promise<BenchmarkResultRow[]> {
  const q = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
  return apiFetch<BenchmarkResultRow[]>(`/benchmark/results${q}`);
}

export function getTraces(filters?: TraceListFilters): Promise<TraceSummary[]> {
  const params = new URLSearchParams();
  if (filters?.status) params.set("status", filters.status);
  if (filters?.approach) params.set("approach", filters.approach);
  if (filters?.max_results != null)
    params.set("max_results", String(filters.max_results));
  const q = params.toString();
  return apiFetch<TraceSummary[]>(`/traces${q ? `?${q}` : ""}`);
}

export function getTrace(traceId: string): Promise<TraceDetail> {
  return apiFetch<TraceDetail>(`/traces/${encodeURIComponent(traceId)}`);
}

export function getEvalDataset(tier?: string): Promise<EvalQuestion[]> {
  const q = tier ? `?tier=${encodeURIComponent(tier)}` : "";
  return apiFetch<EvalQuestion[]>(`/eval/dataset${q}`);
}

export type MlflowUiConfig = {
  databricks_host: string;
  experiments_base: string;
  default_experiment_path: string;
  default_experiment_url: string;
  traces_base: string;
};

export function fetchMlflowConfig(): Promise<MlflowUiConfig> {
  return apiFetch<MlflowUiConfig>("/config/mlflow");
}

export function getEvalScores(
  approach?: string,
  tier?: string,
): Promise<EvalScore[]> {
  const params = new URLSearchParams();
  if (approach) params.set("approach", approach);
  if (tier) params.set("tier", tier);
  const q = params.toString();
  return apiFetch<EvalScore[]>(`/eval/scores${q ? `?${q}` : ""}`);
}
