import type { BenchmarkResponse, Health, Job, JobList, JobsSummary, Method } from "./types";

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "/api/v1";

export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function readError(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) {
        return detail.map((d: { msg?: string }) => d.msg ?? "Invalid value").join("; ");
      }
    }
  } catch {
    /* body was not JSON */
  }
  return `Request failed (${response.status})`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError(0, "Cannot reach the server. Check that the backend is running.");
  }
  if (!response.ok) throw new ApiError(response.status, await readError(response));
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export interface CreateJobInput {
  file: File;
  method: string;
  params: Record<string, number | null>;
  runDetection: boolean;
}

export const api = {
  health: () => request<Health>("/health"),
  methods: () => request<Method[]>("/methods"),
  benchmark: () => request<BenchmarkResponse>("/metrics/benchmark"),
  summary: () => request<JobsSummary>("/metrics/summary"),
  getJob: (id: string) => request<Job>(`/jobs/${id}`),
  listJobs: (query: { limit: number; offset: number; method?: string; status?: string }) => {
    const search = new URLSearchParams({ limit: String(query.limit), offset: String(query.offset) });
    if (query.method) search.set("method", query.method);
    if (query.status) search.set("status", query.status);
    return request<JobList>(`/jobs?${search.toString()}`);
  },
  createJob: ({ file, method, params, runDetection }: CreateJobInput) => {
    const form = new FormData();
    form.set("file", file);
    form.set("method", method);
    form.set("params", JSON.stringify(Object.fromEntries(Object.entries(params).filter(([, v]) => v !== null))));
    form.set("run_detection", String(runDetection));
    return request<Job>("/jobs", { method: "POST", body: form });
  },
  deleteJob: (id: string) => request<void>(`/jobs/${id}`, { method: "DELETE" }),
};
