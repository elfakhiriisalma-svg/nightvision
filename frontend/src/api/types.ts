// Mirrors the backend schemas (backend/app/schemas). Keep both in sync.

export type JobStatus = "pending" | "running" | "done" | "failed";

export interface ImageStats {
  mean_luminance: number;
  contrast: number;
  saturation_ratio: number;
}

export interface DetectedObject {
  label: string;
  score: number;
  /** [x1, y1, x2, y2] in pixels of the processed image. */
  box: [number, number, number, number];
}

export type DetectionResult =
  | {
      status: "ok";
      before: DetectedObject[];
      after: DetectedObject[];
      summary: { before_count: number; after_count: number };
    }
  | { status: "unavailable" | "disabled" | "error"; message: string };

export interface Job {
  id: string;
  status: JobStatus;
  method: string;
  params: Record<string, number | null>;
  run_detection: boolean;
  original_name: string;
  width: number;
  height: number;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  duration_ms: number | null;
  stats_before: ImageStats | null;
  stats_after: ImageStats | null;
  method_info: Record<string, unknown> | null;
  detection: DetectionResult | null;
  error: string | null;
  original_url: string | null;
  enhanced_url: string | null;
}

export interface JobList {
  items: Job[];
  total: number;
  limit: number;
  offset: number;
}

export interface ParamSpec {
  name: string;
  label: string;
  type: "float" | "int";
  default: number | null;
  minimum: number;
  maximum: number;
  step: number;
  description: string;
}

export interface Method {
  id: string;
  label: string;
  family: "classical" | "diffusion";
  description: string;
  available: boolean;
  unavailable_reason: string | null;
  params: ParamSpec[];
}

export interface BenchmarkEntry {
  method: string;
  label: string;
  family: "reference" | "classical" | "diffusion";
  psnr: number;
  ssim: number;
  lpips: number | null;
  inference_ms: number;
  n_images: number;
  map: number | null;
  map_50: number | null;
  recall: number | null;
  detection_images: number | null;
}

export interface BenchmarkReport {
  generated_at: string;
  lol_test_images: number;
  ddim_steps: number;
  notes: string;
  entries: BenchmarkEntry[];
}

export interface BenchmarkResponse {
  available: boolean;
  report: BenchmarkReport | null;
}

export interface JobsSummary {
  total_jobs: number;
  by_status: Record<string, number>;
  by_method: { method: string; count: number; mean_duration_ms: number | null }[];
  mean_luminance_gain: number | null;
}

export interface Health {
  status: string;
  version: string;
  detection_enabled: boolean;
  available_methods: string[];
}
