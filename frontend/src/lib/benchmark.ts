import type { BenchmarkEntry } from "../api/types";

export type MetricKey = "psnr" | "ssim" | "lpips" | "map" | "map_50" | "recall" | "inference_ms";

/** For each metric: is a higher value better? */
export const HIGHER_IS_BETTER: Record<MetricKey, boolean> = {
  psnr: true,
  ssim: true,
  lpips: false,
  map: true,
  map_50: true,
  recall: true,
  inference_ms: false,
};

/**
 * Method id of the best entry for a metric. The unprocessed input is a lower bound, not a
 * competitor, so it is never "best". Entries without a value are ignored; ties return the first.
 */
export function bestMethod(entries: BenchmarkEntry[], metric: MetricKey): string | null {
  const candidates = entries.filter((e) => e.family !== "reference" && e[metric] !== null && Number.isFinite(e[metric]));
  if (candidates.length === 0) return null;
  const higher = HIGHER_IS_BETTER[metric];
  let best = candidates[0] as BenchmarkEntry;
  for (const entry of candidates) {
    const a = entry[metric] as number;
    const b = best[metric] as number;
    if (higher ? a > b : a < b) best = entry;
  }
  return best.method;
}

export function hasMetric(entries: BenchmarkEntry[], metric: MetricKey): boolean {
  return entries.some((e) => e[metric] !== null);
}
