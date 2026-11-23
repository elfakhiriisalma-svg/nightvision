import { describe, expect, it } from "vitest";

import type { BenchmarkEntry, DetectedObject, ParamSpec } from "../api/types";
import { bestMethod, hasMetric } from "./benchmark";
import { countByLabel, toPercentBoxes } from "./boxes";
import { formatBytes, formatDuration, formatNumber, formatPercent } from "./format";
import { BINS, luminanceHistogram } from "./histogram";
import { defaultValues, validateParams } from "./params";

describe("luminanceHistogram", () => {
  it("puts black pixels in the first bin and white pixels in the last, normalised to a peak of 1", () => {
    const rgba = new Uint8ClampedArray([0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255]);
    const h = luminanceHistogram(rgba);
    expect(h).toHaveLength(BINS);
    expect(h[0]).toBe(1);
    expect(h[BINS - 1]).toBe(0.5);
    expect(Math.max(...h)).toBe(1);
  });

  it("handles an empty image and rejects malformed data", () => {
    expect(luminanceHistogram(new Uint8ClampedArray([])).every((v) => v === 0)).toBe(true);
    expect(() => luminanceHistogram(new Uint8ClampedArray([1, 2, 3]))).toThrow();
  });
});

describe("toPercentBoxes", () => {
  const obj = (box: DetectedObject["box"]): DetectedObject => ({ label: "car", score: 0.9, box });

  it("converts pixels to percentages", () => {
    const [b] = toPercentBoxes([obj([10, 20, 60, 70])], 100, 200);
    expect(b).toMatchObject({ left: 10, top: 10, width: 50, height: 25 });
  });

  it("clamps boxes to the image and drops degenerate ones", () => {
    const boxes = toPercentBoxes([obj([-10, -10, 50, 50]), obj([90, 90, 200, 200]), obj([30, 30, 30, 60]), obj([150, 10, 180, 40])], 100, 100);
    expect(boxes).toHaveLength(2);
    expect(boxes[0]).toMatchObject({ left: 0, top: 0, width: 50, height: 50 });
    expect(boxes[1]).toMatchObject({ left: 90, width: 10 });
  });

  it("returns nothing for an invalid image size", () => {
    expect(toPercentBoxes([obj([0, 0, 1, 1])], 0, 10)).toEqual([]);
  });
});

describe("countByLabel", () => {
  it("counts and sorts by frequency then name", () => {
    const o = (label: string): DetectedObject => ({ label, score: 1, box: [0, 0, 1, 1] });
    expect(countByLabel([o("dog"), o("car"), o("car"), o("bus")])).toEqual([
      { label: "car", count: 2 },
      { label: "bus", count: 1 },
      { label: "dog", count: 1 },
    ]);
  });
});

describe("params", () => {
  const specs: ParamSpec[] = [
    { name: "gamma", label: "Gamma", type: "float", default: null, minimum: 0.1, maximum: 3, step: 0.05, description: "" },
    { name: "steps", label: "Steps", type: "int", default: 25, minimum: 1, maximum: 100, step: 1, description: "" },
  ];

  it("builds defaults", () => {
    expect(defaultValues(specs)).toEqual({ gamma: null, steps: 25 });
  });

  it("accepts automatic parameters as empty and valid values", () => {
    expect(validateParams(specs, { gamma: null, steps: 25 })).toEqual({});
    expect(validateParams(specs, { gamma: 0.5, steps: 1 })).toEqual({});
  });

  it("reports out-of-range, non-integer, empty and non-finite values", () => {
    expect(validateParams(specs, { gamma: 5, steps: 25 }).gamma).toMatch(/between/);
    expect(validateParams(specs, { gamma: null, steps: 2.5 }).steps).toMatch(/whole/);
    expect(validateParams(specs, { gamma: null, steps: null }).steps).toMatch(/Enter a value/);
    expect(validateParams(specs, { gamma: Number.NaN, steps: 25 }).gamma).toMatch(/valid/);
    expect(validateParams(specs, { gamma: null, steps: 0 }).steps).toMatch(/between/);
  });
});

describe("bestMethod", () => {
  const entry = (method: string, family: BenchmarkEntry["family"], psnr: number, lpips: number | null): BenchmarkEntry => ({
    method, label: method, family, psnr, ssim: 0.5, lpips, inference_ms: 10, n_images: 1, map: null, map_50: null, recall: null, detection_images: null,
  });
  const entries = [entry("input", "reference", 30, 0.01), entry("gamma", "classical", 15, 0.4), entry("diff", "diffusion", 18, 0.2)];

  it("ignores the reference and respects the metric direction", () => {
    expect(bestMethod(entries, "psnr")).toBe("diff");
    expect(bestMethod(entries, "lpips")).toBe("diff");
    expect(bestMethod(entries, "inference_ms")).toBe("gamma");
  });

  it("returns null when no entry has the metric", () => {
    expect(bestMethod(entries, "map")).toBeNull();
    expect(hasMetric(entries, "map")).toBe(false);
    expect(hasMetric(entries, "lpips")).toBe(true);
  });
});

describe("format", () => {
  it("formats values", () => {
    expect(formatDuration(null)).toBe("-");
    expect(formatDuration(0.2)).toBe("<1 ms");
    expect(formatDuration(450)).toBe("450 ms");
    expect(formatDuration(2500)).toBe("2.5 s");
    expect(formatDuration(12_400)).toBe("12 s");
    expect(formatPercent(0.1234, 1)).toBe("12.3%");
    expect(formatPercent(null)).toBe("-");
    expect(formatNumber(Number.NaN)).toBe("-");
    expect(formatNumber(1.234)).toBe("1.23");
    expect(formatBytes(2048)).toBe("2 KB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5.0 MB");
  });
});
