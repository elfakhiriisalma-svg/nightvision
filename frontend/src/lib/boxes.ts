import type { DetectedObject } from "../api/types";

export interface DrawnBox {
  label: string;
  score: number;
  /** Percentages (0-100) of the image size, ready for CSS/SVG percentage units. */
  left: number;
  top: number;
  width: number;
  height: number;
}

/** Convert pixel boxes to percentages of the image; boxes are clamped to the image area. */
export function toPercentBoxes(objects: DetectedObject[], imageWidth: number, imageHeight: number): DrawnBox[] {
  if (imageWidth <= 0 || imageHeight <= 0) return [];
  const clamp = (v: number, max: number) => Math.min(Math.max(v, 0), max);
  return objects
    .map(({ label, score, box: [x1, y1, x2, y2] }) => {
      const left = clamp(x1, imageWidth);
      const top = clamp(y1, imageHeight);
      const right = clamp(x2, imageWidth);
      const bottom = clamp(y2, imageHeight);
      return {
        label,
        score,
        left: (left / imageWidth) * 100,
        top: (top / imageHeight) * 100,
        width: ((right - left) / imageWidth) * 100,
        height: ((bottom - top) / imageHeight) * 100,
      };
    })
    .filter((b) => b.width > 0 && b.height > 0);
}

/** Count objects per label, most frequent first. */
export function countByLabel(objects: DetectedObject[]): { label: string; count: number }[] {
  const counts = new Map<string, number>();
  for (const { label } of objects) counts.set(label, (counts.get(label) ?? 0) + 1);
  return [...counts.entries()].map(([label, count]) => ({ label, count })).sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}
