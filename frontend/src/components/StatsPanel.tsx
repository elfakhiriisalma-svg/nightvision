import type { ImageStats, Job } from "../api/types";
import { formatDuration, formatNumber, formatPercent } from "../lib/format";

function row(label: string, before: number, after: number, kind: "percent" | "ratio") {
  const fmt = kind === "percent" ? (v: number) => formatPercent(v, 1) : (v: number) => formatNumber(v, 3);
  const change = after - before;
  const sign = change > 0 ? "+" : change < 0 ? "-" : "";
  return { label, before: fmt(before), after: fmt(after), change: `${sign}${fmt(Math.abs(change))}` };
}

function rows(before: ImageStats, after: ImageStats) {
  return [
    row("Mean brightness", before.mean_luminance, after.mean_luminance, "percent"),
    row("Contrast (std. dev.)", before.contrast, after.contrast, "ratio"),
    row("Saturated pixels", before.saturation_ratio, after.saturation_ratio, "percent"),
  ];
}

export function StatsPanel({ job }: { job: Job }) {
  if (!job.stats_before || !job.stats_after) return null;
  const info = job.method_info ? Object.entries(job.method_info) : [];
  return (
    <section className="nv-panel result__section" aria-label="Image statistics">
      <h2>Image statistics</h2>
      <div className="nv-table-wrap">
        <table className="nv-table">
          <thead>
            <tr>
              <th scope="col">Measure</th>
              <th scope="col" className="nv-num">
                Before
              </th>
              <th scope="col" className="nv-num">
                After
              </th>
              <th scope="col" className="nv-num">
                Change
              </th>
            </tr>
          </thead>
          <tbody>
            {rows(job.stats_before, job.stats_after).map((r) => (
              <tr key={r.label}>
                <th scope="row">{r.label}</th>
                <td className="nv-num">{r.before}</td>
                <td className="nv-num">{r.after}</td>
                <td className="nv-num">{r.change}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="nv-field__hint">
        Processed in {formatDuration(job.duration_ms)} · {job.width} × {job.height} px
        {info.length > 0 && ` · ${info.map(([k, v]) => `${k.replaceAll("_", " ")}: ${String(v)}`).join(", ")}`}. These are
        no-reference statistics: they show how the image changed, not whether it is more accurate.
      </p>
    </section>
  );
}
