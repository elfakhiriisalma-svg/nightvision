import { useBenchmark, useSummary } from "../api/hooks";
import type { BenchmarkEntry } from "../api/types";
import { BarChart, BarLegend, type BarDatum } from "../components/BarChart";
import { bestMethod, hasMetric, type MetricKey } from "../lib/benchmark";
import { formatDate, formatDuration, formatNumber } from "../lib/format";
import "./BenchmarksPage.css";

interface Column {
  key: MetricKey;
  label: string;
  format: (v: number) => string;
}

const COLUMNS: Column[] = [
  { key: "psnr", label: "PSNR (dB)", format: (v) => formatNumber(v, 2) },
  { key: "ssim", label: "SSIM", format: (v) => formatNumber(v, 3) },
  { key: "lpips", label: "LPIPS", format: (v) => formatNumber(v, 3) },
  { key: "map", label: "mAP", format: (v) => formatNumber(v, 3) },
  { key: "map_50", label: "mAP@50", format: (v) => formatNumber(v, 3) },
  { key: "recall", label: "Recall", format: (v) => formatNumber(v, 3) },
  { key: "inference_ms", label: "Time per image", format: (v) => formatDuration(v) },
];

function chartData(entries: BenchmarkEntry[], key: MetricKey): BarDatum[] {
  return entries
    .filter((e) => e[key] !== null)
    .map((e) => ({ label: e.label, value: e[key] as number, family: e.family }));
}

function EmptyBenchmark() {
  return (
    <div className="nv-panel nv-empty">
      <h2>No benchmark results yet</h2>
      <p>The benchmark compares every method on held-out test images. It appears here once you generate the report from the trained models.</p>
      <pre className="bench__code">
        {`python -m nightvision_ml.evaluate \\
  --data-root data/lol_v2 --splits splits.json \\
  --ckpt A=runs/A/weights.pt --ckpt B=runs/B/weights.pt --ckpt C=runs/C/weights.pt \\
  --out results/benchmark.json`}
      </pre>
      <p>Place the file where the server expects it (NV_BENCHMARK_PATH) and reload this page. See docs/KAGGLE_GUIDE.md for training.</p>
    </div>
  );
}

export function BenchmarksPage() {
  const benchmark = useBenchmark();
  const summary = useSummary();
  const report = benchmark.data?.report ?? null;

  return (
    <div className="nv-page">
      <header className="nv-page__header">
        <h1>Benchmarks</h1>
        <p>How each method scores on images it has never seen, and what that means for object detection.</p>
      </header>

      {benchmark.isError && (
        <p className="nv-notice nv-notice--error" role="alert">
          Could not load the benchmark: {benchmark.error.message}
        </p>
      )}
      {benchmark.data && !report && <EmptyBenchmark />}

      {report && (
        <>
          <section className="nv-panel bench__section" aria-label="Benchmark table">
            <h2>Results</h2>
            <p>
              Image quality measured on {report.lol_test_images} paired test images; diffusion sampled with {report.ddim_steps} DDIM steps. Generated{" "}
              {formatDate(report.generated_at)}. The best non-reference value in each column is highlighted.
            </p>
            <div className="nv-table-wrap">
              <table className="nv-table">
                <thead>
                  <tr>
                    <th scope="col">Method</th>
                    {COLUMNS.filter((c) => hasMetric(report.entries, c.key)).map((c) => (
                      <th key={c.key} scope="col" className="nv-num">
                        {c.label}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {report.entries.map((entry) => (
                    <tr key={entry.method}>
                      <th scope="row">{entry.label}</th>
                      {COLUMNS.filter((c) => hasMetric(report.entries, c.key)).map((c) => {
                        const value = entry[c.key];
                        const best = bestMethod(report.entries, c.key) === entry.method;
                        return (
                          <td key={c.key} className={best ? "nv-num bench__best" : "nv-num"}>
                            {value === null ? "-" : c.format(value)}
                            {best && <span className="visually-hidden"> (best)</span>}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="nv-field__hint">
              PSNR, SSIM and LPIPS compare against the reference photo. mAP and recall come from a frozen COCO detector run on ExDark
              {report.entries.find((e) => e.detection_images)?.detection_images
                ? ` (${report.entries.find((e) => e.detection_images)?.detection_images} images)`
                : ""}
              ; "-" means that part of the benchmark was not run.
            </p>
          </section>

          <section className="nv-panel bench__section" aria-label="Benchmark charts">
            <h2>Comparison</h2>
            <BarLegend />
            <div className="bench__charts">
              <BarChart title="PSNR" description="Higher is better" data={chartData(report.entries, "psnr")} format={(v) => formatNumber(v, 1)} />
              <BarChart title="SSIM" description="Higher is better, up to 1" data={chartData(report.entries, "ssim")} format={(v) => formatNumber(v, 3)} max={1} />
              {hasMetric(report.entries, "map") && (
                <BarChart title="Detection mAP" description="Higher is better" data={chartData(report.entries, "map")} format={(v) => formatNumber(v, 3)} />
              )}
              {hasMetric(report.entries, "recall") && (
                <BarChart title="Detection recall" description="Higher is better" data={chartData(report.entries, "recall")} format={(v) => formatNumber(v, 3)} />
              )}
            </div>
          </section>

          {report.notes && (
            <p className="nv-notice nv-notice--info">
              <strong>Read with care.</strong> {report.notes}
            </p>
          )}
        </>
      )}

      {summary.data && (
        <section className="nv-panel bench__section" aria-label="Your usage">
          <h2>Your usage</h2>
          {summary.data.total_jobs === 0 ? (
            <p>You have not enhanced any images yet.</p>
          ) : (
            <>
              <p>
                {summary.data.total_jobs} {summary.data.total_jobs === 1 ? "job" : "jobs"} so far
                {summary.data.mean_luminance_gain !== null && `. On average, enhancement raised mean brightness by ${(summary.data.mean_luminance_gain * 100).toFixed(1)} percentage points`}.
              </p>
              <div className="nv-table-wrap">
                <table className="nv-table">
                  <thead>
                    <tr>
                      <th scope="col">Method</th>
                      <th scope="col" className="nv-num">
                        Completed jobs
                      </th>
                      <th scope="col" className="nv-num">
                        Average time
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {summary.data.by_method.map((row) => (
                      <tr key={row.method}>
                        <th scope="row">{row.method}</th>
                        <td className="nv-num">{row.count}</td>
                        <td className="nv-num">{formatDuration(row.mean_duration_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </section>
      )}
    </div>
  );
}
