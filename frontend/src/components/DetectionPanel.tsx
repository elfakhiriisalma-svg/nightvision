import type { DetectionResult } from "../api/types";
import { countByLabel } from "../lib/boxes";

export function DetectionPanel({ detection }: { detection: DetectionResult }) {
  if (detection.status !== "ok") {
    const off = detection.status === "disabled";
    return (
      <section className="nv-panel result__section" aria-label="Object detection">
        <h2>Object detection</h2>
        <div className="nv-notice nv-notice--info">
          <p>
            <strong>{off ? "Detection is turned off on this server." : "Detection could not run."}</strong>{" "}
            {off ? "" : "The detection model could not be loaded or run on the server. "}
            The enhanced image is still available above.
          </p>
          {!off && (
            <details className="result__details">
              <summary>Technical details</summary>
              <p>{detection.message}</p>
            </details>
          )}
        </div>
      </section>
    );
  }

  const before = countByLabel(detection.before);
  const after = countByLabel(detection.after);
  const labels = [...new Set([...before, ...after].map((row) => row.label))].sort();
  const lookup = (rows: typeof before, label: string) => rows.find((r) => r.label === label)?.count ?? 0;
  const { before_count: nBefore, after_count: nAfter } = detection.summary;
  const delta = nAfter - nBefore;

  return (
    <section className="nv-panel result__section" aria-label="Object detection">
      <h2>Object detection</h2>
      <p>
        A frozen COCO detector finds <strong>{nBefore}</strong> {nBefore === 1 ? "object" : "objects"} in the original and{" "}
        <strong>{nAfter}</strong> in the enhanced image
        {delta === 0 ? "." : delta > 0 ? ` (${delta} more after enhancement).` : ` (${Math.abs(delta)} fewer after enhancement).`}
      </p>
      {labels.length === 0 ? (
        <p className="nv-notice">No objects above the confidence threshold in either image.</p>
      ) : (
        <div className="nv-table-wrap">
          <table className="nv-table">
            <caption className="visually-hidden">Objects detected per class, before and after enhancement</caption>
            <thead>
              <tr>
                <th scope="col">Class</th>
                <th scope="col" className="nv-num">
                  Before
                </th>
                <th scope="col" className="nv-num">
                  After
                </th>
              </tr>
            </thead>
            <tbody>
              {labels.map((label) => (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  <td className="nv-num">{lookup(before, label)}</td>
                  <td className="nv-num">{lookup(after, label)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="nv-field__hint">
        More detections is not automatically better: enhancement can also create false positives. Compare against the benchmark for
        measured accuracy.
      </p>
    </section>
  );
}
