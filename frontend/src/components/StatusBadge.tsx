import type { JobStatus } from "../api/types";

const LABELS: Record<JobStatus, string> = {
  pending: "Queued",
  running: "Processing",
  done: "Done",
  failed: "Failed",
};

export function StatusBadge({ status }: { status: JobStatus }) {
  return <span className={`nv-badge nv-badge--${status}`}>{LABELS[status]}</span>;
}
