import { Link, useParams } from "react-router-dom";

import { ApiError } from "../api/client";
import { useJob } from "../api/hooks";
import { ResultView } from "../components/ResultView";
import { StatusBadge } from "../components/StatusBadge";
import { formatDate } from "../lib/format";

export function JobPage() {
  const { jobId } = useParams<{ jobId: string }>();
  const { data: job, error, isPending } = useJob(jobId);

  return (
    <div className="nv-page">
      <p>
        <Link to="/history">Back to history</Link>
      </p>
      {isPending && (
        <p role="status">
          <span className="nv-spinner" aria-hidden="true" /> Loading…
        </p>
      )}
      {error && (
        <div className="nv-panel nv-empty" role="alert">
          <h1>{error instanceof ApiError && error.status === 404 ? "Job not found" : "Could not load this job"}</h1>
          <p>{error instanceof ApiError && error.status === 404 ? "It may have been deleted." : error.message}</p>
        </div>
      )}
      {job && (
        <>
          <header className="nv-page__header">
            <h1>{job.original_name}</h1>
            <p>
              <StatusBadge status={job.status} /> {job.method} · {formatDate(job.created_at)}
            </p>
          </header>
          <ResultView job={job} />
        </>
      )}
    </div>
  );
}
