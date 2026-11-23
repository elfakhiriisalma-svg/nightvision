import { useState } from "react";
import { Link } from "react-router-dom";

import { ApiError } from "../api/client";
import { useDeleteJob, useJobs, useMethods } from "../api/hooks";
import { DeleteButton } from "../components/DeleteButton";
import { StatusBadge } from "../components/StatusBadge";
import { formatDate, formatDuration, formatPercent } from "../lib/format";
import "./HistoryPage.css";

const PAGE_SIZE = 10;

export function HistoryPage() {
  const [offset, setOffset] = useState(0);
  const [method, setMethod] = useState("");
  const [status, setStatus] = useState("");
  const methods = useMethods();
  const jobs = useJobs({ limit: PAGE_SIZE, offset, method: method || undefined, status: status || undefined });
  const remove = useDeleteJob();

  const total = jobs.data?.total ?? 0;
  const from = total === 0 ? 0 : offset + 1;
  const to = Math.min(offset + PAGE_SIZE, total);

  function changeFilter(setter: (v: string) => void) {
    return (event: React.ChangeEvent<HTMLSelectElement>) => {
      setter(event.target.value);
      setOffset(0);
    };
  }

  return (
    <div className="nv-page">
      <header className="nv-page__header">
        <h1>History</h1>
        <p>Every image you have enhanced, newest first.</p>
      </header>

      <div className="nv-panel history">
        <div className="history__filters">
          <div className="nv-field">
            <label className="nv-field__label" htmlFor="filter-method">
              Method
            </label>
            <select id="filter-method" className="nv-select" value={method} onChange={changeFilter(setMethod)}>
              <option value="">All methods</option>
              {methods.data?.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>
          <div className="nv-field">
            <label className="nv-field__label" htmlFor="filter-status">
              Status
            </label>
            <select id="filter-status" className="nv-select" value={status} onChange={changeFilter(setStatus)}>
              <option value="">Any status</option>
              <option value="done">Done</option>
              <option value="failed">Failed</option>
              <option value="running">Processing</option>
              <option value="pending">Queued</option>
            </select>
          </div>
        </div>

        {jobs.isError && (
          <p className="nv-notice nv-notice--error" role="alert">
            Could not load the history. Check that the backend is running.
          </p>
        )}
        {remove.isError && (
          <p className="nv-notice nv-notice--error" role="alert">
            {remove.error instanceof ApiError ? remove.error.message : "Could not delete this job. Try again."}
          </p>
        )}

        {jobs.data && jobs.data.items.length === 0 && (
          <div className="nv-empty">
            <h2>{method || status ? "No jobs match these filters" : "No images enhanced yet"}</h2>
            <p>{method || status ? "Clear a filter to see more." : "Your enhanced images will be listed here."}</p>
            {!method && !status && (
              <Link className="nv-button nv-button--primary" to="/">
                Enhance an image
              </Link>
            )}
          </div>
        )}

        {jobs.data && jobs.data.items.length > 0 && (
          <div className="nv-table-wrap">
            <table className="nv-table history__table">
              <caption className="visually-hidden">Enhancement jobs</caption>
              <thead>
                <tr>
                  <th scope="col">Result</th>
                  <th scope="col">Image</th>
                  <th scope="col">Method</th>
                  <th scope="col">Status</th>
                  <th scope="col" className="nv-num">
                    Brightness
                  </th>
                  <th scope="col" className="nv-num">
                    Time
                  </th>
                  <th scope="col">Created</th>
                  <th scope="col">
                    <span className="visually-hidden">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {jobs.data.items.map((job) => (
                  <tr key={job.id}>
                    <td>
                      <img className="history__thumb" src={job.enhanced_url ?? job.original_url ?? ""} alt="" loading="lazy" width={64} height={48} />
                    </td>
                    <th scope="row">
                      <Link to={`/jobs/${job.id}`}>{job.original_name}</Link>
                    </th>
                    <td>{methods.data?.find((m) => m.id === job.method)?.label ?? job.method}</td>
                    <td>
                      <StatusBadge status={job.status} />
                    </td>
                    <td className="nv-num">
                      {job.stats_before && job.stats_after
                        ? `${formatPercent(job.stats_before.mean_luminance)} → ${formatPercent(job.stats_after.mean_luminance)}`
                        : "-"}
                    </td>
                    <td className="nv-num">{formatDuration(job.duration_ms)}</td>
                    <td>{formatDate(job.created_at)}</td>
                    <td>
                      <DeleteButton label={`Delete ${job.original_name}`} disabled={remove.isPending || job.status === "pending" || job.status === "running"} onConfirm={() => remove.mutate(job.id)} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {total > PAGE_SIZE && (
          <nav className="history__pager" aria-label="Pagination">
            <span aria-live="polite">
              {from}-{to} of {total}
            </span>
            <button type="button" className="nv-button nv-button--small" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>
              Previous
            </button>
            <button type="button" className="nv-button nv-button--small" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)}>
              Next
            </button>
          </nav>
        )}
      </div>
    </div>
  );
}
