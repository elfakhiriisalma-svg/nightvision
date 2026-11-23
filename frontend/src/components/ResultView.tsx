import type { Job } from "../api/types";
import { CompareStage } from "./CompareStage";
import { DetectionPanel } from "./DetectionPanel";
import { StatsPanel } from "./StatsPanel";
import "./ResultView.css";

export function ResultView({ job }: { job: Job }) {
  if (job.status === "pending" || job.status === "running") {
    return (
      <div className="nv-panel result__wait" role="status" aria-live="polite">
        <span className="nv-spinner" aria-hidden="true" />
        <div>
          <h2>{job.status === "pending" ? "Waiting in the queue" : "Enhancing your image"}</h2>
          <p>Diffusion models can take a while on CPU. This page updates automatically.</p>
        </div>
      </div>
    );
  }

  if (job.status === "failed" || !job.original_url || !job.enhanced_url) {
    return (
      <div className="nv-panel" role="alert">
        <h2>This image could not be enhanced</h2>
        <p className="nv-notice nv-notice--error result__error">{job.error ?? "The job failed without an error message."}</p>
        <p>Try another method or image. Failed jobs stay in the history.</p>
      </div>
    );
  }

  return (
    <div className="result">
      <CompareStage job={{ ...job, original_url: job.original_url, enhanced_url: job.enhanced_url }} />
      <StatsPanel job={job} />
      {job.detection && <DetectionPanel detection={job.detection} />}
    </div>
  );
}
