import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";

import { ApiError } from "../api/client";
import { useCreateJob, useHealth, useJob, useMethods } from "../api/hooks";
import { Dropzone } from "../components/Dropzone";
import { MethodPicker } from "../components/MethodPicker";
import { ParamFields } from "../components/ParamFields";
import { ResultView } from "../components/ResultView";
import { Viewfinder } from "../components/Viewfinder";
import { defaultValues, validateParams, type ParamValues } from "../lib/params";
import "../components/Viewfinder.css";
import "./EnhancePage.css";

export function EnhancePage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const jobId = searchParams.get("job") ?? undefined;

  const methods = useMethods();
  const health = useHealth();
  const createJob = useCreateJob();
  const job = useJob(jobId);

  const [file, setFile] = useState<File | null>(null);
  const [methodId, setMethodId] = useState("gamma");
  const [values, setValues] = useState<ParamValues>({});
  const [runDetection, setRunDetection] = useState(true);

  const method = useMemo(() => methods.data?.find((m) => m.id === methodId), [methods.data, methodId]);

  // Reset settings to the defaults of the selected method.
  useEffect(() => {
    if (method) setValues(defaultValues(method.params));
  }, [method]);

  const errors = method ? validateParams(method.params, values) : {};
  const busy = createJob.isPending || job.data?.status === "pending" || job.data?.status === "running";
  const detectionOff = health.data ? !health.data.detection_enabled : false;
  const canSubmit = Boolean(file && method?.available && Object.keys(errors).length === 0 && !busy);

  function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!file || !method || !canSubmit) return;
    createJob.mutate(
      { file, method: method.id, params: values, runDetection: runDetection && !detectionOff },
      { onSuccess: (created) => setSearchParams({ job: created.id }) },
    );
  }

  const submitError = createJob.error instanceof ApiError ? createJob.error.message : createJob.error ? "Something went wrong. Try again." : null;

  return (
    <div className="nv-page">
      <header className="nv-page__header">
        <h1>Enhance a low-light image</h1>
        <p>Bring back what the dark was hiding, then check whether an object detector finds more in it.</p>
      </header>

      <div className="enhance">
        <form className="nv-panel enhance__form" onSubmit={submit} aria-label="Enhancement settings">
          <Dropzone file={file} onFile={setFile} disabled={busy} />

          {methods.isError && (
            <p className="nv-notice nv-notice--error" role="alert">
              Could not load the list of methods. Check that the backend is running.
            </p>
          )}
          {methods.data && <MethodPicker methods={methods.data} value={methodId} onChange={setMethodId} />}
          {method && <ParamFields specs={method.params} values={values} onChange={setValues} />}

          <label className="enhance__check">
            <input type="checkbox" checked={runDetection && !detectionOff} disabled={detectionOff} onChange={(e) => setRunDetection(e.target.checked)} />
            <span>
              Check object detection before and after
              {detectionOff && <span className="nv-field__hint"> Turned off on this server.</span>}
            </span>
          </label>

          {submitError && (
            <p className="nv-notice nv-notice--error" role="alert">
              {submitError}
            </p>
          )}
          <button type="submit" className="nv-button nv-button--primary" disabled={!canSubmit}>
            {busy ? "Enhancing…" : "Enhance image"}
          </button>
          {!file && <span className="nv-field__hint">Choose an image to enable this button.</span>}
        </form>

        <div className="enhance__result" aria-live="polite">
          {job.isError && (
            <p className="nv-notice nv-notice--error" role="alert">
              {job.error instanceof ApiError && job.error.status === 404 ? "This job no longer exists." : "Could not load this job."}
            </p>
          )}
          {createJob.isPending ? (
            <div className="nv-panel enhance__uploading" role="status">
              <span className="nv-spinner" aria-hidden="true" />
              <div>
                <h2>Uploading your image</h2>
                <p>The previous result is hidden until the new one is ready.</p>
              </div>
            </div>
          ) : job.data ? (
            <ResultView job={job.data} />
          ) : (
            !job.isError && (
              <div className="enhance__empty">
                <Viewfinder />
                <div className="enhance__empty-text">
                  <h2>Your result appears here</h2>
                  <p>Pick an image and a method. You get a before and after slider, brightness statistics and, if you ask for it, detected objects.</p>
                </div>
              </div>
            )
          )}
        </div>
      </div>
    </div>
  );
}
