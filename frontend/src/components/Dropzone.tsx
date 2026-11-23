import { useEffect, useId, useRef, useState, type DragEvent } from "react";

import { formatBytes } from "../lib/format";
import "./Dropzone.css";

export const MAX_UPLOAD_MB = 15; // keep in sync with NV_MAX_UPLOAD_MB on the server
const ACCEPTED = ["image/jpeg", "image/png", "image/webp", "image/bmp"];

export function validateFile(file: File): string | null {
  if (!ACCEPTED.includes(file.type)) return "Use a JPEG, PNG, WebP or BMP image.";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `This file is ${formatBytes(file.size)}. The limit is ${MAX_UPLOAD_MB} MB.`;
  if (file.size === 0) return "This file is empty.";
  return null;
}

interface Props {
  file: File | null;
  onFile: (file: File | null) => void;
  disabled?: boolean;
}

export function Dropzone({ file, onFile, disabled }: Props) {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function accept(candidate: File | undefined) {
    if (!candidate) return;
    const problem = validateFile(candidate);
    setError(problem);
    if (!problem) onFile(candidate);
  }

  function onDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setDragging(false);
    if (!disabled) accept(event.dataTransfer.files[0]);
  }

  return (
    <div className="nv-field">
      <span className="nv-field__label">Image</span>
      <label
        htmlFor={inputId}
        className={`dropzone${dragging ? " is-dragging" : ""}${disabled ? " is-disabled" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        {previewUrl ? (
          <img className="dropzone__preview" src={previewUrl} alt="Selected image preview" />
        ) : (
          <span className="dropzone__prompt">Drop a dark photo here, or choose a file</span>
        )}
        <input
          ref={inputRef}
          id={inputId}
          className="visually-hidden"
          type="file"
          accept={ACCEPTED.join(",")}
          disabled={disabled}
          onChange={(event) => {
            accept(event.target.files?.[0]);
            event.target.value = "";
          }}
        />
      </label>
      {file && (
        <span className="nv-field__hint">
          {file.name} · {formatBytes(file.size)}
        </span>
      )}
      {error && (
        <p className="nv-notice nv-notice--error" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
