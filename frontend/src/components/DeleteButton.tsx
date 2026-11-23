import { useEffect, useState } from "react";

interface Props {
  onConfirm: () => void;
  disabled?: boolean;
  label: string;
}

/** Two-step delete: the first click asks for confirmation, which expires after a few seconds. */
export function DeleteButton({ onConfirm, disabled, label }: Props) {
  const [armed, setArmed] = useState(false);

  useEffect(() => {
    if (!armed) return;
    const timer = window.setTimeout(() => setArmed(false), 4000);
    return () => window.clearTimeout(timer);
  }, [armed]);

  return (
    <button
      type="button"
      className="nv-button nv-button--small nv-button--danger"
      disabled={disabled}
      aria-label={armed ? `Confirm: ${label}` : label}
      onClick={() => {
        if (armed) {
          setArmed(false);
          onConfirm();
        } else {
          setArmed(true);
        }
      }}
    >
      {armed ? "Confirm delete" : "Delete"}
    </button>
  );
}
