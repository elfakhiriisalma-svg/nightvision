import { useId } from "react";

import type { Method } from "../api/types";

interface Props {
  methods: Method[];
  value: string;
  onChange: (id: string) => void;
}

export function MethodPicker({ methods, value, onChange }: Props) {
  const id = useId();
  const selected = methods.find((m) => m.id === value);
  const groups: { title: string; items: Method[] }[] = [
    { title: "Classical baselines", items: methods.filter((m) => m.family === "classical") },
    { title: "Diffusion models", items: methods.filter((m) => m.family === "diffusion") },
  ];

  return (
    <div className="nv-field">
      <label className="nv-field__label" htmlFor={id}>
        Method
      </label>
      <select id={id} className="nv-select" value={value} onChange={(event) => onChange(event.target.value)}>
        {groups.map((group) =>
          group.items.length === 0 ? null : (
            <optgroup key={group.title} label={group.title}>
              {group.items.map((method) => (
                <option key={method.id} value={method.id} disabled={!method.available}>
                  {method.label}
                  {method.available ? "" : " (not available)"}
                </option>
              ))}
            </optgroup>
          ),
        )}
      </select>
      {selected && <span className="nv-field__hint">{selected.description}</span>}
      {selected && !selected.available && (
        <p className="nv-notice nv-notice--info" role="status">
          {selected.unavailable_reason}
        </p>
      )}
    </div>
  );
}
