import { useId } from "react";

import type { ParamSpec } from "../api/types";
import { validateParams, type ParamValues } from "../lib/params";

interface Props {
  specs: ParamSpec[];
  values: ParamValues;
  onChange: (values: ParamValues) => void;
}

export function ParamFields({ specs, values, onChange }: Props) {
  const baseId = useId();
  const errors = validateParams(specs, values);

  if (specs.length === 0) return null;
  return (
    <fieldset className="params">
      <legend className="nv-field__label">Settings</legend>
      {specs.map((spec) => {
        const id = `${baseId}-${spec.name}`;
        const value = values[spec.name];
        const error = errors[spec.name];
        const hintId = `${id}-hint`;
        return (
          <div className="nv-field" key={spec.name}>
            <label className="nv-field__label" htmlFor={id}>
              {spec.label}
            </label>
            <input
              id={id}
              className="nv-input"
              type="number"
              inputMode="decimal"
              min={spec.minimum}
              max={spec.maximum}
              step={spec.step}
              placeholder={spec.default === null ? "Auto" : undefined}
              value={value === null || value === undefined ? "" : value}
              aria-invalid={error ? true : undefined}
              aria-describedby={hintId}
              onChange={(event) => {
                const raw = event.target.value;
                onChange({ ...values, [spec.name]: raw === "" ? null : Number(raw) });
              }}
            />
            <span id={hintId} className={error ? "nv-field__hint params__error" : "nv-field__hint"}>
              {error ?? spec.description}
            </span>
          </div>
        );
      })}
    </fieldset>
  );
}
