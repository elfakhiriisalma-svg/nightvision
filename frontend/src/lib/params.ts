import type { ParamSpec } from "../api/types";

export type ParamValues = Record<string, number | null>;

export function defaultValues(specs: ParamSpec[]): ParamValues {
  return Object.fromEntries(specs.map((s) => [s.name, s.default]));
}

/** Returns an error message per invalid parameter (empty object when everything is valid). */
export function validateParams(specs: ParamSpec[], values: ParamValues): Record<string, string> {
  const errors: Record<string, string> = {};
  for (const spec of specs) {
    const value = values[spec.name] ?? null;
    if (value === null) {
      // null means "automatic" only for parameters whose default is automatic.
      if (spec.default !== null) errors[spec.name] = "Enter a value.";
      continue;
    }
    if (!Number.isFinite(value)) errors[spec.name] = "Enter a valid number.";
    else if (spec.type === "int" && !Number.isInteger(value)) errors[spec.name] = "Enter a whole number.";
    else if (value < spec.minimum || value > spec.maximum) errors[spec.name] = `Use a value between ${spec.minimum} and ${spec.maximum}.`;
  }
  return errors;
}
