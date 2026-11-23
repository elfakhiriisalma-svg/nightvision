import type { BenchmarkEntry } from "../api/types";
import "./BarChart.css";

export interface BarDatum {
  label: string;
  value: number;
  family: BenchmarkEntry["family"];
}

interface Props {
  title: string;
  data: BarDatum[];
  format: (value: number) => string;
  /** Optional fixed upper bound of the scale (e.g. 1 for SSIM). */
  max?: number;
  description: string;
}

const FAMILY_NAMES: Record<BarDatum["family"], string> = {
  reference: "Unprocessed input",
  classical: "Classical",
  diffusion: "Diffusion",
};

export function BarChart({ title, data, format, max, description }: Props) {
  const top = max ?? Math.max(...data.map((d) => d.value), 1e-9);
  return (
    <figure className="bars">
      <figcaption className="bars__title">
        <strong>{title}</strong>
        <span>{description}</span>
      </figcaption>
      <ul className="bars__list">
        {data.map((d) => (
          <li className="bars__row" key={d.label}>
            <span className="bars__label" title={d.label}>
              {d.label}
            </span>
            <span className="bars__track">
              <span
                className={`bars__fill bars__fill--${d.family}`}
                style={{ width: `${Math.max(0, Math.min(100, (d.value / top) * 100))}%` }}
                role="img"
                aria-label={`${d.label}: ${format(d.value)} (${FAMILY_NAMES[d.family]})`}
              />
            </span>
            <span className="bars__value">{format(d.value)}</span>
          </li>
        ))}
      </ul>
    </figure>
  );
}

export function BarLegend() {
  return (
    <ul className="bars__legend" aria-label="Colour legend">
      {(Object.keys(FAMILY_NAMES) as BarDatum["family"][]).map((family) => (
        <li key={family}>
          <span className={`bars__swatch bars__fill--${family}`} aria-hidden="true" />
          {FAMILY_NAMES[family]}
        </li>
      ))}
    </ul>
  );
}
