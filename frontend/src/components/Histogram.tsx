import { useEffect, useState } from "react";

import { BINS, histogramFromUrl } from "../lib/histogram";

const W = 256;
const H = 64;

function areaPath(values: number[]): string {
  const step = W / values.length;
  const top = values.map((v, i) => `${(i * step).toFixed(1)},${(H - v * (H - 4)).toFixed(1)}`);
  return `M0,${H} L${top.join(" L")} L${W},${H} Z`;
}

interface Props {
  beforeUrl: string;
  afterUrl: string;
}

export function Histogram({ beforeUrl, afterUrl }: Props) {
  const [data, setData] = useState<{ before: number[]; after: number[] } | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setData(null);
    setFailed(false);
    Promise.all([histogramFromUrl(beforeUrl), histogramFromUrl(afterUrl)])
      .then(([before, after]) => {
        if (!cancelled) setData({ before, after });
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [beforeUrl, afterUrl]);

  if (failed) return <p className="hist__note">The brightness histogram could not be computed for this image.</p>;
  return (
    <div className="hist">
      <div className="hist__head">
        <span className="hist__title">Brightness distribution</span>
        <span className="hist__legend">
          <span>
            <span className="hist__swatch" style={{ background: "#7c89a3" }} />
            Before
          </span>
          <span>
            <span className="hist__swatch" style={{ background: "var(--amber)" }} />
            After
          </span>
        </span>
      </div>
      <svg
        className="hist__svg"
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        role="img"
        aria-label="Histogram of pixel brightness before and after enhancement, from dark on the left to bright on the right"
        data-bins={BINS}
      >
        {data && (
          <>
            <path d={areaPath(data.before)} fill="#7c89a3" fillOpacity="0.55" />
            <path d={areaPath(data.after)} fill="#ffb454" fillOpacity="0.65" />
          </>
        )}
      </svg>
      <div className="hist__axis" aria-hidden="true">
        <span>Dark</span>
        <span>Bright</span>
      </div>
    </div>
  );
}
