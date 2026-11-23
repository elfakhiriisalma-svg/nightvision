import { useId, useMemo, useState } from "react";

import type { DetectionResult, Job } from "../api/types";
import { toPercentBoxes, type DrawnBox } from "../lib/boxes";
import { Histogram } from "./Histogram";
import "./CompareStage.css";

function Boxes({ boxes, tone }: { boxes: DrawnBox[]; tone: "before" | "after" }) {
  return (
    <div className="stage__boxes" aria-hidden="true">
      {boxes.map((box, index) => (
        <div
          key={index}
          className={`stage__box stage__box--${tone}`}
          style={{ left: `${box.left}%`, top: `${box.top}%`, width: `${box.width}%`, height: `${box.height}%` }}
        >
          <span className="stage__box-label">
            {box.label} {Math.round(box.score * 100)}%
          </span>
        </div>
      ))}
    </div>
  );
}

interface Props {
  job: Job & { original_url: string; enhanced_url: string };
}

export function CompareStage({ job }: Props) {
  const rangeId = useId();
  const [position, setPosition] = useState(50);
  const [showBoxes, setShowBoxes] = useState(true);

  const detection: Extract<DetectionResult, { status: "ok" }> | null = job.detection?.status === "ok" ? job.detection : null;
  const before = useMemo(() => (detection ? toPercentBoxes(detection.before, job.width, job.height) : []), [detection, job.width, job.height]);
  const after = useMemo(() => (detection ? toPercentBoxes(detection.after, job.width, job.height) : []), [detection, job.width, job.height]);

  return (
    <section className="stage" aria-label="Before and after comparison">
      <div className="stage__toolbar">
        <h2 className="stage__title">Before and after</h2>
        {detection && (
          <label className="stage__toggle">
            <input type="checkbox" checked={showBoxes} onChange={(event) => setShowBoxes(event.target.checked)} />
            Show detected objects
          </label>
        )}
      </div>

      <div className="stage__viewport" style={{ aspectRatio: `${job.width} / ${job.height}` }}>
        <img className="stage__img" src={job.enhanced_url} alt={`Enhanced version of ${job.original_name}`} />
        <div className="stage__before" style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}>
          <img className="stage__img" src={job.original_url} alt={`Original ${job.original_name}`} />
        </div>
        {showBoxes && detection && (
          <>
            <div className="stage__layer" style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}>
              <Boxes boxes={before} tone="before" />
            </div>
            <div className="stage__layer" style={{ clipPath: `inset(0 0 0 ${position}%)` }}>
              <Boxes boxes={after} tone="after" />
            </div>
          </>
        )}
        <span className="stage__tag stage__tag--before">Before</span>
        <span className="stage__tag stage__tag--after">After</span>
        <div className="stage__handle" style={{ left: `${position}%` }} aria-hidden="true">
          <span className="stage__grip" />
        </div>
        <label htmlFor={rangeId} className="visually-hidden">
          Comparison position: share of the image shown as original
        </label>
        <input
          id={rangeId}
          className="stage__range"
          type="range"
          min={0}
          max={100}
          step={1}
          value={position}
          aria-valuetext={`${position}% original, ${100 - position}% enhanced`}
          onChange={(event) => setPosition(Number(event.target.value))}
        />
      </div>

      <Histogram beforeUrl={job.original_url} afterUrl={job.enhanced_url} />
    </section>
  );
}
