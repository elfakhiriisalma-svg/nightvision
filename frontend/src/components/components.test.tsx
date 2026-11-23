import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";

import type { Job, ParamSpec } from "../api/types";
import { validateFile } from "./Dropzone";
import { CompareStage } from "./CompareStage";
import { DeleteButton } from "./DeleteButton";
import { DetectionPanel } from "./DetectionPanel";
import { ParamFields } from "./ParamFields";
import { ResultView } from "./ResultView";
import type { ParamValues } from "../lib/params";

vi.mock("../lib/histogram", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../lib/histogram")>()),
  histogramFromUrl: vi.fn().mockResolvedValue(new Array(64).fill(0.5)),
}));

const specs: ParamSpec[] = [
  { name: "gamma", label: "Gamma (empty = auto)", type: "float", default: null, minimum: 0.1, maximum: 3, step: 0.05, description: "Below 1 brightens." },
];

function Harness() {
  const [values, setValues] = useState<ParamValues>({ gamma: null });
  return (
    <>
      <ParamFields specs={specs} values={values} onChange={setValues} />
      <output data-testid="value">{String(values.gamma)}</output>
    </>
  );
}

const baseJob: Job = {
  id: "a".repeat(32), status: "done", method: "gamma", params: {}, run_detection: true, original_name: "night.png", width: 100, height: 50,
  created_at: "2026-11-23T10:00:00Z", started_at: null, finished_at: null, duration_ms: 120,
  stats_before: { mean_luminance: 0.1, contrast: 0.05, saturation_ratio: 0 },
  stats_after: { mean_luminance: 0.45, contrast: 0.2, saturation_ratio: 0.01 },
  method_info: { gamma: 0.4 }, error: null,
  detection: { status: "ok", before: [], after: [{ label: "person", score: 0.9, box: [10, 5, 50, 45] }], summary: { before_count: 0, after_count: 1 } },
  original_url: "/o.png", enhanced_url: "/e.png",
};

describe("ParamFields", () => {
  it("shows an empty 'Auto' field and reports typed values and clearing", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    const input = screen.getByLabelText(/gamma/i);
    expect(input).toHaveValue(null);
    expect(input).toHaveAttribute("placeholder", "Auto");
    await user.type(input, "0.5");
    expect(screen.getByTestId("value")).toHaveTextContent("0.5");
    await user.clear(input);
    expect(screen.getByTestId("value")).toHaveTextContent("null");
  });

  it("shows a validation message for an out-of-range value", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    await user.type(screen.getByLabelText(/gamma/i), "9");
    expect(screen.getByText(/between 0.1 and 3/)).toBeInTheDocument();
    expect(screen.getByLabelText(/gamma/i)).toHaveAttribute("aria-invalid", "true");
  });
});

describe("validateFile", () => {
  it("accepts supported images and rejects other types, empty and oversized files", () => {
    expect(validateFile(new File(["x"], "a.png", { type: "image/png" }))).toBeNull();
    expect(validateFile(new File(["x"], "a.gif", { type: "image/gif" }))).toMatch(/JPEG, PNG/);
    expect(validateFile(new File([], "a.png", { type: "image/png" }))).toMatch(/empty/);
    const big = new File(["x"], "big.png", { type: "image/png" });
    Object.defineProperty(big, "size", { value: 16 * 1024 * 1024 });
    expect(validateFile(big)).toMatch(/limit/);
  });
});

describe("DeleteButton", () => {
  it("needs two clicks to confirm", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(<DeleteButton label="Delete night.png" onConfirm={onConfirm} />);
    await user.click(screen.getByRole("button", { name: "Delete night.png" }));
    expect(onConfirm).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: /confirm/i }));
    expect(onConfirm).toHaveBeenCalledOnce();
  });
});

describe("DetectionPanel", () => {
  it("summarises counts and per-class table", () => {
    render(<DetectionPanel detection={baseJob.detection!} />);
    expect(screen.getByText(/1 more after enhancement/)).toBeInTheDocument();
    expect(screen.getByRole("row", { name: /person 0 1/ })).toBeInTheDocument();
  });

  it("explains when detection could not run", () => {
    render(<DetectionPanel detection={{ status: "unavailable", message: "no weights offline" }} />);
    expect(screen.getByText(/could not run/i)).toBeInTheDocument();
    expect(screen.getByText("Technical details")).toBeInTheDocument();
    expect(screen.getByText(/no weights offline/)).toBeInTheDocument();
  });

  it("explains when detection is disabled, without technical details", () => {
    render(<DetectionPanel detection={{ status: "disabled", message: "Detection is disabled on this server." }} />);
    expect(screen.getByText(/turned off/i)).toBeInTheDocument();
    expect(screen.queryByText("Technical details")).not.toBeInTheDocument();
  });
});

describe("CompareStage", () => {
  const job = { ...baseJob, original_url: "/o.png", enhanced_url: "/e.png" };

  it("moves the comparison with the slider and can hide detection boxes", () => {
    const { container } = render(<CompareStage job={job} />);
    const slider = screen.getByRole("slider", { name: /comparison position/i });
    expect(slider).toHaveValue("50");
    fireEvent.change(slider, { target: { value: "20" } });
    expect(slider).toHaveAttribute("aria-valuetext", "20% original, 80% enhanced");
    expect(container.querySelector(".stage__before")).toHaveStyle({ clipPath: "inset(0 80% 0 0)" });

    expect(container.querySelectorAll(".stage__box")).toHaveLength(1);
    fireEvent.click(screen.getByLabelText(/show detected objects/i));
    expect(container.querySelectorAll(".stage__box")).toHaveLength(0);
  });

  it("has no detection toggle when detection did not run", () => {
    render(<CompareStage job={{ ...job, detection: null }} />);
    expect(screen.queryByLabelText(/show detected objects/i)).not.toBeInTheDocument();
  });
});

describe("ResultView", () => {
  it("shows a waiting state while running, an error when failed, and the result when done", () => {
    const { rerender } = render(<ResultView job={{ ...baseJob, status: "running", enhanced_url: null }} />);
    expect(screen.getByRole("status")).toHaveTextContent(/enhancing your image/i);
    rerender(<ResultView job={{ ...baseJob, status: "failed", enhanced_url: null, error: "enhancer exploded" }} />);
    expect(screen.getByRole("alert")).toHaveTextContent("enhancer exploded");
    rerender(<ResultView job={baseJob} />);
    expect(screen.getByRole("slider")).toBeInTheDocument();
    expect(screen.getByText("Mean brightness")).toBeInTheDocument();
  });
});
