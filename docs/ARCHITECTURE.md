# Architecture

## Data flow

```
Browser (React) --/api--> nginx --> FastAPI
                                      |  POST /jobs: validate upload, decode, store PNG, insert job (pending)
                                      v
                              single-worker queue
                                      |  enhancer.enhance()  (gamma | CLAHE | diffusion A/B/C)
                                      |  brightness statistics
                                      |  detector on original + enhanced (optional, never fails the job)
                                      v
                         SQLite (jobs)  +  data/uploads, data/results (PNG)
Browser polls GET /jobs/{id} every second until status is done or failed.
```

## Decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| FastAPI + Pydantic | typed contracts, automatic OpenAPI, easy to serve PyTorch | async is mostly unused: heavy work goes to a worker thread |
| Single worker thread | one shared diffusion model, serial GPU/CPU use | no parallelism; a job queue (Celery/RQ) is the next step for several users |
| SQLite | zero setup, enough for one instance | no concurrent writers at scale; swap `NV_DATABASE_URL` for PostgreSQL |
| `ml/` as an installable package | training, evaluation and backend share the same illumination, baselines and detector | backend depends on the package (light install, no PyTorch) |
| Torch imported lazily | backend and tests run without PyTorch | diffusion/detection reported as unavailable instead of crashing |
| Strategy pattern for enhancers | adding a method is one class plus one registry line; parameters are declarative, so the UI form and server validation come from the same specs | |
| Own U-Net/DDPM | "trained from scratch" requirement; no hidden pretrained weights | less tuned than mature libraries |
| Tiled inference | any image size with a model trained on 128 px patches | possible seams |
| Native range input for the slider | keyboard, touch and screen-reader support without custom code | styling limited to an overlay |
| Histogram in the browser | no server cost, immediate | needs same-origin images (nginx/Vite proxy) |

## ML decisions

| Decision | Why | Trade-off |
|---|---|---|
| Gamma-guided DDIM sampling (default) | pure eps-prediction sampling gave per-tile colour blotches; starting from a noised gamma image fixes it without retraining | output inherits gamma's brightness/colour; not a from-scratch generation |
| Strength chosen on validation | the test set stays untouched | only 12 validation images used |
| v-prediction and residual option implemented | removes the instability at the first sampling steps | retraining needed; its result is reported separately |
| Optional gray-world white balance (off by default) | cheap colour correction on request | not learned; can over-correct |
| Paired bootstrap on per-image scores | tells whether A/B/C differences are real | 100 test images only |

## Extending

- New method: subclass `Enhancer` (`backend/app/services/enhancers/base.py`), add it in `registry.py`.
- New metric in the benchmark: add it to `evaluate.py`, to `BenchmarkEntry` (backend schema and frontend type) and to `COLUMNS` in `BenchmarksPage.tsx`.
- Report schema shared by `ml` and backend: `backend/app/schemas/metrics.py` (`BenchmarkReport`).
