# NightVision

Low-light image enhancement with a **Retinex-guided conditional diffusion model** trained from scratch, plus a web application to try it and to measure whether enhancement helps **object detection**.

Course project: *IA générative visuelle*, sheet 10 (NightVision Gen).

The repository has three parts:

| Folder | What it is |
|---|---|
| `ml/` | PyTorch package: diffusion model (variants A/B/C), training, tiled DDIM inference, evaluation (PSNR/SSIM/LPIPS, ExDark detection), classical baselines |
| `backend/` | FastAPI service: upload, enhancement jobs, detection, history, benchmark endpoint |
| `frontend/` | React + TypeScript app: Enhance, Benchmarks, History |

## What it does

- **Enhance**: upload a dark image, choose a method (gamma, CLAHE, diffusion A/B/C), get a before/after slider with a brightness histogram.
- **Detection before/after**: a frozen COCO detector (Faster R-CNN) runs on the original and the enhanced image; boxes are drawn on each side of the slider.
- **Benchmarks**: PSNR, SSIM, LPIPS, mAP, recall and inference time for every method, read from the report written by the evaluation script. Without a report the page says so; it never shows made-up numbers.
- **History**: every job is stored (SQLite), filterable, paginated, deletable.

## The models

All three variants share one U-Net denoiser and a cosine noise schedule (1000 steps); sampling uses DDIM with few steps.

| Variant | Condition | Training loss |
|---|---|---|
| **A** (reference) | dark image | noise prediction (MSE) |
| **B** | dark image + illumination map | noise prediction (MSE) |
| **C** | dark image + illumination map | MSE + edge-preservation loss on the predicted clean image |

The illumination map is training-free: max over RGB channels, Gaussian-smoothed (`ml/nightvision_ml/illumination.py`). Retinex is a guide, not an independent generator. Classical references: gamma (automatic) and CLAHE.

The edge loss compares Sobel gradient magnitudes of the predicted and the true clean image, weighted by the cumulative alpha of the timestep, because the clean image predicted from a very noisy input is unreliable.

## Quick start

### 1. Backend and frontend (no GPU, no PyTorch needed)

```bash
make install            # pip install -e ml + backend deps, npm install
make dev-backend        # http://localhost:8000  (docs: /docs)
make dev-frontend       # http://localhost:5173
```

Without PyTorch you can use gamma and CLAHE. The diffusion methods are listed as *not available* with the reason shown in the interface; detection is reported as unavailable and the job still succeeds.

### 2. Diffusion methods and detection

```bash
make install-ml         # torch, torchvision, torchmetrics, lpips, pycocotools
```

Put trained weights in `weights/` as `diffusion_a.pt`, `diffusion_b.pt`, `diffusion_c.pt`. The detector downloads its COCO weights on first use (set `TORCH_HOME` to choose the cache).

### 3. Train and evaluate (Kaggle/Colab)

See [`docs/KAGGLE_GUIDE.md`](docs/KAGGLE_GUIDE.md). In short:

```bash
python -m nightvision_ml.prepare_splits --data-root data/LOL-v2/Real_captured \
  --train-low Train/Low --train-normal Train/Normal --test-low Test/Low --test-normal Test/Normal --out splits.json
python -m nightvision_ml.train --variant B --data-root data/LOL-v2/Real_captured --splits splits.json --out runs/B --amp
python -m nightvision_ml.evaluate --data-root data/LOL-v2/Real_captured --splits splits.json \
  --ckpt A=runs/A/weights.pt --ckpt B=runs/B/weights.pt --ckpt C=runs/C/weights.pt \
  --exdark-images data/exdark/images --exdark-annotations data/exdark/annotations --lpips --out results/benchmark.json
```

### 4. Docker

```bash
cp .env.example .env     # set WITH_ML=true to include PyTorch in the backend image
make up                  # http://localhost:8080
```

## Configuration

All backend settings are environment variables with the `NV_` prefix (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `NV_DATA_DIR` | `./data` | uploads, results, SQLite database |
| `NV_WEIGHTS_DIR` | `./weights` | `diffusion_{a,b,c}.pt` |
| `NV_BENCHMARK_PATH` | `./results/benchmark.json` | report from `nightvision_ml.evaluate` |
| `NV_MAX_UPLOAD_MB` | `15` | upload limit (nginx limit in `frontend/nginx.conf` must be at least this) |
| `NV_MAX_SIDE` | `2048` | larger images are downscaled |
| `NV_JOB_EXECUTION` | `thread` | `inline` runs jobs during the request (used by tests) |
| `NV_DEVICE` | `cpu` | `cuda` to use a GPU |
| `NV_CORS_ORIGINS` | `["http://localhost:5173"]` | JSON list of allowed origins |

## API

Interactive documentation at `/docs`. Main routes under `/api/v1`:

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | status, available methods |
| GET | `/methods` | methods, parameters, availability and reason |
| POST | `/jobs` | multipart: `file`, `method`, `params` (JSON), `run_detection`; returns `202` |
| GET | `/jobs` | list (`limit`, `offset`, `method`, `status`) |
| GET | `/jobs/{id}` | job state, statistics, detections |
| GET | `/jobs/{id}/images/{original\|enhanced}` | PNG |
| DELETE | `/jobs/{id}` | delete job and files |
| GET | `/metrics/benchmark` | benchmark report or `{available: false}` |
| GET | `/metrics/summary` | usage statistics |

## Tests and what was verified

```bash
make test        # ml (pytest) + backend (pytest) + frontend (vitest)
```

Verified in the development environment (CPU, no GPU):

- ML package: unit and integration tests, including a real tiny training run, checkpoint resume, config-mismatch refusal, tiled inference determinism and the full benchmark script on synthetic images.
- Backend: API contract, validation, security cases (bad uploads, size and pixel limits, ids, CORS), failure handling, and the diffusion method end to end with real (untrained, tiny) weights.
- Frontend: type-check, production build, unit and component tests.

**Not verified** (you need to check these on your side):

- **No model was trained here.** There is no GPU, no dataset and the weights do not exist yet, so no quality result (PSNR, mAP...) exists. The benchmark page stays empty until you produce `benchmark.json`.
- The COCO detector (needs a download of pretrained weights), LPIPS, and the ExDark mAP path (`torchmetrics`) were not run against real data. The ExDark annotation parser rests on an assumed file format, documented in `ml/nightvision_ml/exdark.py`: check it against your copy of the dataset.
- The dataset folder names and the pairing by numeric id (`low00001.png` with `normal00001.png`) must be checked against your copy of LOL-v2.
- Docker images were written but not built in this environment.
- The interface was type-checked and tested with a component test runner, but not opened in a real browser here.

## Limitations

- Tiles are denoised independently (128 px, 32 px overlap), so faint seams can appear on large images.
- One training seed per variant is realistic on free GPUs; report it as a limitation, and do not claim a gain when confidence intervals overlap (the brief asks for bootstrap intervals on the main metric: add them to your evaluation if you claim improvements).
- LOL (indoor) and ExDark (varied scenes) differ strongly: expect a domain shift, and a possible drop in mAP after enhancement. That is an acceptable, reportable result.
- Database tables are created at startup; there is no Alembic migration history yet. Add one before changing the schema in production.
- There is no authentication or rate limiting: run it on a trusted network or behind a reverse proxy that provides them.

## Security notes

Uploaded files are decoded, validated, re-encoded as PNG and bounded in size and pixels; the original bytes are never stored or served. File names are used for display only, never as paths. Job ids are validated. CORS is restricted to configured origins. The container runs as a non-root user. No secrets are used.

## Course constraints (brief)

- Partitions are frozen in `splits.json` (hash-checked, overlap-checked); the validation set comes from the official train set; the official test is never used for training or model selection.
- Pretrained networks are used only for evaluation (COCO detector, LPIPS). No pretrained network is used inside a training loss.
- ExDark is used for detection evaluation only.
- Ablations A/B/C use the same architecture, data and training budget; classical references are gamma and CLAHE.

## Declaration of external code and AI assistance

> **To complete before submission.** The brief requires declaring any reused code and any use of a generative-AI tool in this README, and keeping the group's own contribution identifiable (commits, modules).
>
> - The code in this repository was written with the help of an AI assistant (Claude, by Anthropic). State here which parts, and what your group changed, reviewed and understood.
> - No code from `lucidrains/denoising-diffusion-pytorch` or RetinexNet was copied: the U-Net and DDPM are written from scratch (the DDPM follows Ho et al. 2020, the cosine schedule Nichol and Dhariwal 2021, DDIM Song et al. 2021).
> - Add your own contributions per member (the report must list them).

## Project layout

```
ml/nightvision_ml/   data/ (splits, datasets)  models/ (unet, diffusion)  train.py  inference.py
                     evaluate.py  exdark.py  detection.py  metrics.py  classical.py  illumination.py
backend/app/         api/  core/  db/  schemas/  services/ (enhancers, detection, jobs, benchmark)
frontend/src/        api/  components/  pages/  lib/  styles/
docs/                ARCHITECTURE.md  DATA_CARD.md  KAGGLE_GUIDE.md
```
