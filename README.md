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

- **Enhance**: upload a dark image, choose a method (gamma, CLAHE, diffusion A/B/C), get a before/after slider with a brightness histogram. Diffusion methods expose `steps`, `seed`, `guide_strength` (default 0.8) and an optional `white_balance` (default 0 = off).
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

## Sampling: why the default is "gamma-guided"

With these weights, **pure** sampling (start from random noise, 25 DDIM steps) gives images with per-tile colour blotches (PSNR about 10 dB, worse than the dark input in LPIPS). Cause: the model predicts the noise; near the first sampling step the clean-image estimate divides by a tiny number (about 4e-5), so a tiny error in the prediction becomes a random colour per tile.

The default sampler therefore starts from the **gamma-corrected photo, noised to step `round(0.8 * 999)`** (SDEdit-style), and lets the model denoise from there. The strength 0.8 was chosen on the **validation** set (12 images), never on the test set. Consequence to keep in mind: the result partly **inherits gamma's brightness and colour**; it is "gamma-guided diffusion", not a from-scratch generation.

A second fix, **v-prediction + residual** (`--prediction v --residual`), was used to train the variant `B_v2` (condition = dark image + illumination map, like B). With it, even pure sampling gives usable images (PSNR 18.4 dB instead of about 10 dB); see "Variant B_v2" in the results section.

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
  --guide-strength 0.8 --lpips --out results/benchmark.json
# add --exdark-images ... --exdark-annotations ... for the detection part (not run for the reported results)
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
| `NV_MAX_SIDE` | `2048` | larger images are downscaled (use 640 on CPU: faster and fewer coloured blocks) |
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

## Results (LOL-v2 Real_captured, 100 held-out test pairs)

DDIM 25 steps, one training seed per variant, 30 000 steps each, GPU Tesla T4. `guided` = gamma-guided sampling (strength 0.8, chosen on validation). Higher is better for PSNR and SSIM, lower for LPIPS. Source: `results/benchmark.json`.

| Method | PSNR (dB) | SSIM | LPIPS | ms / image |
|---|---|---|---|---|
| Input (dark) | 9.72 | 0.196 | 0.519 | - |
| Gamma (auto) | 18.93 | 0.643 | 0.414 | 4 |
| CLAHE | 12.30 | 0.477 | 0.420 | 4 |
| Diffusion A, pure | 10.36 | 0.567 | 0.578 | 11 424 |
| Diffusion B, pure | 10.25 | 0.562 | 0.582 | 11 470 |
| Diffusion C, pure | 10.33 | 0.578 | 0.552 | 11 466 |
| Diffusion A, guided | 20.75 | 0.846 | 0.162 | 11 459 |
| Diffusion B, guided | 20.73 | 0.847 | 0.166 | 11 476 |
| **Diffusion C, guided** | **20.84** | **0.851** | **0.155** | 11 469 |
| Diffusion B_v2, pure | 18.44 | 0.821 | 0.168 | 12 472 |
| **Diffusion B_v2, guided** | **21.71** | **0.859** | **0.142** | 12 507 |

What can and cannot be concluded:

- **Pure sampling fails** with the current weights (see above). That is reported, not hidden.
- **Guided diffusion beats gamma** on all three metrics (about +1.8 dB PSNR, +0.2 SSIM, LPIPS 0.16 against 0.41). Part of that comes from starting at gamma's image.
- **A, B and C are very close.** The bootstrap below shows tiny but consistent differences on this test set (about 0.1 dB); see the caveats on what that does and does not prove.
- Inference is slow (about 11.5 s per image on a T4); gamma takes milliseconds.

### Paired bootstrap (100 test images, 10 000 resamples, 95 % intervals)

Full output: `results/bootstrap_guided.md`. Differences are computed per image, on the same images.

| Comparison | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| gamma → guided A | +1.83 [+1.54, +2.13] | +0.203 [+0.180, +0.225] | -0.252 [-0.286, -0.219] |
| gamma → guided B | +1.80 [+1.52, +2.11] | +0.204 [+0.181, +0.228] | -0.248 [-0.283, -0.215] |
| gamma → guided C | +1.91 [+1.61, +2.23] | +0.208 [+0.185, +0.232] | -0.260 [-0.294, -0.226] |
| A → C | +0.086 [+0.069, +0.104] | +0.006 [+0.004, +0.007] | -0.007 [-0.009, -0.006] |
| B → C | +0.108 [+0.090, +0.127] | +0.004 [+0.003, +0.005] | -0.011 [-0.013, -0.009] |
| B → A | +0.022 [+0.012, +0.033] | +0.002 [0.000, +0.003] (includes 0) | -0.004 [-0.006, -0.002] |

(Signs are written as "improvement from the first to the second"; for LPIPS a negative number is an improvement. All intervals except the SSIM of B → A exclude zero.)

How to read it:

- **Guided diffusion beats gamma, clearly.** All three metrics, all three variants, intervals far from zero. Part of this comes from starting at gamma's image.
- **C > A > B on this test set, by very small margins.** The ordering is statistically detectable across the 100 images (C better than A by 0.09 dB, 0.006 SSIM, 0.007 LPIPS). These gaps are far below what the eye can see.
- **The illumination map (B) did not help**: B is slightly behind A. The edge loss (C) gives the best numbers.
- **Caveat that limits the claim:** the intervals only measure variation between images. Each variant was trained **once**, so they say nothing about variation between training runs. A difference of 0.09 dB can be within seed noise. We therefore report an ordering, not a proven benefit of the edge loss.



### Variant B_v2 (v-prediction + residual)

`B_v2` has the same network and data as B, trained for 30 000 steps with two changes **at the same time**: the network predicts `v` instead of the noise, and it outputs a residual added to the dark image. Results on the same 100 test images (rows in the table above, also in `results/benchmark_v2.json`):

- **Pure sampling now works**: PSNR 18.44 / SSIM 0.821 / LPIPS 0.168 (against about 10 dB / 0.56 / 0.58 for A, B and C). Dividing by a tiny number near the first step no longer happens with `v`.
- **Guided (0.8)**: PSNR 21.71 / SSIM 0.859 / LPIPS 0.142, the best row of the table (about +0.9 dB over C guided).

What this does **not** prove:

- Two changes were made at once (v-prediction and residual), so we cannot say which one helps.
- One training run, no bootstrap and no second seed for B_v2: the +0.9 dB is not backed by an interval.
- The residual uses the dark image as a starting point, which is close to what gamma does, so "pure" B_v2 is not completely independent of a brightening prior.
- Looked at by eye on two photos only: on a night parking photo, flat colour patches on the wall and a brown-olive cast remain, even with guidance 0.8 or 1.0; on an illustration of a cat the result looks natural.
- In the application, the method "Diffusion B (v2)" appears only if `weights/diffusion_b_v2.pt` exists (the weights are not in the repository).

### Not measured

- **Object detection on ExDark (mAP, recall) was not run.** The code exists (`ml/nightvision_ml/exdark.py`, `detection.py`) and is unit-tested on synthetic data, but it was never run on the real dataset, so no detection result is claimed.
- Quality on real night photographs has only been looked at on two photos, by eye, not measured.

## Article

A written article (in English, 12 pages) describes the dataset and its preparation, the architecture, the experiments, the metrics, the generated images, the analysis, the advantages, the limitations and the directions for improvement: [docs/article/NightVision_Gen_Article.pdf](docs/article/NightVision_Gen_Article.pdf). Its numbers are those of the Results section above.

## Screenshots of the application

Screenshots of the web interface (taken from a test run of this code; they are illustrations, not results to cite).

| | |
| --- | --- |
| ![Enhance page](docs/screenshots/01_enhance_page.jpg) | ![Settings of the diffusion methods](docs/screenshots/02_settings.jpg) |
| *Enhance page: choose a photo and a method.* | *Settings: DDIM steps, seed, gamma guidance, white balance, detection check.* |
| ![Waiting in the queue](docs/screenshots/04_queue.jpg) | ![History](docs/screenshots/06_history.jpg) |
| *A job waits in the queue; the page updates by itself.* | *History of the jobs, with filters by method and status.* |

![Result page](docs/screenshots/03_result.jpg)

*Result page: before/after slider, brightness histogram and statistics that need no reference image.*

![Object detection before and after](docs/screenshots/05_object_detection.jpg)

*Optional COCO object detection on the original and the enhanced photo. The detector can be wrong (here it labels an elevator door as a refrigerator).*

![Known limit: coloured blocks](docs/screenshots/07_known_limit_blocks.jpg)

*Known limit: on a large screenshot of a compressed photo, the diffusion model produces coloured blocks that follow the tile grid (see Limitations).*

The benchmark numbers are in the Results section above and on the Benchmarks page of the application.

## Tests and what was verified

```bash
make test        # ml (pytest) + backend (pytest) + frontend (vitest)
```

Verified automatically: **56 ML tests, 36 backend tests, 22 frontend tests** pass.

- ML package: splits and leakage checks, model, tiled and guided inference, v-prediction algebra, a real tiny training run, checkpoint resume, the benchmark script on synthetic images, paired bootstrap statistics.
- Backend: API contract, validation, security cases, failure handling, the diffusion methods end to end (also with the real trained model C on CPU), the real `benchmark.json` is parsed by the benchmark endpoint.
- Frontend: type-check, production build, unit and component tests.

**Not verified** (be honest about it in the report):

- ExDark: folder layout, annotation format and the mAP path were never run on the real dataset.
- Docker images were written but never built.
- The web interface was not opened in a real browser by the assistant; run it once yourself (below).
- Models C and B_v2 were run inside the application (on CPU, with a 400 px photo); A and B use the same code path as C.
- Training and evaluation on Kaggle were run by the project author; the numbers above come from the author's logs and `benchmark.json`.

### Run the application locally

```bash
# terminal 1 (from the repository root)
pip install -e ml[eval] && pip install -r backend/requirements.txt   # or: make install-ml
cp /path/to/diffusion_c.pt weights/diffusion_c.pt                    # likewise a and b
python -m uvicorn app.main:create_app --factory --app-dir backend --port 8000   # run from the repository root
# terminal 2
cd frontend && npm install && npm run dev                            # http://localhost:5173
```

On CPU a 256x192 image takes about 25 s at 10 steps.

## Limitations

- **Pure diffusion sampling does not work with the weights of A, B and C**; their reported quality relies on gamma guidance. B_v2 (v-prediction + residual) fixes most of it (pure 18.4 dB) but is a single run, not tested with a bootstrap. Trained only on LOL-v2 (620 training pairs), one seed per variant.
- **Colour:** the result inherits gamma's global brightening (target mean luminance 0.45). On night scenes that should stay dark, the sky becomes bright; a dominant ambient colour (e.g. blue-green) is amplified, not corrected. The optional gray-world white balance helps only on some photos, is not learned and was judged by eye on two photos.
- **Compressed or large dark photos:** the guided start keeps the low-frequency colour of the gamma image. JPEG blocks (and chroma blocks) in dark areas are strongly amplified by gamma and the model does not always remove them: on large photos or screenshots of photos, coloured blocks that follow the 128 px tile grid can remain. Reducing the image (`NV_MAX_SIDE`, e.g. 640) removes most of them and also makes CPU inference much faster. Observed on two photos by eye, not measured.
- **Blur:** the model cannot recover detail that the dark photo does not contain (silhouettes against a bright background stay dark and flat).
- Tiles are denoised independently (128 px, 32 px overlap), so faint seams can appear on large images.
- A/B/C differences are small; see the bootstrap section before claiming any gain.
- LOL (indoor) and ExDark (varied scenes) differ strongly: expect a domain shift; detection was not evaluated.
- Database tables are created at startup; there is no Alembic migration history yet.
- There is no authentication or rate limiting: run it on a trusted network or behind a reverse proxy that provides them.

### Future work

Separate the effect of v-prediction from the effect of the residual (two trainings), repeat B_v2 with several seeds and compute a bootstrap; evaluate on ExDark with the frozen detector; learn colour correction instead of gamma; more seeds and training data.

## Security notes

Uploaded files are decoded, validated, re-encoded as PNG and bounded in size and pixels; the original bytes are never stored or served. File names are used for display only, never as paths. Job ids are validated. CORS is restricted to configured origins. The container runs as a non-root user. No secrets are used.

## Course constraints (brief)

- Partitions are frozen in `splits.json` (hash-checked, overlap-checked); the validation set comes from the official train set; the official test is never used for training or model selection.
- Pretrained networks are used only for evaluation (COCO detector, LPIPS). No pretrained network is used inside a training loss.
- ExDark is used for detection evaluation only.
- Ablations A/B/C use the same architecture, data and training budget; classical references are gamma and CLAHE.

## Declaration of external code and AI assistance

> **DRAFT: the author must read, correct and sign off this section before submission.**

- The code in this repository was written **with an AI assistant (Claude, by Anthropic)**, which produced the implementation and the tests in step-by-step sessions with the author. The author ran the Kaggle training and evaluation, pushed the commits, observed the results and decided the choices below. [AUTHOR: state precisely what you wrote, changed, reviewed and understood.]
- No code from `lucidrains/denoising-diffusion-pytorch` or RetinexNet was copied: the U-Net and DDPM are written from scratch (DDPM: Ho et al. 2020; cosine schedule: Nichol and Dhariwal 2021; DDIM: Song et al. 2021; SDEdit-style guided start: Meng et al. 2022; v-prediction: Salimans and Ho 2022).
- Libraries used: PyTorch, torchvision, torchmetrics, lpips (evaluation only), OpenCV, FastAPI, SQLAlchemy, React, TanStack Query, Vite.
- Pretrained networks are used for evaluation only (COCO Faster R-CNN, LPIPS-AlexNet).
- Decisions made by the author with the assistant's advice: keeping 30 000 training steps, strength of the guided sampling, not adding colour correction by default, how to report A/B/C honestly. [AUTHOR: add your own contributions.]

## Project layout

```
ml/nightvision_ml/   data/ (splits, datasets)  models/ (unet, diffusion)  train.py  inference.py
                     evaluate.py  exdark.py  detection.py  metrics.py  classical.py  illumination.py
backend/app/         api/  core/  db/  schemas/  services/ (enhancers, detection, jobs, benchmark)
frontend/src/        api/  components/  pages/  lib/  styles/
docs/                ARCHITECTURE.md  DATA_CARD.md  KAGGLE_GUIDE.md
```
