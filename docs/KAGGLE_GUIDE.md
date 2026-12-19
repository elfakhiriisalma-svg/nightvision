# Training on Kaggle

## Budget

Kaggle gives about 30 GPU hours per week per account (check at the start). Train A, B and C as three separate sessions, one variant per account if possible, with the **same** `--max-steps`, batch size and seed so the ablation is fair.

## Notebook cells

```python
# 1. Install the package from your repository (internet must be enabled in the notebook settings)
!git clone https://github.com/<you>/nightvision.git
!pip install -q -e "nightvision/ml[eval]"
```

```python
# 2. Add LOL-v2 as a Kaggle dataset and check its folder names
!ls /kaggle/input
```

```python
# 3. Frozen partitions: create once, commit splits.json to the repository, reuse it in every session
!python -m nightvision_ml.prepare_splits --data-root /kaggle/input/<lol-v2>/Real_captured \
  --train-low Train/Low --train-normal Train/Normal \
  --test-low Test/Low --test-normal Test/Normal --out splits.json
```

```python
# 4. Train one variant (repeat with --variant A, B, C and the same other arguments)
!python -m nightvision_ml.train --variant B --data-root /kaggle/input/<lol-v2>/Real_captured \
  --splits splits.json --out /kaggle/working/runs/B --max-steps 60000 --batch-size 16 --amp --ckpt-minutes 30
```

## What was actually run

- Dataset added through *Add Input*; it appears under `/kaggle/input/datasets/<owner>/<name>/` (check with `ls`).
- The repository must be **public** when the notebook clones it (set it back to private afterwards).
- Use *Save Version > Save & Run All (Commit)*: it runs in the background and survives closing the tab. Do not also run the same cell in an interactive session (it wastes GPU quota). Sessions die after inactivity and `/kaggle/working` is then lost.
- Training: `--max-steps 30000 --val-every 2000 --log-every 200 --amp`, variants A, B, C with identical settings.

## Evaluation commands

```bash
# strength choice: run on the VALIDATION set only
python -m nightvision_ml.evaluate ... --split val --guide-strength 0.6 --skip-pure --out sweep_06.json
# final benchmark on the test set
python -m nightvision_ml.evaluate --data-root ... --splits splits.json \
  --ckpt A=runs/A/weights.pt --ckpt B=runs/B/weights.pt --ckpt C=runs/C/weights.pt \
  --guide-strength 0.8 --lpips --out benchmark.json
# paired bootstrap (guided methods only, per-image scores)
python -m nightvision_ml.evaluate ... --guide-strength 0.8 --skip-pure --lpips \
  --per-image-out per_image.json --out benchmark_guided.json
python -m nightvision_ml.stats per_image.json --out stats.json
# v-prediction + residual variant (suffix after the variant letter names it)
python -m nightvision_ml.train --variant B --prediction v --residual --out runs/B_v2 ...
python -m nightvision_ml.evaluate ... --ckpt B_v2=runs/B_v2/weights.pt
```

## Sessions get interrupted

A checkpoint (`last.pt`) is written every 30 minutes and at the end. Download or save the output folder as a Kaggle dataset, then in the next session copy it back and add `--resume`; the script refuses to resume if the model configuration differs.

## Fallback rule (from the brief)

If the reference model A has produced no usable samples at the end of week 4, reduce the patch size or the number of steps with your supervisor instead of training longer.

## Choosing the DDIM steps

Sampling cost is linear in the number of steps. Evaluate with the default (25) and report the time per image; compare 10, 25 and 50 steps on a few test images before the final benchmark.

## After training

```bash
cp runs/A/weights.pt weights/diffusion_a.pt   # likewise B and C
python -m nightvision_ml.evaluate ... --out results/benchmark.json
```

Restart the backend (or `docker compose up`): the methods become available and the Benchmarks page fills in.

## Things to report honestly

GPU hours actually used, one seed per variant, domain shift LOL to ExDark, and any drop in mAP after enhancement. Bootstrap 95 % confidence intervals (`nightvision_ml.stats`) must exclude zero before a gain is claimed.
