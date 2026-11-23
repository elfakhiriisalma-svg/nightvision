# Data card

The brief requires a data card. Complete the bracketed fields with what you actually use and measure.

## Datasets used

| Dataset | Role | Partition | Licence/access |
|---|---|---|---|
| LOL-v2 (real-captured subset), optionally LOL-v1 | training (patches), validation, reference-based test | official Train split, with a validation set carved out of it (`splits.json`, seed 42, 10 %); official Test split reserved for evaluation | [check the licence of your copy] |
| ExDark | detection evaluation only, never training | stratified subset (default 1000 images, 12 classes, seed 42) | [check the licence of your copy] |
| COCO (pretrained detector weights) | frozen evaluator | not applicable | torchvision weights |

LOL-v1 has only 15 test pairs, too few to conclude; use LOL-v2 or declare the combination.

## Partitions and leakage controls

- `splits.json` is written once by `prepare_splits`, contains SHA-256 hashes per partition and is verified on every load (hash mismatch or any file shared between partitions raises an error).
- The validation set is used for checkpoint selection only. The official test set is never used to train, tune hyperparameters or choose thresholds.
- Not controllable from file names: several captures of the same scene in different partitions. [State whether you checked.]

## Generated and restored data

The application produces enhanced images (PNG) for uploaded photos. They are stored per job with the method and parameters in the database. They are model outputs, not captured data, and must not be treated as ground truth. [If you publish enhanced datasets, describe the folder layout and metadata here.]

## Known limitations and risks

- LOL scenes are indoor; ExDark scenes are varied and outdoor: expect a domain shift.
- Reference images of paired datasets are produced with exposure settings, not a physical ground truth.
- Enhancement can amplify noise, shift colours and create false detections. A lower mAP after enhancement is a possible result.
- Single training seed per variant. [Report it, and the GPU time used, in the article.]
- Do not redistribute source images if their licence forbids it.

## Results

Written to `results/benchmark.json` by `nightvision_ml.evaluate`; none exist until the models are trained. [Add the table and bootstrap confidence intervals to the article.]
