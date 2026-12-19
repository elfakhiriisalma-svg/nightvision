# Data card

Fields in [AUTHOR: ...] must be completed by the project author.

## Datasets used

| Dataset | Role | Partition | Licence/access |
|---|---|---|---|
| LOL-v2 (Real_captured subset) | training (patches), validation, reference-based test | 620 train / 69 validation (carved from the official Train split, `splits.json`, seed 42) / 100 test (official Test split) | [AUTHOR: check the licence of the copy you used on Kaggle and cite the source] |
| ExDark | planned for detection evaluation only, never training. **Not used in the reported results.** | not applicable (not run) | [AUTHOR: check the licence if you use it] |
| COCO (pretrained detector weights) | frozen evaluator | not applicable | torchvision weights |

Only LOL-v2 Real_captured is used. LOL-v1 is not used.

## Partitions and leakage controls

- `splits.json` is written once by `prepare_splits`, contains SHA-256 hashes per partition and is verified on every load (hash mismatch or any file shared between partitions raises an error).
- The validation set is used for checkpoint selection only. The official test set is never used to train, tune hyperparameters or choose thresholds.
- Not controllable from file names: several captures of the same scene in different partitions. **This was not checked.** Scores on the test set could be slightly optimistic if the same scene appears in train and test.
- The guided-sampling strength (0.8) was chosen on 12 **validation** images only.

## Generated and restored data

The application produces enhanced images (PNG) for uploaded photos. They are stored per job with the method and parameters in the database. They are model outputs, not captured data, and must not be treated as ground truth. [If you publish enhanced datasets, describe the folder layout and metadata here.]

## Known limitations and risks

- LOL scenes are indoor; ExDark scenes are varied and outdoor: expect a domain shift.
- Reference images of paired datasets are produced with exposure settings, not a physical ground truth.
- Enhancement can amplify noise, shift colours and create false detections. A lower mAP after enhancement is a possible result.
- Single training seed per variant, 30 000 steps each on a Kaggle Tesla T4 (GPU time to be reported by the author from the Kaggle history).
- Only 620 training pairs, all indoor: the model has not seen real outdoor night scenes.
- Do not redistribute source images if their licence forbids it.

## Results

See the results table in the README (`results/benchmark.json`, 100 test pairs, one seed). No ExDark / detection results exist.
