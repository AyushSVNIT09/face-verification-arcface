# Face Verification / Re-Identification — Technical Assessment

A face verification and identification pipeline built on a **ResNet-50 embedding network**, trained here
from ImageNet weights:

* **Verification:** are these two face images of the same person? → cosine similarity of 512-D
  L2-normalised embeddings compared with a calibrated threshold.
* **Identification:** who is this? → gallery–probe search (Rank-1 / Rank-5 / CMC).

All results are on **95 held-out test identities that were never seen during training.**

| Result (held-out test identities) | Value |
|---|---|
| ROC AUC (5,000 genuine / 5,000 impostor pairs) | **0.9990** (ImageNet-only ResNet-50 baseline: 0.8983) |
| EER | 1.24% |
| TAR @ FAR = 1% / 0.1% | 98.48% / 93.36% |
| **Final cosine threshold** (chosen on validation) | **0.35** |
| Precision / Recall / F1 at threshold | 0.9775 / 0.9914 / 0.9844 |
| FAR / FRR at threshold | 2.28% / 0.86% |
| **Rank-1** / Rank-5 (1 enrolment image per identity, 95 identities) | **98.91%** / 99.73% |
| Rank-1 with 3 enrolment images per identity | 99.67% |

`report.pdf` contains the full write-up with every figure and table.

---

## 1. Dataset: description, source, usage and licence

Two face databases were combined, both photographed in university labs from **consenting volunteers** and
released for research. The submission uses no web-scraped, celebrity or law-enforcement images.

| Source | Subjects / images | Content | Usage terms |
|---|---|---|---|
| [FEI Face Database](https://fei.edu.br/~cet/facedatabase.html) (Centro Universitário FEI, Brazil, 2005–06) | 200 / 2,800 | students & staff aged 19–40, 14 images each: head rotation up to ~180°, neutral + smiling, lighting variation | *"available for research purposes only. Permission to use but not distribute or reproduce this database is granted to all researchers."* |
| [MUCT Face Database](https://github.com/StephenMilborrow/muct) (University of Cape Town, 2008) | 276 / 3,752 | 5 camera angles, up to 3 lighting set-ups, diverse age and ethnicity | free for research; *"respect the privacy of the people who volunteered … do not reproduce the MUCT images in any publicly available document"* |

Because of these terms, **the images are not included in this submission** and no face image appears in
the report. `dataset_preparation.py --download` fetches them from the original sources into `../data/`
(outside the submission folder).

**After preprocessing:** 6,065 images of 476 identities, with 9–15 images per
identity (mean 12.74).

### Preprocessing (`dataset_preparation.py`)
1. Exact-duplicate removal by MD5 of the raw file (none found).
2. **Face detection** with OpenCV YuNet. This is a detector only: it outputs a box and 5 landmarks, not
   identity features. The most confident face per image is kept.
3. **Quality gates:** detection score ≥ 0.80, and a pose filter that rejects near-profile faces
   (|yaw proxy| > 0.5). The yaw proxy is the nose-tip offset from the eye midpoint, in units of
   inter-ocular distance. On full profiles the detector invents eye landmarks, so those faces can't be
   aligned. Rejected: extreme pose 463, no face detected 23, low detection score 1.
4. **Alignment:** 5-point similarity transform to the standard ArcFace template, then crop and
   **resize to 112×112**.
5. **Normalisation:** ImageNet per-channel mean/std at load time, to match the pretrained backbone.

Output layout: `../data/processed/person_XXXX/img_YY.jpg`. The index is `splits/manifest.csv`, listing every
image with its identity, split, source file, detection score, yaw and MD5. `splits/rejected.csv` lists every
dropped image with the reason.

### Train / validation / test split
The split is by **identity, not by image** (70 / 10 / 20, seed 42, stratified by source database), so test
identities are never seen during training. MUCT subjects 247 and 248 are identical twins and are kept in the
same split.

| Split | Identities | Images | FEI ids / imgs | MUCT ids / imgs | Used for |
|---|---|---|---|---|---|
| train | 333 | 4,251 | 140 / 1629 | 193 / 2622 | fitting the model |
| val | 48 | 617 | 20 / 232 | 28 / 385 | checkpoint selection, threshold calibration |
| test | 95 | 1,197 | 40 / 453 | 55 / 744 | final numbers only |

## 2. Installation

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Tested with Python 3.10.12 and PyTorch 2.12 on an Apple M4 Pro (MPS). CUDA and CPU also work; the device is
picked automatically (`--device` overrides it). About 1 GB of disk is needed for the data.

## 3. Training command

```bash
python dataset_preparation.py --download   # Task 1 – download, detect, align, split   (~1 min + download)
python generate_pairs.py                   # Task 3 – val/test pairs (val pairs drive model selection)
python train.py                            # Task 2 – ~30 min on M4 Pro; writes checkpoints/best_model.pth
```
`train.py --help` lists every hyper-parameter. The defaults are the ones used for the submitted checkpoint.

## 4. Evaluation command

```bash
python evaluate_pairs.py     # Task 4   – embeddings + cosine similarity for every pair
python gallery_probe.py      # Task 5   – Rank-1 / Rank-5 / CMC
python roc_analysis.py       # Task 6-7 – ROC, AUC, EER, TAR@FAR, threshold selection
python audit_duplicates.py   # data audit – same person under two labels? + sensitivity check
python make_report.py        # report.pdf  (optional: --author "Your Name")
```
`bash run_all.sh` runs the full pipeline end to end. `bash run_ablation.sh` reproduces the loss ablation.

## 5. Model architecture (`model.py`)

```
Face image 3×112×112
   ↓
ResNet-50 trunk (ImageNet IMAGENET1K_V2 init; stem max-pool removed → 7×7 final map at 112 px)
   ↓  global average pooling → 2048-D
Embedding head: BatchNorm → Dropout(0.2) → Linear(2048→512) → BatchNorm
   ↓
512-D embedding
   ↓
L2 normalisation  → used for every similarity computation
```
24.6 M parameters. The ArcFace class-centre matrix is used **only during training**. Evaluation never
touches classifier logits.

## 6. Training methodology (`train.py`)

**Objective:** `L = L_ArcFace + 1.0 · L_triplet(batch-hard)`. Both losses are implemented in `model.py`.

* **ArcFace** (s = 30, m = 0.30) is identity-classification cross-entropy computed on the *cosine* between
  the normalised embedding and normalised class centres, with an angular margin on the true class. It
  optimises the same quantity used at test time (cosine between unit embeddings) and makes classes compact,
  which plain softmax cross-entropy does not.
* **Batch-hard triplet loss** (margin 0.3, cosine distance) uses P×K batches: 32 identities × 4 images. For
  each anchor it pushes the hardest negative further away than the hardest positive. With only ~13 images
  per identity the class centres are noisy, and this sample-to-sample term targets generalisation to
  unseen identities.
* **Ablation:** each loss was also trained alone, in a lighter setting and compared on **validation only**
  (`run_ablation.sh`, `results/ablation/`):

| Objective (ResNet-50 w/ max-pool, 20 epochs) | Val AUC | Val EER | Val TAR@FAR=1% | Val TAR@FAR=0.1% |
|---|---|---|---|---|
| ArcFace only | 0.9982 | 1.30% | 98.03% | 71.83% |
| Batch-hard triplet only | 0.9985 | 1.33% | 97.93% | 78.93% |
| **ArcFace + triplet (chosen)** | 0.9981 | 1.33% | 98.50% | 64.83% |

  All three reach essentially the same AUC and EER. The combination is best on the pre-specified selection
  metric (TAR@FAR=1%), but only by about half a point from a single seed, which is within run-to-run noise.
  So the choice rests mainly on the reasoning above, not on a large measured gain. Validation TAR@FAR=0.1%
  rests on just 3 false accepts out of 3,000 and is dominated by one mislabelled identity pair (see *Data
  audit*), so it doesn't separate the objectives reliably.

**Settings:** AdamW (weight decay 0.01), learning rate 2e-4 for the backbone and 2e-3 for the new layers,
2-epoch warm-up then cosine decay, 40 epochs, batch 128, gradient clipping 5.0. Augmentation: random
resized crop (0.85–1), horizontal flip, colour jitter, random grayscale, ±8° rotation, random erasing.

**Model selection:** after each epoch the 6,000 validation pairs are scored, and the checkpoint with the best
validation TAR@FAR=1% is kept (ties go to lower EER, then higher AUC). Selected epoch:
**17** (val AUC 0.9990, TAR@1% 99.77%). At the ImageNet initialisation, before any
face training, validation was AUC 0.8035 / TAR@1% 24.97%. Curves:
`results/training_curves.png`. Log: `results/training_log.csv`.

## 7. Positive / negative pair generation (`generate_pairs.py`)

* **Positives (label 1):** all unordered within-identity pairs (i < j) are enumerated (7,172
  available in test), then sampled **round-robin across identities**, so identities with many images don't
  dominate.
* **Negatives (label 0):** an identity pair is drawn uniformly, then one random image from each. Both
  identities come from the **same source database**. A FEI image (white background) vs a MUCT image (grey
  backdrop, coloured light) can be told apart by capture domain alone, which would inflate the scores.
* **Test:** 5,000 positive + 5,000 negative pairs (1,197 images). **Validation:** 3,000 + 3,000.
* **No duplicates:** each pair is stored as a canonical `(min(path), max(path))` tuple in a set, so (A,B)
  and (B,A) can't both appear, and self-pairs are refused.
* **No leakage:** pairs only use images from their own split. The script *asserts* that no pair identity,
  and no raw-file MD5 of any pair image, occurs in the training split (`results/pairs_summary.json`).

## 8. Gallery / probe methodology (`gallery_probe.py`)

* **Gallery:** for each of the 95 test identities, 1 randomly chosen enrolment image (seed 42) →
  embedding.
* **Probes:** all other test images (1,102). Each probe is scored against every gallery template by
  cosine similarity. The highest score is the prediction, and the true identity's position in the sorted
  list is its rank.

| Protocol | Rank-1 | Rank-5 |
|---|---|---|
| **1 random image / id (main)** | **98.91%** | 99.73% |
| same protocol, 10 random gallery draws | 98.74% ± 0.67% | 99.73% ± 0.21% |
| 1 most-frontal image / id | 99.46% | 100.00% |
| 3 images / id (mean template) | 99.67% | 100.00% |
| gallery restricted to the probe's own database | 98.91% | 100.00% |

Per-probe output: `results/gallery_probe_results.csv`, with true and predicted identity, scores, rank of the
true identity and the top-5 list. CMC curve: `results/cmc_curve.png`.

## 9. Final cosine threshold

```
Threshold = 0.35
Similarity >= 0.35  → MATCH
Similarity <  0.35  → NON-MATCH
```
The threshold was chosen on the **validation** pairs and then frozen. It is the lowest threshold that keeps
the validation FAR ≤ 1%, rounded *up* to two decimals. For verification a false accept is costlier than a
false reject, which only triggers a retry, so the operating point is anchored on FAR. Applied unchanged to
the test pairs:

| at threshold 0.35 | validation | **test** |
|---|---|---|
| FAR | 0.93% | **2.28%** |
| FRR | 0.23% | 0.86% |
| Precision | 0.9907 | **0.9775** |
| Recall (TAR) | 0.9977 | **0.9914** |
| F1 | 0.9942 | **0.9844** |

**Calibration shift:** the threshold met FAR ≤ 1% on validation but gives 2.28% on test. The test
impostor scores have a heavier upper tail (99th percentile 0.412 vs 0.344). The cause is sample
size: a FAR quantile depends on how many *different look-alike identity pairs* are seen, and the validation
negatives come from only 568 same-database identity pairs, against 2,265 in test. For
reference only, FAR = 1% on test would need 0.41. That value is **not** used, because picking it would
tune on the test set. In deployment, calibrate on a larger held-out population and monitor in production.

Other operating points, each chosen on validation and evaluated on test:

| Policy | Threshold | Test FAR | Test FRR | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| FAR ≤ 1% (**chosen**) | 0.35 | 2.28% | 0.86% | 0.9775 | 0.9914 | 0.9844 |
| FAR ≤ 0.1% | 0.72 | 0.00% | 35.08% | 1.0000 | 0.6492 | 0.7873 |
| EER point | 0.40 | 1.16% | 1.36% | 0.9884 | 0.9864 | 0.9874 |
| max accuracy | 0.36 | 1.94% | 0.92% | 0.9808 | 0.9908 | 0.9858 |

**How the threshold trades errors:** raising the threshold lets fewer impostors through (FAR ↓) but rejects
more genuine pairs with hard pose or lighting (FRR ↑). Lowering it does the opposite. See
`results/far_frr_vs_threshold.png` and `results/threshold_sweep.csv` (thresholds 0.00–0.95).

## 10. ROC-AUC result (`roc_analysis.py`)

All of these come from the **real cosine scores** in `results/pair_scores_test.csv`. TPR/FPR are computed for
every distinct threshold in NumPy, and the AUC is cross-checked against scikit-learn (0.998979).

| Model / subset | AUC | EER | TAR@FAR=1% | TAR@FAR=0.1% |
|---|---|---|---|---|
| **Fine-tuned ResNet-50 (all test pairs)** | **0.9990** | 1.24% | 98.48% | 93.36% |
| &nbsp;&nbsp;FEI pairs only | 0.9974 | 2.21% | 95.97% | 88.45% |
| &nbsp;&nbsp;MUCT pairs only | 0.9999 | 0.48% | 99.76% | 96.47% |
| ImageNet ResNet-50, no face training | 0.8983 | 18.76% | 27.60% | 14.54% |

Plots: `results/roc_curve.png` (linear and log-FAR), `results/similarity_distribution.png`.

## 11. Rank-1 accuracy

**Rank-1 = 98.91%** (Rank-5 99.73%, Rank-10 100.00%). Closed set, 95 unseen identities,
1 enrolment image each, 1,102 probes. With 3 enrolment images per identity, Rank-1 is 99.67%.

## Data audit: the same person under two identity labels?
`audit_duplicates.py` averages each identity's embeddings and compares every same-database identity pair.
Across all such pairs the 99.9th percentile of centroid cosine is 0.55. Pairs ≥ 0.70 are flagged:

| Centroid cosine | Identity A (split) | Identity B (split) | Crosses train/eval |
|---|---|---|---|
| 0.896 | muct_088 (val) | muct_429 (val) | no |
| 0.810 | muct_250 (train) | muct_259 (test) | yes |
| 0.801 | fei_002 (val) | fei_071 (train) | yes |
| 0.707 | muct_040 (test) | muct_622 (test) | no |

Visual inspection (done locally; the images are not reproduced) shows **MUCT 088 and 429 are almost certainly
the same woman**, recorded in two lighting sessions. Both are validation identities, so this is label noise,
not leakage. It produces the highest validation impostor scores and explains the low validation
TAR@FAR=0.1%. The other flagged pairs look alike but can't be confirmed at this resolution. Two of them cross
the train/evaluation boundary, so as a **sensitivity check** every flagged evaluation identity was removed and
the test set re-scored:

* AUC 0.9990 → 0.9990
* EER 1.24% → 1.21%
* TAR@FAR=1% 98.48% → 98.60%
* Rank-1 98.91% → 99.44%

**The reported results don't depend on possible duplicates.**

## 12. Known limitations

* **Small, controlled data:** 476 identities captured in two labs (plain backgrounds, cooperative
  subjects). Accuracy will be lower on unconstrained images (CCTV, low resolution, occlusion). Large web
  datasets were avoided on purpose, for consent and licensing reasons.
* **Domain cues:** each database has a fixed background and camera set-up. Negatives are drawn within a
  database to remove the obvious shortcut, but some residual domain signal may remain.
* **Label noise:** at least one MUCT volunteer appears under two subject numbers (see *Data audit*). The
  datasets ship no identity-linkage information, so this can't be corrected exhaustively.
* **Statistical resolution:** with 5,000 impostor pairs, TAR@FAR=0.1% rests on just 5 false accepts, so it
  is noisy. The validation set (48 identities) is small, so the threshold carries some calibration
  uncertainty; compare the validation and test FAR above.
* **Pose:** full profiles (|yaw| > 0.5, mostly FEI's extreme views) were excluded because 5-point alignment
  fails on them.
* **Fairness:** error rates were not broken down by demographic group. A production system would need that.
* **Closed set:** identification is closed-set only. Open-set use (rejecting unknown people) would combine
  the gallery search with the verification threshold.
* **Off-the-shelf parts:** only the face *detector* (OpenCV YuNet) and the ImageNet initialisation are
  off-the-shelf. The recognition model, losses, sampler, pair generation, metrics and protocols are
  implemented here.

---

## Repository layout

```
submission/
├── README.md, report.pdf, requirements.txt, run_all.sh, run_ablation.sh
├── dataset_preparation.py   Task 1  download → detect → align → identity-disjoint split
├── model.py                 Task 2  ResNet-50 embedding net, ArcFace head, batch-hard triplet loss
├── train.py                 Task 2  P×K sampling, training loop, validation-based checkpointing
├── generate_pairs.py        Task 3  balanced, de-duplicated, leakage-checked pairs
├── evaluate_pairs.py        Task 4  embeddings + cosine similarity (+ ImageNet baseline)
├── gallery_probe.py         Task 5  Rank-1 / Rank-5 / CMC
├── roc_analysis.py          Task 6-7  ROC, AUC, EER, TAR@FAR, threshold selection
├── audit_duplicates.py      data audit: same person under two identity labels + sensitivity check
├── make_report.py           builds report.pdf from results/
├── utils.py                 shared I/O, embedding extraction, metric implementations
├── checkpoints/best_model.pth
├── splits/                  manifest.csv, rejected.csv, pairs_val.csv, pairs_test.csv
└── results/
    ├── roc_curve.png, similarity_distribution.png, far_frr_vs_threshold.png, cmc_curve.png, training_curves.png
    ├── evaluation_results.json      all verification + identification metrics
    ├── gallery_probe_results.csv    one row per probe
    ├── pair_scores_{val,test}.csv   cosine score of every pair (+ ImageNet baseline for test)
    ├── duplicate_identity_audit.csv   most similar cross-identity pairs (data audit)
    ├── threshold_sweep.csv, dataset_stats.json, pairs_summary.json, training_log.csv, training_summary.json
    └── ablation/                    loss-ablation logs
```
