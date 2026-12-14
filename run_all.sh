#!/usr/bin/env bash
# Full pipeline, in task order of data dependency. ~35 min on an Apple M4 Pro.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

$PY dataset_preparation.py --download   # Task 1: download, detect, align, identity-disjoint split
$PY generate_pairs.py                   # Task 3: 5k/5k test pairs, 3k/3k val pairs (needed by train.py)
$PY train.py                            # Task 2: ResNet-50 + ArcFace + batch-hard triplet
$PY evaluate_pairs.py                   # Task 4: embeddings + cosine similarity per pair
$PY gallery_probe.py                    # Task 5: Rank-1 / Rank-5 / CMC
$PY roc_analysis.py                     # Tasks 6-7: ROC, AUC, EER, TAR@FAR, threshold
$PY audit_duplicates.py                 # data audit: same person under two labels? + sensitivity check
$PY make_report.py                      # report.pdf
