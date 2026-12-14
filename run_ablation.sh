#!/usr/bin/env bash
# Loss ablation used to justify the training objective (Task 2).
# Lighter setting (ResNet-50 with max-pool kept, 20 epochs) so the three runs
# take ~15 min in total. Compared on VALIDATION identities only - the test set
# is not used for design decisions.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
COMMON="--keep_maxpool --epochs 20"

$PY train.py $COMMON --tag arcface_only --lambda_tri 0
$PY train.py $COMMON --tag triplet_only --lambda_arc 0
$PY train.py $COMMON --tag arcface_plus_triplet

$PY - <<'PYEOF'
import json, pandas as pd
from pathlib import Path
rows = []
for tag in ["arcface_only", "triplet_only", "arcface_plus_triplet"]:
    s = json.load(open(Path("results/ablation") / f"{tag}_training_summary.json"))
    v = s["val_at_selected"]
    rows.append({"objective": tag, "selected_epoch": s["selected_epoch"], "val_auc": v["val_auc"],
                 "val_eer": v["val_eer"], "val_tar_far1": v["val_tar_far1"], "val_tar_far01": v["val_tar_far01"]})
df = pd.DataFrame(rows)
df.to_csv("results/ablation/ablation_summary.csv", index=False, float_format="%.4f")
print(df.to_string(index=False))
PYEOF
