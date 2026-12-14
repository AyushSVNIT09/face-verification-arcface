"""Data audit: look for the same person filed under two identity labels.

Public face databases occasionally contain a volunteer who was recorded in
two sessions under two subject numbers. Such a pair produces "impostor"
pairs that are really genuine, and - if the two labels fall into different
splits - identity leakage between train and evaluation data.

Method: embed every image with the trained model, average per identity
(centroid), and compare all same-database identity pairs. Pairs whose
centroid similarity is far outside the normal cross-identity range
(default >= 0.70, while the 99.9th percentile is ~0.55) are flagged.

Sensitivity analysis: the test verification and gallery-probe metrics are
recomputed with every flagged identity removed. If the numbers barely move,
the reported results do not depend on possible duplicates.

Outputs: results/duplicate_identity_audit.csv,
         results/evaluation_results.json  (key "duplicate_audit")
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gallery_probe import choose_gallery, run_protocol, summarise
from model import build_model_from_checkpoint
from utils import (CHECKPOINT_DIR, DEFAULT_DATA_ROOT, RESULTS_DIR, SPLITS_DIR, extract_embeddings,
                   get_device, update_json, verification_summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "best_model.pth")
    ap.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--flag_threshold", type=float, default=0.70)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = get_device(args.device)
    data_root = args.data_root.resolve()

    man = pd.read_csv(SPLITS_DIR / "manifest.csv").sort_values("path").reset_index(drop=True)
    model = build_model_from_checkpoint(args.checkpoint, device)
    emb = extract_embeddings(model, [str(data_root / p) for p in man.path], device, flip_tta=True)

    info = man.groupby("identity").agg(source=("source", "first"), source_identity=("source_identity", "first"),
                                       split=("split", "first"))
    ids = list(info.index)
    cent = np.stack([emb[man.index[man.identity == i]].mean(0) for i in ids])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    S = cent @ cent.T
    rows = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if info.source.iloc[a] == info.source.iloc[b]:
                rows.append((float(S[a, b]), ids[a], ids[b]))
    sims = np.array([r[0] for r in rows])
    rows.sort(reverse=True)
    audit = pd.DataFrame([{
        "centroid_cosine": round(s, 4),
        "identity_a": a, "source_identity_a": info.loc[a, "source_identity"], "split_a": info.loc[a, "split"],
        "identity_b": b, "source_identity_b": info.loc[b, "source_identity"], "split_b": info.loc[b, "split"],
        "flagged": s >= args.flag_threshold,
        "crosses_train_eval": (info.loc[a, "split"] == "train") != (info.loc[b, "split"] == "train"),
    } for s, a, b in rows[:30]])
    audit.to_csv(RESULTS_DIR / "duplicate_identity_audit.csv", index=False)
    flagged = audit[audit.flagged]
    flagged_ids = set(flagged.identity_a) | set(flagged.identity_b)
    eval_flagged = {i for i in flagged_ids if info.loc[i, "split"] != "train"}
    within = [float((emb[man.index[man.identity == i]] @ cent[k]).mean()) for k, i in enumerate(ids)]

    # ---- sensitivity: verification without flagged identities ------------- #
    test_pairs = pd.read_csv(RESULTS_DIR / "pair_scores_test.csv")
    keep = ~(test_pairs.identity_a.isin(eval_flagged) | test_pairs.identity_b.isin(eval_flagged))
    full = verification_summary(test_pairs.label.values, test_pairs.cosine.values)
    clean = verification_summary(test_pairs.label.values[keep], test_pairs.cosine.values[keep])

    # ---- sensitivity: gallery-probe without flagged identities ------------ #
    test = man[man.split == "test"]
    sub = test[~test.identity.isin(eval_flagged)]
    sub_emb = emb[sub.index.values]
    sub = sub.reset_index(drop=True)
    r = run_protocol(sub, sub_emb, choose_gallery(sub, 1, "random", np.random.default_rng(42)))

    result = {
        "flag_threshold": args.flag_threshold,
        "same_source_cross_identity_centroid_cosine": {"p99": float(np.quantile(sims, .99)),
                                                       "p999": float(np.quantile(sims, .999)),
                                                       "max": float(sims.max())},
        "within_identity_image_to_centroid_cosine": {"min": float(np.min(within)), "median": float(np.median(within))},
        "flagged_pairs": flagged[["centroid_cosine", "source_identity_a", "split_a", "source_identity_b",
                                  "split_b", "crosses_train_eval"]].to_dict("records"),
        "eval_identities_removed": sorted(eval_flagged),
        "test_verification_without_flagged": {
            "pairs_kept": int(keep.sum()), "pairs_removed": int((~keep).sum()),
            "auc": clean["auc"], "eer": clean["eer"], "tar_at_far_1e-2": clean["tar_at_far_1e-2"],
            "tar_at_far_1e-3": clean["tar_at_far_1e-3"],
            "delta_auc": clean["auc"] - full["auc"], "delta_eer": clean["eer"] - full["eer"],
        },
        "gallery_probe_without_flagged": summarise(r),
    }
    update_json(RESULTS_DIR / "evaluation_results.json", "duplicate_audit", result)

    print(f"cross-identity centroid cosine: p99={result['same_source_cross_identity_centroid_cosine']['p99']:.3f} "
          f"p99.9={result['same_source_cross_identity_centroid_cosine']['p999']:.3f}")
    print(f"flagged (>= {args.flag_threshold}):")
    print(flagged[["centroid_cosine", "source_identity_a", "split_a", "source_identity_b", "split_b"]].to_string(index=False))
    v = result["test_verification_without_flagged"]
    print(f"test verification w/o flagged ids ({v['pairs_removed']} pairs removed): AUC {full['auc']:.4f} -> {v['auc']:.4f}, "
          f"EER {full['eer']:.4f} -> {v['eer']:.4f}, TAR@1% {full['tar_at_far_1e-2']:.4f} -> {v['tar_at_far_1e-2']:.4f}")
    g = result["gallery_probe_without_flagged"]
    print(f"gallery-probe w/o flagged ids: {g['gallery_identities']} ids, Rank-1 {g['rank1']:.4f}, Rank-5 {g['rank5']:.4f}")


if __name__ == "__main__":
    main()
