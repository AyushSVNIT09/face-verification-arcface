"""Tasks 6 & 7 - ROC / AUC analysis and threshold selection.

Inputs are the REAL cosine scores written by evaluate_pairs.py.

ROC (test pairs): TPR/FPR for every distinct score threshold, AUC
(trapezoid rule, cross-checked against scikit-learn), EER,
TAR@FAR=1% and TAR@FAR=0.1%.

Threshold selection is done on the VALIDATION pairs (identities disjoint
from both train and test) and only then applied to the test pairs, so the
reported test precision/recall/F1 are not optimistically tuned on test data.

Policy (default "far1"): the smallest threshold that keeps the validation
False Accept Rate <= 1%, rounded UP to 2 decimals (so the target still holds). For face verification a
false accept (letting an impostor in) is usually costlier than a false
reject (asking a genuine user to retry), so a FAR-anchored operating point
is the standard choice. EER and max-accuracy thresholds are reported too.

Threshold trade-off: raising the threshold -> fewer impostor pairs pass
(FAR falls) but more genuine pairs fail (FRR rises); lowering it does the
opposite. The ROC curve is exactly this trade-off traced over all
thresholds; the EER is the point where both errors are equal.

Outputs:
  results/roc_curve.png, results/similarity_distribution.png,
  results/far_frr_vs_threshold.png, results/threshold_sweep.csv,
  results/evaluation_results.json  (key "verification")
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import (RESULTS_DIR, SPLITS_DIR, auc_np, binary_metrics, eer_np, roc_curve_np, threshold_for_far,
                   update_json, verification_summary)


def round_threshold(t: float, policy: str) -> float:
    """Report the threshold with 2 decimals. FAR-anchored policies round UP so
    the rounded threshold still satisfies the FAR target on validation."""
    if policy.startswith("far"):
        return float(np.ceil(round(t * 100, 6)) / 100)
    return float(np.round(t, 2))


def select_threshold(val: pd.DataFrame, policy: str) -> tuple[float, dict]:
    y, s = val.label.values, val.cosine.values
    fpr, tpr, thr = roc_curve_np(y, s)
    candidates = {
        "far1": threshold_for_far(s[y == 0], 0.01),
        "far0.1": threshold_for_far(s[y == 0], 0.001),
        "eer": eer_np(fpr, tpr, thr)[1],
    }
    grid = np.unique(s)
    acc = [(np.mean((s >= t) == y.astype(bool)), t) for t in grid]
    candidates["max_accuracy"] = float(max(acc)[1])
    raw = candidates[policy]
    rounded = round_threshold(raw, policy)
    return rounded, {"policy": policy, "raw_threshold_on_val": raw, "candidates_on_val": candidates}


def plot_roc(test, baseline, chosen_metrics, out):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    curves = [("Fine-tuned ResNet-50 (ours)", test, "C0", "-")]
    if baseline is not None:
        curves.append(("ImageNet ResNet-50, no face training", baseline, "C7", "--"))
    for name, df, c, ls in curves:
        fpr, tpr, _ = roc_curve_np(df.label.values, df.cosine.values)
        auc = auc_np(fpr, tpr)
        ax[0].plot(fpr, tpr, color=c, ls=ls, lw=2, label=f"{name}  AUC={auc:.4f}")
        m = fpr > 0
        ax[1].plot(fpr[m], tpr[m], color=c, ls=ls, lw=2, label=name)
    ax[0].plot([0, 1], [0, 1], color="0.6", lw=1, ls=":", label="chance")
    op = chosen_metrics
    for a in ax:
        a.scatter([op["FAR"]], [op["recall_TAR"]], color="C3", zorder=5, s=50,
                  label=f"chosen threshold {op['threshold']:.2f} (FAR={op['FAR']:.3%}, TAR={op['recall_TAR']:.3f})")
    ax[0].set(xlabel="False Positive Rate (FAR)", ylabel="True Positive Rate (TAR)",
              title="ROC - test pairs (5k genuine / 5k impostor)")
    ax[1].set_xscale("log")
    ax[1].set(xlim=(1e-4, 1), xlabel="FAR (log scale)", ylabel="TAR", title="ROC, log-scale FAR")
    for x in (1e-3, 1e-2):
        ax[1].axvline(x, color="0.7", lw=1, ls="--")
    for a in ax:
        a.grid(alpha=.3); a.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_distribution(test, threshold, eer_thr, out):
    g = test.cosine[test.label == 1].values
    i = test.cosine[test.label == 0].values
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(min(g.min(), i.min()) - 0.02, 1.0, 80)
    ax.hist(i, bins=bins, alpha=.6, density=True, color="C3", label=f"impostor (n={len(i)})")
    ax.hist(g, bins=bins, alpha=.6, density=True, color="C0", label=f"genuine (n={len(g)})")
    ax.axvline(threshold, color="k", lw=2, label=f"chosen threshold = {threshold:.2f}")
    ax.axvline(eer_thr, color="k", lw=1, ls="--", label=f"test EER threshold = {eer_thr:.3f}")
    ax.set(xlabel="cosine similarity", ylabel="density",
           title="Similarity distributions - test pairs (held-out identities)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_far_frr(test, threshold, out):
    y, s = test.label.values, test.cosine.values
    ts = np.linspace(-0.2, 1.0, 601)
    far = [(s[y == 0] >= t).mean() for t in ts]
    frr = [(s[y == 1] < t).mean() for t in ts]
    fpr, tpr, thr = roc_curve_np(y, s)
    eer, eer_t = eer_np(fpr, tpr, thr)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ts, far, color="C3", lw=2, label="FAR (impostors accepted)")
    ax.plot(ts, frr, color="C0", lw=2, label="FRR (genuine rejected)")
    ax.scatter([eer_t], [eer], color="k", zorder=5, label=f"EER = {eer:.2%} @ {eer_t:.3f}")
    ax.axvline(threshold, color="k", lw=1.5, ls="--", label=f"chosen threshold = {threshold:.2f}")
    ax.set(xlabel="cosine threshold", ylabel="error rate", title="FAR / FRR vs threshold - test pairs")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="far1", choices=["far1", "far0.1", "eer", "max_accuracy"])
    args = ap.parse_args()

    val = pd.read_csv(RESULTS_DIR / "pair_scores_val.csv")
    test = pd.read_csv(RESULTS_DIR / "pair_scores_test.csv")
    base_path = RESULTS_DIR / "pair_scores_test_imagenet_baseline.csv"
    baseline = pd.read_csv(base_path) if base_path.exists() else None

    test_summary = verification_summary(test.label.values, test.cosine.values)
    val_summary = verification_summary(val.label.values, val.cosine.values)
    try:
        from sklearn.metrics import roc_auc_score
        sk_auc = float(roc_auc_score(test.label.values, test.cosine.values))
        assert abs(sk_auc - test_summary["auc"]) < 1e-6, (sk_auc, test_summary["auc"])
    except ImportError:
        sk_auc = None

    threshold, sel = select_threshold(val, args.policy)
    chosen = binary_metrics(test.label.values, test.cosine.values, threshold)
    val_at_chosen = binary_metrics(val.label.values, val.cosine.values, threshold)
    alternatives = {}
    for name, t in sel["candidates_on_val"].items():
        t = round_threshold(t, name)
        alternatives[name] = {"threshold": t, "test": binary_metrics(test.label.values, test.cosine.values, t)}

    per_source = {}
    for src, g in test.groupby("source_a"):
        per_source[src] = verification_summary(g.label.values, g.cosine.values)

    sweep = [binary_metrics(test.label.values, test.cosine.values, t) for t in np.round(np.arange(0.0, 0.951, 0.05), 2)]
    pd.DataFrame(sweep).to_csv(RESULTS_DIR / "threshold_sweep.csv", index=False, float_format="%.4f")

    plot_roc(test, baseline, chosen, RESULTS_DIR / "roc_curve.png")
    plot_distribution(test, threshold, test_summary["eer_threshold"], RESULTS_DIR / "similarity_distribution.png")
    plot_far_frr(test, threshold, RESULTS_DIR / "far_frr_vs_threshold.png")

    result = {
        "final_threshold": threshold,
        "decision_rule": f"cosine >= {threshold:.2f} -> MATCH, else NON-MATCH",
        "threshold_selection": {**sel, "rounded_threshold": threshold, "val_metrics_at_threshold": val_at_chosen},
        "test_metrics_at_threshold": chosen,
        "test_roc": {**test_summary, "auc_sklearn_check": sk_auc},
        "val_roc": val_summary,
        "test_per_source": per_source,
        "alternative_thresholds": alternatives,
    }
    # calibration check: how well does a validation-chosen threshold transfer?
    man = pd.read_csv(SPLITS_DIR / "manifest.csv")
    def same_source_identity_pairs(split):
        n = man[man.split == split].groupby("source").identity.nunique()
        return int(sum(k * (k - 1) // 2 for k in n))
    result["calibration_check"] = {
        "val_impostor_q99": float(np.quantile(val.cosine[val.label == 0], 0.99)),
        "test_impostor_q99": float(np.quantile(test.cosine[test.label == 0], 0.99)),
        "val_same_source_identity_pairs": same_source_identity_pairs("val"),
        "test_same_source_identity_pairs": same_source_identity_pairs("test"),
        "test_threshold_for_far_1e-2_diagnostic_only": threshold_for_far(test.cosine[test.label == 0].values, 0.01),
        "note": "diagnostic only - the reported threshold is the validation one; the test set is not used to choose it",
    }
    if baseline is not None:
        result["imagenet_baseline_test_roc"] = verification_summary(baseline.label.values, baseline.cosine.values)
    update_json(RESULTS_DIR / "evaluation_results.json", "verification", result)

    print(f"TEST  AUC={test_summary['auc']:.4f} (sklearn {sk_auc})  EER={test_summary['eer']:.4f}  "
          f"TAR@FAR=1%={test_summary['tar_at_far_1e-2']:.4f}  TAR@FAR=0.1%={test_summary['tar_at_far_1e-3']:.4f}")
    print(f"Threshold ({args.policy} on val) = {threshold:.2f}  ->  test: "
          f"precision={chosen['precision']:.4f} recall={chosen['recall_TAR']:.4f} F1={chosen['f1']:.4f} "
          f"acc={chosen['accuracy']:.4f} FAR={chosen['FAR']:.4f} FRR={chosen['FRR']:.4f}")
    for k, v in per_source.items():
        print(f"  {k}: AUC={v['auc']:.4f} EER={v['eer']:.4f} TAR@1%={v['tar_at_far_1e-2']:.4f}")


if __name__ == "__main__":
    main()
