"""Task 5 - Gallery / Probe identification (closed-set) on TEST identities.

  Gallery : for each of the 95 held-out test identities, N enrolment
            image(s) -> embedding (N>1: mean of embeddings, re-normalised)
  Probes  : every remaining test image of those identities
  Search  : cosine similarity of each probe against every gallery template;
            the highest score gives the predicted identity.

Reported: Rank-1, Rank-5, Rank-10 and the full CMC curve.

Protocols:
  * main          - 1 randomly chosen enrolment image per identity (seed 42);
                    per-probe output in results/gallery_probe_results.csv
  * random x10    - the same protocol repeated over 10 random gallery draws
                    (mean +- std), to show the result is not a lucky draw
  * frontal       - enrol with the most frontal image (smallest |yaw|),
                    like a real enrolment photo
  * multi-shot 3  - 3 random enrolment images averaged into one template
  * same-source   - gallery restricted to the probe's own database (FEI or
                    MUCT), removing any 'easy' cross-database confusions

None of these identities or images were used in training.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model import build_model_from_checkpoint
from utils import (CHECKPOINT_DIR, DEFAULT_DATA_ROOT, RESULTS_DIR, SPLITS_DIR, extract_embeddings,
                   get_device, update_json)


def choose_gallery(df: pd.DataFrame, n: int, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Return a boolean mask over df rows: True = gallery (enrolment) image."""
    mask = np.zeros(len(df), dtype=bool)
    for _, g in df.groupby("identity"):
        idx = g.index.values
        if mode == "frontal":
            pick = g.yaw.abs().sort_values().index.values[:n]
        else:
            pick = rng.choice(idx, size=n, replace=False)
        mask[pick] = True
    return mask


def run_protocol(df, emb, gallery_mask, restrict_same_source=False):
    gal = df[gallery_mask]
    ids = sorted(gal.identity.unique())
    templates = np.stack([emb[gal.index[gal.identity == i]].mean(0) for i in ids])
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    gal_source = np.array([df[df.identity == i].source.iloc[0] for i in ids])
    probes = df[~gallery_mask]
    sims = emb[probes.index.values] @ templates.T                    # (n_probe, n_gallery)
    if restrict_same_source:
        sims = np.where(gal_source[None, :] == probes.source.values[:, None], sims, -np.inf)
    true_col = np.array([ids.index(i) for i in probes.identity])
    true_score = sims[np.arange(len(probes)), true_col]
    ranks = 1 + (sims > true_score[:, None]).sum(1)                  # 1 = correct at rank-1
    cmc = np.array([(ranks <= r).mean() for r in range(1, len(ids) + 1)])
    return dict(probes=probes, sims=sims, ids=ids, ranks=ranks, true_score=true_score, cmc=cmc,
                n_gallery=len(ids))


def summarise(r) -> dict:
    cmc = r["cmc"]
    return {"gallery_identities": r["n_gallery"], "probes": int(len(r["probes"])),
            "rank1": float(cmc[0]), "rank5": float(cmc[4]), "rank10": float(cmc[9]),
            "mean_rank_of_true_identity": float(r["ranks"].mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "best_model.pth")
    ap.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = get_device(args.device)
    data_root = args.data_root.resolve()

    man = pd.read_csv(SPLITS_DIR / "manifest.csv")
    df = man[man.split == "test"].sort_values("path").reset_index(drop=True)
    assert not set(df.identity) & set(man[man.split == "train"].identity)
    model = build_model_from_checkpoint(args.checkpoint, device)
    emb = extract_embeddings(model, [str(data_root / p) for p in df.path], device, flip_tta=True)

    # ---- main protocol: 1 random enrolment image per identity ------------- #
    rng = np.random.default_rng(args.seed)
    main_mask = choose_gallery(df, 1, "random", rng)
    r = run_protocol(df, emb, main_mask)
    probes, sims, ids = r["probes"], r["sims"], r["ids"]
    order = np.argsort(-sims, axis=1)
    rows = []
    for k, (row, o) in enumerate(zip(probes.itertuples(index=False), order)):
        rows.append({
            "probe_path": row.path, "source": row.source, "true_identity": row.identity,
            "predicted_identity": ids[o[0]], "predicted_score": round(float(sims[k, o[0]]), 6),
            "true_identity_score": round(float(r["true_score"][k]), 6),
            "rank_of_true_identity": int(r["ranks"][k]),
            "correct_rank1": bool(r["ranks"][k] == 1), "correct_rank5": bool(r["ranks"][k] <= 5),
            "top5_identities": ";".join(ids[j] for j in o[:5]),
        })
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "gallery_probe_results.csv", index=False)
    gal_rows = df[main_mask][["identity", "path"]].rename(columns={"path": "gallery_image"})
    gal_rows.to_csv(RESULTS_DIR / "gallery_images.csv", index=False)
    main_summary = summarise(r)

    # ---- robustness / variants -------------------------------------------- #
    reps = [summarise(run_protocol(df, emb, choose_gallery(df, 1, "random", np.random.default_rng(s))))
            for s in range(args.seed, args.seed + args.repeats)]
    frontal = run_protocol(df, emb, choose_gallery(df, 1, "frontal", rng))
    multi = run_protocol(df, emb, choose_gallery(df, 3, "random", np.random.default_rng(args.seed)))
    same_src = run_protocol(df, emb, main_mask, restrict_same_source=True)

    per_source = {}
    for src in sorted(df.source.unique()):
        m = probes.source.values == src
        per_source[src] = {"probes": int(m.sum()), "rank1": float((r["ranks"][m] == 1).mean()),
                           "rank5": float((r["ranks"][m] <= 5).mean())}

    result = {
        "protocol": "closed-set identification; 1 random enrolment image per identity; "
                    "all other test images are probes; cosine similarity on L2-normalised embeddings",
        "main": main_summary,
        "main_per_source": per_source,
        "random_gallery_repeats": {
            "n": args.repeats,
            "rank1_mean": float(np.mean([x["rank1"] for x in reps])), "rank1_std": float(np.std([x["rank1"] for x in reps])),
            "rank5_mean": float(np.mean([x["rank5"] for x in reps])), "rank5_std": float(np.std([x["rank5"] for x in reps])),
        },
        "frontal_enrolment": summarise(frontal),
        "multi_shot_3_images": summarise(multi),
        "same_source_gallery": summarise(same_src),
        "cmc_main": [float(x) for x in r["cmc"][:20]],
    }
    update_json(RESULTS_DIR / "evaluation_results.json", "gallery_probe", result)

    # ---- CMC plot --------------------------------------------------------- #
    fig, ax = plt.subplots(figsize=(8, 5))
    R = 20
    for name, rr, st in [("1 random image / id (main)", r, "-o"), ("1 most-frontal image / id", frontal, "-s"),
                         ("3 images / id (template)", multi, "-^")]:
        ax.plot(range(1, R + 1), rr["cmc"][:R] * 100, st, ms=4, label=f"{name}: Rank-1 {rr['cmc'][0]:.2%}")
    ax.set(xlabel="rank", ylabel="identification rate (%)", xticks=range(1, R + 1),
           title=f"CMC - {r['n_gallery']} gallery identities, held-out test set")
    ax.grid(alpha=.3); ax.legend(loc="lower right")
    lo = min(r["cmc"][0], frontal["cmc"][0], multi["cmc"][0]) * 100
    ax.set_ylim(max(0, lo - 5), 100.5)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "cmc_curve.png", dpi=150); plt.close(fig)

    print(f"Gallery {main_summary['gallery_identities']} ids, {main_summary['probes']} probes")
    print(f"Rank-1 = {main_summary['rank1']:.4f}  Rank-5 = {main_summary['rank5']:.4f}  Rank-10 = {main_summary['rank10']:.4f}")
    rp = result["random_gallery_repeats"]
    print(f"10 random galleries: Rank-1 {rp['rank1_mean']:.4f} +- {rp['rank1_std']:.4f}")
    print(f"frontal enrolment Rank-1 = {result['frontal_enrolment']['rank1']:.4f}, "
          f"3-shot Rank-1 = {result['multi_shot_3_images']['rank1']:.4f}, "
          f"same-source gallery Rank-1 = {result['same_source_gallery']['rank1']:.4f}")


if __name__ == "__main__":
    main()
