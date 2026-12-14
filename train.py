"""Task 2 - Train the ResNet face-embedding model.

Objective:  L = L_ArcFace + lambda * L_triplet(batch-hard)

Why this combination
  * ArcFace (margin-based cross-entropy over the 333 training identities)
    gives a strong, stable global signal: every step pulls each embedding
    towards its identity centre and pushes it away from ALL other centres,
    and because it works on cosine similarity with an angular margin it
    optimises exactly the quantity used at test time (cosine between
    L2-normalised embeddings).
  * Plain softmax/CE alone learns separable but not necessarily compact
    classes, and the classifier is thrown away at test time. The margin
    fixes compactness; the triplet term adds a direct pair-wise constraint
    between real samples (not proxies), which transfers better to unseen
    identities when each class has only ~13 images and the class centres
    are noisy.
  * Batch-hard mining on P x K batches focuses on the most confusable
    same-database identities in each batch.

Batches: P identities x K images (default 32 x 4 = 128), so every batch
contains positives and negatives for the triplet loss.

Model selection: after each epoch the model embeds the VALIDATION images,
scores the validation pairs and keeps the checkpoint with the best
TAR@FAR=1% (ties -> lower EER -> higher AUC). Test data is never touched.

Usage:
  python train.py                       # defaults used for the submission
  python train.py --arch resnet18 --epochs 20
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

from model import ArcMarginProduct, BatchHardTripletLoss, FaceEmbeddingNet
from utils import (CHECKPOINT_DIR, DEFAULT_DATA_ROOT, RESULTS_DIR, SPLITS_DIR, SUBMISSION_DIR, FaceImageDataset,
                   extract_embeddings, get_device, save_json, set_seed, train_transform,
                   verification_summary)


class PKSampler(Sampler):
    """Yields batches of P identities x K images. Identities with fewer than K
    images are sampled with replacement. One 'epoch' ~ one pass over the data."""

    def __init__(self, labels, P: int, K: int, seed: int):
        self.P, self.K = P, K
        self.by_label = {}
        for i, y in enumerate(labels):
            self.by_label.setdefault(int(y), []).append(i)
        self.labels = sorted(self.by_label)
        self.n_batches = max(1, len(labels) // (P * K))
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            ids = self.rng.choice(self.labels, size=self.P, replace=False)
            batch = []
            for y in ids:
                pool = self.by_label[y]
                batch += list(self.rng.choice(pool, size=self.K, replace=len(pool) < self.K))
            yield batch


def lr_lambda(step: int, warmup: int, total: int, min_ratio: float = 0.01) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def evaluate_val(model, val_paths, pairs, device) -> dict:
    emb = extract_embeddings(model, val_paths, device, flip_tta=True)
    index = {p: i for i, p in enumerate(val_paths)}
    a = emb[[index[p] for p in pairs.abs_a]]
    b = emb[[index[p] for p in pairs.abs_b]]
    scores = np.sum(a * b, axis=1)
    return verification_summary(pairs.label.values, scores)


def portable_args(args) -> dict:
    """Run arguments for logs and checkpoints, with paths relative to submission/ (no machine-specific paths)."""
    return {k: os.path.relpath(v, SUBMISSION_DIR) if isinstance(v, Path) else v for k, v in vars(args).items()}


def plot_curves(log: list[dict], out: Path):
    df = pd.DataFrame(log)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(df.epoch, df.loss_arcface, label="ArcFace loss")
    ax[0].plot(df.epoch, df.loss_triplet, label="Triplet loss")
    ax[0].set_xlabel("epoch"); ax[0].set_title("Training losses"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(df.epoch, df.train_acc, label="train ID accuracy (with margin)")
    ax[1].plot(df.epoch, df.triplet_active, label="fraction of active triplets")
    ax[1].set_xlabel("epoch"); ax[1].set_title("Training signals"); ax[1].legend(); ax[1].grid(alpha=.3)
    ax[2].plot(df.epoch, df.val_auc, label="val AUC")
    ax[2].plot(df.epoch, df.val_tar_far1, label="val TAR@FAR=1%")
    ax[2].plot(df.epoch, 1 - df.val_eer, label="val 1-EER")
    best = df.loc[df.is_best].epoch.max()
    ax[2].axvline(best, color="k", ls="--", lw=1, label=f"selected epoch {best}")
    ax[2].set_xlabel("epoch"); ax[2].set_title("Validation (held-out identities)")
    ax[2].legend(loc="lower right"); ax[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--arch", default="resnet50", choices=["resnet18", "resnet34", "resnet50"])
    ap.add_argument("--keep_maxpool", action="store_true", help="keep ResNet max-pool (4x faster, 4x4 final map)")
    ap.add_argument("--emb_dim", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--P", type=int, default=32, help="identities per batch")
    ap.add_argument("--K", type=int, default=4, help="images per identity per batch")
    ap.add_argument("--lr", type=float, default=2e-4, help="backbone learning rate")
    ap.add_argument("--head_lr_mult", type=float, default=10.0, help="LR multiplier for new layers")
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_epochs", type=int, default=2)
    ap.add_argument("--arc_s", type=float, default=30.0)
    ap.add_argument("--arc_m", type=float, default=0.30)
    ap.add_argument("--tri_margin", type=float, default=0.30)
    ap.add_argument("--lambda_tri", type=float, default=1.0)
    ap.add_argument("--lambda_arc", type=float, default=1.0, help="0 = triplet-only ablation")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=None,
                    help="checkpoint path (default checkpoints/best_model.pth, or <data_root>/ablation/<tag>.pth)")
    ap.add_argument("--tag", default="", help="ablation run name: logs go to results/ablation/<tag>_*")
    args = ap.parse_args()
    if args.out is None:
        args.out = (args.data_root / "ablation" / f"{args.tag}.pth") if args.tag else CHECKPOINT_DIR / "best_model.pth"
    log_dir, prefix = (RESULTS_DIR / "ablation", f"{args.tag}_") if args.tag else (RESULTS_DIR, "")

    set_seed(args.seed)
    device = get_device(args.device)
    data_root = args.data_root.resolve()

    man = pd.read_csv(SPLITS_DIR / "manifest.csv")
    train_df = man[man.split == "train"].reset_index(drop=True)
    val_df = man[man.split == "val"].reset_index(drop=True)
    val_pairs = pd.read_csv(SPLITS_DIR / "pairs_val.csv")
    # hard guarantee: nothing from val/test identities is used for training
    assert not set(train_df.identity) & set(man[man.split != "train"].identity)

    classes = sorted(train_df.identity.unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    train_paths = [data_root / p for p in train_df.path]
    train_labels = train_df.identity.map(class_to_idx).values
    val_paths = [str(data_root / p) for p in sorted(val_df.path)]
    val_pairs["abs_a"] = [str(data_root / p) for p in val_pairs.path_a]
    val_pairs["abs_b"] = [str(data_root / p) for p in val_pairs.path_b]

    ds = FaceImageDataset(train_paths, train_labels, transform=train_transform(), cache=True)
    loader = DataLoader(ds, batch_sampler=PKSampler(train_labels, args.P, args.K, args.seed), num_workers=0)

    model = FaceEmbeddingNet(args.arch, args.emb_dim, pretrained=True, dropout=args.dropout,
                             remove_maxpool=not args.keep_maxpool).to(device)
    arcface = ArcMarginProduct(args.emb_dim, len(classes), s=args.arc_s, m=args.arc_m).to(device)
    triplet = BatchHardTripletLoss(args.tri_margin)

    head_params = list(model.head.parameters()) + list(arcface.parameters())
    opt = torch.optim.AdamW([
        {"params": model.trunk.parameters(), "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.head_lr_mult},
    ], weight_decay=args.weight_decay)
    total_steps = args.epochs * len(loader)
    warmup = args.warmup_epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, warmup, total_steps))

    print(f"device={device}  train: {len(classes)} ids / {len(train_df)} imgs  "
          f"val: {val_df.identity.nunique()} ids / {len(val_df)} imgs / {len(val_pairs)} pairs  "
          f"steps/epoch={len(loader)}")

    # epoch 0 = ImageNet initialisation (before any face training)
    v0 = evaluate_val(model, val_paths, val_pairs, device)
    print(f"epoch  0 (init)  val AUC={v0['auc']:.4f} EER={v0['eer']:.4f} TAR@1%={v0['tar_at_far_1e-2']:.4f}")

    log, best_key = [], None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train(); arcface.train()
        sums = {"arc": 0.0, "tri": 0.0, "acc": 0.0, "active": 0.0}
        t0 = time.time()
        for x, y in loader:
            x, y = x.to(device), torch.as_tensor(y).to(device)
            emb = model(x, normalize=False)
            logits, cosine = arcface(emb, y)
            l_arc = F.cross_entropy(logits, y)
            l_tri, active = triplet(emb, y)
            loss = args.lambda_arc * l_arc + args.lambda_tri * l_tri
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(arcface.parameters()), 5.0)
            opt.step(); sched.step()
            sums["arc"] += l_arc.item(); sums["tri"] += l_tri.item()
            sums["acc"] += (logits.argmax(1) == y).float().mean().item()
            sums["active"] += float(active)
        n = len(loader)
        v = evaluate_val(model, val_paths, val_pairs, device)
        key = (round(v["tar_at_far_1e-2"], 4), -round(v["eer"], 4), round(v["auc"], 5))
        is_best = best_key is None or key > best_key
        row = dict(epoch=epoch, loss_arcface=sums["arc"] / n, loss_triplet=sums["tri"] / n,
                   train_acc=sums["acc"] / n, triplet_active=sums["active"] / n,
                   val_auc=v["auc"], val_eer=v["eer"], val_tar_far1=v["tar_at_far_1e-2"],
                   val_tar_far01=v["tar_at_far_1e-3"], lr=opt.param_groups[0]["lr"],
                   seconds=time.time() - t0, is_best=is_best)
        log.append(row)
        if is_best:
            best_key = key
            torch.save({
                "model_state": model.state_dict(),
                "model_config": model.config,
                "arcface_state": arcface.state_dict(),
                "class_to_idx": class_to_idx,
                "epoch": epoch, "val_metrics": v, "train_args": portable_args(args),
            }, args.out)
        print(f"epoch {epoch:2d}  arc={row['loss_arcface']:.3f} tri={row['loss_triplet']:.3f} "
              f"acc={row['train_acc']:.3f} active={row['triplet_active']:.2f} | "
              f"val AUC={v['auc']:.4f} EER={v['eer']:.4f} TAR@1%={v['tar_at_far_1e-2']:.4f} "
              f"TAR@0.1%={v['tar_at_far_1e-3']:.4f} | {row['seconds']:.0f}s{'  *best*' if is_best else ''}",
              flush=True)

    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / f"{prefix}training_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader(); w.writerows(log)
    plot_curves(log, log_dir / f"{prefix}training_curves.png")
    best = max(log, key=lambda r: (round(r["val_tar_far1"], 4), -round(r["val_eer"], 4), round(r["val_auc"], 5)))
    save_json({"selected_epoch": best["epoch"], "selection_rule": "max val TAR@FAR=1%, then min EER, then max AUC",
               "val_at_init": v0, "val_at_selected": {k: best[k] for k in best if k.startswith("val_")},
               "train_minutes": (time.time() - t_start) / 60, "device": str(device), "args": portable_args(args)},
              log_dir / f"{prefix}training_summary.json")
    print(f"done in {(time.time() - t_start) / 60:.1f} min - best epoch {best['epoch']} -> {args.out}")


if __name__ == "__main__":
    main()
