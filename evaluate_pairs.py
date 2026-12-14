"""Task 4 - Embeddings & cosine similarity for every evaluation pair.

    Image A -> ResNet -> 512-D embedding A (L2-normalised)
    Image B -> ResNet -> 512-D embedding B (L2-normalised)
    cosine(A, B) = <A, B>          (both unit length)

Similarity is computed on the embedding layer output - the ArcFace
classifier / logits are not used at all at evaluation time (the checkpoint
does not even need to be loaded with them).

Each unique image is embedded once and cached, then the pair scores are a
row-wise dot product. Horizontal-flip test-time augmentation is on by
default (embedding = normalise(f(x) + f(flip(x)))).

Also scores the same pairs with an ImageNet-only ResNet-50 (no face
training, 2048-D pooled features) as a reference baseline.

Outputs:
  results/pair_scores_val.csv, results/pair_scores_test.csv
  results/pair_scores_test_imagenet_baseline.csv  (unless --no_baseline)
Usage:
  python evaluate_pairs.py --checkpoint checkpoints/best_model.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model import ImageNetBaseline, build_model_from_checkpoint
from utils import (CHECKPOINT_DIR, DEFAULT_DATA_ROOT, RESULTS_DIR, SPLITS_DIR, extract_embeddings,
                   get_device, set_seed, verification_summary)


def score_pairs(model, pairs: pd.DataFrame, data_root: Path, device, flip_tta: bool) -> np.ndarray:
    unique = sorted(set(pairs.path_a) | set(pairs.path_b))
    emb = extract_embeddings(model, [str(data_root / p) for p in unique], device, flip_tta=flip_tta)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4), "embeddings must be unit-norm"
    index = {p: i for i, p in enumerate(unique)}
    a = emb[[index[p] for p in pairs.path_a]]
    b = emb[[index[p] for p in pairs.path_b]]
    return np.sum(a * b, axis=1)          # cosine similarity of unit vectors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "best_model.pth")
    ap.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--no_flip_tta", action="store_true")
    ap.add_argument("--no_baseline", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    set_seed(0)
    device = get_device(args.device)
    data_root = args.data_root.resolve()
    flip = not args.no_flip_tta

    model = build_model_from_checkpoint(args.checkpoint, device)
    baseline = None if args.no_baseline else ImageNetBaseline().to(device).eval()

    for split in args.splits:
        pairs = pd.read_csv(SPLITS_DIR / f"pairs_{split}.csv")
        out = pairs[["pair_id", "path_a", "path_b", "identity_a", "identity_b", "source_a", "label"]].copy()
        out["cosine"] = score_pairs(model, pairs, data_root, device, flip)
        out.to_csv(RESULTS_DIR / f"pair_scores_{split}.csv", index=False, float_format="%.6f")
        s = verification_summary(out.label.values, out.cosine.values)
        print(f"[{split}] fine-tuned ResNet: AUC={s['auc']:.4f} EER={s['eer']:.4f} "
              f"TAR@FAR=1%={s['tar_at_far_1e-2']:.4f} TAR@FAR=0.1%={s['tar_at_far_1e-3']:.4f}")
        if baseline is not None and split == "test":
            b = out.drop(columns="cosine").copy()
            b["cosine"] = score_pairs(baseline, pairs, data_root, device, flip)
            b.to_csv(RESULTS_DIR / f"pair_scores_{split}_imagenet_baseline.csv", index=False, float_format="%.6f")
            sb = verification_summary(b.label.values, b.cosine.values)
            print(f"[{split}] ImageNet baseline: AUC={sb['auc']:.4f} EER={sb['eer']:.4f} "
                  f"TAR@FAR=1%={sb['tar_at_far_1e-2']:.4f}")


if __name__ == "__main__":
    main()
