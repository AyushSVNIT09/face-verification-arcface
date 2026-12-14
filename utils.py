"""Shared helpers: paths, seeding, device selection, image loading,
embedding extraction and verification metrics (ROC / AUC / EER / TAR@FAR).

The verification metrics are implemented directly in NumPy (rather than
calling a library) so the threshold logic is explicit and auditable.
roc_analysis.py cross-checks the AUC against scikit-learn.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
SUBMISSION_DIR = Path(__file__).resolve().parent
# Raw + processed face images live OUTSIDE the submission folder on purpose:
# the FEI and MUCT licences do not allow redistributing the images.
DEFAULT_DATA_ROOT = Path(os.environ.get("FACEVER_DATA_ROOT", SUBMISSION_DIR.parent / "data"))
SPLITS_DIR = SUBMISSION_DIR / "splits"
RESULTS_DIR = SUBMISSION_DIR / "results"
CHECKPOINT_DIR = SUBMISSION_DIR / "checkpoints"

IMG_SIZE = 112
# Backbone is initialised from ImageNet weights, so we use ImageNet statistics.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Reproducibility / device
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def update_json(path: Path, key: str, value) -> None:
    """Merge one top-level key into a JSON file (used so several scripts can
    contribute sections to results/evaluation_results.json)."""
    data = {}
    if path.exists():
        with open(path) as f:
            data = json.load(f)
    data[key] = value
    save_json(data, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def eval_transform() -> T.Compose:
    return T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def train_transform() -> T.Compose:
    return T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.92, 1.08)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.35, 0.35, 0.25, 0.03)], p=0.8),
        T.RandomGrayscale(p=0.1),
        T.RandomApply([T.RandomRotation(8)], p=0.3),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


class FaceImageDataset(Dataset):
    """Aligned face crops. Images are small (112x112) so they are cached in
    memory after the first read."""

    def __init__(self, paths, labels=None, transform=None, cache: bool = True):
        self.paths = [Path(p) for p in paths]
        self.labels = list(labels) if labels is not None else [-1] * len(self.paths)
        self.transform = transform or eval_transform()
        self.cache = {} if cache else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if self.cache is not None and i in self.cache:
            img = self.cache[i]
        else:
            img = load_image(self.paths[i])
            if self.cache is not None:
                self.cache[i] = img
        return self.transform(img), self.labels[i]


@torch.no_grad()
def extract_embeddings(model, paths, device, batch_size: int = 256,
                       flip_tta: bool = True) -> np.ndarray:
    """Return L2-normalised embeddings (N, D) for a list of image paths.

    With flip_tta the embedding of the horizontally flipped image is added
    before re-normalising (a standard, cheap test-time augmentation)."""
    model.eval()
    loader = DataLoader(FaceImageDataset(paths, cache=False), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    out = []
    for x, _ in loader:
        x = x.to(device)
        e = model(x)
        if flip_tta:
            e = e + model(torch.flip(x, dims=[3]))
        out.append(torch.nn.functional.normalize(e, dim=1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


# --------------------------------------------------------------------------- #
# Verification metrics (score >= threshold  =>  "match")
# --------------------------------------------------------------------------- #
def roc_curve_np(labels: np.ndarray, scores: np.ndarray):
    """ROC from raw similarity scores. Returns (fpr, tpr, thresholds) where
    point i corresponds to accepting every pair with score >= thresholds[i].
    The first point is (0, 0) at threshold +inf."""
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    # last index of each block of tied scores
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(s) - 1]
    tps = np.cumsum(y)[idx]
    fps = (idx + 1) - tps
    P, N = y.sum(), len(y) - y.sum()
    tpr = np.r_[0.0, tps / P]
    fpr = np.r_[0.0, fps / N]
    thr = np.r_[np.inf, s[idx]]
    return fpr, tpr, thr


def auc_np(fpr: np.ndarray, tpr: np.ndarray) -> float:
    return float(np.trapezoid(tpr, fpr))


def eer_np(fpr, tpr, thr):
    """Equal Error Rate: operating point where FAR == FRR (=1-TPR).
    Linear interpolation between the two ROC points that bracket it."""
    fnr = 1.0 - tpr
    diff = fnr - fpr                      # decreasing from 1 to -1
    i = int(np.where(diff <= 0)[0][0])    # first point where FAR >= FRR
    if i == 0:
        return 0.0, float(thr[1])
    d0, d1 = diff[i - 1], diff[i]
    w = d0 / (d0 - d1) if d0 != d1 else 0.0
    eer = fpr[i - 1] + w * (fpr[i] - fpr[i - 1])
    t_hi = thr[i - 1] if np.isfinite(thr[i - 1]) else thr[i]
    t = t_hi + w * (thr[i] - t_hi)
    return float(eer), float(t)


def tar_at_far(fpr, tpr, thr, far_target: float):
    """Highest TAR achievable while keeping FAR <= far_target, plus the
    (lowest) threshold that achieves it."""
    ok = np.where(fpr <= far_target + 1e-12)[0]
    i = int(ok[-1])
    return float(tpr[i]), float(thr[i]), float(fpr[i])


def threshold_for_far(impostor_scores: np.ndarray, far_target: float) -> float:
    """Smallest threshold t such that the fraction of impostor scores >= t is
    <= far_target. Ties are handled by moving just above the tied score."""
    s = np.sort(np.asarray(impostor_scores, dtype=np.float64))[::-1]
    k = int(np.floor(far_target * len(s)))      # number of false accepts allowed
    if k >= len(s):
        return float(s[-1])
    t = s[k]                                    # (k+1)-th highest impostor score
    return float(np.nextafter(t, np.inf))       # strictly above it => <= k accepts


def binary_metrics(labels, scores, threshold: float) -> dict:
    labels = np.asarray(labels).astype(bool)
    pred = np.asarray(scores) >= threshold
    tp = int(np.sum(pred & labels))
    fp = int(np.sum(pred & ~labels))
    tn = int(np.sum(~pred & ~labels))
    fn = int(np.sum(~pred & labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "accuracy": (tp + tn) / len(labels),
        "precision": precision,
        "recall_TAR": recall,
        "f1": f1,
        "FAR": fp / (fp + tn) if fp + tn else 0.0,
        "FRR": fn / (fn + tp) if fn + tp else 0.0,
    }


def verification_summary(labels, scores) -> dict:
    fpr, tpr, thr = roc_curve_np(labels, scores)
    eer, eer_thr = eer_np(fpr, tpr, thr)
    t1, t1_thr, _ = tar_at_far(fpr, tpr, thr, 1e-2)
    t01, t01_thr, _ = tar_at_far(fpr, tpr, thr, 1e-3)
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores)
    return {
        "n_genuine": int(labels.sum()),
        "n_impostor": int((~labels).sum()),
        "auc": auc_np(fpr, tpr),
        "eer": eer, "eer_threshold": eer_thr,
        "tar_at_far_1e-2": t1, "threshold_at_far_1e-2": t1_thr,
        "tar_at_far_1e-3": t01, "threshold_at_far_1e-3": t01_thr,
        "genuine_mean": float(scores[labels].mean()),
        "genuine_std": float(scores[labels].std()),
        "impostor_mean": float(scores[~labels].mean()),
        "impostor_std": float(scores[~labels].std()),
    }
