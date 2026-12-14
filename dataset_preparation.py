"""Task 1 - Dataset preparation.

Builds an aligned, identity-labelled face dataset from two consented,
research-licensed face databases and writes an identity-disjoint
train / val / test split.

Sources (downloaded by --download; NOT redistributed with this submission):
  * FEI Face Database (Centro Universitario FEI, Brazil) - 200 volunteers
    (students and staff), 14 images each, head rotation up to ~180 deg.
    "Available for research purposes only. Permission to use but not
    distribute or reproduce this database is granted to all researchers."
  * MUCT Face Database (University of Cape Town) - 276 volunteers,
    3755 images, 5 camera views, several lighting set-ups. Volunteers
    consented; images must not be reproduced in public documents.

Pipeline per image:
  1. exact-duplicate removal (MD5 of the raw file)
  2. face detection with OpenCV YuNet (detector only; it does NOT produce
     identity embeddings), keep the most confident face
  3. quality gates: detection score, pose (yaw proxy from 5 landmarks)
  4. 5-point similarity-transform alignment to the standard 112x112
     ArcFace landmark template, crop + resize
  5. save as  <data_root>/processed/person_XXXX/img_YY.jpg
(Per-channel normalisation with ImageNet statistics happens in the data
loader, see utils.eval_transform.)

Splitting: identities (not images) are assigned to train / val / test,
stratified by source database, so test identities are never seen in
training. MUCT subjects 247 and 248 are identical twins and are kept in the
same split.

Outputs:
  <data_root>/processed/...                    aligned crops (local only)
  splits/manifest.csv                          every kept image + its split
  splits/rejected.csv                          every dropped image + reason
  results/dataset_stats.json                   counts used in README/report

Usage:
  python dataset_preparation.py --download
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import tarfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils import (DEFAULT_DATA_ROOT, IMG_SIZE, RESULTS_DIR, SPLITS_DIR, save_json,
                   set_seed)

FEI_URLS = [f"https://fei.edu.br/~cet/originalimages_part{i}.zip" for i in range(1, 5)]
MUCT_URLS = [f"https://github.com/StephenMilborrow/muct/raw/master/muct-{c}-jpg-v1.tar.gz"
             for c in "abcde"]
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")

# Standard ArcFace 5-point template for a 112x112 crop:
# (image-left eye, image-right eye, nose tip, image-left mouth, image-right mouth)
ARCFACE_TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

FEI_RE = re.compile(r"^(\d+)-(\d+)\.jpg$", re.I)
MUCT_RE = re.compile(r"^i(\d{3})([a-z])([a-e])-([mf])([gn])\.jpg$", re.I)
MUCT_TWINS = {"muct_247", "muct_248"}


# --------------------------------------------------------------------------- #
# Download / safe extraction
# --------------------------------------------------------------------------- #
def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def safe_extract_zip(archive: Path, out_dir: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        for m in zf.infolist():
            target = (out_dir / m.filename).resolve()
            if not str(target).startswith(str(out_dir.resolve())):
                raise RuntimeError(f"unsafe path in {archive}: {m.filename}")
        zf.extractall(out_dir)


def safe_extract_tar(archive: Path, out_dir: Path) -> None:
    with tarfile.open(archive) as tf:
        tf.extractall(out_dir, filter="data")   # rejects absolute paths / '..' / links out


def fetch_and_extract(data_root: Path, do_download: bool) -> tuple[Path, Path, Path]:
    arch = data_root / "raw" / "archives"
    fei_dir, muct_dir = data_root / "raw" / "fei", data_root / "raw" / "muct"
    detector = data_root / "models" / "face_detection_yunet_2023mar.onnx"
    fei_archives = [arch / f"fei_originalimages_part{i}.zip" for i in range(1, 5)]
    muct_archives = [arch / f"muct-{c}-jpg-v1.tar.gz" for c in "abcde"]
    if do_download:
        print("Downloading sources ...")
        for url, dest in zip(FEI_URLS, fei_archives):
            download(url, dest)
        for url, dest in zip(MUCT_URLS, muct_archives):
            download(url, dest)
        download(YUNET_URL, detector)
    missing = [p for p in fei_archives + muct_archives + [detector] if not p.exists()]
    if missing:
        raise SystemExit(f"Missing files (run with --download): {missing}")

    for out_dir, archives, fn in [(fei_dir, fei_archives, safe_extract_zip),
                                  (muct_dir, muct_archives, safe_extract_tar)]:
        marker = out_dir / ".extracted"
        if marker.exists():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        for a in archives:
            print(f"  extracting {a.name}")
            fn(a, out_dir)
        marker.touch()
    return fei_dir, muct_dir, detector


# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #
def index_sources(fei_dir: Path, muct_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(fei_dir.rglob("*.jpg")):
        m = FEI_RE.match(p.name)
        if m:
            sid, view = int(m.group(1)), int(m.group(2))
            rows.append(dict(source="FEI", source_identity=f"fei_{sid:03d}", source_file=str(p),
                             attrs=f"view={view:02d}"))
    for p in sorted(muct_dir.rglob("*.jpg")):
        m = MUCT_RE.match(p.name)
        if m:
            sid, light, cam = m.group(1), m.group(2), m.group(3)
            rows.append(dict(source="MUCT", source_identity=f"muct_{sid}", source_file=str(p),
                             attrs=f"light={light},camera={cam}"))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No source images found.")
    return df


def md5(path: Path | str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Detection + alignment
# --------------------------------------------------------------------------- #
class Aligner:
    def __init__(self, model_path: Path, score_thr: float, max_abs_yaw: float,
                 min_iod_px: float, out_size: int = IMG_SIZE):
        self.det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), 0.5, 0.3, 50)
        self.score_thr, self.max_abs_yaw, self.min_iod = score_thr, max_abs_yaw, min_iod_px
        self.out_size = out_size
        self.template = ARCFACE_TEMPLATE * (out_size / 112.0)

    def __call__(self, img: np.ndarray):
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img)
        if faces is None or len(faces) == 0:
            return None, {"reason": "no_face_detected"}
        # most confident face, ties broken by area
        f = faces[np.lexsort((faces[:, 2] * faces[:, 3], faces[:, -1]))[-1]]
        score = float(f[-1])
        lm = f[4:14].reshape(5, 2).astype(np.float32)
        e1, e2, nose = lm[0], lm[1], lm[2]
        eye_vec = e2 - e1
        iod = float(np.linalg.norm(eye_vec))
        info = {"det_score": score, "iod_px": iod, "n_faces": int(len(faces))}
        if iod < 1e-3:
            return None, {**info, "reason": "degenerate_landmarks"}
        # yaw proxy: offset of the nose tip from the eye midpoint, measured
        # along the eye line, in units of inter-ocular distance (0 = frontal)
        yaw = float(np.dot(nose - (e1 + e2) / 2, eye_vec / iod) / iod)
        roll = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))
        info.update(yaw=yaw, roll=roll)
        if score < self.score_thr:
            return None, {**info, "reason": "low_detection_score"}
        if abs(yaw) > self.max_abs_yaw:
            return None, {**info, "reason": "extreme_pose"}
        if iod < self.min_iod:
            return None, {**info, "reason": "face_too_small"}
        M, _ = cv2.estimateAffinePartial2D(lm, self.template, method=cv2.LMEDS)
        if M is None:
            return None, {**info, "reason": "alignment_failed"}
        crop = cv2.warpAffine(img, M, (self.out_size, self.out_size),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return crop, info


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def identity_split(identities_by_source: dict[str, list[str]], ratios, seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    assignment = {}
    for source in sorted(identities_by_source):
        ids = sorted(identities_by_source[source])
        # group identical twins so they always land in the same split
        groups, seen = [], set()
        twins = sorted(MUCT_TWINS & set(ids))
        if len(twins) > 1:
            groups.append(twins)
            seen.update(twins)
        groups += [[i] for i in ids if i not in seen]
        order = rng.permutation(len(groups))
        n = len(ids)
        n_train = int(round(ratios[0] * n))
        n_val = int(round(ratios[1] * n))
        count = 0
        for gi in order:
            split = "train" if count < n_train else ("val" if count < n_train + n_val else "test")
            for ident in groups[gi]:
                assignment[ident] = split
            count += len(groups[gi])
    return assignment


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--download", action="store_true", help="download the source archives + detector")
    ap.add_argument("--min_det_score", type=float, default=0.80)
    ap.add_argument("--max_abs_yaw", type=float, default=0.50,
                    help="drop near-profile faces whose 5-point landmarks are unreliable")
    ap.add_argument("--min_iod_px", type=float, default=20.0, help="min inter-ocular distance in source px")
    ap.add_argument("--min_images_per_id", type=int, default=4)
    ap.add_argument("--split", type=float, nargs=3, default=(0.70, 0.10, 0.20), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    data_root = args.data_root.resolve()
    fei_dir, muct_dir, detector = fetch_and_extract(data_root, args.download)
    src = index_sources(fei_dir, muct_dir)
    print(f"Indexed {len(src)} source images "
          f"({src.source.value_counts().to_dict()}), {src.source_identity.nunique()} identities")

    # ---- 1. exact duplicate removal --------------------------------------- #
    src["md5_raw"] = [md5(p) for p in tqdm(src.source_file, desc="hashing")]
    rejected = []
    keep = np.ones(len(src), dtype=bool)
    for h, grp in src.groupby("md5_raw"):
        if len(grp) == 1:
            continue
        if grp.source_identity.nunique() > 1:          # same bytes, different labels
            for i in grp.index:
                keep[i] = False
                rejected.append({**src.loc[i, ["source", "source_identity", "source_file"]].to_dict(),
                                 "reason": "duplicate_across_identities"})
        else:
            for i in grp.index[1:]:
                keep[i] = False
                rejected.append({**src.loc[i, ["source", "source_identity", "source_file"]].to_dict(),
                                 "reason": "exact_duplicate"})
    src = src[keep].reset_index(drop=True)

    # ---- 2-4. detect, gate, align ----------------------------------------- #
    aligner = Aligner(detector, args.min_det_score, args.max_abs_yaw, args.min_iod_px)
    crops, kept_rows = {}, []
    for r in tqdm(src.itertuples(index=False), total=len(src), desc="detect+align"):
        img = cv2.imread(r.source_file)
        if img is None:
            rejected.append(dict(source=r.source, source_identity=r.source_identity,
                                 source_file=r.source_file, reason="unreadable"))
            continue
        crop, info = aligner(img)
        if crop is None:
            rejected.append(dict(source=r.source, source_identity=r.source_identity,
                                 source_file=r.source_file, **info))
            continue
        crops[r.source_file] = crop
        kept_rows.append({**r._asdict(), **info})
    kept = pd.DataFrame(kept_rows)

    # ---- identities with too few usable images ---------------------------- #
    counts = kept.source_identity.value_counts()
    too_few = set(counts[counts < args.min_images_per_id].index)
    for r in kept[kept.source_identity.isin(too_few)].itertuples(index=False):
        rejected.append(dict(source=r.source, source_identity=r.source_identity,
                             source_file=r.source_file, reason="identity_below_min_images"))
    kept = kept[~kept.source_identity.isin(too_few)].reset_index(drop=True)

    # ---- 5. write aligned crops with a clean person_XXXX/img_YY layout ----- #
    processed = data_root / "processed"
    if processed.exists():
        shutil.rmtree(processed)
    id_order = sorted(kept.source_identity.unique(), key=lambda s: (s.split("_")[0], s))
    person_of = {sid: f"person_{i + 1:04d}" for i, sid in enumerate(id_order)}
    kept["identity"] = kept.source_identity.map(person_of)
    kept = kept.sort_values(["identity", "source_file"]).reset_index(drop=True)
    kept["img_idx"] = kept.groupby("identity").cumcount() + 1
    rel_paths, crop_md5 = [], []
    for r in kept.itertuples(index=False):
        rel = Path("processed") / r.identity / f"img_{r.img_idx:02d}.jpg"
        out = data_root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), crops[r.source_file], [cv2.IMWRITE_JPEG_QUALITY, 95])
        rel_paths.append(str(rel))
        crop_md5.append(md5(out))
    kept["path"] = rel_paths
    kept["md5_crop"] = crop_md5

    # ---- identity-disjoint split ------------------------------------------ #
    by_source = kept.groupby("source").source_identity.unique().apply(list).to_dict()
    assignment = identity_split(by_source, args.split, args.seed)
    kept["split"] = kept.source_identity.map(assignment)

    # leakage checks
    ids = {s: set(kept[kept.split == s].identity) for s in ("train", "val", "test")}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"]), \
        "identity overlap between splits"
    hashes = {s: set(kept[kept.split == s].md5_raw) for s in ("train", "val", "test")}
    assert not (hashes["train"] & (hashes["val"] | hashes["test"])), "identical image in train and val/test"
    twin_splits = set(kept[kept.source_identity.isin(MUCT_TWINS)].split)
    assert len(twin_splits) <= 1, "twins split across partitions"

    # ---- save ------------------------------------------------------------- #
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["path", "identity", "split", "source", "source_identity", "attrs", "det_score",
            "yaw", "roll", "iod_px", "md5_raw", "md5_crop"]
    man = kept[cols].copy()
    man["source_file"] = [str(Path(p).relative_to(data_root)) for p in kept.source_file]
    man.to_csv(SPLITS_DIR / "manifest.csv", index=False, float_format="%.4f")
    rej = pd.DataFrame(rejected)
    if not rej.empty:
        rej["source_file"] = [str(Path(p).relative_to(data_root)) for p in rej.source_file]
    rej.to_csv(SPLITS_DIR / "rejected.csv", index=False, float_format="%.4f")

    stats = {
        "sources": {
            "FEI": {"name": "FEI Face Database", "url": "https://fei.edu.br/~cet/facedatabase.html",
                    "licence": "Research purposes only; use permitted, redistribution/reproduction not permitted."},
            "MUCT": {"name": "MUCT Landmarked Face Database", "url": "https://github.com/StephenMilborrow/muct",
                     "licence": "Freely available for research; consenting volunteers; images must not be "
                                "reproduced in public documents."},
        },
        "raw_images": int(len(src) + sum(r["reason"] in ("exact_duplicate", "duplicate_across_identities")
                                         for r in rejected)),
        "raw_identities": int(src.source_identity.nunique()),
        "kept_images": int(len(kept)),
        "kept_identities": int(kept.identity.nunique()),
        "rejections": dict(Counter(r["reason"] for r in rejected)),
        "preprocessing": {
            "detector": "OpenCV YuNet (face_detection_yunet_2023mar.onnx)",
            "min_det_score": args.min_det_score, "max_abs_yaw": args.max_abs_yaw,
            "min_iod_px": args.min_iod_px, "alignment": "5-point similarity transform to ArcFace template",
            "crop_size": IMG_SIZE, "normalisation": "ImageNet mean/std at load time",
        },
        "split_ratios": list(args.split), "seed": args.seed,
        "splits": {},
    }
    for s in ("train", "val", "test"):
        d = kept[kept.split == s]
        per_id = d.groupby("identity").size()
        stats["splits"][s] = {
            "identities": int(d.identity.nunique()), "images": int(len(d)),
            "by_source": {src_name: {"identities": int(g.identity.nunique()), "images": int(len(g))}
                          for src_name, g in d.groupby("source")},
            "images_per_identity": {"min": int(per_id.min()), "mean": round(float(per_id.mean()), 2),
                                    "max": int(per_id.max())},
        }
    per_id = kept.groupby("identity").size()
    stats["images_per_identity"] = {"min": int(per_id.min()), "mean": round(float(per_id.mean()), 2),
                                    "median": float(per_id.median()), "max": int(per_id.max())}
    stats["leakage_checks"] = {"identity_overlap": 0, "raw_md5_overlap_train_vs_eval": 0,
                               "twins_same_split": True}
    save_json(stats, RESULTS_DIR / "dataset_stats.json")

    print("\nKept {} images of {} identities".format(stats["kept_images"], stats["kept_identities"]))
    print("Rejections:", stats["rejections"])
    for s, v in stats["splits"].items():
        print(f"  {s:5s}: {v['identities']:4d} ids  {v['images']:5d} imgs  {v['by_source']}")


if __name__ == "__main__":
    main()
