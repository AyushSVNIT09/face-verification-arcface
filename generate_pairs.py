"""Task 3 - Positive & negative pair generation.

Builds balanced verification pairs for the VALIDATION identities (used for
checkpoint selection and threshold calibration) and the TEST identities
(used only for final reporting).

Positive pairs (label 1): two different images of the same identity.
  * All unordered combinations (i < j) inside each identity are enumerated,
    then sampled ROUND-ROBIN across identities so that identities with many
    images (MUCT ~14) do not dominate those with fewer (FEI ~11).
Negative pairs (label 0): images of two different identities.
  * Identity pair drawn uniformly, then one random image from each.
  * By default both identities come from the SAME source database. FEI
    (white studio background) vs MUCT (grey backdrop, coloured lighting) is
    trivially separable by background/capture domain; cross-database
    negatives would inflate AUC without measuring face recognition.
  * Negatives per source mirror the number of positives per source.

Duplicate / leakage prevention:
  * pairs are stored as canonical (min(path), max(path)) tuples in a set,
    so (A,B) and (B,A) cannot both appear, and self-pairs (A,A) are refused;
  * pairs only use images from the requested split, and the script asserts
    that none of their identities - or any of their raw-file MD5 hashes -
    occur in the training split.

Outputs: splits/pairs_val.csv, splits/pairs_test.csv, results/pairs_summary.json
Usage:   python generate_pairs.py --n_test 5000 --n_val 3000
"""
from __future__ import annotations

import argparse
import itertools
from collections import defaultdict

import numpy as np
import pandas as pd

from utils import RESULTS_DIR, SPLITS_DIR, save_json


def positive_pairs(df: pd.DataFrame, n: int, rng: np.random.Generator):
    per_id = {}
    for ident, g in df.groupby("identity"):
        paths = sorted(g.path)
        combos = list(itertools.combinations(paths, 2))
        rng.shuffle(combos)
        per_id[ident] = combos
    available = sum(len(v) for v in per_id.values())
    n = min(n, available)
    chosen, seen = [], set()
    queues = {k: list(v) for k, v in per_id.items()}
    order = sorted(queues)
    while len(chosen) < n:
        rng.shuffle(order)
        progressed = False
        for ident in order:
            if len(chosen) >= n:
                break
            q = queues[ident]
            while q:
                a, b = q.pop()
                key = (min(a, b), max(a, b))
                if a != b and key not in seen:
                    seen.add(key)
                    chosen.append((key[0], key[1], ident, ident))
                    progressed = True
                    break
        if not progressed:
            break
    return chosen, available


def negative_pairs(df: pd.DataFrame, n: int, rng: np.random.Generator, exclude: set):
    paths_of = {k: sorted(g.path) for k, g in df.groupby("identity")}
    ids = sorted(paths_of)
    chosen, seen = [], set(exclude)
    attempts = 0
    while len(chosen) < n:
        attempts += 1
        if attempts > 200 * n:
            raise RuntimeError("could not draw enough unique negative pairs")
        ia, ib = rng.choice(len(ids), size=2, replace=False)
        id_a, id_b = ids[ia], ids[ib]
        a = paths_of[id_a][rng.integers(len(paths_of[id_a]))]
        b = paths_of[id_b][rng.integers(len(paths_of[id_b]))]
        key = (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        ida, idb = (id_a, id_b) if a <= b else (id_b, id_a)
        chosen.append((key[0], key[1], ida, idb))
    return chosen


def build_split_pairs(man: pd.DataFrame, split: str, n_pos: int, neg_same_source: bool, seed: int):
    rng = np.random.default_rng(seed)
    df = man[man.split == split]
    pos, available = positive_pairs(df, n_pos, rng)
    pos_keys = {(a, b) for a, b, _, _ in pos}
    src_of_id = df.groupby("identity").source.first().to_dict()

    if neg_same_source:
        pos_per_source = defaultdict(int)
        for _, _, ident, _ in pos:
            pos_per_source[src_of_id[ident]] += 1
        neg = []
        for source, k in sorted(pos_per_source.items()):
            neg += negative_pairs(df[df.source == source], k, rng, pos_keys | {(a, b) for a, b, _, _ in neg})
    else:
        neg = negative_pairs(df, len(pos), rng, pos_keys)

    rows = [dict(path_a=a, path_b=b, identity_a=ia, identity_b=ib, label=1) for a, b, ia, ib in pos]
    rows += [dict(path_a=a, path_b=b, identity_a=ia, identity_b=ib, label=0) for a, b, ia, ib in neg]
    pairs = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    pairs.insert(0, "pair_id", [f"{split}_{i:05d}" for i in range(len(pairs))])
    pairs["source_a"] = pairs.identity_a.map(src_of_id)
    pairs["source_b"] = pairs.identity_b.map(src_of_id)
    return pairs, available


def check_pairs(pairs: pd.DataFrame, man: pd.DataFrame, split: str) -> dict:
    keys = list(zip(pairs.path_a, pairs.path_b))
    assert all(a < b for a, b in keys), "pair not canonical / self-pair"
    assert len(set(keys)) == len(keys), "duplicate pair"
    assert ((pairs.identity_a == pairs.identity_b) == (pairs.label == 1)).all(), "label mismatch"
    split_of = man.set_index("path").split
    assert set(split_of[pairs.path_a]) == {split} and set(split_of[pairs.path_b]) == {split}
    train = man[man.split == "train"]
    pair_ids = set(pairs.identity_a) | set(pairs.identity_b)
    assert not (pair_ids & set(train.identity)), "pair identity seen in training"
    md5_of = man.set_index("path").md5_raw
    pair_md5 = set(md5_of[pairs.path_a]) | set(md5_of[pairs.path_b])
    assert not (pair_md5 & set(train.md5_raw)), "pair image identical to a training image"
    return {"canonical_no_self_pairs": True, "no_duplicate_pairs": True, "labels_consistent": True,
            "identities_disjoint_from_train": True, "no_raw_md5_shared_with_train": True}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_test", type=int, default=5000, help="positive (and negative) pairs for test")
    ap.add_argument("--n_val", type=int, default=3000, help="positive (and negative) pairs for val")
    ap.add_argument("--allow_cross_source_negatives", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    man = pd.read_csv(SPLITS_DIR / "manifest.csv")
    summary = {"negative_policy": "any_source" if args.allow_cross_source_negatives else "same_source"}
    for split, n, seed_off in (("val", args.n_val, 1), ("test", args.n_test, 2)):
        pairs, available = build_split_pairs(man, split, n, not args.allow_cross_source_negatives,
                                             args.seed + seed_off)
        checks = check_pairs(pairs, man, split)
        pairs.to_csv(SPLITS_DIR / f"pairs_{split}.csv", index=False)
        pos, neg = pairs[pairs.label == 1], pairs[pairs.label == 0]
        per_id_pos = pos.groupby("identity_a").size()
        summary[split] = {
            "positive_pairs": int(len(pos)), "negative_pairs": int(len(neg)),
            "positive_pairs_available": int(available),
            "identities": int(man[man.split == split].identity.nunique()),
            "unique_images_used": int(len(set(pairs.path_a) | set(pairs.path_b))),
            "positives_per_identity": {"min": int(per_id_pos.min()), "max": int(per_id_pos.max())},
            "pairs_by_source": {f"{s}/{'pos' if l else 'neg'}": int(v) for (s, l), v
                                in pairs.groupby(["source_a", "label"]).size().items()},
            "checks": checks,
        }
        print(f"{split}: {len(pos)} positive / {len(neg)} negative pairs "
              f"({available} positive combinations available), checks passed")
    save_json(summary, RESULTS_DIR / "pairs_summary.json")


if __name__ == "__main__":
    main()
