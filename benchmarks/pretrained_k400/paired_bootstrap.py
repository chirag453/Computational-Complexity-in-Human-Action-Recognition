#!/usr/bin/env python3
"""Paired video-level bootstrap for FP32 vs FP16 Top-1/Top-5 retention.

Usage:
  python paired_bootstrap.py --logits logits_r3d_18.npz \
    --labels k400_val_manifest.csv --n_boot 10000 --seed 2026
"""
import argparse, csv, json, sys
import numpy as np


def topk_hits(logits, labels, k):
    preds = np.argsort(-logits, axis=1)[:, :k]
    return np.any(preds == labels[:, None], axis=1).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    z = np.load(args.logits)
    l32, l16, ids = z["logits_fp32"], z["logits_fp16"], z["video_ids"]

    label_map = {}
    with open(args.labels) as f:
        for r in csv.DictReader(f):
            label_map[r["video_id"]] = int(r["class_id"])
    labels = np.array([label_map[v] for v in ids])

    rng = np.random.default_rng(args.seed)
    N = len(labels)
    idx = rng.integers(0, N, size=(args.n_boot, N))

    out = {}
    for k in (1, 5):
        h32 = topk_hits(l32, labels, k)
        h16 = topk_hits(l16, labels, k)
        a32 = h32[idx].mean(axis=1) * 100
        a16 = h16[idx].mean(axis=1) * 100
        d = (h16[idx] - h32[idx]).mean(axis=1) * 100
        out[f"top{k}_fp32"] = {"mean": float(a32.mean()),
                                "ci": np.percentile(a32, [2.5, 97.5]).tolist()}
        out[f"top{k}_fp16"] = {"mean": float(a16.mean()),
                                "ci": np.percentile(a16, [2.5, 97.5]).tolist()}
        out[f"top{k}_delta_pp"] = {"mean": float(d.mean()),
                                    "ci": np.percentile(d, [2.5, 97.5]).tolist()}

    json.dump(out, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()