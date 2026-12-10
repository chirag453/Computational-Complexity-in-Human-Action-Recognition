#!/usr/bin/env python3
"""Kinetics-400 validation evaluation for pretrained RGB checkpoints.
Produces per-video FP32 and FP16 logits for paired bootstrap analysis.

Usage:
  python run_k400_eval.py --manifest k400_val_manifest.csv \
    --model r3d_18 --out logits_r3d_18.npz
"""
import argparse
import numpy as np
import torch
import torchvision.models.video as video_models
from decord import VideoReader

CKPT_HASHES = {
    "r3d_18": "b9243449",
    "mc3_18": "a5128a1d",
    "r2plus1d_18": "970147f9",
}
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1)


def load_model(name, device):
    m = getattr(video_models, name)(pretrained=True)
    return m.eval().to(device)


def read_clip(path, T=16, size=112):
    vr = VideoReader(str(path), num_threads=1)
    n = len(vr)
    idx = np.linspace(0, n - 1, T).astype(int)
    frames = vr.get_batch(idx).asnumpy()
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    x = torch.nn.functional.interpolate(x, size=(size, size),
                                        mode="bilinear", align_corners=False)
    x = (x - MEAN) / STD
    return x.unsqueeze(0)


@torch.no_grad()
def eval_split(rows, model, device, precision):
    logits, video_ids = [], []
    if precision == "fp16":
        model = model.half()
    else:
        model = model.float()
    for row in rows:
        vid, path = row["video_id"], row["path"]
        try:
            x = read_clip(path).to(device)
        except Exception as e:
            print(f"[skip] {vid}: {e}")
            continue
        if precision == "fp16":
            x = x.half()
        y = model(x).float().cpu().numpy()
        logits.append(y[0])
        video_ids.append(vid)
    return np.stack(logits), np.array(video_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True, choices=list(CKPT_HASHES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import csv
    with open(args.manifest) as f:
        rows = list(csv.DictReader(f))
    print(f"[info] {len(rows)} rows; {args.model}; ckpt {CKPT_HASHES[args.model]}")

    model = load_model(args.model, args.device)
    l32, ids = eval_split(rows, model, args.device, "fp32")
    l16, _ = eval_split(rows, model, args.device, "fp16")

    np.savez_compressed(args.out,
                        logits_fp32=l32,
                        logits_fp16=l16,
                        video_ids=ids,
                        model=args.model,
                        ckpt_hash=CKPT_HASHES[args.model])
    print(f"[ok] wrote {args.out} ({len(ids)} videos)")


if __name__ == "__main__":
    main()