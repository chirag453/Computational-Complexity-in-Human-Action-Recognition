#!/usr/bin/env python3
"""Five-stage end-to-end benchmark: Decode → Transform → Transfer → Forward → Postprocess.

Usage:
  python benchmark_forward_and_e2e.py --model r3d_18 --video clip.mp4 \
    --device cuda --n_iters 500 --out stage_r3d.csv
"""
import argparse, csv, statistics, time
import numpy as np
import torch
import torchvision.models.video as vm
from decord import VideoReader

MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1)


def stage_decode(path, T=16):
    t0 = time.perf_counter()
    vr = VideoReader(path, num_threads=1)
    n = len(vr)
    frames = vr.get_batch(np.linspace(0, n - 1, T).astype(int)).asnumpy()
    return time.perf_counter() - t0, frames


def stage_transform(frames, size=112):
    t0 = time.perf_counter()
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    x = torch.nn.functional.interpolate(x, size=(size, size),
                                        mode="bilinear", align_corners=False)
    x = (x - MEAN) / STD
    return time.perf_counter() - t0, x.unsqueeze(0)


def stage_transfer(x, device):
    t0 = time.perf_counter()
    xd = x.to(device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter() - t0, xd


def stage_forward(model, x, device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        y = model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter() - t0, y


def stage_postprocess(y):
    t0 = time.perf_counter()
    _ = torch.softmax(y, dim=1).argmax(dim=1)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default="fp16", choices=["fp32", "fp16"])
    ap.add_argument("--n_warmup", type=int, default=20)
    ap.add_argument("--n_iters", type=int, default=500)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = getattr(vm, args.model)(pretrained=True).eval().to(args.device)
    if args.precision == "fp16":
        m = m.half()

    rows = []
    for it in range(args.n_warmup + args.n_iters):
        t_dec, frames = stage_decode(args.video)
        t_tr, x = stage_transform(frames)
        t_xf, xd = stage_transfer(x, args.device)
        if args.precision == "fp16":
            xd = xd.half()
        t_fw, y = stage_forward(m, xd, args.device)
        t_pp = stage_postprocess(y)
        if it >= args.n_warmup:
            rows.append(dict(
                iter=it - args.n_warmup,
                decode_ms=t_dec * 1e3,
                transform_ms=t_tr * 1e3,
                transfer_ms=t_xf * 1e3,
                forward_ms=t_fw * 1e3,
                postproc_ms=t_pp * 1e3,
                wall_ms=(t_dec + t_tr + t_xf + t_fw + t_pp) * 1e3,
            ))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    for k in ("decode_ms", "transform_ms", "transfer_ms",
              "forward_ms", "postproc_ms", "wall_ms"):
        vals = [r[k] for r in rows]
        print(f"{k:14s} p50={statistics.median(vals):7.2f}  "
              f"p95={np.percentile(vals, 95):7.2f}  n={len(vals)}")


if __name__ == "__main__":
    main()