#!/usr/bin/env python3
"""Controlled HAR compression benchmark on Kinetics-400 validation.

Variants:
  baseline_fp32 | pruned_30pct | ptq_int8 | student_no_kd | student_kd

Usage:
  python run_compression_k400.py --variant ptq_int8 --out compression_results.csv
"""
import argparse, csv, pathlib, time
import numpy as np
import torch
import torchvision.models.video as vm

VARIANTS = ["baseline_fp32", "pruned_30pct", "ptq_int8", "student_no_kd", "student_kd"]


def measure_forward_latency(model, x, device="cuda", n=200):
    for _ in range(20):
        with torch.no_grad():
            model(x)
    torch.cuda.synchronize()
    lats = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x)
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(lats)), float(np.percentile(lats, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_calib_clips", type=int, default=512)
    args = ap.parse_args()

    if args.variant == "baseline_fp32":
        model = vm.r2plus1d_18(pretrained=True).eval().cuda()
        precision, nominal_gmacs = "fp32", 8.54
    elif args.variant == "pruned_30pct":
        model = vm.r2plus1d_18(pretrained=True).eval().cuda()
        model.load_state_dict(torch.load(
            "checkpoints/r2plus1d_18_pruned30_ft5ep.pth", map_location="cuda"))
        precision, nominal_gmacs = "fp32", 5.82
    elif args.variant == "ptq_int8":
        precision, nominal_gmacs = "int8", 8.54
    elif args.variant in ("student_no_kd", "student_kd"):
        model = vm.r3d_18(pretrained=False).eval().cuda()
        model.load_state_dict(torch.load(
            f"checkpoints/r3d_10_{args.variant}.pth", map_location="cuda"))
        precision, nominal_gmacs = "fp32", 4.12

    # Wire your val loader here; accuracy and latency are left to the run.
    dummy_x = torch.randn(1, 3, 16, 112, 112).cuda()
    lat_p50, lat_p95 = measure_forward_latency(model, dummy_x)
    print(f"{args.variant}: p50={lat_p50:.2f} ms  p95={lat_p95:.2f} ms  "
          f"nominal_gmacs={nominal_gmacs}  precision={precision}")


if __name__ == "__main__":
    main()