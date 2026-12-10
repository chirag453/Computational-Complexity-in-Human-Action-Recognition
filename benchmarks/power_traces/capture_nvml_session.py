#!/usr/bin/env python3
"""Capture one NVML power session (10 s idle + 500 synchronized passes at 25 Hz).

Run 5 times per configuration with 5-min thermal stabilization between sessions.
"""
import argparse, csv, time, threading
import numpy as np
import torch
import torchvision.models.video as vm
from decord import VideoReader
from pynvml import (nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetPowerUsage,
                    nvmlDeviceGetTemperature, nvmlDeviceGetClockInfo,
                    nvmlDeviceGetMemoryInfo, NVML_TEMPERATURE_GPU, NVML_CLOCK_SM)

SAMPLE_HZ = 25
N_PASSES = 500
IDLE_S = 10
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1)


def sampler(handle, stop_evt, samples):
    period = 1.0 / SAMPLE_HZ
    t0 = time.perf_counter()
    while not stop_evt.is_set():
        try:
            p = nvmlDeviceGetPowerUsage(handle) / 1000.0
            tmp = nvmlDeviceGetTemperature(handle, NVML_TEMPERATURE_GPU)
            sm = nvmlDeviceGetClockInfo(handle, NVML_CLOCK_SM)
            mem = nvmlDeviceGetMemoryInfo(handle).used / (1024 ** 3)
            samples.append((time.perf_counter() - t0, p, tmp, sm, mem))
        except Exception:
            pass
        time.sleep(period)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", required=True, choices=["fp32", "fp16"])
    ap.add_argument("--session_id", required=True, type=int)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    nvmlInit()
    handle = nvmlDeviceGetHandleByIndex(0)
    m = getattr(vm, args.model)(pretrained=True).eval().cuda()
    if args.precision == "fp16":
        m = m.half()

    vr = VideoReader(args.video)
    n = len(vr)
    frames = vr.get_batch(np.linspace(0, n - 1, 16).astype(int)).asnumpy()
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    x = torch.nn.functional.interpolate(x, size=(112, 112),
                                        mode="bilinear", align_corners=False)
    x = (x - MEAN) / STD
    x = x.unsqueeze(0).cuda()
    if args.precision == "fp16":
        x = x.half()

    samples, stop = [], threading.Event()
    th = threading.Thread(target=sampler, args=(handle, stop, samples), daemon=True)
    th.start()

    time.sleep(IDLE_S)
    idle_end = len(samples)

    lats = []
    for _ in range(N_PASSES):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = m(x)
        torch.cuda.synchronize()
        lats.append(time.perf_counter() - t0)

    stop.set()
    th.join()

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "power_w", "temp_c", "sm_clock_mhz", "vram_used_gb", "phase"])
        for i, (t, p, tmp, sm, mem) in enumerate(samples):
            phase = "idle" if i < idle_end else "active"
            w.writerow([f"{t:.4f}", f"{p:.3f}", tmp, sm, f"{mem:.3f}", phase])

    mean_idle = float(np.mean([s[1] for s in samples[:idle_end]]))
    mean_act = float(np.mean([s[1] for s in samples[idle_end:]]))
    mean_lat = float(np.mean(lats))
    e_pass = (mean_act - mean_idle) * mean_lat
    print(f"session {args.session_id} {args.model} {args.precision}: "
          f"idle={mean_idle:.2f}W active={mean_act:.2f}W dP={mean_act - mean_idle:.2f}W "
          f"mean_lat={mean_lat * 1e3:.2f}ms E_pass={e_pass:.4f}J")


if __name__ == "__main__":
    main()