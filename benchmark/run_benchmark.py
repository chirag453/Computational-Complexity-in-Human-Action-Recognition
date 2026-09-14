"""
Controlled GPU model-forward microbenchmark for HAR backbones.

Reproduces the protocol described in Section 9.2 of the survey:
  - NVIDIA RTX A6000 (or any CUDA device)
  - batch 1, 16 frames, 112x112 RGB synthetic input (seed 42)
  - 30 warm-up + 100 measured synchronized forward passes
  - FP32 and native FP16
  - NVML power sampling at nominal 25 Hz
  - GPU-board-only system boundary; input resident on GPU

Usage
-----
    python benchmark/run_benchmark.py --config benchmark/config.yaml
    python benchmark/run_benchmark.py --config benchmark/config.yaml --session 1
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml

# Allow running as a script from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_factory import build_model, make_input, to_precision  # noqa: E402
from power_sampler import NVMLPowerSampler, gpu_status_string  # noqa: E402
from timing_utils import time_model_forward  # noqa: E402

logger = logging.getLogger("har_benchmark")


# --------------------------------------------------------------------------- #
# Environment capture
# --------------------------------------------------------------------------- #
def capture_environment() -> Dict[str, str]:
    env = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", "n/a"),
        "cudnn_version": str(torch.backends.cudnn.version()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    try:
        import torchvision
        env["torchvision"] = torchvision.__version__
    except Exception:
        env["torchvision"] = "n/a"
    try:
        import timm
        env["timm"] = timm.__version__
    except Exception:
        env["timm"] = "n/a"
    try:
        import pytorchvideo
        env["pytorchvideo"] = getattr(pytorchvideo, "__version__", "n/a")
    except Exception:
        env["pytorchvideo"] = "n/a"
    try:
        import pynvml
        env["pynvml"] = getattr(pynvml, "__version__", "n/a")
    except Exception:
        env["pynvml"] = "n/a"
    return env


# --------------------------------------------------------------------------- #
# CSV writers
# --------------------------------------------------------------------------- #
def write_raw_timings(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["session", "model", "precision", "iteration",
                  "latency_ms", "peak_allocated_gb", "peak_reserved_gb",
                  "output_hash"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_raw_power(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["session", "model", "precision", "region",
                  "timestamp_s", "power_w"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_idle_baselines(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["session", "model", "precision", "idle_mean_w",
                  "idle_std_w", "idle_n_samples", "idle_duration_s"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_summary(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# Main benchmark loop
# --------------------------------------------------------------------------- #
def run_session(cfg: dict, session: int) -> None:
    results_dir = Path(cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(cfg["benchmark"]["device"]
                          if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Save environment capture
    env = capture_environment()
    env_path = results_dir / f"environment_session{session}.csv"
    with env_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "value"])
        for k, v in env.items():
            w.writerow([k, v])
    logger.info("Wrote %s", env_path)

    # Save GPU status
    gpu_log = results_dir / cfg["output"]["gpu_status_file"]
    with gpu_log.open("a") as f:
        f.write(f"[session {session}] {datetime.utcnow().isoformat()}Z "
                f"{gpu_status_string(0)}\n")

    power_sampler = None
    if cfg["power"]["enabled"]:
        try:
            power_sampler = NVMLPowerSampler(
                device_index=0,
                sampling_hz=cfg["power"]["sampling_hz"],
            )
        except Exception as exc:
            logger.warning("NVML power sampling disabled: %s", exc)
            power_sampler = None

    all_timing_rows: List[dict] = []
    all_power_rows: List[dict] = []
    idle_rows: List[dict] = []
    summary_rows: List[dict] = []

    for model_cfg in cfg["models"]:
        name = model_cfg["name"]
        for precision in cfg["benchmark"]["precisions"]:
            logger.info("=" * 70)
            logger.info("Session %d | %s | %s", session, name, precision)
            logger.info("=" * 70)

            # Build fresh model each run to avoid state carry-over.
            model = build_model(model_cfg["package"], model_cfg["identifier"])
            model = to_precision(model, precision, device)

            x = make_input(
                batch_size=cfg["benchmark"]["batch_size"],
                channels=cfg["benchmark"]["channels"],
                num_frames=cfg["benchmark"]["num_frames"],
                resolution=cfg["benchmark"]["resolution"],
                precision=precision,
                device=device,
                seed=cfg["benchmark"]["seed"],
            )

            # Idle baseline (model resident, no forward pass)
            idle_mean = float("nan")
            idle_std = float("nan")
            idle_n = 0
            if power_sampler is not None:
                idle_trace = power_sampler.measure_idle(
                    duration_s=cfg["power"]["idle_duration_s"])
                idle_mean = idle_trace.mean_power()
                idle_std = (float(np.std(idle_trace.power_w, ddof=1))
                            if len(idle_trace) > 1 else 0.0)
                idle_n = len(idle_trace)
                idle_rows.append({
                    "session": session, "model": name, "precision": precision,
                    "idle_mean_w": idle_mean, "idle_std_w": idle_std,
                    "idle_n_samples": idle_n,
                    "idle_duration_s": cfg["power"]["idle_duration_s"],
                })
                for ts, pw in zip(idle_trace.timestamps_s, idle_trace.power_w):
                    all_power_rows.append({
                        "session": session, "model": name,
                        "precision": precision, "region": "idle",
                        "timestamp_s": ts, "power_w": pw,
                    })

            # Start active power trace immediately before warm-up.
            if power_sampler is not None:
                power_sampler.start()

            t_start = time.perf_counter()
            timing = time_model_forward(
                model=model, x=x, precision=precision,
                warmup=cfg["benchmark"]["warmup_iterations"],
                measured=cfg["benchmark"]["measured_iterations"],
                synchronize=cfg["timing"]["synchronize"],
                reset_peak_memory_each_run=cfg["timing"]["reset_peak_memory_each_run"],
            )
            t_end = time.perf_counter()

            if power_sampler is not None:
                active_trace = power_sampler.stop()
                for ts, pw in zip(active_trace.timestamps_s,
                                  active_trace.power_w):
                    all_power_rows.append({
                        "session": session, "model": name,
                        "precision": precision, "region": "active",
                        "timestamp_s": ts, "power_w": pw,
                    })

            # Per-iteration timing rows
            for i, (lat, pa, pr, oh) in enumerate(zip(
                    timing.latencies_ms,
                    timing.peak_allocated_gb,
                    timing.peak_reserved_gb,
                    timing.output_hashes)):
                all_timing_rows.append({
                    "session": session, "model": name,
                    "precision": precision, "iteration": i,
                    "latency_ms": lat,
                    "peak_allocated_gb": pa,
                    "peak_reserved_gb": pr,
                    "output_hash": oh,
                })

            s = timing.summary()
            s["session"] = session
            s["active_duration_s"] = t_end - t_start
            if power_sampler is not None:
                s["idle_mean_w"] = idle_mean
                s["active_mean_w"] = active_trace.mean_power()
                s["active_n_samples"] = len(active_trace)
                s["delta_power_w"] = s["active_mean_w"] - idle_mean
                s["estimated_energy_j"] = (s["delta_power_w"]
                                           * s["mean_ms"] / 1000.0)
                s["estimated_edp_j_s"] = (s["estimated_energy_j"]
                                          * s["mean_ms"] / 1000.0)
            summary_rows.append(s)
            logger.info("Summary: %s", s)

            # Free GPU memory between runs
            del model, x
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Write outputs (append session-wise, or overwrite if session == 1)
    write_raw_timings(
        results_dir / cfg["output"]["raw_timings_pattern"].format(
            precision="all"),
        all_timing_rows)
    write_raw_power(
        results_dir / cfg["output"]["raw_power_pattern"].format(
            precision="all"),
        all_power_rows)
    write_idle_baselines(results_dir / cfg["output"]["idle_baselines_file"],
                         idle_rows)
    write_summary(results_dir / f"session{session}_summary.csv",
                  summary_rows)

    if power_sampler is not None:
        power_sampler.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HAR model-forward microbenchmark")
    parser.add_argument("--config", type=str,
                        default="benchmark/config.yaml",
                        help="Path to YAML configuration file.")
    parser.add_argument("--session", type=int, default=1,
                        help="Session index (for repeated runs).")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable debug logging.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    run_session(cfg, session=args.session)


if __name__ == "__main__":
    main()