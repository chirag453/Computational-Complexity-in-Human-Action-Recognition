"""
Timing utilities for the controlled HAR model-forward microbenchmark.

Enforces CUDA synchronization around each measured pass and records peak
allocated and reserved memory through the PyTorch CUDA allocator.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class IterationRecord:
    iteration: int
    latency_ms: float
    peak_allocated_gb: float
    peak_reserved_gb: float
    output_hash: str


@dataclass
class TimingResult:
    precision: str
    model_name: str
    latencies_ms: List[float]
    peak_allocated_gb: List[float]
    peak_reserved_gb: List[float]
    output_hashes: List[str]

    def summary(self) -> dict:
        lat = np.asarray(self.latencies_ms, dtype=np.float64)
        alloc = np.asarray(self.peak_allocated_gb, dtype=np.float64)
        reserv = np.asarray(self.peak_reserved_gb, dtype=np.float64)
        return {
            "model": self.model_name,
            "precision": self.precision,
            "n": int(lat.size),
            "mean_ms": float(np.mean(lat)),
            "median_ms": float(np.median(lat)),
            "p95_ms": float(np.percentile(lat, 95)),
            "std_ms": float(np.std(lat, ddof=1)) if lat.size > 1 else 0.0,
            "min_ms": float(np.min(lat)),
            "max_ms": float(np.max(lat)),
            "mean_peak_alloc_gb": float(np.mean(alloc)),
            "max_peak_alloc_gb": float(np.max(alloc)),
            "mean_peak_reserv_gb": float(np.mean(reserv)),
            "max_peak_reserv_gb": float(np.max(reserv)),
        }


def _tensor_hash(t: torch.Tensor) -> str:
    """Cheap execution check: hash a small slice of the output tensor."""
    flat = t.detach().float().flatten()[:1024].cpu().numpy()
    return f"{float(np.sum(flat)):.6f}"


def time_model_forward(
    model: nn.Module,
    x: torch.Tensor,
    precision: str,
    warmup: int = 30,
    measured: int = 100,
    synchronize: bool = True,
    reset_peak_memory_each_run: bool = True,
) -> TimingResult:
    """Time synchronized model-forward passes.

    Parameters
    ----------
    model : nn.Module
        Model already moved to the target device and cast to `precision`.
    x : torch.Tensor
        Input tensor already resident on the target device.
    precision : str
        "fp32" or "fp16" (used only for labelling).
    warmup : int
        Number of excluded warm-up iterations.
    measured : int
        Number of measured iterations.
    synchronize : bool
        If True, call torch.cuda.synchronize() around each pass.
    reset_peak_memory_each_run : bool
        If True, reset peak memory stats before each measured pass.
    """
    if synchronize and torch.cuda.is_available():
        torch.cuda.synchronize()

    # Warm-up
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
    if synchronize and torch.cuda.is_available():
        torch.cuda.synchronize()
    logger.info("Completed %d warm-up iterations for %s (%s)",
                warmup, type(model).__name__, precision)

    latencies: List[float] = []
    peak_alloc: List[float] = []
    peak_reserv: List[float] = []
    hashes: List[str] = []

    with torch.no_grad():
        for _ in range(measured):
            if reset_peak_memory_each_run and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            if synchronize and torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(x)
            if synchronize and torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)
            if torch.cuda.is_available():
                peak_alloc.append(
                    torch.cuda.max_memory_allocated() / (1024 ** 3))
                peak_reserv.append(
                    torch.cuda.max_memory_reserved() / (1024 ** 3))
            else:  # pragma: no cover
                peak_alloc.append(float("nan"))
                peak_reserv.append(float("nan"))
            hashes.append(_tensor_hash(out if isinstance(out, torch.Tensor)
                                       else out[0]))

    return TimingResult(
        precision=precision,
        model_name=type(model).__name__,
        latencies_ms=latencies,
        peak_allocated_gb=peak_alloc,
        peak_reserved_gb=peak_reserv,
        output_hashes=hashes,
    )