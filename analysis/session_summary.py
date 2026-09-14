"""
Aggregate per-session summary CSVs into the consolidated benchmark and
energy/EDP result tables reported in the survey (Tables 8-10).
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


def load_sessions(results_dir: str) -> pd.DataFrame:
    pattern = os.path.join(results_dir, "session*_summary.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No session summaries found under {pattern}")
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    return df


def consolidated_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """Table 8-style consolidation: latency and memory per model/precision."""
    group_cols = ["model", "precision"]
    agg = df.groupby(group_cols).agg(
        peak_alloc_gb=("mean_peak_alloc_gb", "mean"),
        peak_reserv_gb=("mean_peak_reserv_gb", "mean"),
        mean_ms=("mean_ms", "mean"),
        median_ms=("median_ms", "mean"),
        p95_ms=("p95_ms", "mean"),
        std_ms=("std_ms", "mean"),
        n_sessions=("session", "nunique"),
    ).reset_index()
    return agg.sort_values(["model", "precision"])


def consolidated_energy(df: pd.DataFrame) -> pd.DataFrame:
    """Table 9-style consolidation: idle/active power, energy, EDP."""
    if "idle_mean_w" not in df.columns:
        raise KeyError("Session summaries do not contain power fields")
    group_cols = ["model", "precision"]
    agg = df.groupby(group_cols).agg(
        idle_w=("idle_mean_w", "mean"),
        active_w=("active_mean_w", "mean"),
        delta_p_w=("delta_power_w", "mean"),
        lat_ms=("mean_ms", "mean"),
        energy_j=("estimated_energy_j", "mean"),
        edp_j_s=("estimated_edp_j_s", "mean"),
        n_sessions=("session", "nunique"),
    ).reset_index()
    return agg.sort_values(["model", "precision"])


def inter_session_cov(df: pd.DataFrame) -> pd.DataFrame:
    """Table 10-style: coefficient of variation across session means (FP16)."""
    sub = df[df["precision"] == "fp16"]
    rows = []
    for model, g in sub.groupby("model"):
        means = g["mean_ms"].to_numpy()
        cov = (np.std(means, ddof=1) / np.mean(means) * 100.0
               if means.size > 1 else 0.0)
        row = {"model": model, "cov_pct": cov}
        for i, m in enumerate(sorted(means), start=1):
            row[f"session_{i}_mean_ms"] = m
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consolidate session summaries.")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    df = load_sessions(args.results_dir)

    bench = consolidated_benchmark(df)
    bench.to_csv(out_dir / "benchmark_results.csv", index=False)
    print("Wrote benchmark_results.csv")
    print(bench.to_string(index=False))

    try:
        energy = consolidated_energy(df)
        energy.to_csv(out_dir / "energy_edp_results.csv", index=False)
        print("\nWrote energy_edp_results.csv")
        print(energy.to_string(index=False))
    except KeyError as exc:
        print(f"Skipping energy consolidation: {exc}")

    cov = inter_session_cov(df)
    cov.to_csv(out_dir / "session_summaries.csv", index=False)
    print("\nWrote session_summaries.csv")
    print(cov.to_string(index=False))


if __name__ == "__main__":
    main()