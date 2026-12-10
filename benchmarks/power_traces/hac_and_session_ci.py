#!/usr/bin/env python3
"""Session-level t-CI and Newey-West HAC for energy and EDP.

Usage:
  python hac_and_session_ci.py --sessions s1.csv,s2.csv,s3.csv,s4.csv,s5.csv \
    --model r3d_18 --precision fp32 --mean_latency_s 0.01234
"""
import argparse, csv, json, math, sys
import numpy as np
from scipy import stats


def load_session(path):
    idle, active = [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            p = float(r["power_w"])
            (idle if r["phase"] == "idle" else active).append(p)
    return float(np.mean(idle)), float(np.mean(active)), np.array(active)


def session_energy(path, mean_lat_s):
    mean_idle, mean_act, trace = load_session(path)
    dP = mean_act - mean_idle
    E = dP * mean_lat_s
    return dP, E, E * mean_lat_s, trace


def t_ci(values, alpha=0.05):
    n = len(values)
    m = float(np.mean(values))
    s = float(np.std(values, ddof=1))
    t = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
    h = t * s / math.sqrt(n)
    return m, (m - h, m + h), t, s


def hac_var(active_traces, lags=10):
    x = np.concatenate(active_traces)
    n = len(x)
    u = x - x.mean()
    var = (u * u).mean()
    for k in range(1, lags + 1):
        gk = (u[:-k] * u[k:]).mean()
        var += 2 * (1 - k / (lags + 1)) * gk
    return float(var / n), lags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", required=True, choices=["fp32", "fp16"])
    ap.add_argument("--mean_latency_s", required=True, type=float)
    args = ap.parse_args()

    paths = [p.strip() for p in args.sessions.split(",") if p.strip()]
    if len(paths) != 5:
        sys.exit(f"expected 5 sessions, got {len(paths)}")

    dPs, Es, EDPs, traces = [], [], [], []
    for p in paths:
        dP, E, EDP, tr = session_energy(p, args.mean_latency_s)
        dPs.append(dP)
        Es.append(E)
        EDPs.append(EDP)
        traces.append(tr)

    Em, Eci, tcrit, Esd = t_ci(Es)
    EDm, EDci, _, _ = t_ci(EDPs)
    hv, hlag = hac_var(traces)

    json.dump({
        "model": args.model,
        "precision": args.precision,
        "n_sessions": 5,
        "mean_latency_s": args.mean_latency_s,
        "mean_dP_w": float(np.mean(dPs)),
        "E_pass_mean_j": Em,
        "E_pass_t_ci": [Eci[0], Eci[1]],
        "E_pass_session_std_j": Esd,
        "EDP_mean_js": EDm,
        "EDP_t_ci": [EDci[0], EDci[1]],
        "t_crit_4df": tcrit,
        "hac_var": hv,
        "hac_lag": hlag,
    }, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()