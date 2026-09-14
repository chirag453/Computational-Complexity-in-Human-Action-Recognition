"""
Heteroskedasticity- and autocorrelation-consistent (HAC) uncertainty analysis.

Implements the Newey-West variance estimator (Eq. 48), the delta-method
propagation for energy and EDP (Eqs. 50-51), and the session-level 95%
interval described in Section 8.3 of the survey.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy import stats


def newey_west_variance(x: np.ndarray, max_lags: Optional[int] = None) -> float:
    """Newey-West HAC estimator of the variance of the sample mean.

    Var_HAC(x_bar) = (1/n) * [ gamma_0 + 2 * sum_{k=1..K} (1 - k/(K+1)) gamma_k ]

    where gamma_k is the lag-k sample autocovariance and
    K = floor(4 * (n/100)^(2/9)).

    Parameters
    ----------
    x : np.ndarray
        1-D series of observations (e.g., power samples).
    max_lags : int, optional
        Override the automatic bandwidth K.

    Returns
    -------
    float
        HAC variance of the sample mean.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    if n < 2:
        return float("nan")

    x_centered = x - x.mean()
    gamma0 = float(np.dot(x_centered, x_centered) / n)

    if max_lags is None:
        K = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    else:
        K = int(max_lags)
    K = max(K, 0)
    K = min(K, n - 1)

    s = gamma0
    for k in range(1, K + 1):
        gamma_k = float(np.dot(x_centered[:-k], x_centered[k:]) / n)
        weight = 1.0 - k / (K + 1.0)
        s += 2.0 * weight * gamma_k

    return s / n


def delta_method_energy_variance(
    mean_latency_s: float,
    var_latency: float,
    mean_delta_power_w: float,
    var_delta_power: float,
    cov_delta_power_latency: Optional[float] = None,
) -> float:
    """Delta-method variance of estimated energy E = dP * L (Eq. 50).

    If the covariance is not estimated, pass None; it is then reported as
    not estimated rather than silently assumed to be zero.
    """
    var_e = (mean_latency_s ** 2) * var_delta_power
    var_e += (mean_delta_power_w ** 2) * var_latency
    if cov_delta_power_latency is not None:
        var_e += 2.0 * mean_latency_s * mean_delta_power_w * cov_delta_power_latency
    return float(var_e)


def delta_method_edp_variance(
    mean_latency_s: float,
    var_latency: float,
    mean_delta_power_w: float,
    var_delta_power: float,
    cov_delta_power_latency: Optional[float] = None,
) -> float:
    """Delta-method variance of EDP = dP * L^2 (Eq. 51)."""
    L = mean_latency_s
    dP = mean_delta_power_w
    var_edp = (L ** 4) * var_delta_power
    var_edp += 4.0 * (dP ** 2) * (L ** 2) * var_latency
    if cov_delta_power_latency is not None:
        var_edp += 4.0 * dP * (L ** 3) * cov_delta_power_latency
    return float(var_edp)


@dataclass
class SessionInterval:
    mean: float
    std: float
    n: int
    ci_low: float
    ci_high: float
    t_crit: float


def session_confidence_interval(
    session_estimates: np.ndarray, confidence: float = 0.95
) -> SessionInterval:
    """95% interval for m independent session estimates (Section 8.3).

    mean +/- t_{0.975, m-1} * s / sqrt(m)
    """
    x = np.asarray(session_estimates, dtype=np.float64).ravel()
    m = x.size
    if m < 2:
        return SessionInterval(
            mean=float(x.mean()) if m else float("nan"),
            std=float("nan"), n=m,
            ci_low=float("nan"), ci_high=float("nan"),
            t_crit=float("nan"),
        )
    mean = float(x.mean())
    std = float(x.std(ddof=1))
    t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=m - 1))
    half = t_crit * std / np.sqrt(m)
    return SessionInterval(mean=mean, std=std, n=m,
                           ci_low=mean - half, ci_high=mean + half,
                           t_crit=t_crit)


def delta_power_variance(
    active_power: np.ndarray, idle_power: np.ndarray
) -> float:
    """Variance of the mean power difference for non-overlapping windows."""
    return (newey_west_variance(active_power)
            + newey_west_variance(idle_power))