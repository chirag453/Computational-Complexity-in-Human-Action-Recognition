"""
Pareto frontier analysis for accuracy-arithmetic trade-offs.

Implements the non-dominance test described in Section 8.5 and the
scale-independent local slope eta_{i->j} (Eq. 52).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def dominates(a_acc: float, a_cost: float,
              b_acc: float, b_cost: float) -> bool:
    """Return True if model a dominates model b.

    a dominates b if a_accuracy >= b_accuracy and a_cost <= b_cost,
    with at least one strict inequality.
    """
    return (a_acc >= b_acc) and (a_cost <= b_cost) and (
        (a_acc > b_acc) or (a_cost < b_cost)
    )


def pareto_frontier(accuracies: Sequence[float],
                    costs: Sequence[float]) -> List[int]:
    """Return indices of non-dominated models (max accuracy, min cost)."""
    n = len(accuracies)
    if n != len(costs):
        raise ValueError("accuracies and costs must have equal length")
    frontier: List[int] = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if dominates(accuracies[j], costs[j],
                         accuracies[i], costs[i]):
                dominated = True
                break
        if not dominated:
            frontier.append(i)
    return frontier


def local_slope(acc_i: float, cost_i: float,
                acc_j: float, cost_j: float) -> float:
    """Scale-independent local slope eta_{i->j} (Eq. 52).

    eta = (A_j - A_i) / (log(C_j) - log(C_i))
    """
    if cost_i <= 0 or cost_j <= 0 or cost_i == cost_j:
        return float("nan")
    return (acc_j - acc_i) / (np.log(cost_j) - np.log(cost_i))


def sort_frontier(accuracies: Sequence[float],
                  costs: Sequence[float],
                  frontier: Sequence[int]) -> List[Tuple[int, float, float]]:
    """Sort the frontier by increasing cost."""
    return sorted([(i, accuracies[i], costs[i]) for i in frontier],
                  key=lambda t: t[2])