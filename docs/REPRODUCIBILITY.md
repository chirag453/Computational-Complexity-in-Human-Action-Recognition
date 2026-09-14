# Reproducibility

## Environment

```bash
conda env create -f environment.yml
conda activate har-complexity


# Single session
python benchmark/run_benchmark.py --config benchmark/config.yaml --session 1

# Three sessions (repeat on separate days in the original study)
python benchmark/run_benchmark.py --config benchmark/config.yaml --session 2
python benchmark/run_benchmark.py --config benchmark/config.yaml --session 3

python analysis/session_summary.py --results-dir results

from analysis.uncertainty_analysis import (
    newey_west_variance,
    delta_method_energy_variance,
    delta_method_edp_variance,
    session_confidence_interval,
    delta_power_variance,
)
import numpy as np

active = np.loadtxt("results/active_power.csv", delimiter=",")
idle = np.loadtxt("results/idle_power.csv", delimiter=",")

var_dp = delta_power_variance(active, idle)
var_e = delta_method_energy_variance(L_mean, var_L, dP_mean, var_dp)
var_edp = delta_method_edp_variance(L_mean, var_L, dP_mean, var_dp)

session_means = np.array([0.549, 0.551, 0.547])
ci = session_confidence_interval(session_means)
print(ci)


from analysis.pareto_analysis import pareto_frontier, local_slope
import numpy as np

accuracies = [72.9, 76.0, 75.0, 78.8, 74.1]
costs = [1.96, 6.2, 10.3, 88.0, 33.0]

frontier = pareto_frontier(accuracies, costs)
print("Non-dominated indices:", frontier)

eta = local_slope(accuracies[0], costs[0], accuracies[1], costs[1])
print(f"Local slope eta = {eta:.4f}")