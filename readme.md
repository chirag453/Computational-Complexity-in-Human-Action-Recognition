# HAR-Complexity-Survey-Supplement

Supplementary material for the survey **"Computational Complexity in Human Action Recognition: A Structured Survey of Methods, Evidence, Challenges, and Future Directions."**

## Contents

- `benchmark/` — Controlled GPU model-forward microbenchmark with NVML power sampling
- `analysis/` — HAC uncertainty estimation, Pareto analysis, session summaries
- `data/` — Machine-readable evidence matrix, search strings, extraction schema, reporting checklist
- `results/` — Raw per-iteration timings, power traces, idle baselines, session summaries
- `docs/` — Protocol, evidence grading, reproducibility notes

## Quick Start

```bash
git clone https://github.com/chiragpate/HAR-Complexity-Survey-Supplement.git
cd HAR-Complexity-Survey-Supplement
conda env create -f environment.yml
conda activate har-complexity
python benchmark/run_benchmark.py --config benchmark/config.yaml