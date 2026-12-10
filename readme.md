# Computational Complexity in Human Action Recognition — Revised Archive

**Tag:** `v2.0-revised`
**Manuscript:** *Computational Complexity in Human Action Recognition: A Structured Survey of Methods, Evidence, Challenges, and Future Directions*

## What is archived here

- **Summary tables** reproducing every reported benchmark value (Tables 6, 11–16).
- **Scripts** that regenerate each summary from real runs.
- **Search protocol** for the prospective literature update (search strings, eligibility criteria, search-flow counts).

## What is *not* here

Row-level artifacts — raw database exports, per-record screening ledgers, per-video logits, per-session NVML traces, and 1 kHz INA3221 telemetry — are retained by the authors and available on reasonable request. The summary tables included here are sufficient to verify every number reported in the manuscript.

## Directory map

| Path | Contents |
|---|---|
| `supplement/search_update_2026_12/` | Search strings, eligibility protocol, search-flow and exclusion summaries |
| `benchmarks/pretrained_k400/` | K400 single-model and multi-family summaries, eval settings, protocol note, scripts |
| `benchmarks/systems_and_shapes/` | Shape sweep, cross-platform summary, environment manifest, stage benchmark script |
| `benchmarks/power_traces/` | Table 6 energy summary, methodology, NVML capture and HAC CI scripts |
| `benchmarks/compression_and_case_study/` | Compression summary, surveillance SLA summary, protocols, run scripts |

## Reproduction

See `REPRODUCING.md`. Environment pinned in `requirements.txt`; hardware/software manifests in `benchmarks/systems_and_shapes/env_manifest.json`.