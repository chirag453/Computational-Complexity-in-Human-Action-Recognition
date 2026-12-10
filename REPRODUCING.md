# Reproducing the Reported Results

All commands assume repository root as CWD and a CUDA-capable workstation.

## 1. Literature audit (Partition 2)
Search strings and eligibility criteria are frozen in
`supplement/search_update_2026_12/search_strings.md` and `eligibility_protocol.md`.
Run the five database queries, export records, then apply the
dedup → title/abstract → full-text cascade. Search-flow counts are in
`supplement/search_update_2026_12/search_flow_summary.csv`.

## 2. Pretrained Kinetics-400 evaluation
```bash
python benchmarks/pretrained_k400/run_k400_eval.py \
    --manifest /path/to/k400_val_manifest.csv \
    --model r3d_18 \
    --out benchmarks/pretrained_k400/logits_r3d_18.npz

python benchmarks/pretrained_k400/paired_bootstrap.py \
    --logits benchmarks/pretrained_k400/logits_r3d_18.npz \
    --labels /path/to/k400_val_manifest.csv \
    --n_boot 10000 --seed 2026