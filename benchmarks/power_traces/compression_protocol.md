# Compression Benchmark Protocol

- **Dataset.** Kinetics-400 validation, N = 19,785 playable videos, 1-clip, 16f × 112².
- **Baseline.** Pretrained R(2+1)D-18 (KINETICS400_V1, hash 970147f9), FP32.
- **Pruning.** Structured L1-norm channel pruning at 30% filter sparsity, followed by 5-epoch fine-tuning (4.2 GPU-hrs).
- **PTQ INT8.** Post-training static quantization via TensorRT 8.5.2, calibrated on 512 held-out training clips (6.5 min). Two layers fall back to FP16. Nominal graph operation count remains 8.54 GMACs/clip; weights and activations execute on INT8 integer tensor cores.
- **KD student.** R3D-10 constructed from R3D-18, trained (a) from scratch without distillation and (b) with logit + feature distillation from an R(2+1)D-18 teacher, over 30 epochs each.

## Key finding
PTQ INT8 yields the lowest latency (5.92 ms) and estimated energy (0.462 J/clip)
at -0.57 pp Top-1. Structured pruning loses -1.84 pp. KD recovers +2.57 pp over
an equal-budget non-distilled student (53.42% vs 50.85%) at +29% training compute.