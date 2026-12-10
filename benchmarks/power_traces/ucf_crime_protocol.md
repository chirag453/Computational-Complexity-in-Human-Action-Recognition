# UCF-Crime Multi-Stream Deployment Case Study

- **Dataset.** UCF-Crime anomaly/action validation subset, N = 290 untrimmed 1080p H.264 videos, 30 fps, binary abnormal-event detection with 13 anomaly classes.
- **Hardware.** NVIDIA Jetson AGX Orin, 30 W mode.
- **SLA.** ≤ 100 ms per-stream alarm latency at p95, ≥ 4 concurrent streams.
- **Fine-tuning.** Both models initialized from official Kinetics-400 checkpoints, fine-tuned on the UCF-Crime official training split (1,610 videos) with binary abnormal-event + 13-class supervision, 10 epochs, AdamW, lr = 1e-4.
- **INT8 calibration.** R3D-18 post-training calibration with 512 clips in TensorRT 8.5.2.

## Finding
R3D-18 INT8 meets SLA at 6 streams (94.6 ms p95, 180 fps aggregate).
MoViNet-A2 FP16 misses SLA at 4 streams (112.4 ms p95); maximum 3 streams.