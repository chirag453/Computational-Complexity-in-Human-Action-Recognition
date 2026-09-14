# Benchmark Protocol

## System Boundary

The measurement boundary includes the RTX A6000 board and synchronized CUDA
model-forward operations with the input already resident on the GPU.

**Excluded:** CPU and system-RAM power, storage, network interfaces, display
output, video decoding, preprocessing, host-device transfer, postprocessing,
framework initialization, model loading, the operating system, and background
processes.

## Input Protocol

- Batch size: 1
- Frames: 16
- Resolution: 112 × 112
- Channels: 3
- Input type: synthetic random tensor (seed 42)
- Layout: (B, C, T, H, W)

## Timing Protocol

1. Move model to device and cast to target precision.
2. Run 30 excluded warm-up iterations.
3. Synchronize.
4. Run 100 measured iterations with `torch.cuda.synchronize()` around each.
5. Reset peak memory stats before each measured iteration.
6. Record latency, peak allocated memory, peak reserved memory, output hash.

## Power Protocol

- NVML via `pynvml` at nominal 25 Hz.
- Idle baseline: 10 s with model resident in GPU memory, no forward pass.
- Active window: all 100 synchronized forward passes (~0.75–1.90 s).
- Mean power over the repeated-execution window is used.
- The telemetry does not resolve the waveform of an individual 7–19 ms pass.

## Energy and EDP

Estimated GPU-board energy per forward pass:

    E_hat = (P_active_mean − P_idle_mean) × L_mean

Energy-Delay Product:

    EDP_hat = E_hat × L_mean

## Uncertainty

- Newey-West HAC variance for serially correlated NVML samples (Eq. 48).
- Delta-method propagation for energy and EDP (Eqs. 50–51).
- Session-level 95% interval: mean ± t_{0.975,m−1} · s / √m.
- Energy and EDP are reported as point estimates because independent
  session-level power repetitions were unavailable.