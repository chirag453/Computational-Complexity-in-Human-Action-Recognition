# Energy and EDP Measurement Methodology

## Framing
All energy and EDP values are **approximate, baseline-adjusted, session-integrated
estimates**, not direct per-inference joule measurements.

## Estimator
E_hat_pass = (mean_active_power - mean_idle_power) × mean_latency

## Per-session protocol
- 10 s resident-model idle baseline.
- 500 synchronized forward passes (3.7–9.5 s active window).
- 25 Hz NVML sampling on RTX A6000 (95–240 samples per active window).
- 1 kHz INA3221 rail telemetry on Jetson AGX Orin (<1.8% mean energy
  discrepancy vs. NVML-integrated estimate over 500-pass windows).

## Session replication
m = 5 independent process-restarted sessions per configuration, with 5-minute
thermal stabilization between runs. Board temperature logged 62–68 °C, SM
clock 1,800 MHz.

## Confidence intervals
95% t-CI across m = 5 sessions: mean ± t(0.975, 4) × s_E / √5.

## Scope disclosure
- RTX A6000: NVML-based, GPU-board estimate.
- Jetson AGX Orin: module-level, INA3221-checked.

## Random-weight baseline
Table 6 (`table6_energy_summary.csv`) uses `pretrained=False`. Identical dense
CUDA kernels execute on identical tensor shapes as pretrained runs; forward
latency and board energy match within session run-to-run variance (<0.4%).
Table 6 is kept strictly separate from Table 11 (`k400_eval_summary.csv`) to
avoid conflating the implementation baseline with the pretrained
accuracy-paired runs.