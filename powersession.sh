for s in 1 2 3 4 5; do
  python benchmarks/power_traces/capture_nvml_session.py \
    --model r3d_18 --precision fp32 --session_id "$s" \
    --video /path/to/clip.mp4 \
    --out /tmp/nvml_s${s}_r3d_18_fp32.csv
  sleep 300   # 5-min thermal stabilization between sessions
done

python benchmarks/power_traces/hac_and_session_ci.py \
    --sessions /tmp/nvml_s1_r3d_18_fp32.csv,/tmp/nvml_s2_r3d_18_fp32.csv,/tmp/nvml_s3_r3d_18_fp32.csv,/tmp/nvml_s4_r3d_18_fp32.csv,/tmp/nvml_s5_r3d_18_fp32.csv \
    --model r3d_18 --precision fp32 --mean_latency_s 0.01234