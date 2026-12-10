# RTX A6000
python benchmarks/systems_and_shapes/benchmark_forward_and_e2e.py \
    --model r3d_18 --video /path/to/clip.mp4 \
    --device cuda --n_iters 500 --out stage_r3d_a6000.csv

# Jetson AGX Orin (30 W mode, TensorRT 8.5.2)
python benchmarks/systems_and_shapes/benchmark_forward_and_e2e.py \
    --model r3d_18 --video /path/to/clip.mp4 \
    --device cuda --precision fp16 --n_iters 500 --out stage_r3d_orin.csv