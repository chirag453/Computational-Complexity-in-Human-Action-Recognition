python benchmarks/compression_and_case_study/run_compression_k400.py \
    --variant ptq_int8 --out /tmp/compression_ptq_int8.csv

python benchmarks/compression_and_case_study/ucf_crime_multistream_eval.py \
    --model r3d_18 --precision int8 --streams 1,2,3,4,5,6 \
    --videos /path/to/ucf_crime_val_videos.csv \
    --out /tmp/surveillance_r3d_int8.csv