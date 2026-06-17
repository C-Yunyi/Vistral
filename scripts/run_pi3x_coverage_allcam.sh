#!/usr/bin/env bash
# Pi3X coverage scan on cooking_allcam_train.csv — 4 GPU shards in parallel.
# Output: data/training/cooking_allcam_pi3x_coverage.csv  (write_all, then filter separately)
# Estimated time: ~2306 rows / 4 GPUs / ~30s per row ≈ ~5 hours
#
# Usage:  bash scripts/run_pi3x_coverage_allcam.sh
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

CONDA_PY=/mnt/vita/scratch/vita-students/users/yunyi/conda/envs/warp-as-history/bin/python
INPUT=data/training/cooking_allcam_train.csv
OUTPUT=data/training/cooking_allcam_pi3x_coverage.csv
mkdir -p logs

for SHARD in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$SHARD $CONDA_PY scripts/filter_csv_by_warp_coverage.py \
        --input  $INPUT \
        --output $OUTPUT \
        --method pi3x \
        --write_all \
        --n_shards 4 --shard $SHARD \
        > logs/pi3x_coverage_shard${SHARD}.log 2>&1 &
    echo "Launched shard $SHARD on GPU $SHARD (PID $!)"
done

echo ""
echo "Monitor:  tail -f logs/pi3x_coverage_shard0.log"
echo "Wait all: wait"
wait
echo "All shards done."
