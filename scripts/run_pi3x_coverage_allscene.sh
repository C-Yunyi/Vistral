#!/usr/bin/env bash
# Pi3X coverage scan on allscene_allcam_all.csv — 4 GPU shards in parallel.
# 4099 rows / 4 GPUs / ~30s per row ≈ ~8.5 hours
#
# Output: data/training/allscene_allcam_pi3x_coverage.csv  (write_all, resume-safe)
#
# Usage:  bash scripts/run_pi3x_coverage_allscene.sh
# Resume: just re-run the same command — already-processed rows are skipped.
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

CONDA_PY=/mnt/vita/scratch/vita-students/users/yunyi/conda/envs/warp-as-history/bin/python
INPUT=data/training/allscene_allcam_all.csv
OUTPUT=data/training/allscene_allcam_pi3x_coverage.csv
mkdir -p logs

for SHARD in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$SHARD $CONDA_PY scripts/filter_csv_by_warp_coverage.py \
        --input  $INPUT \
        --output $OUTPUT \
        --method pi3x \
        --write_all \
        --n_shards 4 --shard $SHARD \
        > logs/pi3x_allscene_shard${SHARD}.log 2>&1 &
    echo "Launched shard $SHARD on GPU $SHARD (PID $!)"
done

echo ""
echo "Monitor:  tail -f logs/pi3x_allscene_shard0.log"
echo "Wait all: wait"
wait
echo "All shards done."
