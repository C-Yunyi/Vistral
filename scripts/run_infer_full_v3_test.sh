#!/usr/bin/env bash
# full_v3 LoRA inference on cooking test set, 3 GPUs in parallel.
# Usage:  bash scripts/run_infer_full_v3_test.sh
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

CSV=data/training/cooking_exo_ego_test.csv
LORA=runs/exo_to_ego_lora_full_v3/lora_step4500.pt
OUT=runs/infer_full_v3_step4500_test
CONDA_PY=/mnt/vita/scratch/vita-students/users/yunyi/conda/envs/warp-as-history/bin/python

CUDA_VISIBLE_DEVICES=0 $CONDA_PY scripts/batch_infer_exo_ego.py \
    --csv $CSV --lora_path $LORA --out_root $OUT \
    --num_chunks 3 --shard 0 --n_shards 3 --skip_existing \
    > logs/infer_full_v3_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 $CONDA_PY scripts/batch_infer_exo_ego.py \
    --csv $CSV --lora_path $LORA --out_root $OUT \
    --num_chunks 3 --shard 1 --n_shards 3 --skip_existing \
    > logs/infer_full_v3_shard1.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 $CONDA_PY scripts/batch_infer_exo_ego.py \
    --csv $CSV --lora_path $LORA --out_root $OUT \
    --num_chunks 3 --shard 2 --n_shards 3 --skip_existing \
    > logs/infer_full_v3_shard2.log 2>&1 &

echo "Launched 3 full_v3 inference workers.  Logs: logs/infer_full_v3_shard{0,1,2}.log"
echo "Monitor with:  tail -f logs/infer_full_v3_shard0.log"
wait
echo "All full_v3 inference workers finished."
