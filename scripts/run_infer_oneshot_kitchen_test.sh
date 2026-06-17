#!/usr/bin/env bash
# One-shot kitchen LoRA inference on cooking test set, 3 GPUs in parallel.
# Usage:  bash scripts/run_infer_oneshot_kitchen_test.sh
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

CSV=data/training/cooking_exo_ego_test.csv
LORA=runs/exo_to_ego_lora_oneshot_kitchen/lora_step0500.pt
OUT=runs/infer_oneshot_kitchen_test
CONDA_PY=/mnt/vita/scratch/vita-students/users/yunyi/conda/envs/warp-as-history/bin/python
mkdir -p logs

CUDA_VISIBLE_DEVICES=0 $CONDA_PY scripts/batch_infer_exo_ego.py \
    --csv $CSV --lora_path $LORA --out_root $OUT \
    --n_shards 3 --shard 0 --skip_existing \
    > logs/infer_oneshot_shard0.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 $CONDA_PY scripts/batch_infer_exo_ego.py \
    --csv $CSV --lora_path $LORA --out_root $OUT \
    --n_shards 3 --shard 1 --skip_existing \
    > logs/infer_oneshot_shard1.log 2>&1 &

CUDA_VISIBLE_DEVICES=2 $CONDA_PY scripts/batch_infer_exo_ego.py \
    --csv $CSV --lora_path $LORA --out_root $OUT \
    --n_shards 3 --shard 2 --skip_existing \
    > logs/infer_oneshot_shard2.log 2>&1 &

echo "Launched 3 one-shot inference workers. Logs: logs/infer_oneshot_shard{0,1,2}.log"
echo "Monitor: tail -f logs/infer_oneshot_shard0.log"
wait
echo "All done."
