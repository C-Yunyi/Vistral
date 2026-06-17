#!/usr/bin/env bash
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History
torchrun --nproc_per_node=4 scripts/train_exo_to_ego_lora.py \
    --prompt_csv data/training/cooking_exo_ego_train.csv \
    --max_steps 3000 \
    --online_max_video_frames 33 \
    --output_dir runs/exo_to_ego_lora_full \
    --save_every 500 \
    --warmup_steps 100
