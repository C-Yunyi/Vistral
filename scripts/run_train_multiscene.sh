#!/usr/bin/env bash
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History
torchrun --nproc_per_node=3 scripts/train_exo_to_ego_lora.py \
    --prompt_csv data/training/multiscene_train.csv \
    --max_steps 5000 \
    --online_max_video_frames 33 \
    --output_dir runs/exo_to_ego_lora_multiscene \
    --save_every 500 \
    --warmup_steps 200 \
    --lora_rank 128 \
    --lora_alpha 128
