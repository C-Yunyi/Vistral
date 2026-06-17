#!/usr/bin/env bash
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History
torchrun --nproc_per_node=3 scripts/train_exo_to_ego_lora.py \
    --prompt_csv data/training/cooking_exo_ego_train_v2.csv \
    --max_steps 3000 \
    --online_max_video_frames 33 \
    --output_dir runs/exo_to_ego_lora_v3 \
    --save_every 500 \
    --warmup_steps 100 \
    --lora_rank 128 \
    --lora_alpha 128 \
    --lora_target_modules "attn1.to_q,attn1.to_k,attn1.to_v,attn1.to_out.0,attn2.to_q,attn2.to_k,attn2.to_v,attn2.to_out.0"
