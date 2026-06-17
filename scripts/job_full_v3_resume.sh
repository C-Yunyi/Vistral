#!/usr/bin/env bash
# RunAI job: resume full_v3 LoRA training from step 4500 → 5000
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

CONDA_PY=/mnt/vita/scratch/vita-students/users/yunyi/conda/envs/warp-as-history/bin/python
TORCHRUN=/mnt/vita/scratch/vita-students/users/yunyi/conda/envs/warp-as-history/bin/torchrun

exec $TORCHRUN --nproc_per_node=4 scripts/train_exo_to_ego_lora.py \
    --prompt_csv data/training/cooking_exo_ego_train_full.csv \
    --base_model_path checkpoints/helios-distilled \
    --output_dir runs/exo_to_ego_lora_full_v3 \
    --max_steps 5000 \
    --lora_rank 128 \
    --lora_alpha 128 \
    --lora_target_modules "attn1.to_q,attn1.to_k,attn1.to_v,attn1.to_out.0,attn2.to_q,attn2.to_k,attn2.to_v,attn2.to_out.0" \
    --resume_from runs/exo_to_ego_lora_full_v3/lora_step4500.pt \
    --save_every 500 \
    --height 384 --width 640 \
    --num_frames 33 \
    --lr 1e-4 \
    --warmup_steps 200 \
    --gradient_checkpointing \
    --tensorboard \
    --pi3x_cache_dir data/pi3x_depth_cache \
    --overwrite
