#!/usr/bin/env bash
# RunAI job: multiscene_v2 LoRA training — all scenes, all cameras, cam_rank weighted sampling
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

TORCHRUN=/mnt/vita/scratch/vita-students/users/yunyi/conda/envs/warp-as-history/bin/torchrun

exec $TORCHRUN --nproc_per_node=4 scripts/train_exo_to_ego_lora.py \
    --prompt_csv data/training/allscene_allcam_all.csv \
    --base_model_path checkpoints/helios-distilled \
    --output_dir runs/exo_to_ego_lora_multiscene_v2 \
    --max_steps 5000 \
    --lora_rank 128 \
    --lora_alpha 128 \
    --lora_target_modules "attn1.to_q,attn1.to_k,attn1.to_v,attn1.to_out.0,attn2.to_q,attn2.to_k,attn2.to_v,attn2.to_out.0" \
    --save_every 500 \
    --height 384 --width 640 \
    --num_frames 33 \
    --lr 1e-4 \
    --warmup_steps 200 \
    --gradient_checkpointing \
    --tensorboard \
    --pi3x_cache_dir data/pi3x_depth_cache \
    --cam_rank_weight 2.0 \
    --min_warp_coverage 0.0 \
    --overwrite
