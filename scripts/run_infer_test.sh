#!/usr/bin/env bash
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

TAKES=/mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes
LORA=runs/exo_to_ego_lora_full/lora_final.pt

# ---- upenn (from previous session, already run) ----
# upenn_0711_Cooking_5_4  gp01
# upenn_0711_Cooking_6_3  gp01

# ---- newly downloaded test takes ----

python scripts/infer_exo_to_ego.py \
    --exo_video $TAKES/upenn_0702_Cooking_1_5/frame_aligned_videos/downscaled/448/gp04.mp4 \
    --ego_video $TAKES/upenn_0702_Cooking_1_5/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir  $TAKES/upenn_0702_Cooking_1_5/trajectory \
    --cam_uid   gp04 \
    --lora_path $LORA \
    --output    runs/infer_test_upenn_1_5.mp4 \
    --num_chunks 4

python scripts/infer_exo_to_ego.py \
    --exo_video $TAKES/upenn_0711_Cooking_6_5/frame_aligned_videos/downscaled/448/gp01.mp4 \
    --ego_video $TAKES/upenn_0711_Cooking_6_5/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir  $TAKES/upenn_0711_Cooking_6_5/trajectory \
    --cam_uid   gp01 \
    --lora_path $LORA \
    --output    runs/infer_test_upenn_6_5.mp4 \
    --num_chunks 4

python scripts/infer_exo_to_ego.py \
    --exo_video $TAKES/georgiatech_cooking_06_03_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video $TAKES/georgiatech_cooking_06_03_2/frame_aligned_videos/downscaled/448/aria03_214-1.mp4 \
    --traj_dir  $TAKES/georgiatech_cooking_06_03_2/trajectory \
    --cam_uid   cam01 \
    --lora_path $LORA \
    --output    runs/infer_test_georgiatech_06_03.mp4 \
    --num_chunks 4

python scripts/infer_exo_to_ego.py \
    --exo_video $TAKES/georgiatech_cooking_02_01_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video $TAKES/georgiatech_cooking_02_01_2/frame_aligned_videos/downscaled/448/aria03_214-1.mp4 \
    --traj_dir  $TAKES/georgiatech_cooking_02_01_2/trajectory \
    --cam_uid   cam01 \
    --lora_path $LORA \
    --output    runs/infer_test_georgiatech_02_01.mp4 \
    --num_chunks 4

python scripts/infer_exo_to_ego.py \
    --exo_video $TAKES/indiana_cooking_03_2/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video $TAKES/indiana_cooking_03_2/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir  $TAKES/indiana_cooking_03_2/trajectory \
    --cam_uid   cam02 \
    --lora_path $LORA \
    --output    runs/infer_test_indiana_03.mp4 \
    --num_chunks 4

python scripts/infer_exo_to_ego.py \
    --exo_video $TAKES/indiana_cooking_17_2/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video $TAKES/indiana_cooking_17_2/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir  $TAKES/indiana_cooking_17_2/trajectory \
    --cam_uid   cam03 \
    --lora_path $LORA \
    --output    runs/infer_test_indiana_17.mp4 \
    --num_chunks 4

python scripts/infer_exo_to_ego.py \
    --exo_video $TAKES/minnesota_cooking_040_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video $TAKES/minnesota_cooking_040_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir  $TAKES/minnesota_cooking_040_2/trajectory \
    --cam_uid   cam01 \
    --lora_path $LORA \
    --output    runs/infer_test_minnesota_040.mp4 \
    --num_chunks 4

python scripts/infer_exo_to_ego.py \
    --exo_video $TAKES/minnesota_cooking_023_4/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video $TAKES/minnesota_cooking_023_4/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir  $TAKES/minnesota_cooking_023_4/trajectory \
    --cam_uid   cam04 \
    --lora_path $LORA \
    --output    runs/infer_test_minnesota_023.mp4 \
    --num_chunks 4

python scripts/infer_exo_to_ego.py \
    --exo_video $TAKES/fair_cooking_08_10/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video $TAKES/fair_cooking_08_10/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir  $TAKES/fair_cooking_08_10/trajectory \
    --cam_uid   cam01 \
    --lora_path $LORA \
    --output    runs/infer_test_fair_08_10.mp4 \
    --num_chunks 4

python scripts/infer_exo_to_ego.py \
    --exo_video $TAKES/fair_cooking_08_6/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video $TAKES/fair_cooking_08_6/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir  $TAKES/fair_cooking_08_6/trajectory \
    --cam_uid   cam01 \
    --lora_path $LORA \
    --output    runs/infer_test_fair_08_6.mp4 \
    --num_chunks 4
