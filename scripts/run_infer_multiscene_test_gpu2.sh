#!/usr/bin/env bash
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

export CUDA_VISIBLE_DEVICES=2
LORA=runs/exo_to_ego_lora_multiscene/lora_final.pt
OUT_ROOT=runs/infer_multiscene_test

echo "=== fair_bike_10_10 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_bike_10_10/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_bike_10_10/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_bike_10_10/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/fair_bike_10_10/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_bike_07_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_bike_07_4/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_bike_07_4/frame_aligned_videos/downscaled/448/aria06_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_bike_07_4/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_bike_07_4/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_covid_06_14 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_covid_06_14/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_covid_06_14/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_covid_06_14/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_covid_06_14/out.mp4 \
    --num_chunks 3

echo "=== iiith_guitar_002_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_guitar_002_2/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_guitar_002_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_guitar_002_2/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_guitar_002_2/out.mp4 \
    --num_chunks 3

echo "=== indiana_bike_11_14 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_bike_11_14/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_bike_11_14/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_bike_11_14/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/indiana_bike_11_14/out.mp4 \
    --num_chunks 3

echo "=== indiana_music_11_5 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_music_11_5/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_music_11_5/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_music_11_5/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/indiana_music_11_5/out.mp4 \
    --num_chunks 3

echo "=== nus_cooking_07_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_07_3/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_07_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_07_3/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/nus_cooking_07_3/out.mp4 \
    --num_chunks 3

echo "=== sfu_cooking026_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking026_4/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking026_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking026_4/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_cooking026_4/out.mp4 \
    --num_chunks 3

echo "=== unc_basketball_03-30-23_01_6 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_basketball_03-30-23_01_6/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_basketball_03-30-23_01_6/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_basketball_03-30-23_01_6/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/unc_basketball_03-30-23_01_6/out.mp4 \
    --num_chunks 3

echo "=== unc_soccer_09-22-23_02_19 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_soccer_09-22-23_02_19/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_soccer_09-22-23_02_19/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_soccer_09-22-23_02_19/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/unc_soccer_09-22-23_02_19/out.mp4 \
    --num_chunks 3

echo "=== uniandes_bouldering_024_35 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_024_35/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_024_35/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_024_35/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_bouldering_024_35/out.mp4 \
    --num_chunks 3

echo "=== uniandes_bouldering_034_99 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_034_99/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_034_99/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_034_99/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_bouldering_034_99/out.mp4 \
    --num_chunks 3

echo "=== uniandes_dance_016_17 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_016_17/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_016_17/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_016_17/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_dance_016_17/out.mp4 \
    --num_chunks 3

echo "=== uniandes_dance_024_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_024_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_024_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_024_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_dance_024_4/out.mp4 \
    --num_chunks 3

echo "=== upenn_0722_Guitar_1_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0722_Guitar_1_3/frame_aligned_videos/downscaled/448/gp01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0722_Guitar_1_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0722_Guitar_1_3/trajectory \
    --cam_uid gp01 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0722_Guitar_1_3/out.mp4 \
    --num_chunks 3

echo "=== upenn_0730_Dance_2_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0730_Dance_2_2/frame_aligned_videos/downscaled/448/gp03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0730_Dance_2_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0730_Dance_2_2/trajectory \
    --cam_uid gp03 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0730_Dance_2_2/out.mp4 \
    --num_chunks 3

echo "=== utokyo_sushi_4_1008_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_sushi_4_1008_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_sushi_4_1008_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_sushi_4_1008_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/utokyo_sushi_4_1008_4/out.mp4 \
    --num_chunks 3

echo "GPU 2 done."
