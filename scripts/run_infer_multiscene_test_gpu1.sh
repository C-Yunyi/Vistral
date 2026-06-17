#!/usr/bin/env bash
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

export CUDA_VISIBLE_DEVICES=1
LORA=runs/exo_to_ego_lora_multiscene/lora_final.pt
OUT_ROOT=runs/infer_multiscene_test

echo "=== cmu_soccer11_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/cmu_soccer11_2/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/cmu_soccer11_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/cmu_soccer11_2/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/cmu_soccer11_2/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_bike_01_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_bike_01_4/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_bike_01_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_bike_01_4/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_bike_01_4/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_covid_05_12 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_covid_05_12/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_covid_05_12/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_covid_05_12/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_covid_05_12/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_129_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_129_3/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_129_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_129_3/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_129_3/out.mp4 \
    --num_chunks 3

echo "=== iiith_soccer_043_6 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_soccer_043_6/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_soccer_043_6/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_soccer_043_6/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_soccer_043_6/out.mp4 \
    --num_chunks 3

echo "=== indiana_cooking_03_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_03_2/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_03_2/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_03_2/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/indiana_cooking_03_2/out.mp4 \
    --num_chunks 3

echo "=== minnesota_rockclimbing_020_6 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_rockclimbing_020_6/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_rockclimbing_020_6/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_rockclimbing_020_6/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/minnesota_rockclimbing_020_6/out.mp4 \
    --num_chunks 3

echo "=== sfu_basketball_03_56 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_basketball_03_56/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_basketball_03_56/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_basketball_03_56/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_basketball_03_56/out.mp4 \
    --num_chunks 3

echo "=== unc_basketball_03-09-23_01_50 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_basketball_03-09-23_01_50/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_basketball_03-09-23_01_50/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_basketball_03-09-23_01_50/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/unc_basketball_03-09-23_01_50/out.mp4 \
    --num_chunks 3

echo "=== unc_soccer_09-21-23_01_18 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_soccer_09-21-23_01_18/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_soccer_09-21-23_01_18/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_soccer_09-21-23_01_18/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/unc_soccer_09-21-23_01_18/out.mp4 \
    --num_chunks 3

echo "=== uniandes_bouldering_022_40 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_022_40/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_022_40/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_022_40/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_bouldering_022_40/out.mp4 \
    --num_chunks 3

echo "=== uniandes_bouldering_031_75 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_031_75/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_031_75/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_031_75/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_bouldering_031_75/out.mp4 \
    --num_chunks 3

echo "=== uniandes_dance_011_27 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_011_27/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_011_27/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_011_27/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_dance_011_27/out.mp4 \
    --num_chunks 3

echo "=== uniandes_dance_023_12 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_023_12/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_023_12/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_023_12/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_dance_023_12/out.mp4 \
    --num_chunks 3

echo "=== upenn_0711_Cooking_6_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0711_Cooking_6_3/frame_aligned_videos/downscaled/448/gp01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0711_Cooking_6_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0711_Cooking_6_3/trajectory \
    --cam_uid gp01 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0711_Cooking_6_3/out.mp4 \
    --num_chunks 3

echo "=== upenn_0728_Violin_2_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0728_Violin_2_2/frame_aligned_videos/downscaled/448/gp03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0728_Violin_2_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0728_Violin_2_2/trajectory \
    --cam_uid gp03 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0728_Violin_2_2/out.mp4 \
    --num_chunks 3

echo "=== utokyo_soccer_8000_44_45_6 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_soccer_8000_44_45_6/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_soccer_8000_44_45_6/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_soccer_8000_44_45_6/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/utokyo_soccer_8000_44_45_6/out.mp4 \
    --num_chunks 3

echo "GPU 1 done."
