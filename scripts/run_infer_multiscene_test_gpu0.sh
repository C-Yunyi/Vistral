#!/usr/bin/env bash
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

export CUDA_VISIBLE_DEVICES=0
LORA=runs/exo_to_ego_lora_multiscene/lora_final.pt
OUT_ROOT=runs/infer_multiscene_test

echo "=== cmu_bike02_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/cmu_bike02_3/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/cmu_bike02_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/cmu_bike02_3/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/cmu_bike02_3/out.mp4 \
    --num_chunks 3

echo "=== fair_cooking_09_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_cooking_09_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_cooking_09_4/frame_aligned_videos/downscaled/448/aria09_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_cooking_09_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/fair_cooking_09_4/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_cooking_06_03_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_06_03_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_06_03_2/frame_aligned_videos/downscaled/448/aria03_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_06_03_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_cooking_06_03_2/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_124_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_124_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_124_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_124_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_124_4/out.mp4 \
    --num_chunks 3

echo "=== iiith_soccer_031_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_soccer_031_4/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_soccer_031_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_soccer_031_4/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_soccer_031_4/out.mp4 \
    --num_chunks 3

echo "=== indiana_bike_13_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_bike_13_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_bike_13_4/frame_aligned_videos/downscaled/448/aria03_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_bike_13_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/indiana_bike_13_4/out.mp4 \
    --num_chunks 3

echo "=== minnesota_cooking_023_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_023_4/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_023_4/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_023_4/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/minnesota_cooking_023_4/out.mp4 \
    --num_chunks 3

echo "=== sfu_basketball_01_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_basketball_01_2/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_basketball_01_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_basketball_01_2/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_basketball_01_2/out.mp4 \
    --num_chunks 3

echo "=== sfu_covid_002_6 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_covid_002_6/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_covid_002_6/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_covid_002_6/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_covid_002_6/out.mp4 \
    --num_chunks 3

echo "=== unc_music_04-26-23_02_11 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_music_04-26-23_02_11/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_music_04-26-23_02_11/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/unc_music_04-26-23_02_11/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/unc_music_04-26-23_02_11/out.mp4 \
    --num_chunks 3

echo "=== uniandes_basketball_004_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_basketball_004_4/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_basketball_004_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_basketball_004_4/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_basketball_004_4/out.mp4 \
    --num_chunks 3

echo "=== uniandes_bouldering_025_43 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_025_43/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_025_43/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_bouldering_025_43/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_bouldering_025_43/out.mp4 \
    --num_chunks 3

echo "=== uniandes_cooking_006_8 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_006_8/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_006_8/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_006_8/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_cooking_006_8/out.mp4 \
    --num_chunks 3

echo "=== uniandes_dance_016_25 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_016_25/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_016_25/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_dance_016_25/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_dance_016_25/out.mp4 \
    --num_chunks 3

echo "=== upenn_0331_Guitar_4_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0331_Guitar_4_4/frame_aligned_videos/downscaled/448/gp02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0331_Guitar_4_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0331_Guitar_4_4/trajectory \
    --cam_uid gp02 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0331_Guitar_4_4/out.mp4 \
    --num_chunks 3

echo "=== upenn_0726_Duet_Violin_1_2_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0726_Duet_Violin_1_2_3/frame_aligned_videos/downscaled/448/gp01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0726_Duet_Violin_1_2_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0726_Duet_Violin_1_2_3/trajectory \
    --cam_uid gp01 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0726_Duet_Violin_1_2_3/out.mp4 \
    --num_chunks 3

echo "=== utokyo_pcr_2001_36_6 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_pcr_2001_36_6/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_pcr_2001_36_6/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_pcr_2001_36_6/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/utokyo_pcr_2001_36_6/out.mp4 \
    --num_chunks 3

echo "GPU 0 done."
