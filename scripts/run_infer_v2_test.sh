#!/usr/bin/env bash
set -e
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

LORA=runs/exo_to_ego_lora_v2/lora_final.pt
OUT_ROOT=runs/infer_v2_test

echo "=== fair_cooking_07_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_cooking_07_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_cooking_07_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_cooking_07_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/fair_cooking_07_4/out.mp4 \
    --num_chunks 3

echo "=== fair_cooking_08_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_cooking_08_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_cooking_08_4/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/fair_cooking_08_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/fair_cooking_08_4/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_cooking_02_01_6 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_02_01_6/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_02_01_6/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_02_01_6/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_cooking_02_01_6/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_cooking_11_01_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_11_01_4/frame_aligned_videos/downscaled/448/cam05.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_11_01_4/frame_aligned_videos/downscaled/448/aria03_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_11_01_4/trajectory \
    --cam_uid cam05 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_cooking_11_01_4/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_cooking_11_01_6 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_11_01_6/frame_aligned_videos/downscaled/448/cam05.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_11_01_6/frame_aligned_videos/downscaled/448/aria03_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_11_01_6/trajectory \
    --cam_uid cam05 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_cooking_11_01_6/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_cooking_12_01_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_12_01_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_12_01_2/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_12_01_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_cooking_12_01_2/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_cooking_12_01_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_12_01_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_12_01_4/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_12_01_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_cooking_12_01_4/out.mp4 \
    --num_chunks 3

echo "=== georgiatech_cooking_12_02_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_12_02_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_12_02_4/frame_aligned_videos/downscaled/448/aria04_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/georgiatech_cooking_12_02_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/georgiatech_cooking_12_02_4/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_02_1 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_02_1/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_02_1/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_02_1/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_02_1/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_08_1 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_08_1/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_08_1/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_08_1/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_08_1/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_104_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_104_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_104_2/frame_aligned_videos/downscaled/448/aria_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_104_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_104_2/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_104_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_104_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_104_4/frame_aligned_videos/downscaled/448/aria_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_104_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_104_4/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_106_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_106_2/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_106_2/frame_aligned_videos/downscaled/448/aria_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_106_2/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_106_2/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_108_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_108_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_108_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_108_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_108_2/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_112_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_112_3/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_112_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_112_3/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_112_3/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_123_6 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_123_6/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_123_6/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_123_6/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_123_6/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_130_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_130_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_130_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_130_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_130_2/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_130_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_130_4/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_130_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_130_4/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_130_4/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_134_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_134_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_134_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_134_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_134_2/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_145_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_145_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_145_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_145_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_145_2/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_146_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_146_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_146_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_146_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_146_2/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_19_1 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_19_1/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_19_1/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_19_1/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_19_1/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_27_1 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_27_1/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_27_1/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_27_1/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_27_1/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_45_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_45_3/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_45_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_45_3/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_45_3/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_67_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_67_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_67_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_67_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_67_4/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_78_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_78_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_78_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_78_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_78_2/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_79_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_79_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_79_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_79_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_79_2/out.mp4 \
    --num_chunks 3

echo "=== iiith_cooking_91_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_91_2/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_91_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/iiith_cooking_91_2/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/iiith_cooking_91_2/out.mp4 \
    --num_chunks 3

echo "=== indiana_cooking_01_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_01_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_01_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_01_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/indiana_cooking_01_2/out.mp4 \
    --num_chunks 3

echo "=== indiana_cooking_07_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_07_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_07_2/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_07_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/indiana_cooking_07_2/out.mp4 \
    --num_chunks 3

echo "=== indiana_cooking_08_5 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_08_5/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_08_5/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_08_5/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/indiana_cooking_08_5/out.mp4 \
    --num_chunks 3

echo "=== indiana_cooking_10_5 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_10_5/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_10_5/frame_aligned_videos/downscaled/448/aria03_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_10_5/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/indiana_cooking_10_5/out.mp4 \
    --num_chunks 3

echo "=== indiana_cooking_20_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_20_2/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_20_2/frame_aligned_videos/downscaled/448/aria03_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_20_2/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/indiana_cooking_20_2/out.mp4 \
    --num_chunks 3

echo "=== indiana_cooking_22_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_22_2/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_22_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/indiana_cooking_22_2/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/indiana_cooking_22_2/out.mp4 \
    --num_chunks 3

echo "=== minnesota_cooking_030_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_030_2/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_030_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_030_2/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/minnesota_cooking_030_2/out.mp4 \
    --num_chunks 3

echo "=== minnesota_cooking_030_5 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_030_5/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_030_5/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_030_5/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/minnesota_cooking_030_5/out.mp4 \
    --num_chunks 3

echo "=== minnesota_cooking_031_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_031_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_031_2/frame_aligned_videos/downscaled/448/aria02_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/minnesota_cooking_031_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/minnesota_cooking_031_2/out.mp4 \
    --num_chunks 3

echo "=== nus_cooking_06_5 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_06_5/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_06_5/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_06_5/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/nus_cooking_06_5/out.mp4 \
    --num_chunks 3

echo "=== nus_cooking_09_5 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_09_5/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_09_5/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_09_5/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/nus_cooking_09_5/out.mp4 \
    --num_chunks 3

echo "=== nus_cooking_10_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_10_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_10_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_10_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/nus_cooking_10_2/out.mp4 \
    --num_chunks 3

echo "=== nus_cooking_15_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_15_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_15_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/nus_cooking_15_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/nus_cooking_15_4/out.mp4 \
    --num_chunks 3

echo "=== sfu_cooking028_12 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking028_12/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking028_12/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking028_12/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_cooking028_12/out.mp4 \
    --num_chunks 3

echo "=== sfu_cooking028_6 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking028_6/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking028_6/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking028_6/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_cooking028_6/out.mp4 \
    --num_chunks 3

echo "=== sfu_cooking028_8 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking028_8/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking028_8/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking028_8/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_cooking028_8/out.mp4 \
    --num_chunks 3

echo "=== sfu_cooking029_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking029_4/frame_aligned_videos/downscaled/448/cam04.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking029_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking029_4/trajectory \
    --cam_uid cam04 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_cooking029_4/out.mp4 \
    --num_chunks 3

echo "=== sfu_cooking031_7 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking031_7/frame_aligned_videos/downscaled/448/cam03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking031_7/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking031_7/trajectory \
    --cam_uid cam03 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_cooking031_7/out.mp4 \
    --num_chunks 3

echo "=== sfu_cooking_001_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_001_2/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_001_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_001_2/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_cooking_001_2/out.mp4 \
    --num_chunks 3

echo "=== sfu_cooking_001_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_001_4/frame_aligned_videos/downscaled/448/cam02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_001_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_001_4/trajectory \
    --cam_uid cam02 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_cooking_001_4/out.mp4 \
    --num_chunks 3

echo "=== sfu_cooking_009_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_009_3/frame_aligned_videos/downscaled/448/cam05.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_009_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_009_3/trajectory \
    --cam_uid cam05 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_cooking_009_3/out.mp4 \
    --num_chunks 3

echo "=== sfu_cooking_012_5 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_012_5/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_012_5/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/sfu_cooking_012_5/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/sfu_cooking_012_5/out.mp4 \
    --num_chunks 3

echo "=== uniandes_cooking_005_10 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_005_10/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_005_10/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_005_10/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_cooking_005_10/out.mp4 \
    --num_chunks 3

echo "=== uniandes_cooking_005_12 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_005_12/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_005_12/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_005_12/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_cooking_005_12/out.mp4 \
    --num_chunks 3

echo "=== uniandes_cooking_006_10 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_006_10/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_006_10/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/uniandes_cooking_006_10/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/uniandes_cooking_006_10/out.mp4 \
    --num_chunks 3

echo "=== upenn_0702_Cooking_2_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0702_Cooking_2_2/frame_aligned_videos/downscaled/448/gp03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0702_Cooking_2_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0702_Cooking_2_2/trajectory \
    --cam_uid gp03 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0702_Cooking_2_2/out.mp4 \
    --num_chunks 3

echo "=== upenn_0702_Cooking_3_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0702_Cooking_3_3/frame_aligned_videos/downscaled/448/gp01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0702_Cooking_3_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0702_Cooking_3_3/trajectory \
    --cam_uid gp01 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0702_Cooking_3_3/out.mp4 \
    --num_chunks 3

echo "=== upenn_0712_Cooking_3_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0712_Cooking_3_3/frame_aligned_videos/downscaled/448/gp01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0712_Cooking_3_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0712_Cooking_3_3/trajectory \
    --cam_uid gp01 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0712_Cooking_3_3/out.mp4 \
    --num_chunks 3

echo "=== upenn_0712_Cooking_4_3 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0712_Cooking_4_3/frame_aligned_videos/downscaled/448/gp02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0712_Cooking_4_3/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0712_Cooking_4_3/trajectory \
    --cam_uid gp02 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0712_Cooking_4_3/out.mp4 \
    --num_chunks 3

echo "=== upenn_0713_Cooking_1_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0713_Cooking_1_2/frame_aligned_videos/downscaled/448/gp02.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0713_Cooking_1_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0713_Cooking_1_2/trajectory \
    --cam_uid gp02 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0713_Cooking_1_2/out.mp4 \
    --num_chunks 3

echo "=== upenn_0713_Cooking_2_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0713_Cooking_2_2/frame_aligned_videos/downscaled/448/gp03.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0713_Cooking_2_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/upenn_0713_Cooking_2_2/trajectory \
    --cam_uid gp03 \
    --lora_path $LORA \
    --output $OUT_ROOT/upenn_0713_Cooking_2_2/out.mp4 \
    --num_chunks 3

echo "=== utokyo_omelet_3_1001_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_omelet_3_1001_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_omelet_3_1001_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_omelet_3_1001_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/utokyo_omelet_3_1001_4/out.mp4 \
    --num_chunks 3

echo "=== utokyo_sushi_4_1008_2 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_sushi_4_1008_2/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_sushi_4_1008_2/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_sushi_4_1008_2/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/utokyo_sushi_4_1008_2/out.mp4 \
    --num_chunks 3

echo "=== utokyo_sushi_8_1008_4 ==="
python scripts/infer_exo_to_ego.py \
    --exo_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_sushi_8_1008_4/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_sushi_8_1008_4/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir /mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes/utokyo_sushi_8_1008_4/trajectory \
    --cam_uid cam01 \
    --lora_path $LORA \
    --output $OUT_ROOT/utokyo_sushi_8_1008_4/out.mp4 \
    --num_chunks 3

echo "All done."
