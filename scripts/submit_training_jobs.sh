#!/usr/bin/env bash
# Run this script from haas001 (the RunAI login node), NOT from inside a container.
#
# Fill in IMAGE before running:
IMAGE="wymancv/opencv-v2:cuda-12"
PROJECT="vita-yunchen"
WORK=/mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

# ── Job 1: resume full_v3 from step 4500 → 5000 ─────────────────────────────
runai submit yunyi-full-v3 \
  --project $PROJECT \
  --image $IMAGE \
  --gpu 4 \
  --pvc vita-scratch:/mnt/vita/scratch \
  --pvc home:/home/yunchen \
  --large-shm \
  --node-pool h100 \
  --preemptible \
  --command -- bash $WORK/scripts/job_full_v3_resume.sh

echo "Submitted yunyi-full-v3"

# ── Job 2: multiscene_v2 — all scenes, all cameras, cam_rank weighted ────────
runai submit yunyi-multiscene-v2 \
  --project $PROJECT \
  --image $IMAGE \
  --gpu 4 \
  --pvc vita-scratch:/mnt/vita/scratch \
  --pvc home:/home/yunchen \
  --large-shm \
  --node-pool h100 \
  --preemptible \
  --command -- bash $WORK/scripts/job_multiscene_v2.sh

echo "Submitted yunyi-multiscene-v2"
