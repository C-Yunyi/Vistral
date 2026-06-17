#!/usr/bin/env bash
cd /mnt/vita/scratch/vita-students/users/yunyi/code/Warp-as-History

bash scripts/run_infer_v2_test_gpu0.sh > logs/infer_v2_gpu0.log 2>&1 &
bash scripts/run_infer_v2_test_gpu1.sh > logs/infer_v2_gpu1.log 2>&1 &
bash scripts/run_infer_v2_test_gpu2.sh > logs/infer_v2_gpu2.log 2>&1 &

echo "Launched 3 parallel inference jobs (PIDs: $!)"
wait
echo "All done."
