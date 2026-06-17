#!/usr/bin/env python
"""Offline Pi3X-depth + cross-view-warp cache pre-warm.

Building an ExoEgoTrainingCache runs `_precompute_all()` (idempotent: skips rows
whose cache files already exist), which is exactly the work that stalls the
distributed dualchunk training and trips the NCCL watchdog. Running it in a
single process per shard removes the collective-sync constraint entirely, so
heavy cache-miss rows can take as long as they need.

We REUSE the training script's own `parse_args` + `build_exact_args` so the
cache keys are byte-identical to what training will look up (same H/W, frame
window, pi3 limits, warp_mode, and dual_chunk frame_start shift).

Shard with SHARD / N_SHARDS env vars (row i handled by shard i % N_SHARDS).
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import pandas as pd
import torch

import train_exo_to_ego_lora as T
from warp_as_history_rfm.training.exo_ego_data import build_exo_ego_training_cache


def main():
    shard = int(os.environ.get("SHARD", "0"))
    n_shards = int(os.environ.get("N_SHARDS", "1"))

    # Same flags as job_train_egox_dualchunk_9f.sh that affect the cache key.
    # Everything else uses parse_args defaults (training did the same → keys match).
    args = T.parse_args()
    exact_args = T.build_exact_args(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.prompt_csv)
    n_total = len(df)
    df_shard = df.iloc[shard::n_shards].reset_index(drop=True)
    print(f"[prewarm shard {shard}/{n_shards}] rows {len(df_shard)} / {n_total} total "
          f"| warp_mode={exact_args.warp_mode} dual_chunk={getattr(exact_args,'dual_chunk_history',False)} "
          f"cache_dir={getattr(exact_args,'pi3x_cache_dir',None)}", flush=True)

    # Construction triggers _precompute_all over this shard's rows (idempotent).
    build_exo_ego_training_cache(df_shard, exact_args, device)

    print(f"[prewarm shard {shard}/{n_shards}] DONE ({len(df_shard)} rows)", flush=True)


if __name__ == "__main__":
    main()
