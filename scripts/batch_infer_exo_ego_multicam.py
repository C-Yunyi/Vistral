#!/usr/bin/env python3
"""
Batch multi-camera Exo→Ego inference over a CSV of test takes.

For each take, discovers all exo cameras with calibration + video files,
fuses their warps via depth-based Z-buffer, and generates one ego video.

Use --shard / --n_shards to distribute across multiple GPUs:

  CUDA_VISIBLE_DEVICES=0 python scripts/batch_infer_exo_ego_multicam.py \\
      --csv data/training/cooking_exo_ego_test.csv \\
      --lora_path runs/exo_to_ego_lora_pi3x_cov15/lora_final.pt \\
      --out_root runs/infer_multicam_test \\
      --shard 0 --n_shards 4 &

Pass --cam_uids cam01,cam02 to restrict to specific cameras (default: all available).
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--csv", required=True)
    parser.add_argument("--lora_path", default="none")
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--model_path", default="checkpoints/helios-distilled")
    parser.add_argument("--num_chunks", type=int, default=3)
    parser.add_argument("--cam_uids", default=None,
                        help="Comma-separated camera IDs to use (default: all available).")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n_shards", type=int, default=1)
    parser.add_argument("--skip_existing", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = REPO_ROOT / csv_path
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root

    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

    # Deduplicate by take_name (CSV may list multiple cams per take)
    seen: set[str] = set()
    unique_rows: list[dict] = []
    for row in rows:
        if row["take_name"] not in seen:
            seen.add(row["take_name"])
            unique_rows.append(row)

    shard_rows = [r for i, r in enumerate(unique_rows) if i % args.n_shards == args.shard]
    print(f"Shard {args.shard}/{args.n_shards}: {len(shard_rows)} takes "
          f"(of {len(unique_rows)} total)", flush=True)

    n_done = 0
    n_skip = 0
    n_fail = 0

    for idx, row in enumerate(shard_rows):
        take = row["take_name"]
        out_dir = out_root / take
        out_file = out_dir / "out.mp4"

        if args.skip_existing and out_file.exists():
            print(f"[{idx+1}/{len(shard_rows)}] SKIP  {take}", flush=True)
            n_skip += 1
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{idx+1}/{len(shard_rows)}] {take}", flush=True)

        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "infer_exo_to_ego_multicam.py"),
            "--exo_video",   row["exo_video"],
            "--ego_video",   row["ego_video"],
            "--traj_dir",    row["traj_dir"],
            "--lora_path",   args.lora_path,
            "--model_path",  args.model_path,
            "--output",      str(out_file),
            "--num_chunks",  str(args.num_chunks),
        ]
        if args.cam_uids:
            cmd += ["--cam_uids", args.cam_uids]

        result = subprocess.run(cmd, cwd=str(REPO_ROOT))
        if result.returncode != 0:
            print(f"  [WARN] inference failed for {take} (exit {result.returncode})", flush=True)
            n_fail += 1
        else:
            n_done += 1

    print(f"\nShard {args.shard} done.  completed={n_done}  skipped={n_skip}  failed={n_fail}")
    print(f"Output root: {out_root}")


if __name__ == "__main__":
    main()
