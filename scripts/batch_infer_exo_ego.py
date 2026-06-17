#!/usr/bin/env python3
"""
Batch inference over a CSV of test takes.

Each row is processed with infer_exo_to_ego.py.  Use --shard / --n_shards to
distribute across multiple GPUs:

  # GPU 0: takes 0, 3, 6, ...
  CUDA_VISIBLE_DEVICES=0 python scripts/batch_infer_exo_ego.py \\
      --csv  data/training/cooking_exo_ego_test.csv \\
      --lora_path  runs/exo_to_ego_lora_full_v3/lora_step3500.pt \\
      --out_root  runs/infer_full_v3_test \\
      --shard 0 --n_shards 3 &

  # GPU 1: takes 1, 4, 7, ...
  CUDA_VISIBLE_DEVICES=1 python scripts/batch_infer_exo_ego.py \\
      --csv  data/training/cooking_exo_ego_test.csv \\
      --lora_path  runs/exo_to_ego_lora_full_v3/lora_step3500.pt \\
      --out_root  runs/infer_full_v3_test \\
      --shard 1 --n_shards 3 &

  # GPU 2: takes 2, 5, 8, ...
  CUDA_VISIBLE_DEVICES=2 python scripts/batch_infer_exo_ego.py \\
      --csv  data/training/cooking_exo_ego_test.csv \\
      --lora_path  runs/exo_to_ego_lora_full_v3/lora_step3500.pt \\
      --out_root  runs/infer_full_v3_test \\
      --shard 2 --n_shards 3 &

For baseline (no LoRA), pass --lora_path none.

Pass --skip_existing to resume a partially completed run (skips takes whose
output file already exists).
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
    parser.add_argument("--csv", required=True, help="Test CSV with columns: take_name,ego_video,exo_video,traj_dir,cam_uid")
    parser.add_argument("--lora_path", default="none",
                        help="LoRA checkpoint path, or 'none' for baseline (default: none)")
    parser.add_argument("--out_root", required=True, help="Output root directory")
    parser.add_argument("--model_path", default="checkpoints/helios-distilled")
    parser.add_argument("--num_chunks", type=int, default=3,
                        help="Temporal chunks per video (default: 3)")
    parser.add_argument("--shard", type=int, default=0, help="This shard index (0-based)")
    parser.add_argument("--n_shards", type=int, default=1, help="Total number of shards")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip takes whose output file already exists")
    parser.add_argument("--init_from_warp", action="store_true",
                        help="Use warp frame 0 as initial conditioning instead of GT ego frame 0.")
    parser.add_argument("--init_from_noise", action="store_true",
                        help="Use Gaussian noise as initial conditioning instead of GT ego frame 0.")
    parser.add_argument("--use_sink", action="store_true",
                        help="Global sink conditioning: reuse chunk-0 frame for all chunks.")
    parser.add_argument("--use_rolling_cloud", action="store_true",
                        help="Accumulate exo point cloud across chunks for denser warp frames.")
    parser.add_argument("--use_warped_latent", action="store_true",
                        help="Plan B Level-2: feed Warped Latent (VAE(clean exo) + grid_sample) "
                             "instead of VAE-encoding the splatted RGB warp frame. Requires --use_sink.")
    parser.add_argument("--warp_mode", default="gt",
                        choices=["pi3x", "gt", "pi3x_full"],
                        help="Warp generation mode forwarded to infer_exo_to_ego.py (default: pi3x).")
    parser.add_argument("--voxel_size", type=float, default=0.02,
                        help="Voxel size (metres) for rolling cloud downsampling (default: 0.02).")
    parser.add_argument("--max_cloud_points", type=int, default=5_000_000,
                        help="Max points in rolling cloud before voxelisation (default: 5M).")
    parser.add_argument("--use_memory", action="store_true",
                        help="Enable persistent KeyframeMemory 3D conditioning.")
    parser.add_argument("--use_warp_memory", action="store_true",
                        help="Warp-memory: ingest exo Pi3X depth into KeyframeMemory instead of "
                             "running Pi3X on generated ego frames. Requires --use_memory.")
    parser.add_argument("--mem_no_accumulate", action="store_true",
                        help="Non-accumulating memory (sliding window=1): warp for chunk c is rendered "
                             "only from chunk c-1. Forwarded to infer_exo_to_ego.py. Requires --use_memory.")
    parser.add_argument("--mem_seed_ego_frame0", action="store_true",
                        help="Seed memory from the real ego first frame (frozen anchor) + per-frame exo "
                             "warp. Forwarded to infer_exo_to_ego.py. Requires --use_memory.")
    parser.add_argument("--warp_memory_only", action="store_true",
                        help="Pure-memory warp (no exo base). Forwarded to infer_exo_to_ego.py. "
                             "Requires --use_memory.")
    parser.add_argument("--use_ego_memory", action="store_true",
                        help="EgoLatentMemory: retrieve most similar past chunk by pose and inject "
                             "into history_long. Requires a LoRA trained with --use_ego_memory.")
    parser.add_argument("--ego_memory_use_warp", action="store_true",
                        help="Store warp latents in ego memory bank instead of generated ego latents. "
                             "Requires --use_ego_memory.")
    parser.add_argument("--mem_fov_deg", type=float, default=110.0,
                        help="Rectification FOV for ego fisheye (default: 110).")
    parser.add_argument("--mem_voxel", type=float, default=0.02,
                        help="Memory voxel size in metres (default: 0.02).")
    parser.add_argument("--mem_motion_thresh", type=int, default=18,
                        help="Motion mask threshold for memory filtering (default: 18).")
    parser.add_argument("--mem_depth_max", type=float, default=0.0,
                        help="Drop memory points farther than this depth (metres). 0 = disabled.")
    parser.add_argument("--mem_depth_edge_rtol", type=float, default=0.0,
                        help="Relative depth-gradient edge filter threshold. 0 = disabled. Typical: 0.3.")
    parser.add_argument("--exo_correction_strength", type=float, default=0.0,
                        help="Pixel-space color bias correction via warp reference. 0 = off.")
    parser.add_argument("--latent_correction_strength", type=float, default=0.0,
                        help="Latent-space drift correction strength (training-free). 0 = off.")
    parser.add_argument("--exo_as_history_long", action="store_true",
                        help="[Plan A] Encode raw exo frames into history_long every chunk. "
                             "Must match --exo_as_history_long at training.")
    parser.add_argument("--dual_stream", action="store_true",
                        help="[Idea 3] Encode raw exo frames into a parallel history_short block "
                             "sharing warp RoPE positions. Must match --dual_stream at training.")
    parser.add_argument("--exo_ref", action="store_true",
                        help="[Route B] Exo-as-Appearance-Reference via attn2 cross-attention. "
                             "Must match --exo_ref at training.")
    parser.add_argument("--exo_ref_ckpt", default=None,
                        help="Path to exo_ref_*.pt; defaults to sibling exo_ref_final.pt of --lora_path.")
    parser.add_argument("--exo_ref_rank", type=int, default=16,
                        help="LoRA rank for exo K/V delta. Must match training (default 16).")
    parser.add_argument("--exo_ref_pool", type=int, nargs=3, default=[9, 8, 8],
                        help="(t,h,w) adaptive-pool size for exo tokens. Must match training.")
    parser.add_argument("--max_sequence_length", type=int, default=512,
                        help="Text-encoder token budget; raise for long prompts (e.g. 1024 EgoX).")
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

    # Assign this shard's rows
    shard_rows = [r for i, r in enumerate(rows) if i % args.n_shards == args.shard]
    print(f"Shard {args.shard}/{args.n_shards}: {len(shard_rows)} takes "
          f"(of {len(rows)} total)", flush=True)

    n_done = 0
    n_skip = 0
    n_fail = 0

    for idx, row in enumerate(shard_rows):
        take = row["take_name"]
        # A CSV may list multiple windows of the same take (EgoX: per-row cam_uid
        # + frame_start). Keying the output dir on take_name alone would collide
        # all windows into one out.mp4, so include cam + frame_start when present.
        sub = take
        _fs = row.get("frame_start")
        if _fs and int(_fs) > 0:
            sub = f"{take}__{row.get('cam_uid', 'cam')}__fs{int(_fs)}"
        out_dir = out_root / sub
        out_file = out_dir / "out.mp4"

        if args.skip_existing and out_file.exists():
            print(f"[{idx+1}/{len(shard_rows)}] SKIP  {sub}", flush=True)
            n_skip += 1
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{idx+1}/{len(shard_rows)}] {sub}", flush=True)

        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "infer_exo_to_ego.py"),
            "--exo_video", row["exo_video"],
            "--ego_video", row["ego_video"],
            "--traj_dir",  row["traj_dir"],
            "--cam_uid",   row["cam_uid"],
            "--lora_path", args.lora_path,
            "--model_path", args.model_path,
            "--output",    str(out_file),
            "--num_chunks", str(args.num_chunks),
        ]
        # EgoX-split windows start at various frame offsets; forward per-row.
        if row.get("frame_start"):
            cmd.extend(["--frame_start", str(int(row["frame_start"]))])
        # Per-window prompt, used verbatim (training prepends no trigger).
        if row.get("prompt"):
            cmd.extend(["--prompt", row["prompt"]])
        if args.init_from_warp:
            cmd.append("--init_from_warp")
        if args.init_from_noise:
            cmd.append("--init_from_noise")
        if args.use_sink:
            cmd.append("--use_sink")
        if args.use_warped_latent:
            cmd.append("--use_warped_latent")
        cmd.extend(["--warp_mode", args.warp_mode])
        if args.use_rolling_cloud:
            cmd.extend(["--use_rolling_cloud",
                         "--voxel_size", str(args.voxel_size),
                         "--max_cloud_points", str(args.max_cloud_points)])
        if args.use_memory:
            cmd.extend(["--use_memory",
                         "--mem_fov_deg", str(args.mem_fov_deg),
                         "--mem_voxel",   str(args.mem_voxel),
                         "--mem_motion_thresh", str(args.mem_motion_thresh)])
            if args.mem_depth_max > 0:
                cmd.extend(["--mem_depth_max", str(args.mem_depth_max)])
            if args.mem_depth_edge_rtol > 0:
                cmd.extend(["--mem_depth_edge_rtol", str(args.mem_depth_edge_rtol)])
            if args.use_warp_memory:
                cmd.append("--use_warp_memory")
            if args.mem_no_accumulate:
                cmd.append("--mem_no_accumulate")
            if args.mem_seed_ego_frame0:
                cmd.append("--mem_seed_ego_frame0")
            if args.warp_memory_only:
                cmd.append("--warp_memory_only")
        if args.use_ego_memory:
            cmd.append("--use_ego_memory")
            if args.ego_memory_use_warp:
                cmd.append("--ego_memory_use_warp")
        if args.exo_correction_strength > 0.0:
            cmd.extend(["--exo_correction_strength", str(args.exo_correction_strength)])
        if args.latent_correction_strength > 0.0:
            cmd.extend(["--latent_correction_strength", str(args.latent_correction_strength)])
        if args.exo_as_history_long:
            cmd.append("--exo_as_history_long")
        if args.dual_stream:
            cmd.append("--dual_stream")
        if args.exo_ref:
            cmd.append("--exo_ref")
            cmd.extend(["--exo_ref_rank", str(args.exo_ref_rank)])
            cmd.extend(["--exo_ref_pool", *[str(int(x)) for x in args.exo_ref_pool]])
            if args.exo_ref_ckpt:
                cmd.extend(["--exo_ref_ckpt", args.exo_ref_ckpt])
        if args.max_sequence_length != 512:
            cmd.extend(["--max_sequence_length", str(args.max_sequence_length)])

        result = subprocess.run(cmd, cwd=str(REPO_ROOT))
        if result.returncode != 0:
            print(f"  [WARN] inference failed for {take} (exit code {result.returncode})", flush=True)
            n_fail += 1
        else:
            n_done += 1

    print(f"\nShard {args.shard} done.  completed={n_done}  skipped={n_skip}  failed={n_fail}")
    print(f"Output root: {out_root}")


if __name__ == "__main__":
    main()
