#!/usr/bin/env python3
"""Offline gate for the persistent-memory TRAINING path (no diffusion).

Builds an ExoEgoTrainingCache with --use_memory on a single take, draws several
multi-window samples, and dumps the conditioning the LoRA would actually train on:

    [ short-only exo warp | HYBRID (short+memory) | hybrid mask | target ego ]

so we can eyeball that, for windows with start>0, the persistent memory fills the
periphery/holes the per-chunk exo warp misses AND follows the ego trajectory —
before spending GPUs on training.  Also reports per-window mask coverage and the
per-step sample_case() wall-clock (the cost the prefetch thread must hide).

Run on 1 GPU (Pi3X needs CUDA).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from warp_as_history_rfm.training.exo_ego_data import ExoEgoTrainingCache


def _coverage(mask_pil):
    return float(np.array(mask_pil.convert("L")).mean()) / 255.0


def _montage(short_pil, hybrid_pil, mask_pil, target_pil, w, h):
    cols = [short_pil.convert("RGB").resize((w, h)),
            hybrid_pil.convert("RGB").resize((w, h)),
            mask_pil.convert("RGB").resize((w, h)),
            target_pil.convert("RGB").resize((w, h))]
    out = Image.new("RGB", (w * 4, h))
    for i, c in enumerate(cols):
        out.paste(c, (i * w, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exo_video", required=True)
    ap.add_argument("--ego_video", required=True)
    ap.add_argument("--traj_dir", required=True)
    ap.add_argument("--cam_uid", default="cam01")
    ap.add_argument("--take_name", default="take")
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--num_frames", type=int, default=33)
    ap.add_argument("--mem_window_count", type=int, default=4)
    ap.add_argument("--mem_fov_deg", type=float, default=110.0)
    ap.add_argument("--mem_voxel", type=float, default=0.02)
    ap.add_argument("--mem_motion_thresh", type=int, default=18)
    ap.add_argument("--mem_keyframe_stride", type=int, default=1)
    ap.add_argument("--mem_aug_strength", type=float, default=0.0)
    ap.add_argument("--pi3x_cache_dir", default="data/pi3x_depth_cache")
    ap.add_argument("--num_draws", type=int, default=24)
    ap.add_argument("--output_dir", default="runs/validate_train_memory")
    args = ap.parse_args()

    device = torch.device("cuda")
    out_dir = REPO / args.output_dir if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exact = SimpleNamespace(
        height=args.height, width=args.width, num_frames=args.num_frames,
        num_latent_frames_per_chunk=9,
        online_frame_stride=1,
        online_max_video_frames=args.mem_window_count * args.num_frames,
        online_pi3_pixel_limit=255000, online_pi3_conf_threshold=0.1,
        pi3x_cache_dir=args.pi3x_cache_dir, seed=42,
        min_warp_coverage=0.0, exo_concat_warp=False, use_warped_latent=False,
        warp_mode="pi3x",
        use_memory=True, mem_window_count=args.mem_window_count,
        mem_fov_deg=args.mem_fov_deg, mem_voxel=args.mem_voxel,
        mem_motion_thresh=args.mem_motion_thresh,
        mem_keyframe_stride=args.mem_keyframe_stride,
        mem_aug_strength=args.mem_aug_strength,
    )

    rows = [{
        "exo_video": args.exo_video, "ego_video": args.ego_video,
        "traj_dir": args.traj_dir, "cam_uid": args.cam_uid,
        "take_name": args.take_name, "prompt": "a person cooking",
    }]

    cache = ExoEgoTrainingCache(rows, exact, device)
    warp_npz = cache.records[0]["warp_cache_file"]
    wc = np.load(warp_npz)

    seen = {}   # start -> (timing, short_cov, hybrid_cov)
    for pi in range(args.num_draws):
        t0 = time.perf_counter()
        case = cache.sample_case(0, pi)
        dt = time.perf_counter() - t0
        start = int(case["metadata"]["chunk_start"])
        if start in seen:
            continue

        # mid-frame of the chunk for the montage
        j = len(case["warp_frames"]) // 2
        fidx = case["target_indices"][j]
        short_pil = Image.fromarray(wc["warp_frames"][fidx])
        hybrid_pil = case["warp_frames"][j]
        mask_pil = case["warp_mask_frames"][j]
        target_pil = case["target_frames"][j]

        short_cov = _coverage(Image.fromarray(wc["warp_masks"][fidx]))
        hybrid_cov = _coverage(mask_pil)
        seen[start] = (dt, short_cov, hybrid_cov)

        m = _montage(short_pil, hybrid_pil, mask_pil, target_pil, args.width, args.height)
        m.save(out_dir / f"window_start{start:03d}_short_HYBRID_mask_target.png")
        print(json.dumps({
            "event": "window_sample", "start": start, "frame": fidx,
            "sample_case_s": round(dt, 2),
            "short_coverage": round(short_cov, 3),
            "hybrid_coverage": round(hybrid_cov, 3),
            "coverage_gain": round(hybrid_cov - short_cov, 3),
        }), flush=True)

    print(json.dumps({
        "event": "summary",
        "windows": {str(k): {"sample_s": round(v[0], 2),
                             "short_cov": round(v[1], 3),
                             "hybrid_cov": round(v[2], 3)}
                    for k, v in sorted(seen.items())},
        "output_dir": str(out_dir),
    }), flush=True)


if __name__ == "__main__":
    main()
