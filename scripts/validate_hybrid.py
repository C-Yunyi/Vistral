#!/usr/bin/env python3
"""Validate the hybrid split: long (accumulated STATIC memory) + short (current
frame, dynamic) composited at the conditioning view.

Claim to demonstrate (ego, teacher-forced GT, no diffusion):
  * naive  = all frames accumulated, no mask        -> dense but GHOSTS (person smears)
  * long   = static memory (dynamic masked)          -> no ghost, but holes (esp. the
             periphery that rectify drops + where dynamic was removed)
  * short  = current frame alone                      -> sharp central cone, periphery holes
  * hybrid = short (priority) + long (fills holes)    -> COMPLETE and ghost-free; the
             periphery short drops is filled by what the memory saw from other head poses.

Also: the static (long) layer rendered at a FIXED pose over accumulation should stay
CONSISTENT (low temporal diff) — revisit consistency — unlike the ghosty naive layer.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image

from warp_as_history_rfm.training.data import load_online_video_frames, online_pil_to_tensor
from warp_as_history_rfm.camera_warp import (
    Pi3XWarpRenderer, Pi3XWarpRendererConfig, CAMERA_CONTROL_PI3_PIXEL_LIMIT,
)
from warp_as_history_rfm.cross_view_warp import load_ego_calib, get_ego_world_pose
from warp_as_history_rfm.keyframe_memory import (
    KeyframeMemory, SOURCE_EGO, rectify_fisheye_to_pinhole, composite_hybrid,
)


def run_pi3x(frames, pix, conf, device):
    r = Pi3XWarpRenderer(Pi3XWarpRendererConfig(pi3_pixel_limit=pix, conf_threshold=conf))
    t = [online_pil_to_tensor(f).unsqueeze(0) for f in frames]
    g = r.estimate_keyframe_geometry(t, device=device)["keyframe_geometries"]
    r._pi3x_runtime = None
    return ([np.asarray(x["depth_map"], np.float32) for x in g],
            [np.asarray(x["intrinsic"], np.float64) for x in g],
            [(int(x["render_height"]), int(x["render_width"])) for x in g])


def motion_mask(prev, cur, thresh=18, dilate=2):
    if prev.shape != cur.shape:
        prev = np.array(Image.fromarray(prev).resize((cur.shape[1], cur.shape[0]), Image.BILINEAR))
    m = (np.abs(cur.astype(np.int16) - prev.astype(np.int16)) > thresh).astype(np.uint8)
    try:
        from scipy.ndimage import maximum_filter
        m = maximum_filter(m, size=2 * dilate + 1)
    except Exception:
        pass
    return (m > 0).astype(np.uint8) * 255


def cov(mask):
    return round(float(np.array(mask).mean() / 255.0), 3)


def consec_diff(frames):
    if len(frames) < 2:
        return 0.0
    v = np.stack([f.astype(np.float32) for f in frames])
    return round(float(np.abs(np.diff(v, axis=0)).mean()), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ego_video", required=True, type=Path)
    ap.add_argument("--traj_dir", required=True, type=Path)
    ap.add_argument("--num_accum", type=int, default=33)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--voxel_size", type=float, default=0.02)
    ap.add_argument("--fov_deg", type=float, default=110.0)
    ap.add_argument("--motion_thresh", type=int, default=18)
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--pi3_pixel_limit", type=int, default=CAMERA_CONTROL_PI3_PIXEL_LIMIT)
    ap.add_argument("--pi3_conf_threshold", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    H, W, S = args.height, args.width, args.height
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)

    ego_sq = load_online_video_frames(str(args.ego_video), height=S, width=S,
                                      frame_stride=1, max_video_frames=args.num_accum)[: args.num_accum]
    n = len(ego_sq)
    ego_calib = load_ego_calib(args.traj_dir, target_size=S)
    poses = [get_ego_world_pose(ego_calib, i) for i in range(n)]
    rect = [Image.fromarray(rectify_fisheye_to_pinhole(np.array(ego_sq[i]), ego_calib.intrinsics,
            out_size=S, fov_deg=args.fov_deg)[0]) for i in range(n)]

    print(json.dumps({"event": "pi3x_start", "frames": n}), flush=True)
    depth, Ks, hw = run_pi3x(rect, args.pi3_pixel_limit, args.pi3_conf_threshold, device)
    print(json.dumps({"event": "pi3x_done"}), flush=True)

    rect_np = [np.array(rect[i].resize((hw[i][1], hw[i][0]), Image.BILINEAR), dtype=np.uint8) for i in range(n)]
    gray = [np.asarray(Image.fromarray(x).convert("L")) for x in rect_np]
    dyn = [motion_mask(gray[i - 1] if i > 0 else gray[min(1, n - 1)], gray[i], args.motion_thresh) for i in range(n)]

    long_mem = KeyframeMemory(args.voxel_size, recency_voxelize=True)   # static only
    naive_mem = KeyframeMemory(args.voxel_size, recency_voxelize=True)  # everything (ghosts)

    # revisit-consistency snapshots of the long (static) vs naive layer at fixed pose0
    snap_at = [max(1, n // 4), max(2, n // 2), max(3, 3 * n // 4), n]
    long_snaps, naive_snaps = [], []
    for i in range(n):
        long_mem.add_frame(depth[i], rect_np[i], Ks[i], poses[i], timestamp=i, dynamic_mask=dyn[i], source=SOURCE_EGO)
        naive_mem.add_frame(depth[i], rect_np[i], Ks[i], poses[i], timestamp=i, dynamic_mask=None, source=SOURCE_EGO)
        if (i + 1) in snap_at:
            long_snaps.append(np.array(long_mem.render_to_ego(poses[0], ego_calib.intrinsics, H, W)[0]))
            naive_snaps.append(np.array(naive_mem.render_to_ego(poses[0], ego_calib.intrinsics, H, W)[0]))

    # --- hybrid composite at a few target poses ---
    rows = []
    metrics = []
    for T in [0, n // 2, n - 1]:
        # short = current frame T alone, rendered at its own pose (sharp central, periphery holes)
        short_mem = KeyframeMemory(args.voxel_size, recency_voxelize=True)
        short_mem.add_frame(depth[T], rect_np[T], Ks[T], poses[T], timestamp=0, source=SOURCE_EGO)
        s_rgb, s_mask, _ = short_mem.render_to_ego(poses[T], ego_calib.intrinsics, H, W)
        l_rgb, l_mask, _ = long_mem.render_to_ego(poses[T], ego_calib.intrinsics, H, W)
        nv_rgb, nv_mask, _ = naive_mem.render_to_ego(poses[T], ego_calib.intrinsics, H, W)
        h_rgb, h_mask = composite_hybrid(np.array(s_rgb), np.array(s_mask), np.array(l_rgb), np.array(l_mask))
        rows.append(np.concatenate([np.array(nv_rgb), np.array(l_rgb), np.array(s_rgb), h_rgb], axis=1))
        metrics.append({"pose": T, "cov_naive": cov(nv_mask), "cov_long": cov(l_mask),
                        "cov_short": cov(s_mask), "cov_hybrid": cov(h_mask)})
    imageio.imwrite(str(out / "hybrid_naive_long_short_HYBRID.png"), np.concatenate(rows, axis=0))

    print(json.dumps({
        "event": "hybrid_done", "num_frames": n,
        "per_pose": metrics,
        "static_revisit_consec_diff": {"long_static": consec_diff(long_snaps), "naive": consec_diff(naive_snaps)},
        "points": {"long_static": int(len(long_mem.xyz_world)), "naive": int(len(naive_mem.xyz_world))},
        "note": "image cols = [naive | long(static) | short(current) | HYBRID]. hybrid should be the "
                "most complete AND ghost-free. long_static consec_diff << naive = static layer is "
                "revisit-consistent while naive ghosts.",
    }), flush=True)


if __name__ == "__main__":
    main()
