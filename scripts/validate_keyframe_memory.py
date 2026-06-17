#!/usr/bin/env python3
"""Validate KeyframeMemory's dynamic-aware accumulation (no diffusion, ~single GPU).

Demonstrates the core claim for the persistent-3D-memory line: accumulating a
*dynamic* scene (cooking, moving person) into the memory produces double-exposure
GHOSTS unless dynamic content is excluded. We accumulate exo frames over time and
render the memory into a FIXED ego viewpoint after each added frame, for three
memory variants:

  A) naive      : no dynamic mask, keep-first voxelize       -> person ghosts
  B) recency    : no dynamic mask, keep-latest voxelize      -> still ghosts
                  (vacated foreground voxels are never overwritten)
  C) dynamic    : motion mask on write + keep-latest voxelize -> clean (static bg)

Outputs three accumulation videos (you should SEE ghosts pile up in A/B and not
in C), a final side-by-side PNG, and quantitative metrics (point counts, coverage,
temporal-diff energy of each accumulation video — A/B high = moving ghosts, C low).

Exo is a STATIC camera, so this isolates the ghosting/dynamics question; spatial
coverage growth (which needs accumulating *ego* observations) is a later step.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

# Force this workspace copy's package onto the path first (same as train/infer),
# otherwise a shadowing install of warp_as_history_rfm (without keyframe_memory) wins.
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
from warp_as_history_rfm.cross_view_warp import (
    load_exo_calib_for_size, load_ego_calib, get_ego_world_pose,
)
from warp_as_history_rfm.keyframe_memory import KeyframeMemory, SOURCE_EXO

REPO = Path(__file__).resolve().parents[1]


def run_pi3x(exo_frames, pi3_pixel_limit, pi3_conf_threshold, device):
    renderer = Pi3XWarpRenderer(Pi3XWarpRendererConfig(
        pi3_pixel_limit=pi3_pixel_limit, conf_threshold=pi3_conf_threshold))
    tensors = [online_pil_to_tensor(f).unsqueeze(0) for f in exo_frames]
    geom = renderer.estimate_keyframe_geometry(tensors, device=device)
    renderer._pi3x_runtime = None
    g = geom["keyframe_geometries"]
    depth = [np.asarray(x["depth_map"], dtype=np.float32) for x in g]
    Ks = [np.asarray(x["intrinsic"], dtype=np.float64) for x in g]
    hw = [(int(x["render_height"]), int(x["render_width"])) for x in g]
    return depth, Ks, hw


def motion_mask(prev_gray, cur_gray, thresh=18, dilate=2):
    """Binary dynamic mask from temporal abs-diff (1 = moving)."""
    d = np.abs(cur_gray.astype(np.int16) - prev_gray.astype(np.int16)).astype(np.uint8)
    m = (d > thresh).astype(np.uint8)
    if dilate > 0:  # cheap box dilation
        from scipy.ndimage import maximum_filter
        try:
            m = maximum_filter(m, size=2 * dilate + 1)
        except Exception:
            pass
    return (m > 0).astype(np.uint8) * 255


def frame_diff_energy(frames):
    v = np.stack([np.asarray(f, dtype=np.float32) for f in frames])
    return float(np.abs(np.diff(v, axis=0)).mean()) if len(v) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exo_video", required=True, type=Path)
    ap.add_argument("--traj_dir", required=True, type=Path)
    ap.add_argument("--cam_uid", default="cam01")
    ap.add_argument("--num_accum", type=int, default=45, help="exo frames to accumulate")
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--voxel_size", type=float, default=0.02)
    ap.add_argument("--motion_thresh", type=int, default=18)
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--pi3_pixel_limit", type=int, default=CAMERA_CONTROL_PI3_PIXEL_LIMIT)
    ap.add_argument("--pi3_conf_threshold", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    H, W = args.height, args.width
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    print(json.dumps({"event": "load", "exo": str(args.exo_video)}), flush=True)
    exo_frames = load_online_video_frames(
        str(args.exo_video), height=H, width=W, frame_stride=1,
        max_video_frames=args.num_accum,
    )[: args.num_accum]
    n = len(exo_frames)
    exo_calib = load_exo_calib_for_size(args.traj_dir, cam_uid=args.cam_uid, target_w=W, target_h=H)
    ego_calib = load_ego_calib(args.traj_dir, target_size=H)
    T_world_exo = exo_calib.T_world_cam
    T_world_ego_fixed = get_ego_world_pose(ego_calib, 0)  # fixed render viewpoint

    print(json.dumps({"event": "pi3x_start", "frames": n}), flush=True)
    depth_maps, pi3x_Ks, pi3x_hw = run_pi3x(exo_frames, args.pi3_pixel_limit,
                                            args.pi3_conf_threshold, device)
    print(json.dumps({"event": "pi3x_done"}), flush=True)

    # exo frames resized to pi3x resolution + grayscale for motion mask
    exo_np, exo_gray = [], []
    for i in range(n):
        ph, pw = pi3x_hw[i]
        rgb = np.array(exo_frames[i].resize((pw, ph), Image.BILINEAR), dtype=np.uint8)
        exo_np.append(rgb)
        exo_gray.append(np.asarray(Image.fromarray(rgb).convert("L")))

    variants = {
        "A_naive":   KeyframeMemory(args.voxel_size, recency_voxelize=False),
        "B_recency": KeyframeMemory(args.voxel_size, recency_voxelize=True),
        "C_dynamic": KeyframeMemory(args.voxel_size, recency_voxelize=True),
    }
    vids = {k: [] for k in variants}
    masks_used = []

    for i in range(n):
        # dynamic mask from motion (frame i vs neighbor)
        ref = exo_gray[i - 1] if i > 0 else exo_gray[min(1, n - 1)]
        if ref.shape != exo_gray[i].shape:  # Pi3X res can vary per frame
            ref = np.array(Image.fromarray(ref).resize(
                (exo_gray[i].shape[1], exo_gray[i].shape[0]), Image.BILINEAR))
        dyn = motion_mask(ref, exo_gray[i], thresh=args.motion_thresh)
        masks_used.append(float((dyn > 0).mean()))
        for name, mem in variants.items():
            dm = dyn if name == "C_dynamic" else None
            mem.add_frame(depth_maps[i], exo_np[i], pi3x_Ks[i], T_world_exo,
                          timestamp=i, dynamic_mask=dm, source=SOURCE_EXO)
            warped, mask, _ = mem.render_to_ego(T_world_ego_fixed, ego_calib.intrinsics, H, W)
            vids[name].append(np.array(warped))

    # save accumulation videos + final side-by-side
    metrics = {}
    for name in variants:
        p = out / f"mem_{name}.mp4"
        with imageio.get_writer(str(p), fps=8, codec="libx264", macro_block_size=1) as w:
            for fr in vids[name]:
                w.append_data(fr)
        cov = float((np.array(variants[name].render_to_ego(
            T_world_ego_fixed, ego_calib.intrinsics, H, W)[1]).mean()) / 255.0)
        metrics[name] = {
            "points": int(len(variants[name].xyz_world)),
            "final_coverage": round(cov, 3),
            "accum_frame_diff_energy": round(frame_diff_energy(vids[name]), 3),
        }
    strip = np.concatenate([vids[k][-1] for k in ["A_naive", "B_recency", "C_dynamic"]], axis=1)
    imageio.imwrite(str(out / "final_A_B_C.png"), strip)

    print(json.dumps({
        "event": "validate_done",
        "num_frames": n,
        "mean_dynamic_mask_fraction": round(float(np.mean(masks_used)), 3),
        "metrics": metrics,
        "interpretation": "A/B accum_frame_diff_energy HIGH = ghosts piling up; "
                          "C LOW = static background only (ghost removed by dynamic mask). "
                          "C points < A/B = dynamic content excluded from memory.",
        "outputs": [str(out / f"mem_{k}.mp4") for k in variants] + [str(out / "final_A_B_C.png")],
    }), flush=True)


if __name__ == "__main__":
    main()
