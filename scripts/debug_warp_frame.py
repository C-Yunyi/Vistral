#!/usr/bin/env python3
"""
Save one warp frame + GT frame as PNGs and print the exo→ego transform.
Usage:
    python scripts/debug_warp_frame.py \
        --exo_video .../cam01.mp4 \
        --ego_video .../aria01_214-1.mp4 \
        --traj_dir  .../trajectory \
        --cam_uid   cam01 \
        --frame_idx 0
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import os; os.environ.setdefault("XFORMERS_DISABLED", "1")
import torch
from PIL import Image

from warp_as_history_rfm.training.data import load_online_video_frames, online_pil_to_tensor
from warp_as_history_rfm.camera_warp import Pi3XWarpRenderer, Pi3XWarpRendererConfig, CAMERA_CONTROL_PI3_PIXEL_LIMIT
from warp_as_history_rfm.training.exo_ego_data import _cross_view_warp_single, _unproject_pinhole, _se3_inverse_np
from warp_as_history_rfm.cross_view_warp import load_exo_calib, load_ego_calib, get_ego_world_pose, project_fisheye_radtan

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exo_video", required=True, type=Path)
    p.add_argument("--ego_video", required=True, type=Path)
    p.add_argument("--traj_dir",  required=True, type=Path)
    p.add_argument("--cam_uid",   default="cam01")
    p.add_argument("--frame_idx", type=int, default=5, help="which frame to dump")
    p.add_argument("--height",    type=int, default=384)
    p.add_argument("--width",     type=int, default=640)
    p.add_argument("--out_dir",   type=Path, default=REPO_ROOT / "runs" / "debug_warp")
    p.add_argument("--device",    default="cuda")
    return p.parse_args()

def main():
    args = parse_args()
    H, W = args.height, args.width
    fi = args.frame_idx
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # --- load exo frames (need at least fi+1 frames) ---
    exo_frames = load_online_video_frames(str(args.exo_video), height=H, width=W,
                                          frame_stride=1, max_video_frames=fi+2)
    print(f"Exo frames loaded: {len(exo_frames)}, size: {exo_frames[0].size}")

    # --- Pi3X depth on exo frames ---
    cfg = Pi3XWarpRendererConfig(pi3_pixel_limit=CAMERA_CONTROL_PI3_PIXEL_LIMIT, conf_threshold=0.1)
    renderer = Pi3XWarpRenderer(cfg)
    exo_tensors = [online_pil_to_tensor(f).unsqueeze(0) for f in exo_frames]
    geometry = renderer.estimate_keyframe_geometry(exo_tensors, device=device)
    kf_geoms = geometry["keyframe_geometries"]
    depth_map  = np.asarray(kf_geoms[fi]["depth_map"],  dtype=np.float32)
    pi3x_K     = np.asarray(kf_geoms[fi]["intrinsic"],  dtype=np.float64)
    pi3x_h     = int(kf_geoms[fi]["render_height"])
    pi3x_w     = int(kf_geoms[fi]["render_width"])
    print(f"Pi3X render res: {pi3x_h}x{pi3x_w}, K:\n{pi3x_K}")
    print(f"Depth stats: min={depth_map.min():.3f} max={depth_map.max():.3f} mean={depth_map.mean():.3f}")
    print(f"Valid depth fraction: {(depth_map > 0.01).mean():.3f}")

    # --- calibrations ---
    exo_calib = load_exo_calib(args.traj_dir, cam_uid=args.cam_uid, target_size=H)
    ego_calib  = load_ego_calib(args.traj_dir, target_size=H)
    T_world_exo = exo_calib.T_world_cam
    T_world_ego = get_ego_world_pose(ego_calib, fi)

    # Print T_ego_exo
    T_ego_exo = _se3_inverse_np(T_world_ego) @ T_world_exo
    print(f"\nT_ego_exo (exo→ego transform):\n{T_ego_exo}")
    t = T_ego_exo[:3, 3]
    print(f"Translation exo→ego: {t}  (distance {np.linalg.norm(t):.2f} m)")

    # Also print ego intrinsics at target size
    ei = ego_calib.intrinsics
    print(f"\nEgo intrinsics @ {H}px square: f={ei.f:.3f}, cx={ei.cx:.3f}, cy={ei.cy:.3f}")

    # --- warp single frame ---
    warped, mask = _cross_view_warp_single(
        exo_frame_pil=exo_frames[fi],
        depth_map=depth_map,
        pi3x_K=pi3x_K,
        pi3x_h=pi3x_h, pi3x_w=pi3x_w,
        T_world_exo=T_world_exo,
        T_world_ego=T_world_ego,
        ego_intr=ego_calib.intrinsics,
        target_h=H, target_w=W,
    )

    mask_np = np.array(mask)
    warp_np = np.array(warped)
    fill = (mask_np > 0).mean()
    rows = np.where(mask_np.any(axis=1))[0]
    cols = np.where(mask_np.any(axis=0))[0]
    print(f"\nWarp mask fill={fill:.1%}")
    if len(rows): print(f"Active rows: {rows.min()}-{rows.max()},  cols: {cols.min()}-{cols.max()}")

    # --- load ego GT frame ---
    ego_frames = load_online_video_frames(str(args.ego_video), height=H, width=W,
                                          frame_stride=1, max_video_frames=fi+2)
    ego_frame = ego_frames[fi]

    # --- save ---
    exo_frames[fi].save(args.out_dir / f"exo_frame_{fi}.png")
    warped.save(args.out_dir / f"warp_frame_{fi}.png")
    mask.save(args.out_dir / f"warp_mask_{fi}.png")
    ego_frame.save(args.out_dir / f"ego_gt_frame_{fi}.png")

    # Side-by-side comparison
    side = Image.new("RGB", (W*3, H))
    side.paste(exo_frames[fi].resize((W, H)), (0, 0))
    side.paste(warped, (W, 0))
    side.paste(ego_frame, (W*2, 0))
    side.save(args.out_dir / f"comparison_{fi}.png")
    print(f"\nSaved: exo | warp | gt   →  {args.out_dir}/comparison_{fi}.png")

    # Also project a simple test point: world origin (0,0,0)
    origin_world = np.array([[0.0, 0.0, 0.0]])
    T_egocam_world = _se3_inverse_np(T_world_ego)
    origin_ego = (T_egocam_world[:3, :3] @ origin_world.T + T_egocam_world[:3, 3:4]).T
    print(f"\nWorld origin in ego cam frame: {origin_ego[0]}")
    if origin_ego[0, 2] > 0:
        u, v, valid = project_fisheye_radtan(origin_ego, ego_calib.intrinsics)
        print(f"World origin projects to ego pixel: u={u[0]:.1f}, v={v[0]:.1f}  (in {H}x{H} sq frame)")
        print(f"After resize to {W}x{H}: u={u[0]*W/H:.1f}, v={v[0]:.1f}")

if __name__ == "__main__":
    main()
