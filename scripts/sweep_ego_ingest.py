#!/usr/bin/env python3
"""Diagnose ego-ingest registration: round-trip a single ego frame under several
camera-frame rotations (Pi3X 'video' convention -> sensor convention) and report
masked-L1 vs the GT ego frame. Lowest L1 = correct rotation. No diffusion.

If a Z rotation fixes it, the earlier band was a rotation bug, not a pinhole-vs-
fisheye unproject bug. Pinhole unproject (consistent with Pi3X's depth grid) is
used throughout; we only vary the camera-frame rotation.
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
from warp_as_history_rfm.keyframe_memory import KeyframeMemory, SOURCE_EGO


def Rz(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return T


def run_pi3x(frames, pix, conf, device):
    r = Pi3XWarpRenderer(Pi3XWarpRendererConfig(pi3_pixel_limit=pix, conf_threshold=conf))
    t = [online_pil_to_tensor(f).unsqueeze(0) for f in frames]
    g = r.estimate_keyframe_geometry(t, device=device)["keyframe_geometries"]
    r._pi3x_runtime = None
    return ([np.asarray(x["depth_map"], np.float32) for x in g],
            [np.asarray(x["intrinsic"], np.float64) for x in g],
            [(int(x["render_height"]), int(x["render_width"])) for x in g])


def masked_l1(a, b, mask):
    m = np.asarray(mask) > 0
    if m.sum() == 0:
        return 999.0
    return float(np.abs(np.asarray(a, np.float32)[m] - np.asarray(b, np.float32)[m]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ego_video", required=True, type=Path)
    ap.add_argument("--traj_dir", required=True, type=Path)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 8, 16])
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--pi3_pixel_limit", type=int, default=CAMERA_CONTROL_PI3_PIXEL_LIMIT)
    ap.add_argument("--pi3_conf_threshold", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    H, W = args.height, args.width
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    maxf = max(args.frames) + 1

    ego = load_online_video_frames(str(args.ego_video), height=H, width=W,
                                   frame_stride=1, max_video_frames=maxf)[:maxf]
    ego_calib = load_ego_calib(args.traj_dir, target_size=H)
    depth, Ks, hw = run_pi3x(ego, args.pi3_pixel_limit, args.pi3_conf_threshold, device)
    print(json.dumps({"event": "pi3x_done", "n": len(ego)}), flush=True)

    candidates = {"I": np.eye(4), "Rz90": Rz(90), "Rz180": Rz(180), "Rz270": Rz(270)}
    results = {}
    montages = {}
    for name, Rc in candidates.items():
        l1s, covs, panels = [], [], []
        for j in args.frames:
            ph, pw = hw[j]
            rgb = np.array(ego[j].resize((pw, ph), Image.BILINEAR), dtype=np.uint8)
            mem = KeyframeMemory(0.02, recency_voxelize=True)
            T_cam = get_ego_world_pose(ego_calib, j) @ Rc
            mem.add_frame(depth[j], rgb, Ks[j], T_cam, timestamp=0, source=SOURCE_EGO)
            warped, mask, _ = mem.render_to_ego(get_ego_world_pose(ego_calib, j),
                                                ego_calib.intrinsics, H, W)
            warped = np.array(warped)
            l1s.append(masked_l1(warped, np.array(ego[j]), mask))
            covs.append(float(np.array(mask).mean() / 255.0))
            panels.append(np.concatenate([np.array(ego[j]), warped], axis=1))
        results[name] = {"mean_l1": round(float(np.mean(l1s)), 2),
                         "per_frame_l1": [round(x, 2) for x in l1s],
                         "mean_cov": round(float(np.mean(covs)), 3)}
        montages[name] = np.concatenate(panels, axis=0)

    best = min(results, key=lambda k: results[k]["mean_l1"])
    for name, mont in montages.items():
        imageio.imwrite(str(out / f"sweep_{name}{'_BEST' if name == best else ''}.png"), mont)
    print(json.dumps({"event": "sweep_done", "results": results, "best_rotation": best,
                      "note": "each png: rows=frames, cols=[GT ego | rendered]. "
                              "best = lowest mean_l1 = correct camera-frame rotation."},
                     indent=0), flush=True)


if __name__ == "__main__":
    main()
