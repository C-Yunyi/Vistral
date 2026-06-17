#!/usr/bin/env python3
"""Round-trip gate for the rectify->Pi3X->pinhole-unproject ego ingestion.

Fix for the earlier failure (Pi3X interpreting the wide Aria fisheye as a pinhole
-> distorted band). Here we first RECTIFY the ego fisheye to a virtual pinhole
(backward-warp via the forward fisheye projection, reusing render's sensor->stored
90° rotation so no separate rotation guess), THEN run Pi3X on the rectified pinhole
(its pinhole assumption now holds), unproject with Pi3X's K, ingest in SENSOR frame
(T_world_cam = T_world_ego, NO R), and round-trip render at each frame's own pose.

Saves: rectified sample (sanity that undistortion looks sane) + round-trip montage
(GT ego | rendered) + masked-L1. L1 should drop vs the pinhole-on-fisheye band.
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
from warp_as_history_rfm.cross_view_warp import (
    load_ego_calib, get_ego_world_pose, project_fisheye_radtan,
)
from warp_as_history_rfm.keyframe_memory import KeyframeMemory, SOURCE_EGO


def rectify_fisheye_to_pinhole(stored_sq, ego_intr, out_size=384, fov_deg=110.0):
    """Backward-warp ego *stored square* fisheye -> virtual pinhole (sensor-aligned).
    Reuses project_fisheye_radtan (forward) + render's sensor->stored 90° rotation."""
    render_sq = stored_sq.shape[0]  # square, == ego_intr target size
    f = (out_size / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    c = (out_size - 1) / 2.0
    K = np.array([[f, 0, c], [0, f, c], [0, 0, 1]], dtype=np.float64)
    uu, vv = np.meshgrid(np.arange(out_size), np.arange(out_size))
    x = (uu.ravel() - c) / f
    y = (vv.ravel() - c) / f
    pts = np.stack([x, y, np.ones_like(x)], axis=1)
    u_ego, v_ego, valid = project_fisheye_radtan(pts, ego_intr)   # sensor pixel coords
    # sensor -> stored, EXACTLY as render_to_ego does
    u_st = np.round(render_sq - 1 - v_ego).astype(np.int64)
    v_st = np.round(u_ego).astype(np.int64)
    inb = valid & (u_st >= 0) & (u_st < render_sq) & (v_st >= 0) & (v_st < render_sq)
    out = np.zeros((out_size * out_size, 3), np.uint8)
    out[inb] = stored_sq[v_st[inb], u_st[inb]]
    return out.reshape(out_size, out_size, 3), K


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
    return 999.0 if m.sum() == 0 else float(
        np.abs(np.asarray(a, np.float32)[m] - np.asarray(b, np.float32)[m]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ego_video", required=True, type=Path)
    ap.add_argument("--traj_dir", required=True, type=Path)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--square", type=int, default=384, help="ego fisheye square size = ego_intr target")
    ap.add_argument("--fov_deg", type=float, default=110.0)
    ap.add_argument("--rect_size", type=int, default=384)
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 8, 16])
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--pi3_pixel_limit", type=int, default=CAMERA_CONTROL_PI3_PIXEL_LIMIT)
    ap.add_argument("--pi3_conf_threshold", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    H, W, S = args.height, args.width, args.square
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    maxf = max(args.frames) + 1

    ego_calib = load_ego_calib(args.traj_dir, target_size=S)  # intrinsics at square S
    # stored square frames for rectification (match ego_intr), + 640x384 for GT compare
    ego_sq = load_online_video_frames(str(args.ego_video), height=S, width=S,
                                      frame_stride=1, max_video_frames=maxf)[:maxf]
    ego_disp = load_online_video_frames(str(args.ego_video), height=H, width=W,
                                        frame_stride=1, max_video_frames=maxf)[:maxf]

    # 1. rectify each needed frame
    rect_imgs, Kpins = {}, {}
    for j in args.frames:
        pin, Kp = rectify_fisheye_to_pinhole(np.array(ego_sq[j]), ego_calib.intrinsics,
                                             out_size=args.rect_size, fov_deg=args.fov_deg)
        rect_imgs[j] = Image.fromarray(pin)
        Kpins[j] = Kp
    imageio.imwrite(str(out / "rectified_samples.png"),
                    np.concatenate([np.array(rect_imgs[j]) for j in args.frames], axis=1))

    # 2. Pi3X on rectified pinhole frames (jointly for scale consistency)
    order = list(args.frames)
    depth, Kp3x, hw = run_pi3x([rect_imgs[j] for j in order], args.pi3_pixel_limit,
                               args.pi3_conf_threshold, device)
    print(json.dumps({"event": "pi3x_done"}), flush=True)

    # 3. ingest each frame alone (sensor frame, NO R) and round-trip at its own pose
    results, panels = [], []
    for idx, j in enumerate(order):
        ph, pw = hw[idx]
        rgb = np.array(rect_imgs[j].resize((pw, ph), Image.BILINEAR), dtype=np.uint8)
        mem = KeyframeMemory(0.02, recency_voxelize=True)
        T_cam = get_ego_world_pose(ego_calib, j)  # sensor-aligned rectification => no R
        mem.add_frame(depth[idx], rgb, Kp3x[idx], T_cam, timestamp=0, source=SOURCE_EGO)
        warped, mask, _ = mem.render_to_ego(get_ego_world_pose(ego_calib, j),
                                            ego_calib.intrinsics, H, W)
        warped = np.array(warped)
        results.append({"frame": j, "masked_l1": round(masked_l1(warped, np.array(ego_disp[j]), mask), 2),
                        "coverage": round(float(np.array(mask).mean() / 255.0), 3)})
        panels.append(np.concatenate([np.array(ego_disp[j]), warped], axis=1))
    imageio.imwrite(str(out / "roundtrip_rectified.png"), np.concatenate(panels, axis=0))

    print(json.dumps({
        "event": "gate_rectify_done", "fov_deg": args.fov_deg, "results": results,
        "mean_l1": round(float(np.mean([r["masked_l1"] for r in results])), 2),
        "note": "compare mean_l1 to the pinhole-on-fisheye baseline (~42). LOW = rectify fixed it. "
                "Check rectified_samples.png looks like a sane undistorted pinhole view.",
    }), flush=True)


if __name__ == "__main__":
    main()
