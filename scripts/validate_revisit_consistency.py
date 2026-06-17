#!/usr/bin/env python3
"""Validate persistent 3D memory via EGO accumulation + revisit consistency.

The exo-only test could not exercise the real claim (exo is a static single
viewpoint). Here we accumulate the *ego* observations (GT ego frames as a
teacher-forced stand-in for generated ego) — the head MOVES, so the memory
builds up a panorama and we can test:

  1. ROUND-TRIP (ingestion correctness gate): render the memory at the pose of
     frame j and compare to the GT ego frame j. If ingestion (Pi3X depth +
     pinhole unproject + R_pi3x_to_sensor + GT pose) and the metric scale are
     right, the frame reappears at its own pose. Reported as masked L1.

  2. REVISIT / ACCUMULATION at a fixed early pose: render pose-0 from memory
     snapshots as more frames accumulate. 3D-consistent memory ⇒ coverage GROWS
     (other views fill pose-0's holes) and the static background stays put
     (low temporal diff). With vs without the dynamic mask shows ghost removal.

Ego frames are stored 90° CW from sensor; Pi3X sees that "video" convention, so
ingest with ``T_world_cam = T_world_ego @ R_pi3x_to_sensor`` (matches
``_run_pi3x_with_ego`` in infer_exo_to_ego.py).
"""
from __future__ import annotations

import argparse
import json
import sys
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
from warp_as_history_rfm.keyframe_memory import KeyframeMemory, SOURCE_EGO, rectify_fisheye_to_pinhole


def run_pi3x(frames, pix_lim, conf, device):
    r = Pi3XWarpRenderer(Pi3XWarpRendererConfig(pi3_pixel_limit=pix_lim, conf_threshold=conf))
    t = [online_pil_to_tensor(f).unsqueeze(0) for f in frames]
    g = r.estimate_keyframe_geometry(t, device=device)["keyframe_geometries"]
    r._pi3x_runtime = None
    depth = [np.asarray(x["depth_map"], dtype=np.float32) for x in g]
    Ks = [np.asarray(x["intrinsic"], dtype=np.float64) for x in g]
    hw = [(int(x["render_height"]), int(x["render_width"])) for x in g]
    return depth, Ks, hw


def motion_mask(prev_gray, cur_gray, thresh=18, dilate=2):
    if prev_gray.shape != cur_gray.shape:
        prev_gray = np.array(Image.fromarray(prev_gray).resize(
            (cur_gray.shape[1], cur_gray.shape[0]), Image.BILINEAR))
    d = np.abs(cur_gray.astype(np.int16) - prev_gray.astype(np.int16)).astype(np.uint8)
    m = (d > thresh).astype(np.uint8)
    try:
        from scipy.ndimage import maximum_filter
        m = maximum_filter(m, size=2 * dilate + 1)
    except Exception:
        pass
    return (m > 0).astype(np.uint8) * 255


def masked_l1(a, b, mask):
    """Mean abs diff over covered (mask>0) pixels, per-channel avg."""
    m = (np.asarray(mask) > 0)
    if m.sum() == 0:
        return None
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a[m] - b[m]).mean())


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
    H, W = args.height, args.width
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)

    S = H  # ego fisheye square size = ego_intr target size
    ego_sq = load_online_video_frames(
        str(args.ego_video), height=S, width=S, frame_stride=1, max_video_frames=args.num_accum,
    )[: args.num_accum]
    ego_frames = load_online_video_frames(   # 640x384 display, for GT round-trip compare
        str(args.ego_video), height=H, width=W, frame_stride=1, max_video_frames=args.num_accum,
    )[: args.num_accum]
    n = len(ego_sq)
    ego_calib = load_ego_calib(args.traj_dir, target_size=S)
    poses = [get_ego_world_pose(ego_calib, i) for i in range(n)]

    # Rectify each fisheye ego frame -> sensor-aligned pinhole, then Pi3X (pinhole
    # assumption now valid). Ingest in SENSOR frame: T_world_cam = T_world_ego (no R).
    rect = [Image.fromarray(rectify_fisheye_to_pinhole(np.array(ego_sq[i]), ego_calib.intrinsics,
            out_size=S, fov_deg=args.fov_deg)[0]) for i in range(n)]
    print(json.dumps({"event": "pi3x_start", "frames": n}), flush=True)
    depth, Ks, hw = run_pi3x(rect, args.pi3_pixel_limit, args.pi3_conf_threshold, device)
    print(json.dumps({"event": "pi3x_done"}), flush=True)

    ego_np, ego_gray = [], []
    for i in range(n):
        ph, pw = hw[i]
        rgb = np.array(rect[i].resize((pw, ph), Image.BILINEAR), dtype=np.uint8)
        ego_np.append(rgb)
        ego_gray.append(np.asarray(Image.fromarray(rgb).convert("L")))

    mem_A = KeyframeMemory(args.voxel_size, recency_voxelize=True)   # no dynamic mask
    mem_C = KeyframeMemory(args.voxel_size, recency_voxelize=True)   # dynamic mask

    # snapshots of coverage/render at the FIXED early pose (frame 0) as we accumulate
    snap_at = [max(1, n // 4), max(2, n // 2), max(3, 3 * n // 4), n]
    revisit_A, revisit_C = [], []
    cov_curve_A, cov_curve_C = [], []

    for i in range(n):
        ref = ego_gray[i - 1] if i > 0 else ego_gray[min(1, n - 1)]
        dyn = motion_mask(ref, ego_gray[i], thresh=args.motion_thresh)
        T_cam = poses[i]  # rectification is sensor-aligned -> no extra rotation
        mem_A.add_frame(depth[i], ego_np[i], Ks[i], T_cam, timestamp=i, dynamic_mask=None, source=SOURCE_EGO)
        mem_C.add_frame(depth[i], ego_np[i], Ks[i], T_cam, timestamp=i, dynamic_mask=dyn, source=SOURCE_EGO)
        if (i + 1) in snap_at:
            wA, mA, _ = mem_A.render_to_ego(poses[0], ego_calib.intrinsics, H, W)
            wC, mC, _ = mem_C.render_to_ego(poses[0], ego_calib.intrinsics, H, W)
            revisit_A.append(np.array(wA)); revisit_C.append(np.array(wC))
            cov_curve_A.append(round(float(np.array(mA).mean() / 255.0), 3))
            cov_curve_C.append(round(float(np.array(mC).mean() / 255.0), 3))

    # --- Round-trip gate: render full memory at each of a few poses, compare to GT ego ---
    gt_resized = [np.array(ego_frames[i]) for i in range(n)]
    rt = []
    rt_panels = []
    for j in [0, n // 2, n - 1]:
        wj, mj, _ = mem_A.render_to_ego(poses[j], ego_calib.intrinsics, H, W)
        wj = np.array(wj)
        l1 = masked_l1(wj, gt_resized[j], mj)
        cov = float(np.array(mj).mean() / 255.0)
        rt.append({"frame": j, "masked_l1": round(l1, 2) if l1 is not None else None,
                   "coverage": round(cov, 3)})
        rt_panels.append(np.concatenate([gt_resized[j], wj], axis=1))  # GT | rendered
    imageio.imwrite(str(out / "roundtrip_gt_vs_render.png"), np.concatenate(rt_panels, axis=0))

    # --- revisit videos + final ghost side-by-side (A no-mask | C mask) ---
    for name, frames in [("revisit_A_nomask", revisit_A), ("revisit_C_mask", revisit_C)]:
        with imageio.get_writer(str(out / f"{name}.mp4"), fps=2, codec="libx264", macro_block_size=1) as w:
            for fr in frames:
                w.append_data(fr)
    imageio.imwrite(str(out / "revisit_final_A_vs_C.png"),
                    np.concatenate([revisit_A[-1], revisit_C[-1]], axis=1))

    # revisit temporal consistency: diff between consecutive accumulation snapshots
    def consec_diff(frames):
        if len(frames) < 2:
            return 0.0
        v = np.stack([f.astype(np.float32) for f in frames])
        return round(float(np.abs(np.diff(v, axis=0)).mean()), 3)

    print(json.dumps({
        "event": "revisit_done",
        "num_frames": n,
        "roundtrip": rt,
        "fixed_pose0_coverage_growth": {"snap_frames": snap_at, "A_nomask": cov_curve_A, "C_mask": cov_curve_C},
        "revisit_consec_diff": {"A_nomask": consec_diff(revisit_A), "C_mask": consec_diff(revisit_C)},
        "points": {"A_nomask": int(len(mem_A.xyz_world)), "C_mask": int(len(mem_C.xyz_world))},
        "interpretation": "roundtrip masked_l1 LOW = ingestion/scale correct. coverage_growth "
                          "INCREASING = accumulation densifies pose-0 view (impossible with static exo). "
                          "C consec_diff <= A and C cleaner = dynamic mask removes ghosts.",
        "outputs": ["roundtrip_gt_vs_render.png", "revisit_A_nomask.mp4",
                    "revisit_C_mask.mp4", "revisit_final_A_vs_C.png"],
    }), flush=True)


if __name__ == "__main__":
    main()
