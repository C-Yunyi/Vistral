#!/usr/bin/env python
"""In-the-wild warp PREVIEW (no generation).

Given ONLY a third-person (exo) video, synthesize a virtual ego camera trajectory
and render the exo->ego warp, to check whether a synthetic-ego warp is plausible
before investing in the full generation path.

Pipeline:
  exo video --Pi3X--> per-frame depth + pinhole K
  virtual ego = exo camera moved forward along optical axis (+Z) by d = fwd_frac *
                median-depth, with an optional per-frame yaw sweep (head turn).
  ego fisheye intrinsics = borrowed from a real Aria traj_dir (default model).
  warp via _cross_view_warp_single(..., exo_intr=None [Pi3X pinhole],
                                   T_ego_exo_direct=synthetic relative pose).

Outputs <out>_warp.mp4 (and exo side-by-side). GPU required (Pi3X).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import imageio
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from warp_as_history_rfm.cross_view_warp import load_ego_calib
from warp_as_history_rfm.training.exo_ego_data import _cross_view_warp_single, _unproject_pinhole
from scripts.infer_exo_to_ego import _run_pi3x_chunk, write_video


def head_lookout_pose(depth_map, K, near_pct=25.0, far_pct=70.0, head_top_pct=15.0, nudge=0.05):
    """Place the virtual ego at the closest-foreground (person) head, looking toward
    the background (scene) centroid. Returns T_ego_exo (4x4). No detector needed:
    person = nearest depth cluster; head = its topmost rows; gaze = head->scene."""
    H, W = depth_map.shape
    pts = _unproject_pinhole(depth_map, K)            # (H*W, 3), exo cam frame (+Z fwd)
    d = pts[:, 2]
    valid = np.isfinite(pts).all(1) & (d > 0.01)
    dv = d[valid]
    near_thr = np.percentile(dv, near_pct)
    far_thr = np.percentile(dv, far_pct)
    vrow = (np.arange(H * W) // W).astype(np.float32)
    person = valid & (d <= near_thr)
    scene = valid & (d >= far_thr)
    if person.sum() < 50:
        person = valid & (d <= np.percentile(dv, 40))
    # head = topmost rows of the person cluster
    prow = vrow[person]
    top_cut = np.percentile(prow, head_top_pct)
    head_sel = person & (vrow <= top_cut)
    P_head = pts[head_sel].mean(0) if head_sel.sum() > 5 else pts[person].mean(0)
    C_scene = pts[scene].mean(0) if scene.sum() > 5 else pts[valid].mean(0)
    f = C_scene - P_head
    f = f / (np.linalg.norm(f) + 1e-8)
    P_cam = P_head + nudge * f                        # nudge forward off the body
    up_hint = np.array([0.0, -1.0, 0.0])             # image-up in cam frame
    x = np.cross(up_hint, f); x /= (np.linalg.norm(x) + 1e-8)
    y = np.cross(f, x)
    R_exo_ego = np.stack([x, y, f], axis=1)          # cols map ego->exo
    R = R_exo_ego.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ P_cam
    return T, float(P_head[2]), float(C_scene[2])


def read_video_frames(path, n, size_hw):
    import cv2
    cap = cv2.VideoCapture(str(path))
    H, W = size_hw
    out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f[:, :, ::-1], (W, H))
        out.append(Image.fromarray(f.astype(np.uint8)))
    cap.release()
    return out


def yaw_matrix(deg):
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    M = np.eye(4)
    M[0, 0] = c; M[0, 2] = s
    M[2, 0] = -s; M[2, 2] = c
    return M


def roll_matrix(deg):
    """Roll about the optical axis (Z) — cancels the baked-in Aria 90deg image
    rotation so the synthetic-ego warp comes out upright."""
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    M = np.eye(4)
    M[0, 0] = c; M[0, 1] = -s
    M[1, 0] = s; M[1, 1] = c
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exo_video", required=True, type=Path)
    ap.add_argument("--default_traj_dir", required=True, type=Path,
                    help="Any Aria take's trajectory dir — only its ego fisheye intrinsics are reused.")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--num_frames", type=int, default=9)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fwd_frac", type=float, default=0.3,
                    help="Virtual ego forward offset as a fraction of median scene depth.")
    ap.add_argument("--yaw_total_deg", type=float, default=20.0,
                    help="Total yaw sweep across the clip (0 = static virtual ego).")
    ap.add_argument("--roll_deg", type=float, default=0.0,
                    help="Roll about optical axis (usually 0; orientation fixed via --out_rot90).")
    ap.add_argument("--out_rot90", type=int, default=1,
                    help="Rotate the square warp by k*90deg CCW to cancel the baked-in Aria "
                         "90deg CW rotation (1 = upright). Applied on the square canvas.")
    ap.add_argument("--ego_mode", choices=["forward", "headout"], default="forward",
                    help="forward = exo moved forward (naive); headout = place ego at the "
                         "person's head looking toward the scene (first-person).")
    ap.add_argument("--fps", type=int, default=10)
    # Pi3X knobs (same defaults as infer)
    ap.add_argument("--pi3_pixel_limit", type=int, default=255000)
    ap.add_argument("--pi3_conf_threshold", type=float, default=0.0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    H, W = args.height, args.width

    exo_frames = read_video_frames(args.exo_video, args.num_frames, (H, W))
    n = len(exo_frames)
    print(json.dumps({"event": "frames_read", "n": n}), flush=True)

    # Pi3X exo-only: per-frame depth + pinhole intrinsics.
    depth_maps, pi3x_Ks, pi3x_hw = _run_pi3x_chunk(exo_frames, args, device)
    print(json.dumps({"event": "pi3x_done", "n": len(depth_maps),
                      "hw": list(pi3x_hw[0])}), flush=True)

    # Default ego fisheye intrinsics from a real Aria calib (poses unused).
    ego_calib = load_ego_calib(args.default_traj_dir, target_size=H)
    ego_intr = ego_calib.intrinsics

    warp_frames = []
    I4 = np.eye(4)
    for i in range(n):
        d = depth_maps[i]
        med = float(np.median(d[np.isfinite(d) & (d > 0)])) if np.any(d > 0) else 1.0
        fwd = args.fwd_frac * med
        yaw = (args.yaw_total_deg * (i / max(n - 1, 1))) - args.yaw_total_deg / 2.0
        if args.ego_mode == "headout":
            # place ego at the person's head, looking toward the scene; add yaw sweep
            T_head, zhead, zscene = head_lookout_pose(d, pi3x_Ks[i])
            T_ego_exo = (yaw_matrix(yaw) @ T_head)
        else:
            # naive: exo moved +fwd along optical axis (+Z), yaw-rotated.
            T_ego_exo = (roll_matrix(args.roll_deg) @ yaw_matrix(yaw)).copy()
            T_ego_exo[2, 3] = -fwd   # point coords shift back by fwd in ego frame
        warped, mask = _cross_view_warp_single(
            exo_frame_pil=exo_frames[i],
            depth_map=d,
            pi3x_K=pi3x_Ks[i],
            pi3x_h=pi3x_hw[i][0],
            pi3x_w=pi3x_hw[i][1],
            T_world_exo=I4,
            T_world_ego=I4,
            ego_intr=ego_intr,
            target_h=H,
            target_w=H,   # square canvas (no horizontal stretch)
            exo_intr=None,
            T_ego_exo_direct=T_ego_exo,
        )
        cov = float((np.array(mask) > 0).mean())
        wa = np.array(warped, dtype=np.uint8)
        if args.out_rot90:
            wa = np.ascontiguousarray(np.rot90(wa, k=args.out_rot90))
        warp_frames.append(wa)
        print(json.dumps({"event": "warp_frame", "i": i, "median_depth": round(med, 3),
                          "fwd": round(fwd, 3), "yaw": round(yaw, 1),
                          "coverage": round(cov, 3)}), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_video(args.out.with_name(f"{args.out.stem}_warp.mp4"), warp_frames, fps=args.fps)
    write_video(args.out.with_name(f"{args.out.stem}_exo.mp4"),
                [np.array(f, dtype=np.uint8) for f in exo_frames], fps=args.fps)
    print(json.dumps({"event": "done",
                      "warp": str(args.out.with_name(f"{args.out.stem}_warp.mp4"))}), flush=True)


if __name__ == "__main__":
    main()
