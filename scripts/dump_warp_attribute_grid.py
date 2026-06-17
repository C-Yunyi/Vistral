#!/usr/bin/env python3
"""
C1 visual check: dump B0/B1/B2 exo->ego warp variants side by side.

For a few sampled timestamps of a multi-camera take, builds the cross-view
exo->ego warp coloring each splatted point by a different per-pixel attribute,
and saves a labeled comparison grid so the "warp geometry, not appearance"
hypothesis (C1) can be eyeballed BEFORE any training:

    [ GT ego | B0 RGB-warp | B1 pointmap | B1 normal | B2 no-warp ]

  B0  : current behavior -- splat exo RGB into the ego view (appearance warp).
        Holes + ghosting in disoccluded regions get baked into the latent.
  B1  : geometry-only warp -- splat the SAME points but colored by their
        ego-frame 3D coordinate (pointmap) or surface normal. Identical
        coverage/holes to B0, but zero exo texture leaks through.
  B2  : no-history reference (empty) -- the lower-bound training condition.

This reuses the exact warp math from infer_exo_to_ego_multicam.py
(_cross_view_warp_with_depth): only the per-point COLOR source is swapped,
the projection / Z-buffer / fusion are untouched. It therefore doubles as the
reference for where the trained C1 flag should live (cross_view_warp).

Run on 1 GPU. Output PNGs land in --out_dir.

Example:
  python scripts/dump_warp_attribute_grid.py \
    --exo_video  .../takes/<take>/frame_aligned_videos/downscaled/448/cam01.mp4 \
    --ego_video  .../takes/<take>/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
    --traj_dir   .../takes/<take>/trajectory \
    --frames 100,300,500 --max_cameras 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from infer_exo_to_ego_multicam import (  # noqa: E402
    _fuse_multicam_warps,
    discover_cameras,
)
from warp_as_history_rfm.training.data import load_online_video_frames, online_pil_to_tensor  # noqa: E402
from warp_as_history_rfm.training.exo_ego_data import _unproject_pinhole, _se3_inverse_np  # noqa: E402
from warp_as_history_rfm.cross_view_warp import (  # noqa: E402
    load_exo_calib, load_ego_calib, get_ego_world_pose, project_fisheye_radtan,
)
from warp_as_history_rfm.camera_warp import (  # noqa: E402
    Pi3XWarpRenderer, Pi3XWarpRendererConfig, _points_to_normals_np,
    CAMERA_CONTROL_PI3_PIXEL_LIMIT,
)

ATTRIBUTES = ("rgb", "pointmap", "normal")


# ---------------------------------------------------------------------------
# Geometry-color encoding (scattered points -> uint8), shared with C1 intent
# ---------------------------------------------------------------------------
def _robust_bounds(points_list: list[np.ndarray], pct: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel robust [lo, hi] over all valid points (shared across cameras)."""
    flat = [p for p in points_list if p is not None and len(p)]
    if not flat:
        return np.zeros(3, np.float32), np.ones(3, np.float32)
    allp = np.concatenate(flat, axis=0).astype(np.float32)
    lo = np.percentile(allp, pct, axis=0).astype(np.float32)
    hi = np.percentile(allp, 100.0 - pct, axis=0).astype(np.float32)
    span = hi - lo
    hi = np.where(span < 1e-6, lo + 1.0, hi).astype(np.float32)
    return lo, hi


def _points_to_u8(points: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    lo, hi = bounds
    norm = np.clip((points - lo) / (hi - lo), 0.0, 1.0)
    return np.rint(norm * 255.0).astype(np.uint8)


def _normals_to_u8(normals: np.ndarray) -> np.ndarray:
    return np.rint((np.clip(normals, -1.0, 1.0) * 0.5 + 0.5) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# One cross-view projection (attribute-independent), mirrors
# _cross_view_warp_with_depth. We split projection from coloring so all three
# attributes share identical geometry / coverage / Z-buffer ordering.
# ---------------------------------------------------------------------------
def _project_exo_to_ego(
    exo_frame_pil: Image.Image,
    depth_map: np.ndarray,
    pi3x_K: np.ndarray,
    pi3x_h: int,
    pi3x_w: int,
    T_world_exo: np.ndarray,
    T_world_ego: np.ndarray,
    ego_intr,
    target_h: int,
    target_w: int,
) -> dict | None:
    render_sq = target_h
    exo_np = np.array(exo_frame_pil.resize((pi3x_w, pi3x_h), Image.BILINEAR), dtype=np.uint8)

    pts_exo = _unproject_pinhole(depth_map, pi3x_K)  # (H*W, 3) in exo-cam frame
    valid = (pts_exo[:, 2] > 0.01) & np.isfinite(pts_exo).all(axis=-1)
    pts_exo_v = pts_exo[valid].astype(np.float64)

    T_ego_world = _se3_inverse_np(T_world_ego)
    T_ego_exo = T_ego_world @ T_world_exo
    pts_h = np.concatenate([pts_exo_v, np.ones((len(pts_exo_v), 1))], axis=-1)
    pts_ego = (T_ego_exo @ pts_h.T).T[:, :3]  # (N, 3) ego-cam frame

    u_ego, v_ego, proj_valid = project_fisheye_radtan(pts_ego, ego_intr)

    flat_idx = np.where(valid)[0]
    u_src = (flat_idx % pi3x_w).astype(np.int32)
    v_src = (flat_idx // pi3x_w).astype(np.int32)

    u_ego_i = np.round(u_ego).astype(np.int32)
    v_ego_i = np.round(v_ego).astype(np.int32)
    in_bounds = (
        proj_valid
        & (u_ego_i >= 0) & (u_ego_i < render_sq)
        & (v_ego_i >= 0) & (v_ego_i < render_sq)
    )
    if not np.any(in_bounds):
        return None

    # Aria 90 deg CW rotation (identical to _cross_view_warp_with_depth)
    u_dst = (render_sq - 1 - v_ego_i)[in_bounds]
    v_dst = u_ego_i[in_bounds]
    depth_dst = pts_ego[in_bounds, 2].astype(np.float32)
    order = np.argsort(depth_dst)[::-1]  # far-first so near wins (last write)
    lin_dst = (v_dst[order].astype(np.int64) * render_sq + u_dst[order].astype(np.int64))

    # per-point normals (exo depth point cloud), rotated into the ego frame
    pts_img = pts_exo.reshape(pi3x_h, pi3x_w, 3)
    valid_img = valid.reshape(pi3x_h, pi3x_w)
    normals_exo, _ = _points_to_normals_np(pts_img, valid_img)  # (h,w,3) exo frame
    normals_ego = normals_exo @ T_ego_exo[:3, :3].T  # rotate to ego frame

    return {
        "render_sq": render_sq,
        "target_h": target_h,
        "target_w": target_w,
        "order": order,
        "lin_dst": lin_dst,
        "depth_ord": depth_dst[order],
        "u_src_f": u_src[in_bounds][order],
        "v_src_f": v_src[in_bounds][order],
        "pts_ego_inb": pts_ego[in_bounds][order].astype(np.float32),
        "exo_np": exo_np,
        "normals_ego": normals_ego,
    }


def _colorize(proj: dict, attribute: str, bounds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Produce (color,mask,depth) ego buffers for the requested attribute."""
    render_sq = proj["render_sq"]
    target_h, target_w = proj["target_h"], proj["target_w"]

    if attribute == "rgb":
        colors_ord = proj["exo_np"][proj["v_src_f"], proj["u_src_f"]]
    elif attribute == "pointmap":
        colors_ord = _points_to_u8(proj["pts_ego_inb"], bounds)
    elif attribute == "normal":
        n = proj["normals_ego"][proj["v_src_f"], proj["u_src_f"]]
        colors_ord = _normals_to_u8(n)
    else:
        raise ValueError(f"unknown attribute {attribute!r}")

    warped_flat = np.zeros((render_sq * render_sq, 3), dtype=np.uint8)
    warped_flat[proj["lin_dst"]] = colors_ord
    depth_flat = np.full(render_sq * render_sq, np.inf, dtype=np.float32)
    depth_flat[proj["lin_dst"]] = proj["depth_ord"]
    mask_flat = np.zeros(render_sq * render_sq, dtype=np.uint8)
    mask_flat[proj["lin_dst"]] = 255

    warped_sq = warped_flat.reshape(render_sq, render_sq, 3)
    depth_sq = depth_flat.reshape(render_sq, render_sq)
    mask_sq = mask_flat.reshape(render_sq, render_sq)

    if target_w != render_sq:
        warped_np = np.array(Image.fromarray(warped_sq).resize((target_w, target_h), Image.BILINEAR), np.uint8)
        mask_np = np.array(Image.fromarray(mask_sq).resize((target_w, target_h), Image.NEAREST), np.uint8)
        depth_np = np.array(Image.fromarray(depth_sq).resize((target_w, target_h), Image.NEAREST), np.float32)
    else:
        warped_np, mask_np, depth_np = warped_sq, mask_sq, depth_sq
    return warped_np, mask_np, depth_np


def _label(img_np: np.ndarray, text: str) -> Image.Image:
    im = Image.fromarray(img_np.astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 16], fill=(0, 0, 0))
    d.text((3, 2), text, fill=(255, 255, 0))
    return im


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exo_video", required=True, type=Path,
                    help="One exo camera video (siblings auto-discovered for multicam).")
    ap.add_argument("--ego_video", required=True, type=Path)
    ap.add_argument("--traj_dir", required=True, type=Path)
    ap.add_argument("--cam_uids", default="", help="Comma list to restrict cameras (default: all calibrated).")
    ap.add_argument("--frames", default="100,300,500", help="Absolute frame indices to sample.")
    ap.add_argument("--max_cameras", type=int, default=4)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--pi3_pixel_limit", type=int, default=CAMERA_CONTROL_PI3_PIXEL_LIMIT)
    ap.add_argument("--pi3_conf_threshold", type=float, default=0.1)
    ap.add_argument("--out_dir", type=Path, default=REPO_ROOT / "runs" / "warp_attribute_grid")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def main():
    args = parse_args()
    H, W = args.height, args.width
    device = torch.device(args.device)
    frame_idxs = [int(x) for x in args.frames.split(",") if x.strip() != ""]
    max_idx = max(frame_idxs)
    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cam_filter = [c.strip() for c in args.cam_uids.split(",") if c.strip()] or None
    cameras = discover_cameras(args.traj_dir, args.exo_video, cam_filter)[: args.max_cameras]
    if not cameras:
        raise ValueError(f"No calibrated cameras with video found in {args.traj_dir}")
    print(json.dumps({"event": "cameras", "cam_uids": [c for c, _ in cameras]}), flush=True)

    # Load frames / calib once.
    cam_frames = {uid: load_online_video_frames(str(p), height=H, width=W,
                                                frame_stride=1, max_video_frames=max_idx + 1)
                  for uid, p in cameras}
    ego_frames = load_online_video_frames(str(args.ego_video), height=H, width=W,
                                          frame_stride=1, max_video_frames=max_idx + 1)
    cam_calibs = {uid: load_exo_calib(args.traj_dir, cam_uid=uid, target_size=H) for uid, _ in cameras}
    ego_calib = load_ego_calib(args.traj_dir, target_size=H)

    # One persistent Pi3X renderer (reused across all cams/frames).
    renderer = Pi3XWarpRenderer(Pi3XWarpRendererConfig(
        pi3_pixel_limit=args.pi3_pixel_limit, conf_threshold=args.pi3_conf_threshold,
    ))

    def pi3x_depth(frame_pil):
        geom = renderer.estimate_keyframe_geometry([online_pil_to_tensor(frame_pil).unsqueeze(0)], device=device)
        g = geom["keyframe_geometries"][0]
        return (np.asarray(g["depth_map"], np.float32),
                np.asarray(g["intrinsic"], np.float64),
                int(g["render_height"]), int(g["render_width"]))

    black = np.zeros((H, W, 3), dtype=np.uint8)

    for fi in frame_idxs:
        if fi >= len(ego_frames) or any(fi >= len(cam_frames[u]) for u, _ in cameras):
            print(json.dumps({"event": "skip_frame_oob", "frame": fi}), flush=True)
            continue
        T_world_ego = get_ego_world_pose(ego_calib, fi)

        # Pass 1: project every camera once; collect ego points for shared bounds.
        projs = []
        for uid, _ in cameras:
            depth_map, K, ph, pw = pi3x_depth(cam_frames[uid][fi])
            proj = _project_exo_to_ego(
                exo_frame_pil=cam_frames[uid][fi], depth_map=depth_map, pi3x_K=K,
                pi3x_h=ph, pi3x_w=pw, T_world_exo=cam_calibs[uid].T_world_cam,
                T_world_ego=T_world_ego, ego_intr=ego_calib.intrinsics, target_h=H, target_w=W,
            )
            if proj is not None:
                projs.append(proj)
        if not projs:
            print(json.dumps({"event": "skip_frame_no_proj", "frame": fi}), flush=True)
            continue
        bounds = _robust_bounds([p["pts_ego_inb"] for p in projs])

        # Pass 2: colorize + fuse per attribute.
        panels = [_label(np.array(ego_frames[fi].resize((W, H)), np.uint8), f"GT ego f{fi}")]
        labels = {"rgb": "B0 RGB-warp", "pointmap": "B1 pointmap", "normal": "B1 normal"}
        covs = {}
        for attr in ATTRIBUTES:
            per_cam = [_colorize(p, attr, bounds) for p in projs]
            fused_color, fused_mask = _fuse_multicam_warps(per_cam)
            covs[attr] = round(float(fused_mask.mean() / 255.0), 3)
            panels.append(_label(fused_color, labels[attr]))
        panels.append(_label(black, "B2 no-warp"))

        grid = np.concatenate([np.array(p) for p in panels], axis=1)
        out_path = out_dir / f"warp_attr_grid_f{fi:06d}.png"
        Image.fromarray(grid).save(out_path)
        print(json.dumps({"event": "saved", "frame": fi, "path": str(out_path),
                          "coverage": covs}), flush=True)

    print(json.dumps({"event": "done", "out_dir": str(out_dir)}), flush=True)


if __name__ == "__main__":
    main()
