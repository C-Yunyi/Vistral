#!/usr/bin/env python3
"""
Multi-camera Exo→Ego inference.

Loads all available exo cameras for a take, computes Pi3X depth + cross-view
warp from EACH camera independently, then fuses into a single warp image via
depth-based Z-buffer (nearest point in ego-cam frame wins at each pixel).

Usage:
    python scripts/infer_exo_to_ego_multicam.py \
        --exo_video  /path/to/take/.../cam01.mp4 \
        --ego_video  /path/to/take/.../aria01_214-1.mp4 \
        --traj_dir   /path/to/take/trajectory \
        --lora_path  runs/exo_to_ego_lora_pi3x_cov15/lora_final.pt \
        --output     runs/infer_multicam/take_name/out.mp4

By default all cameras found in gopro_calibs.csv with existing video files are
used.  Pass --cam_uids cam01,cam02 to restrict to a subset.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import os
    os.environ.setdefault("XFORMERS_DISABLED", "1")
except Exception:
    pass


def _disable_optional_attn():
    try:
        import diffusers.utils.import_utils as m
        for attr in ("_xformers_available", "_flash_attn_available", "_flash_attn_3_available"):
            if hasattr(m, attr):
                setattr(m, attr, False)
    except Exception:
        pass
    try:
        import transformers.utils.import_utils as m
        for attr in ("is_flash_attn_2_available", "is_flash_attn_greater_or_equal",
                     "is_flash_attn_greater_or_equal_2_10"):
            if hasattr(m, attr):
                setattr(m, attr, lambda *a, **k: False)
    except Exception:
        pass


def _patch_helios_lora_mapping():
    try:
        from diffusers.loaders.peft import _SET_ADAPTER_SCALE_FN_MAPPING
        if "HeliosTransformer3DModel" not in _SET_ADAPTER_SCALE_FN_MAPPING:
            _SET_ADAPTER_SCALE_FN_MAPPING["HeliosTransformer3DModel"] = lambda model_cls, weights: weights
    except Exception:
        pass


_disable_optional_attn()
_patch_helios_lora_mapping()

import imageio.v2 as imageio

from warp_as_history_rfm.training.data import load_online_video_frames, online_pil_to_tensor
from warp_as_history_rfm.camera_warp import Pi3XWarpRenderer, Pi3XWarpRendererConfig, CAMERA_CONTROL_PI3_PIXEL_LIMIT
from warp_as_history_rfm.training.exo_ego_data import _unproject_pinhole, _se3_inverse_np
from warp_as_history_rfm.cross_view_warp import (
    load_exo_calib, load_ego_calib, get_ego_world_pose, project_fisheye_radtan,
)


# ---------------------------------------------------------------------------
# Cross-view warp with depth buffer output
# ---------------------------------------------------------------------------

def _cross_view_warp_with_depth(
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Same as _cross_view_warp_single but also returns a depth buffer.

    Returns:
        warped_np:  (target_h, target_w, 3) uint8 — splatted exo colors in ego view
        mask_np:    (target_h, target_w)    uint8 — 255 where splatted, 0 = hole
        depth_buf:  (target_h, target_w)    float32 — ego-cam Z-depth of winning point
                    (np.inf where no point was splatted)
    """
    render_sq = target_h
    exo_np = np.array(exo_frame_pil.resize((pi3x_w, pi3x_h), Image.BILINEAR), dtype=np.uint8)

    pts_exo = _unproject_pinhole(depth_map, pi3x_K)  # (H*W, 3)
    valid = (pts_exo[:, 2] > 0.01) & np.isfinite(pts_exo).all(axis=-1)
    pts_exo_v = pts_exo[valid].astype(np.float64)

    T_ego_world = _se3_inverse_np(T_world_ego)
    T_ego_exo = T_ego_world @ T_world_exo
    pts_h = np.concatenate([pts_exo_v, np.ones((len(pts_exo_v), 1))], axis=-1)
    pts_ego = (T_ego_exo @ pts_h.T).T[:, :3]  # (N, 3) in ego cam frame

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

    u_src_f = u_src[in_bounds]
    v_src_f = v_src[in_bounds]
    # Aria 90° CW rotation
    u_dst = (render_sq - 1 - v_ego_i)[in_bounds]
    v_dst = u_ego_i[in_bounds]
    depth_dst = pts_ego[in_bounds, 2].astype(np.float32)

    colors = exo_np[v_src_f, u_src_f]
    order = np.argsort(depth_dst)[::-1]  # far-first so near wins (last-write)

    lin_dst = v_dst[order].astype(np.int64) * render_sq + u_dst[order].astype(np.int64)
    colors_ord = colors[order]
    depth_ord = depth_dst[order]

    warped_flat = np.zeros((render_sq * render_sq, 3), dtype=np.uint8)
    warped_flat[lin_dst] = colors_ord

    depth_flat = np.full(render_sq * render_sq, np.inf, dtype=np.float32)
    depth_flat[lin_dst] = depth_ord  # near (smaller) overwrites far

    mask_flat = np.zeros(render_sq * render_sq, dtype=np.uint8)
    mask_flat[lin_dst] = 255

    warped_sq = warped_flat.reshape(render_sq, render_sq, 3)
    depth_sq = depth_flat.reshape(render_sq, render_sq)
    mask_sq = mask_flat.reshape(render_sq, render_sq)

    if target_w != render_sq:
        warped_pil = Image.fromarray(warped_sq).resize((target_w, target_h), Image.BILINEAR)
        mask_pil = Image.fromarray(mask_sq).resize((target_w, target_h), Image.NEAREST)
        depth_pil = Image.fromarray(depth_sq).resize((target_w, target_h), Image.NEAREST)
        warped_np = np.array(warped_pil, dtype=np.uint8)
        mask_np = np.array(mask_pil, dtype=np.uint8)
        depth_np = np.array(depth_pil, dtype=np.float32)
    else:
        warped_np, mask_np, depth_np = warped_sq, mask_sq, depth_sq

    return warped_np, mask_np, depth_np


def _fuse_multicam_warps(
    warp_results: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fuse warps from multiple cameras using depth-based Z-buffer.

    For each ego pixel, the camera whose 3D point is closest (smallest
    ego-cam Z-depth) wins.  Pixels with no coverage from any camera are black.

    Args:
        warp_results: list of (color_np (H,W,3), mask_np (H,W), depth_np (H,W))
    Returns:
        fused_color (H,W,3) uint8, fused_mask (H,W) uint8
    """
    H, W = warp_results[0][0].shape[:2]
    fused_color = np.zeros((H, W, 3), dtype=np.uint8)
    fused_depth = np.full((H, W), np.inf, dtype=np.float32)
    fused_mask = np.zeros((H, W), dtype=np.uint8)

    for color, mask, depth in warp_results:
        visible = mask > 0
        better = visible & (depth < fused_depth)
        fused_color[better] = color[better]
        fused_depth[better] = depth[better]
        fused_mask[better] = 255

    return fused_color, fused_mask


# ---------------------------------------------------------------------------
# Camera discovery
# ---------------------------------------------------------------------------

def discover_cameras(traj_dir: Path, exo_video_ref: Path, cam_uids_filter: list[str] | None) -> list[tuple[str, Path]]:
    """
    Return list of (cam_uid, video_path) for cameras that:
      - appear in gopro_calibs.csv (have calibration data)
      - have a corresponding video file in the same directory as exo_video_ref
      - are in cam_uids_filter (if provided)
    """
    calib_path = traj_dir / "gopro_calibs.csv"
    with open(calib_path, newline="") as f:
        reader = csv.DictReader(f)
        all_cam_uids = [row["cam_uid"] for row in reader]

    if cam_uids_filter:
        all_cam_uids = [c for c in all_cam_uids if c in cam_uids_filter]

    video_dir = exo_video_ref.parent
    result = []
    for uid in all_cam_uids:
        vid = video_dir / f"{uid}.mp4"
        if vid.exists():
            result.append((uid, vid))
        else:
            print(json.dumps({"event": "cam_missing_video", "cam_uid": uid, "path": str(vid)}), flush=True)

    return result


# ---------------------------------------------------------------------------
# Pi3X depth for one camera chunk
# ---------------------------------------------------------------------------

def _run_pi3x_chunk(exo_frames_chunk, args, device):
    renderer_cfg = Pi3XWarpRendererConfig(
        pi3_pixel_limit=args.pi3_pixel_limit,
        conf_threshold=args.pi3_conf_threshold,
    )
    renderer = Pi3XWarpRenderer(renderer_cfg)
    exo_tensors = [online_pil_to_tensor(f).unsqueeze(0) for f in exo_frames_chunk]
    geometry = renderer.estimate_keyframe_geometry(exo_tensors, device=device)
    renderer._pi3x_runtime = None
    kf_geoms = geometry["keyframe_geometries"]
    depth_maps = [np.asarray(g["depth_map"], dtype=np.float32) for g in kf_geoms]
    pi3x_Ks = [np.asarray(g["intrinsic"], dtype=np.float64) for g in kf_geoms]
    pi3x_hw = [(int(g["render_height"]), int(g["render_width"])) for g in kf_geoms]
    return depth_maps, pi3x_Ks, pi3x_hw


# ---------------------------------------------------------------------------
# Argument parsing & helpers
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exo_video", required=True, type=Path,
                        help="Path to one exo video (used to locate the video directory).")
    parser.add_argument("--ego_video", required=True, type=Path)
    parser.add_argument("--traj_dir", required=True, type=Path)
    parser.add_argument("--cam_uids", default=None,
                        help="Comma-separated camera IDs to use, e.g. cam01,cam02. "
                             "Default: all calibrated cameras with existing video files.")
    parser.add_argument("--lora_path", default="runs/exo_to_ego_lora_pi3x_cov15/lora_final.pt")
    parser.add_argument("--model_path", default="checkpoints/helios-distilled")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--num_frames", type=int, default=33)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pi3_pixel_limit", type=int, default=CAMERA_CONTROL_PI3_PIXEL_LIMIT)
    parser.add_argument("--pi3_conf_threshold", type=float, default=0.1)
    parser.add_argument("--frame_start", type=int, default=0)
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def resolve_path(p: str | Path) -> str:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.resolve())


def write_video(path: Path, frames: list[np.ndarray], fps: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)


def to_uint8(arr):
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 1) * 255 if arr.max() <= 1.0 else np.clip(arr, 0, 255)
        arr = arr.round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] in {1, 3, 4} and arr.shape[-1] not in {1, 3, 4}:
        arr = np.transpose(arr, (1, 2, 0))
    return arr[..., :3] if arr.shape[-1] == 4 else arr


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device(args.device)
    H, W = args.height, args.width
    N = args.num_frames
    num_chunks = max(1, args.num_chunks)

    output = args.output or (REPO_ROOT / "runs" / "infer_multicam_out.mp4")
    output = Path(output).expanduser()
    if not output.is_absolute():
        output = REPO_ROOT / output

    total_frames_needed = N * num_chunks + args.frame_start

    # -----------------------------------------------------------------------
    # 1. Discover cameras
    # -----------------------------------------------------------------------
    cam_filter = [c.strip() for c in args.cam_uids.split(",")] if args.cam_uids else None
    cameras = discover_cameras(args.traj_dir, args.exo_video, cam_filter)
    if not cameras:
        raise ValueError(f"No valid cameras found in {args.traj_dir}/gopro_calibs.csv")
    print(json.dumps({"event": "cameras_found",
                      "cam_uids": [c for c, _ in cameras],
                      "n_cameras": len(cameras)}), flush=True)

    # -----------------------------------------------------------------------
    # 2. Load frames for all cameras
    # -----------------------------------------------------------------------
    all_cam_frames: dict[str, list[Image.Image]] = {}
    for cam_uid, vid_path in cameras:
        print(json.dumps({"event": "load_exo_frames", "cam_uid": cam_uid,
                          "path": str(vid_path), "num_chunks": num_chunks}), flush=True)
        frames = load_online_video_frames(
            str(vid_path), height=H, width=W,
            frame_stride=1, max_video_frames=total_frames_needed,
        )
        frames = frames[args.frame_start:]
        all_cam_frames[cam_uid] = frames

    # Truncate num_chunks to shortest camera
    min_frames = min(len(f) for f in all_cam_frames.values())
    if min_frames < N * num_chunks:
        num_chunks = min_frames // N
        print(json.dumps({"event": "truncate_chunks", "available_chunks": num_chunks}), flush=True)
        if num_chunks == 0:
            raise ValueError(f"Videos too short: need {N} frames, got {min_frames}")

    # -----------------------------------------------------------------------
    # 3. Load ego frames
    # -----------------------------------------------------------------------
    all_ego_frames = load_online_video_frames(
        str(args.ego_video), height=H, width=W,
        frame_stride=1, max_video_frames=total_frames_needed,
    )
    all_ego_frames = all_ego_frames[args.frame_start:]

    # -----------------------------------------------------------------------
    # 4. Load calibrations for all cameras
    # -----------------------------------------------------------------------
    cam_calibs = {}
    for cam_uid, _ in cameras:
        calib = load_exo_calib(args.traj_dir, cam_uid=cam_uid, target_size=H)
        cam_calibs[cam_uid] = calib
    ego_calib = load_ego_calib(args.traj_dir, target_size=H)

    # -----------------------------------------------------------------------
    # 5. Load pipeline once
    # -----------------------------------------------------------------------
    from warp_as_history_rfm import WarpAsHistoryPipeline
    from warp_as_history_rfm.defaults import LORA_DISABLED_VALUES

    model_path = resolve_path(args.model_path)
    _raw_lora = args.lora_path.strip()
    lora_path = _raw_lora if _raw_lora.lower() in LORA_DISABLED_VALUES else resolve_path(_raw_lora)
    print(json.dumps({"event": "load_pipeline", "model": model_path, "lora": lora_path,
                      "n_cameras": len(cameras)}), flush=True)
    pipe = WarpAsHistoryPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device)

    prompt = "camctl23x. A person cooking in a kitchen, first-person egocentric view"

    def unwrap(r):
        v = r.frames if hasattr(r, "frames") else r
        if isinstance(v, np.ndarray):
            if v.ndim == 5: v = v[0]
            if v.ndim == 4: return [v[i] for i in range(v.shape[0])]
        if isinstance(v, (list, tuple)): return list(v)
        return [v]

    # -----------------------------------------------------------------------
    # 6. Loop over chunks
    # -----------------------------------------------------------------------
    all_gen_frames: list[np.ndarray] = []
    all_warp_frames: list[np.ndarray] = []
    all_gt_frames: list[np.ndarray] = []

    cond_image = None

    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * N
        chunk_abs = args.frame_start + chunk_start

        print(json.dumps({"event": "chunk_start", "chunk": chunk_idx,
                          "frame_range": [chunk_abs, chunk_abs + N - 1]}), flush=True)

        ego_chunk = all_ego_frames[chunk_start: chunk_start + N]

        # -------------------------------------------------------------------
        # Per-camera: Pi3X depth + warp with depth buffer
        # -------------------------------------------------------------------
        # For each frame index, collect (color, mask, depth) from each camera
        # shape: [cam_idx][frame_idx] → (color_np, mask_np, depth_np)
        cam_warp_results: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = []

        for cam_uid, _ in cameras:
            calib = cam_calibs[cam_uid]
            exo_chunk = all_cam_frames[cam_uid][chunk_start: chunk_start + N]

            print(json.dumps({"event": "pi3x_depth_start", "chunk": chunk_idx,
                              "cam_uid": cam_uid, "num_frames": len(exo_chunk)}), flush=True)
            depth_maps, pi3x_Ks, pi3x_hw = _run_pi3x_chunk(exo_chunk, args, device)
            print(json.dumps({"event": "pi3x_depth_done", "chunk": chunk_idx,
                              "cam_uid": cam_uid}), flush=True)

            frame_results = []
            for i in range(N):
                T_world_ego = get_ego_world_pose(ego_calib, chunk_abs + i)
                color_np, mask_np, depth_np = _cross_view_warp_with_depth(
                    exo_frame_pil=exo_chunk[i],
                    depth_map=depth_maps[i],
                    pi3x_K=pi3x_Ks[i],
                    pi3x_h=pi3x_hw[i][0],
                    pi3x_w=pi3x_hw[i][1],
                    T_world_exo=calib.T_world_cam,
                    T_world_ego=T_world_ego,
                    ego_intr=ego_calib.intrinsics,
                    target_h=H,
                    target_w=W,
                )
                frame_results.append((color_np, mask_np, depth_np))
            cam_warp_results.append(frame_results)

        # -------------------------------------------------------------------
        # Fuse warps across cameras (depth-based Z-buffer, per frame)
        # -------------------------------------------------------------------
        warp_frames_np: list[np.ndarray] = []
        mask_frames_np: list[np.ndarray] = []

        for i in range(N):
            per_cam = [cam_warp_results[c][i] for c in range(len(cameras))]
            fused_color, fused_mask = _fuse_multicam_warps(per_cam)
            warp_frames_np.append(fused_color)
            mask_frames_np.append(fused_mask)

        # Coverage stats
        mean_cov = float(np.mean([m.astype(np.float32).mean() / 255.0 for m in mask_frames_np]))
        print(json.dumps({"event": "multicam_warp_done", "chunk": chunk_idx,
                          "mean_coverage": round(mean_cov, 3)}), flush=True)

        # Conditioning image
        if cond_image is not None:
            first_frame = cond_image
        else:
            first_frame = ego_chunk[0]

        mask_frames_rgb = [np.stack([m, m, m], axis=-1) for m in mask_frames_np]

        generator = torch.Generator(device=device).manual_seed(args.seed + chunk_idx)
        result = pipe(
            prompt=prompt,
            image=first_frame.convert("RGB") if isinstance(first_frame, Image.Image) else Image.fromarray(first_frame),
            lora_path=lora_path,
            height=H,
            width=W,
            num_frames=N,
            generator=generator,
            output_type="np",
            warp_video=warp_frames_np,
            warp_visibility_mask=mask_frames_rgb,
            add_noise_to_warp_latents=False,
        )

        gen_frames_chunk = [to_uint8(f) for f in unwrap(result)]
        cond_image = Image.fromarray(gen_frames_chunk[-1])

        all_gen_frames.extend(gen_frames_chunk)
        all_warp_frames.extend(warp_frames_np)
        all_gt_frames.extend([np.array(f.convert("RGB"), dtype=np.uint8) for f in ego_chunk])

        print(json.dumps({"event": "chunk_done", "chunk": chunk_idx,
                          "total_gen_frames": len(all_gen_frames)}), flush=True)

    # -----------------------------------------------------------------------
    # 7. Save outputs
    # -----------------------------------------------------------------------
    stem = output.stem
    write_video(output, all_gen_frames, fps=args.fps)
    write_video(output.with_name(f"{stem}_warp.mp4"), all_warp_frames, fps=args.fps)
    write_video(output.with_name(f"{stem}_gt.mp4"), all_gt_frames, fps=args.fps)

    print(json.dumps({
        "event": "infer_done",
        "generated": str(output),
        "warp_conditioning": str(output.with_name(f"{stem}_warp.mp4")),
        "ground_truth": str(output.with_name(f"{stem}_gt.mp4")),
        "frames": len(all_gen_frames),
        "chunks": num_chunks,
        "n_cameras": len(cameras),
        "duration_sec": round(len(all_gen_frames) / args.fps, 1),
    }), flush=True)


if __name__ == "__main__":
    main()
