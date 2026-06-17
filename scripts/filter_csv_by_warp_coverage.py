#!/usr/bin/env python3
"""
Filter a training CSV by warp coverage — two methods:

  --method pose_only  Fast: uses camera poses only (no depth/video).
                      Samples a grid of exo pixels, unprojects at a fixed depth,
                      transforms to ego coords, and counts the fraction that land
                      inside the ego image.  Runs in seconds per take.

  --method pi3x       Standard: loads 3 video frames (start / mid / end),
                      runs Pi3X depth estimation, computes actual pixel coverage
                      via Z-buffer splatting.  Same logic as training-time retry.
                      Accurate but slow (~30 s per take depending on GPU).

Both methods write a CSV with an added 'coverage' column and keep only rows
where coverage >= --min_coverage.

Usage:
    # Fast pre-filter, then refine with pi3x if needed
    python scripts/filter_csv_by_warp_coverage.py \\
        --input  data/training/cooking_exo_ego_train_full.csv \\
        --output data/training/cooking_exo_ego_train_filtered.csv \\
        --min_coverage 0.10 \\
        --method pose_only

    python scripts/filter_csv_by_warp_coverage.py \\
        --input  data/training/cooking_exo_ego_train_full.csv \\
        --output data/training/cooking_exo_ego_train_filtered.csv \\
        --min_coverage 0.15 \\
        --method pi3x
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from warp_as_history_rfm.cross_view_warp import (
    load_exo_calib,
    load_ego_calib,
    get_ego_world_pose,
    project_fisheye_radtan,
    unproject_kannala,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _se3_inverse(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    Ri = R.T
    T_inv = np.eye(4, dtype=T.dtype)
    T_inv[:3, :3] = Ri
    T_inv[:3, 3] = -Ri @ t
    return T_inv


def _sample_frame_indices(n_frames: int, n_check: int = 3) -> list[int]:
    """Return n_check evenly-spaced frame indices across [0, n_frames)."""
    if n_frames <= 1:
        return [0]
    return [int(round(i * (n_frames - 1) / (n_check - 1))) for i in range(n_check)]


# ---------------------------------------------------------------------------
# Method C: pose-only (no depth, no video)
# ---------------------------------------------------------------------------

def _pose_only_coverage(
    exo_calib,
    ego_calib,
    frame_idx: int,
    target_size: int,
    fixed_depth: float,
    n_grid: int,
) -> float:
    """
    Estimate warp coverage using camera geometry only.

    Samples a regular grid of exo pixels, unprojects them at `fixed_depth`,
    transforms to ego cam coords, projects with the ego fisheye model, and
    returns the fraction of grid points that land within the ego image.
    """
    T_world_ego = get_ego_world_pose(ego_calib, frame_idx)
    T_ego_world = _se3_inverse(T_world_ego)
    T_ego_exo = T_ego_world @ exo_calib.T_world_cam

    # Sample a regular grid on the exo image at target_size resolution
    xs = np.linspace(0, target_size - 1, n_grid)
    ys = np.linspace(0, target_size - 1, n_grid)
    u_grid, v_grid = np.meshgrid(xs, ys)
    u_flat = u_grid.ravel().astype(np.float64)
    v_flat = v_grid.ravel().astype(np.float64)
    depth_flat = np.full_like(u_flat, fixed_depth)

    # Unproject with KannalaBrandtK3
    pts_exo = unproject_kannala(u_flat, v_flat, depth_flat, exo_calib.intrinsics)  # (N, 3)

    # Transform to ego cam frame
    pts_h = np.concatenate([pts_exo, np.ones((len(pts_exo), 1))], axis=-1)
    pts_ego = (T_ego_exo @ pts_h.T).T[:, :3]

    # Project with ego fisheye model
    u_ego, v_ego, valid = project_fisheye_radtan(pts_ego, ego_calib.intrinsics)

    in_bounds = (
        valid
        & (u_ego >= 0) & (u_ego < target_size)
        & (v_ego >= 0) & (v_ego < target_size)
    )
    return float(in_bounds.sum()) / float(len(in_bounds))


def compute_coverage_pose_only(
    row: dict,
    n_check: int,
    target_size: int,
    fixed_depth: float,
    n_grid: int,
) -> float:
    traj_dir = Path(row["traj_dir"])
    cam_uid = row.get("cam_uid", "cam01")

    try:
        exo_calib = load_exo_calib(traj_dir, cam_uid=cam_uid, target_size=target_size)
        ego_calib = load_ego_calib(traj_dir, target_size=target_size)
    except Exception as e:
        print(f"  [WARN] calib load failed: {e}", flush=True)
        return 0.0

    n_frames = len(ego_calib.frame_timestamps_us)
    frame_idxs = _sample_frame_indices(n_frames, n_check)

    vals = []
    for fi in frame_idxs:
        try:
            c = _pose_only_coverage(
                exo_calib, ego_calib, fi, target_size, fixed_depth, n_grid
            )
            vals.append(c)
        except Exception as e:
            print(f"  [WARN] frame {fi} failed: {e}", flush=True)
    return float(np.mean(vals)) if vals else 0.0


# ---------------------------------------------------------------------------
# Method B: Pi3X depth-based (accurate)
# ---------------------------------------------------------------------------

def _load_frame_cv2(video_path: str, frame_idx: int, size: int):
    """Load a single frame from a video file, resized to size×size."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb).resize((size, size), Image.BILINEAR)
    return img


def _pi3x_coverage_single(
    exo_frame_pil,
    depth_map: np.ndarray,
    pi3x_K: np.ndarray,
    pi3x_h: int,
    pi3x_w: int,
    T_world_exo: np.ndarray,
    T_world_ego: np.ndarray,
    ego_intr,
    target_h: int,
    target_w: int,
) -> float:
    """Compute warp coverage for one frame using Pi3X depth (same logic as exo_ego_data.py)."""
    from PIL import Image as PILImage
    import numpy as np

    # Resize exo frame to Pi3X resolution for color sampling
    exo_np = np.array(exo_frame_pil.resize((pi3x_w, pi3x_h), PILImage.BILINEAR), dtype=np.uint8)

    # Unproject via pinhole (Pi3X internal model)
    ys, xs = np.mgrid[0:pi3x_h, 0:pi3x_w]
    x_norm = (xs.ravel().astype(np.float64) - pi3x_K[0, 2]) / pi3x_K[0, 0]
    y_norm = (ys.ravel().astype(np.float64) - pi3x_K[1, 2]) / pi3x_K[1, 1]
    z_flat = depth_map.ravel().astype(np.float64)
    pts_exo = np.stack([x_norm * z_flat, y_norm * z_flat, z_flat], axis=-1)

    valid = (pts_exo[:, 2] > 0.01) & np.isfinite(pts_exo).all(axis=-1)
    pts_exo_v = pts_exo[valid]

    T_ego_world = _se3_inverse(T_world_ego)
    T_ego_exo = T_ego_world @ T_world_exo
    pts_h = np.concatenate([pts_exo_v, np.ones((len(pts_exo_v), 1))], axis=-1)
    pts_ego = (T_ego_exo @ pts_h.T).T[:, :3]

    u_ego, v_ego, proj_valid = project_fisheye_radtan(pts_ego, ego_intr)

    render_sq = target_h
    u_ego_i = np.round(u_ego).astype(np.int32)
    v_ego_i = np.round(v_ego).astype(np.int32)
    in_bounds = (
        proj_valid
        & (u_ego_i >= 0) & (u_ego_i < render_sq)
        & (v_ego_i >= 0) & (v_ego_i < render_sq)
    )

    u_dst = (render_sq - 1 - v_ego_i)[in_bounds]
    v_dst = u_ego_i[in_bounds]

    lin_dst = v_dst.astype(np.int64) * render_sq + u_dst.astype(np.int64)
    mask_flat = np.zeros(render_sq * render_sq, dtype=np.uint8)
    mask_flat[lin_dst] = 255
    return float(mask_flat.mean()) / 255.0


def compute_coverage_pi3x(
    row: dict,
    renderer,
    device,
    n_check: int,
    target_size: int,
) -> float:
    import torch
    from warp_as_history_rfm.training.data import online_pil_to_tensor

    traj_dir = Path(row["traj_dir"])
    cam_uid = row.get("cam_uid", "cam01")
    exo_path = row["exo_video"]

    try:
        exo_calib = load_exo_calib(traj_dir, cam_uid=cam_uid, target_size=target_size)
        ego_calib = load_ego_calib(traj_dir, target_size=target_size)
    except Exception as e:
        print(f"  [WARN] calib load failed: {e}", flush=True)
        return 0.0

    import cv2
    cap = cv2.VideoCapture(exo_path)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n_frames < 1:
        return 0.0

    frame_idxs = _sample_frame_indices(n_frames, n_check)

    # Load the frames
    exo_frames = []
    for fi in frame_idxs:
        img = _load_frame_cv2(exo_path, fi, target_size)
        if img is None:
            return 0.0
        exo_frames.append(img)

    # Run Pi3X on all frames at once
    try:
        exo_tensors = [online_pil_to_tensor(f).unsqueeze(0) for f in exo_frames]
        geometry = renderer.estimate_keyframe_geometry(exo_tensors, device=device)
    except Exception as e:
        print(f"  [WARN] Pi3X failed: {e}", flush=True)
        return 0.0

    kf_geoms = geometry["keyframe_geometries"]

    vals = []
    for i, fi in enumerate(frame_idxs):
        g = kf_geoms[i]
        depth_map = np.asarray(g["depth_map"], dtype=np.float32)
        pi3x_K = np.asarray(g["intrinsic"], dtype=np.float64)
        pi3x_h = int(g["render_height"])
        pi3x_w = int(g["render_width"])

        T_world_ego = get_ego_world_pose(ego_calib, fi)
        try:
            c = _pi3x_coverage_single(
                exo_frames[i], depth_map, pi3x_K, pi3x_h, pi3x_w,
                exo_calib.T_world_cam, T_world_ego,
                ego_calib.intrinsics, target_size, target_size,
            )
            vals.append(c)
        except Exception as e:
            print(f"  [WARN] frame {fi} warp failed: {e}", flush=True)

    return float(np.mean(vals)) if vals else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path (streamed; supports resume)")
    parser.add_argument("--min_coverage", type=float, default=0.10,
                        help="Minimum average coverage to keep a row (default 0.10)")
    parser.add_argument("--method", choices=["pose_only", "pi3x"], default="pose_only",
                        help="Coverage estimation method (default: pose_only)")
    parser.add_argument("--n_check", type=int, default=3,
                        help="Number of frames to sample per take (default 3: start/mid/end)")
    parser.add_argument("--target_size", type=int, default=448,
                        help="Image resolution used for calibration scaling (default 448)")
    # pose_only options
    parser.add_argument("--fixed_depth", type=float, default=3.0,
                        help="[pose_only] Fixed depth (metres) for grid unprojection (default 3.0)")
    parser.add_argument("--n_grid", type=int, default=20,
                        help="[pose_only] Grid size N: samples N×N pixel positions (default 20)")
    # pi3x options
    parser.add_argument("--device", default="cuda", help="[pi3x] Torch device (default: cuda)")
    parser.add_argument("--pi3x_pixel_limit", type=int, default=255000,
                        help="[pi3x] Pi3X pixel limit (default 255000)")
    parser.add_argument("--write_all", action="store_true",
                        help="Write all rows with coverage column; don't filter by min_coverage")
    # multi-GPU sharding
    parser.add_argument("--shard", type=int, default=0,
                        help="This shard index (0-based, default 0)")
    parser.add_argument("--n_shards", type=int, default=1,
                        help="Total number of shards for parallel multi-GPU runs (default 1)")
    return parser.parse_args()


def _load_done(output_path: Path) -> set[tuple[str, str]]:
    """Return set of (take_name, cam_uid) already written to output_path."""
    done = set()
    if not output_path.exists():
        return done
    try:
        with open(output_path, newline="") as f:
            for row in csv.DictReader(f):
                if "coverage" in row:
                    done.add((row.get("take_name", ""), row.get("cam_uid", "")))
    except Exception:
        pass
    return done


def main():
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = REPO_ROOT / input_path
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_path, newline="") as f:
        reader = csv.DictReader(f)
        all_rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    # Apply shard split
    shard_rows = [r for i, r in enumerate(all_rows) if i % args.n_shards == args.shard]
    print(f"Loaded {len(all_rows)} rows from {input_path}", flush=True)
    print(f"Shard {args.shard}/{args.n_shards}: {len(shard_rows)} rows to process", flush=True)
    print(f"Method: {args.method}  |  min_coverage: {args.min_coverage}  |  n_check: {args.n_check}", flush=True)

    # Resume: skip rows already in output
    done = _load_done(output_path)
    if done:
        print(f"Resuming: {len(done)} rows already done, skipping.", flush=True)

    renderer = None
    device = None
    if args.method == "pi3x":
        import torch
        from warp_as_history_rfm.camera_warp import Pi3XWarpRenderer, Pi3XWarpRendererConfig
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        cfg = Pi3XWarpRendererConfig(pi3_pixel_limit=args.pi3x_pixel_limit)
        print(f"Loading Pi3X model on {device}...", flush=True)
        renderer = Pi3XWarpRenderer(cfg)

    out_fieldnames = fieldnames + (["coverage"] if "coverage" not in fieldnames else [])

    # Stream output: append mode when resuming, write mode otherwise
    file_mode = "a" if done else "w"
    out_f = open(output_path, file_mode, newline="")
    writer = csv.DictWriter(out_f, fieldnames=out_fieldnames)
    if file_mode == "w":
        writer.writeheader()

    n_kept = n_dropped = n_skipped = 0

    for idx, row in enumerate(shard_rows):
        take = row.get("take_name", f"row_{idx}")
        cam  = row.get("cam_uid", "")
        key  = (take, cam)

        if key in done:
            n_skipped += 1
            continue

        print(f"[{idx+1}/{len(shard_rows)}] {take}  cam={cam}", end="  ", flush=True)

        if args.method == "pose_only":
            cov = compute_coverage_pose_only(
                row, args.n_check, args.target_size, args.fixed_depth, args.n_grid
            )
        else:
            cov = compute_coverage_pi3x(
                row, renderer, device, args.n_check, args.target_size
            )

        row["coverage"] = f"{cov:.4f}"
        print(f"coverage={cov:.3f}", flush=True)

        if args.write_all or cov >= args.min_coverage:
            writer.writerow(row)
            out_f.flush()
            n_kept += 1
        else:
            n_dropped += 1

    out_f.close()

    print(f"\nShard {args.shard} done.")
    print(f"  kept={n_kept}  dropped={n_dropped}  skipped(resume)={n_skipped}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
