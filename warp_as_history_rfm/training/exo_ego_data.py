"""
Data loader for cross-view exo→ego training.

Replaces OnlineWarpTrainingCache: instead of warping ego frames geometrically
using Pi3X + ego camera motion, we:
  1. Run Pi3X on exo frames to get per-frame depth maps
  2. Use ground-truth Ego-Exo4D camera calibration (exo pose + Aria pose per frame)
  3. Cross-view warp: project exo depth+color into the Aria ego camera viewpoint
  4. Return warped exo frames as the `warp_frames` conditioning input

Interface mirrors OnlineWarpTrainingCache.sample_case() so the training loop
in train_exo_to_ego_lora.py needs minimal changes.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageEnhance

from warp_as_history_rfm.camera_warp import (
    Pi3XWarpRenderer,
    Pi3XWarpRendererConfig,
    center_crop_resize_first_frame,
    CAMERA_CONTROL_PI3_PIXEL_LIMIT,
    _points_to_normals_np,
)
from warp_as_history_rfm.cross_view_warp import (
    ExoCalib,
    EgoCalib,
    KannalaBrandtK3,
    load_exo_calib,
    load_exo_calib_for_size,
    load_ego_calib,
    get_ego_world_pose,
    project_fisheye_radtan,
    cross_view_warp_frame,
    unproject_kannala,
    scale_kannala_proportional,
)
from warp_as_history_rfm.training.data import (
    load_online_video_frames,
    online_pil_to_tensor,
)
from warp_as_history_rfm.training import core as opt
from warp_as_history_rfm.warp_latent import (
    zbuffer_backward_grid, backward_coords_to_gridsample, causal_rep_frames,
)
# NOTE: keyframe_memory imports helpers from THIS module, so import it lazily
# inside the memory methods below to avoid a circular import at module load.


# ---------------------------------------------------------------------------
# Dual-chunk history: select latent frames from the previous chunk via optical
# flow (ported from Warp-as-History). low=static background, high=action.
# ---------------------------------------------------------------------------
import cv2  # noqa: E402


def _optical_flow_magnitude(gray_i: np.ndarray, gray_j: np.ndarray) -> float:
    """Farneback dense optical flow magnitude between two grayscale frames."""
    flow = cv2.calcOpticalFlowFarneback(
        gray_i, gray_j, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    return float(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).mean())


def select_prev_chunk_latent_indices(ego_frames, vae_temporal_factor: int = 4,
                                     n_select: int = 4, mode: str = "mixed") -> list:
    """Pick n_select latent-frame indices from a prev-chunk ego video by optical
    flow magnitude per VAE latent segment. high=action, low=stable, mixed=random."""
    if mode == "mixed":
        mode = random.choice(["high", "low"])
    n_frames = len(ego_frames)
    n_latents = (n_frames - 1) // vae_temporal_factor + 1
    n_select = min(n_select, n_latents)
    grays = {}

    def get_gray(idx):
        idx = min(idx, n_frames - 1)
        if idx not in grays:
            grays[idx] = cv2.cvtColor(np.array(ego_frames[idx]), cv2.COLOR_RGB2GRAY)
        return grays[idx]

    seg_mags = []
    for k in range(n_latents):
        i = k * vae_temporal_factor
        j = min(i + vae_temporal_factor, n_frames - 1)
        seg_mags.append(0.0 if i == j else _optical_flow_magnitude(get_gray(i), get_gray(j)))
    if n_select >= n_latents:
        return list(range(n_latents))
    mags = np.array(seg_mags)
    chosen = np.argsort(mags)[::-1][:n_select] if mode == "high" else np.argsort(mags)[:n_select]
    return sorted(chosen.tolist())


def _train_memory_motion_mask(prev_gray, cur_gray, thresh=18, dilate=2):
    """Frame-diff dynamic mask (255=dynamic→exclude from long-term memory).

    Mirrors ``_memory_motion_mask`` in scripts/infer_exo_to_ego.py so the memory
    built at train time matches the one built autoregressively at inference.
    """
    if prev_gray.shape != cur_gray.shape:
        prev_gray = np.array(Image.fromarray(prev_gray).resize(
            (cur_gray.shape[1], cur_gray.shape[0]), Image.BILINEAR))
    m = (np.abs(cur_gray.astype(np.int16) - prev_gray.astype(np.int16)) > thresh).astype(np.uint8)
    try:
        from scipy.ndimage import maximum_filter
        m = maximum_filter(m, size=2 * dilate + 1)
    except Exception:
        pass
    return (m > 0).astype(np.uint8) * 255


# ---------------------------------------------------------------------------
# Pi3X pinhole unprojection (matches how Pi3X stores depth)
# ---------------------------------------------------------------------------

def augment_recent(pil_img: Image.Image, strength: float = 0.5) -> Image.Image:
    """Color jitter + Gaussian noise to simulate AR chain-inference drift on recent ref."""
    if strength <= 0:
        return pil_img
    img = pil_img
    if random.random() < 0.9:
        img = ImageEnhance.Brightness(img).enhance(1.0 + random.uniform(-0.20, 0.20) * strength)
    if random.random() < 0.9:
        img = ImageEnhance.Contrast(img).enhance(1.0 + random.uniform(-0.20, 0.20) * strength)
    if random.random() < 0.9:
        img = ImageEnhance.Color(img).enhance(1.0 + random.uniform(-0.30, 0.30) * strength)
    if random.random() < 0.8:
        arr = np.asarray(img, dtype=np.float32)
        sigma = random.uniform(2.0, 8.0) * strength
        arr = arr + np.random.randn(*arr.shape).astype(np.float32) * sigma
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
    return img


def augment_memory_frame(frame_np: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Degrade a GT ego frame BEFORE it is written into the persistent memory, to
    close the train/inference gap: at inference the memory is reconstructed from the
    model's own *generated* (imperfect) ego frames, while at train time it would
    otherwise come from clean GT.  Simulates that generation drift with colour
    jitter + mild blur + Gaussian noise so the LoRA learns to treat the rendered
    memory as a *noisy soft 3D prior* (clean it up) rather than copy it verbatim.

    Operates on / returns a (h, w, 3) uint8 array.  Mirrors ``augment_recent``
    (used for the short/recent slot) plus a blur term for generation softness.
    """
    if strength <= 0:
        return frame_np
    img = Image.fromarray(np.asarray(frame_np, dtype=np.uint8))
    if random.random() < 0.9:
        img = ImageEnhance.Brightness(img).enhance(1.0 + random.uniform(-0.20, 0.20) * strength)
    if random.random() < 0.9:
        img = ImageEnhance.Contrast(img).enhance(1.0 + random.uniform(-0.20, 0.20) * strength)
    if random.random() < 0.9:
        img = ImageEnhance.Color(img).enhance(1.0 + random.uniform(-0.30, 0.30) * strength)
    if random.random() < 0.6:
        from PIL import ImageFilter
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 1.2) * strength))
    arr = np.asarray(img, dtype=np.float32)
    if random.random() < 0.8:
        sigma = random.uniform(2.0, 8.0) * strength
        arr = arr + np.random.randn(*arr.shape).astype(np.float32) * sigma
    return np.clip(arr, 0, 255).astype(np.uint8)


def _unproject_pinhole(depth_map: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Unproject a depth map using a pinhole intrinsic matrix K.

    Pi3X stores depth at its own render resolution with a pinhole K.
    Z = depth_map[v, u], X = Z * (u - cx) / fx, Y = Z * (v - cy) / fy.

    Returns: (H*W, 3) float32 points in camera frame.
    """
    H, W = depth_map.shape
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u = np.arange(W, dtype=np.float32)
    v = np.arange(H, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)  # (H, W)
    z = depth_map.astype(np.float32)
    x = z * (uu - cx) / (fx + 1e-8)
    y = z * (vv - cy) / (fy + 1e-8)
    return np.stack([x, y, z], axis=-1).reshape(-1, 3)


# ---------------------------------------------------------------------------
# Single-frame cross-view warp using Pi3X depth + ground-truth camera poses
# ---------------------------------------------------------------------------

# --- C1: geometry-as-color warp (transport geometry, not exo appearance) ---
WARP_ATTRIBUTES = ("rgb", "pointmap", "normal")


def _encode_pointmap_points(pts_ego_inb: np.ndarray, pointmap_range: float) -> np.ndarray:
    """(N,3) ego-frame XYZ -> (N,3) uint8 with a FIXED symmetric range.

    A fixed (frame-independent) mapping is essential: it keeps the colour of a
    physical point consistent across the warp history while still encoding
    viewpoint parallax (the ego-frame coordinate genuinely moves with the cam).
    """
    r = max(float(pointmap_range), 1e-6)
    norm = np.clip(pts_ego_inb.astype(np.float32) / r, -1.0, 1.0) * 0.5 + 0.5
    return np.rint(norm * 255.0).astype(np.uint8)


def _encode_normal_points(normals_inb: np.ndarray) -> np.ndarray:
    """(N,3) unit normals in [-1,1] -> (N,3) uint8."""
    return np.rint((np.clip(normals_inb, -1.0, 1.0) * 0.5 + 0.5) * 255.0).astype(np.uint8)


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
    exo_intr: Optional["KannalaBrandtK3"] = None,
    T_ego_exo_direct: Optional[np.ndarray] = None,
    geom_attribute: Optional[str] = None,
    pointmap_range: float = 4.0,
):
    """Shared exo->ego projection core (extracted from _cross_view_warp_single).

    Projects each valid exo pixel into the square ego render canvas and returns
    the per-point arrays needed by *both* the forward color splat
    (``_cross_view_warp_single``) and the backward sampling grid
    (``build_backward_warp_grid``). Keeping a single projection guarantees the
    two stay geometrically consistent by construction.

    Returns ``(u_dst, v_dst, depth_dst, u_src_f, v_src_f, render_sq)`` where
    ``u_dst/v_dst`` are integer canvas coords (already 90deg-CW rotated and
    in-bounds filtered), ``depth_dst`` the ego-frame depth (for z-buffering),
    and ``u_src_f/v_src_f`` the source exo pixel coords at Pi3X resolution.
    """
    # Unproject exo pixels → 3D in exo cam frame.
    # GT-only mode: always use GT fisheye intrinsics. The Pi3X pinhole fallback is
    # temporarily disabled (commented out) so estimated camera params are never used.
    if exo_intr is not None:
        exo_loaded_w, exo_loaded_h = exo_frame_pil.size  # PIL size is (W, H)
        intr_pi3x = scale_kannala_proportional(exo_intr, exo_loaded_w, exo_loaded_h, pi3x_w, pi3x_h)
        u = np.tile(np.arange(pi3x_w, dtype=np.float32), pi3x_h)
        v = np.repeat(np.arange(pi3x_h, dtype=np.float32), pi3x_w)
        pts_exo = unproject_kannala(u, v, depth_map.flatten(), intr_pi3x)
    else:
        # Pi3X pinhole fallback: used when no GT exo calibration is available
        # (e.g. in-the-wild exo videos). GT training always passes exo_intr, so
        # this branch never affects the GT path.
        pts_exo = _unproject_pinhole(depth_map, pi3x_K)  # (H*W, 3)

    # Mask out invalid depth
    valid = (pts_exo[:, 2] > 0.01) & np.isfinite(pts_exo).all(axis=-1)
    pts_exo_v = pts_exo[valid].astype(np.float64)

    # T_ego_exo: either from GT world poses or a directly provided override (Pi3X stereo)
    if T_ego_exo_direct is not None:
        T_ego_exo = T_ego_exo_direct.astype(np.float64)
    else:
        T_ego_world = _se3_inverse_np(T_world_ego)
        T_ego_exo = T_ego_world @ T_world_exo
    pts_h = np.concatenate([pts_exo_v, np.ones((pts_exo_v.shape[0], 1))], axis=-1)  # (N, 4)
    pts_ego = (T_ego_exo @ pts_h.T).T[:, :3]  # (N, 3)

    # Project → ego pixel coords
    u_ego, v_ego, proj_valid = project_fisheye_radtan(pts_ego, ego_intr)

    # Build source pixel coordinates (at Pi3X resolution)
    flat_idx = np.where(valid)[0]
    u_src = (flat_idx % pi3x_w).astype(np.int32)
    v_src = (flat_idx // pi3x_w).astype(np.int32)

    # The ego intrinsics are scaled to target_h (square).
    render_sq = target_h

    # Round and filter to square render canvas bounds
    u_ego_i = np.round(u_ego).astype(np.int32)
    v_ego_i = np.round(v_ego).astype(np.int32)
    in_bounds = (
        proj_valid
        & (u_ego_i >= 0) & (u_ego_i < render_sq)
        & (v_ego_i >= 0) & (v_ego_i < render_sq)
    )

    u_src_f = u_src[in_bounds]
    v_src_f = v_src[in_bounds]
    # Rotate 90° CW to convert Aria sensor pixel coords → stored video pixel coords.
    u_dst = (render_sq - 1 - v_ego_i)[in_bounds]
    v_dst = u_ego_i[in_bounds]
    depth_dst = pts_ego[in_bounds, 2].astype(np.float32)

    if geom_attribute is None or geom_attribute == "rgb":
        return u_dst, v_dst, depth_dst, u_src_f, v_src_f, render_sq

    # C1: per-point geometry colour aligned to (u_src_f, v_src_f), i.e. the same
    # points the RGB path would splat -- identical coverage, no exo texture.
    if geom_attribute == "pointmap":
        point_colors = _encode_pointmap_points(pts_ego[in_bounds], pointmap_range)
    elif geom_attribute == "normal":
        # Normals need the image grid: scatter valid ego points back to (h,w,3).
        full_ego = np.zeros((pi3x_h * pi3x_w, 3), dtype=np.float32)
        full_ego[valid] = pts_ego.astype(np.float32)
        normals_img, _ = _points_to_normals_np(
            full_ego.reshape(pi3x_h, pi3x_w, 3), valid.reshape(pi3x_h, pi3x_w)
        )
        point_colors = _encode_normal_points(normals_img[v_src_f, u_src_f])
    else:
        raise ValueError(f"geom_attribute must be one of {WARP_ATTRIBUTES}, got {geom_attribute!r}.")

    return u_dst, v_dst, depth_dst, u_src_f, v_src_f, render_sq, point_colors


def _cross_view_warp_single(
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
    exo_intr: Optional["KannalaBrandtK3"] = None,
    T_ego_exo_direct: Optional[np.ndarray] = None,
    warp_attribute: str = "rgb",
    pointmap_range: float = 4.0,
) -> tuple[Image.Image, Image.Image]:
    """
    Warp one exo frame into ego viewpoint.

    ``warp_attribute`` (C1) selects what is transported as colour:
      - "rgb"      : exo appearance (default / B0).
      - "pointmap" : ego-frame XYZ of each splatted point (B1, geometry-only).
      - "normal"   : ego-frame surface normal of each splatted point.
    For the geometry attributes the projection / coverage / Z-buffer are
    identical to the RGB warp; only the per-point colour differs, so no exo
    texture leaks into the warp-history condition.

    Two unprojection modes (controlled by exo_intr):
      - exo_intr=None (default): Pi3X pinhole K — current behaviour, no GT exo calibration needed.
      - exo_intr=KannalaBrandtK3: GT fisheye unproject — more accurate when GT calibration is available.

    Two pose modes (controlled by T_ego_exo_direct):
      - T_ego_exo_direct=None (default): compute from GT T_world_exo and T_world_ego.
      - T_ego_exo_direct=ndarray (4,4): use pre-computed relative pose (e.g. from Pi3X stereo).
    """
    # Resize exo frame to Pi3X depth resolution for color sampling
    exo_np = np.array(exo_frame_pil.resize((pi3x_w, pi3x_h), Image.BILINEAR), dtype=np.uint8)

    # Shared exo→ego projection (rotation + in-bounds filtering + z-order data).
    _geom = None if warp_attribute == "rgb" else warp_attribute
    proj = _project_exo_to_ego(
        exo_frame_pil,
        depth_map,
        pi3x_K,
        pi3x_h,
        pi3x_w,
        T_world_exo,
        T_world_ego,
        ego_intr,
        target_h,
        exo_intr=exo_intr,
        T_ego_exo_direct=T_ego_exo_direct,
        geom_attribute=_geom,
        pointmap_range=pointmap_range,
    )

    # Z-buffer forward splatting into square canvas (vectorised).
    # Sort far-to-near so that near pixels are assigned last and win via
    # NumPy's last-write-wins behaviour on duplicate linear indices.
    if _geom is None:
        u_dst, v_dst, depth_dst, u_src_f, v_src_f, render_sq = proj
        colors = exo_np[v_src_f, u_src_f]
    else:
        u_dst, v_dst, depth_dst, u_src_f, v_src_f, render_sq, colors = proj
    order = np.argsort(depth_dst)[::-1]   # descending depth (far first)

    lin_dst = v_dst[order].astype(np.int64) * render_sq + u_dst[order].astype(np.int64)
    colors_ord = colors[order]

    warped_flat = np.zeros((render_sq * render_sq, 3), dtype=np.uint8)
    warped_flat[lin_dst] = colors_ord
    warped = warped_flat.reshape(render_sq, render_sq, 3)

    # Mask: any pixel that received at least one splat is visible
    mask_flat = np.zeros(render_sq * render_sq, dtype=np.uint8)
    mask_flat[lin_dst] = 255
    mask = mask_flat.reshape(render_sq, render_sq)

    warped_pil = Image.fromarray(warped, mode="RGB")
    mask_pil = Image.fromarray(mask, mode="L")

    # Resize from square to the requested target dimensions (if they differ)
    if target_w != render_sq or target_h != render_sq:
        warped_pil = warped_pil.resize((target_w, target_h), Image.BILINEAR)
        mask_pil = mask_pil.resize((target_w, target_h), Image.NEAREST)

    return warped_pil, mask_pil


def build_backward_warp_grid(
    exo_frame_pil: Image.Image,
    depth_map: np.ndarray,
    pi3x_K: np.ndarray,
    pi3x_h: int,
    pi3x_w: int,
    T_world_exo: np.ndarray,
    T_world_ego: np.ndarray,
    ego_intr,
    target_h: int,
    exo_intr: Optional["KannalaBrandtK3"] = None,
    T_ego_exo_direct: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plan B (Warped Latent): backward source-coordinate map for one exo frame.

    Uses the *same* projection as :func:`_cross_view_warp_single` (via
    :func:`_project_exo_to_ego`) but, instead of splatting colors, records per
    ego canvas cell the source exo pixel coordinate of the nearest exo point.
    Bilinearly grid-sampling clean exo content (RGB or VAE latent) with this map
    reproduces the warp *without* the discrete-splat artifacts.

    Returns ``(src_u, src_v, valid)`` at the square render resolution
    (``target_h x target_h``); feed to
    ``warp_latent.backward_coords_to_gridsample`` (with ``src_h=pi3x_h``,
    ``src_w=pi3x_w``) to obtain an ``F.grid_sample`` grid at any latent grid.
    """
    u_dst, v_dst, depth_dst, u_src_f, v_src_f, render_sq = _project_exo_to_ego(
        exo_frame_pil,
        depth_map,
        pi3x_K,
        pi3x_h,
        pi3x_w,
        T_world_exo,
        T_world_ego,
        ego_intr,
        target_h,
        exo_intr=exo_intr,
        T_ego_exo_direct=T_ego_exo_direct,
    )
    return zbuffer_backward_grid(u_dst, v_dst, depth_dst, u_src_f, v_src_f, render_sq)


def build_forward_projection_map(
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
    h_exo_lat: int,
    w_exo_lat: int,
    h_ego_lat: int,
    w_ego_lat: int,
    exo_intr: Optional["KannalaBrandtK3"] = None,
    T_ego_exo_direct: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plan B4 (True MosaicMem): forward projection map for Warped RoPE positions.

    For each exo latent token at (h, w), compute where it projects to in the ego
    latent grid (y_ego_lat, x_ego_lat). Used to build ego-projected RoPE positions
    for the history_short warp conditioning tokens so the model can attend to raw
    exo-space content using its ego-canvas positional context.

    Returns:
        y_ego_lat: ``[h_exo_lat, w_exo_lat]`` float — ego latent row for each exo token
        x_ego_lat: ``[h_exo_lat, w_exo_lat]`` float — ego latent col for each exo token
        valid: ``[h_exo_lat, w_exo_lat]`` bool — True where the exo token projects into ego view
    """
    u_dst, v_dst, depth_dst, u_src_f, v_src_f, render_sq = _project_exo_to_ego(
        exo_frame_pil, depth_map, pi3x_K, pi3x_h, pi3x_w,
        T_world_exo, T_world_ego, ego_intr, target_h,
        exo_intr=exo_intr, T_ego_exo_direct=T_ego_exo_direct,
    )

    # Dense forward map at Pi3X resolution: for each exo pixel, the ego canvas coord.
    # u_src_f/v_src_f are exo Pi3X pixel coords; u_dst/v_dst are ego canvas coords.
    fwd_u = np.full(pi3x_h * pi3x_w, -1.0, dtype=np.float32)
    fwd_v = np.full(pi3x_h * pi3x_w, -1.0, dtype=np.float32)
    if u_src_f.size > 0:
        lin = v_src_f.astype(np.int64) * pi3x_w + u_src_f.astype(np.int64)
        fwd_u[lin] = u_dst.astype(np.float32)
        fwd_v[lin] = v_dst.astype(np.float32)
    fwd_u = fwd_u.reshape(pi3x_h, pi3x_w)
    fwd_v = fwd_v.reshape(pi3x_h, pi3x_w)

    # Sample forward map at exo output-grid token positions.
    # stride_h = RGB_H / h_exo_lat: = 8 when lat resolution (48), = 16 when token resolution (24).
    H_exo_rgb = exo_frame_pil.size[1]  # PIL size is (W, H)
    W_exo_rgb = exo_frame_pil.size[0]
    stride_h = H_exo_rgb / h_exo_lat
    stride_w = W_exo_rgb / w_exo_lat
    h_lat_arr = np.arange(h_exo_lat, dtype=np.float32)
    w_lat_arr = np.arange(w_exo_lat, dtype=np.float32)
    w_lat_2d, h_lat_2d = np.meshgrid(w_lat_arr, h_lat_arr)  # both [h_exo_lat, w_exo_lat]
    h_px = h_lat_2d * stride_h + stride_h / 2
    w_px = w_lat_2d * stride_w + stride_w / 2
    v_pi3x = np.clip((h_px * pi3x_h / H_exo_rgb).astype(np.int32), 0, pi3x_h - 1)
    u_pi3x = np.clip((w_px * pi3x_w / W_exo_rgb).astype(np.int32), 0, pi3x_w - 1)

    fu = fwd_u[v_pi3x, u_pi3x]  # ego canvas col [h_exo_lat, w_exo_lat]
    fv = fwd_v[v_pi3x, u_pi3x]  # ego canvas row

    valid = fu >= 0.0
    # Ego canvas (render_sq × render_sq) is resized to (target_h × target_w); latent = /8.
    y_ego_lat = np.where(valid, fv * (h_ego_lat / render_sq), 0.0).astype(np.float32)
    x_ego_lat = np.where(valid, fu * (w_ego_lat / render_sq), 0.0).astype(np.float32)
    return y_ego_lat, x_ego_lat, valid


def build_ego_history_long_rope_positions(
    ego_calib,
    chunk_abs_mem: int,
    chunk_abs_cur: int,
    render_sq: int,
    h_lat: int,
    w_lat: int,
    n_lat: int = 9,
    num_frames: int = 33,
    patch_size_spatial: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation-only ego-to-ego warped RoPE positions for history_long tokens (7B2D).

    Uses the same square-canvas coordinate system as B4 Warped RoPE so history_long
    tokens and warp tokens share a common position space. The rotation-only approximation
    (depth == ∞) is exact for far objects and a useful proxy for nearby scenes.

    Args:
        ego_calib:      EgoCalib loaded for this take.
        chunk_abs_mem:  First absolute frame index of the memory chunk.
        chunk_abs_cur:  First absolute frame index of the current chunk.
        render_sq:      Side length of the square ego canvas (== height, e.g. 384).
        h_lat, w_lat:   Latent spatial dimensions (e.g. 48, 80).
        n_lat:          Number of latent frames per chunk (e.g. 9).
        num_frames:     Number of RGB frames per chunk (e.g. 33).
        patch_size_spatial: Spatial patch size (2 → token = 2×2 latents).

    Returns:
        y_pos:  [n_lat, h_tok, w_tok] float32 — ego-warped token row for each memory token
        x_pos:  [n_lat, h_tok, w_tok] float32 — ego-warped token col
        valid:  [n_lat, h_tok, w_tok] bool — True where the token projects into current view
    """
    from warp_as_history_rfm.warp_latent import causal_rep_frames
    from warp_as_history_rfm.cross_view_warp import unproject_fisheye_radtan, project_fisheye_radtan

    h_tok = h_lat // patch_size_spatial  # e.g. 24
    w_tok = w_lat // patch_size_spatial  # e.g. 40
    stride_h = float(render_sq) / h_tok  # pixels per token row in square canvas
    stride_w = float(render_sq) / w_tok  # pixels per token col in square canvas

    # Token centre positions in stored-square coordinates
    h_arr = (np.arange(h_tok, dtype=np.float64) + 0.5) * stride_h  # stored rows [h_tok]
    w_arr = (np.arange(w_tok, dtype=np.float64) + 0.5) * stride_w  # stored cols [w_tok]
    H_2d, W_2d = np.meshgrid(h_arr, w_arr, indexing="ij")  # [h_tok, w_tok]

    # Convert stored-square → sensor coords (inverse of the 90° CW rotation applied at render time)
    # stored_row = u_sensor, stored_col = render_sq - 1 - v_sensor
    u_sensor_flat = H_2d.ravel()
    v_sensor_flat = render_sq - 1 - W_2d.ravel()

    # Unproject token centres to 3D ray directions in ego camera frame
    intr = ego_calib.intrinsics
    directions = unproject_fisheye_radtan(u_sensor_flat, v_sensor_flat, intr)  # [N, 3]

    rep_local = causal_rep_frames(num_frames, n_lat)
    # Use middle of current chunk as the fixed reference pose for the current frame
    t_cur_ref = chunk_abs_cur + int(rep_local[n_lat // 2])

    T_world_cur = get_ego_world_pose(ego_calib, t_cur_ref)
    R_cur = T_world_cur[:3, :3]

    y_list, x_list, v_list = [], [], []
    for lat_i in range(n_lat):
        t_mem = chunk_abs_mem + int(rep_local[lat_i])
        T_world_mem = get_ego_world_pose(ego_calib, t_mem)
        R_mem = T_world_mem[:3, :3]

        # Rotation from memory frame to current frame: R_cur^{-1} @ R_mem
        R_delta = R_cur.T @ R_mem

        # Rotate directions to current ego cam frame
        dirs_cur = (R_delta @ directions.astype(np.float64).T).T  # [N, 3]

        # Project to current ego sensor pixel coords
        u_new, v_new, proj_valid = project_fisheye_radtan(dirs_cur, intr)

        # Convert sensor → stored-square: stored_row = u_sensor, stored_col = render_sq-1 - v_sensor
        stored_row = u_new
        stored_col = render_sq - 1 - v_new
        in_bounds = (
            proj_valid
            & (stored_row >= 0) & (stored_row < render_sq)
            & (stored_col >= 0) & (stored_col < render_sq)
        )

        # Map back to token indices (same formula as B4 build_forward_projection_map)
        y_tok = (stored_row / stride_h).astype(np.float32).reshape(h_tok, w_tok)
        x_tok = (stored_col / stride_w).astype(np.float32).reshape(h_tok, w_tok)
        y_tok = np.clip(y_tok, 0.0, float(h_tok) - 1.0)
        x_tok = np.clip(x_tok, 0.0, float(w_tok) - 1.0)

        y_list.append(y_tok)
        x_list.append(x_tok)
        v_list.append(in_bounds.reshape(h_tok, w_tok))

    return np.stack(y_list), np.stack(x_list), np.stack(v_list)


def build_chunk_warp_rope_positions(
    exo_chunk,
    depth_maps,
    pi3x_Ks,
    pi3x_hw,
    T_world_exo: np.ndarray,
    ego_calib,
    chunk_abs: int,
    H: int,
    W: int,
    h_lat: int,
    w_lat: int,
    n_lat: int = 9,
    warp_mode: str = "pi3x",
    gt_exo_intr=None,
    T_ego_exo_list=None,
    patch_size_spatial: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-latent-frame forward projection positions for True MosaicMem (B4).

    Positions are at *token* resolution (h_lat // patch_size_spatial) so they
    match what ``_maybe_apply_warp_rope_history`` expects after patchification.

    Returns:
        y_pos: ``[n_lat, h_tok, w_tok]`` float32 — ego token row for each exo token
        x_pos: ``[n_lat, h_tok, w_tok]`` float32 — ego token col for each exo token
        valid: ``[n_lat, h_tok, w_tok]`` bool — True where exo token is in ego view
    """
    from warp_as_history_rfm.warp_latent import causal_rep_frames
    h_tok = h_lat // patch_size_spatial  # e.g. 48 // 2 = 24
    w_tok = w_lat // patch_size_spatial  # e.g. 80 // 2 = 40
    rep_local = causal_rep_frames(len(exo_chunk), n_lat)
    y_list, x_list, v_list = [], [], []
    for loc in rep_local:
        pi3x_h, pi3x_w = pi3x_hw[loc]
        gi = chunk_abs + loc
        exo_frame = exo_chunk[0] if warp_mode == "pi3x_full" else exo_chunk[loc]
        y_e, x_e, va = build_forward_projection_map(
            exo_frame_pil=exo_frame,
            depth_map=depth_maps[loc],
            pi3x_K=pi3x_Ks[loc],
            pi3x_h=pi3x_h,
            pi3x_w=pi3x_w,
            T_world_exo=T_world_exo,
            T_world_ego=get_ego_world_pose(ego_calib, gi),
            ego_intr=ego_calib.intrinsics,
            target_h=H,
            target_w=W,
            h_exo_lat=h_tok,
            w_exo_lat=w_tok,
            h_ego_lat=h_tok,
            w_ego_lat=w_tok,
            exo_intr=gt_exo_intr,
            T_ego_exo_direct=T_ego_exo_list[loc] if T_ego_exo_list else None,
        )
        y_list.append(y_e)
        x_list.append(x_e)
        v_list.append(va)
    return np.stack(y_list), np.stack(x_list), np.stack(v_list)


def build_chunk_warp_grids(
    depth_maps,
    pi3x_Ks,
    pi3x_hw,
    exo_frames_full,
    exo_calib,
    ego_calib,
    chunk_indices,
    height: int,
    width: int,
    n_lat: int,
    gt_exo_intr=None,
    vae_spatial: int = 8,
) -> list[np.ndarray]:
    """Build one ``F.grid_sample`` grid per VAE latent frame for a chunk.

    Training-side mirror of the inference ``_compute_warped_latents`` grid loop:
    for each latent frame (mapped to its representative RGB frame via
    :func:`causal_rep_frames`) build the backward exo->ego sampling grid at the
    ego latent resolution ``(height // vae_spatial, width // vae_spatial)``.
    ``exo_frames_full`` and the per-frame geometry are indexed by the *global*
    frame index (same convention as ``_cross_view_warp_single`` in this cache).
    """
    h_lat, w_lat = height // vae_spatial, width // vae_spatial
    rep_local = causal_rep_frames(len(chunk_indices), int(n_lat))
    grids = []
    for loc in rep_local:
        gi = chunk_indices[loc]
        pi3x_h, pi3x_w = pi3x_hw[gi]
        src_u, src_v, valid = build_backward_warp_grid(
            exo_frame_pil=exo_frames_full[gi],
            depth_map=depth_maps[gi],
            pi3x_K=pi3x_Ks[gi],
            pi3x_h=pi3x_h,
            pi3x_w=pi3x_w,
            T_world_exo=exo_calib.T_world_cam,
            T_world_ego=get_ego_world_pose(ego_calib, gi),
            ego_intr=ego_calib.intrinsics,
            target_h=height,
            exo_intr=gt_exo_intr,
        )
        grid, _ = backward_coords_to_gridsample(
            src_u, src_v, valid, src_h=pi3x_h, src_w=pi3x_w, out_h=h_lat, out_w=w_lat
        )
        grids.append(grid)
    return grids


def _se3_inverse_np(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    R_inv = R.T
    T_inv = np.eye(4, dtype=T.dtype)
    T_inv[:3, :3] = R_inv
    T_inv[:3, 3] = -R_inv @ t
    return T_inv


# ---------------------------------------------------------------------------
# ExoEgoTrainingCache
# ---------------------------------------------------------------------------

class ExoEgoTrainingCache:
    """
    Training data cache for exo→ego cross-view generation.

    Precomputes Pi3X depth maps for all exo videos at startup,
    then serves (ego_target_frames, warped_exo_frames) chunks on demand.
    """

    def __init__(self, rows: list[dict], exact_args, device: torch.device):
        self.rows = rows
        self.exact_args = exact_args
        self.device = device
        self.records: dict[int, dict] = {}

        renderer_cfg = Pi3XWarpRendererConfig(
            pi3_pixel_limit=int(getattr(exact_args, "online_pi3_pixel_limit", CAMERA_CONTROL_PI3_PIXEL_LIMIT)),
            conf_threshold=float(getattr(exact_args, "online_pi3_conf_threshold", 0.1)),
        )
        self.renderer = Pi3XWarpRenderer(renderer_cfg)
        cache_dir = getattr(exact_args, "pi3x_cache_dir", None)
        self._cache_dir = Path(cache_dir) if cache_dir else None
        if self._cache_dir:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._precompute_all()
        self.renderer._pi3x_runtime = None
        opt.clean_memory()

    def _cache_key(self, exo_path: str, height: int, width: int,
                   max_frames: int, frame_stride: int, frame_start: int = 0) -> str:
        pi3_limit = int(getattr(self.exact_args, "online_pi3_pixel_limit", CAMERA_CONTROL_PI3_PIXEL_LIMIT))
        pi3_conf = float(getattr(self.exact_args, "online_pi3_conf_threshold", 0.1))
        raw = f"{exo_path}|{height}|{width}|{max_frames}|{frame_stride}|{pi3_limit}|{pi3_conf:.4f}"
        # Only fold frame_start into the key when non-zero, so existing (frame 0)
        # caches stay valid / reusable for the original random-start training.
        if int(frame_start) != 0:
            raw += f"|fs{int(frame_start)}"
        return hashlib.md5(raw.encode()).hexdigest()

    def _precompute_all(self) -> None:
        max_frames = int(getattr(self.exact_args, "online_max_video_frames", 33))
        frame_stride = int(getattr(self.exact_args, "online_frame_stride", 1))
        height = int(self.exact_args.height)
        width = int(self.exact_args.width)
        warp_mode = str(getattr(self.exact_args, "warp_mode", "gt"))
        warp_attribute = str(getattr(self.exact_args, "warp_attribute", "rgb"))
        pointmap_range = float(getattr(self.exact_args, "warp_pointmap_range", 4.0))
        if warp_attribute not in WARP_ATTRIBUTES:
            raise ValueError(f"--warp_attribute must be one of {WARP_ATTRIBUTES}, got {warp_attribute!r}.")
        # C1: geometry warps live in a separate warp cache so they never collide
        # with the RGB (B0) cache; depth cache ({key}.npz) is attribute-independent
        # and stays shared across B0/B1/B2.
        attr_tag = "" if warp_attribute == "rgb" else (
            f"_{warp_attribute}_r{pointmap_range:g}" if warp_attribute == "pointmap"
            else f"_{warp_attribute}"
        )

        for row_idx, row in enumerate(self.rows):
            exo_path = row["exo_video"]
            ego_path = row["ego_video"]
            traj_dir = row["traj_dir"]
            cam_uid = row.get("cam_uid", "cam01")
            # Fixed-window training (e.g. EgoX split): start the window at frame_start.
            # 0 = read from frame 0 (original behaviour / random-start fallback).
            frame_start = int(row.get("frame_start", 0) or 0)

            # Dual-chunk: shift the cached window back by one chunk so the OFFICIAL
            # (prompt-aligned) window becomes chunk 1 (the TARGET) and chunk 0 is its
            # preceding chunk. Keeps generated frames + prompt aligned to EgoX.
            _nf = int(getattr(self.exact_args, "num_frames", 33))
            if bool(getattr(self.exact_args, "dual_chunk_history", False)) and frame_start >= _nf:
                frame_start = frame_start - _nf

            key = cache_file = warp_cache_file = None
            if self._cache_dir is not None:
                key = self._cache_key(exo_path, height, width, max_frames, frame_stride, frame_start)
                cache_file = self._cache_dir / f"{key}.npz"
                # Warp cache is mode-specific: gt uses GT fisheye intrinsics, pi3x uses
                # estimated pinhole. Mirror WAH's suffix so gt hits {key}_gt_warp.npz.
                warp_suffix = "_warp.npz" if warp_mode == "pi3x" else f"_{warp_mode}_warp.npz"
                warp_suffix = warp_suffix.replace("_warp.npz", f"{attr_tag}_warp.npz")
                warp_cache_file = self._cache_dir / (key + warp_suffix)

            # --- Pi3X depth cache ---
            depth_cache_hit = cache_file is not None and cache_file.exists()
            depth_maps = pi3x_Ks = pi3x_hw = None
            exo_frames = None  # kept alive if loaded here, reused for warp cache below

            if depth_cache_hit:
                try:
                    data = np.load(cache_file, allow_pickle=True)
                    depth_maps = list(data["depth_maps"])
                    pi3x_Ks   = list(data["pi3x_Ks"])
                    pi3x_hw   = [tuple(hw) for hw in data["pi3x_hw"]]
                except Exception:
                    depth_cache_hit = False

            print(json.dumps({
                "event": "exo_ego_precompute",
                "row_index": row_idx,
                "take": row.get("take_name", ""),
                "exo_video": exo_path,
                "warp_mode": warp_mode,
                "depth_cache": "hit" if depth_cache_hit else "miss",
                "warp_cache": "hit" if (warp_cache_file is not None and warp_cache_file.exists()) else "miss",
            }), flush=True)

            if not depth_cache_hit:
                exo_frames = load_online_video_frames(
                    exo_path, height=height, width=width,
                    frame_stride=frame_stride, max_video_frames=max_frames,
                    start_frame=frame_start,
                )
                exo_tensors = [online_pil_to_tensor(f).unsqueeze(0) for f in exo_frames]
                geometry = self.renderer.estimate_keyframe_geometry(exo_tensors, device=self.device)
                kf_geoms  = geometry["keyframe_geometries"]
                depth_maps = [np.asarray(g["depth_map"], dtype=np.float32) for g in kf_geoms]
                pi3x_Ks   = [np.asarray(g["intrinsic"], dtype=np.float64) for g in kf_geoms]
                pi3x_hw   = [(int(g["render_height"]), int(g["render_width"])) for g in kf_geoms]
                if cache_file is not None:
                    np.savez_compressed(
                        str(cache_file),
                        depth_maps=np.array(depth_maps, dtype=object),
                        pi3x_Ks=np.array(pi3x_Ks),
                        pi3x_hw=np.array(pi3x_hw),
                    )

            # Load camera calibrations (fast; also needed for warp computation)
            # gt mode: use correctly-scaled KannalaBrandtK3 for the actual loaded frame size.
            if warp_mode == "gt":
                exo_calib = load_exo_calib_for_size(traj_dir, cam_uid=cam_uid,
                                                    target_w=width, target_h=height)
            else:
                exo_calib = load_exo_calib(traj_dir, cam_uid=cam_uid, target_size=height)
            ego_calib = load_ego_calib(traj_dir, target_size=height)

            # --- Warp frame cache ---
            # Precompute warped exo→ego frames + ego frames for all N frames and save to
            # {key}_warp.npz. sample_case() loads this NPZ directly, eliminating per-step
            # mp4 decode and warp computation (~8s → ~0.2s per step).
            warp_cache_hit = warp_cache_file is not None and warp_cache_file.exists()
            if not warp_cache_hit and warp_cache_file is not None:
                if exo_frames is None:
                    exo_frames = load_online_video_frames(
                        exo_path, height=height, width=width,
                        frame_stride=frame_stride, max_video_frames=max_frames,
                        start_frame=frame_start,
                    )
                ego_frames_all = load_online_video_frames(
                    ego_path, height=height, width=width,
                    frame_stride=frame_stride, max_video_frames=max_frames,
                    start_frame=frame_start,
                )
                n = len(depth_maps)
                warp_np = np.zeros((n, height, width, 3), dtype=np.uint8)
                mask_np = np.zeros((n, height, width), dtype=np.uint8)
                # gt mode: unproject with GT fisheye intrinsics; pi3x: estimated pinhole.
                exo_intr = exo_calib.intrinsics if warp_mode == "gt" else None
                for fi in range(n):
                    # Window frame fi corresponds to absolute frame frame_start+fi;
                    # the ego pose must be looked up at the absolute index.
                    T_world_ego = get_ego_world_pose(ego_calib, frame_start + fi)
                    warped, mask = _cross_view_warp_single(
                        exo_frame_pil=exo_frames[fi],
                        depth_map=depth_maps[fi],
                        pi3x_K=pi3x_Ks[fi],
                        pi3x_h=pi3x_hw[fi][0],
                        pi3x_w=pi3x_hw[fi][1],
                        T_world_exo=exo_calib.T_world_cam,
                        T_world_ego=T_world_ego,
                        ego_intr=ego_calib.intrinsics,
                        target_h=height,
                        target_w=width,
                        exo_intr=exo_intr,
                        warp_attribute=warp_attribute,
                        pointmap_range=pointmap_range,
                    )
                    warp_np[fi] = np.array(warped, dtype=np.uint8)
                    mask_np[fi] = np.array(mask, dtype=np.uint8)
                ego_np = np.stack([
                    np.array(f.resize((width, height)), dtype=np.uint8)
                    for f in ego_frames_all
                ])
                np.savez_compressed(
                    str(warp_cache_file),
                    warp_frames=warp_np,
                    warp_masks=mask_np,
                    ego_frames=ego_np,
                )
                del ego_frames_all, warp_np, mask_np, ego_np

            if exo_frames is not None:
                del exo_frames

            # --- Persistent-memory cache (use_memory training) ---
            ego_mem = None
            mem_npy = None
            if bool(getattr(self.exact_args, "use_memory", False)):
                use_warp_memory = bool(getattr(self.exact_args, "use_warp_memory", False))
                if use_warp_memory:
                    # Warp-based memory: use cached exo Pi3X depth (no ego Pi3X needed).
                    # Perfect training-inference alignment: at inference we also use exo depth.
                    mem_npy = self._precompute_memory_windows_warp(
                        row_idx, key, depth_maps, pi3x_Ks, pi3x_hw,
                        exo_calib, ego_calib, exo_path, warp_cache_file,
                        max_frames, height, width,
                    )
                else:
                    # Original: Pi3X on ego frames (slow, training-inference mismatch).
                    ego_mem = self._precompute_ego_memory(
                        row_idx, ego_path, ego_calib, key, max_frames, height, width
                    )
                    mem_npy = self._precompute_memory_windows(
                        row_idx, key, ego_mem, ego_calib, warp_cache_file,
                        max_frames, height, width
                    )

            self.records[row_idx] = {
                "exo_path": exo_path,
                "ego_path": ego_path,
                "warp_cache_file": str(warp_cache_file) if warp_cache_file else None,
                "mem_npy": mem_npy,
                "depth_maps": depth_maps,
                "pi3x_Ks": pi3x_Ks,
                "pi3x_hw": pi3x_hw,
                "exo_calib": exo_calib,
                "ego_calib": ego_calib,
                "ego_mem": ego_mem,
                "n_exo_frames": len(depth_maps),
                "frame_start": frame_start,
                "row": row,
            }

    def _precompute_ego_memory(self, row_idx, ego_path, ego_calib, key,
                               max_frames, height, width):
        """Rectify the first ``max_frames`` ego frames and run Pi3X per 33-frame
        chunk → per-frame pinhole depth/K/hw/rgb, cached to ``{key}_egomem.npz``.

        This is the static-scene reconstruction source for the persistent keyframe
        memory at train time.  Pi3X is run per chunk (not all frames at once) to
        match inference's ``_ingest_generated_into_memory`` exactly (same per-chunk
        depth scale) and to bound GPU memory.
        """
        from warp_as_history_rfm.keyframe_memory import rectify_fisheye_to_pinhole
        win = int(self.exact_args.num_frames)
        fov_deg = float(getattr(self.exact_args, "mem_fov_deg", 110.0))
        S = int(height)  # ego rectify square size

        egomem_file = self._cache_dir / f"{key}_egomem.npz" if self._cache_dir else None
        if egomem_file is not None and egomem_file.exists():
            try:
                data = np.load(egomem_file, allow_pickle=True)
                print(json.dumps({"event": "ego_mem_cache", "row_index": row_idx,
                                  "cache": "hit", "frames": int(len(data["ego_depth"]))}), flush=True)
                # np.savez with dtype=object collapses uniform-shaped frames into an
                # object-dtype ND array on reload; cast each element back to a real
                # numeric array so Image.fromarray / arithmetic work.
                return {
                    "ego_depth": [np.asarray(x, dtype=np.float32) for x in data["ego_depth"]],
                    "ego_Ks":    [np.asarray(x, dtype=np.float64) for x in data["ego_Ks"]],
                    "ego_hw":    [tuple(hw) for hw in data["ego_hw"]],
                    "ego_rgb":   [np.asarray(x, dtype=np.uint8) for x in data["ego_rgb"]],
                }
            except Exception:
                pass

        ego_frames_all = load_online_video_frames(
            ego_path, height=height, width=width,
            frame_stride=int(getattr(self.exact_args, "online_frame_stride", 1)),
            max_video_frames=max_frames,
        )
        n = len(ego_frames_all)
        ego_depth, ego_Ks, ego_hw, ego_rgb = [], [], [], []
        for w0 in range(0, n, win):
            chunk = ego_frames_all[w0:w0 + win]
            rect_pils = []
            for f in chunk:
                sq = np.array(f.resize((S, S), Image.BILINEAR))
                pin, _ = rectify_fisheye_to_pinhole(sq, ego_calib.intrinsics,
                                                    out_size=S, fov_deg=fov_deg)
                rect_pils.append(Image.fromarray(pin))
            tensors = [online_pil_to_tensor(p).unsqueeze(0) for p in rect_pils]
            geometry = self.renderer.estimate_keyframe_geometry(tensors, device=self.device)
            kf_geoms = geometry["keyframe_geometries"]
            for gi, g in enumerate(kf_geoms):
                d_hw = (int(g["render_height"]), int(g["render_width"]))
                ego_depth.append(np.asarray(g["depth_map"], dtype=np.float32))
                ego_Ks.append(np.asarray(g["intrinsic"], dtype=np.float64))
                ego_hw.append(d_hw)
                ego_rgb.append(np.array(
                    rect_pils[gi].resize((d_hw[1], d_hw[0]), Image.BILINEAR),
                    dtype=np.uint8))
        if egomem_file is not None:
            np.savez_compressed(
                str(egomem_file),
                ego_depth=np.array(ego_depth, dtype=object),
                ego_Ks=np.array(ego_Ks, dtype=object),
                ego_hw=np.array(ego_hw),
                ego_rgb=np.array(ego_rgb, dtype=object),
            )
        print(json.dumps({"event": "ego_mem_cache", "row_index": row_idx,
                          "cache": "miss", "frames": int(len(ego_depth))}), flush=True)
        del ego_frames_all
        return {"ego_depth": ego_depth, "ego_Ks": ego_Ks,
                "ego_hw": ego_hw, "ego_rgb": ego_rgb}

    def _precompute_memory_windows(self, row_idx, key, ego_mem, ego_calib,
                                   warp_cache_file, max_frames, height, width):
        """Precompute per-window training tensors and cache them as UNCOMPRESSED,
        mmap-able ``.npy`` files (cond / mask / ego), one stacked array over all
        windows ``c = 0 .. win_count-1``:

          * ``{key}_memcond.npy``  (win_count, win, H, W, 3) uint8 — conditioning
              (c==0: pure exo warp; c≥1: hybrid = exo warp ∪ static memory)
          * ``{key}_memmask.npy``  (win_count, win, H, W)    uint8 — its mask
          * ``{key}_memego.npy``   (win_count, win, H, W, 3) uint8 — GT ego target

        The memory is reconstructed deterministically from GT ego, so this is a pure
        function of (take, window).  Doing it offline + reading a single window via
        mmap removes BOTH the live point-cloud build (18–42 s) AND the full-NPZ
        decompress (~12 s) from ``sample_case`` — a window slice is a few-MB read.
        One memory line is grown incrementally across windows (frames [0,33) →
        render window-1; +[33,66) → render window-2; …), matching the autoregressive
        inference accumulation.

        Returns a dict of paths (or ``None`` if <2 windows / no warp cache).
        """
        from warp_as_history_rfm.keyframe_memory import (
            KeyframeMemory, SOURCE_EGO, composite_hybrid,
        )
        win = int(self.exact_args.num_frames)
        win_count = max(1, max_frames // win)
        if win_count < 2:
            return None

        if self._cache_dir is None:
            return None

        voxel = float(getattr(self.exact_args, "mem_voxel", 0.02))
        stride = max(1, int(getattr(self.exact_args, "mem_keyframe_stride", 1)))
        motion_thresh = int(getattr(self.exact_args, "mem_motion_thresh", 18))
        aug_strength = float(getattr(self.exact_args, "mem_aug_strength", 0.0))
        fov_deg = float(getattr(self.exact_args, "mem_fov_deg", 110.0))

        # Window caches depend on the memory params (incl. augmentation); hash them
        # into the filename so different configs don't reuse each other's cache.
        msuf = hashlib.md5(
            f"{win_count}|{voxel}|{stride}|{motion_thresh}|{aug_strength}|{fov_deg}"
            .encode()).hexdigest()[:8]
        paths = {
            "cond": self._cache_dir / f"{key}_memcond_{msuf}.npy",
            "mask": self._cache_dir / f"{key}_memmask_{msuf}.npy",
            "ego":  self._cache_dir / f"{key}_memego_{msuf}.npy",
        }
        if all(p.exists() for p in paths.values()):
            print(json.dumps({"event": "mem_window_cache", "row_index": row_idx,
                              "cache": "hit"}), flush=True)
            return {k: str(v) for k, v in paths.items()}
        if warp_cache_file is None or not Path(warp_cache_file).exists():
            return None  # need exo warp (short) + GT ego (target)

        wc = np.load(warp_cache_file)
        warp_frames_all = wc["warp_frames"]   # (M, H, W, 3) uint8
        warp_masks_all = wc["warp_masks"]     # (M, H, W) uint8
        ego_frames_all = wc["ego_frames"]     # (M, H, W, 3) uint8

        depth = ego_mem["ego_depth"]; Ks = ego_mem["ego_Ks"]; rgb = ego_mem["ego_rgb"]
        n_avail = min(len(depth), warp_frames_all.shape[0], ego_frames_all.shape[0])

        cond_all = np.zeros((win_count, win, height, width, 3), dtype=np.uint8)
        mask_all = np.zeros((win_count, win, height, width), dtype=np.uint8)
        ego_all = np.zeros((win_count, win, height, width, 3), dtype=np.uint8)

        mem = KeyframeMemory(voxel, recency_voxelize=True)
        gray = {}
        for c in range(win_count):
            if c > 0:
                # Grow the memory with the just-preceding window's GT ego frames.
                for fi in range((c - 1) * win, c * win):
                    if fi >= n_avail or fi % stride != 0:
                        continue
                    # Dynamic mask is computed on the CLEAN frame (motion geometry is
                    # unaffected by appearance aug); the memory APPEARANCE is degraded.
                    g = np.asarray(Image.fromarray(rgb[fi]).convert("L"))
                    gray[fi] = g
                    prev = gray.get(fi - stride)
                    dyn = (_train_memory_motion_mask(prev, g, thresh=motion_thresh)
                           if prev is not None else None)
                    rgb_mem = augment_memory_frame(rgb[fi], aug_strength)
                    mem.add_frame(depth[fi], rgb_mem, Ks[fi],
                                  get_ego_world_pose(ego_calib, fi),
                                  timestamp=fi, dynamic_mask=dyn, source=SOURCE_EGO)

            start = c * win
            for j in range(win):
                fidx = min(start + j, n_avail - 1)
                ego_all[c, j] = ego_frames_all[fidx]
                if c == 0 or len(mem.xyz_world) == 0:
                    cond_all[c, j] = warp_frames_all[fidx]   # pure exo warp
                    mask_all[c, j] = warp_masks_all[fidx]
                    continue
                m_rgb, m_mask, _ = mem.render_to_ego(
                    get_ego_world_pose(ego_calib, fidx),
                    ego_calib.intrinsics, height, width)
                h_rgb, h_mask = composite_hybrid(
                    warp_frames_all[fidx], warp_masks_all[fidx],
                    np.array(m_rgb), np.array(m_mask))
                cond_all[c, j] = h_rgb
                mask_all[c, j] = h_mask

        np.save(str(paths["cond"]), cond_all)
        np.save(str(paths["mask"]), mask_all)
        np.save(str(paths["ego"]), ego_all)
        print(json.dumps({"event": "mem_window_cache", "row_index": row_idx,
                          "cache": "miss", "windows": int(win_count)}), flush=True)
        return {k: str(v) for k, v in paths.items()}

    def _precompute_memory_windows_warp(
        self, row_idx, key, depth_maps, pi3x_Ks, pi3x_hw,
        exo_calib, ego_calib, exo_path, warp_cache_file,
        max_frames, height, width,
    ):
        """Like ``_precompute_memory_windows`` but builds the KeyframeMemory from
        *exo* Pi3X depth (already cached in ``{key}.npz``) instead of running Pi3X
        on GT ego frames.

        Advantages over the ego-Pi3X path:
        - No second Pi3X inference pass (80x faster cold-start).
        - Training uses the same depth source as inference (exo→ego warp depth),
          so there is no train/inference domain gap in the 3-D reconstruction.

        Memory is grown from the preceding window's **exo frames** (static camera
        T_world_exo is fixed), then rendered into the ego view for each target frame.
        """
        from warp_as_history_rfm.keyframe_memory import (
            KeyframeMemory, SOURCE_EXO, composite_hybrid,
        )
        win = int(self.exact_args.num_frames)
        win_count = max(1, max_frames // win)
        if win_count < 2:
            return None
        if self._cache_dir is None:
            return None
        if warp_cache_file is None or not Path(warp_cache_file).exists():
            return None

        voxel = float(getattr(self.exact_args, "mem_voxel", 0.02))
        stride = max(1, int(getattr(self.exact_args, "mem_keyframe_stride", 1)))
        motion_thresh = int(getattr(self.exact_args, "mem_motion_thresh", 18))
        aug_strength = float(getattr(self.exact_args, "mem_aug_strength", 0.0))
        fov_deg = float(getattr(self.exact_args, "mem_fov_deg", 110.0))

        # "|warp" suffix separates these caches from ego-Pi3X caches.
        msuf = hashlib.md5(
            f"{win_count}|{voxel}|{stride}|{motion_thresh}|{aug_strength}|{fov_deg}|warp"
            .encode()).hexdigest()[:8]
        paths = {
            "cond": self._cache_dir / f"{key}_memcond_{msuf}.npy",
            "mask": self._cache_dir / f"{key}_memmask_{msuf}.npy",
            "ego":  self._cache_dir / f"{key}_memego_{msuf}.npy",
        }
        if all(p.exists() for p in paths.values()):
            print(json.dumps({"event": "mem_window_cache_warp", "row_index": row_idx,
                              "cache": "hit"}), flush=True)
            return {k: str(v) for k, v in paths.items()}

        wc = np.load(warp_cache_file)
        warp_frames_all = wc["warp_frames"]   # (M, H, W, 3) uint8
        warp_masks_all  = wc["warp_masks"]    # (M, H, W) uint8
        ego_frames_all  = wc["ego_frames"]    # (M, H, W, 3) uint8

        n_frames = len(depth_maps)
        n_avail = min(n_frames, warp_frames_all.shape[0], ego_frames_all.shape[0])

        # Load exo frames at training resolution, then resize per-frame to Pi3X HW.
        frame_stride = int(getattr(self.exact_args, "online_frame_stride", 1))
        exo_frames_full = load_online_video_frames(
            exo_path, height=height, width=width,
            frame_stride=frame_stride, max_video_frames=max_frames,
        )

        T_world_exo = exo_calib.T_world_cam  # static exo pose

        cond_all = np.zeros((win_count, win, height, width, 3), dtype=np.uint8)
        mask_all = np.zeros((win_count, win, height, width), dtype=np.uint8)
        ego_all  = np.zeros((win_count, win, height, width, 3), dtype=np.uint8)

        mem = KeyframeMemory(voxel, recency_voxelize=True)
        gray = {}
        for c in range(win_count):
            if c > 0:
                for fi in range((c - 1) * win, c * win):
                    if fi >= n_avail or fi % stride != 0:
                        continue
                    ph, pw = pi3x_hw[fi]
                    exo_pil = exo_frames_full[fi].resize((pw, ph), Image.BILINEAR)
                    exo_np = np.array(exo_pil, dtype=np.uint8)
                    # Motion mask from warped-exo (ego-view proxy), same thresh as ego path.
                    g = np.asarray(
                        Image.fromarray(warp_frames_all[fi]).convert("L"))
                    gray[fi] = g
                    prev = gray.get(fi - stride)
                    dyn = (_train_memory_motion_mask(prev, g, thresh=motion_thresh)
                           if prev is not None else None)
                    rgb_mem = augment_memory_frame(exo_np, aug_strength)
                    mem.add_frame(depth_maps[fi], rgb_mem, pi3x_Ks[fi],
                                  T_world_exo, timestamp=fi,
                                  dynamic_mask=dyn, source=SOURCE_EXO)

            start = c * win
            for j in range(win):
                fidx = min(start + j, n_avail - 1)
                ego_all[c, j] = ego_frames_all[fidx]
                if c == 0 or len(mem.xyz_world) == 0:
                    cond_all[c, j] = warp_frames_all[fidx]
                    mask_all[c, j] = warp_masks_all[fidx]
                    continue
                m_rgb, m_mask, _ = mem.render_to_ego(
                    get_ego_world_pose(ego_calib, fidx),
                    ego_calib.intrinsics, height, width)
                h_rgb, h_mask = composite_hybrid(
                    warp_frames_all[fidx], warp_masks_all[fidx],
                    np.array(m_rgb), np.array(m_mask))
                cond_all[c, j] = h_rgb
                mask_all[c, j] = h_mask

        del exo_frames_full
        np.save(str(paths["cond"]), cond_all)
        np.save(str(paths["mask"]), mask_all)
        np.save(str(paths["ego"]),  ego_all)
        print(json.dumps({"event": "mem_window_cache_warp", "row_index": row_idx,
                          "cache": "miss", "windows": int(win_count)}), flush=True)
        return {k: str(v) for k, v in paths.items()}

    def sample_case(self, row_index: int, prepare_index: int) -> dict:
        row_index = int(row_index)
        rec = self.records[row_index]
        row = rec["row"]
        num_frames = int(self.exact_args.num_frames)
        height = int(self.exact_args.height)
        width = int(self.exact_args.width)
        frame_stride = int(getattr(self.exact_args, "online_frame_stride", 1))
        max_video_frames = int(getattr(self.exact_args, "online_max_video_frames", 33))
        use_plan_b = bool(getattr(self.exact_args, "exo_concat_warp", False))
        use_warped_latent = bool(getattr(self.exact_args, "use_warped_latent", False))
        # Build per-token ego-projected positions for either B4 (self-attn history)
        # or exo_ref-warprope (attn2 exo cross-attn) — same position math, different consumer.
        use_warp_rope = bool(getattr(self.exact_args, "use_warp_rope", False)) or bool(
            getattr(self.exact_args, "exo_ref_warprope", False)
        )
        use_egox_widthcat = bool(getattr(self.exact_args, "egox_widthcat", False))
        use_dual_stream = bool(getattr(self.exact_args, "dual_stream", False))
        use_plan_a = bool(getattr(self.exact_args, "exo_as_history_long", False))
        use_exo_ref = bool(getattr(self.exact_args, "exo_ref", False))

        warp_cache_file = rec.get("warp_cache_file")
        warp_cache_ok = warp_cache_file is not None and Path(warp_cache_file).exists()

        use_memory = (bool(getattr(self.exact_args, "use_memory", False))
                      and (rec.get("ego_mem") is not None or rec.get("mem_npy") is not None))
        use_ego_memory = bool(getattr(self.exact_args, "use_ego_memory", False))

        # --- Persistent-memory fast path: pick a window and read its precomputed
        # cond/mask/ego from the mmap .npy caches.  A window slice is a few-MB read,
        # so there is no live point-cloud build NOR full-NPZ decompress per step.
        mem_npy = rec.get("mem_npy")
        if use_memory and mem_npy is not None:
            cond = np.load(mem_npy["cond"], mmap_mode="r")
            mask = np.load(mem_npy["mask"], mmap_mode="r")
            ego = np.load(mem_npy["ego"], mmap_mode="r")
            win_count = int(cond.shape[0])
            mw_rng = random.Random(opt.stable_seed_from_parts(
                int(self.exact_args.seed), "exo_ego_memwin",
                str(row_index), int(prepare_index)))
            c = mw_rng.randint(0, win_count - 1)
            start = c * num_frames
            chunk_indices = list(range(start, start + num_frames))

            warp_frames = [Image.fromarray(np.ascontiguousarray(cond[c, j]))
                           for j in range(num_frames)]
            warp_mask_frames = [Image.fromarray(np.ascontiguousarray(mask[c, j]), mode="L")
                                for j in range(num_frames)]
            target_frames = [Image.fromarray(np.ascontiguousarray(ego[c, j]))
                             for j in range(num_frames)]
            condition_frame = target_frames[0]
            sink_frame = Image.fromarray(np.ascontiguousarray(ego[0, 0])).resize((width, height))
            seq = f"exo_ego:{row.get('take_name', row_index)}:{start}:{prepare_index}"

            # Ego memory: sample a past window with similar camera orientation.
            memory_frames = None
            chosen_c = None
            _MEM_MIN_GAP = 2      # minimum window gap
            _MEM_TOP_K   = 3
            _MEM_SIM_THR = 0.5
            _MEM_DROP_P  = 0.1
            if use_ego_memory and c >= _MEM_MIN_GAP:
                ego_calib = rec.get("ego_calib")
                if ego_calib is not None:
                    fwd_cur = get_ego_world_pose(ego_calib, c * num_frames + num_frames // 2)[:3, 2]
                    candidates: list[tuple[float, int]] = []
                    for c_mem in range(0, c - _MEM_MIN_GAP + 1):
                        mid_frame = c_mem * num_frames + num_frames // 2
                        fwd_mem = get_ego_world_pose(ego_calib, mid_frame)[:3, 2]
                        sim = float(np.dot(fwd_cur / (np.linalg.norm(fwd_cur) + 1e-8),
                                           fwd_mem / (np.linalg.norm(fwd_mem) + 1e-8)))
                        candidates.append((sim, c_mem))
                    if candidates:
                        candidates.sort(key=lambda x: x[0], reverse=True)
                        best_sim = candidates[0][0]
                        if best_sim >= _MEM_SIM_THR or mw_rng.random() > _MEM_DROP_P:
                            top_pool = candidates[: _MEM_TOP_K]
                            _, chosen_c = mw_rng.choice(top_pool)
                            memory_frames = [
                                Image.fromarray(np.ascontiguousarray(cond[chosen_c, j]))
                                for j in range(num_frames)
                            ]

            return {
                "condition_frame": condition_frame,
                "sink_frame": sink_frame,
                "prompt": str(row.get("prompt", "")),
                "prompt_raw": str(row.get("prompt", "")),
                "row": row,
                "seq": seq,
                "target_frames": target_frames,
                "target_indices": chunk_indices,
                "warp_frames": warp_frames,
                "warp_mask_frames": warp_mask_frames,
                "exo_frames_chunk": None,
                "warp_grids": None,
                "memory_frames": memory_frames,
                "metadata": {
                    "chunk_start": start,
                    "chunk_indices": chunk_indices,
                    "take_name": row.get("take_name", ""),
                    "cam_uid": row.get("cam_uid", ""),
                    "seq": seq,
                    "memory_chunk": chosen_c if memory_frames is not None else None,
                },
            }

        if use_ego_memory and warp_cache_ok and not (use_memory and rec.get("mem_npy") is not None):
            # Ego-memory-only path: randomly pick current chunk c from the multi-window
            # warp_cache, then retrieve a PRIOR chunk c' < c with similar viewpoint →
            # history_long. Temporal order is correct: memory (c') before current (c),
            # matching inference behaviour. No KeyframeMemory / mem_npy needed.
            wc = np.load(warp_cache_file)
            warp_all = wc["warp_frames"]   # [M, H, W, 3]  M = mem_window_count * num_frames
            mask_all = wc["warp_masks"]    # [M, H, W]
            ego_all  = wc["ego_frames"]    # [M, H, W, 3]
            total_frames = int(warp_all.shape[0])
            win_count = max(1, total_frames // num_frames)
            if bool(getattr(self.exact_args, "dual_chunk_history", False)):
                print(json.dumps({"event": "dual_chunk_window", "take": row.get("take_name", ""),
                                  "total_frames": total_frames, "win_count": win_count}), flush=True)

            mw_rng = random.Random(opt.stable_seed_from_parts(
                int(self.exact_args.seed), "exo_ego_egomem",
                str(row_index), int(prepare_index)))
            c = mw_rng.randint(0, win_count - 1)
            start = c * num_frames
            chunk_indices = list(range(start, min(start + num_frames, total_frames)))

            warp_frames     = [Image.fromarray(np.ascontiguousarray(warp_all[start + j]))
                               for j in range(num_frames)]
            warp_mask_frames = [Image.fromarray(np.ascontiguousarray(mask_all[start + j]), mode="L")
                                for j in range(num_frames)]
            target_frames   = [Image.fromarray(np.ascontiguousarray(ego_all[start + j]))
                               for j in range(num_frames)]
            condition_frame = target_frames[0]
            sink_frame = Image.fromarray(np.ascontiguousarray(ego_all[0])).resize((width, height))
            seq = f"exo_ego:{row.get('take_name', row_index)}:{start}:{prepare_index}"

            # Similar-viewpoint retrieval from chunks BEFORE current (c' < c-1).
            # memory_frames = GT ego frames of c', injected into history_long.
            # This simulates inference: c' was generated earlier, now conditioning chunk c.
            _MEM_MIN_GAP = 1
            _MEM_TOP_K   = 3
            _MEM_SIM_THR = 0.5
            _MEM_DROP_P  = 0.1
            memory_frames = None
            memory_frames_dissimilar = None
            chosen_c = None
            if c >= _MEM_MIN_GAP:
                ego_calib = rec.get("ego_calib")
                if ego_calib is not None:
                    fwd_cur = get_ego_world_pose(ego_calib, start + num_frames // 2)[:3, 2]
                    candidates: list[tuple[float, int]] = []
                    for c_mem in range(0, c - _MEM_MIN_GAP + 1):
                        mid = c_mem * num_frames + num_frames // 2
                        fwd_mem = get_ego_world_pose(ego_calib, mid)[:3, 2]
                        sim = float(np.dot(fwd_cur / (np.linalg.norm(fwd_cur) + 1e-8),
                                           fwd_mem / (np.linalg.norm(fwd_mem) + 1e-8)))
                        candidates.append((sim, c_mem))
                    if candidates:
                        candidates.sort(key=lambda x: x[0], reverse=True)
                        best_sim = candidates[0][0]
                        if best_sim >= _MEM_SIM_THR or mw_rng.random() > _MEM_DROP_P:
                            _, chosen_c = mw_rng.choice(candidates[:_MEM_TOP_K])
                            # Similar: GT ego frames → history_long last 9 slots
                            memory_frames = [
                                Image.fromarray(np.ascontiguousarray(
                                    ego_all[chosen_c * num_frames + j]))
                                for j in range(num_frames)
                            ]
                            # Dissimilar: least-similar candidate → history_long first 7 slots.
                            # Only active when --ego_mem_complementary is set.
                            if bool(getattr(self.exact_args, "ego_mem_complementary", False)):
                                dis_pool = [ci for _, ci in candidates[-(min(_MEM_TOP_K, len(candidates)))::]
                                            if ci != chosen_c]
                                if dis_pool:
                                    chosen_c_dis = mw_rng.choice(dis_pool)
                                    memory_frames_dissimilar = [
                                        Image.fromarray(np.ascontiguousarray(
                                            ego_all[chosen_c_dis * num_frames + j]))
                                        for j in range(num_frames)
                                    ]

            # 7B2D: rotation-warped ego-projected RoPE positions for history_long tokens.
            # Active when --ego_hist_long_rope is set and a memory chunk was retrieved.
            history_long_rope_positions = None
            history_long_rope_valid = None
            if (
                chosen_c is not None
                and bool(getattr(self.exact_args, "ego_hist_long_rope", False))
                and ego_calib is not None
            ):
                vae_spatial = 8
                try:
                    y_pos, x_pos, vld = build_ego_history_long_rope_positions(
                        ego_calib=ego_calib,
                        chunk_abs_mem=chosen_c * num_frames,
                        chunk_abs_cur=start,
                        render_sq=height,
                        h_lat=height // vae_spatial,
                        w_lat=width // vae_spatial,
                        n_lat=int(self.exact_args.num_latent_frames_per_chunk)
                              if hasattr(self.exact_args, "num_latent_frames_per_chunk")
                              else 9,
                        num_frames=num_frames,
                        patch_size_spatial=2,
                    )
                    history_long_rope_positions = np.stack([y_pos, x_pos], axis=0)  # [2, n_lat, h_tok, w_tok]
                    history_long_rope_valid = vld  # [n_lat, h_tok, w_tok]
                except Exception:
                    pass  # silently fall back to canonical positions

            # Dual-chunk history: select latent frames from the PREVIOUS chunk's
            # ego frames (available from the same cache) via optical flow.
            prev_ego_frames = None
            prev_ego_selected_latent_indices = None
            if bool(getattr(self.exact_args, "dual_chunk_history", False)) and c >= 1:
                pstart = (c - 1) * num_frames
                prev_ego_frames = [Image.fromarray(np.ascontiguousarray(ego_all[pstart + j]))
                                   for j in range(num_frames)]
                prev_ego_selected_latent_indices = select_prev_chunk_latent_indices(
                    prev_ego_frames,
                    vae_temporal_factor=4,
                    n_select=int(getattr(self.exact_args, "dual_chunk_n_frames", 4)),
                    mode=str(getattr(self.exact_args, "dual_chunk_flow_mode", "mixed")),
                )

            return {
                "condition_frame": condition_frame,
                "sink_frame": sink_frame,
                "prompt": str(row.get("prompt", "")),
                "prompt_raw": str(row.get("prompt", "")),
                "row": row,
                "seq": seq,
                "target_frames": target_frames,
                "target_indices": chunk_indices,
                "warp_frames": warp_frames,
                "warp_mask_frames": warp_mask_frames,
                "exo_frames_chunk": None,
                "warp_grids": None,
                "warp_rope_positions": None,
                "warp_rope_valid": None,
                "history_long_rope_positions": history_long_rope_positions,
                "history_long_rope_valid": history_long_rope_valid,
                "memory_frames_dissimilar": memory_frames_dissimilar,
                "memory_frames": memory_frames,
                "prev_ego_frames": prev_ego_frames,
                "prev_ego_selected_latent_indices": prev_ego_selected_latent_indices,
                "metadata": {
                    "chunk_start": start,
                    "chunk_indices": chunk_indices,
                    "take_name": row.get("take_name", ""),
                    "cam_uid": row.get("cam_uid", ""),
                    "seq": seq,
                    "memory_chunk": chosen_c if memory_frames is not None else None,
                },
            }

        # Dual-chunk: defaults (set in the warp_cache_ok branch when applicable).
        prev_ego_frames = None
        prev_ego_selected_latent_indices = None
        if warp_cache_ok:
            # Fast path: load pre-computed warp + ego frames from NPZ (no mp4 decode, no warp math)
            wc = np.load(warp_cache_file)
            warp_all = wc["warp_frames"]
            mask_all = wc["warp_masks"]
            ego_arr = wc["ego_frames"]
            n_cached = int(ego_arr.shape[0])
            # Dual-chunk: cache was built one chunk EARLIER (precompute shifted -num_frames),
            # so the official (prompt-aligned) window is chunk 1 = the TARGET, and chunk 0 is
            # its preceding chunk → history_long/mid.
            if bool(getattr(self.exact_args, "dual_chunk_history", False)) and n_cached >= 2 * num_frames:
                start = num_frames
                prev_ego_frames = [Image.fromarray(ego_arr[j]) for j in range(num_frames)]
                prev_ego_selected_latent_indices = select_prev_chunk_latent_indices(
                    prev_ego_frames, vae_temporal_factor=4,
                    n_select=int(getattr(self.exact_args, "dual_chunk_n_frames", 4)),
                    mode=str(getattr(self.exact_args, "dual_chunk_flow_mode", "mixed")),
                )
                print(json.dumps({"event": "dual_chunk_window", "take": row.get("take_name", ""),
                                  "n_cached": n_cached, "target_start": start,
                                  "selected_idx": prev_ego_selected_latent_indices}), flush=True)
            else:
                start = 0
            warp_frames = [Image.fromarray(warp_all[start + i]) for i in range(num_frames)]
            warp_mask_frames = [Image.fromarray(mask_all[start + i]) for i in range(num_frames)]
            ego_frames = [Image.fromarray(ego_arr[i]) for i in range(n_cached)]
            chunk_indices = list(range(start, start + num_frames))

            # Plan B / EgoX widthcat / Plan A / Dual-Stream: need raw exo frames for encoding.
            # Fixed-window training: load the raw exo window starting at frame_start so it
            # matches the warped frames cached for that same window.
            exo_frames_chunk = None
            if use_plan_b or use_egox_widthcat or use_dual_stream or use_plan_a or use_exo_ref:
                exo_raw = load_online_video_frames(
                    rec["exo_path"], height=height, width=width,
                    frame_stride=frame_stride, max_video_frames=max_video_frames,
                    start_frame=int(rec.get("frame_start", 0) or 0),
                )
                exo_frames_chunk = [exo_raw[i].resize((width, height)) for i in chunk_indices]
        else:
            # Slow fallback: decode mp4 + compute warp on the fly (warp cache not yet built).
            # This path samples a RANDOM start from frame 0 and is incompatible with
            # fixed-window training (frame_start>0). Precompute builds the window cache
            # upfront, so this should never trigger for fixed-window runs — fail loud
            # rather than silently train on the wrong (frame-0) window.
            if int(rec.get("frame_start", 0) or 0) != 0:
                raise RuntimeError(
                    f"Fixed-window row (frame_start={rec.get('frame_start')}) hit the slow "
                    f"fallback path (warp cache missing). Ensure precompute built the window "
                    f"cache for exo={rec['exo_path']}."
                )
            n = rec["n_exo_frames"]
            exo_frames = load_online_video_frames(
                rec["exo_path"], height=height, width=width,
                frame_stride=frame_stride, max_video_frames=max_video_frames,
            )
            if n < num_frames:
                raise ValueError(
                    f"Exo video {row['exo_video']} has {n} frames, need {num_frames}."
                )
            rng = random.Random(
                opt.stable_seed_from_parts(int(self.exact_args.seed), "exo_ego_training",
                                           str(row_index), int(prepare_index))
            )
            min_warp_coverage = float(getattr(self.exact_args, "min_warp_coverage", 0.0))
            for _retry in range(6):
                start = rng.randint(0, n - num_frames)
                chunk_indices = list(range(start, start + num_frames))
                if min_warp_coverage <= 0.0 or _retry == 5:
                    break
                check_idxs = [chunk_indices[0], chunk_indices[len(chunk_indices) // 2], chunk_indices[-1]]
                coverages = []
                for fi in check_idxs:
                    T_world_ego = get_ego_world_pose(rec["ego_calib"], fi)
                    _, mask = _cross_view_warp_single(
                        exo_frame_pil=exo_frames[fi], depth_map=rec["depth_maps"][fi],
                        pi3x_K=rec["pi3x_Ks"][fi], pi3x_h=rec["pi3x_hw"][fi][0],
                        pi3x_w=rec["pi3x_hw"][fi][1], T_world_exo=rec["exo_calib"].T_world_cam,
                        T_world_ego=T_world_ego, ego_intr=rec["ego_calib"].intrinsics,
                        target_h=height, target_w=width,
                    )
                    coverages.append(float(np.array(mask).mean()) / 255.0)
                if float(np.mean(coverages)) >= min_warp_coverage:
                    break

            ego_frames = load_online_video_frames(
                rec["ego_path"], height=height, width=width,
                frame_stride=frame_stride, max_video_frames=max_video_frames,
            )
            if len(ego_frames) < num_frames:
                raise ValueError(
                    f"Ego video {row['ego_video']} has {len(ego_frames)} frames, need {num_frames}."
                )

            warp_frames, warp_mask_frames = [], []
            for frame_idx in chunk_indices:
                T_world_ego = get_ego_world_pose(rec["ego_calib"], frame_idx)
                warped, mask = _cross_view_warp_single(
                    exo_frame_pil=exo_frames[frame_idx], depth_map=rec["depth_maps"][frame_idx],
                    pi3x_K=rec["pi3x_Ks"][frame_idx], pi3x_h=rec["pi3x_hw"][frame_idx][0],
                    pi3x_w=rec["pi3x_hw"][frame_idx][1], T_world_exo=rec["exo_calib"].T_world_cam,
                    T_world_ego=T_world_ego, ego_intr=rec["ego_calib"].intrinsics,
                    target_h=height, target_w=width,
                )
                warp_frames.append(warped)
                warp_mask_frames.append(mask)
            exo_frames_chunk = [exo_frames[i].resize((width, height)) for i in chunk_indices]

        target_frames = [ego_frames[i] for i in chunk_indices]
        condition_frame = target_frames[0]
        # sink = first frame of the TARGET window (official, prompt-aligned); for dual-chunk
        # start>0 this is the official window's frame 0, matching inference.
        sink_frame = ego_frames[chunk_indices[0]].resize((width, height))

        # Oracle / leakage: replace the warp CONTENT with the TARGET ego GT itself
        # (full coverage, no holes, no cross-view error). This is an upper-bound probe,
        # NOT deployable: it isolates "conditioning quality" from "model capacity".
        # If plastic artifacts vanish under this perfect warp, the bottleneck is the
        # warp (holes/geometry) → invest in fill/multicam/interp; if they persist, the
        # bottleneck is the model/decoder → warp improvements won't help.
        if bool(getattr(self.exact_args, "leak_ego_warp", False)):
            _exo_warp_preview = list(warp_frames)  # exo warp (holey) before swap, for dump
            warp_frames = list(target_frames)
            _lw, _lh = warp_frames[0].size
            _full_vis = Image.fromarray(np.full((_lh, _lw), 255, dtype=np.uint8))
            warp_mask_frames = [_full_vis for _ in range(len(warp_frames))]
            # One-shot visual dump: side-by-side [exo warp | leaked ego-gt warp | ego GT]
            # so the perfect-conditioning oracle can be eyeballed before/while training.
            _dump_dir = os.environ.get("WAH_DUMP_LEAK_WARP", "")
            if _dump_dir and not getattr(ExoEgoIterableDataset, "_leak_dumped", False):
                try:
                    os.makedirs(_dump_dir, exist_ok=True)
                    _tk = str(row.get("take_name", "take")).replace("/", "_")
                    for _j in range(len(warp_frames)):
                        _ew = _exo_warp_preview[_j].resize((_lw, _lh))
                        _lk = warp_frames[_j]
                        _gt = target_frames[_j].resize((_lw, _lh))
                        _row = Image.new("RGB", (_lw * 3, _lh))
                        _row.paste(_ew.convert("RGB"), (0, 0))
                        _row.paste(_lk.convert("RGB"), (_lw, 0))
                        _row.paste(_gt.convert("RGB"), (_lw * 2, 0))
                        _row.save(os.path.join(_dump_dir, f"{_tk}_f{_j:02d}.png"))
                    ExoEgoTrainingCache._leak_dumped = True
                    print(json.dumps({"event": "leak_warp_dump", "dir": _dump_dir,
                                      "take": _tk, "n": len(warp_frames),
                                      "layout": "exo_warp|leak_ego_gt|ego_gt"}), flush=True)
                except Exception as _e:
                    print(f"[leak_warp_dump] skipped: {_e}", flush=True)

        # Plan B Level-2: build per-latent-frame backward grids + clean exo for VAE.
        warp_grids = None
        if use_warped_latent:
            if warp_cache_ok:
                exo_full = load_online_video_frames(
                    rec["exo_path"], height=height, width=width,
                    frame_stride=frame_stride, max_video_frames=max_video_frames,
                )
                if exo_frames_chunk is None:
                    exo_frames_chunk = [exo_full[i].resize((width, height)) for i in chunk_indices]
            else:
                exo_full = exo_frames  # slow path: full exo list already loaded
            gt_exo_intr = (
                rec["exo_calib"].intrinsics
                if str(getattr(self.exact_args, "warp_mode", "gt")) == "gt" else None
            )
            warp_grids = build_chunk_warp_grids(
                rec["depth_maps"], rec["pi3x_Ks"], rec["pi3x_hw"], exo_full,
                rec["exo_calib"], rec["ego_calib"], chunk_indices, height, width,
                int(self.exact_args.num_latent_frames_per_chunk), gt_exo_intr=gt_exo_intr,
            )

        # Plan B4 (True MosaicMem / Warped RoPE): per-token forward projection positions.
        warp_rope_positions_np = None  # [2, n_lat, h_tok, w_tok] float32  (y/x stacked)
        warp_rope_valid_np = None      # [n_lat, h_tok, w_tok] bool
        if use_warp_rope and rec.get("depth_maps") is not None:
            if exo_frames_chunk is None:
                exo_raw = load_online_video_frames(
                    rec["exo_path"], height=height, width=width,
                    frame_stride=frame_stride, max_video_frames=max_video_frames,
                )
                exo_frames_chunk = [exo_raw[i].resize((width, height)) for i in chunk_indices]
            vae_spatial = 8
            h_lat = height // vae_spatial
            w_lat = width // vae_spatial
            n_lat = int(self.exact_args.num_latent_frames_per_chunk)
            gt_exo_intr_rope = (
                rec["exo_calib"].intrinsics
                if str(getattr(self.exact_args, "warp_mode", "gt")) == "gt" else None
            )
            depth_maps_chunk = [rec["depth_maps"][ci] for ci in chunk_indices]
            pi3x_Ks_chunk = [rec["pi3x_Ks"][ci] for ci in chunk_indices]
            pi3x_hw_chunk = [rec["pi3x_hw"][ci] for ci in chunk_indices]
            y_pos, x_pos, valid = build_chunk_warp_rope_positions(
                exo_chunk=exo_frames_chunk,
                depth_maps=depth_maps_chunk,
                pi3x_Ks=pi3x_Ks_chunk,
                pi3x_hw=pi3x_hw_chunk,
                T_world_exo=rec["exo_calib"].T_world_cam,
                ego_calib=rec["ego_calib"],
                chunk_abs=chunk_indices[0],
                H=height, W=width, h_lat=h_lat, w_lat=w_lat,
                n_lat=n_lat,
                warp_mode=str(getattr(self.exact_args, "warp_mode", "gt")),
                gt_exo_intr=gt_exo_intr_rope,
                patch_size_spatial=2,
            )  # each [n_lat, h_tok, w_tok]
            warp_rope_positions_np = np.stack([y_pos, x_pos], axis=0)  # [2, n_lat, h_tok, w_tok]
            warp_rope_valid_np = valid

        # Ego memory: sample a past chunk with similar camera orientation (slow path).
        memory_frames_slow = None
        _MEM_MIN_GAP_S = 2
        _MEM_TOP_K_S   = 3
        _MEM_SIM_THR_S = 0.5
        _MEM_DROP_P_S  = 0.1
        if use_ego_memory and start >= _MEM_MIN_GAP_S * num_frames:
            ego_calib_s = rec.get("ego_calib")
            if ego_calib_s is not None and len(ego_frames) >= start + num_frames:
                fwd_cur_s = get_ego_world_pose(ego_calib_s, start + num_frames // 2)[:3, 2]
                mem_rng = random.Random(opt.stable_seed_from_parts(
                    int(self.exact_args.seed), "ego_memory_slow", str(row_index), int(prepare_index)))
                candidates_s: list[tuple[float, int]] = []
                max_lookback = 8
                for c_s in range(start // num_frames - _MEM_MIN_GAP_S,
                                 max(0, start // num_frames - max_lookback) - 1, -1):
                    s_mem = c_s * num_frames
                    if s_mem + num_frames > len(ego_frames):
                        continue
                    mid_s = s_mem + num_frames // 2
                    fwd_mem_s = get_ego_world_pose(ego_calib_s, mid_s)[:3, 2]
                    sim_s = float(np.dot(fwd_cur_s / (np.linalg.norm(fwd_cur_s) + 1e-8),
                                         fwd_mem_s / (np.linalg.norm(fwd_mem_s) + 1e-8)))
                    candidates_s.append((sim_s, s_mem))
                if candidates_s:
                    candidates_s.sort(key=lambda x: x[0], reverse=True)
                    best_sim_s = candidates_s[0][0]
                    if best_sim_s >= _MEM_SIM_THR_S or mem_rng.random() > _MEM_DROP_P_S:
                        _, chosen_s = mem_rng.choice(candidates_s[: _MEM_TOP_K_S])
                        memory_frames_slow = [ego_frames[chosen_s + j] for j in range(num_frames)]

        seq = f"exo_ego:{row.get('take_name', row_index)}:{start}:{prepare_index}"
        return {
            "condition_frame": condition_frame,
            "sink_frame": sink_frame,
            "prompt": str(row.get("prompt", "")),
            "prompt_raw": str(row.get("prompt", "")),
            "row": row,
            "seq": seq,
            "target_frames": target_frames,
            "target_indices": chunk_indices,
            "warp_frames": warp_frames,
            "warp_mask_frames": warp_mask_frames,
            "exo_frames_chunk": exo_frames_chunk,
            "warp_grids": warp_grids,
            "warp_rope_positions": warp_rope_positions_np,
            "warp_rope_valid": warp_rope_valid_np,
            "memory_frames": memory_frames_slow,
            "prev_ego_frames": prev_ego_frames,
            "prev_ego_selected_latent_indices": prev_ego_selected_latent_indices,
            "metadata": {
                "chunk_start": start,
                "chunk_indices": chunk_indices,
                "take_name": row.get("take_name", ""),
                "cam_uid": row.get("cam_uid", ""),
                "seq": seq,
            },
        }


def build_exo_ego_training_cache(df, exact_args, device: torch.device) -> ExoEgoTrainingCache:
    rows = [row.to_dict() if hasattr(row, "to_dict") else dict(row) for _, row in df.iterrows()]
    return ExoEgoTrainingCache(rows, exact_args, device)
