#!/usr/bin/env python3
"""
Exo→Ego inference: given an Ego-Exo4D take, cross-view warp the exo video
into the ego viewpoint and generate the ego video with WarpAsHistoryPipeline.

Usage:
    python scripts/infer_exo_to_ego.py \
        --exo_video  /path/to/take/frame_aligned_videos/downscaled/448/cam01.mp4 \
        --ego_video  /path/to/take/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 \
        --traj_dir   /path/to/take/trajectory \
        --cam_uid    cam01 \
        --lora_path  runs/exo_to_ego_lora_full/lora_final.pt \
        --output     runs/infer_exo_ego_out.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os_import_done = False
try:
    import os
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    os_import_done = True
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
    """Register HeliosTransformer3DModel in diffusers' set_adapters scale mapping."""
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
from warp_as_history_rfm.training.exo_ego_data import (
    _cross_view_warp_single, _se3_inverse_np, build_backward_warp_grid,
    build_chunk_warp_rope_positions,
)
from warp_as_history_rfm.warp_latent import (
    backward_coords_to_gridsample, apply_warped_latent_video,
)
from warp_as_history_rfm.defaults import WAH_HISTORY_SIZES
from warp_as_history_rfm.defaults import WAH_NUM_LATENT_FRAMES_PER_CHUNK
from warp_as_history_rfm.cross_view_warp import (
    load_exo_calib, load_exo_calib_for_size, load_ego_calib, get_ego_world_pose,
)
from warp_as_history_rfm.rolling_point_cloud import RollingPointCloud
from warp_as_history_rfm.keyframe_memory import (
    KeyframeMemory, SOURCE_EGO, SOURCE_EXO, rectify_fisheye_to_pinhole, composite_hybrid,
)
from warp_as_history_rfm.ego_memory import EgoLatentMemory


def _memory_motion_mask(prev_gray, cur_gray, thresh=18, dilate=2):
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


def _ingest_generated_into_memory(memory, gen_frames_chunk, ego_calib, chunk_abs, args, device, S):
    """Rectify the generated ego frames -> Pi3X -> pinhole-unproject -> add to the
    persistent memory (static-masked). Mirrors the validated ego-ingestion path."""
    rect = []
    for f in gen_frames_chunk:
        sq = np.array(Image.fromarray(np.asarray(f, dtype=np.uint8)).resize((S, S), Image.BILINEAR))
        pin, _ = rectify_fisheye_to_pinhole(sq, ego_calib.intrinsics, out_size=S, fov_deg=args.mem_fov_deg)
        rect.append(Image.fromarray(pin))
    depth, Ks, hw = _run_pi3x_chunk(rect, args, device)
    rect_np = [np.array(rect[i].resize((hw[i][1], hw[i][0]), Image.BILINEAR), dtype=np.uint8) for i in range(len(rect))]
    gray = [np.asarray(Image.fromarray(x).convert("L")) for x in rect_np]
    for i in range(len(rect)):
        ref = gray[i - 1] if i > 0 else gray[min(1, len(gray) - 1)]
        dyn = _memory_motion_mask(ref, gray[i], thresh=args.mem_motion_thresh)
        memory.add_frame(depth[i], rect_np[i], Ks[i],
                         get_ego_world_pose(ego_calib, chunk_abs + i),
                         timestamp=chunk_abs + i, dynamic_mask=dyn, source=SOURCE_EGO,
                         depth_max=getattr(args, "mem_depth_max", 0.0),
                         depth_edge_rtol=getattr(args, "mem_depth_edge_rtol", 0.0))


@torch.no_grad()
def _encode_raw_exo_latents(pipe, exo_chunk, H: int, W: int, device: torch.device) -> torch.Tensor:
    """VAE-encode raw exo frames (no warp) → normalized latents [1, C, T_lat, H_lat, W_lat].

    Used by Idea 3 (--exo_as_history_long) to fill history_long with the full
    exo texture each chunk, complementing the sparse warp in history_short.
    """
    exo_video = pipe._coerce_warp_video_tensor(
        [np.array(f.convert("RGB"), dtype=np.uint8) for f in exo_chunk],
        height=H, width=W, device=device,
    )
    latents_mean, latents_std = pipe._latent_stats(device)
    n_lat = int(WAH_NUM_LATENT_FRAMES_PER_CHUNK)
    _, exo_latent = pipe.prepare_video_latents(
        exo_video, latents_mean=latents_mean, latents_std=latents_std,
        num_latent_frames_per_chunk=n_lat, dtype=torch.float32,
        device=device, generator=torch.Generator(device=device).manual_seed(0),
    )
    return exo_latent  # [1, C, n_lat, h_lat, w_lat]


@torch.no_grad()
def _compute_warped_latents(
    pipe, exo_chunk, depth_maps, pi3x_Ks, pi3x_hw,
    T_world_exo, ego_calib, chunk_abs, H, W,
    gt_exo_intr, T_ego_exo_list, warp_mode, device, generator,
):
    """Plan B Level-2 **Warped Latent** for one chunk.

    VAE-encodes the *clean* exo chunk and bilinearly grid-samples it into the
    ego latent grid (no RGB splat → no splat artifacts). Returns warp latents
    ``[1, C, n_lat, h_lat, w_lat]`` to feed ``generate_next_chunk(warp_latents=...)``.

    The grid for each latent frame uses the exo->ego geometry at the exo frame
    that the causal VAE temporal compression maps that latent frame onto
    (latent 0 <- rgb 0; latent k <- rgb 4k).
    """
    N = len(exo_chunk)
    n_lat = int(WAH_NUM_LATENT_FRAMES_PER_CHUNK)
    temporal = int(pipe.vae_scale_factor_temporal)
    h_lat = H // pipe.vae_scale_factor_spatial
    w_lat = W // pipe.vae_scale_factor_spatial

    # 1. VAE-encode the clean exo chunk (same normalization as the warp path).
    exo_video = pipe._coerce_warp_video_tensor(
        [np.array(f.convert("RGB"), dtype=np.uint8) for f in exo_chunk],
        height=H, width=W, device=device,
    )
    latents_mean, latents_std = pipe._latent_stats(device)
    _, exo_latent = pipe.prepare_video_latents(
        exo_video, latents_mean=latents_mean, latents_std=latents_std,
        num_latent_frames_per_chunk=n_lat, dtype=torch.float32,
        device=device, generator=generator,
    )  # [1, C, n_lat, h_lat, w_lat]

    # 2. One backward grid per latent frame (causal temporal mapping).
    rep_frames = [0] + [min(temporal * k, N - 1) for k in range(1, n_lat)]
    grids = []
    for fi in rep_frames:
        pi3x_h, pi3x_w = pi3x_hw[fi]
        src_u, src_v, valid = build_backward_warp_grid(
            exo_frame_pil=exo_chunk[0] if warp_mode == "pi3x_full" else exo_chunk[fi],
            depth_map=depth_maps[fi], pi3x_K=pi3x_Ks[fi],
            pi3x_h=pi3x_h, pi3x_w=pi3x_w,
            T_world_exo=T_world_exo,
            T_world_ego=get_ego_world_pose(ego_calib, chunk_abs + fi),
            ego_intr=ego_calib.intrinsics, target_h=H,
            exo_intr=gt_exo_intr,
            T_ego_exo_direct=T_ego_exo_list[fi] if T_ego_exo_list else None,
        )
        grid, _ = backward_coords_to_gridsample(
            src_u, src_v, valid, src_h=pi3x_h, src_w=pi3x_w,
            out_h=h_lat, out_w=w_lat,
        )
        grids.append(grid)

    # 3. Warp the clean exo latent into the ego grid (zeros at holes).
    return apply_warped_latent_video(exo_latent.to(torch.float32), grids)


@torch.no_grad()
def _compute_warp_rope_positions(
    pipe, exo_chunk, depth_maps, pi3x_Ks, pi3x_hw,
    T_world_exo, ego_calib, chunk_abs, H, W,
    gt_exo_intr, T_ego_exo_list, warp_mode, device,
):
    """Build ego-projected RoPE positions for warp tokens (B4 / B4.5).

    Returns:
        positions: ``[1, 3, n_lat, h_tok, w_tok]`` — (t, y_ego, x_ego) at token resolution
        valid:     ``[1, n_lat, h_tok, w_tok]`` bool — True where token is in ego FOV
    """
    n_lat = int(WAH_NUM_LATENT_FRAMES_PER_CHUNK)
    h_lat = H // pipe.vae_scale_factor_spatial
    w_lat = W // pipe.vae_scale_factor_spatial

    y_pos_np, x_pos_np, valid_np = build_chunk_warp_rope_positions(
        exo_chunk=exo_chunk,
        depth_maps=depth_maps,
        pi3x_Ks=pi3x_Ks,
        pi3x_hw=pi3x_hw,
        T_world_exo=T_world_exo,
        ego_calib=ego_calib,
        chunk_abs=chunk_abs,
        H=H, W=W, h_lat=h_lat, w_lat=w_lat,
        n_lat=n_lat,
        warp_mode=warp_mode,
        gt_exo_intr=gt_exo_intr,
        T_ego_exo_list=T_ego_exo_list,
        patch_size_spatial=2,
    )  # each [n_lat, h_tok=24, w_tok=40]

    h_tok, w_tok = y_pos_np.shape[-2], y_pos_np.shape[-1]
    official_target_start = 1 + int(sum(WAH_HISTORY_SIZES))
    t_idx = torch.arange(official_target_start, official_target_start + n_lat, dtype=torch.float32)
    t_pos = t_idx[None, :, None, None].expand(1, n_lat, h_tok, w_tok)
    y_pos = torch.from_numpy(y_pos_np).unsqueeze(0)
    x_pos = torch.from_numpy(x_pos_np).unsqueeze(0)
    positions = torch.stack([t_pos, y_pos, x_pos], dim=1)  # [1, 3, n_lat, h_tok, w_tok]
    valid = torch.from_numpy(valid_np).unsqueeze(0)         # [1, n_lat, h_tok, w_tok]
    return positions, valid


@torch.no_grad()
def _compute_warp_rope_conditioning(
    pipe, exo_chunk, depth_maps, pi3x_Ks, pi3x_hw,
    T_world_exo, ego_calib, chunk_abs, H, W,
    gt_exo_intr, T_ego_exo_list, warp_mode, device, generator,
):
    """Plan B4 (legacy): VAE-encode raw exo + build ego-projected RoPE positions.

    Kept for reference.  B4.5 callers should use ``_compute_warped_latents`` for
    content and ``_compute_warp_rope_positions`` for positions instead.
    """
    n_lat = int(WAH_NUM_LATENT_FRAMES_PER_CHUNK)
    h_lat = H // pipe.vae_scale_factor_spatial
    w_lat = W // pipe.vae_scale_factor_spatial

    exo_video = pipe._coerce_warp_video_tensor(
        [np.array(f.convert("RGB"), dtype=np.uint8) for f in exo_chunk],
        height=H, width=W, device=device,
    )
    latents_mean, latents_std = pipe._latent_stats(device)
    _, exo_latent = pipe.prepare_video_latents(
        exo_video, latents_mean=latents_mean, latents_std=latents_std,
        num_latent_frames_per_chunk=n_lat, dtype=torch.float32,
        device=device, generator=generator,
    )

    positions, valid = _compute_warp_rope_positions(
        pipe, exo_chunk, depth_maps, pi3x_Ks, pi3x_hw,
        T_world_exo, ego_calib, chunk_abs, H, W,
        gt_exo_intr, T_ego_exo_list, warp_mode, device,
    )
    return exo_latent, positions, valid


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exo_video", required=True, type=Path)
    parser.add_argument("--ego_video", required=True, type=Path,
                        help="Aria ego video — first frame used as conditioning image; "
                             "remaining frames used as ground-truth reference (not fed to model).")
    parser.add_argument("--traj_dir", required=True, type=Path)
    parser.add_argument("--cam_uid", default="cam01")
    parser.add_argument("--lora_path", default="runs/exo_to_ego_lora_full/lora_final.pt")
    parser.add_argument("--model_path", default="checkpoints/helios-distilled")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--num_frames", type=int, default=33)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pi3_pixel_limit", type=int, default=CAMERA_CONTROL_PI3_PIXEL_LIMIT)
    parser.add_argument("--pi3_conf_threshold", type=float, default=0.1)
    parser.add_argument("--frame_start", type=int, default=0,
                        help="Which frame index to start the clip from.")
    parser.add_argument("--prompt", type=str,
                        default="camctl23x. A person cooking in a kitchen, first-person egocentric view",
                        help="Text prompt. Training uses the CSV prompt column verbatim (no trigger prefix).")
    parser.add_argument("--num_chunks", type=int, default=1,
                        help="Number of consecutive 33-frame chunks to generate and concatenate.")
    parser.add_argument("--interp_factor", type=int, default=1,
                        help="Temporal upsampling factor (加帧). K>1 inserts flow-interpolated "
                             "exo frames and Slerp-interpolated ego poses so per-frame warp "
                             "displacement (disocclusion) shrinks in fast motion; the same content "
                             "is covered with K x chunks and the output is decimated back to the "
                             "native frame rate for an apples-to-apples comparison.")
    parser.add_argument("--cam_uids", type=str, default=None,
                        help="Comma-separated exo cam_uids for MULTI-CAM warp fusion (e.g. "
                             "'cam04,cam02'). With >=2 cams, each cam's warp is fused via "
                             "ego-Z Z-buffer into one denser warp (fills single-cam holes); "
                             "the sink generation / interp path is unchanged. The first cam "
                             "should match --cam_uid / --exo_video.")
    parser.add_argument("--init_from_warp", action="store_true",
                        help="Use warp frame 0 instead of GT ego frame 0 as initial conditioning.")
    parser.add_argument("--init_from_noise", action="store_true",
                        help="Use a Gaussian noise frame instead of GT ego frame 0 as initial conditioning.")
    parser.add_argument("--use_sink", action="store_true",
                        help="Global sink conditioning: reuse chunk-0 frame for all chunks instead of "
                             "last-generated-frame. Only use with LoRAs trained with sink conditioning.")
    parser.add_argument("--use_rolling_cloud", action="store_true",
                        help="Accumulate exo point cloud across chunks for denser warp frames.")
    parser.add_argument("--use_memory", action="store_true",
                        help="Persistent keyframe 3D memory: hybrid = current exo warp (short) + "
                             "accumulated static ego memory (long, from generated frames). Ingests "
                             "each generated chunk (rectify->Pi3X) and renders the memory to fill holes.")
    parser.add_argument("--use_warp_memory", action="store_true",
                        help="Warp-memory variant of --use_memory: ingest exo Pi3X depth (already "
                             "computed for warp) into the KeyframeMemory instead of running a second "
                             "Pi3X pass on generated ego frames. No extra Pi3X cost; perfect "
                             "train/inference alignment. Requires --use_memory.")
    parser.add_argument("--mem_fov_deg", type=float, default=110.0,
                        help="Rectification FOV (deg) for ego frames fed to Pi3X.")
    parser.add_argument("--mem_voxel", type=float, default=0.02, help="Memory voxel size (m).")
    parser.add_argument("--mem_no_accumulate", action="store_true",
                        help="Non-accumulating memory: reset the point cloud each chunk so the "
                             "warp for chunk c is rendered ONLY from chunk c-1 (sliding window=1), "
                             "no cross-chunk accumulation. Works with --use_memory / --use_warp_memory.")
    parser.add_argument("--mem_seed_ego_frame0", action="store_true",
                        help="Seed the memory ONCE from the real ego first frame (Pi3X) and never "
                             "update it: a non-drifting ego-domain anchor. Each chunk warp = frozen "
                             "ego-frame-0 render U per-frame exo warp. Requires --use_memory.")
    parser.add_argument("--warp_memory_only", action="store_true",
                        help="Pure-memory warp: drop the per-frame exo base layer; the warp condition "
                             "is ONLY the memory render (pure ego warp when memory is generated-ego / "
                             "ego-frame0). Chunk 0 of accumulating modes (empty memory) keeps exo. "
                             "Requires --use_memory.")
    parser.add_argument("--mem_motion_thresh", type=int, default=18,
                        help="Motion threshold for the dynamic mask (exclude moving content from memory).")
    parser.add_argument("--mem_depth_max", type=float, default=0.0,
                        help="Drop memory points farther than this depth (metres). 0 = disabled.")
    parser.add_argument("--mem_depth_edge_rtol", type=float, default=0.0,
                        help="Relative depth-gradient threshold for edge filtering. "
                             "Pixels where max(|dy|,|dx|)/depth > this are dropped. "
                             "0 = disabled. Typical value: 0.3.")
    parser.add_argument("--use_warped_latent", action="store_true",
                        help="Plan B Level-2: feed Warped Latent (VAE(clean exo) + grid_sample) "
                             "instead of VAE-encoding the splatted RGB warp frame. Requires --use_sink.")
    parser.add_argument("--use_ego_memory", action="store_true",
                        help="EgoMemory: after each chunk store the generated latent; before the "
                             "next chunk retrieve the most similar past chunk by camera orientation "
                             "and inject into latents_history_long. Requires a LoRA trained with "
                             "--use_ego_memory.")
    parser.add_argument("--ego_memory_use_warp", action="store_true",
                        help="Store warp-frame latents in the ego memory bank instead of generated "
                             "ego latents. Retrieval logic (cosine-sim by pose) is unchanged. "
                             "Eliminates the train/inference gap: training uses warp frames in "
                             "history_long, and inference does too. Requires --use_ego_memory.")
    parser.add_argument("--ego_memory_keyframes", type=int, default=8,
                        help="Max past chunks to keep in the ego memory bank (default: 8).")
    parser.add_argument("--use_warp_rope", action="store_true",
                        help="Plan B4 (True MosaicMem): feed raw exo VAE latent as warp conditioning "
                             "and replace the warp tokens' RoPE with ego-projected positions. "
                             "Mutually exclusive with --use_warped_latent. Requires --use_sink.")
    parser.add_argument("--dump_warp_latent", action="store_true",
                        help="Debug: VAE-decode the warp_latents that the model actually consumes "
                             "and save it as <out>_warplatent.mp4 for comparison with the splat <out>_warp.mp4.")
    parser.add_argument("--warp_latent_only", action="store_true",
                        help="Debug: skip the diffusion generation entirely; only emit the splat warp "
                             "and the decoded warp-latent videos (fast, no LoRA sampling). Implies --dump_warp_latent.")
    parser.add_argument("--voxel_size", type=float, default=0.02,
                        help="Voxel size (metres) for rolling point cloud downsampling (default: 0.02).")
    parser.add_argument("--max_cloud_points", type=int, default=5_000_000,
                        help="Max points in rolling cloud before voxelisation is triggered (default: 5M).")
    parser.add_argument("--warp_mode", default="gt",
                        choices=["pi3x", "gt", "pi3x_full"],
                        help="Warp generation mode (ignored when --use_rolling_cloud is set):\n"
                             "  pi3x      — Pi3X pinhole K + GT poses (default).\n"
                             "  gt        — GT KannalaBrandtK3 unproject + GT poses.\n"
                             "  pi3x_full — Pi3X K + Pi3X-estimated T_ego_exo (no GT trajectory needed).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--exo_correction_strength", type=float, default=0.0,
                        help="Pixel-space color bias correction via warp reference (fraction to remove). "
                             "0 = disabled. Corrects output pixels and history latents.")
    parser.add_argument("--latent_correction_strength", type=float, default=0.0,
                        help="Latent-space drift correction: fraction of per-channel warp-region bias "
                             "to subtract from generated latents before writing to history window. "
                             "Training-free. 0 = disabled. Typical range: 0.3–0.8.")
    parser.add_argument("--exo_as_history_long", action="store_true",
                        help="[Plan A] VAE-encode raw exo frames and inject into "
                             "history_long every chunk (via online_memory_latents, far RoPE). "
                             "Must match --exo_as_history_long at training.")
    parser.add_argument("--dual_stream", action="store_true",
                        help="[Idea 3 / Dual-Stream] VAE-encode raw exo frames into a parallel "
                             "block in history_short, sharing warp RoPE positions "
                             "(via online_exo_latents). Full exo texture alongside sparse warp. "
                             "Must match --dual_stream at training.")
    parser.add_argument("--max_sequence_length", type=int, default=512,
                        help="Text-encoder (UMT5) token budget. Raise for long prompts "
                             "(e.g. 1024 for EgoX prompts). Must match training.")
    parser.add_argument("--exo_ref", action="store_true",
                        help="[Section 14 / Route B] Exo-as-Appearance-Reference via decoupled "
                             "attn2 cross-attention. VAE-encode raw exo frames per chunk, pool to "
                             "position-free tokens, and inject into attn2 (reuse base K/V + LoRA "
                             "delta + zero-init scale). Must match --exo_ref at training.")
    parser.add_argument("--exo_ref_ckpt", default=None,
                        help="Path to exo_ref_*.pt (k/v LoRA delta + scale). Defaults to the "
                             "sibling exo_ref_final.pt next to --lora_path.")
    parser.add_argument("--exo_ref_rank", type=int, default=16,
                        help="LoRA rank for the exo K/V delta. Must match training (default 16).")
    parser.add_argument("--exo_ref_pool", type=int, nargs=3, default=[9, 8, 8],
                        help="(t,h,w) adaptive-pool size for exo tokens. Must match training.")
    return parser.parse_args()


def resolve_path(p: str | Path) -> str:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.absolute())  # absolute() preserves symlinks; resolve() follows them


def write_video(path: Path, frames: list[np.ndarray], fps: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)


def frames_to_video_array(pil_frames: list[Image.Image]) -> list[np.ndarray]:
    return [np.array(f.convert("RGB"), dtype=np.uint8) for f in pil_frames]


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
    pi3x_Ks   = [np.asarray(g["intrinsic"],  dtype=np.float64) for g in kf_geoms]
    pi3x_hw   = [(int(g["render_height"]), int(g["render_width"])) for g in kf_geoms]
    return depth_maps, pi3x_Ks, pi3x_hw


def _run_pi3x_with_ego(exo_frame, ego_frames_chunk, args, device):
    """
    Pi3X-full mode: run Pi3X on [exo_0, ego_0, ..., ego_{N-1}] together.

    Returns:
        depth_exo:      (pi3x_h, pi3x_w) depth map for the exo frame.
        K_exo:          (3,3) Pi3X pinhole intrinsic for the exo frame.
        pi3x_hw:        (pi3x_h, pi3x_w) Pi3X render resolution.
        T_ego_exo_list: list of N (4,4) T_ego_i_exo transforms (Pi3X-estimated).
    """
    renderer_cfg = Pi3XWarpRendererConfig(
        pi3_pixel_limit=args.pi3_pixel_limit,
        conf_threshold=args.pi3_conf_threshold,
    )
    renderer = Pi3XWarpRenderer(renderer_cfg)
    all_frames = [exo_frame] + list(ego_frames_chunk)
    tensors = [online_pil_to_tensor(f).unsqueeze(0) for f in all_frames]
    geometry = renderer.estimate_keyframe_geometry(tensors, device=device)
    renderer._pi3x_runtime = None

    kf_geoms = geometry["keyframe_geometries"]
    exo_geom  = kf_geoms[0]
    depth_exo = np.asarray(exo_geom["depth_map"], dtype=np.float32)
    K_exo     = np.asarray(exo_geom["intrinsic"], dtype=np.float64)
    pi3x_h    = int(exo_geom["render_height"])
    pi3x_w    = int(exo_geom["render_width"])

    # Pi3X sees Aria ego frames in video convention (90° CW from sensor).
    # Correct T_ego_exo from Pi3X (video) convention to sensor convention by
    # pre-multiplying with R_pi3x_to_sensor (90° CW rotation around Z).
    _R_pi3x_to_sensor = np.array([[0., 1., 0., 0.],
                                   [-1., 0., 0., 0.],
                                   [0., 0., 1., 0.],
                                   [0., 0., 0., 1.]], dtype=np.float64)
    T_world_exo_pi3x = np.asarray(kf_geoms[0]["source_pose"], dtype=np.float64)
    T_ego_exo_list = []
    for i in range(len(ego_frames_chunk)):
        T_world_ego_pi3x = np.asarray(kf_geoms[i + 1]["source_pose"], dtype=np.float64)
        T_ego_exo_list.append(_R_pi3x_to_sensor @ _se3_inverse_np(T_world_ego_pi3x) @ T_world_exo_pi3x)

    return depth_exo, K_exo, (pi3x_h, pi3x_w), T_ego_exo_list


def _apply_exo_correction(
    gen_frames: "list[np.ndarray]",
    warp_frames: "list[np.ndarray]",
    mask_frames: "list[np.ndarray]",
    alpha: float,
    pipe,
    pipe_state: dict,
    device,
    N: int,
    prefix_frame=None,
) -> "tuple[list[np.ndarray], np.ndarray]":
    """Estimate per-channel color bias (gen vs warp in valid regions) and correct
    the history latent in pipe_state to reduce AR color drift accumulation.

    prefix_frame: the conditioning/sink frame (PIL Image or np.ndarray) that was
    prepended by the pipeline before encoding — needed to reconstruct the full
    (n_lat-1)*4+1 pixel sequence for VAE re-encoding.

    Returns (corrected_frames_uint8, mean_delta_rgb).
    """
    total_delta = np.zeros(3, dtype=np.float64)
    total_weight = 0.0
    for gen_f, warp_f, mask_f in zip(gen_frames, warp_frames, mask_frames):
        valid = mask_f[..., 0] > 128  # (H, W) bool
        n_valid = int(valid.sum())
        if n_valid < 200:
            continue
        frame_delta = (gen_f.astype(np.float64) - warp_f.astype(np.float64))[valid].mean(axis=0)
        total_delta += frame_delta * n_valid
        total_weight += n_valid

    if total_weight < 200:
        return gen_frames, np.zeros(3, dtype=np.float32)

    mean_delta = (total_delta / total_weight).astype(np.float32)
    correction = alpha * mean_delta

    corrected = [
        np.clip(f.astype(np.float32) - correction, 0, 255).astype(np.uint8)
        for f in gen_frames
    ]

    last_lat = pipe_state.get("last_latents")
    if last_lat is not None:
        lat_mean = pipe_state.get("latents_mean", None)
        lat_std  = pipe_state.get("latents_std", None)
        n_lat    = last_lat.shape[2]
        expected_frames = (n_lat - 1) * 4 + 1

        # The pipeline encodes prefix_frame + generated frames together.
        # Prepend it so the frame count matches what VAE expects.
        if prefix_frame is not None:
            if isinstance(prefix_frame, Image.Image):
                prefix_np = np.array(prefix_frame.convert("RGB"), dtype=np.uint8)
            else:
                prefix_np = np.asarray(prefix_frame, dtype=np.uint8)[..., :3]
            frames_to_encode = [prefix_np] + corrected
        else:
            frames_to_encode = corrected

        if len(frames_to_encode) != expected_frames:
            return corrected, mean_delta  # size mismatch — skip latent update

        corr_t = torch.from_numpy(
            np.stack([f.astype(np.float32) / 127.5 - 1.0 for f in frames_to_encode])
        ).permute(3, 0, 1, 2).unsqueeze(0).to(device=device, dtype=pipe.vae.dtype)
        with torch.no_grad():
            _, corr_lat = pipe.prepare_video_latents(
                corr_t,
                latents_mean=lat_mean,
                latents_std=lat_std,
                num_latent_frames_per_chunk=n_lat,
                dtype=torch.float32,
                device=device,
                generator=torch.Generator(device=device).manual_seed(0),
            )
        pipe_state["last_latents"] = corr_lat
        # Fix: propagate the corrected latents into prev_history_latent_window so the
        # next chunk actually sees corrected history (previously last_latents was updated
        # but never written back to the window, making exo_correction_strength ineffective).
        prev_window = pipe_state.get("prev_history_latent_window")
        if prev_window is not None:
            n_chunk = corr_lat.shape[2]
            corrected_window = prev_window.clone()
            corrected_window[:, :, -n_chunk:] = corr_lat.to(
                device=corrected_window.device, dtype=corrected_window.dtype
            )
            pipe_state["prev_history_latent_window"] = corrected_window

    return corrected, mean_delta


# ---------------------------------------------------------------------------
# Temporal upsampling ("加帧"): insert flow-interpolated frames in fast motion so
# per-frame warp displacement (disocclusion) shrinks. Ego poses are interpolated
# losslessly by densifying the calibration timestamps (get_ego_world_pose Slerps
# the dense closed-loop trajectory at those sub-frame times). Output is decimated
# back to the native rate so it lines up frame-for-frame with the K=1 run.
# ---------------------------------------------------------------------------
def _warp_by_flow(img_np, flow):
    import cv2
    h, w = img_np.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = (gx + flow[..., 0]).astype(np.float32)
    map_y = (gy + flow[..., 1]).astype(np.float32)
    return cv2.remap(img_np, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _flow_interp_pair(a_np, b_np, t):
    """Flow-based interpolation at fraction t in (0,1) between RGB frames a, b."""
    import cv2
    ga = cv2.cvtColor(a_np, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b_np, cv2.COLOR_RGB2GRAY)
    f_ab = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 21, 3, 7, 1.5, 0)
    f_ba = cv2.calcOpticalFlowFarneback(gb, ga, None, 0.5, 3, 21, 3, 7, 1.5, 0)
    wa = _warp_by_flow(a_np, f_ab * t).astype(np.float32)
    wb = _warp_by_flow(b_np, f_ba * (1.0 - t)).astype(np.float32)
    return np.clip((1.0 - t) * wa + t * wb, 0, 255).astype(np.uint8)


def _interp_pil_frames(frames, K):
    """Resample a PIL-RGB frame list to K x its length via flow interpolation."""
    if K <= 1 or len(frames) < 2:
        return frames
    arr = [np.asarray(f.convert("RGB"), dtype=np.uint8) for f in frames]
    n = len(arr)
    out = []
    for j in range(n * K):
        p = j / K
        i0 = int(np.floor(p))
        if i0 >= n - 1:
            out.append(frames[n - 1])
            continue
        frac = p - i0
        if frac < 1e-6:
            out.append(frames[i0])
        else:
            out.append(Image.fromarray(_flow_interp_pair(arr[i0], arr[i0 + 1], frac)))
    return out


def _densify_calib_timestamps(ego_calib, K):
    """K x densify frame_timestamps_us so integer dense indices map to sub-frame
    times; get_ego_world_pose then Slerps the trajectory at those times."""
    if K <= 1:
        return ego_calib
    ts = np.asarray(ego_calib.frame_timestamps_us, dtype=np.float64)
    n = len(ts)
    dense = np.interp(np.arange(n * K) / K, np.arange(n), ts)
    ego_calib.frame_timestamps_us = dense.astype(np.int64)
    return ego_calib


def main():
    args = parse_args()
    if args.warp_latent_only:
        args.dump_warp_latent = True
    if (args.dump_warp_latent or args.warp_latent_only) and not args.use_warped_latent:
        raise ValueError("--dump_warp_latent / --warp_latent_only require --use_warped_latent.")
    device = torch.device(args.device)
    H, W = args.height, args.width
    N = args.num_frames
    num_chunks = max(1, args.num_chunks)

    output = args.output or (REPO_ROOT / "runs" / "infer_exo_ego_out.mp4")
    output = Path(output).expanduser()
    if not output.is_absolute():
        output = REPO_ROOT / output

    total_frames_needed = N * num_chunks + args.frame_start

    # -----------------------------------------------------------------------
    # 1. Load ALL exo frames needed across all chunks
    # -----------------------------------------------------------------------
    print(json.dumps({"event": "load_exo_frames", "path": str(args.exo_video),
                      "num_chunks": num_chunks}), flush=True)
    all_exo_frames = load_online_video_frames(
        str(args.exo_video), height=H, width=W,
        frame_stride=1, max_video_frames=total_frames_needed,
    )
    all_exo_frames = all_exo_frames[args.frame_start:]
    if len(all_exo_frames) < N * num_chunks:
        num_chunks = len(all_exo_frames) // N
        print(json.dumps({"event": "truncate_chunks", "available_chunks": num_chunks}), flush=True)
        if num_chunks == 0:
            raise ValueError(f"Exo video too short: need {N} frames, got {len(all_exo_frames)}")

    # -----------------------------------------------------------------------
    # 2. Load ALL ego frames needed
    # -----------------------------------------------------------------------
    all_ego_frames = load_online_video_frames(
        str(args.ego_video), height=H, width=W,
        frame_stride=1, max_video_frames=total_frames_needed,
    )
    all_ego_frames = all_ego_frames[args.frame_start:]

    # -----------------------------------------------------------------------
    # 3. Load camera calibrations (shared across chunks)
    # -----------------------------------------------------------------------
    exo_calib = load_exo_calib_for_size(args.traj_dir, cam_uid=args.cam_uid,
                                        target_w=W, target_h=H)
    ego_calib  = load_ego_calib(args.traj_dir, target_size=H)
    T_world_exo = exo_calib.T_world_cam

    gt_exo_intr = exo_calib.intrinsics if args.warp_mode == "gt" else None
    print(json.dumps({"event": "warp_mode", "mode": args.warp_mode,
                      "rolling_cloud": args.use_rolling_cloud}), flush=True)

    # Temporal upsampling ("加帧"): densify exo frames + ego pose timeline by
    # interp_factor, cover the same content with K x chunks, decimate at save.
    if args.interp_factor > 1:
        K = int(args.interp_factor)
        all_exo_frames = _interp_pil_frames(all_exo_frames, K)
        all_ego_frames = _interp_pil_frames(all_ego_frames, K)
        _densify_calib_timestamps(ego_calib, K)
        args.frame_start *= K
        num_chunks *= K
        print(json.dumps({"event": "temporal_interp", "factor": K,
                          "dense_exo_frames": len(all_exo_frames),
                          "num_chunks": num_chunks}), flush=True)

    # -----------------------------------------------------------------------
    # 3b. Multi-cam warp fusion setup (optional). Each listed cam's frames are
    # loaded + (if interp) densified the same way as the primary, and its static
    # exo->world pose is cached. Per-chunk warp is fused via ego-Z Z-buffer.
    # -----------------------------------------------------------------------
    multicam = False
    mc_cam_list: list[str] = []
    mc_frames: dict[str, list] = {}
    mc_Tworld: dict[str, np.ndarray] = {}
    if args.cam_uids:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent))
        from infer_exo_to_ego_multicam import (
            _cross_view_warp_with_depth as _mc_warp,
            _fuse_multicam_warps as _mc_fuse,
            discover_cameras as _mc_discover,
        )
        Kf = int(args.interp_factor)
        native_fs = args.frame_start // Kf
        native_chunks = num_chunks // Kf
        cam_filter = [c.strip() for c in args.cam_uids.split(",") if c.strip()]
        cams = _mc_discover(args.traj_dir, args.exo_video, cam_filter)
        if len(cams) >= 2:
            multicam = True
            for cam_uid, vid in cams:
                fr = load_online_video_frames(
                    str(vid), height=H, width=W, frame_stride=1,
                    max_video_frames=N * native_chunks + native_fs,
                )
                fr = fr[native_fs:][: N * native_chunks]
                if Kf > 1:
                    fr = _interp_pil_frames(fr, Kf)
                mc_frames[cam_uid] = fr
                _cal = load_exo_calib_for_size(args.traj_dir, cam_uid=cam_uid,
                                               target_w=W, target_h=H)
                mc_Tworld[cam_uid] = _cal.T_world_cam
                mc_cam_list.append(cam_uid)
            print(json.dumps({"event": "multicam_setup", "cams": mc_cam_list,
                              "frames_per_cam": {c: len(mc_frames[c]) for c in mc_cam_list}}),
                  flush=True)
        else:
            print(json.dumps({"event": "multicam_skip",
                              "reason": "fewer than 2 cams discovered",
                              "found": [c for c, _ in cams]}), flush=True)

    # -----------------------------------------------------------------------
    # 4. Load pipeline once
    # -----------------------------------------------------------------------
    from warp_as_history_rfm import WarpAsHistoryPipeline

    from warp_as_history_rfm.defaults import LORA_DISABLED_VALUES

    model_path = resolve_path(args.model_path)
    # Pass "none" / "" etc. as-is so the pipeline's LORA_DISABLED_VALUES check works.
    _raw_lora = args.lora_path.strip()
    lora_path = _raw_lora if _raw_lora.lower() in LORA_DISABLED_VALUES else resolve_path(_raw_lora)
    print(json.dumps({"event": "load_pipeline", "model": model_path, "lora": lora_path}), flush=True)
    pipe = WarpAsHistoryPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device)

    # Section 14 Route B: install exo-ref attn2 processors + load trained k/v LoRA + scale.
    if getattr(args, "exo_ref", False):
        from warp_as_history_rfm.exo_ref import install_exo_ref
        install_exo_ref(pipe.transformer, rank=int(args.exo_ref_rank))
        _exo_ckpt = args.exo_ref_ckpt
        if _exo_ckpt is None:
            # default: sibling exo_ref_*.pt mirroring the lora_path filename
            _lp = Path(lora_path)
            _exo_ckpt = str(_lp.with_name(_lp.name.replace("lora_", "exo_ref_")))
        _exo_ckpt = resolve_path(_exo_ckpt)
        _sd = torch.load(_exo_ckpt, map_location="cpu")
        _missing, _unexpected = pipe.transformer.load_state_dict(_sd, strict=False)
        _loaded = [k for k in _sd if "exo_ref" in k]
        print(json.dumps({"event": "exo_ref_loaded", "ckpt": _exo_ckpt,
                          "num_keys": len(_loaded), "rank": int(args.exo_ref_rank),
                          "pool": list(args.exo_ref_pool)}), flush=True)
        if len(_loaded) == 0:
            raise RuntimeError(f"exo_ref checkpoint {_exo_ckpt} contained no exo_ref params.")

    prompt = args.prompt

    def unwrap(r):
        v = r.frames if hasattr(r, "frames") else r
        if isinstance(v, np.ndarray):
            if v.ndim == 5: v = v[0]
            if v.ndim == 4: return [v[i] for i in range(v.shape[0])]
        if isinstance(v, (list, tuple)): return list(v)
        return [v]

    def to_uint8(arr):
        arr = np.asarray(arr)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 1) * 255 if arr.max() <= 1.0 else np.clip(arr, 0, 255)
            arr = arr.round().astype(np.uint8)
        if arr.ndim == 3 and arr.shape[0] in {1, 3, 4} and arr.shape[-1] not in {1, 3, 4}:
            arr = np.transpose(arr, (1, 2, 0))
        return arr[..., :3] if arr.shape[-1] == 4 else arr

    # -----------------------------------------------------------------------
    # 5. Loop over chunks
    # -----------------------------------------------------------------------
    all_gen_frames:  list[np.ndarray] = []
    all_warp_frames: list[np.ndarray] = []
    all_gt_frames:   list[np.ndarray] = []
    all_warplatent_frames: list[np.ndarray] = []

    cond_image = None    # non-sink mode: last generated frame, updated each chunk
    sink_image = None    # sink mode: global anchor from chunk 0, never updated
    pipe_state = None    # sink mode: autoregressive state carries latent history across chunks
    _pending_rope_positions = None  # B4: rope positions computed before pipe_state is init'd
    _pending_rope_valid = None
    _pending_exo_latents = None    # Plan A: exo latents buffered before pipe_state is init'd
    _pending_dual_exo_latents = None  # Idea 3: dual-stream exo latents buffered pre-init
    _pending_exo_ref_tokens = None    # Route B: exo-ref tokens buffered before pipe_state init

    rolling_cloud = RollingPointCloud(
        voxel_size=args.voxel_size,
        max_points=args.max_cloud_points,
    ) if args.use_rolling_cloud else None

    kf_memory = KeyframeMemory(args.mem_voxel, recency_voxelize=True) if args.use_memory else None
    ego_memory = EgoLatentMemory(max_keyframes=args.ego_memory_keyframes) if args.use_ego_memory else None

    # Seed the memory with the REAL ego first frame (Pi3X-unprojected) ONCE and never
    # update it: a non-drifting ego-domain appearance anchor. Each chunk's warp is then
    # (frozen ego-frame-0 render) U (per-frame exo->ego warp). Assumes the first ego
    # frame is given (image-to-video style conditioning).
    if kf_memory is not None and getattr(args, "mem_seed_ego_frame0", False):
        _ingest_generated_into_memory(kf_memory, [all_ego_frames[0]], ego_calib,
                                      args.frame_start, args, device, S=H)
        print(json.dumps({"event": "mem_seeded_ego_frame0",
                          "mem_points": int(len(kf_memory.xyz_world))}), flush=True)

    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * N
        chunk_abs   = args.frame_start + chunk_start  # absolute frame index for trajectory

        print(json.dumps({"event": "chunk_start", "chunk": chunk_idx,
                          "frame_range": [chunk_abs, chunk_abs + N - 1]}), flush=True)

        exo_chunk = all_exo_frames[chunk_start: chunk_start + N]
        ego_chunk = all_ego_frames[chunk_start: chunk_start + N]

        # Pi3X depth (+ optional ego poses for pi3x_full mode)
        print(json.dumps({"event": "pi3x_depth_start", "chunk": chunk_idx,
                          "num_frames": len(exo_chunk), "warp_mode": args.warp_mode}), flush=True)

        if rolling_cloud is not None or args.warp_mode != "pi3x_full":
            depth_maps, pi3x_Ks, pi3x_hw = _run_pi3x_chunk(exo_chunk, args, device)
            T_ego_exo_list = None
        else:
            # pi3x_full: joint Pi3X on exo_0 + all ego frames → relative poses
            depth_exo, K_exo, (pi3x_h, pi3x_w), T_ego_exo_list = _run_pi3x_with_ego(
                exo_chunk[0], ego_chunk, args, device,
            )
            depth_maps = [depth_exo] * N
            pi3x_Ks    = [K_exo]    * N
            pi3x_hw    = [(pi3x_h, pi3x_w)] * N

        print(json.dumps({"event": "pi3x_depth_done", "chunk": chunk_idx}), flush=True)

        # Cross-view warp
        warp_frames: list[Image.Image] = []
        mask_frames: list[Image.Image] = []

        if multicam:
            # Multi-cam warp: per cam run Pi3X on this chunk, then per frame fuse
            # all cams' splats via ego-Z Z-buffer (nearest-to-ego wins per pixel).
            cam_geo = {}
            for cam_uid in mc_cam_list:
                c_chunk = mc_frames[cam_uid][chunk_start: chunk_start + N]
                c_depth, c_K, c_hw = _run_pi3x_chunk(c_chunk, args, device)
                cam_geo[cam_uid] = (c_chunk, c_depth, c_K, c_hw)
            covs = []
            for i in range(N):
                T_world_ego_i = get_ego_world_pose(ego_calib, chunk_abs + i)
                per_cam = []
                for cam_uid in mc_cam_list:
                    c_chunk, c_depth, c_K, c_hw = cam_geo[cam_uid]
                    col, msk, dep = _mc_warp(
                        exo_frame_pil=c_chunk[i],
                        depth_map=c_depth[i], pi3x_K=c_K[i],
                        pi3x_h=c_hw[i][0], pi3x_w=c_hw[i][1],
                        T_world_exo=mc_Tworld[cam_uid],
                        T_world_ego=T_world_ego_i,
                        ego_intr=ego_calib.intrinsics, target_h=H, target_w=W,
                    )
                    per_cam.append((col, msk, dep))
                fused_color, fused_mask = _mc_fuse(per_cam)
                covs.append(float((fused_mask > 0).mean()))
                warp_frames.append(Image.fromarray(fused_color))
                mask_frames.append(Image.fromarray(fused_mask, mode="L"))
            print(json.dumps({"event": "multicam_warp_done", "chunk": chunk_idx,
                              "cams": mc_cam_list,
                              "coverage_mean": round(float(np.mean(covs)), 3)}), flush=True)
        elif rolling_cloud is not None:
            # Rolling cloud mode: accumulate this chunk's exo frames, then render from cloud
            for i in range(N):
                pi3x_h, pi3x_w = pi3x_hw[i]
                exo_np = np.array(
                    exo_chunk[i].resize((pi3x_w, pi3x_h), Image.BILINEAR),
                    dtype=np.uint8,
                )
                rolling_cloud.add_exo_frame(
                    depth_map=depth_maps[i],
                    exo_frame_np=exo_np,
                    pi3x_K=pi3x_Ks[i],
                    T_world_exo=T_world_exo,
                )
            for i in range(N):
                T_world_ego_i = get_ego_world_pose(ego_calib, chunk_abs + i)
                warped, mask = rolling_cloud.render_to_ego(
                    T_world_ego=T_world_ego_i,
                    ego_intr=ego_calib.intrinsics,
                    target_h=H,
                    target_w=W,
                )
                coverage = float(np.array(mask).mean()) / 255.0
                warp_frames.append(warped)
                mask_frames.append(mask)
            print(json.dumps({
                "event": "cross_view_warp_done",
                "chunk": chunk_idx,
                "mode": "rolling_cloud",
                "cloud_points": len(rolling_cloud.xyz_world),
                "coverage_frame0": round(coverage, 3),
            }), flush=True)
        else:
            # Per-frame warp with warp_mode support (pi3x / gt / pi3x_full)
            for i in range(N):
                T_world_ego_i = get_ego_world_pose(ego_calib, chunk_abs + i)
                warped, mask = _cross_view_warp_single(
                    exo_frame_pil=exo_chunk[0] if args.warp_mode == "pi3x_full" else exo_chunk[i],
                    depth_map=depth_maps[i],
                    pi3x_K=pi3x_Ks[i],
                    pi3x_h=pi3x_hw[i][0],
                    pi3x_w=pi3x_hw[i][1],
                    T_world_exo=T_world_exo,
                    T_world_ego=T_world_ego_i,
                    ego_intr=ego_calib.intrinsics,
                    target_h=H,
                    target_w=W,
                    exo_intr=gt_exo_intr,
                    T_ego_exo_direct=T_ego_exo_list[i] if T_ego_exo_list else None,
                )
                warp_frames.append(warped)
                mask_frames.append(mask)
            print(json.dumps({"event": "cross_view_warp_done", "chunk": chunk_idx,
                              "mode": args.warp_mode}), flush=True)

        # Persistent memory: hybrid = current exo warp (short, priority) + accumulated
        # static ego memory (long, fills holes / periphery from earlier head poses).
        if kf_memory is not None and len(kf_memory.xyz_world) > 0:
            for i in range(N):
                T_world_ego_i = get_ego_world_pose(ego_calib, chunk_abs + i)
                m_rgb, m_mask, _ = kf_memory.render_to_ego(T_world_ego_i, ego_calib.intrinsics, H, W)
                if getattr(args, "warp_memory_only", False):
                    # Pure-memory warp: drop the exo base layer entirely; the warp
                    # condition is ONLY the memory render (e.g. pure generated-ego).
                    warp_frames[i] = m_rgb
                    mask_frames[i] = m_mask
                else:
                    h_rgb, h_mask = composite_hybrid(
                        np.array(warp_frames[i]), np.array(mask_frames[i].convert("L")),
                        np.array(m_rgb), np.array(m_mask))
                    warp_frames[i] = Image.fromarray(h_rgb)
                    mask_frames[i] = Image.fromarray(h_mask, mode="L")
            print(json.dumps({"event": "memory_hybrid_applied", "chunk": chunk_idx,
                              "memory_only": bool(getattr(args, "warp_memory_only", False)),
                              "mem_points": int(len(kf_memory.xyz_world))}), flush=True)

        if args.use_sink:
            # Sink mode: chunk 0 sets the anchor; all subsequent chunks reuse it.
            if sink_image is None:
                if args.init_from_warp:
                    sink_image = warp_frames[0]
                elif args.init_from_noise:
                    noise_np = np.random.RandomState(args.seed).randint(0, 256, (H, W, 3), dtype=np.uint8)
                    sink_image = Image.fromarray(noise_np)
                else:
                    sink_image = ego_chunk[0]
            first_frame = sink_image
        else:
            # Original mode: use last generated frame as conditioning (recent ref).
            if cond_image is not None:
                first_frame = cond_image
            elif args.init_from_warp:
                first_frame = warp_frames[0]
            elif args.init_from_noise:
                noise_np = np.random.RandomState(args.seed).randint(0, 256, (H, W, 3), dtype=np.uint8)
                first_frame = Image.fromarray(noise_np)
            else:
                first_frame = ego_chunk[0]

        warp_np = [np.array(f, dtype=np.uint8) for f in warp_frames]
        mask_np = [np.array(f.convert("RGB"), dtype=np.uint8) for f in mask_frames]

        generator = torch.Generator(device=device).manual_seed(args.seed + chunk_idx)

        # Plan B Level-2: compute Warped Latent for this chunk (None -> RGB path).
        warp_latents_arg = None
        if args.use_warped_latent:
            if not args.use_sink:
                raise ValueError("--use_warped_latent currently requires --use_sink (the stateful path).")
            warp_latents_arg = _compute_warped_latents(
                pipe, exo_chunk, depth_maps, pi3x_Ks, pi3x_hw,
                T_world_exo, ego_calib, chunk_abs, H, W,
                gt_exo_intr, T_ego_exo_list, args.warp_mode, device, generator,
            )
            print(json.dumps({"event": "warped_latent", "chunk": chunk_idx,
                              "shape": list(warp_latents_arg.shape)}), flush=True)

        # Plan B4.5 (True MosaicMem): warped latent (correct content) + ego-projected RoPE.
        if getattr(args, "use_warp_rope", False):
            if not args.use_sink:
                raise ValueError("--use_warp_rope currently requires --use_sink (the stateful path).")
            # Content: backward-warped exo latent (same as --use_warped_latent).
            warp_latents_arg = _compute_warped_latents(
                pipe, exo_chunk, depth_maps, pi3x_Ks, pi3x_hw,
                T_world_exo, ego_calib, chunk_abs, H, W,
                gt_exo_intr, T_ego_exo_list, args.warp_mode, device, generator,
            )
            # Positions: forward-projected ego coordinates for each warp token.
            _rope_positions, _rope_valid = _compute_warp_rope_positions(
                pipe, exo_chunk, depth_maps, pi3x_Ks, pi3x_hw,
                T_world_exo, ego_calib, chunk_abs, H, W,
                gt_exo_intr, T_ego_exo_list, args.warp_mode, device,
            )
            # Store per-chunk positions so stage2_sample() can inject them.
            # If pipe_state already exists, inject directly; otherwise buffer for init.
            if pipe_state is not None:
                pipe_state["online_warp_rope_positions"] = _rope_positions
                pipe_state["online_warp_rope_valid"] = _rope_valid
            else:
                _pending_rope_positions = _rope_positions
                _pending_rope_valid = _rope_valid
            n_in_view = int(_rope_valid.sum().item())
            print(json.dumps({"event": "warp_rope_b45", "chunk": chunk_idx,
                              "shape": list(warp_latents_arg.shape),
                              "tokens_in_view": n_in_view}), flush=True)

        # Debug: decode the warp latents the model actually consumes, for an
        # apples-to-apples comparison against the splat warp (<out>_warp.mp4).
        if (args.dump_warp_latent or args.warp_latent_only) and warp_latents_arg is not None:
            with torch.no_grad():
                lm, ls = pipe._latent_stats(device)
                raw = warp_latents_arg.to(pipe.vae.dtype) / ls + lm
                wl_video = pipe.vae.decode(raw, return_dict=False)[0]  # [1,3,T,H,W] in [-1,1]
                wl_np = pipe.video_processor.postprocess_video(wl_video, output_type="np")
            all_warplatent_frames.extend([to_uint8(f) for f in unwrap(wl_np)])
            print(json.dumps({"event": "warplatent_decoded", "chunk": chunk_idx,
                              "frames": len(unwrap(wl_np))}), flush=True)

        if args.warp_latent_only:
            # Skip diffusion; only emit comparison videos.
            all_warp_frames.extend([to_uint8(f) for f in warp_np])
            all_gt_frames.extend(frames_to_video_array(ego_chunk))
            print(json.dumps({"event": "chunk_done", "chunk": chunk_idx,
                              "mode": "warp_latent_only"}), flush=True)
            continue

        # Plan A: encode raw exo frames → history_long every chunk (far RoPE).
        if getattr(args, "exo_as_history_long", False):
            _exo_lat = _encode_raw_exo_latents(pipe, exo_chunk, H, W, device)
            if pipe_state is not None:
                pipe_state["online_memory_latents"] = _exo_lat
            else:
                _pending_exo_latents = _exo_lat

        # Idea 3 (Dual-Stream): encode raw exo frames → parallel block in
        # history_short sharing warp RoPE positions (online_exo_latents).
        if getattr(args, "dual_stream", False):
            _exo_short = _encode_raw_exo_latents(pipe, exo_chunk, H, W, device)
            if pipe_state is not None:
                pipe_state["online_exo_latents"] = _exo_short
            else:
                _pending_dual_exo_latents = _exo_short

        # Section 14 Route B (Exo-Ref): encode this chunk's raw exo frames, pool to
        # position-free tokens, and stash for attn2 exo cross-attention. Mirrors
        # core.py training: pool_exo_tokens(exo_latent, patch_embedding, pool_thw).
        if getattr(args, "exo_ref", False):
            from warp_as_history_rfm.exo_ref import pool_exo_tokens
            _exo_ref_lat = _encode_raw_exo_latents(pipe, exo_chunk, H, W, device)
            _exo_ref_tok = pool_exo_tokens(
                _exo_ref_lat, pipe.transformer.patch_embedding,
                pool_thw=tuple(int(x) for x in args.exo_ref_pool),
            )
            if pipe_state is not None:
                pipe_state["online_exo_ref_tokens"] = _exo_ref_tok
            else:
                _pending_exo_ref_tokens = _exo_ref_tok

        # Ego memory: retrieve most similar past chunk and inject into history_long.
        if ego_memory is not None and ego_memory.num_stored > 0:
            T_world_ego_mid = get_ego_world_pose(ego_calib, chunk_abs + N // 2)
            retrieved_mem = ego_memory.retrieve(T_world_ego_mid, chunk_idx, device)
            if retrieved_mem is not None and pipe_state is not None:
                pipe_state["online_memory_latents"] = retrieved_mem
                n_mem_tok = int(retrieved_mem.shape[2])
                print(json.dumps({"event": "ego_memory_inject", "chunk": chunk_idx,
                                  "mem_tokens": n_mem_tok}), flush=True)

        if args.use_sink:
            # Sink mode: use stateful API so latent history (short/mid/long) is preserved
            # across chunks — this is what prevents inter-chunk jumps.
            if pipe_state is None:
                pipe_state = pipe.init_autoregressive_state(
                    prompt=prompt,
                    image=first_frame.convert("RGB") if isinstance(first_frame, Image.Image) else Image.fromarray(first_frame),
                    conditioning_type="warp",
                    lora_path=lora_path,
                    height=H,
                    width=W,
                    num_frames=N,
                    generator=generator,
                    output_type="np",
                    add_noise_to_warp_latents=False,
                    max_sequence_length=int(getattr(args, "max_sequence_length", 512)),
                )
                # Latent-space drift correction (training-free, warp-guided).
                if getattr(args, "latent_correction_strength", 0.0) > 0.0:
                    pipe_state["latent_correction_strength"] = float(args.latent_correction_strength)
                # Flush any pending warp-rope positions computed before init.
                if getattr(args, "use_warp_rope", False) and _pending_rope_positions is not None:
                    pipe_state["online_warp_rope_positions"] = _pending_rope_positions
                    pipe_state["online_warp_rope_valid"] = _pending_rope_valid
                # Flush pending exo latents (Plan A).
                if getattr(args, "exo_as_history_long", False) and _pending_exo_latents is not None:
                    pipe_state["online_memory_latents"] = _pending_exo_latents
                    _pending_exo_latents = None
                # Flush pending dual-stream exo latents (Idea 3).
                if getattr(args, "dual_stream", False) and _pending_dual_exo_latents is not None:
                    pipe_state["online_exo_latents"] = _pending_dual_exo_latents
                    _pending_dual_exo_latents = None
                # Flush pending exo-ref tokens (Route B).
                if getattr(args, "exo_ref", False) and _pending_exo_ref_tokens is not None:
                    pipe_state["online_exo_ref_tokens"] = _pending_exo_ref_tokens
                    _pending_exo_ref_tokens = None
            chunk_video, pipe_state = pipe.generate_next_chunk(
                pipe_state,
                warp_video=warp_np,
                warp_visibility_mask=mask_np,
                warp_latents=warp_latents_arg,
                output_type="np",
            )
            # Clear per-chunk rope positions after generation (avoid stale state).
            if getattr(args, "use_warp_rope", False) and pipe_state is not None:
                pipe_state.pop("online_warp_rope_positions", None)
                pipe_state.pop("online_warp_rope_valid", None)
            gen_frames_chunk = [to_uint8(f) for f in unwrap(chunk_video)]

            # Exo-guided correction: remove systematic color bias vs warp in valid regions.
            if pipe_state is not None and args.exo_correction_strength > 0.0:
                gen_frames_chunk, _delta = _apply_exo_correction(
                    gen_frames=gen_frames_chunk,
                    warp_frames=warp_np,
                    mask_frames=mask_np,
                    alpha=args.exo_correction_strength,
                    pipe=pipe,
                    pipe_state=pipe_state,
                    device=device,
                    N=N,
                    prefix_frame=first_frame,
                )
                print(json.dumps({"event": "exo_correction", "chunk": chunk_idx,
                                  "alpha": args.exo_correction_strength,
                                  "delta_rgb": _delta.tolist()}), flush=True)

            # Ego memory: store this chunk's latent for future retrieval.
            if ego_memory is not None and pipe_state is not None:
                T_world_ego_mid = get_ego_world_pose(ego_calib, chunk_abs + N // 2)
                if getattr(args, "ego_memory_use_warp", False):
                    # Store warp-frame latent: matches training (cond frames in history_long).
                    # No dependency on generated frames → no train/inference gap.
                    lat_mean = pipe_state.get("latents_mean", None)
                    lat_std  = pipe_state.get("latents_std", None)
                    n_lat    = pipe_state.get("num_latent_frames_per_chunk", N)
                    warp_video_t = torch.from_numpy(
                        np.stack([f.astype(np.float32) / 127.5 - 1.0 for f in warp_np])
                    ).permute(3, 0, 1, 2).unsqueeze(0).to(device=device, dtype=pipe.vae.dtype)
                    with torch.no_grad():
                        _, warp_lat = pipe.prepare_video_latents(
                            warp_video_t,
                            latents_mean=lat_mean,
                            latents_std=lat_std,
                            num_latent_frames_per_chunk=n_lat,
                            dtype=torch.float32,
                            device=device,
                            generator=torch.Generator(device=device).manual_seed(0),
                        )
                    ego_memory.add_chunk(warp_lat.float().cpu(), T_world_ego_mid, chunk_idx)
                else:
                    last_lat = pipe_state.get("last_latents")
                    if last_lat is not None:
                        ego_memory.add_chunk(last_lat.float(), T_world_ego_mid, chunk_idx)
                print(json.dumps({"event": "ego_memory_store", "chunk": chunk_idx,
                                  "mode": "warp" if getattr(args, "ego_memory_use_warp", False) else "ego",
                                  "bank_size": ego_memory.num_stored}), flush=True)
        else:
            result = pipe(
                prompt=prompt,
                image=first_frame.convert("RGB") if isinstance(first_frame, Image.Image) else Image.fromarray(first_frame),
                lora_path=lora_path,
                height=H,
                width=W,
                num_frames=N,
                generator=generator,
                output_type="np",
                warp_video=warp_np,
                warp_visibility_mask=mask_np,
                add_noise_to_warp_latents=False,
            )
            gen_frames_chunk = [to_uint8(f) for f in unwrap(result)]
            cond_image = Image.fromarray(gen_frames_chunk[-1])

        all_gen_frames.extend(gen_frames_chunk)
        all_warp_frames.extend([to_uint8(f) for f in warp_np])
        all_gt_frames.extend(frames_to_video_array(ego_chunk))

        # Ingest this chunk into the persistent memory so later chunks can render
        # them back (3D-consistent history). Skipped entirely when seeding from the
        # frozen ego first frame (memory must stay = frame 0 only).
        if kf_memory is not None and not getattr(args, "mem_seed_ego_frame0", False):
            # Non-accumulating mode: drop all prior points so the memory holds ONLY
            # the chunk we are about to ingest. Next chunk's warp is then rendered
            # from the immediately-preceding chunk alone (sliding window = 1), no
            # cross-chunk point-cloud accumulation.
            if getattr(args, "mem_no_accumulate", False):
                kf_memory.xyz_world = np.zeros((0, 3), dtype=np.float32)
                kf_memory.rgb = np.zeros((0, 3), dtype=np.uint8)
                kf_memory.ts = np.zeros((0,), dtype=np.int64)
                kf_memory.src = np.zeros((0,), dtype=np.int8)
            if getattr(args, "use_warp_memory", False):
                # Fast path: reuse the exo Pi3X depth already computed for warp.
                # No second Pi3X pass needed; T_world_exo is static.
                for i in range(len(depth_maps)):
                    ph, pw = pi3x_hw[i]
                    exo_np = np.array(
                        exo_chunk[i].resize((pw, ph), Image.BILINEAR), dtype=np.uint8)
                    kf_memory.add_frame(
                        depth_maps[i], exo_np, pi3x_Ks[i],
                        T_world_exo, timestamp=chunk_abs + i, source=SOURCE_EXO,
                        depth_max=getattr(args, "mem_depth_max", 0.0),
                        depth_edge_rtol=getattr(args, "mem_depth_edge_rtol", 0.0))
            else:
                _ingest_generated_into_memory(kf_memory, gen_frames_chunk, ego_calib,
                                              chunk_abs, args, device, S=H)
            print(json.dumps({"event": "memory_ingested", "chunk": chunk_idx,
                              "mode": "warp_exo" if getattr(args, "use_warp_memory", False) else "ego_pi3x",
                              "mem_points": int(len(kf_memory.xyz_world))}), flush=True)

        print(json.dumps({"event": "chunk_done", "chunk": chunk_idx,
                          "total_gen_frames": len(all_gen_frames)}), flush=True)

    # -----------------------------------------------------------------------
    # 6. Save outputs
    # -----------------------------------------------------------------------
    # Decimate K x temporal upsampling back to native rate so the saved video
    # has the same frame count / playback speed as the interp_factor=1 run.
    if args.interp_factor > 1:
        K = int(args.interp_factor)
        all_gen_frames = all_gen_frames[::K]
        all_warp_frames = all_warp_frames[::K]
        all_gt_frames = all_gt_frames[::K]
        print(json.dumps({"event": "temporal_decimate", "factor": K,
                          "native_frames": len(all_gen_frames)}), flush=True)
    stem = output.stem
    if not args.warp_latent_only:
        write_video(output, all_gen_frames, fps=args.fps)
    write_video(output.with_name(f"{stem}_warp.mp4"), all_warp_frames, fps=args.fps)
    write_video(output.with_name(f"{stem}_gt.mp4"),   all_gt_frames,   fps=args.fps)
    if all_warplatent_frames:
        write_video(output.with_name(f"{stem}_warplatent.mp4"), all_warplatent_frames, fps=args.fps)

    print(json.dumps({
        "event": "infer_done",
        "generated": str(output),
        "warp_conditioning": str(output.with_name(f"{stem}_warp.mp4")),
        "ground_truth": str(output.with_name(f"{stem}_gt.mp4")),
        "frames": len(all_gen_frames),
        "chunks": num_chunks,
        "duration_sec": round(len(all_gen_frames) / args.fps, 1),
    }), flush=True)


if __name__ == "__main__":
    main()
