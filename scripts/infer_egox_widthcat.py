#!/usr/bin/env python3
"""
EgoX width-concat inference — based on infer_exo_to_ego.py structure.

Generates ego video from exo input using a LoRA trained with
train_egox_widthcat_lora.py (36-ch model: noisy_16ch + cond_20ch).

Usage:
    python scripts/infer_egox_widthcat.py \
        --exo_video  .../cam01.mp4 \
        --ego_video  .../aria01.mp4 \
        --traj_dir   .../trajectory \
        --cam_uid    cam01 \
        --lora_path  runs/exo_to_ego_egox_widthcat_cooking/lora_step2000.pt \
        --output     runs/infer_egox_cooking/out.mp4 \
        --num_chunks 15 --warp_mode gt
"""
from __future__ import annotations

import argparse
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
from warp_as_history_rfm.training.exo_ego_data import _cross_view_warp_single
from warp_as_history_rfm.defaults import WAH_NUM_LATENT_FRAMES_PER_CHUNK, LORA_DISABLED_VALUES
from warp_as_history_rfm.cross_view_warp import (
    load_exo_calib_for_size, load_ego_calib, get_ego_world_pose,
)
from warp_as_history_rfm.training.egox_core import patch_transformer_for_egox, build_egox_mask
import warp_as_history_rfm.training.core as opt
from helios.diffusers_version.pipeline_helios_diffusers import calculate_shift


# ─────────────────────────────────────────────────────────────────────────────
# Helpers (copied from infer_exo_to_ego.py)
# ─────────────────────────────────────────────────────────────────────────────

def resolve_path(p: str | Path) -> str:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.absolute())


def write_video(path: Path, frames: list[np.ndarray], fps: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)


def to_uint8(arr) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 1) * 255 if arr.max() <= 1.0 else np.clip(arr, 0, 255)
        arr = arr.round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] in {1, 3, 4} and arr.shape[-1] not in {1, 3, 4}:
        arr = np.transpose(arr, (1, 2, 0))
    return arr[..., :3] if arr.ndim == 3 and arr.shape[-1] == 4 else arr


def _run_pi3x_chunk(exo_frames_chunk, args, device):
    renderer = Pi3XWarpRenderer(Pi3XWarpRendererConfig(
        pi3_pixel_limit=args.pi3_pixel_limit,
        conf_threshold=args.pi3_conf_threshold,
    ))
    tensors = [online_pil_to_tensor(f).unsqueeze(0) for f in exo_frames_chunk]
    geom = renderer.estimate_keyframe_geometry(tensors, device=device)
    renderer._pi3x_runtime = None
    kf = geom["keyframe_geometries"]
    return (
        [np.asarray(g["depth_map"], dtype=np.float32) for g in kf],
        [np.asarray(g["intrinsic"],  dtype=np.float64) for g in kf],
        [(int(g["render_height"]), int(g["render_width"])) for g in kf],
    )


# ─────────────────────────────────────────────────────────────────────────────
# EgoX denoising — mirrors pipeline_helios_diffusers.py stage2_sample
# adapted for 36ch width-concat (exo | ego), pinning exo half clean each step
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate_egox_chunk(
    pipe,
    exo_lat: torch.Tensor,          # [1, 16, T, H, W]   mode()-encoded
    warp_lat: torch.Tensor,          # [1, 16, T, H, W]   mode()-encoded
    image_latents: torch.Tensor,     # [1, 16, 1, H, W]   warp[0] sample()-encoded  (= history_short prefix)
    fake_image_latents: torch.Tensor,# [1, 16, 1, H, W]   ego_gt[0] sample()-encoded (= history_short recent)
    prompt_embeds: torch.Tensor,
    exact_args,
    generator,
    num_inference_steps: int,
    device,
) -> torch.Tensor:
    """
    Denoise one EgoX chunk. Mirrors training's prepare_egox_item exactly:
      image_latents      = prepare_video_latents(warp)[0]       # sample()
      fake_image_latents = prepare_image_latents(condition_frame) # sample()
      make_histories(video_latents=None)  ->  fixed indices, zeros mid/long
    """
    T_lat = exo_lat.shape[2]
    H_lat = exo_lat.shape[3]
    W_lat = exo_lat.shape[4]
    transformer_dtype = next(pipe.transformer.parameters()).dtype

    # Build egox_condition [1, 20, T, H, 2W]
    cond_16ch = torch.cat([exo_lat, warp_lat], dim=-1)
    mask_4ch  = build_egox_mask(1, T_lat, H_lat, 2 * W_lat, W_lat, device)
    egox_condition = torch.cat([mask_4ch, cond_16ch], dim=1)

    # Build histories — same call as training (video_latents=None -> zeros mid/long)
    histories = opt.make_histories(
        pipe,
        image_latents=image_latents,
        fake_image_latents=fake_image_latents,
        args=exact_args,
        device=device,
        video_latents=None,
        seq=None,
    )
    histories = {
        k: v.to(dtype=transformer_dtype) if isinstance(v, torch.Tensor) else v
        for k, v in histories.items()
    }

    # Scheduler setup — image_seq_len uses 2*W_lat (model sees doubled width)
    patch_size    = pipe.transformer.config.patch_size
    image_seq_len = (T_lat * H_lat * 2 * W_lat) // (patch_size[0] * patch_size[1] * patch_size[2])
    mu = calculate_shift(
        image_seq_len,
        pipe.scheduler.config.get("base_image_seq_len", 256),
        pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5),
        pipe.scheduler.config.get("max_shift", 1.15),
    )
    pipe.scheduler.set_timesteps(num_inference_steps, 0, device=device, mu=mu)
    timesteps = pipe.scheduler.timesteps

    # Initial noisy state: [exo_lat | ego_noise] over full 2W
    ego_noise = pipe.sample_block_noise(
        1, 16, T_lat, H_lat, W_lat, patch_size, device, generator
    ).float()
    x = torch.cat([exo_lat.float(), ego_noise], dim=-1)  # [1, 16, T, H, 2W]
    start_ego_noise = ego_noise.clone()

    pe = prompt_embeds.to(device=device, dtype=transformer_dtype)

    for idx, t in enumerate(timesteps):
        # Pin left (exo) half to clean latent at every step
        x[:, :, :, :, :W_lat] = exo_lat.to(device).float()

        model_input = torch.cat([
            x.to(transformer_dtype),
            egox_condition.to(device=device, dtype=transformer_dtype),
        ], dim=1)  # [1, 36, T, H, 2W]

        velocity = pipe.transformer(
            hidden_states=model_input,
            timestep=t.expand(model_input.shape[0]).to(torch.int64),
            encoder_hidden_states=pe,
            attention_kwargs=None,
            return_dict=False,
            indices_hidden_states=histories["indices_hidden_states"],
            indices_latents_history_short=histories["indices_latents_history_short"],
            indices_latents_history_mid=histories.get("indices_latents_history_mid"),
            indices_latents_history_long=histories.get("indices_latents_history_long"),
            latents_history_short=histories.get("latents_history_short"),
            latents_history_mid=histories.get("latents_history_mid"),
            latents_history_long=histories.get("latents_history_long"),
            history_visible_mask_short=histories.get("history_visible_mask_short"),
            history_visible_mask_mid=histories.get("history_visible_mask_mid"),
            history_visible_mask_long=histories.get("history_visible_mask_long"),
        )[0].float()  # [1, 16, T, H, 2W]

        # Scheduler step on ego (right) half only — mirrors stage2_sample
        ego_x = x[:, :, :, :, W_lat:].float()
        ego_v = velocity[:, :, :, :, W_lat:]
        ego_x = pipe.scheduler.step(
            ego_v, t, ego_x,
            generator=generator,
            return_dict=False,
            cur_sampling_step=idx,
            dmd_noisy_tensor=start_ego_noise.to(device),
            dmd_sigmas=pipe.scheduler.sigmas,
            dmd_timesteps=pipe.scheduler.timesteps,
            all_timesteps=timesteps,
        )[0]
        x[:, :, :, :, W_lat:] = ego_x.float()

    return x[:, :, :, :, W_lat:].float().detach()  # [1, 16, T, H, W]


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exo_video",   required=True, type=Path)
    p.add_argument("--ego_video",   required=True, type=Path,
                   help="First frame of each chunk used as sink conditioning.")
    p.add_argument("--traj_dir",    required=True, type=Path)
    p.add_argument("--cam_uid",     default="cam01")
    p.add_argument("--lora_path",   default="none")
    p.add_argument("--model_path",  default="checkpoints/helios-distilled")
    p.add_argument("--output",      type=Path, default=None)
    p.add_argument("--height",      type=int, default=384)
    p.add_argument("--width",       type=int, default=640)
    p.add_argument("--num_frames",  type=int, default=33)
    p.add_argument("--fps",         type=int, default=16)
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--num_chunks",  type=int, default=1)
    p.add_argument("--frame_start", type=int, default=0)
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--warp_mode",   default="gt", choices=["pi3x", "gt"])
    p.add_argument("--pi3_pixel_limit",     type=int,   default=CAMERA_CONTROL_PI3_PIXEL_LIMIT)
    p.add_argument("--pi3_conf_threshold",  type=float, default=0.1)
    p.add_argument("--device",      default="cuda")
    p.add_argument("--prompt",      default="camctl23x. A person cooking in a kitchen, "
                                            "first-person egocentric view")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device(args.device)
    H, W = args.height, args.width
    N = args.num_frames
    num_chunks = max(1, args.num_chunks)

    output = args.output or (REPO_ROOT / "runs" / "infer_egox_out.mp4")
    output = Path(output).expanduser()
    if not output.is_absolute():
        output = REPO_ROOT / output

    total_frames_needed = N * num_chunks + args.frame_start

    # ------------------------------------------------------------------
    # 1. Load frames (same as infer_exo_to_ego.py)
    # ------------------------------------------------------------------
    print(json.dumps({"event": "load_frames", "num_chunks": num_chunks}), flush=True)
    all_exo = load_online_video_frames(str(args.exo_video), height=H, width=W,
                                       frame_stride=1, max_video_frames=total_frames_needed)
    all_exo = all_exo[args.frame_start:]
    if len(all_exo) < N * num_chunks:
        num_chunks = len(all_exo) // N
        print(json.dumps({"event": "truncate_chunks", "available_chunks": num_chunks}), flush=True)
        if num_chunks == 0:
            raise ValueError(f"Exo video too short: need {N} frames, got {len(all_exo)}")

    all_ego = load_online_video_frames(str(args.ego_video), height=H, width=W,
                                       frame_stride=1, max_video_frames=total_frames_needed)
    all_ego = all_ego[args.frame_start:]

    # ------------------------------------------------------------------
    # 2. Camera calibrations (same as infer_exo_to_ego.py)
    # ------------------------------------------------------------------
    exo_calib   = load_exo_calib_for_size(args.traj_dir, cam_uid=args.cam_uid, target_w=W, target_h=H)
    ego_calib   = load_ego_calib(args.traj_dir, target_size=H)
    T_world_exo = exo_calib.T_world_cam
    gt_exo_intr = exo_calib.intrinsics if args.warp_mode == "gt" else None

    # ------------------------------------------------------------------
    # 3. Load pipeline, patch for EgoX 36ch, load LoRA
    # ------------------------------------------------------------------
    from warp_as_history_rfm import WarpAsHistoryPipeline

    model_path = resolve_path(args.model_path)
    _raw_lora  = str(args.lora_path).strip()
    lora_path  = _raw_lora if _raw_lora.lower() in LORA_DISABLED_VALUES else resolve_path(_raw_lora)

    print(json.dumps({"event": "load_pipeline", "model": model_path, "lora": lora_path}), flush=True)
    pipe = WarpAsHistoryPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device)
    patch_transformer_for_egox(pipe.transformer, is_main=True)

    if lora_path.lower() not in LORA_DISABLED_VALUES:
        state = torch.load(lora_path, map_location="cpu")
        pipe.transformer.load_state_dict(state, strict=False)
        print(json.dumps({"event": "lora_loaded", "path": lora_path}), flush=True)

    pipe.transformer.eval()
    pipe.vae.eval()

    # ------------------------------------------------------------------
    # 4. Shared setup
    # ------------------------------------------------------------------
    latents_mean, latents_std = pipe._latent_stats(device)

    T_lat = int(WAH_NUM_LATENT_FRAMES_PER_CHUNK)
    H_lat = H // pipe.vae_scale_factor_spatial
    W_lat = W // pipe.vae_scale_factor_spatial

    # exact_args mirrors build_exact_args() in training script
    import types
    exact_args = types.SimpleNamespace(
        use_warp_as_history=False,
        history_visible_token_drop=True,
        history_visible_token_threshold=0.1,
        history_invisible_token_mode="none",
        history_invisible_token_threshold=0.1,
        history_sizes=[16, 2, 1],
        history_temporal_layout="long_mid_short",
        history_positioning="last_n_same_order",
        history_position_count=T_lat,
        history_position_delta=0,
        history_assignment="contiguous",
        history_perturbation="none",
        use_rfm=True,
        height=H, width=W, num_frames=N,
        num_latent_frames_per_chunk=T_lat,
        seed=args.seed,
        history_assignment_seed=0,
    )

    # Encode prompt once (max_sequence_length=512 matches training)
    with torch.no_grad():
        prompt_embeds, _ = pipe.encode_prompt(
            prompt=args.prompt,
            negative_prompt="",
            do_classifier_free_guidance=False,
            max_sequence_length=512,
            device=device,
        )

    print(json.dumps({
        "event": "setup_done",
        "T_lat": T_lat, "H_lat": H_lat, "W_lat": W_lat,
        "num_chunks": num_chunks,
    }), flush=True)

    # ------------------------------------------------------------------
    # 5. Chunk loop (structure from infer_exo_to_ego.py)
    # ------------------------------------------------------------------
    all_gen_frames:  list[np.ndarray] = []
    all_warp_frames: list[np.ndarray] = []
    all_gt_frames:   list[np.ndarray] = []

    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * N
        chunk_abs   = args.frame_start + chunk_start

        print(json.dumps({
            "event": "chunk_start", "chunk": chunk_idx,
            "frame_range": [chunk_abs, chunk_abs + N - 1],
        }), flush=True)

        exo_chunk = all_exo[chunk_start: chunk_start + N]
        ego_chunk = all_ego[chunk_start: chunk_start + N]

        # Pi3X depth (same as infer_exo_to_ego.py)
        print(json.dumps({"event": "pi3x_start", "chunk": chunk_idx,
                          "num_frames": len(exo_chunk)}), flush=True)
        depth_maps, pi3x_Ks, pi3x_hw = _run_pi3x_chunk(exo_chunk, args, device)
        print(json.dumps({"event": "pi3x_done", "chunk": chunk_idx}), flush=True)

        # Cross-view warp (same as infer_exo_to_ego.py)
        warp_pils: list[Image.Image] = []
        for i in range(N):
            warped, _ = _cross_view_warp_single(
                exo_frame_pil=exo_chunk[i],
                depth_map=depth_maps[i],
                pi3x_K=pi3x_Ks[i],
                pi3x_h=pi3x_hw[i][0],
                pi3x_w=pi3x_hw[i][1],
                T_world_exo=T_world_exo,
                T_world_ego=get_ego_world_pose(ego_calib, chunk_abs + i),
                ego_intr=ego_calib.intrinsics,
                target_h=H, target_w=W,
                exo_intr=gt_exo_intr,
                T_ego_exo_direct=None,
            )
            warp_pils.append(warped)
        print(json.dumps({"event": "warp_done", "chunk": chunk_idx}), flush=True)

        # ------------------------------------------------------------------
        # Encode latents — mirrors prepare_egox_item in training script exactly
        # ------------------------------------------------------------------
        chunk_gen = torch.Generator(device=device).manual_seed(args.seed + chunk_idx)

        # exo_lat, warp_lat: encode_video_latents -> mode() (deterministic)
        # matches _encode_frames_as_latent in training
        e = types.SimpleNamespace(height=H, width=W)
        with torch.no_grad():
            exo_lat  = opt.encode_video_latents(pipe, exo_chunk,  e, device, latents_mean, latents_std)
            warp_lat = opt.encode_video_latents(pipe, warp_pils,  e, device, latents_mean, latents_std)

        # image_latents (warp prefix): prepare_video_latents(warp)[0] -> sample()
        # matches training's prepare_condition -> prepare_video_latents
        _warp0_t = pipe.video_processor.preprocess_video(
            [warp_pils[0]], height=H, width=W,
        ).to(device=device, dtype=pipe.vae.dtype)
        with torch.no_grad():
            _warp0_lat = pipe.vae.encode(_warp0_t).latent_dist.sample(generator=chunk_gen)
        image_latents = (_warp0_lat - latents_mean) * latents_std  # [1, 16, 1, H_lat, W_lat]

        # fake_image_latents (condition ego): prepare_image_latents(condition_frame) -> sample()
        # matches training's use_sink path: recent_latents, _ = pipe.prepare_image_latents(...)
        _ego0_t = pipe.video_processor.preprocess_video(
            [ego_chunk[0]], height=H, width=W,
        ).to(device=device, dtype=pipe.vae.dtype)
        with torch.no_grad():
            _ego0_lat = pipe.vae.encode(_ego0_t).latent_dist.sample(generator=chunk_gen)
        fake_image_latents = (_ego0_lat - latents_mean) * latents_std  # [1, 16, 1, H_lat, W_lat]

        print(json.dumps({"event": "encoded", "chunk": chunk_idx}), flush=True)

        # ------------------------------------------------------------------
        # Denoise (36ch, exo half pinned clean)
        # ------------------------------------------------------------------
        ego_lat_gen = generate_egox_chunk(
            pipe,
            exo_lat=exo_lat,
            warp_lat=warp_lat,
            image_latents=image_latents,
            fake_image_latents=fake_image_latents,
            prompt_embeds=prompt_embeds,
            exact_args=exact_args,
            generator=chunk_gen,
            num_inference_steps=args.num_inference_steps,
            device=device,
        )

        # Decode
        vae_dtype = pipe.vae.dtype
        raw = ego_lat_gen.to(device=device, dtype=vae_dtype) / latents_std.to(vae_dtype) + latents_mean.to(vae_dtype)
        with torch.no_grad():
            video = pipe.vae.decode(raw, return_dict=False)[0]  # [1, 3, T_px, H, W] in [-1,1]
        frames = pipe.video_processor.postprocess_video(video, output_type="np")
        if hasattr(frames, "__iter__") and not isinstance(frames, np.ndarray):
            frames = list(frames)
        if isinstance(frames, np.ndarray) and frames.ndim == 5:
            frames = frames[0]

        gen_frames_chunk = [to_uint8(frames[i]) for i in range(len(frames))]
        all_gen_frames.extend(gen_frames_chunk)
        all_warp_frames.extend([to_uint8(np.array(f.convert("RGB"))) for f in warp_pils])
        all_gt_frames.extend([to_uint8(np.array(f.convert("RGB"))) for f in ego_chunk])

        print(json.dumps({
            "event": "chunk_done", "chunk": chunk_idx,
            "total_gen_frames": len(all_gen_frames),
        }), flush=True)

    # ------------------------------------------------------------------
    # 6. Save (same convention as infer_exo_to_ego.py)
    # ------------------------------------------------------------------
    stem = output.stem
    write_video(output,                               all_gen_frames,  fps=args.fps)
    write_video(output.with_name(f"{stem}_warp.mp4"), all_warp_frames, fps=args.fps)
    write_video(output.with_name(f"{stem}_gt.mp4"),   all_gt_frames,   fps=args.fps)

    print(json.dumps({
        "event": "infer_done",
        "output": str(output),
        "frames": len(all_gen_frames),
        "chunks": num_chunks,
        "duration_sec": round(len(all_gen_frames) / args.fps, 1),
    }), flush=True)


if __name__ == "__main__":
    main()
