#!/usr/bin/env python3
"""
EgoX width-concat inference — v2, fully aligned with train_egox_widthcat_lora.py.

Fixes vs infer_egox_widthcat.py:
  1. LoRA loaded via setup_visible_lora + set_peft_model_state_dict (not load_state_dict)
  2. exact_args mirrors build_exact_args() in training (use_sink, lora_*, egox_widthcat)
  3. AR: recent slot updated to last generated ego frame after chunk 0
  4. Pi3X only runs when --warp_mode pi3x (was always running before)

Architecture (unchanged from original):
  condition   = cat([mask_4ch, exo_lat | warp_lat], dim=1)  # [1,20,T,H,2W]
  model_input = cat([noisy_16ch, condition_20ch], dim=1)     # [1,36,T,H,2W]
  exo half pinned to clean every denoising step
  loss / generation on ego (right) half only

History (use_sink=True):
  latents_history_short[0] = VAE(warp_frames[0]).sample()   <- prefix (anchor)
  latents_history_short[1] = VAE(recent_ego_frame).sample() <- recent (AR)
  mid / long = zeros

Usage:
    python scripts/infer_egox_widthcat_v2.py \\
        --exo_video  .../cam01.mp4 \\
        --ego_video  .../aria01.mp4 \\
        --traj_dir   .../trajectory \\
        --cam_uid    cam01 \\
        --lora_path  runs/exo_to_ego_egox_widthcat_cooking/lora_step2000.pt \\
        --output     runs/infer_egox_cooking_v2/out.mp4 \\
        --num_chunks 15 --warp_mode gt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import os
os.environ.setdefault("XFORMERS_DISABLED", "1")

try:
    import diffusers.utils.import_utils as _m
    for _a in ("_xformers_available", "_flash_attn_available", "_flash_attn_3_available"):
        if hasattr(_m, _a):
            setattr(_m, _a, False)
except Exception:
    pass

import imageio.v2 as imageio

from warp_as_history_rfm.training.data import load_online_video_frames, online_pil_to_tensor
from warp_as_history_rfm.camera_warp import Pi3XWarpRenderer, Pi3XWarpRendererConfig, CAMERA_CONTROL_PI3_PIXEL_LIMIT
from warp_as_history_rfm.training.exo_ego_data import _cross_view_warp_single
from warp_as_history_rfm.defaults import WAH_NUM_LATENT_FRAMES_PER_CHUNK, WAH_PYRAMID_STEPS, LORA_DISABLED_VALUES
from warp_as_history_rfm.cross_view_warp import (
    load_exo_calib_for_size, load_ego_calib, get_ego_world_pose,
)
from warp_as_history_rfm.training.egox_core import patch_transformer_for_egox, build_egox_mask
import warp_as_history_rfm.training.core as opt


# ---------------------------------------------------------------------------
# exact_args — mirrors build_exact_args() in train_egox_widthcat_lora.py
# ---------------------------------------------------------------------------

def _make_exact_args(args, T_lat):
    """Build the exact_args namespace. Must match build_exact_args() in training."""
    e = types.SimpleNamespace()

    # Core EgoX flags
    e.use_warp_as_history       = False
    e.egox_widthcat             = True
    e.use_sink                  = True
    e.recent_aug_strength       = 0.0   # no aug at inference

    # History
    e.history_visible_token_drop         = True
    e.history_visible_token_threshold    = 0.1
    e.history_invisible_token_mode       = "none"
    e.history_invisible_token_threshold  = 0.1
    e.history_sizes                      = [16, 2, 1]
    e.history_temporal_layout            = "long_mid_short"
    e.history_positioning                = "last_n_same_order"
    e.history_position_count             = T_lat
    e.history_position_delta             = 0
    e.history_assignment                 = "contiguous"
    e.history_perturbation               = "none"
    e.history_assignment_seed            = 0

    # Geometry
    e.height                    = int(args.height)
    e.width                     = int(args.width)
    e.num_frames                = int(args.num_frames)
    e.num_latent_frames_per_chunk = T_lat

    # LoRA (must match checkpoint)
    e.lora_rank             = int(args.lora_rank)
    e.lora_alpha            = int(args.lora_alpha)
    e.lora_dropout          = 0.0
    e.lora_target_modules   = (
        "attn1.to_q,attn1.to_k,attn1.to_v,attn1.to_out.0,"
        "attn2.to_q,attn2.to_k,attn2.to_v,attn2.to_out.0"
    )
    e.lora_adapter_name     = "exo_to_ego"

    # Misc required by make_histories / setup_visible_lora internals
    e.iters                 = 0    # keeps transformer in eval mode
    e.seed                  = int(args.seed)
    e.use_rfm               = True
    e.add_noise_to_video_latents = True
    e.image_noise_sigma_min = 0.111
    e.image_noise_sigma_max = 0.135
    e.video_noise_sigma_min = 0.111
    e.video_noise_sigma_max = 0.135

    return e


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255).round()
        else:
            arr = np.clip(arr, 0.0, 255.0).round()
        arr = arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] in {1, 3, 4} and arr.shape[-1] not in {1, 3, 4}:
        arr = np.transpose(arr, (1, 2, 0))
    return arr[..., :3] if arr.ndim == 3 and arr.shape[-1] == 4 else arr


def write_video(path: Path, frames: list, fps: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)


def resolve_path(p):
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.absolute())


# ---------------------------------------------------------------------------
# Pi3X + cross-view warp
# ---------------------------------------------------------------------------

def _run_pi3x_chunk(exo_frames: list, args, device):
    renderer = Pi3XWarpRenderer(Pi3XWarpRendererConfig(
        pi3_pixel_limit=args.pi3_pixel_limit,
        conf_threshold=args.pi3_conf_threshold,
    ))
    tensors = [online_pil_to_tensor(f).unsqueeze(0) for f in exo_frames]
    geom = renderer.estimate_keyframe_geometry(tensors, device=device)
    renderer._pi3x_runtime = None
    kf = geom["keyframe_geometries"]
    return (
        [np.asarray(g["depth_map"], dtype=np.float32) for g in kf],
        [np.asarray(g["intrinsic"],  dtype=np.float64) for g in kf],
        [(int(g["render_height"]), int(g["render_width"])) for g in kf],
    )


# ---------------------------------------------------------------------------
# VAE encode / decode
# ---------------------------------------------------------------------------

@torch.no_grad()
def _encode_pil_frames(pipe, frames: list, H: int, W: int,
                       mean, std, device) -> torch.Tensor:
    """Encode PIL frames -> normalized latents [1,16,T_lat,H_lat,W_lat].
    Uses mode() (deterministic). Matches opt.encode_video_latents in training.
    """
    e = types.SimpleNamespace(height=H, width=W)
    return opt.encode_video_latents(pipe, frames, e, device, mean, std)


@torch.no_grad()
def _encode_single_frame_sample(pipe, pil_frame, H: int, W: int,
                                 mean, std, device, generator) -> torch.Tensor:
    """Encode one PIL frame via latent_dist.sample() -> [1,16,1,H_lat,W_lat].

    Matches training:
      warp_prefix = prepare_video_latents(warp_frames)[0]  (image_latents = sample())
      recent_ego  = prepare_image_latents(condition_frame) (sample())
    Both call vae.encode().latent_dist.sample(generator=seed_gen).
    """
    video = pipe.video_processor.preprocess_video(
        [pil_frame], height=H, width=W,
    ).to(device=device, dtype=pipe.vae.dtype)
    lat = pipe.vae.encode(video).latent_dist.sample(generator=generator)
    return ((lat - mean) * std).float()  # [1, 16, 1, H_lat, W_lat]


@torch.no_grad()
def _decode_latent_raw(pipe, latent: torch.Tensor, mean, std, device) -> torch.Tensor:
    """Latent -> raw video tensor [1, 3, T, H, W] in [-1, 1]."""
    vae_dtype = pipe.vae.dtype
    raw = latent.to(device=device, dtype=vae_dtype) / std.to(vae_dtype) + mean.to(vae_dtype)
    return pipe.vae.decode(raw, return_dict=False)[0]


def _raw_to_uint8_list(video: torch.Tensor) -> list:
    """Raw [-1,1] video tensor [1,3,T,H,W] -> list of uint8 frames [H,W,3]."""
    frames = (video.detach().float().cpu() / 2.0 + 0.5).clamp(0.0, 1.0)
    frames = frames[0].permute(1, 2, 3, 0).numpy()
    return [_to_uint8(frames[i]) for i in range(frames.shape[0])]


# ---------------------------------------------------------------------------
# EgoX chunk denoising
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_egox_chunk(
    pipe,
    exact_args,
    warp_lat: torch.Tensor,          # [1, 16, T_lat, H_lat, W_lat]
    warp_prefix_lat: torch.Tensor,   # [1, 16, 1, H_lat, W_lat] -- sink (warp frame[0])
    condition_ego_lat: torch.Tensor, # [1, 16, 1, H_lat, W_lat] -- recent ego ref
    exo_lat: torch.Tensor,           # [1, 16, T_lat, H_lat, W_lat]
    prompt_embeds: torch.Tensor,
    generator,
    num_inference_steps: int,
    device,
    pyramid_stages_override: int = -1,
) -> torch.Tensor:
    """Denoise one EgoX chunk. Returns ego_lat_gen [1, 16, T_lat, H_lat, W_lat].

    pyramid_stages_override > 0 runs ONLY the first N pyramid stages (diagnostic:
    the EgoX 36ch condition is trained at stage 0 only, so stage-0-only inference
    is the in-distribution test). The truncated canvas is upsampled to full res
    before returning so it still decodes.
    """
    T_lat = exo_lat.shape[2]
    H_lat = exo_lat.shape[-2]
    W_lat = exo_lat.shape[-1]
    transformer_dtype = next(pipe.transformer.parameters()).dtype

    # EgoX condition [1, 20, T, H, 2W]
    cond_16ch      = torch.cat([exo_lat, warp_lat], dim=-1)
    mask_4ch       = build_egox_mask(1, T_lat, H_lat, 2 * W_lat, W_lat, device)
    egox_condition = torch.cat([mask_4ch, cond_16ch], dim=1)

    # Histories -- matches training make_histories(video_latents=None)
    histories = opt.make_histories(
        pipe,
        image_latents=warp_prefix_lat,
        fake_image_latents=condition_ego_lat.to(device=device, dtype=torch.float32)
                           if condition_ego_lat is not None else None,
        args=exact_args,
        device=device,
        video_latents=None,
        seq=None,
    )
    histories = {
        k: v.to(dtype=transformer_dtype) if isinstance(v, torch.Tensor) else v
        for k, v in histories.items()
    }

    # ---------------------------------------------------------------------
    # Faithful 3-stage Pyramid-Flow sampling on the doubled [exo|ego] canvas.
    # Mirrors WarpAsHistoryPipeline.stage2_sample (pipeline.py:2420-2656):
    #   * the canvas is first downsampled to the lowest stage resolution,
    #   * each stage runs WAH_PYRAMID_STEPS[i_s] steps,
    #   * between stages the canvas is upsampled x2 and renoised (gamma),
    #   * distilled DMD step uses start_point_list[i_s] as dmd_noisy_tensor.
    # The exo (left) half is pinned to clean exo_lat at every step / stage
    # resolution, and exo + 20ch condition are bilinearly resized per stage.
    # Conditioning (LoRA + 36ch patch_embedding) is kept active across all
    # stages so the 36ch model input is always valid.
    # ---------------------------------------------------------------------
    from helios.diffusers_version.pipeline_helios_diffusers import calculate_shift

    patch_size  = pipe.transformer.config.patch_size
    n_stages    = int(pipe.scheduler.config.get("stages", 3))
    n_run_stages = n_stages if pyramid_stages_override <= 0 else min(pyramid_stages_override, n_stages)
    steps_list  = list(WAH_PYRAMID_STEPS)
    pe          = prompt_embeds.to(device=device, dtype=transformer_dtype)

    def _resize_5d(x5, h, w, mode):
        """Resize a [1,C,T,H,W] latent's spatial dims to (h,w)."""
        B, C, T = x5.shape[0], x5.shape[1], x5.shape[2]
        flat = x5.permute(0, 2, 1, 3, 4).reshape(B * T, C, x5.shape[-2], x5.shape[-1])
        kw = {"align_corners": False} if mode in ("bilinear",) else {}
        flat = torch.nn.functional.interpolate(flat.float(), size=(h, w), mode=mode, **kw)
        return flat.reshape(B, T, C, h, w).permute(0, 2, 1, 3, 4)

    # Initial full-res doubled canvas: clean exo on left, block noise on right.
    ego_noise_full = pipe.sample_block_noise(
        1, 16, T_lat, H_lat, W_lat, patch_size, device, generator
    ).float()
    canvas = torch.cat([exo_lat.float(), ego_noise_full], dim=-1)  # [1,16,T,H,2W]

    # Downsample to the lowest stage resolution (pipeline.py:2420-2426).
    h, w = H_lat, 2 * W_lat
    for _ in range(n_stages - 1):
        h //= 2; w //= 2
        canvas = _resize_5d(canvas, h, w, "bilinear") * 2.0

    start_point_list = [canvas] if pipe.config.is_distilled else None

    print(json.dumps({
        "event": "denoise_pyramid",
        "n_stages": n_stages, "n_run_stages": n_run_stages, "steps_list": steps_list,
        "lowest_hw": [h, w],
        "hist_short_shape": list(histories["latents_history_short"].shape),
    }), flush=True)

    for i_s in range(n_run_stages):
        if i_s > 0:
            # Upsample x2 + renoise (pipeline.py:2463-2492).
            h *= 2; w *= 2
            canvas = _resize_5d(canvas, h, w, "nearest")
            ori_sigma = 1 - pipe.scheduler.ori_start_sigmas[i_s]
            gamma = pipe.scheduler.config.gamma
            alpha = 1.0 / (math.sqrt(1 + (1 / gamma)) * (1 - ori_sigma) + ori_sigma)
            beta  = alpha * (1 - ori_sigma) / math.sqrt(gamma)
            noise = pipe.sample_block_noise(1, 16, T_lat, h, w, patch_size, device, generator).float()
            canvas = alpha * canvas + beta * noise
            if start_point_list is not None:
                start_point_list.append(canvas)

        W_half = w // 2
        exo_s  = _resize_5d(exo_lat.float(), h, W_half, "bilinear")          # [1,16,T,h,W_half]
        cond_s = _resize_5d(egox_condition.float(), h, w, "bilinear")        # [1,20,T,h,w]

        image_seq_len = (T_lat * h * w) // (patch_size[0] * patch_size[1] * patch_size[2])
        mu = calculate_shift(
            image_seq_len,
            pipe.scheduler.config.get("base_image_seq_len", 256),
            pipe.scheduler.config.get("max_image_seq_len", 4096),
            pipe.scheduler.config.get("base_shift", 0.5),
            pipe.scheduler.config.get("max_shift", 1.15),
        )
        pipe.scheduler.set_timesteps(steps_list[i_s], i_s, device=device, mu=mu)
        timesteps = pipe.scheduler.timesteps

        for idx, t in enumerate(timesteps):
            canvas[:, :, :, :, :W_half] = exo_s.to(canvas.dtype)  # pin exo half clean

            model_input = torch.cat([
                canvas.to(transformer_dtype),
                cond_s.to(device=device, dtype=transformer_dtype),
            ], dim=1)  # [1, 36, T, h, w]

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
            )[0].float()

            canvas = pipe.scheduler.step(
                velocity, t, canvas,
                generator=generator,
                return_dict=False,
                cur_sampling_step=idx,
                dmd_noisy_tensor=start_point_list[i_s] if start_point_list is not None else None,
                dmd_sigmas=pipe.scheduler.sigmas,
                dmd_timesteps=pipe.scheduler.timesteps,
                all_timesteps=timesteps,
            )
            if isinstance(canvas, (tuple, list)):
                canvas = canvas[0]
            canvas = canvas.float()

    # If we ran fewer stages than the full pyramid, the canvas is still at a
    # coarse stage resolution -> upsample to full (H_lat, 2*W_lat) so it decodes.
    if canvas.shape[-2] != H_lat or canvas.shape[-1] != 2 * W_lat:
        canvas = _resize_5d(canvas, H_lat, 2 * W_lat, "nearest")
        canvas[:, :, :, :, :W_lat] = exo_lat.float()  # re-pin clean exo at full res

    # Final clean exo pin + return ego (right) half at full resolution.
    W_half = canvas.shape[-1] // 2
    return canvas[:, :, :, :, W_half:].float().detach()


@torch.no_grad()
def generate_egox_chunk_pipeline(
    pipe,
    exact_args,
    warp_lat: torch.Tensor,
    warp_prefix_lat: torch.Tensor,
    condition_ego_lat: torch.Tensor,
    exo_lat: torch.Tensor,
    prompt_embeds: torch.Tensor,
    generator,
    num_inference_steps: int,
    device,
) -> torch.Tensor:
    """Same EgoX width-concat conditioning, but the DENOISING is delegated to the
    proven pipeline sampler (pipe.stage2_sample -> base Helios 3-stage pyramid,
    same code path as the stable sink_aug025 runs), instead of a hand-rolled loop.

    The pipeline holds only the SINGLE-width ego latent. A transformer forward
    pre-hook width-concats the (resolution-matched) clean exo latent on the left
    and channel-concats the 20ch condition -> 36ch; a forward hook slices the ego
    (right) half of the velocity back out. So the pipeline's pyramid stages,
    inter-stage renoise, start_point_list and keep_first_frame all operate on the
    ego latent exactly as designed, while exo stays clean by construction.
    """
    T_lat = exo_lat.shape[2]; H_lat = exo_lat.shape[-2]; W_lat = exo_lat.shape[-1]
    transformer_dtype = next(pipe.transformer.parameters()).dtype
    patch_size = pipe.transformer.config.patch_size

    cond_16ch      = torch.cat([exo_lat, warp_lat], dim=-1)               # [1,16,T,H,2W]
    mask_4ch       = build_egox_mask(1, T_lat, H_lat, 2 * W_lat, W_lat, device)
    egox_condition = torch.cat([mask_4ch, cond_16ch], dim=1).float()      # [1,20,T,H,2W]

    histories = opt.make_histories(
        pipe, image_latents=warp_prefix_lat,
        fake_image_latents=condition_ego_lat.to(device=device, dtype=torch.float32)
                           if condition_ego_lat is not None else None,
        args=exact_args, device=device, video_latents=None, seq=None,
    )
    histories = {k: (v.to(dtype=transformer_dtype) if isinstance(v, torch.Tensor) else v)
                 for k, v in histories.items()}

    def _resize_5d(x5, h, w):
        B, C, T = x5.shape[0], x5.shape[1], x5.shape[2]
        flat = x5.permute(0, 2, 1, 3, 4).reshape(B * T, C, x5.shape[-2], x5.shape[-1])
        flat = torch.nn.functional.interpolate(flat.float(), size=(h, w), mode="bilinear", align_corners=False)
        return flat.reshape(B, T, C, h, w).permute(0, 2, 1, 3, 4)

    state = {"Ws": None}

    def _pre_hook(module, args, kwargs):
        hs = kwargs["hidden_states"]                       # [1,16,T,Hs,Ws] ego only
        Hs, Ws = hs.shape[-2], hs.shape[-1]
        state["Ws"] = Ws
        exo_s = _resize_5d(exo_lat.float(), Hs, Ws).to(hs.dtype)          # clean exo @ stage res
        canvas = torch.cat([exo_s, hs], dim=-1)                          # [1,16,T,Hs,2Ws]
        cond_s = _resize_5d(egox_condition, Hs, 2 * Ws).to(hs.dtype)     # [1,20,T,Hs,2Ws]
        kwargs["hidden_states"] = torch.cat([canvas, cond_s], dim=1)     # [1,36,T,Hs,2Ws]
        return args, kwargs

    def _post_hook(module, args, kwargs, output):
        out0 = output[0] if isinstance(output, (tuple, list)) else output
        ego = out0[:, :, :, :, state["Ws"]:]                             # ego (right) half
        if isinstance(output, (tuple, list)):
            return (ego,) + tuple(output[1:])
        return ego

    h1 = pipe.transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    h2 = pipe.transformer.register_forward_hook(_post_hook, with_kwargs=True)

    # keep_first_frame: pin ego frame 0 to the clean recent/sink latent after sampling.
    if condition_ego_lat is not None:
        pipe._wah_first_frame_latent = condition_ego_lat.to(device=device, dtype=torch.float32)

    ego_noise = pipe.sample_block_noise(1, 16, T_lat, H_lat, W_lat, patch_size, device, generator).float()

    pe = prompt_embeds.to(device=device, dtype=transformer_dtype)
    prev_state = getattr(pipe, "_wah_state", None)
    pipe._wah_state = None    # route stage2_sample to the proven base pyramid sampler
    pipe._guidance_scale = 1.0  # do_classifier_free_guidance => False (set by __call__ normally)
    try:
        with pipe.progress_bar(total=sum(WAH_PYRAMID_STEPS)) as pbar:
            latents = pipe.stage2_sample(
                latents=ego_noise,
                pyramid_num_stages=int(pipe.scheduler.config.get("stages", 3)),
                pyramid_num_inference_steps_list=list(WAH_PYRAMID_STEPS),
                prompt_embeds=pe,
                negative_prompt_embeds=None,
                guidance_scale=1.0,
                indices_hidden_states=histories["indices_hidden_states"],
                indices_latents_history_short=histories["indices_latents_history_short"],
                indices_latents_history_mid=histories.get("indices_latents_history_mid"),
                indices_latents_history_long=histories.get("indices_latents_history_long"),
                latents_history_short=histories.get("latents_history_short"),
                latents_history_mid=histories.get("latents_history_mid"),
                latents_history_long=histories.get("latents_history_long"),
                attention_kwargs=None,
                device=device,
                transformer_dtype=transformer_dtype,
                generator=generator,
                use_zero_init=False,
                zero_steps=0,
                is_amplify_first_chunk=False,
                progress_bar=pbar,
            )
    finally:
        h1.remove(); h2.remove()
        pipe._wah_state = prev_state
        if hasattr(pipe, "_wah_first_frame_latent"):
            del pipe._wah_first_frame_latent

    if isinstance(latents, (tuple, list)):
        latents = latents[0]
    # keep_first_frame (manual, mirrors generate_next_chunk): pin ego frame 0.
    if condition_ego_lat is not None:
        latents[:, :, 0:1] = condition_ego_lat.to(device=latents.device, dtype=latents.dtype)
    return latents.float().detach()


@torch.no_grad()
def teacher_forced_recon(pipe, exact_args, warp_lat, warp_prefix_lat, condition_ego_lat,
                         exo_lat, ego_gt_lat, prompt_embeds, generator, device, sigma_frac=0.5):
    """One-step TEACHER-FORCED x0 reconstruction (training-style input).
    x_sigma = (1-σ)·[exo|ego_gt] + σ·noise, exo half pinned clean → predict v →
    x0 = x_sigma - σ·v → return ego (right) half. If per-frame clean ⇒ the
    forward/condition/loading are correct and the collapse is a free-running issue;
    if it degrades across frames ⇒ the forward itself is broken."""
    from helios.diffusers_version.pipeline_helios_diffusers import calculate_shift
    T_lat = exo_lat.shape[2]; H_lat = exo_lat.shape[-2]; W_lat = exo_lat.shape[-1]
    tdtype = next(pipe.transformer.parameters()).dtype
    patch_size = pipe.transformer.config.patch_size
    clean = torch.cat([exo_lat.float(), ego_gt_lat.float()], dim=-1)            # [1,16,T,H,2W]
    cond16 = torch.cat([exo_lat, warp_lat], dim=-1)
    mask4 = build_egox_mask(1, T_lat, H_lat, 2 * W_lat, W_lat, device)
    egox_condition = torch.cat([mask4, cond16], dim=1).float()                  # [1,20,T,H,2W]
    histories = opt.make_histories(
        pipe, image_latents=warp_prefix_lat,
        fake_image_latents=condition_ego_lat.to(device=device, dtype=torch.float32)
                           if condition_ego_lat is not None else None,
        args=exact_args, device=device, video_latents=None, seq=None,
    )
    histories = {k: (v.to(tdtype) if isinstance(v, torch.Tensor) else v) for k, v in histories.items()}
    # Use an ABSOLUTE low sigma (genuine teacher-forcing), not the 2-step stage-0
    # schedule (which only exposes high sigmas). timestep ~= sigma * num_train.
    training_steps = int(pipe.scheduler.config.num_train_timesteps)
    sigma = float(sigma_frac)
    t = torch.tensor(int(round(sigma * (training_steps - 1))), device=device)
    noise = pipe.sample_block_noise(1, 16, T_lat, H_lat, 2 * W_lat, patch_size, device, generator).float()
    x = (1.0 - sigma) * clean + sigma * noise
    x[:, :, :, :, :W_lat] = clean[:, :, :, :, :W_lat]  # pin exo half clean
    model_input = torch.cat([x.to(tdtype), egox_condition.to(tdtype)], dim=1)
    v = pipe.transformer(
        hidden_states=model_input,
        timestep=t.expand(model_input.shape[0]).to(torch.int64),
        encoder_hidden_states=prompt_embeds.to(tdtype),
        attention_kwargs=None, return_dict=False,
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
    )[0].float()
    x0 = x - sigma * v
    print(json.dumps({"event": "teacher_forced", "sigma": round(sigma, 3), "timestep": int(t),
                      "v_norm": round(float(v.norm()), 2),
                      "x0_ego_norm": round(float(x0[:, :, :, :, W_lat:].norm()), 2),
                      "gt_ego_norm": round(float(ego_gt_lat.float().norm()), 2)}), flush=True)
    return x0[:, :, :, :, W_lat:].float().detach()


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exo_video",   required=True, type=Path)
    p.add_argument("--ego_video",   required=True, type=Path,
                   help="GT ego video. First frame used as initial recent ref; "
                        "subsequent chunks use last generated frame (AR).")
    p.add_argument("--traj_dir",    required=True, type=Path)
    p.add_argument("--cam_uid",     default="cam01")
    p.add_argument("--lora_path",   default="none")
    p.add_argument("--lora_rank",   type=int, default=128)
    p.add_argument("--lora_alpha",  type=int, default=128)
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
    p.add_argument("--teacher_forced", action="store_true",
                   help="Diagnostic: one-step teacher-forced x0 recon from GT ego (training-style "
                        "input) instead of free-running generation. Isolates forward vs rollout.")
    p.add_argument("--tf_sigma_frac", type=float, default=0.5,
                   help="Teacher-forced: which sigma along stage-0 schedule (0=lowest noise, 1=highest).")
    p.add_argument("--sampler", choices=["pipeline", "handrolled"], default="pipeline",
                   help="pipeline = reuse proven pipe.stage2_sample via condition-injection hooks "
                        "(recommended); handrolled = legacy hand-written pyramid loop.")
    p.add_argument("--pyramid_stages", type=int, default=-1,
                   help="handrolled sampler only: run only the first N pyramid stages "
                        "(-1 = full 3-stage pyramid). N=1 = stage-0-only diagnostic: the 36ch "
                        "EgoX condition is trained at stage 0 only, so this is the in-distribution test.")
    p.add_argument("--warp_mode",   default="gt", choices=["pi3x", "gt"])
    p.add_argument("--pi3_pixel_limit",    type=int,   default=CAMERA_CONTROL_PI3_PIXEL_LIMIT)
    p.add_argument("--pi3_conf_threshold", type=float, default=0.1)
    p.add_argument("--device",      default="cuda")
    p.add_argument("--prompt",      default="camctl23x. A person cooking in a kitchen, "
                                            "first-person egocentric view")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device(args.device)
    H, W = args.height, args.width
    N = args.num_frames
    num_chunks = max(1, args.num_chunks)

    output = args.output or (REPO_ROOT / "runs" / "infer_egox_v2_out.mp4")
    output = Path(output).expanduser()
    if not output.is_absolute():
        output = REPO_ROOT / output

    # Load frames
    total_needed = N * num_chunks + args.frame_start
    all_exo = load_online_video_frames(str(args.exo_video), height=H, width=W,
                                       frame_stride=1, max_video_frames=total_needed)[args.frame_start:]
    all_ego = load_online_video_frames(str(args.ego_video), height=H, width=W,
                                       frame_stride=1, max_video_frames=total_needed)[args.frame_start:]
    if len(all_exo) < N:
        raise ValueError(f"Exo video too short: need {N} frames, got {len(all_exo)}")
    num_chunks = min(num_chunks, len(all_exo) // N)

    # Camera calibrations
    exo_calib   = load_exo_calib_for_size(args.traj_dir, cam_uid=args.cam_uid, target_w=W, target_h=H)
    ego_calib   = load_ego_calib(args.traj_dir, target_size=H)
    T_world_exo = exo_calib.T_world_cam
    gt_exo_intr = exo_calib.intrinsics if args.warp_mode == "gt" else None

    # Pipeline
    from warp_as_history_rfm import WarpAsHistoryPipeline
    model_path = resolve_path(args.model_path)
    _raw_lora   = str(args.lora_path).strip()
    lora_path   = None if _raw_lora.lower() in LORA_DISABLED_VALUES else resolve_path(_raw_lora)

    print(json.dumps({"event": "load_pipeline", "model": model_path}), flush=True)
    pipe = WarpAsHistoryPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device)

    # MUST patch before LoRA: Conv3d 16ch -> 36ch
    patch_transformer_for_egox(pipe.transformer, is_main=True)

    T_lat      = int(WAH_NUM_LATENT_FRAMES_PER_CHUNK)
    exact_args = _make_exact_args(args, T_lat)

    # LoRA -- FIX: the checkpoint is {"peft": <state_dict>, "extra_state": {...}}.
    # The old code called load_state_dict(ckpt, strict=False) which matched "peft" /
    # "extra_state" as layer names and loaded NOTHING. Use PEFT API instead.
    if lora_path is not None:
        adapter_name, _, lora_info = opt.setup_visible_lora(pipe.transformer, exact_args, "shared")
        print(json.dumps({"event": "lora_adapter_created", **lora_info}), flush=True)
        ckpt = torch.load(lora_path, map_location="cpu", weights_only=False)
        from peft.utils import set_peft_model_state_dict
        result = set_peft_model_state_dict(pipe.transformer, ckpt["peft"],
                                           adapter_name=adapter_name)
        if result and getattr(result, "missing_keys", None):
            print(json.dumps({"event": "lora_missing_keys",
                              "count": len(result.missing_keys),
                              "sample": list(result.missing_keys)[:3]}), flush=True)
        # Load patch_embedding weights if saved (EgoX 36ch trained weights)
        extra = ckpt.get("extra_state", {})
        if "patch_embedding.weight" in extra:
            pipe.transformer.patch_embedding.weight.data.copy_(
                extra["patch_embedding.weight"].to(
                    device=pipe.transformer.patch_embedding.weight.device,
                    dtype=pipe.transformer.patch_embedding.weight.dtype,
                )
            )
            if "patch_embedding.bias" in extra and pipe.transformer.patch_embedding.bias is not None:
                pipe.transformer.patch_embedding.bias.data.copy_(
                    extra["patch_embedding.bias"].to(
                        device=pipe.transformer.patch_embedding.bias.device,
                        dtype=pipe.transformer.patch_embedding.bias.dtype,
                    )
                )
            print(json.dumps({"event": "patch_embedding_loaded"}), flush=True)
        else:
            print(json.dumps({"event": "patch_embedding_not_in_ckpt_using_zeroinit"}), flush=True)
        print(json.dumps({"event": "lora_loaded", "path": lora_path, "adapter": adapter_name}),
              flush=True)
    else:
        print(json.dumps({"event": "no_lora"}), flush=True)

    pipe.transformer.eval()
    pipe.vae.eval()

    # Latent stats
    latents_mean, latents_std = pipe._latent_stats(device)
    H_lat = H // pipe.vae_scale_factor_spatial
    W_lat = W // pipe.vae_scale_factor_spatial

    # Prompt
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
        "lora": lora_path,
    }), flush=True)

    # Chunk loop
    all_gen_frames:  list = []
    all_warp_frames: list = []
    all_gt_frames:   list = []

    # AR: recent ego latent for the recent slot.
    # Chunk 0 -> GT ego[0]. Chunk k>0 -> last generated frame.
    recent_ego_lat: torch.Tensor | None = None

    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * N
        chunk_abs   = args.frame_start + chunk_start

        print(json.dumps({
            "event": "chunk_start", "chunk": chunk_idx,
            "frame_range": [chunk_abs, chunk_abs + N - 1],
        }), flush=True)

        exo_chunk = all_exo[chunk_start: chunk_start + N]
        ego_chunk = all_ego[chunk_start: chunk_start + N]

        # Pi3X depth estimation always runs: both gt and pi3x modes need depth_map.
        # The warp_mode only controls which camera intrinsics are used for unprojection:
        #   pi3x -> Pi3X pinhole K  (exo_intr=None)
        #   gt   -> GT fisheye K    (exo_intr=KannalaBrandtK3, more accurate)
        depth_maps, pi3x_Ks, pi3x_hw = _run_pi3x_chunk(exo_chunk, args, device)
        print(json.dumps({"event": "pi3x_done", "chunk": chunk_idx}), flush=True)

        # Cross-view warp
        warp_pils = []
        for i in range(N):
            T_world_ego_i = get_ego_world_pose(ego_calib, chunk_abs + i)
            w_pil, _ = _cross_view_warp_single(
                exo_frame_pil=exo_chunk[i],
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
                T_ego_exo_direct=None,
            )
            warp_pils.append(w_pil)
        print(json.dumps({"event": "warp_done", "chunk": chunk_idx}), flush=True)

        # Encode exo + warp (mode(), matches training encode_video_latents)
        chunk_gen = torch.Generator(device=device).manual_seed(args.seed + chunk_idx)
        exo_lat  = _encode_pil_frames(pipe, exo_chunk, H, W, latents_mean, latents_std, device)
        warp_lat = _encode_pil_frames(pipe, warp_pils, H, W, latents_mean, latents_std, device)

        # warp_prefix_lat: matches training prepare_video_latents(warp_frames)[0] = sample()
        warp_prefix_lat = _encode_single_frame_sample(
            pipe, warp_pils[0], H, W, latents_mean, latents_std, device, chunk_gen,
        )

        # recent_ego_lat:
        #   chunk 0 -> GT ego[0] (matches training condition_frame = target_frames[0])
        #   chunk k>0 -> last generated frame (AR, not GT)
        if recent_ego_lat is None:
            recent_ego_lat = _encode_single_frame_sample(
                pipe, ego_chunk[0], H, W, latents_mean, latents_std, device, chunk_gen,
            )

        print(json.dumps({"event": "encoded", "chunk": chunk_idx}), flush=True)

        # EgoX denoising (or teacher-forced recon diagnostic)
        if args.teacher_forced:
            ego_gt_lat = _encode_pil_frames(pipe, ego_chunk, H, W, latents_mean, latents_std, device)
            ego_lat_gen = teacher_forced_recon(
                pipe, exact_args,
                warp_lat=warp_lat, warp_prefix_lat=warp_prefix_lat,
                condition_ego_lat=recent_ego_lat, exo_lat=exo_lat,
                ego_gt_lat=ego_gt_lat, prompt_embeds=prompt_embeds,
                generator=chunk_gen, device=device, sigma_frac=args.tf_sigma_frac,
            )
        else:
            _gen_fn = generate_egox_chunk_pipeline if args.sampler == "pipeline" else generate_egox_chunk
            ego_lat_gen = _gen_fn(
                pipe, exact_args,
                warp_lat=warp_lat,
                warp_prefix_lat=warp_prefix_lat,
                condition_ego_lat=recent_ego_lat,
                exo_lat=exo_lat,
                prompt_embeds=prompt_embeds,
                generator=chunk_gen,
                num_inference_steps=args.num_inference_steps,
                device=device,
                **({"pyramid_stages_override": args.pyramid_stages}
                   if args.sampler == "handrolled" else {}),
            )

        # Decode
        raw_video  = _decode_latent_raw(pipe, ego_lat_gen, latents_mean, latents_std, device)
        gen_frames = _raw_to_uint8_list(raw_video)
        all_gen_frames.extend(gen_frames)
        all_warp_frames.extend([_to_uint8(np.array(f.convert("RGB"))) for f in warp_pils])
        for f in ego_chunk:
            arr = np.array(f.convert("RGB")) if isinstance(f, Image.Image) else np.asarray(f)[..., :3]
            all_gt_frames.append(_to_uint8(arr))

        # AR update: encode last generated frame -> recent slot for next chunk
        last_gen_pil = Image.fromarray(gen_frames[-1])
        ar_gen = torch.Generator(device=device).manual_seed(args.seed + chunk_idx + 1000)
        recent_ego_lat = _encode_single_frame_sample(
            pipe, last_gen_pil, H, W, latents_mean, latents_std, device, ar_gen,
        )

        print(json.dumps({
            "event": "chunk_done", "chunk": chunk_idx,
            "total_gen_frames": len(all_gen_frames),
        }), flush=True)

    # Save
    stem = output.stem
    write_video(output,                               all_gen_frames,  fps=args.fps)
    write_video(output.with_name(f"{stem}_warp.mp4"), all_warp_frames, fps=args.fps)
    write_video(output.with_name(f"{stem}_gt.mp4"),   all_gt_frames,   fps=args.fps)

    print(json.dumps({
        "event": "done",
        "output": str(output),
        "frames": len(all_gen_frames),
        "chunks": num_chunks,
        "duration_sec": round(len(all_gen_frames) / args.fps, 1),
    }), flush=True)


if __name__ == "__main__":
    main()
