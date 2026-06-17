"""
EgoX-style width-concat training utilities.

Reference: EgoX (DAVIAN-Robotics/EgoX), sft_trainer.py
Key idea:
  - Target  = cat([exo_lat, ego_gt_lat], dim=-1)      # [B, 16, T, H, W_exo+W_ego]
  - Condition= cat([mask_4ch, exo_lat, warp_lat], dim=1) # [B, 20, T, H, W_exo+W_ego]
  - Model in = cat([noisy_16ch, condition_20ch], dim=1)  # [B, 36, T, H, W_exo+W_ego]
  - Exo half of noisy restored to clean before forward (no noise on exo side)
  - Loss only on ego (right) half
"""
from __future__ import annotations

import torch
import torch.nn as nn
from diffusers.training_utils import compute_loss_weighting_for_sd3

from warp_as_history_rfm.training.core import (
    flow_matching_train_exact_items,
    transformer_model_forward,
    transformer_compute_dtype,
)


def patch_transformer_for_egox(transformer, is_main: bool = True):
    """Expand patch_embedding from 16-ch to 36-ch (zero-init extra channels).

    EgoX model input = cat([noisy(16ch), mask(4ch), exo(16ch), warp(16ch)], dim=1) = 36ch.
    We keep original 16-ch weights and zero-init the 20 new channels so the
    pre-trained model behaviour is preserved at the start of fine-tuning.
    """
    old = transformer.patch_embedding  # Conv3d(16, inner_dim, (1,2,2), stride=(1,2,2))
    new = nn.Conv3d(
        36,
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=old.bias is not None,
    ).to(device=old.weight.device, dtype=old.weight.dtype)

    with torch.no_grad():
        new.weight[:, :16] = old.weight.data.clone()
        new.weight[:, 16:] = 0.0
        if old.bias is not None:
            new.bias.data.copy_(old.bias.data)

    transformer.patch_embedding = new

    if is_main:
        import json
        print(json.dumps({
            "event": "transformer_patch_embedding_patched_36ch",
            "old_in_channels": 16,
            "new_in_channels": 36,
            "out_channels": int(old.out_channels),
        }), flush=True)


def build_egox_mask(
    B: int,
    T_lat: int,
    H_lat: int,
    W_lat_total: int,
    exo_lat_width: int,
    device,
) -> torch.Tensor:
    """Build 4-channel binary mask [B, 4, T_lat, H_lat, W_lat_total].

    1.0 = exo side (visible / conditioned), 0.0 = ego side (to generate).
    The 4 channels are the same binary pattern repeated to match the 20-ch
    condition format (4ch mask + 16ch exo/warp latent = 20ch).

    Note: EgoX uses a temporal-fold trick (first frame × vae_temporal_factor)
    to produce exactly 4 channels. For WAH (T_lat=9 per chunk) the same fold
    would give [B, 4, 9, H, W] which we achieve by simply repeating 4 times,
    accomplishing the same spatial signalling without the temporal reshape.
    """
    mask = torch.zeros(B, 4, T_lat, H_lat, W_lat_total, device=device)
    mask[:, :, :, :, :exo_lat_width] = 1.0  # exo side = visible
    return mask


def flow_matching_loss_egox(
    pipe,
    prompt_embeds,
    target_latents: torch.Tensor,   # [B, 16, T_lat, H_lat, W_exo+W_ego]
    egox_condition: torch.Tensor,   # [B, 20, T_lat, H_lat, W_exo+W_ego]
    histories: dict,
    args,
    device,
    ego_lat_width: int,             # W_ego in latent space
):
    """Flow-matching loss with EgoX-style width-concat and ego-only loss masking.

    Returns (loss, stats_dict, None) matching the signature of opt.flow_matching_loss.
    """
    stage_items = flow_matching_train_exact_items(pipe, target_latents, args, device)
    transformer_dtype = transformer_compute_dtype(pipe.transformer)

    # Build 36ch model inputs for each pyramid stage.
    # For each stage:
    #   1. Restore exo half of noisy_latents to clean (no diffusion noise on exo side).
    #   2. cat([noisy_16ch, egox_condition_20ch], dim=1) → 36ch.
    noisy_model_inputs = []
    for item in stage_items:
        noisy = item["noisy_latents"].clone()
        clean_stage = item["target"]  # stage-specific clean latent, same spatial res as noisy
        # Scale ego_lat_width to match the current pyramid stage's spatial resolution.
        scale = noisy.shape[-1] / target_latents.shape[-1]
        half_w = round(ego_lat_width * scale)
        # Restore exo (left) half to clean — no diffusion noise on the exo side.
        noisy[:, :, :, :, :half_w] = clean_stage[:, :, :, :, :half_w]
        # Downsample condition to match the current pyramid stage resolution.
        cond_stage = torch.nn.functional.interpolate(
            egox_condition.float().view(
                egox_condition.shape[0] * egox_condition.shape[2],
                egox_condition.shape[1],
                egox_condition.shape[3],
                egox_condition.shape[4],
            ),
            size=(noisy.shape[-2], noisy.shape[-1]),
            mode="bilinear",
            align_corners=False,
        ).view(
            egox_condition.shape[0],
            egox_condition.shape[1],
            egox_condition.shape[2],
            noisy.shape[-2],
            noisy.shape[-1],
        ).to(device=noisy.device, dtype=noisy.dtype)
        egox_input = torch.cat([noisy, cond_stage], dim=1)  # [B, 36, T, H_s, W_s]
        noisy_model_inputs.append(egox_input.to(dtype=transformer_dtype))

    timesteps = [item["timesteps"] for item in stage_items]
    targets   = [item["target"]    for item in stage_items]
    sigmas    = [item["sigmas"]    for item in stage_items]

    model_pred = transformer_model_forward(
        pipe,
        noisy_model_inputs,
        timesteps,
        prompt_embeds,
        histories,
        attention_kwargs=None,
    )

    if not isinstance(model_pred, list):
        model_pred = [model_pred]

    stage_losses = []
    stats = {}
    for item_s, cur_pred, target, cur_sigmas in zip(stage_items, model_pred, targets, sigmas):
        stage_id = item_s["stage_id"]
        weighting = compute_loss_weighting_for_sd3(
            weighting_scheme=args.weighting_scheme, sigmas=cur_sigmas
        )
        # Loss only on ego (right) half — scale ego_lat_width to stage resolution.
        half_w_s = round(ego_lat_width * target.shape[-1] / target_latents.shape[-1])
        pred_ego   = cur_pred[:, :, :, :, half_w_s:]
        target_ego = target[:, :, :, :, half_w_s:]
        stage_loss = torch.mean(
            (weighting.float() * (pred_ego.float() - target_ego.float()) ** 2)
            .reshape(target.shape[0], -1),
            dim=1,
        ).mean()
        stage_losses.append(stage_loss)
        stats[f"flow_mse_stage{stage_id}"]       = stage_loss.detach()
        stats[f"sigma_stage{stage_id}"]           = cur_sigmas.detach().float().mean()
        stats[f"pred_ego_norm_stage{stage_id}"]   = pred_ego.float().square().mean().sqrt().detach()
        stats[f"target_ego_norm_stage{stage_id}"] = target_ego.float().square().mean().sqrt().detach()

    total_loss = torch.stack(stage_losses).mean()
    stats["flow_mse"] = total_loss.detach()
    return total_loss, stats, None
