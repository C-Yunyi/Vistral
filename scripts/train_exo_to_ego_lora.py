#!/usr/bin/env python3
"""
Train an exo→ego video synthesis LoRA on top of Helios (Warp-as-History).

Cross-view warp replaces the original Pi3X ego-warp:
  exo frames → Pi3X depth → cross-view project to ego viewpoint → warp_latents
  ego frames → VAE encode → target_latents (training target)

Usage:
    torchrun --nproc_per_node=3 scripts/train_exo_to_ego_lora.py \
        --prompt_csv data/training/cooking_exo_ego_train.csv \
        --base_model_path checkpoints/helios-distilled \
        --output_dir runs/exo_to_ego_lora \
        --max_steps 3000 --lora_rank 32

Changes vs train_ego_warp_rfm_lora.py:
  - CSV has columns: take_name, ego_video, exo_video, traj_dir, cam_uid, prompt
  - Cache: ExoEgoTrainingCache (cross-view warp) instead of OnlineWarpTrainingCache
  - visible_token_drop disabled (no warp visibility mask available)
  - No camera-control prompt trigger prefix
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch.distributed as dist


def init_distributed():
    if "LOCAL_RANK" not in os.environ:
        return 0, 1, torch.device("cuda")
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size(), torch.device(f"cuda:{local_rank}")


def dist_all_reduce_mean(tensor):
    if not dist.is_initialized():
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
    return tensor


os.environ.setdefault("XFORMERS_DISABLED", "1")


def _disable_broken_flash_attn_imports():
    try:
        import transformers.utils.import_utils as import_utils
        import transformers.utils as transformers_utils
    except Exception:
        return

    def _false(*_a, **_k):
        return False

    for mod in (import_utils, transformers_utils):
        for attr in ("is_flash_attn_2_available", "is_flash_attn_greater_or_equal",
                     "is_flash_attn_greater_or_equal_2_10"):
            if hasattr(mod, attr):
                setattr(mod, attr, _false)
    try:
        import diffusers.utils.import_utils as diffusers_import_utils
        import diffusers.utils as diffusers_utils
        for mod in (diffusers_import_utils, diffusers_utils):
            for attr in ("is_xformers_available", "is_flash_attn_available",
                         "is_flash_attn_3_available", "is_flash_attn_version"):
                if hasattr(mod, attr):
                    setattr(mod, attr, _false)
        diffusers_import_utils._xformers_available = False
        diffusers_import_utils._flash_attn_available = False
        diffusers_import_utils._flash_attn_3_available = False
    except Exception:
        pass


_disable_broken_flash_attn_imports()

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import torch
from tqdm import tqdm

from warp_as_history_rfm.training import core as opt
from warp_as_history_rfm.training.data import (
    encode_prompt_cached,
    LazyPreparedItems,
)
from warp_as_history_rfm.training.exo_ego_data import build_exo_ego_training_cache
from warp_as_history_rfm.training.utils import (
    current_train_lr,
    release_cuda_cache,
    save_lora,
    scalar,
    write_json,
    next_index_generator,
)

DEFAULT_HELIOS_MODEL = "checkpoints/helios-distilled"


# ---------------------------------------------------------------------------
# CSV normalization (custom: handles ego_video/exo_video/traj_dir columns)
# ---------------------------------------------------------------------------

def normalize_exo_ego_dataframe(df):
    """
    Normalize the cooking_exo_ego_train.csv into a format compatible with
    LazyPreparedItems.  Adds 'id' and 'online_row_index' fields expected by
    the training loop.
    """
    rows = []
    for row_index, (_, row) in enumerate(df.iterrows()):
        d = row.to_dict()
        d["id"] = str(d.get("take_name", f"exo_ego_{row_index:06d}"))
        d["online_row_index"] = int(row_index)
        # 'prompt' column is already correct — no camera-control trigger needed
        rows.append(d)
    normalized = df.__class__(rows)
    meta = {"rows": len(rows), "type": "exo_ego"}
    return normalized, meta


# ---------------------------------------------------------------------------
# Item preparation (wraps ExoEgoTrainingCache.sample_case → latents)
# ---------------------------------------------------------------------------

def prepare_exo_ego_item(
    pipe, row_index, exact_args, device, mean, std,
    keep_frames, cache_dir, memory_prompt_cache, prepare_index=0,
    preloaded_case=None,
):
    cache = getattr(exact_args, "online_warp_cache", None)
    if cache is None:
        raise ValueError("ExoEgoTrainingCache not attached to exact_args.")

    case = preloaded_case if preloaded_case is not None else cache.sample_case(row_index, prepare_index)
    seq = case["seq"]
    prompt_text = str(case["prompt"])
    use_sink = bool(getattr(exact_args, "use_sink", False))
    if use_sink:
        first_frame = case.get("sink_frame", case["condition_frame"])
    else:
        first_frame = case["condition_frame"]
    target_frames = case["target_frames"]
    history_frames = case["warp_frames"]        # cross-view warped exo frames
    mask_frames = case["warp_mask_frames"]      # L-mode PIL images: 255=filled, 0=hole
    exo_frames_chunk = case.get("exo_frames_chunk", None)  # raw exo frames (Plan A/B)

    # Warp dropout: with prob p, blank the warp + all-hole mask so ALL warp tokens
    # are dropped → the model must rely on exo (gives the exo branch real gradient).
    _wd_p = float(getattr(exact_args, "warp_dropout_prob", 0.0))
    if _wd_p > 0.0 and random.random() < _wd_p:
        from PIL import Image as _PImg
        history_frames = [_PImg.new("RGB", f.size, (0, 0, 0)) for f in history_frames]
        mask_frames = [_PImg.new("L", m.size, 0) for m in mask_frames]
        if int(os.environ.get("RANK", "0")) == 0:
            print(json.dumps({"event": "warp_dropout_applied", "seq": seq}), flush=True)

    use_plan_a = bool(getattr(exact_args, "exo_as_history_long", False))
    use_plan_b = bool(getattr(exact_args, "exo_concat_warp", False))

    # Pass visibility mask so the model skips attending to hole tokens
    exact_args.history_visibility_extra_mask_frames = mask_frames

    with torch.no_grad():
        # 3ch encodes: _ConvInDispatch routes these automatically to the original
        # 3ch conv_in; no context manager swap needed.
        target_latents = opt.encode_video_latents(
            pipe, target_frames, exact_args, device, mean, std
        ).detach()

        cached_prompt_embeds, prompt_cache_status = encode_prompt_cached(
            pipe, prompt_text, exact_args, device, cache_dir, memory_prompt_cache,
        )

        # Plan B Level-2 (Warped Latent): replace VAE(splat RGB) with
        # VAE(clean exo) + grid_sample, using the SAME helpers as inference so
        # train/infer warp latents match (avoids the OOD that caused artifacts).
        warp_latents_override = None
        if bool(getattr(exact_args, "use_warped_latent", False)):
            warp_grids = case.get("warp_grids")
            if warp_grids is None or exo_frames_chunk is None:
                raise ValueError(
                    "use_warped_latent requires warp_grids + exo_frames_chunk from sample_case."
                )
            from warp_as_history_rfm.warp_latent import apply_warped_latent_video
            exo_video = pipe.video_processor.preprocess_video(
                exo_frames_chunk, height=exact_args.height, width=exact_args.width
            )
            _, exo_latent = pipe.prepare_video_latents(
                exo_video,
                latents_mean=mean,
                latents_std=std,
                num_latent_frames_per_chunk=exact_args.num_latent_frames_per_chunk,
                dtype=torch.float32,
                device=device,
                generator=torch.Generator(device=device).manual_seed(int(exact_args.seed)),
            )
            warp_latents_override = apply_warped_latent_video(exo_latent.float(), warp_grids)

        # Plan B4.5 (True MosaicMem / Warped RoPE): warped latent + ego-projected RoPE.
        # Content: backward-warped exo latent in ego space (same VAE path as use_warped_latent).
        # Positions: ego-projected RoPE from case["warp_rope_positions"] (injected below).
        if bool(getattr(exact_args, "use_warp_rope", False)):
            if exo_frames_chunk is None:
                raise ValueError(
                    "use_warp_rope requires exo_frames_chunk from sample_case. "
                    "Ensure depth_maps are available (not warp_cache_ok fast path without exo)."
                )
            b4_exo_video = pipe.video_processor.preprocess_video(
                exo_frames_chunk, height=exact_args.height, width=exact_args.width
            )
            _, b4_exo_latent = pipe.prepare_video_latents(
                b4_exo_video,
                latents_mean=mean,
                latents_std=std,
                num_latent_frames_per_chunk=exact_args.num_latent_frames_per_chunk,
                dtype=torch.float32,
                device=device,
                generator=torch.Generator(device=device).manual_seed(int(exact_args.seed)),
            )
            # B4.5: apply backward warp so content is in ego space (not raw exo).
            warp_grids_b45 = case.get("warp_grids")
            if warp_grids_b45 is not None:
                from warp_as_history_rfm.warp_latent import apply_warped_latent_video
                warp_latents_override = apply_warped_latent_video(b4_exo_latent.float(), warp_grids_b45)
            else:
                warp_latents_override = b4_exo_latent.float()  # fallback: no grids

        # prepare_condition with sink_frame → image_latents (sink prefix) + fake_image_latents (discarded below)
        prompt_embeds, image_latents, fake_image_latents, video_latents = opt.prepare_condition(
            pipe,
            first_frame,
            prompt_text,
            exact_args,
            device,
            mean,
            std,
            history_frames=history_frames,  # 3ch warp frames
            prompt_embeds_override=cached_prompt_embeds,
            warp_latents_override=warp_latents_override,
        )

        # Two-path sink+recent: only active when --use_sink is set.
        # DiffSynth-style: encode recent as a clean single-frame latent via
        # prepare_image_latents (same .sample() convention as sink), not .mode().
        if use_sink:
            recent_aug_strength = float(getattr(exact_args, "recent_aug_strength", 0.0))
            recent_frame = case["condition_frame"]
            if recent_aug_strength > 0:
                from warp_as_history_rfm.training.exo_ego_data import augment_recent
                recent_frame = augment_recent(recent_frame, strength=recent_aug_strength)
            recent_tensor = pipe.video_processor.preprocess(
                recent_frame, height=exact_args.height, width=exact_args.width
            )
            recent_latents, _ = pipe.prepare_image_latents(
                recent_tensor,
                latents_mean=mean,
                latents_std=std,
                num_latent_frames_per_chunk=exact_args.num_latent_frames_per_chunk,
                dtype=torch.float32,
                device=device,
                generator=torch.Generator(device=device).manual_seed(exact_args.seed),
            )
            fake_image_latents = recent_latents.float().detach()

        # Ego memory: encode retrieved past ego chunks → fill history_long.
        # memory_latents     (similar view)    → last 9 of 16 slots
        # memory_latents_dis (dissimilar view) → first 7 of 16 slots (complementary viewpoint)
        memory_latents = None
        memory_latents_dis = None
        use_ego_memory = bool(getattr(exact_args, "use_ego_memory", False))
        if use_ego_memory and case.get("memory_frames") is not None:
            import numpy as _np_mem
            from PIL import Image as _Image_mem
            from warp_as_history_rfm.training.exo_ego_data import augment_memory_frame
            mem_aug = float(getattr(exact_args, "mem_aug_strength", 0.5))
            mem_frames = case["memory_frames"]
            if mem_aug > 0:
                mem_frames = [
                    _Image_mem.fromarray(augment_memory_frame(_np_mem.array(f), mem_aug))
                    for f in mem_frames
                ]
            memory_latents = opt.encode_video_latents(
                pipe, mem_frames, exact_args, device, mean, std
            ).detach()
            if case.get("memory_frames_dissimilar") is not None:
                dis_frames = case["memory_frames_dissimilar"]
                if mem_aug > 0:
                    dis_frames = [
                        _Image_mem.fromarray(augment_memory_frame(_np_mem.array(f), mem_aug))
                        for f in dis_frames
                    ]
                memory_latents_dis = opt.encode_video_latents(
                    pipe, dis_frames, exact_args, device, mean, std
                ).detach()

        # Plan A: encode raw exo frames separately → fill history_long
        exo_latents = None
        if use_plan_a and exo_frames_chunk is not None:
            exo_latents = opt.encode_video_latents(
                pipe, exo_frames_chunk, exact_args, device, mean, std
            ).detach()

        # Idea 3 (Dual-Stream): encode raw exo frames → parallel block in
        # history_short (shares warp RoPE positions, full texture, no holes).
        exo_latents_short = None
        if bool(getattr(exact_args, "dual_stream", False)) and exo_frames_chunk is not None:
            exo_latents_short = opt.encode_video_latents(
                pipe, exo_frames_chunk, exact_args, device, mean, std
            ).detach()

        # Section 14 Route B (Exo-as-Reference): raw exo latent for the position-free
        # appearance bank. Reuse an already-encoded exo latent if available.
        exo_ref_latents = None
        if bool(getattr(exact_args, "exo_ref", False)) and exo_frames_chunk is not None:
            if exo_latents_short is not None:
                exo_ref_latents = exo_latents_short
            elif exo_latents is not None:
                exo_ref_latents = exo_latents
            else:
                exo_ref_latents = opt.encode_video_latents(
                    pipe, exo_frames_chunk, exact_args, device, mean, std
                ).detach()

        # Plan B: 6ch encode — _ConvInDispatch routes 6ch tensor to conv_6ch automatically
        if use_plan_b and exo_frames_chunk is not None:
            warp_video = pipe.video_processor.preprocess_video(
                history_frames, height=exact_args.height, width=exact_args.width
            ).to(device=device, dtype=pipe.vae.dtype)
            exo_video = pipe.video_processor.preprocess_video(
                exo_frames_chunk, height=exact_args.height, width=exact_args.width
            ).to(device=device, dtype=pipe.vae.dtype)
            combined_6ch = torch.cat([warp_video, exo_video], dim=1)  # (1, 6, T, H, W)
            dist = pipe.vae.encode(combined_6ch).latent_dist
            raw_latents = dist.mode() if hasattr(dist, "mode") else dist.mean
            video_latents = ((raw_latents - mean) * std).float().detach()

        # Dual-chunk: encode the prev chunk's ego frames, select flow-guided latents,
        # latent-space noise aug, then fill history_long/mid (ported from Warp-as-History).
        prev_chunk_latents = None
        _prev_ego = case.get("prev_ego_frames")
        if bool(getattr(exact_args, "dual_chunk_history", False)) and _prev_ego is not None:
            all_prev = opt.encode_video_latents(
                pipe, _prev_ego, exact_args, device, mean, std
            ).detach()
            _sel = case.get("prev_ego_selected_latent_indices")
            if _sel:
                _idx = torch.tensor(_sel, dtype=torch.long, device=all_prev.device)
                prev_chunk_latents = all_prev[:, :, _idx]
            else:
                prev_chunk_latents = all_prev
            _aug = float(getattr(exact_args, "recent_aug_strength", 0.0))
            if _aug > 0:
                _s = float(torch.rand(1).item()) * _aug
                prev_chunk_latents = (1.0 - _s) * prev_chunk_latents + _s * torch.randn_like(prev_chunk_latents)
            print(json.dumps({"event": "dual_chunk_fired", "seq": seq,
                              "n_selected": int(prev_chunk_latents.shape[2]),
                              "selected_idx": _sel}), flush=True)

        histories = opt.make_histories(
            pipe,
            image_latents,
            fake_image_latents,
            exact_args,
            device,
            video_latents=video_latents,
            seq=seq,
            exo_latents=exo_latents,
            memory_latents=memory_latents,
            memory_latents_dis=memory_latents_dis,
            exo_latents_short=exo_latents_short,
            prev_chunk_latents=prev_chunk_latents,
        )

        # Plan B4: attach ego-projected RoPE positions so loss function can build attention_kwargs.
        _rope_pos_np = case.get("warp_rope_positions")   # [2, n_lat, h_tok, w_tok] or None
        _rope_valid_np = case.get("warp_rope_valid")     # [n_lat, h_tok, w_tok] bool or None
        if _rope_pos_np is not None:
            import numpy as _np
            _pos_t = torch.from_numpy(_np.asarray(_rope_pos_np))
            _val_t = torch.from_numpy(_np.asarray(_rope_valid_np)) if _rope_valid_np is not None else None
            if bool(getattr(exact_args, "use_warp_rope", False)):
                # B4: positions for the self-attn history-short (warp) slot.
                histories["warp_rope_positions_yx"] = _pos_t
                histories["warp_rope_valid"] = _val_t
            elif bool(getattr(exact_args, "exo_ref_warprope", False)):
                # exo_ref-warprope: positions for the attn2 exo cross-attention bank.
                histories["exo_ref_positions_yx"] = _pos_t
                histories["exo_ref_valid"] = _val_t

        # Plan 7B2D: attach ego-rotated RoPE positions for history_long tokens.
        _long_pos_np = case.get("history_long_rope_positions")  # [2, n_lat, h_tok, w_tok] or None
        _long_valid_np = case.get("history_long_rope_valid")    # [n_lat, h_tok, w_tok] bool or None
        if _long_pos_np is not None:
            import numpy as _np7b2d
            histories["history_long_rope_positions_yx"] = torch.from_numpy(_np7b2d.asarray(_long_pos_np))
            if _long_valid_np is not None:
                histories["history_long_rope_valid"] = torch.from_numpy(_np7b2d.asarray(_long_valid_np))

        # Section 14 Route B: attach raw exo latent so the loss pools it into exo tokens.
        if bool(getattr(exact_args, "exo_ref", False)) and exo_ref_latents is not None:
            histories["exo_ref_latents"] = exo_ref_latents

    from warp_as_history_rfm.training.utils import detach_tree
    item = {
        "seq": seq,
        "prompt": prompt_text,
        "prompt_raw": case.get("prompt_raw", prompt_text),
        "target_latents": target_latents,
        "prompt_embeds": prompt_embeds.detach(),
        "histories": detach_tree(histories),
        "prompt_cache_status": prompt_cache_status,
        "training": case["metadata"],
    }
    if keep_frames:
        item["target_frames"] = [f.resize((exact_args.width, exact_args.height)) for f in target_frames]
        item["history_frames"] = [f.resize((exact_args.width, exact_args.height)) for f in history_frames]

    print(json.dumps({"event": "exo_ego_item_prepared", **case["metadata"]}), flush=True)
    return item


class ExoEgoLazyItems:
    """Drop-in replacement for LazyPreparedItems using ExoEgoTrainingCache."""

    def __init__(self, pipe, df, exact_args, device, mean, std, cache_dir):
        self.pipe = pipe
        self.rows = [row for _, row in df.iterrows()]
        self.exact_args = exact_args
        self.device = device
        self.mean = mean
        self.std = std
        self.cache_dir = cache_dir
        self.memory_prompt_cache = {}
        self.prompt_cache_status_counts = {}
        self.prepare_counter = 0

        if getattr(self.exact_args, "online_warp_cache", None) is None:
            self.exact_args.online_warp_cache = build_exo_ego_training_cache(
                df, self.exact_args, self.device
            )

    def __len__(self):
        return len(self.rows)

    def get(self, idx, preloaded_case=None):
        idx = int(idx)
        row = self.rows[idx]
        print(json.dumps({
            "event": "prepare_item_start",
            "index": idx,
            "seq": str(row.get("id", idx)),
        }), flush=True)
        self.prepare_counter += 1
        row_index = int(row.get("online_row_index", idx))

        item = prepare_exo_ego_item(
            self.pipe,
            row_index,
            self.exact_args,
            self.device,
            self.mean,
            self.std,
            keep_frames=False,
            cache_dir=self.cache_dir,
            memory_prompt_cache=self.memory_prompt_cache,
            prepare_index=self.prepare_counter,
            preloaded_case=preloaded_case,
        )
        status = item.pop("prompt_cache_status", "unknown")
        self.prompt_cache_status_counts[status] = self.prompt_cache_status_counts.get(status, 0) + 1
        return item


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model_path", default=DEFAULT_HELIOS_MODEL)
    parser.add_argument("--transformer_path", default="")
    parser.add_argument("--prompt_csv", default="data/training/cooking_exo_ego_train.csv")
    parser.add_argument("--output_dir", default="runs/exo_to_ego_lora")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of CSV rows (for debugging)")
    parser.add_argument("--max_steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_schedule", choices=["constant", "cosine", "linear"], default="constant")
    parser.add_argument("--lr_schedule_final_ratio", type=float, default=1.0)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--num_frames", type=int, default=33)
    parser.add_argument("--num_latent_frames_per_chunk", type=int, default=9)
    parser.add_argument("--history_sizes", type=int, nargs=3, default=[16, 2, 1])
    parser.add_argument("--history_temporal_layout", default="long_mid_short")
    parser.add_argument("--pyramid_num_inference_steps_list", type=int, nargs="+", default=[2, 2, 2])
    parser.add_argument("--attention_backend", default="native")
    parser.add_argument("--flow_matching_stage_id", type=int, default=0)
    parser.add_argument("--flow_matching_stage_sampling", default="fixed")
    parser.add_argument("--flow_matching_train_exact_timestep_sampling", default="training_density")
    parser.add_argument("--online_frame_stride", type=int, default=1)
    parser.add_argument("--online_max_video_frames", type=int, default=33)
    parser.add_argument("--online_pi3_pixel_limit", type=int, default=255000)
    parser.add_argument("--online_pi3_conf_threshold", type=float, default=0.1)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_target_modules", default="attn1.to_q,attn1.to_k,attn1.to_v,attn1.to_out.0,attn2.to_q,attn2.to_k,attn2.to_v,attn2.to_out.0")
    parser.add_argument("--lora_adapter_name", default="exo_to_ego")
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=1)
    parser.add_argument("--resume_from", default="", help="Path to a lora_stepXXXX.pt checkpoint to resume from.")
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tensorboard_log_dir", default="")
    parser.add_argument("--prompt_cache_dir", default="data/training/prompt_cache/helios_distilled_512")
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--use_rfm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rfm_xi_max", type=float, default=0.1)
    parser.add_argument("--rfm_beta", type=float, default=4.0)
    parser.add_argument("--min_warp_coverage", type=float, default=0.0,
                        help="Minimum average warp coverage (0-1) to accept a training chunk. 0=disabled.")
    parser.add_argument("--pi3x_cache_dir", type=str,
                        default="data/pi3x_depth_cache",
                        help="Directory to cache Pi3X depth maps across training runs. "
                             "Relative paths are resolved from the repo root. "
                             "Set to '' to disable caching.")
    parser.add_argument("--cam_rank_weight", type=float, default=2.0,
                        help="When the CSV has a 'cam_rank' column (0=best_exo, 1=second, ...), "
                             "sample row i with weight = cam_rank_weight^(-rank[i]).  "
                             "E.g. default 2.0 → best camera is 2× more likely than second, "
                             "4× more likely than third.  Set to 1.0 for uniform sampling.")
    # Warp generation mode (read by ExoEgoTrainingCache; gt uses ground-truth ego poses)
    parser.add_argument("--warp_mode", default="gt", choices=["pi3x", "gt", "pi3x_full"],
                        help="Cross-view warp mode: pi3x (depth-estimated), gt (ground-truth ego "
                             "poses), or pi3x_full. Must match inference --warp_mode.")
    parser.add_argument("--max_sequence_length", type=int, default=512,
                        help="Text-encoder (UMT5) token budget. UMT5 has no hard cap (relative "
                             "position bias), so raise this for long prompts (e.g. 1024 for EgoX "
                             "prompts, ~991 max tokens). Must match inference --max_sequence_length.")
    # C1: geometry-only warp (transport geometry, let prior synthesize appearance)
    parser.add_argument("--warp_attribute", default="rgb", choices=["rgb", "pointmap", "normal"],
                        help="What the cross-view warp transports as colour: rgb (B0, exo "
                             "appearance), pointmap (B1, ego-frame XYZ), or normal (ego-frame "
                             "surface normal). Geometry attrs keep identical coverage/holes but "
                             "leak no exo texture. Must match inference --warp_attribute.")
    parser.add_argument("--warp_pointmap_range", type=float, default=4.0,
                        help="Fixed symmetric range (metres) for --warp_attribute pointmap "
                             "normalization; frame-independent so the warp history stays "
                             "temporally consistent while preserving parallax.")
    # Exo frame injection experiments
    parser.add_argument("--exo_as_history_long", action="store_true",
                        help="[Plan A] VAE-encode raw exo frames and inject into latents_history_long slot.")
    parser.add_argument("--exo_concat_warp", action="store_true",
                        help="[Plan B] Concatenate raw exo frames with warp frames (6-ch), "
                             "patch VAE encoder first conv to accept 6 channels.")
    parser.add_argument("--use_warped_latent", action="store_true",
                        help="[Plan B Level-2] Build warp latents as VAE(clean exo) + grid_sample "
                             "instead of VAE(splatted RGB warp). Must match inference --use_warped_latent.")
    parser.add_argument("--use_warp_rope", action="store_true",
                        help="[Plan B4 / True MosaicMem] Raw exo latent + ego-projected RoPE positions. "
                             "Must match inference --use_warp_rope.")
    parser.add_argument("--dual_stream", action="store_true",
                        help="[Idea 3 / Dual-Stream] VAE-encode raw exo frames into a parallel "
                             "9-frame block in history_short, sharing the warp RoPE positions "
                             "(same current moment, different view). Complements sparse warp with "
                             "full exo texture. Must match inference --dual_stream.")
    parser.add_argument("--warp_dropout_prob", type=float, default=0.0,
                        help="Probability of fully dropping the warp for a training sample "
                             "(blank warp frames + all-hole visibility mask), forcing the model to "
                             "rely on exo. Gives the exo branch real gradient (see exoref-scale-zero).")
    parser.add_argument("--exo_ref_scale_init", type=float, default=0.0,
                        help="Initial value of the exo_ref scale gate (>0 gives exo a non-zero "
                             "voice from the start; pair with --warp_dropout + --exo_ref_no_wd).")
    parser.add_argument("--exo_ref_no_wd", action="store_true",
                        help="Exclude exo_ref params (k_lora/v_lora/scale) from AdamW weight decay so "
                             "the scale gate is not actively pulled toward 0.")
    parser.add_argument("--dual_chunk_history", action="store_true",
                        help="Dual-chunk training: load the PREVIOUS 33-frame chunk's ego frames and "
                             "fill history_long/mid (instead of zeros). Teaches the model to use AR "
                             "history. Ported from Warp-as-History.")
    parser.add_argument("--dual_chunk_n_frames", type=int, default=4,
                        help="How many of the prev chunk's 9 latent frames to select via optical flow "
                             "(9 = full previous chunk).")
    parser.add_argument("--dual_chunk_flow_mode", default="mixed", choices=["high", "low", "mixed"],
                        help="Optical-flow frame selection: high=action keyframes, low=static "
                             "background, mixed=50/50 random per step.")
    parser.add_argument("--leak_ego_warp", action="store_true",
                        help="[ORACLE / upper-bound probe] Replace the warp conditioning CONTENT with "
                             "the target ego GT itself (full coverage, no holes, no cross-view error). "
                             "NOT deployable (leaks the target at train time). Isolates conditioning "
                             "quality from model capacity: if plastic artifacts vanish, the bottleneck "
                             "is warp quality; if they persist, the bottleneck is the model/decoder.")
    parser.add_argument("--exo_ref", action="store_true",
                        help="[Section 14 Route B] Exo-as-Appearance-Reference: inject raw exo as a "
                             "position-free content bank via a decoupled exo cross-attention on attn2 "
                             "(reuse base K/V + LoRA delta + zero-init scale). No RoPE on exo. "
                             "Trainable footprint stays LoRA-sized; base frozen.")
    parser.add_argument("--exo_ref_rank", type=int, default=16,
                        help="LoRA rank for the exo K/V delta in --exo_ref.")
    parser.add_argument("--exo_ref_warprope", action="store_true",
                        help="[exo_ref + Warped RoPE] Drop the (9,8,8) pooling: feed the FULL exo token "
                             "grid into the attn2 exo cross-attention and give each exo key an "
                             "ego-projected RoPE position (reuses the warp-rope projection). Pooling "
                             "exists only because positionless tokens cannot place detail; positions "
                             "remove that need. Requires --exo_ref. [[true-mosaic-mem-b4]]")
    parser.add_argument("--exo_ref_pool", type=int, nargs=3, default=[9, 8, 8],
                        help="Parameter-free (t,h,w) pool of exo tokens after patch_embedding.")
    parser.add_argument("--use_sink", action="store_true",
                        help="Global sink conditioning: use ego_frames[0] as latents_prefix anchor "
                             "for all chunks. Requires matching --use_sink at inference.")
    # Persistent keyframe 3D memory (train/infer must match)
    parser.add_argument("--use_memory", action="store_true",
                        help="Multi-window training with persistent keyframe 3D memory: sample a "
                             "33-frame window at start=c*num_frames, reconstruct a static-scene "
                             "memory from the preceding GT ego frames [0,start), and composite it "
                             "(long, fills holes) under the current exo warp (short, priority). "
                             "Teaches the LoRA to use 3D-consistent persistent-memory conditioning. "
                             "Requires matching --use_memory at inference.")
    parser.add_argument("--mem_window_count", type=int, default=4,
                        help="Number of 33-frame windows per take (sets online_max_video_frames = "
                             "mem_window_count*num_frames). More windows = deeper history.")
    parser.add_argument("--mem_fov_deg", type=float, default=110.0,
                        help="Virtual pinhole FOV for ego fisheye rectification before Pi3X.")
    parser.add_argument("--mem_voxel", type=float, default=0.02,
                        help="Memory voxel size (metres) for dedup/recency.")
    parser.add_argument("--mem_motion_thresh", type=int, default=18,
                        help="Frame-diff threshold for the dynamic mask (exclude moving content).")
    parser.add_argument("--use_ego_memory", action="store_true",
                        help="[EgoMemory] Sample a past ego chunk with similar camera orientation "
                             "and fill latents_history_long with its VAE latent. "
                             "Must match --use_ego_memory at inference.")
    parser.add_argument("--ego_mem_win_count", type=int, default=4,
                        help="Number of windows to load from ego video for ego-memory retrieval "
                             "(each window = num_frames frames). Higher = more history diversity. "
                             "Default 4 (132 frames at num_frames=33).")
    parser.add_argument("--ego_mem_complementary", action="store_true",
                        help="[Idea 3] Also retrieve the LEAST similar past chunk and place it "
                             "in the first (long_size - mem_count) slots of history_long, "
                             "giving the model a complementary viewpoint alongside the similar one.")
    parser.add_argument("--ego_hist_long_rope", action="store_true",
                        help="[7B2D] Rotation-warped ego-projected RoPE positions for history_long tokens. "
                             "Each token in the memory ego chunk gets a position reflecting where it "
                             "appears in the current ego frame under the relative camera rotation.")
    parser.add_argument("--mem_keyframe_stride", type=int, default=1,
                        help="Subsample preceding ego frames by this stride when building memory "
                             "(>1 bounds point count / per-step cost).")
    parser.add_argument("--mem_aug_strength", type=float, default=0.5,
                        help="Degrade GT ego frames before writing them into the memory "
                             "(colour jitter + blur + noise) to simulate inference-time "
                             "generated-frame drift. 0=off, 0.5=mild, 1.0=strong.")
    parser.add_argument("--use_warp_memory", action="store_true",
                        help="Build KeyframeMemory from *exo* Pi3X depth (already cached) "
                             "instead of running a second Pi3X pass on GT ego frames. "
                             "Eliminates the ~14h ego cold-start and aligns training with "
                             "inference (which also uses exo→ego warp depth). "
                             "Requires --use_memory.")
    parser.add_argument("--recent_aug_strength", type=float, default=0.5,
                        help="Aug strength for recent ref (short history slot). Only active with --use_sink. "
                             "0=no aug, 0.5=mild jitter, 1.0=strong.")
    return parser.parse_args()


def _ckpt_path(value, label):
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.absolute()
    ckpt_root = (REPO_ROOT / "checkpoints").absolute()
    if not path.is_relative_to(ckpt_root):
        raise ValueError(f"{label} must be under {ckpt_root}, got {path}")
    if not path.is_dir():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return str(path)


def build_exact_args(args):
    exact = opt.parse_args([])
    exact.base_model_path = _ckpt_path(args.base_model_path, "--base_model_path")
    exact.transformer_path = _ckpt_path(args.transformer_path or args.base_model_path, "--transformer_path")
    exact.data_root = "data/training"
    exact.prompt_csv = args.prompt_csv

    # Warp-as-history mode: warp_frames go into latents_history_short
    exact.use_warp_as_history = True

    # Enable visible token drop: hole pixels (mask=0) are excluded from attention
    exact.history_visible_token_drop = True
    exact.history_visible_token_threshold = 0.1
    exact.history_invisible_token_mode = "none"
    exact.history_invisible_token_threshold = 0.1

    # No camera-control prompt trigger (cooking prompts are plain text)
    exact.online_prompt_trigger = "camctl23x."

    # History layout
    exact.history_positioning = "last_n_same_order"
    exact.history_position_count = int(args.num_latent_frames_per_chunk)
    exact.history_position_delta = 0
    exact.history_sizes = [int(x) for x in args.history_sizes]
    exact.history_temporal_layout = args.history_temporal_layout
    exact.history_assignment = "contiguous"
    exact.history_perturbation = "none"

    # Video geometry / resolution
    exact.height = int(args.height)
    exact.width = int(args.width)
    exact.num_frames = int(args.num_frames)
    exact.num_latent_frames_per_chunk = int(args.num_latent_frames_per_chunk)

    # Online data loader settings
    exact.online_frame_stride = int(args.online_frame_stride)
    exact.online_max_video_frames = int(args.online_max_video_frames)
    exact.online_pi3_pixel_limit = int(args.online_pi3_pixel_limit)
    exact.online_pi3_conf_threshold = float(args.online_pi3_conf_threshold)

    # Persistent keyframe 3D memory (multi-window training)
    exact.use_memory = bool(args.use_memory)
    exact.use_ego_memory = bool(args.use_ego_memory)
    exact.ego_mem_win_count = int(args.ego_mem_win_count)
    exact.ego_mem_complementary = bool(args.ego_mem_complementary)
    exact.ego_hist_long_rope = bool(args.ego_hist_long_rope)
    exact.mem_window_count = int(args.mem_window_count)
    exact.mem_fov_deg = float(args.mem_fov_deg)
    exact.mem_voxel = float(args.mem_voxel)
    exact.mem_motion_thresh = int(args.mem_motion_thresh)
    exact.mem_keyframe_stride = int(args.mem_keyframe_stride)
    exact.mem_aug_strength = float(args.mem_aug_strength)
    exact.use_warp_memory = bool(args.use_warp_memory)
    if exact.use_memory or exact.use_ego_memory:
        # Need enough decoded frames to cover all windows + their preceding history.
        exact.online_max_video_frames = int(args.mem_window_count) * int(args.num_frames)
    elif bool(args.dual_chunk_history):
        # Dual-chunk: cache 2 chunks = the preceding chunk + the official (prompt-aligned)
        # window. The precompute shifts the start back by one chunk so the official window
        # stays the TARGET (prompt match) and chunk 0 is its preceding chunk.
        exact.online_max_video_frames = 2 * int(args.num_frames)

    # Noise (used for image latent prefix noise when not RFM)
    exact.add_noise_to_video_latents = True
    exact.image_noise_sigma_min = 0.111
    exact.image_noise_sigma_max = 0.135
    exact.video_noise_sigma_min = 0.111
    exact.video_noise_sigma_max = 0.135

    # Flow matching
    exact.flow_matching_mode = "train_exact"
    exact.flow_matching_stage_sampling = args.flow_matching_stage_sampling
    exact.flow_matching_stage_id = int(args.flow_matching_stage_id)
    exact.flow_matching_train_exact_timestep_sampling = str(args.flow_matching_train_exact_timestep_sampling)
    exact.flow_matching_use_dynamic_shifting = "off"
    exact.weighting_scheme = "none"
    exact.pyramid_num_inference_steps_list = list(args.pyramid_num_inference_steps_list)
    exact.is_amplify_first_chunk = False

    # LoRA
    exact.lora_rank = int(args.lora_rank)
    exact.lora_alpha = int(args.lora_alpha)
    exact.lora_dropout = float(args.lora_dropout)
    exact.lora_target_modules = args.lora_target_modules
    exact.lora_adapter_name = args.lora_adapter_name

    # Optimisation
    exact.iters = int(args.max_steps)
    exact.lr = float(args.lr)
    exact.lr_schedule = args.lr_schedule
    exact.lr_schedule_final_ratio = float(args.lr_schedule_final_ratio)
    exact.gradient_checkpointing = bool(args.gradient_checkpointing)
    exact.overwrite = bool(args.overwrite)
    exact.seed = int(args.seed)

    # RFM
    exact.use_rfm = bool(args.use_rfm)
    exact.rfm_xi_max = float(args.rfm_xi_max)
    exact.rfm_beta = float(args.rfm_beta)

    # Warp coverage filtering
    exact.min_warp_coverage = float(args.min_warp_coverage)

    # Exo-injection experiment flags (bridged from args → exact_args so the
    # data-prep code, which reads getattr(exact_args, ...), actually sees them).
    exact.use_sink = bool(args.use_sink)
    exact.recent_aug_strength = float(args.recent_aug_strength)
    exact.exo_as_history_long = bool(args.exo_as_history_long)
    exact.exo_concat_warp = bool(args.exo_concat_warp)
    exact.use_warped_latent = bool(args.use_warped_latent)
    exact.use_warp_rope = bool(args.use_warp_rope)
    exact.warp_mode = str(args.warp_mode)
    exact.dual_stream = bool(args.dual_stream)
    exact.warp_dropout_prob = float(args.warp_dropout_prob)
    exact.dual_chunk_history = bool(args.dual_chunk_history)
    exact.dual_chunk_n_frames = int(args.dual_chunk_n_frames)
    exact.dual_chunk_flow_mode = str(args.dual_chunk_flow_mode)
    exact.leak_ego_warp = bool(args.leak_ego_warp)
    exact.exo_ref = bool(args.exo_ref)
    exact.exo_ref_pool = [int(x) for x in args.exo_ref_pool]
    exact.exo_ref_warprope = bool(args.exo_ref_warprope)
    exact.max_sequence_length = int(args.max_sequence_length)

    # Pi3X depth cache
    _pi3x_cache = str(args.pi3x_cache_dir).strip()
    if _pi3x_cache:
        _pi3x_cache_path = Path(_pi3x_cache)
        if not _pi3x_cache_path.is_absolute():
            _pi3x_cache_path = REPO_ROOT / _pi3x_cache_path
        exact.pi3x_cache_dir = str(_pi3x_cache_path)
    else:
        exact.pi3x_cache_dir = None

    # Attention
    exact.attention_backend = str(args.attention_backend)

    opt.validate_args(exact)
    return exact


# ---------------------------------------------------------------------------
# TensorBoard helpers (identical to original)
# ---------------------------------------------------------------------------

def _json_text(obj):
    return "```json\n" + json.dumps(obj, indent=2, sort_keys=True) + "\n```"


def create_tensorboard_writer(args, out_dir):
    if not bool(args.tensorboard):
        return None, None
    log_dir = Path(args.tensorboard_log_dir) if args.tensorboard_log_dir else out_dir / "tensorboard"
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Install tensorboard: pip install tensorboard") from exc
    writer = SummaryWriter(log_dir=str(log_dir))
    print(json.dumps({"event": "tensorboard_enabled", "log_dir": str(log_dir)}), flush=True)
    return writer, log_dir


def tensorboard_log_record(writer, record, step):
    if writer is None:
        return
    for tag, key in [("train/loss", "loss"), ("train/lr", "lr"), ("train/grad_norm", "grad_norm")]:
        v = record.get(key)
        if isinstance(v, (int, float)) and math.isfinite(v):
            writer.add_scalar(tag, float(v), int(step))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Plan B: VAE encoder first-conv patch (3ch → 6ch)
# ---------------------------------------------------------------------------

class _ConvInDispatch(torch.nn.Module):
    """Dispatches to conv_3ch or conv_6ch based on the input tensor's channel count.

    Avoids dynamic attribute-swapping on the encoder module, which does not
    reliably interact with PyTorch's nn.Module __setattr__ / _modules dict
    during the VAE's causal chunked encode loop.
    """
    def __init__(self, conv_3ch, conv_6ch):
        super().__init__()
        self.conv_3ch = conv_3ch
        self.conv_6ch = conv_6ch

    def forward(self, x, cache_x=None):
        conv = self.conv_3ch if x.shape[1] <= 3 else self.conv_6ch
        return conv(x, cache_x)


def _patch_vae_encoder_6ch(pipe, device, is_main=True):
    """Patch the VAE encoder's first conv from 3→6 input channels for Plan B.

    conv_in in WanVAE is WanCausalConv3d (Conv3d subclass), so we replace it
    with a _ConvInDispatch that routes to the original 3ch conv or a new 6ch
    conv based on the input channel count.  This allows 3ch encodes (target
    frames) and 6ch encodes (warp+exo concat) to coexist without context-
    manager swapping.  Only the 6ch conv is trainable.
    """
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    enc = pipe.vae.encoder
    old_conv = enc.conv_in   # WanCausalConv3d(3, dims[0], 3, padding=1)

    old_weight = old_conv.weight   # (out_ch, 3, kT, kH, kW)
    old_bias   = old_conv.bias
    in_ch  = old_weight.shape[1]  # 3
    out_ch = old_weight.shape[0]

    # Build 6-channel replacement using the same WanCausalConv3d class
    new_conv = WanCausalConv3d(in_ch * 2, out_ch,
                               kernel_size=3, padding=1).to(device=device, dtype=old_weight.dtype)
    with torch.no_grad():
        new_conv.weight[:, :in_ch] = old_weight.clone()
        new_conv.weight[:, in_ch:] = old_weight.clone() * 0.5
        if old_bias is not None:
            new_conv.bias.copy_(old_bias)

    # Replace conv_in with a dispatch module; freeze everything except the 6ch conv
    dispatch = _ConvInDispatch(old_conv, new_conv).to(device=device)
    enc.conv_in = dispatch

    pipe.vae.requires_grad_(False)
    new_conv.requires_grad_(True)

    if is_main:
        print(json.dumps({
            "event": "vae_encoder_patched_6ch",
            "old_in_channels": in_ch,
            "new_in_channels": in_ch * 2,
            "out_channels": out_ch,
        }), flush=True)


# Main training loop
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    exact_args = build_exact_args(args)

    rank, world_size, device = init_distributed()
    is_main = rank == 0

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    loss_path = out_dir / "train_loss.json"

    if is_main:
        if loss_path.exists() and not args.overwrite:
            raise FileExistsError(f"{loss_path} exists. Use --overwrite.")
        out_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    tb_writer, tb_log_dir = create_tensorboard_writer(args, out_dir) if is_main else (None, None)

    opt.seed_global_rng(args.seed + rank)

    # Load CSV and split across ranks
    csv_path = Path(args.prompt_csv)
    if not csv_path.is_absolute():
        csv_path = REPO_ROOT / csv_path
    df_full = pd.read_csv(csv_path)
    if args.limit:
        df_full = df_full.head(int(args.limit))

    df = df_full.iloc[rank::world_size].reset_index(drop=True)
    df, training_meta = normalize_exo_ego_dataframe(df)

    if df.empty:
        raise ValueError(f"Rank {rank}: no rows after split (total={len(df_full)}, world={world_size})")

    # Load Helios pipeline
    pipe = opt.load_pipeline(exact_args, device)
    mean, std = opt.latent_stats(pipe, device)

    # Plan B: patch VAE encoder first conv to accept 6-channel input (warp + exo concat)
    if getattr(args, "exo_concat_warp", False):
        _patch_vae_encoder_6ch(pipe, device, is_main)

    if is_main:
        write_json(out_dir / "train_config.json", {
            "train_args": vars(args),
            "training_data": training_meta,
            "world_size": world_size,
        })

    # Build ExoEgoTrainingCache (Pi3X precompute on exo frames, load calibrations)
    exact_args.online_warp_cache = build_exo_ego_training_cache(df, exact_args, device)

    items = ExoEgoLazyItems(pipe, df, exact_args, device, mean, std, args.prompt_cache_dir)

    if is_main:
        print(json.dumps({
            "event": "ready",
            "rank": rank,
            "world_size": world_size,
            "num_items": len(items),
        }), flush=True)
    if dist.is_initialized():
        dist.barrier()

    opt.seed_global_rng(args.seed + rank)
    adapter_name, lora_params, lora_stats = opt.setup_visible_lora(pipe.transformer, exact_args, "shared")
    if is_main:
        print(json.dumps(lora_stats), flush=True)

    # Section 14 Route B: install exo-as-reference cross-attn (new small params; base frozen).
    exo_ref_params = []
    if bool(getattr(exact_args, "exo_ref", False)):
        from warp_as_history_rfm.exo_ref import install_exo_ref
        exo_ref_params, _ = install_exo_ref(pipe.transformer, rank=int(args.exo_ref_rank),
                                            scale_init=float(getattr(args, "exo_ref_scale_init", 0.0)))
        if is_main:
            print(json.dumps({"event": "exo_ref_installed", "rank": int(args.exo_ref_rank),
                              "num_params": int(sum(p.numel() for p in exo_ref_params))}), flush=True)

    # Resume from checkpoint if requested
    start_step = 0
    if args.resume_from:
        ckpt_path = Path(args.resume_from)
        if not ckpt_path.is_absolute():
            ckpt_path = REPO_ROOT / ckpt_path
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        from peft.utils import set_peft_model_state_dict
        set_peft_model_state_dict(pipe.transformer, ckpt["peft"], adapter_name=adapter_name)
        extra = ckpt.get("extra_state", {})
        if "history_invisible_token" in extra:
            token = opt.ensure_history_invisible_token(pipe.transformer)
            token.data.copy_(extra["history_invisible_token"].to(token.device))
        # infer start_step from filename, e.g. lora_step2500.pt -> 2500
        import re
        m = re.search(r"step(\d+)", ckpt_path.stem)
        start_step = int(m.group(1)) if m else 0
        if is_main:
            print(json.dumps({"event": "resume", "checkpoint": str(ckpt_path), "start_step": start_step}), flush=True)

    # Resume exo-ref params if a sibling checkpoint exists.
    if args.resume_from and bool(getattr(exact_args, "exo_ref", False)):
        _exo_ckpt = Path(args.resume_from)
        if not _exo_ckpt.is_absolute():
            _exo_ckpt = REPO_ROOT / _exo_ckpt
        _exo_sib = _exo_ckpt.with_name(_exo_ckpt.name.replace("lora_", "exo_ref_"))
        if _exo_sib.exists():
            _esd = torch.load(str(_exo_sib), map_location="cpu", weights_only=False)
            missing, unexpected = pipe.transformer.load_state_dict(_esd, strict=False)
            if is_main:
                print(json.dumps({"event": "exo_ref_resumed", "checkpoint": str(_exo_sib),
                                  "loaded": int(len(_esd))}), flush=True)

    trainable_params = list(lora_params) + list(exo_ref_params)
    if bool(getattr(args, "exo_ref_no_wd", False)) and len(exo_ref_params) > 0:
        # Put exo_ref params (incl. scale gate) in a no-weight-decay group so the
        # gate is not actively pulled toward 0 (see exoref-scale-zero finding).
        optimizer = torch.optim.AdamW([
            {"params": list(lora_params), "weight_decay": 0.01},
            {"params": list(exo_ref_params), "weight_decay": 0.0},
        ], lr=args.lr)
        if is_main:
            print(json.dumps({"event": "exo_ref_no_weight_decay",
                              "exo_ref_params": int(len(exo_ref_params))}), flush=True)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    losses = []
    start_time = time.perf_counter()

    # Build per-row sampling weights from cam_rank if present
    _sampling_weights = None
    if "cam_rank" in df.columns and args.cam_rank_weight != 1.0:
        import numpy as _np
        ranks = df["cam_rank"].fillna(0).astype(int).to_numpy()
        _sampling_weights = args.cam_rank_weight ** (-ranks.astype(float))
        if is_main:
            import collections
            rank_counts = collections.Counter(ranks.tolist())
            print(json.dumps({
                "event": "cam_rank_weights",
                "cam_rank_weight": args.cam_rank_weight,
                "rank_distribution": {str(k): v for k, v in sorted(rank_counts.items())},
                "example_weights": {str(k): round(args.cam_rank_weight ** -k, 4) for k in sorted(rank_counts)},
            }), flush=True)

    index_iter = next_index_generator(len(items), args.max_steps, args.shuffle, args.seed + rank,
                                      weights=_sampling_weights)
    # Fast-forward the index iterator to match start_step
    for _ in range(start_step):
        next(index_iter)
    pbar = tqdm(range(start_step, args.max_steps), desc=f"exo→ego lora [rank {rank}]") if is_main else range(start_step, args.max_steps)

    # Prefetch: background thread runs sample_case() (CPU: NPZ load → PIL images) while
    # the main thread does VAE encoding + training on the GPU.  Queue depth of 2 keeps
    # the GPU busy without wasting memory on many pre-loaded cases.
    import queue as _queue, threading as _threading

    _prefetch_q = _queue.Queue(maxsize=2)

    def _prefetch_worker():
        cache = exact_args.online_warp_cache
        rows = items.rows
        for _step in range(start_step, args.max_steps):
            _idx = next(index_iter)
            _row_index = int(rows[_idx].get("online_row_index", _idx))
            try:
                _case = cache.sample_case(_row_index, _step)
                _prefetch_q.put(("ok", _idx, _case))
            except Exception as _e:
                _prefetch_q.put(("err", _idx, _e))

    _prefetch_thread = _threading.Thread(target=_prefetch_worker, daemon=True)
    _prefetch_thread.start()

    for step in pbar:
        _status, item_idx, _payload = _prefetch_q.get()
        if _status == "err":
            raise _payload
        item = items.get(item_idx, preloaded_case=_payload)
        current_lr = current_train_lr(step, args.max_steps, args, exact_args)

        opt.set_optimizer_lr(optimizer, current_lr)
        optimizer.zero_grad(set_to_none=True)

        loss, stats, _ = opt.flow_matching_loss(
            pipe,
            item["prompt_embeds"],
            item["target_latents"],
            item["histories"],
            exact_args,
            device,
        )
        loss.backward()

        if dist.is_initialized():
            for param in trainable_params:
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)

        grad_norm = None
        if float(args.max_grad_norm) > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(args.max_grad_norm))
        optimizer.step()
        pipe.transformer.set_adapter(adapter_name)

        loss_val = loss.detach()
        dist_all_reduce_mean(loss_val)

        if is_main:
            record = {
                "step": int(step),
                "seq": item.get("seq", ""),
                "loss": float(loss_val.cpu()),
                "lr": current_lr,
                "lora_rank": int(args.lora_rank),
                "grad_norm": scalar(grad_norm) if grad_norm is not None else None,
                "elapsed_s": time.perf_counter() - start_time,
                "world_size": world_size,
            }
            for key, value in stats.items():
                record[key] = scalar(value)
            losses.append(record)
            tensorboard_log_record(tb_writer, record, step)

            do_log = args.log_every > 0 and ((step + 1) % args.log_every == 0 or step == 0)
            do_save = args.save_every > 0 and (step + 1) % args.save_every == 0
            if do_log:
                print(json.dumps(record), flush=True)
                write_json(loss_path, losses)
            if do_save:
                save_lora(pipe, out_dir, adapter_name, f"lora_step{step + 1:04d}.pt")
                if bool(getattr(exact_args, "exo_ref", False)):
                    from warp_as_history_rfm.exo_ref import exo_ref_state_dict
                    torch.save(exo_ref_state_dict(pipe.transformer),
                               out_dir / f"exo_ref_step{step + 1:04d}.pt")

        del loss, stats, item
        if grad_norm is not None:
            del grad_norm
        release_cuda_cache()

    if is_main:
        save_lora(pipe, out_dir, adapter_name, "lora_final.pt")
        if bool(getattr(exact_args, "exo_ref", False)):
            from warp_as_history_rfm.exo_ref import exo_ref_state_dict
            torch.save(exo_ref_state_dict(pipe.transformer), out_dir / "exo_ref_final.pt")
        write_json(loss_path, losses)
        if tb_writer is not None:
            tb_writer.flush()
            tb_writer.close()
        print(json.dumps({
            "event": "train_done",
            "output_dir": str(out_dir),
            "steps": int(args.max_steps),
            "time_total_s": time.perf_counter() - start_time,
        }), flush=True)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
