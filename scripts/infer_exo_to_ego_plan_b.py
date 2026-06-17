#!/usr/bin/env python3
"""
Plan B: Exo→Ego inference where exo frames are channel-concatenated with warp
frames (6-channel input) and fed through a patched 6-channel VAE encoder.

Usage:
    python scripts/infer_exo_to_ego_plan_b.py \
        --exo_video  /path/to/take/.../cam01.mp4 \
        --ego_video  /path/to/take/.../aria01_214-1.mp4 \
        --traj_dir   /path/to/take/trajectory \
        --cam_uid    cam01 \
        --lora_path  runs/exo_to_ego_lora_plan_b/lora_step5000.pt \
        --output     runs/infer_plan_b/out.mp4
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
from warp_as_history_rfm.cross_view_warp import load_exo_calib, load_ego_calib, get_ego_world_pose


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exo_video", required=True, type=Path)
    parser.add_argument("--ego_video", required=True, type=Path,
                        help="Aria ego video — first frame as conditioning; rest as GT reference.")
    parser.add_argument("--traj_dir", required=True, type=Path)
    parser.add_argument("--cam_uid", default="cam01")
    parser.add_argument("--lora_path", default="runs/exo_to_ego_lora_plan_b/lora_final.pt")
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
    parser.add_argument("--init_from_warp", action="store_true",
                        help="Use warp frame 0 instead of GT ego frame 0 as conditioning.")
    parser.add_argument("--init_from_noise", action="store_true",
                        help="Use a random noise frame instead of GT ego frame 0 as conditioning.")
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


class _ConvInDispatch(torch.nn.Module):
    """Routes 3ch or 6ch input to the appropriate conv_in (Plan B inference)."""
    def __init__(self, conv_3ch, conv_6ch):
        super().__init__()
        self.conv_3ch = conv_3ch
        self.conv_6ch = conv_6ch

    def forward(self, x, cache_x=None):
        conv = self.conv_3ch if x.shape[1] <= 3 else self.conv_6ch
        return conv(x, cache_x)


def _patch_vae_encoder_6ch(pipe, device):
    """Patch VAE encoder to dispatch 3ch/6ch via _ConvInDispatch (Plan B)."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    enc = pipe.vae.encoder
    old_conv = enc.conv_in   # WanCausalConv3d(3, dims[0], 3, padding=1)

    old_weight = old_conv.weight
    old_bias   = old_conv.bias
    in_ch  = old_weight.shape[1]
    out_ch = old_weight.shape[0]

    new_conv = WanCausalConv3d(in_ch * 2, out_ch,
                               kernel_size=3, padding=1).to(device=device, dtype=old_weight.dtype)
    with torch.no_grad():
        new_conv.weight[:, :in_ch] = old_weight.clone()
        new_conv.weight[:, in_ch:] = old_weight.clone() * 0.5
        if old_bias is not None:
            new_conv.bias.copy_(old_bias)

    enc.conv_in = _ConvInDispatch(old_conv, new_conv).to(device=device)

    print(json.dumps({
        "event": "vae_encoder_patched_6ch",
        "old_in_channels": in_ch,
        "new_in_channels": in_ch * 2,
        "out_channels": out_ch,
    }), flush=True)


def main():
    args = parse_args()
    device = torch.device(args.device)
    H, W = args.height, args.width
    N = args.num_frames
    num_chunks = max(1, args.num_chunks)

    output = args.output or (REPO_ROOT / "runs" / "infer_plan_b_out.mp4")
    output = Path(output).expanduser()
    if not output.is_absolute():
        output = REPO_ROOT / output

    total_frames_needed = N * num_chunks + args.frame_start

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

    all_ego_frames = load_online_video_frames(
        str(args.ego_video), height=H, width=W,
        frame_stride=1, max_video_frames=total_frames_needed,
    )
    all_ego_frames = all_ego_frames[args.frame_start:]

    exo_calib   = load_exo_calib(args.traj_dir, cam_uid=args.cam_uid, target_size=H)
    ego_calib   = load_ego_calib(args.traj_dir, target_size=H)
    T_world_exo = exo_calib.T_world_cam

    from warp_as_history_rfm import WarpAsHistoryPipeline
    from warp_as_history_rfm.defaults import LORA_DISABLED_VALUES

    model_path = resolve_path(args.model_path)
    _raw_lora = args.lora_path.strip()
    lora_path = _raw_lora if _raw_lora.lower() in LORA_DISABLED_VALUES else resolve_path(_raw_lora)
    print(json.dumps({"event": "load_pipeline", "model": model_path, "lora": lora_path}), flush=True)
    pipe = WarpAsHistoryPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device)

    # Plan B: patch VAE encoder to accept 6-channel (warp + exo) input
    _patch_vae_encoder_6ch(pipe, device)

    prompt = "camctl23x. A person cooking in a kitchen, first-person egocentric view"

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

    all_gen_frames:  list[np.ndarray] = []
    all_warp_frames: list[np.ndarray] = []
    all_gt_frames:   list[np.ndarray] = []

    cond_image = None

    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * N
        chunk_abs   = args.frame_start + chunk_start

        print(json.dumps({"event": "chunk_start", "chunk": chunk_idx,
                          "frame_range": [chunk_abs, chunk_abs + N - 1]}), flush=True)

        exo_chunk = all_exo_frames[chunk_start: chunk_start + N]
        ego_chunk = all_ego_frames[chunk_start: chunk_start + N]

        print(json.dumps({"event": "pi3x_depth_start", "chunk": chunk_idx,
                          "num_frames": len(exo_chunk)}), flush=True)
        depth_maps, pi3x_Ks, pi3x_hw = _run_pi3x_chunk(exo_chunk, args, device)
        print(json.dumps({"event": "pi3x_depth_done", "chunk": chunk_idx}), flush=True)

        warp_frames: list[Image.Image] = []
        mask_frames: list[Image.Image] = []
        for i in range(N):
            T_world_ego = get_ego_world_pose(ego_calib, chunk_abs + i)
            warped, mask = _cross_view_warp_single(
                exo_frame_pil=exo_chunk[i],
                depth_map=depth_maps[i],
                pi3x_K=pi3x_Ks[i],
                pi3x_h=pi3x_hw[i][0],
                pi3x_w=pi3x_hw[i][1],
                T_world_exo=T_world_exo,
                T_world_ego=T_world_ego,
                ego_intr=ego_calib.intrinsics,
                target_h=H,
                target_w=W,
            )
            warp_frames.append(warped)
            mask_frames.append(mask)
        print(json.dumps({"event": "cross_view_warp_done", "chunk": chunk_idx}), flush=True)

        # Plan B: build 6-ch (warp || exo) numpy arrays for each frame
        warp_6ch = []
        for wf, ef in zip(warp_frames, exo_chunk):
            warp_np = np.array(wf.convert("RGB"), dtype=np.uint8)
            exo_np  = np.array(ef.convert("RGB"), dtype=np.uint8)
            combined = np.concatenate([warp_np, exo_np], axis=-1)  # (H, W, 6)
            warp_6ch.append(combined)

        mask_np = [np.array(f.convert("RGB"), dtype=np.uint8) for f in mask_frames]

        if cond_image is not None:
            first_frame = cond_image
        elif args.init_from_warp:
            first_frame = warp_frames[0]
        elif args.init_from_noise:
            noise_np = np.random.RandomState(args.seed).randint(0, 256, (H, W, 3), dtype=np.uint8)
            first_frame = Image.fromarray(noise_np)
        else:
            first_frame = ego_chunk[0]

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
            warp_video=warp_6ch,       # 6-ch numpy list → patched VAE encoder
            warp_visibility_mask=mask_np,
            add_noise_to_warp_latents=False,
        )

        gen_frames_chunk = [to_uint8(f) for f in unwrap(result)]
        cond_image = Image.fromarray(gen_frames_chunk[-1])

        # Save warp overlay for visual inspection (first 3 channels = warp)
        warp_only = [w[:, :, :3] for w in warp_6ch]
        all_gen_frames.extend(gen_frames_chunk)
        all_warp_frames.extend(warp_only)
        all_gt_frames.extend(frames_to_video_array(ego_chunk))

        print(json.dumps({"event": "chunk_done", "chunk": chunk_idx,
                          "total_gen_frames": len(all_gen_frames)}), flush=True)

    stem = output.stem
    write_video(output, all_gen_frames, fps=args.fps)
    write_video(output.with_name(f"{stem}_warp.mp4"), all_warp_frames, fps=args.fps)
    write_video(output.with_name(f"{stem}_gt.mp4"),   all_gt_frames,   fps=args.fps)

    print(json.dumps({
        "event": "infer_done",
        "plan": "B",
        "generated": str(output),
        "warp_conditioning": str(output.with_name(f"{stem}_warp.mp4")),
        "ground_truth": str(output.with_name(f"{stem}_gt.mp4")),
        "frames": len(all_gen_frames),
        "chunks": num_chunks,
        "duration_sec": round(len(all_gen_frames) / args.fps, 1),
    }), flush=True)


if __name__ == "__main__":
    main()
