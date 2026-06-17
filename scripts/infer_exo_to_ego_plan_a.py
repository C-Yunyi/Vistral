#!/usr/bin/env python3
"""
Plan A: Exo→Ego inference where raw exo frames are VAE-encoded and injected
into the latents_history_long slot (rather than only using the cross-view warp).

Usage:
    python scripts/infer_exo_to_ego_plan_a.py \
        --exo_video  /path/to/take/.../cam01.mp4 \
        --ego_video  /path/to/take/.../aria01_214-1.mp4 \
        --traj_dir   /path/to/take/trajectory \
        --cam_uid    cam01 \
        --lora_path  runs/exo_to_ego_lora_plan_a/lora_step5000.pt \
        --output     runs/infer_plan_a/out.mp4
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
    parser.add_argument("--lora_path", default="runs/exo_to_ego_lora_plan_a/lora_final.pt")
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


def _encode_exo_latents(pipe, exo_frames: list[Image.Image], H: int, W: int, device: torch.device) -> torch.Tensor:
    """VAE-encode raw exo PIL frames → normalized latents (1, C, T, H_lat, W_lat)."""
    latents_mean = torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1)
    latents_std  = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1)
    latents_mean = latents_mean.to(device, pipe.vae.dtype)
    latents_std  = latents_std.to(device, pipe.vae.dtype)

    video = pipe.video_processor.preprocess_video(exo_frames, height=H, width=W)
    video = video.to(device=device, dtype=pipe.vae.dtype)
    with torch.no_grad():
        dist = pipe.vae.encode(video).latent_dist
        latents = dist.mode() if hasattr(dist, "mode") else dist.mean
        latents = (latents - latents_mean) * latents_std
    return latents.float()


def main():
    args = parse_args()
    device = torch.device(args.device)
    H, W = args.height, args.width
    N = args.num_frames
    num_chunks = max(1, args.num_chunks)

    output = args.output or (REPO_ROOT / "runs" / "infer_plan_a_out.mp4")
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

    exo_calib    = load_exo_calib(args.traj_dir, cam_uid=args.cam_uid, target_size=H)
    ego_calib    = load_ego_calib(args.traj_dir, target_size=H)
    T_world_exo  = exo_calib.T_world_cam

    from warp_as_history_rfm import WarpAsHistoryPipeline
    from warp_as_history_rfm.defaults import LORA_DISABLED_VALUES

    model_path = resolve_path(args.model_path)
    _raw_lora = args.lora_path.strip()
    lora_path = _raw_lora if _raw_lora.lower() in LORA_DISABLED_VALUES else resolve_path(_raw_lora)
    print(json.dumps({"event": "load_pipeline", "model": model_path, "lora": lora_path}), flush=True)
    pipe = WarpAsHistoryPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device)

    # Plan A: encode first chunk exo frames as initial history_long conditioning
    exo_chunk_0 = all_exo_frames[:N]
    print(json.dumps({"event": "plan_a_encode_exo", "num_frames": len(exo_chunk_0)}), flush=True)
    initial_history_long_latents = _encode_exo_latents(pipe, exo_chunk_0, H, W, device)
    print(json.dumps({"event": "plan_a_encode_done",
                      "latent_shape": list(initial_history_long_latents.shape)}), flush=True)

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
            # Plan A: inject exo latents into history_long for first chunk
            initial_history_long_latents=initial_history_long_latents if chunk_idx == 0 else None,
        )

        gen_frames_chunk = [to_uint8(f) for f in unwrap(result)]
        cond_image = Image.fromarray(gen_frames_chunk[-1])

        all_gen_frames.extend(gen_frames_chunk)
        all_warp_frames.extend([to_uint8(f) for f in warp_np])
        all_gt_frames.extend(frames_to_video_array(ego_chunk))

        print(json.dumps({"event": "chunk_done", "chunk": chunk_idx,
                          "total_gen_frames": len(all_gen_frames)}), flush=True)

    stem = output.stem
    write_video(output, all_gen_frames, fps=args.fps)
    write_video(output.with_name(f"{stem}_warp.mp4"), all_warp_frames, fps=args.fps)
    write_video(output.with_name(f"{stem}_gt.mp4"),   all_gt_frames,   fps=args.fps)

    print(json.dumps({
        "event": "infer_done",
        "plan": "A",
        "generated": str(output),
        "warp_conditioning": str(output.with_name(f"{stem}_warp.mp4")),
        "ground_truth": str(output.with_name(f"{stem}_gt.mp4")),
        "frames": len(all_gen_frames),
        "chunks": num_chunks,
        "duration_sec": round(len(all_gen_frames) / args.fps, 1),
    }), flush=True)


if __name__ == "__main__":
    main()
