#!/usr/bin/env python3
"""Generate a video from a first-frame image + text trajectory, no UI needed.

Trajectory format (--trajectory argument or stdin):
  Each line: <directions> <num_chunks>
  directions: comma-separated control names, or 'none'
  Valid controls: forward backward strafe_left strafe_right rise descend
                  yaw_left yaw_right pitch_up pitch_down roll_left roll_right
  Example:
    forward 10
    yaw_right 3
    forward,yaw_right 5
    none 2

Usage:
  python scripts/run_trajectory.py \\
      --image path/to/frame.png \\
      --prompt "A beach scene..." \\
      --trajectory "forward 10
yaw_right 3
forward 17" \\
      --output runs/my_video.mp4

Or pipe trajectory from a file:
  python scripts/run_trajectory.py --image frame.png --prompt "..." < traj.txt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL = "checkpoints/helios-distilled"
DEFAULT_WAH_LORA = "checkpoints/warp-as-history/visible_lora_state_step1000.safetensors"

VALID_CONTROLS = {
    "forward", "backward", "strafe_left", "strafe_right",
    "rise", "descend",
    "yaw_left", "yaw_right",
    "pitch_up", "pitch_down",
    "roll_left", "roll_right",
}


def parse_trajectory(text: str) -> list[tuple[set[str], int]]:
    steps = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Line {lineno}: expected '<directions> <chunks>', got: {line!r}")
        dir_part, count_part = parts[0], parts[1]
        count = int(count_part)
        if count < 1:
            raise ValueError(f"Line {lineno}: chunk count must be >= 1")
        dirs: set[str] = set()
        if dir_part != "none":
            for d in dir_part.split(","):
                d = d.strip()
                if d not in VALID_CONTROLS:
                    raise ValueError(f"Line {lineno}: unknown direction {d!r}. Valid: {sorted(VALID_CONTROLS)}")
                dirs.add(d)
        steps.append((dirs, count))
    if not steps:
        raise ValueError("Trajectory is empty")
    return steps


def _rotation_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]], dtype=np.float32)

def _rotation_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=np.float32)

def _rotation_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=np.float32)

def _camera_delta(translation: np.ndarray, yaw: float, pitch: float, roll: float) -> np.ndarray:
    delta = np.eye(4, dtype=np.float32)
    delta[:3, :3] = _rotation_z(roll) @ _rotation_y(yaw) @ _rotation_x(pitch)
    delta[:3, 3] = translation.astype(np.float32)
    return delta

def _control_delta(active: set[str], rotation_degrees: float) -> tuple[np.ndarray, float, float, float]:
    t = np.zeros(3, dtype=np.float32)
    if "strafe_left"  in active: t[0] -= 1
    if "strafe_right" in active: t[0] += 1
    if "rise"         in active: t[1] += 1
    if "descend"      in active: t[1] -= 1
    if "forward"      in active: t[2] += 1
    if "backward"     in active: t[2] -= 1
    norm = float(np.linalg.norm(t))
    if norm > 1e-6:
        t /= norm
    a = math.radians(rotation_degrees)
    yaw = pitch = roll = 0.0
    if "yaw_left"   in active: yaw   -= a
    if "yaw_right"  in active: yaw   += a
    if "pitch_up"   in active: pitch += a
    if "pitch_down" in active: pitch -= a
    if "roll_left"  in active: roll  -= a
    if "roll_right" in active: roll  += a
    return t, yaw, pitch, roll

def build_camera_chunk(
    start_pose: np.ndarray,
    active: set[str],
    rotation_degrees: float,
    window_num_frames: int,
    include_start: bool,
) -> tuple[np.ndarray, np.ndarray]:
    translation, yaw, pitch, roll = _control_delta(active, rotation_degrees)
    if include_start:
        alphas = np.linspace(0.0, 1.0, window_num_frames, dtype=np.float32)
    else:
        alphas = np.linspace(1.0 / window_num_frames, 1.0, window_num_frames, dtype=np.float32)
    poses = []
    for alpha in alphas:
        delta = _camera_delta(translation * alpha, yaw * alpha, pitch * alpha, roll * alpha)
        poses.append((start_pose @ delta).astype(np.float32))
    end_pose = (start_pose @ _camera_delta(translation, yaw, pitch, roll)).astype(np.float32)
    return np.stack(poses, axis=0), end_pose


def write_video(path: Path, frames: list[Any], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1) as writer:
        for f in frames:
            writer.append_data((np.clip(f, 0, 1) * 255).round().astype(np.uint8) if f.dtype != np.uint8 else f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate WAH video from a trajectory script.")
    p.add_argument("--image", type=Path, required=True, help="First frame image path")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--trajectory", type=str, default=None,
                   help="Trajectory string (newline-separated steps). Reads from stdin if omitted.")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--model_path", default=DEFAULT_MODEL)
    p.add_argument("--lora_path", default=DEFAULT_WAH_LORA)
    p.add_argument("--no_lora", action="store_true")
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--translation_scale", type=float, default=0.1)
    p.add_argument("--rotation_degrees", type=float, default=4.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    traj_text = args.trajectory if args.trajectory is not None else sys.stdin.read()
    steps = parse_trajectory(traj_text)
    total_chunks = sum(c for _, c in steps)
    print(f"Trajectory: {len(steps)} steps, {total_chunks} chunks total "
          f"({total_chunks * 33 / args.fps:.1f}s at {args.fps}fps)", flush=True)

    output = args.output or (REPO_ROOT / "runs" / f"{args.image.stem}_trajectory.mp4")

    import torch
    from scripts.infer_warp_as_history import (
        disable_diffusers_optional_attention,
        resolve_lora_path,
        resolve_model_path,
        torch_dtype_from_arg,
        unwrap_video_frames,
    )
    from warp_as_history import WarpAsHistoryPipeline

    disable_diffusers_optional_attention()
    device = args.device
    dtype = torch_dtype_from_arg(args.dtype, device)
    generator = torch.Generator(device=device).manual_seed(args.seed) if device.startswith("cuda") else None

    model_path = resolve_model_path(args.model_path)
    lora_path = None if args.no_lora else resolve_lora_path(args.lora_path)

    print("Loading pipeline...", flush=True)
    pipe = WarpAsHistoryPipeline.from_pretrained(model_path, torch_dtype=dtype).to(device)

    image = Image.open(args.image).convert("RGB")
    print("Initialising autoregressive state...", flush=True)
    state = pipe.init_autoregressive_state(
        prompt=args.prompt,
        image=image,
        conditioning_type="camera",
        lora_path=lora_path,
        height=args.height,
        width=args.width,
        num_frames=total_chunks * 33,
        generator=generator,
        output_type="np",
        camera_control_translation_scale=args.translation_scale,
    )
    window_num_frames = int(state["window_num_frames"])

    current_pose = np.eye(4, dtype=np.float32)
    chunk_idx = 0
    for step_idx, (active, count) in enumerate(steps, 1):
        label = ",".join(sorted(active)) or "none"
        for _ in range(count):
            chunk_idx += 1
            is_first = chunk_idx == 1
            camera_chunk, current_pose = build_camera_chunk(
                current_pose,
                active=active,
                rotation_degrees=args.rotation_degrees,
                window_num_frames=window_num_frames,
                include_start=is_first,
            )
            print(f"  chunk {chunk_idx}/{total_chunks}  step {step_idx}/{len(steps)} [{label}]", flush=True)
            _, state = pipe.generate_next_chunk(state, camera_poses=camera_chunk, output_type="latent")

    print("Finalising...", flush=True)
    result = pipe.finalize_autoregressive_state(state, output_type="np")
    frames = unwrap_video_frames(result)

    write_video(output, frames, fps=args.fps)
    print(json.dumps({"output": str(output), "frames": len(frames), "chunks": total_chunks}))


if __name__ == "__main__":
    main()
