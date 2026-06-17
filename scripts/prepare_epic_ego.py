#!/usr/bin/env python3
"""
Prepare EPIC-Kitchens clips for Warp-as-History training/inference.

Usage:
  # Default: one row per video (random sampling during training)
  python scripts/prepare_epic_ego.py \
    --epic_dir data/epic_kitchens/EPIC-KITCHENS \
    --output_csv data/training/epic_ego_train.csv \
    --mode train

  # Sliding window: enumerate non-overlapping clips of 150 frames
  python scripts/prepare_epic_ego.py \
    --epic_dir data/epic_kitchens/EPIC-KITCHENS \
    --output_csv data/training/epic_ego_train_windows.csv \
    --mode train \
    --window_size 150

  # Sliding window with custom stride (overlapping clips)
  python scripts/prepare_epic_ego.py \
    --epic_dir data/epic_kitchens/EPIC-KITCHENS \
    --output_csv data/training/epic_ego_train_windows.csv \
    --mode train \
    --window_size 150 \
    --window_stride 75

  # Inference CSV (first frame per video)
  python scripts/prepare_epic_ego.py \
    --epic_dir data/epic_kitchens/EPIC-KITCHENS \
    --output_csv data/demo/epic_ego_infer.csv \
    --mode infer
"""
from __future__ import annotations

import argparse
import csv
import io
import urllib.request
from pathlib import Path


EPIC100_TRAIN_CSV = "https://raw.githubusercontent.com/epic-kitchens/epic-kitchens-100-annotations/master/EPIC_100_train.csv"
EGO_PROMPT_PREFIX = "camctl23x. First-person egocentric view, "


def fetch_epic_annotations(video_ids: list[str]) -> dict[str, str]:
    """Download EPIC-100 annotations and build video_id -> prompt mapping."""
    print("Fetching EPIC-100 annotations...")
    with urllib.request.urlopen(EPIC100_TRAIN_CSV) as resp:
        content = resp.read().decode("utf-8")

    reader = csv.DictReader(io.StringIO(content))
    video_narrations: dict[str, list[str]] = {}
    for row in reader:
        vid = row["video_id"]
        if vid in video_ids:
            video_narrations.setdefault(vid, []).append(row["narration"])

    prompts = {}
    for vid, narrations in video_narrations.items():
        summary = ", ".join(narrations[:5])
        prompts[vid] = f"{EGO_PROMPT_PREFIX}{summary}, kitchen scene with camera movement."
    return prompts


def find_videos(epic_dir: Path) -> list[Path]:
    videos = []
    for mp4 in sorted(epic_dir.rglob("*.MP4")) + sorted(epic_dir.rglob("*.mp4")):
        videos.append(mp4)
    return videos


def get_video_frame_count(video_path: Path) -> int:
    """Get total frame count via cv2 (fast seek, no decode)."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return count
    except ImportError:
        pass
    # Fallback: count with imageio (slower, decodes every frame)
    import imageio.v2 as imageio
    reader = imageio.get_reader(str(video_path))
    try:
        try:
            return int(reader.count_frames())
        except Exception:
            return sum(1 for _ in reader)
    finally:
        reader.close()


def prepare_train_csv(
    videos: list[Path],
    prompts: dict[str, str],
    output_csv: Path,
    window_size: int = 0,
    window_stride: int = 0,
):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    use_windows = window_size > 0
    stride = window_stride if window_stride > 0 else window_size
    rows = []

    for video_path in videos:
        video_id = video_path.stem
        prompt = prompts.get(video_id, f"{EGO_PROMPT_PREFIX}kitchen scene with camera movement.")

        if use_windows:
            total = get_video_frame_count(video_path)
            clips = []
            start = 0
            while start + window_size <= total:
                clips.append((start, start + window_size))
                start += stride
            for s, e in clips:
                rows.append({
                    "video_path": str(video_path),
                    "prompts": prompt,
                    "start_frame": s,
                    "end_frame": e,
                })
            print(f"  {video_path.name}: {total} frames → {len(clips)} clips (window={window_size}, stride={stride})")
        else:
            rows.append({"video_path": str(video_path), "prompts": prompt})
            print(f"  {video_path}")

    fieldnames = ["video_path", "prompts", "start_frame", "end_frame"] if use_windows else ["video_path", "prompts"]
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {output_csv}")


def prepare_infer_csv(videos: list[Path], prompts: dict[str, str], output_csv: Path, frame_dir: Path):
    """Extract first frame from each video and write inference CSV."""
    try:
        import cv2
    except ImportError:
        raise ImportError("pip install opencv-python")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for video_path in videos:
        video_id = video_path.stem
        cap = cv2.VideoCapture(str(video_path))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            print(f"  Warning: could not read {video_path}")
            continue

        frame_path = frame_dir / f"{video_id}_first_frame.jpg"
        cv2.imwrite(str(frame_path), frame)

        prompt = prompts.get(video_id, f"{EGO_PROMPT_PREFIX}kitchen scene with camera movement.")
        rows.append({
            "first_frame_path": str(frame_path),
            "prompt": prompt,
            "camera_poses_path": "",
            "warp_video_path": "",
            "warp_visibility_mask_path": "",
        })
        print(f"  Extracted first frame: {frame_path}")

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["first_frame_path", "prompt", "camera_poses_path", "warp_video_path", "warp_visibility_mask_path"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_csv}")
    print("\nNote: camera_poses_path is empty — provide a .npz pose file for inference.")
    print("You can reuse data/demo/angel/camera_poses.npz as a placeholder ego trajectory.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epic_dir", default="data/epic_kitchens")
    parser.add_argument("--output_csv", default="data/training/epic_ego_train.csv")
    parser.add_argument("--frame_dir", default="data/epic_kitchens/first_frames")
    parser.add_argument("--mode", choices=["train", "infer"], default="train")
    parser.add_argument(
        "--window_size", type=int, default=0,
        help=(
            "Sliding window clip length in frames. 0 = disabled (one row per video, default). "
            "Recommended minimum: num_frames + max_history_frames + 1 (e.g. 60 for defaults). "
            "Good values: 150-300 frames (~3-6s at 50fps)."
        ),
    )
    parser.add_argument(
        "--window_stride", type=int, default=0,
        help=(
            "Sliding window stride in frames. 0 = same as --window_size (non-overlapping clips, default). "
            "Set to half of window_size for 50%% overlap."
        ),
    )
    args = parser.parse_args()

    epic_dir = Path(args.epic_dir)
    videos = find_videos(epic_dir)
    if not videos:
        print(f"No .mp4 / .MP4 files found under {epic_dir}")
        return

    print(f"Found {len(videos)} videos:")
    for v in videos:
        print(f"  {v}")

    video_ids = [v.stem for v in videos]
    prompts = fetch_epic_annotations(video_ids)

    if args.mode == "train":
        prepare_train_csv(
            videos, prompts, Path(args.output_csv),
            window_size=args.window_size,
            window_stride=args.window_stride,
        )
    else:
        prepare_infer_csv(videos, prompts, Path(args.output_csv), Path(args.frame_dir))


if __name__ == "__main__":
    main()
