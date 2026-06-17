#!/usr/bin/env python3
"""
Scan downloaded Ego-Exo4D Cooking takes and build a training CSV.

Usage:
    python scripts/build_cooking_csv.py \
        --takes_dir /path/to/data/ego_exo4d/takes \
        --output data/training/cooking_exo_ego_train.csv \
        [--all_exo_cams]

Output columns:
    take_name, ego_video, exo_video, traj_dir, cam_uid, prompt
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys


def _calibrated_cam_uids(traj_dir: pathlib.Path) -> set[str]:
    """Return the set of cam_uids present in gopro_calibs.csv."""
    calib_path = traj_dir / "gopro_calibs.csv"
    try:
        with open(calib_path, newline="") as f:
            reader = csv.DictReader(f)
            return {row["cam_uid"] for row in reader}
    except Exception:
        return set()

EGO_VIDEO_SUFFIX = "_214-1.mp4"  # matches aria01_214-1.mp4, aria02_214-1.mp4, etc.
EXO_CAMERAS = ["cam01", "cam02", "cam03", "cam04",
               "gp01", "gp02", "gp03", "gp04", "gp05", "gp06"]
DOWNSCALED_SUBDIR = "frame_aligned_videos/downscaled"
TRAJ_REQUIRED = ["closed_loop_trajectory.csv", "gopro_calibs.csv", "online_calibration.jsonl"]
DEFAULT_PROMPT = "A person cooking in a kitchen, first-person egocentric view"

SCENARIO_PROMPTS = {
    "Cooking":       "A person cooking in a kitchen, first-person egocentric view",
    "Basketball":    "A person playing basketball, first-person egocentric view",
    "Bike Repair":   "A person repairing a bicycle, first-person egocentric view",
    "Dance":         "A person dancing, first-person egocentric view",
    "Health":        "A person performing a health procedure, first-person egocentric view",
    "Music":         "A person playing a musical instrument, first-person egocentric view",
    "Rock Climbing": "A person rock climbing, first-person egocentric view",
    "Soccer":        "A person playing soccer, first-person egocentric view",
}


def find_video_dir(take_path: pathlib.Path) -> pathlib.Path | None:
    """Return the resolution subdirectory (e.g., takes/<name>/frame_aligned_videos/downscaled/448/)."""
    ds = take_path / DOWNSCALED_SUBDIR
    if not ds.exists():
        return None
    subdirs = sorted([d for d in ds.iterdir() if d.is_dir()])
    return subdirs[0] if subdirs else None


def check_trajectory(traj_dir: pathlib.Path) -> bool:
    return all((traj_dir / f).exists() for f in TRAJ_REQUIRED)


def _load_best_exo_map(takes_json: pathlib.Path) -> dict[str, str]:
    """Return {take_name: best_exo_cam_uid} from takes.json."""
    if not takes_json.exists():
        return {}
    with open(takes_json) as f:
        takes = json.load(f)
    return {t["take_name"]: t.get("best_exo", "") for t in takes if "take_name" in t}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--takes_dir",
        default="/mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes",
        help="Root directory of downloaded Ego-Exo4D takes",
    )
    parser.add_argument(
        "--takes_json",
        default="/mnt/vita/scratch/vita-students/users/yunyi/data/ego_exo4d/takes.json",
        help="Path to takes.json (for best_exo lookup)",
    )
    parser.add_argument(
        "--output",
        default="data/training/cooking_exo_ego_train.csv",
        help="Output CSV path (relative to repo root or absolute)",
    )
    parser.add_argument(
        "--all_exo_cams",
        action="store_true",
        help="Include all available exo cameras per take (default: best_exo only)",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--names_file",
        default=None,
        help="Optional text file with one take_name per line; only these takes are included",
    )
    args = parser.parse_args()

    allowed_names = None
    if args.names_file:
        with open(args.names_file) as f:
            allowed_names = {line.strip() for line in f if line.strip()}
        print(f"Filtering to {len(allowed_names)} take names from {args.names_file}")

    best_exo_map = _load_best_exo_map(pathlib.Path(args.takes_json))

    # Build take_name -> parent_task_name map for per-scenario prompts
    take_scenario_map: dict[str, str] = {}
    if pathlib.Path(args.takes_json).exists():
        with open(args.takes_json) as f:
            _takes = json.load(f)
        take_scenario_map = {t["take_name"]: t.get("parent_task_name", "") for t in _takes}

    takes_dir = pathlib.Path(args.takes_dir)
    if not takes_dir.exists():
        print(f"ERROR: takes_dir does not exist: {takes_dir}", file=sys.stderr)
        sys.exit(1)

    output_path = pathlib.Path(args.output)
    if not output_path.is_absolute():
        # Resolve relative to repo root (two levels up from this script)
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        output_path = repo_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    skipped: list[tuple[str, str]] = []

    for take_path in sorted(takes_dir.iterdir()):
        if not take_path.is_dir():
            continue
        if allowed_names is not None and take_path.name not in allowed_names:
            continue
        name = take_path.name

        video_dir = find_video_dir(take_path)
        if video_dir is None:
            skipped.append((name, "no downscaled video dir"))
            continue

        ego_candidates = sorted(video_dir.glob(f"*{EGO_VIDEO_SUFFIX}"))
        if not ego_candidates:
            skipped.append((name, f"missing aria*{EGO_VIDEO_SUFFIX}"))
            continue
        ego_video = ego_candidates[0]  # take first match (aria01 > aria02 > ...)

        traj_dir = take_path / "trajectory"
        if not check_trajectory(traj_dir):
            missing = [f for f in TRAJ_REQUIRED if not (traj_dir / f).exists()]
            skipped.append((name, f"missing trajectory files: {missing}"))
            continue

        calibrated = _calibrated_cam_uids(traj_dir)
        exo_cams = [
            c for c in EXO_CAMERAS
            if (video_dir / f"{c}.mp4").exists() and c in calibrated
        ]
        if not exo_cams:
            skipped.append((name, "no exo camera with both video and calibration"))
            continue

        best = best_exo_map.get(name, "")
        if args.all_exo_cams:
            # best_exo first (rank 0), then remaining cameras in order
            if best and best in exo_cams:
                cam_list = [best] + [c for c in exo_cams if c != best]
            else:
                cam_list = exo_cams
        else:
            # Prefer best_exo from takes.json; fall back to first available
            if best and best in exo_cams:
                cam_list = [best]
            else:
                cam_list = exo_cams[:1]
        scenario = take_scenario_map.get(name, "")
        prompt = SCENARIO_PROMPTS.get(scenario, args.prompt)
        for rank, cam in enumerate(cam_list):
            rows.append({
                "take_name": name,
                "ego_video": str(ego_video),
                "exo_video": str(video_dir / f"{cam}.mp4"),
                "traj_dir": str(traj_dir),
                "cam_uid": cam,
                "cam_rank": rank,   # 0=best_exo, 1=second, 2=third, ...
                "prompt": prompt,
            })

    fieldnames = ["take_name", "ego_video", "exo_video", "traj_dir", "cam_uid", "cam_rank", "prompt"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows → {output_path}")
    print(f"Takes included: {len(set(r['take_name'] for r in rows))}")
    print(f"Takes skipped:  {len(skipped)}")
    for name, reason in skipped:
        print(f"  SKIP {name}: {reason}")


if __name__ == "__main__":
    main()
