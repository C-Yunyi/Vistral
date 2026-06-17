#!/usr/bin/env python3
"""
Generate ego-centric camera poses for Warp-as-History inference.

Simulates a person walking forward with natural head motion:
- Forward translation along z-axis
- Slight head bob (y-axis oscillation)
- Optional gentle yaw (left/right turn)

Output: camera_poses.npz with key 'camera_poses', shape [T, 4, 4], OpenCV c2w.
"""

import argparse
import numpy as np


def rot_y(angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([
        [ c, 0, s],
        [ 0, 1, 0],
        [-s, 0, c],
    ], dtype=np.float64)


def rot_x(angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([
        [1,  0,  0],
        [0,  c, -s],
        [0,  s,  c],
    ], dtype=np.float64)


def generate_ego_poses(
    num_frames: int = 429,
    forward_distance: float = 10.0,    # total z translation
    head_bob_amplitude: float = 0.03,  # y oscillation (natural head bob)
    head_bob_freq: float = 2.0,        # oscillation cycles over the walk
    yaw_total_deg: float = 0.0,        # total horizontal turn (degrees)
    pitch_total_deg: float = 0.0,      # total vertical tilt (degrees)
) -> np.ndarray:
    """
    Returns poses of shape [num_frames, 4, 4], first pose = identity.
    Coordinate convention: OpenCV (x right, y down, z forward).
    """
    poses = np.zeros((num_frames, 4, 4), dtype=np.float64)
    ts = np.linspace(0.0, 1.0, num_frames)

    yaw_total = np.deg2rad(yaw_total_deg)
    pitch_total = np.deg2rad(pitch_total_deg)

    for i, t in enumerate(ts):
        # Translation
        z = forward_distance * t
        y = head_bob_amplitude * np.sin(2 * np.pi * head_bob_freq * t)
        tx = np.array([0.0, y, z])

        # Rotation: gradual yaw + pitch
        R = rot_y(yaw_total * t) @ rot_x(pitch_total * t)

        poses[i, :3, :3] = R
        poses[i, :3,  3] = tx
        poses[i,  3,  3] = 1.0

    # First frame must be identity
    poses[0] = np.eye(4)
    return poses


def main():
    parser = argparse.ArgumentParser(description="Generate ego-centric camera poses for WaH.")
    parser.add_argument("--output", default="data/demo/ego_test/camera_poses.npz")
    parser.add_argument("--num_frames", type=int, default=429)
    parser.add_argument("--forward_distance", type=float, default=10.0,
                        help="Total forward (z) translation distance")
    parser.add_argument("--head_bob_amplitude", type=float, default=0.03,
                        help="Head bob amplitude in world units")
    parser.add_argument("--head_bob_freq", type=float, default=2.0,
                        help="Head bob cycles over the entire walk")
    parser.add_argument("--yaw_deg", type=float, default=0.0,
                        help="Total yaw (horizontal turn) in degrees")
    parser.add_argument("--pitch_deg", type=float, default=0.0,
                        help="Total pitch (vertical tilt) in degrees")
    args = parser.parse_args()

    poses = generate_ego_poses(
        num_frames=args.num_frames,
        forward_distance=args.forward_distance,
        head_bob_amplitude=args.head_bob_amplitude,
        head_bob_freq=args.head_bob_freq,
        yaw_total_deg=args.yaw_deg,
        pitch_total_deg=args.pitch_deg,
    )

    np.savez(args.output, camera_poses=poses)
    print(f"Saved {poses.shape} poses to {args.output}")
    print(f"First pose:\n{poses[0]}")
    print(f"Last pose:\n{poses[-1]}")


if __name__ == "__main__":
    main()
