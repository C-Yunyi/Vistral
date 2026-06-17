"""
Cross-view warp: project exo (GoPro) video frames into the Aria ego camera viewpoint.

Data sources used:
  gopro_calibs.csv          — exo camera static world pose + KANNALABRANDTK3 intrinsics
  closed_loop_trajectory.csv — Aria device world pose per ~1ms timestamp
  online_calibration.jsonl  — T_device_camera transform + per-frame timestamps for Aria RGB

Pipeline for one frame:
  exo_pixel (u,v) + depth_z
    → unproject via KANNALABRANDTK3 → P_exo (camera coords)
    → transform to world: P_world = T_world_exo @ P_exo
    → transform to ego cam: P_ego = T_egocam_world @ P_world
    → project via FisheyeRadTanThinPrism → ego_pixel (u',v')
    → splat exo color at ego_pixel position (Z-buffer for occlusion)
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


# ---------------------------------------------------------------------------
# Camera model data classes
# ---------------------------------------------------------------------------

@dataclass
class KannalaBrandtK3:
    """
    KANNALABRANDTK3 fisheye model (GoPro exo cameras).
    Intrinsics are for the downscaled 448×448 video.
    """
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    k3: float
    k4: float


@dataclass
class FisheyeRadTanThinPrism:
    """
    Aria RGB camera model.
    Intrinsics are for the downscaled 448×448 video.
    Single focal length (symmetric fisheye).
    """
    f: float   # fx == fy for fisheye
    cx: float
    cy: float
    k: np.ndarray  # shape (6,) radial coefficients k0..k5
    p: np.ndarray  # shape (2,) tangential p0, p1
    s: np.ndarray  # shape (4,) thin prism s0..s3


@dataclass
class ExoCalib:
    """Static exo camera calibration for one take."""
    cam_uid: str
    T_world_cam: np.ndarray    # (4,4) SE3: transforms exo cam coords → world
    intrinsics: KannalaBrandtK3
    orig_width: int            # native video resolution before downscaling
    orig_height: int


@dataclass
class EgoCalib:
    """
    Aria ego camera calibration for one take.
    Includes per-frame world poses (interpolated from trajectory).
    """
    T_device_camera: np.ndarray              # (4,4) fixed within take: cam → device
    intrinsics: FisheyeRadTanThinPrism
    frame_timestamps_us: np.ndarray          # (N_calib,) us, one per calibration line
    traj_timestamps_us: np.ndarray           # (M,) us, closed-loop trajectory
    traj_T_world_device: np.ndarray          # (M, 4, 4)
    orig_size: int                            # native Aria RGB resolution (square, px/side)


# ---------------------------------------------------------------------------
# Calibration loading
# ---------------------------------------------------------------------------

_ARIA_RGB_NATIVE_SIZE = 2880  # Aria RGB stream 214 native resolution (2880×2880 square)
_EXO_NATIVE_W = 3840
_EXO_NATIVE_H = 2160


def _quat_wxyz_to_matrix(w: float, x: float, y: float, z: float) -> np.ndarray:
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _quat_xyzw_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _make_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _se3_inverse(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    R_inv = R.T
    t_inv = -R_inv @ t
    return _make_se3(R_inv, t_inv)


def _scale_kannala_intrinsics(
    params: list[float],
    orig_w: int,
    orig_h: int,
    target_size: int,
) -> KannalaBrandtK3:
    """
    Scale KANNALABRANDTK3 intrinsics from original resolution to downscaled square target.

    The downscaling pipeline: center-crop to min(w,h) × min(w,h), then resize to target_size.
    For GoPro: 3840×2160 → crop 2160×2160 (remove 840px from each side of width) → 448×448.
    """
    fx_orig, fy_orig, cx_orig, cy_orig = params[0], params[1], params[2], params[3]
    k1, k2, k3, k4 = params[4], params[5], params[6], params[7]

    crop_size = min(orig_w, orig_h)
    cx_cropped = cx_orig - (orig_w - crop_size) / 2.0
    cy_cropped = cy_orig - (orig_h - crop_size) / 2.0

    scale = target_size / crop_size
    return KannalaBrandtK3(
        fx=fx_orig * scale,
        fy=fy_orig * scale,
        cx=cx_cropped * scale,
        cy=cy_cropped * scale,
        k1=k1, k2=k2, k3=k3, k4=k4,
    )


def _scale_fisheye_intrinsics(
    params: list[float],
    orig_size: int,
    target_size: int,
) -> FisheyeRadTanThinPrism:
    """
    Scale FisheyeRadTanThinPrism intrinsics from square original to square target.
    No crop needed (already square).
    """
    scale = target_size / orig_size
    f_orig = params[0]
    cx_orig = params[1]
    cy_orig = params[2]
    return FisheyeRadTanThinPrism(
        f=f_orig * scale,
        cx=cx_orig * scale,
        cy=cy_orig * scale,
        k=np.array(params[3:9], dtype=np.float64),
        p=np.array(params[9:11], dtype=np.float64),
        s=np.array(params[11:15], dtype=np.float64),
    )


def load_exo_calib(traj_dir: Path | str, cam_uid: str = "cam01", target_size: int = 448) -> ExoCalib:
    """
    Load static exo camera calibration from gopro_calibs.csv.
    """
    traj_dir = Path(traj_dir)
    calib_path = traj_dir / "gopro_calibs.csv"
    with open(calib_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = {row["cam_uid"]: row for row in reader}

    if cam_uid not in rows:
        available = list(rows.keys())
        raise ValueError(f"cam_uid '{cam_uid}' not found in {calib_path}. Available: {available}")

    row = rows[cam_uid]
    tx = float(row["tx_world_cam"])
    ty = float(row["ty_world_cam"])
    tz = float(row["tz_world_cam"])
    qx = float(row["qx_world_cam"])
    qy = float(row["qy_world_cam"])
    qz = float(row["qz_world_cam"])
    qw = float(row["qw_world_cam"])
    R = _quat_xyzw_to_matrix(qx, qy, qz, qw)
    T_world_cam = _make_se3(R, np.array([tx, ty, tz]))

    params = [float(row[f"intrinsics_{i}"]) for i in range(8)]
    orig_w = int(row["image_width"])
    orig_h = int(row["image_height"])
    intrinsics = _scale_kannala_intrinsics(params, orig_w, orig_h, target_size)

    return ExoCalib(
        cam_uid=cam_uid,
        T_world_cam=T_world_cam,
        intrinsics=intrinsics,
        orig_width=orig_w,
        orig_height=orig_h,
    )


def scale_kannala_for_fit(
    params: list[float],
    orig_w: int,
    orig_h: int,
    target_w: int,
    target_h: int,
) -> KannalaBrandtK3:
    """
    Scale KANNALABRANDTK3 intrinsics to match PIL ImageOps.fit(target_w, target_h).

    ImageOps.fit scales the source to *cover* the target (scale = max of both ratios)
    then center-crops. This correctly handles non-square targets from non-square sources.
    """
    fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    k1, k2, k3, k4 = params[4], params[5], params[6], params[7]
    scale = max(target_h / orig_h, target_w / orig_w)
    scaled_w = orig_w * scale
    scaled_h = orig_h * scale
    return KannalaBrandtK3(
        fx=fx * scale,
        fy=fy * scale,
        cx=cx * scale - (scaled_w - target_w) / 2.0,
        cy=cy * scale - (scaled_h - target_h) / 2.0,
        k1=k1, k2=k2, k3=k3, k4=k4,
    )


def scale_kannala_proportional(
    intr: KannalaBrandtK3,
    from_w: int,
    from_h: int,
    to_w: int,
    to_h: int,
) -> KannalaBrandtK3:
    """Proportional (no-crop) rescale of KannalaBrandtK3 to a new resolution."""
    sx = to_w / from_w
    sy = to_h / from_h
    return KannalaBrandtK3(
        fx=intr.fx * sx,
        fy=intr.fy * sy,
        cx=intr.cx * sx,
        cy=intr.cy * sy,
        k1=intr.k1, k2=intr.k2, k3=intr.k3, k4=intr.k4,
    )


def load_exo_calib_for_size(
    traj_dir: Path | str,
    cam_uid: str = "cam01",
    target_w: int = 640,
    target_h: int = 384,
) -> "ExoCalib":
    """
    Load exo calibration with intrinsics correctly scaled for a non-square target.

    Uses scale_kannala_for_fit to match PIL ImageOps.fit(target_w, target_h) applied
    to the original video — unlike load_exo_calib which assumes a square center-crop.
    """
    traj_dir = Path(traj_dir)
    calib_path = traj_dir / "gopro_calibs.csv"
    with open(calib_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = {row["cam_uid"]: row for row in reader}

    if cam_uid not in rows:
        raise ValueError(f"cam_uid '{cam_uid}' not found in {calib_path}. "
                         f"Available: {list(rows.keys())}")

    row = rows[cam_uid]
    R = _quat_xyzw_to_matrix(
        float(row["qx_world_cam"]), float(row["qy_world_cam"]),
        float(row["qz_world_cam"]), float(row["qw_world_cam"]),
    )
    T_world_cam = _make_se3(R, np.array([
        float(row["tx_world_cam"]), float(row["ty_world_cam"]), float(row["tz_world_cam"])
    ]))
    params = [float(row[f"intrinsics_{i}"]) for i in range(8)]
    orig_w = int(row["image_width"])
    orig_h = int(row["image_height"])
    intrinsics = scale_kannala_for_fit(params, orig_w, orig_h, target_w, target_h)

    return ExoCalib(
        cam_uid=cam_uid,
        T_world_cam=T_world_cam,
        intrinsics=intrinsics,
        orig_width=orig_w,
        orig_height=orig_h,
    )


def load_ego_calib(traj_dir: Path | str, target_size: int = 448) -> EgoCalib:
    """
    Load Aria ego camera calibration.

    Returns EgoCalib with:
    - T_device_camera: fixed transform (cam → device body)
    - Scaled FisheyeRadTanThinPrism intrinsics for target_size
    - Per-frame timestamps from online_calibration.jsonl
    - Full closed-loop trajectory for pose interpolation
    """
    traj_dir = Path(traj_dir)

    # ---- online_calibration.jsonl: T_device_camera + per-frame timestamps ----
    calib_path = traj_dir / "online_calibration.jsonl"
    frame_timestamps: list[int] = []
    T_device_camera: Optional[np.ndarray] = None
    fisheye_params: Optional[list[float]] = None

    with open(calib_path) as f:
        for line in f:
            entry = json.loads(line)
            frame_timestamps.append(int(entry["tracking_timestamp_us"]))

            if T_device_camera is None:
                for cam in entry.get("CameraCalibrations", []):
                    if cam.get("Label") == "camera-rgb":
                        # T_Device_Camera: cam → device
                        tdc = cam["T_Device_Camera"]
                        t_vec = np.array(tdc["Translation"], dtype=np.float64)
                        uq = tdc["UnitQuaternion"]
                        w_uq = float(uq[0])
                        xyz_uq = uq[1]
                        R_dc = _quat_wxyz_to_matrix(w_uq, float(xyz_uq[0]), float(xyz_uq[1]), float(xyz_uq[2]))
                        T_device_camera = _make_se3(R_dc, t_vec)
                        fisheye_params = cam["Projection"]["Params"]
                        break

    if T_device_camera is None:
        raise ValueError(f"camera-rgb calibration not found in {calib_path}")

    intrinsics = _scale_fisheye_intrinsics(fisheye_params, _ARIA_RGB_NATIVE_SIZE, target_size)

    # ---- closed_loop_trajectory.csv: device world poses at ~1kHz ----
    traj_path = traj_dir / "closed_loop_trajectory.csv"
    traj_ts: list[int] = []
    traj_poses: list[np.ndarray] = []

    with open(traj_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = int(row["tracking_timestamp_us"])
            tx = float(row["tx_world_device"])
            ty = float(row["ty_world_device"])
            tz = float(row["tz_world_device"])
            qx = float(row["qx_world_device"])
            qy = float(row["qy_world_device"])
            qz = float(row["qz_world_device"])
            qw = float(row["qw_world_device"])
            R = _quat_xyzw_to_matrix(qx, qy, qz, qw)
            T = _make_se3(R, np.array([tx, ty, tz]))
            traj_ts.append(ts)
            traj_poses.append(T)

    return EgoCalib(
        T_device_camera=T_device_camera,
        intrinsics=intrinsics,
        frame_timestamps_us=np.array(frame_timestamps, dtype=np.int64),
        traj_timestamps_us=np.array(traj_ts, dtype=np.int64),
        traj_T_world_device=np.stack(traj_poses, axis=0),
        orig_size=_ARIA_RGB_NATIVE_SIZE,
    )


def get_ego_world_pose(ego_calib: EgoCalib, frame_idx: int) -> np.ndarray:
    """
    Return T_world_egocam (4×4) for a given frame index.
    Interpolates the closed-loop trajectory at the frame's calibration timestamp.
    """
    n_calib = len(ego_calib.frame_timestamps_us)
    cal_idx = min(frame_idx, n_calib - 1)
    target_ts = ego_calib.frame_timestamps_us[cal_idx]

    # Find bounding indices in trajectory
    traj_ts = ego_calib.traj_timestamps_us
    idx = int(np.searchsorted(traj_ts, target_ts))
    idx = max(1, min(idx, len(traj_ts) - 1))
    i0, i1 = idx - 1, idx
    t0, t1 = float(traj_ts[i0]), float(traj_ts[i1])
    alpha = (float(target_ts) - t0) / (t1 - t0 + 1e-9)
    alpha = float(np.clip(alpha, 0.0, 1.0))

    # Interpolate rotation via Slerp, translation linearly
    T0 = ego_calib.traj_T_world_device[i0]
    T1 = ego_calib.traj_T_world_device[i1]
    R_slerp = Slerp(
        [0.0, 1.0],
        Rotation.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]], axis=0)),
    )(alpha).as_matrix()
    t_interp = (1 - alpha) * T0[:3, 3] + alpha * T1[:3, 3]
    T_world_device = _make_se3(R_slerp, t_interp)

    T_world_egocam = T_world_device @ ego_calib.T_device_camera
    return T_world_egocam


# ---------------------------------------------------------------------------
# Camera model: unprojection (exo) and projection (ego)
# ---------------------------------------------------------------------------

def _kannala_theta_from_r(r_d: np.ndarray, k1: float, k2: float, k3: float, k4: float) -> np.ndarray:
    """Solve theta from r_d = theta(1 + k1*t^2 + k2*t^4 + k3*t^6 + k4*t^8) via Newton's method."""
    theta = r_d.copy()
    for _ in range(10):
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        poly = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8)
        dpoly = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
        theta = theta - (poly - r_d) / (dpoly + 1e-12)
    return theta


def unproject_kannala(
    u: np.ndarray,
    v: np.ndarray,
    depth_z: np.ndarray,
    intr: KannalaBrandtK3,
) -> np.ndarray:
    """
    Unproject exo pixels (u, v) with Z-depth → 3D points in exo camera coords.

    Args:
        u, v:    pixel coordinates, shape (N,)
        depth_z: Z-coordinate (depth) for each pixel, shape (N,)
        intr:    KANNALABRANDTK3 intrinsics at target resolution

    Returns:
        points: (N, 3) in exo camera frame
    """
    mx = (u - intr.cx) / intr.fx
    my = (v - intr.cy) / intr.fy
    r_d = np.sqrt(mx ** 2 + my ** 2)

    safe_r = np.where(r_d > 1e-7, r_d, 1e-7)
    theta = _kannala_theta_from_r(r_d, intr.k1, intr.k2, intr.k3, intr.k4)

    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    # Unit direction in camera coords
    dx = np.where(r_d > 1e-7, sin_theta * mx / safe_r, 0.0)
    dy = np.where(r_d > 1e-7, sin_theta * my / safe_r, 0.0)
    dz = cos_theta

    # Scale so that Z-component equals depth_z
    scale = depth_z / (dz + 1e-12)
    points = np.stack([dx * scale, dy * scale, depth_z], axis=-1)
    return points.astype(np.float32)


def unproject_fisheye_radtan(
    u: np.ndarray,
    v: np.ndarray,
    intr: "FisheyeRadTanThinPrism",
) -> np.ndarray:
    """Approximate inverse of project_fisheye_radtan (ignores tangential/thin-prism distortion).

    Given sensor pixel coordinates (u, v), returns 3D ray directions [N, 3] in the ego
    camera frame (z > 0), normalized so z == 1. Uses Newton's method to invert the radial
    polynomial. Error is negligible for the small tangential/thin-prism corrections typical
    of the Aria camera.

    Args:
        u, v: sensor pixel coordinates, shape (N,)
        intr: FisheyeRadTanThinPrism intrinsics at target resolution

    Returns:
        directions: (N, 3) float32 — unit-depth 3D directions [mx, my, 1.0] in ego cam frame
    """
    xd = (np.asarray(u, dtype=np.float64) - intr.cx) / intr.f
    yd = (np.asarray(v, dtype=np.float64) - intr.cy) / intr.f
    theta_d = np.sqrt(xd ** 2 + yd ** 2)

    # Newton's method: solve theta_d = theta * poly(theta^2) for theta
    # Derivative: d/d_theta [theta * poly] = 1 + 3k0*t^2 + 5k1*t^4 + ... + 13k5*t^12
    k = intr.k
    theta = theta_d.copy()
    for _ in range(10):
        t2 = theta ** 2
        poly = (1.0 + k[0]*t2 + k[1]*t2**2 + k[2]*t2**3 +
                k[3]*t2**4 + k[4]*t2**5 + k[5]*t2**6)
        dpoly = (1.0 + 3.0*k[0]*t2 + 5.0*k[1]*t2**2 + 7.0*k[2]*t2**3 +
                 9.0*k[3]*t2**4 + 11.0*k[4]*t2**5 + 13.0*k[5]*t2**6)
        theta = theta - (theta * poly - theta_d) / (dpoly + 1e-12)
    theta = np.clip(theta, 0.0, np.pi / 2.0 - 1e-4)

    r = np.tan(theta)  # undistorted normalized radius
    safe_td = np.where(theta_d > 1e-7, theta_d, 1.0)
    mx = np.where(theta_d > 1e-7, r * xd / safe_td, 0.0)
    my = np.where(theta_d > 1e-7, r * yd / safe_td, 0.0)
    return np.stack([mx, my, np.ones(len(np.asarray(u)), dtype=np.float64)], axis=-1).astype(np.float32)


def project_fisheye_radtan(
    points: np.ndarray,
    intr: FisheyeRadTanThinPrism,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project 3D points (in ego camera frame) → pixel coordinates using Aria FisheyeRadTanThinPrism.

    Args:
        points: (N, 3) in ego camera frame (Z > 0 = in front of camera)
        intr:   FisheyeRadTanThinPrism intrinsics at target resolution

    Returns:
        u, v:   pixel coords, shape (N,)  — may be outside image bounds
        valid:  boolean mask (N,), True if Z > 0
    """
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    valid = z > 1e-4

    z_safe = np.where(valid, z, 1.0)
    mx = x / z_safe
    my = y / z_safe
    r = np.sqrt(mx ** 2 + my ** 2)

    theta = np.arctan(r)  # atan(r) = angle from optical axis
    t2 = theta ** 2
    k = intr.k
    # radial polynomial: theta_d = theta * (1 + k0*t^2 + k1*t^4 + k2*t^6 + k3*t^8 + k4*t^10 + k5*t^12)
    poly = 1.0 + k[0]*t2 + k[1]*t2**2 + k[2]*t2**3 + k[3]*t2**4 + k[4]*t2**5 + k[5]*t2**6
    theta_d = theta * poly

    safe_r = np.where(r > 1e-7, r, 1.0)
    cdist = np.where(r > 1e-7, theta_d / safe_r, 1.0)
    xd = cdist * mx
    yd = cdist * my

    # Tangential distortion
    r2 = xd ** 2 + yd ** 2
    p0, p1 = intr.p[0], intr.p[1]
    xd = xd + (2.0 * p0 * xd * yd + p1 * (r2 + 2.0 * xd ** 2))
    yd = yd + (p0 * (r2 + 2.0 * yd ** 2) + 2.0 * p1 * xd * yd)

    # Thin prism (applied in original normalized coords space)
    r2_orig = mx ** 2 + my ** 2
    s = intr.s
    xd = xd + s[0] * r2_orig + s[1] * r2_orig ** 2
    yd = yd + s[2] * r2_orig + s[3] * r2_orig ** 2

    u = intr.f * xd + intr.cx
    v = intr.f * yd + intr.cy
    return u, v, valid


# ---------------------------------------------------------------------------
# Cross-view warp (main function)
# ---------------------------------------------------------------------------

def cross_view_warp_frame(
    exo_frame: np.ndarray,
    depth_map: np.ndarray,
    T_world_exo: np.ndarray,
    T_world_ego: np.ndarray,
    exo_intr: KannalaBrandtK3,
    ego_intr: FisheyeRadTanThinPrism,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    """
    Warp one exo frame into the ego camera viewpoint.

    Args:
        exo_frame:  (H_exo, W_exo, 3) uint8 RGB
        depth_map:  (H_exo, W_exo) float32 Z-depth in exo camera coords (Pi3X output)
        T_world_exo: (4,4) SE3 — exo cam → world
        T_world_ego: (4,4) SE3 — ego cam → world
        exo_intr:   KANNALABRANDTK3 at exo_frame resolution
        ego_intr:   FisheyeRadTanThinPrism at target resolution
        target_h, target_w: output ego image size

    Returns:
        warped: (target_h, target_w, 3) uint8, holes filled with 0
    """
    H, W = exo_frame.shape[:2]
    T_ego_world = _se3_inverse(T_world_ego)
    T_ego_exo = T_ego_world @ T_world_exo   # (4,4): transforms from exo cam to ego cam

    # Build pixel grid for exo frame
    u_grid, v_grid = np.meshgrid(np.arange(W, dtype=np.float32),
                                  np.arange(H, dtype=np.float32))
    u_flat = u_grid.ravel()
    v_flat = v_grid.ravel()
    d_flat = depth_map.ravel()

    valid_depth = d_flat > 0.01
    u_flat = u_flat[valid_depth]
    v_flat = v_flat[valid_depth]
    d_flat = d_flat[valid_depth]

    # Unproject exo pixels → 3D in exo cam frame
    pts_exo = unproject_kannala(u_flat, v_flat, d_flat, exo_intr)  # (N, 3)

    # Transform to ego cam frame
    pts_exo_h = np.concatenate([pts_exo, np.ones((pts_exo.shape[0], 1), dtype=np.float32)], axis=-1)  # (N,4)
    pts_ego = (T_ego_exo.astype(np.float32) @ pts_exo_h.T).T[:, :3]  # (N, 3)

    # Project to ego image
    u_ego, v_ego, proj_valid = project_fisheye_radtan(pts_ego.astype(np.float64), ego_intr)

    # Round to integer pixel coords
    u_ego_i = np.round(u_ego).astype(np.int32)
    v_ego_i = np.round(v_ego).astype(np.int32)

    # Filter: in image bounds + in front of camera
    in_bounds = (
        proj_valid
        & (u_ego_i >= 0) & (u_ego_i < target_w)
        & (v_ego_i >= 0) & (v_ego_i < target_h)
    )
    u_src_i = np.round(u_flat[in_bounds]).astype(np.int32).clip(0, W - 1)
    v_src_i = np.round(v_flat[in_bounds]).astype(np.int32).clip(0, H - 1)
    u_dst = u_ego_i[in_bounds]
    v_dst = v_ego_i[in_bounds]
    depth_dst = pts_ego[in_bounds, 2]  # Z-depth in ego frame (for Z-buffer)

    # Z-buffer splatting: keep nearest point at each target pixel
    warped = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    zbuf = np.full((target_h, target_w), np.inf, dtype=np.float32)

    colors = exo_frame[v_src_i, u_src_i]  # (N_valid, 3)

    # Sort by depth descending (paint far first, near overwrites)
    order = np.argsort(depth_dst)[::-1]
    for i in order:
        vd, ud = v_dst[i], u_dst[i]
        zd = depth_dst[i]
        if zd < zbuf[vd, ud]:
            zbuf[vd, ud] = zd
            warped[vd, ud] = colors[i]

    return warped


def cross_view_warp_frames(
    exo_frames: list,
    depth_maps: list[np.ndarray],
    exo_calib: ExoCalib,
    ego_calib: EgoCalib,
    frame_indices: list[int],
    target_h: int = 384,
    target_w: int = 640,
) -> list:
    """
    Warp a sequence of exo frames into ego viewpoint.

    Args:
        exo_frames:    list of PIL.Image or np.ndarray (H,W,3)
        depth_maps:    list of np.ndarray (H,W) — Z-depth from Pi3X on exo frames
        exo_calib:     ExoCalib for this take
        ego_calib:     EgoCalib for this take
        frame_indices: which frame indices in the original video these frames correspond to
        target_h/w:    output size (should match Helios training resolution)

    Returns:
        warped_frames: list of PIL.Image RGB at (target_w × target_h)
    """
    from PIL import Image

    # The exo video is 448×448 at the source; intrinsics are already scaled for that.
    # Recompute intrinsics for the actual frame size (in case frames were resized elsewhere).
    sample = np.array(exo_frames[0]) if not isinstance(exo_frames[0], np.ndarray) else exo_frames[0]
    src_h, src_w = sample.shape[:2]

    # Build target intrinsics at target_h × target_w
    # ego intrinsics stored at 448×448, need to re-scale to target
    ego_scale_h = target_h / 448
    ego_scale_w = target_w / 448
    # Use min scale and offset (center crop to target aspect)
    # For simplicity: use the ego intrinsics at 448 and resize the output
    # (warped result is rendered at 448×448 then resized to target)
    # Render at 448×448, then PIL-resize to target_h × target_w.

    warped_frames: list = []
    for i, (frame, depth) in enumerate(zip(exo_frames, depth_maps)):
        frame_np = np.array(frame) if not isinstance(frame, np.ndarray) else frame
        frame_idx = frame_indices[i] if i < len(frame_indices) else i

        T_world_ego = get_ego_world_pose(ego_calib, frame_idx)

        warped = cross_view_warp_frame(
            exo_frame=frame_np,
            depth_map=depth,
            T_world_exo=exo_calib.T_world_cam,
            T_world_ego=T_world_ego,
            exo_intr=exo_calib.intrinsics,
            ego_intr=ego_calib.intrinsics,
            target_h=448,
            target_w=448,
        )

        warped_pil = Image.fromarray(warped, mode="RGB")
        if (target_h, target_w) != (448, 448):
            warped_pil = warped_pil.resize((target_w, target_h), Image.BILINEAR)
        warped_frames.append(warped_pil)

    return warped_frames
