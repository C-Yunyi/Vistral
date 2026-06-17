"""
Rolling point cloud for streaming exo→ego warp generation.

Accumulates 3D points in world coordinates from successive exo frames
(each processed through Pi3X depth estimation). At render time, projects
the full accumulated cloud into the ego camera viewpoint, producing denser
warp frames with fewer holes than per-frame independent warping.

Usage in inference loop:
    cloud = RollingPointCloud(voxel_size=0.02, max_points=5_000_000)

    for chunk_idx in range(num_chunks):
        depth_maps, pi3x_Ks, pi3x_hw = _run_pi3x_chunk(exo_chunk, ...)

        # Accumulate this chunk's exo frames into the cloud
        for i in range(N):
            exo_np = np.array(exo_chunk[i].resize((pi3x_hw[i][1], pi3x_hw[i][0])))
            cloud.add_exo_frame(depth_maps[i], exo_np, pi3x_Ks[i], T_world_exo)

        # Render warp frames from the accumulated cloud (denser each chunk)
        for i in range(N):
            T_world_ego = get_ego_world_pose(ego_calib, chunk_abs + i)
            warped, mask = cloud.render_to_ego(T_world_ego, ego_calib.intrinsics, H, W)
"""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from warp_as_history_rfm.training.exo_ego_data import _unproject_pinhole, _se3_inverse_np
from warp_as_history_rfm.cross_view_warp import project_fisheye_radtan


class RollingPointCloud:
    """
    Accumulates 3D world-space points from exo frames across chunks.

    Each call to add_exo_frame() unprojets the Pi3X depth map into 3D,
    transforms to world coordinates, and appends to the internal buffer.
    When the buffer exceeds max_points, voxel-hash downsampling is applied.

    render_to_ego() projects the full accumulated cloud into the ego camera,
    using the same fisheye model and Z-buffer splat as _cross_view_warp_single.
    """

    def __init__(self, voxel_size: float = 0.02, max_points: int = 5_000_000):
        self.voxel_size = float(voxel_size)
        self.max_points = int(max_points)
        self.xyz_world = np.zeros((0, 3), dtype=np.float32)
        self.rgb       = np.zeros((0, 3), dtype=np.uint8)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_exo_frame(
        self,
        depth_map: np.ndarray,
        exo_frame_np: np.ndarray,
        pi3x_K: np.ndarray,
        T_world_exo: np.ndarray,
    ) -> None:
        """
        Unproject one exo frame's depth into 3D world space and append.

        Args:
            depth_map:    (pi3x_h, pi3x_w) float32 Z-depth from Pi3X.
            exo_frame_np: (pi3x_h, pi3x_w, 3) uint8 exo frame already
                          resized to Pi3X resolution.
            pi3x_K:       (3, 3) pinhole intrinsic at Pi3X resolution.
            T_world_exo:  (4, 4) exo cam → world transform.
        """
        pi3x_h, pi3x_w = depth_map.shape

        # 1. Unproject depth → 3D points in exo cam frame
        pts_exo = _unproject_pinhole(depth_map, pi3x_K)  # (H*W, 3)

        # 2. Filter invalid depth
        valid = (pts_exo[:, 2] > 0.01) & np.isfinite(pts_exo).all(axis=1)
        pts_exo_v = pts_exo[valid]

        # 3. Sample colors at valid pixel positions
        flat_idx = np.where(valid)[0]
        u_src = (flat_idx % pi3x_w).astype(np.int32)
        v_src = (flat_idx // pi3x_w).astype(np.int32)
        colors_v = exo_frame_np[v_src, u_src]  # (N_valid, 3) uint8

        # 4. Transform exo cam → world
        pts_h = np.concatenate(
            [pts_exo_v, np.ones((len(pts_exo_v), 1), dtype=np.float64)], axis=1
        )
        pts_world = (T_world_exo.astype(np.float64) @ pts_h.T).T[:, :3]

        # 5. Append
        self.xyz_world = np.concatenate(
            [self.xyz_world, pts_world.astype(np.float32)]
        )
        self.rgb = np.concatenate([self.rgb, colors_v])

        # 6. Voxelize if over budget
        if len(self.xyz_world) > self.max_points:
            self._voxelize()

        print(json.dumps({
            "event": "rolling_cloud_add",
            "total_points": len(self.xyz_world),
        }), flush=True)

    def render_to_ego(
        self,
        T_world_ego: np.ndarray,
        ego_intr,
        target_h: int,
        target_w: int,
    ) -> tuple[Image.Image, Image.Image]:
        """
        Project accumulated world points into the ego camera viewpoint.

        Mirrors the splat logic of _cross_view_warp_single but uses the
        full accumulated point cloud instead of a single frame's depth.

        Args:
            T_world_ego: (4, 4) ego cam → world (from trajectory).
            ego_intr:    FisheyeRadTanThinPrism ego camera intrinsics.
            target_h/w:  output image size.

        Returns:
            warped:  PIL RGB — accumulated exo content in ego viewpoint.
            mask:    PIL L  — 255 where content splatted, 0 where hole.
        """
        if len(self.xyz_world) == 0:
            # No points yet — return black image + empty mask
            warped = Image.fromarray(np.zeros((target_h, target_w, 3), dtype=np.uint8))
            mask   = Image.fromarray(np.zeros((target_h, target_w), dtype=np.uint8), mode="L")
            return warped, mask

        # 1. World → ego cam
        T_ego_world = _se3_inverse_np(T_world_ego.astype(np.float64))
        pts_h = np.concatenate(
            [self.xyz_world.astype(np.float64),
             np.ones((len(self.xyz_world), 1), dtype=np.float64)],
            axis=1,
        )
        pts_ego = (T_ego_world @ pts_h.T).T[:, :3]  # (N, 3) in ego cam frame

        # 2. Project → ego pixel coords (fisheye)
        u_ego, v_ego, proj_valid = project_fisheye_radtan(pts_ego, ego_intr)

        # 3. Aria sensor → stored video frame rotation (90° CW, same as _cross_view_warp_single)
        render_sq = target_h
        u_ego_i = np.round(u_ego).astype(np.int32)
        v_ego_i = np.round(v_ego).astype(np.int32)

        in_bounds = (
            proj_valid
            & (u_ego_i >= 0) & (u_ego_i < render_sq)
            & (v_ego_i >= 0) & (v_ego_i < render_sq)
        )

        # Apply 90° CW rotation: u_dst = (render_sq-1-v_ego_i), v_dst = u_ego_i
        u_dst = (render_sq - 1 - v_ego_i)[in_bounds]
        v_dst = u_ego_i[in_bounds]
        depth_dst = pts_ego[in_bounds, 2].astype(np.float32)
        colors    = self.rgb[in_bounds]

        # 4. Z-buffer splat (far-first so nearest point wins via last-write)
        order = np.argsort(depth_dst)[::-1]
        lin_dst     = v_dst[order].astype(np.int64) * render_sq + u_dst[order].astype(np.int64)
        colors_ord  = colors[order]

        warped_flat = np.zeros((render_sq * render_sq, 3), dtype=np.uint8)
        warped_flat[lin_dst] = colors_ord

        mask_flat = np.zeros(render_sq * render_sq, dtype=np.uint8)
        mask_flat[lin_dst] = 255

        warped = warped_flat.reshape(render_sq, render_sq, 3)
        mask   = mask_flat.reshape(render_sq, render_sq)

        warped_pil = Image.fromarray(warped, mode="RGB")
        mask_pil   = Image.fromarray(mask, mode="L")

        # 5. Resize square canvas to target dimensions
        if target_w != render_sq or target_h != render_sq:
            warped_pil = warped_pil.resize((target_w, target_h), Image.BILINEAR)
            mask_pil   = mask_pil.resize((target_w, target_h), Image.NEAREST)

        return warped_pil, mask_pil

    def mask_coverage(self, T_world_ego: np.ndarray, ego_intr, target_h: int, target_w: int) -> float:
        """Return fraction of ego pixels covered (0–1). Cheap diagnostic."""
        _, mask = self.render_to_ego(T_world_ego, ego_intr, target_h, target_w)
        return float(np.array(mask).mean()) / 255.0

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _voxelize(self) -> None:
        """Deduplicate points by voxel hash. Keeps first point per voxel."""
        if len(self.xyz_world) == 0:
            return
        voxel_idx = np.floor(
            self.xyz_world / self.voxel_size
        ).astype(np.int64)  # (N, 3)

        # np.unique on rows — returns indices of first occurrence per unique voxel
        _, unique_idx = np.unique(voxel_idx, axis=0, return_index=True)

        self.xyz_world = self.xyz_world[unique_idx]
        self.rgb       = self.rgb[unique_idx]

        print(json.dumps({
            "event": "rolling_cloud_voxelize",
            "points_after": len(self.xyz_world),
            "voxel_size": self.voxel_size,
        }), flush=True)
