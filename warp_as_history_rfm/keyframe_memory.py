"""
Keyframe-mosaic persistent 3D memory for streaming exo→ego generation.

Unlike :class:`RollingPointCloud` (exo-only, keep-first voxelize, RGB-splat),
this memory is designed to hold a **3D-consistent scene memory across a long
rollout** in a *dynamic* scene (cooking: static kitchen + moving person/hands):

  * points carry a **timestamp** (recency) and a **source** tag (exo / ego);
  * dynamic regions (person/hands/moving objects) can be **masked out on write**
    so only static background accumulates into long-term memory — the stale
    dynamic content from old frames is what produces double-exposure *ghosts*;
  * voxel dedup keeps the **most-recent** point per voxel (not the first), so a
    revisited surface shows its freshest observation instead of a stale ghost.

This is the long-term ("static background") half of the hybrid memory; the
short-term dynamic content (person *now*) is supplied separately by the current
frame's warp (the existing per-chunk path).

Render mirrors the proven projection of ``RollingPointCloud.render_to_ego``
(same fisheye model, Aria 90° CW rotation, far-first z-buffer) but additionally
returns a per-pixel **source map** (which observation won each ego cell).
"""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from warp_as_history_rfm.training.exo_ego_data import _unproject_pinhole, _se3_inverse_np
from warp_as_history_rfm.cross_view_warp import project_fisheye_radtan

SOURCE_EXO = 0
SOURCE_EGO = 1


def composite_hybrid(short_rgb, short_mask, long_rgb, long_mask):
    """Hybrid spatial-memory composite for the conditioning view.

    ``short`` = recent/current observation (sharp, carries the *live* dynamic
    content — person/hands now). ``long`` = accumulated STATIC memory (dynamic
    masked out, revisit-consistent). short takes priority; long fills the holes
    short leaves (periphery / regions not currently observed). Mirrors the WAH
    short/long history slots and avoids ghosting (dynamic comes only from short).

    Args:
        short_rgb/short_mask: ``[H,W,3]`` uint8 and ``[H,W]`` mask (>0 = valid).
        long_rgb/long_mask:   same, from the static memory render.
    Returns:
        ``(hybrid_rgb [H,W,3] uint8, hybrid_mask [H,W] uint8)``.
    """
    s = np.asarray(short_mask) > 0
    l = np.asarray(long_mask) > 0
    out = np.array(long_rgb).copy()
    out[~l] = 0
    sm = np.asarray(short_rgb)
    out[s] = sm[s]
    return out, ((s | l).astype(np.uint8) * 255)


def rectify_fisheye_to_pinhole(stored_sq, ego_intr, out_size=384, fov_deg=110.0):
    """Backward-warp an Aria ego *stored square* fisheye frame -> a virtual pinhole,
    sensor-aligned. Lets Pi3X (which assumes pinhole) estimate correct geometry for
    the otherwise-too-wide fisheye ego camera.

    Reuses the forward ``project_fisheye_radtan`` as the backward map and the exact
    sensor->stored 90° rotation from ``KeyframeMemory.render_to_ego`` (so the result
    is in SENSOR orientation — no separate rotation correction needed downstream).
    The peripheral FOV beyond ``fov_deg`` that a pinhole cannot represent is dropped.

    Returns ``(pinhole_uint8 [out_size, out_size, 3], K_pin 3x3)``.
    """
    render_sq = stored_sq.shape[0]  # square, == ego_intr target size
    f = (out_size / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    c = (out_size - 1) / 2.0
    K = np.array([[f, 0, c], [0, f, c], [0, 0, 1]], dtype=np.float64)
    uu, vv = np.meshgrid(np.arange(out_size), np.arange(out_size))
    x = (uu.ravel() - c) / f
    y = (vv.ravel() - c) / f
    pts = np.stack([x, y, np.ones_like(x)], axis=1)
    u_ego, v_ego, valid = project_fisheye_radtan(pts, ego_intr)  # sensor pixel coords
    u_st = np.round(render_sq - 1 - v_ego).astype(np.int64)       # sensor -> stored
    v_st = np.round(u_ego).astype(np.int64)
    inb = valid & (u_st >= 0) & (u_st < render_sq) & (v_st >= 0) & (v_st < render_sq)
    out = np.zeros((out_size * out_size, 3), np.uint8)
    out[inb] = stored_sq[v_st[inb], u_st[inb]]
    return out.reshape(out_size, out_size, 3), K


class KeyframeMemory:
    """Accumulating, dynamic-aware 3D scene memory rendered into the ego view.

    Args:
        voxel_size: metres; dedup grid for bounding the point budget.
        max_points: voxelize is triggered above this count.
        recency_voxelize: keep the most-recent (not first) point per voxel.
    """

    def __init__(
        self,
        voxel_size: float = 0.02,
        max_points: int = 5_000_000,
        recency_voxelize: bool = True,
    ):
        self.voxel_size = float(voxel_size)
        self.max_points = int(max_points)
        self.recency_voxelize = bool(recency_voxelize)
        self.xyz_world = np.zeros((0, 3), dtype=np.float32)
        self.rgb = np.zeros((0, 3), dtype=np.uint8)
        self.ts = np.zeros((0,), dtype=np.int64)      # per-point timestamp (recency)
        self.src = np.zeros((0,), dtype=np.int8)       # per-point source tag

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    def add_frame(
        self,
        depth_map: np.ndarray,
        frame_np: np.ndarray,
        K: np.ndarray,
        T_world_cam: np.ndarray,
        timestamp: int,
        dynamic_mask: np.ndarray | None = None,
        source: int = SOURCE_EXO,
        depth_max: float = 0.0,
        depth_edge_rtol: float = 0.0,
    ) -> None:
        """Unproject one (pinhole) frame's depth into world space and append.

        Args:
            depth_map:       (h, w) float32 Z-depth.
            frame_np:        (h, w, 3) uint8 image at the depth resolution.
            K:               (3, 3) pinhole intrinsic at the depth resolution.
            T_world_cam:     (4, 4) cam → world.
            timestamp:       monotonically increasing int (e.g. absolute frame idx).
            dynamic_mask:    optional (h, w) bool/uint8, True/255 = *dynamic* pixel
                             to EXCLUDE from long-term memory (person/hands/objects).
            source:          SOURCE_EXO or SOURCE_EGO.
            depth_max:       if > 0, drop points with depth > depth_max (metres).
            depth_edge_rtol: if > 0, drop pixels where relative depth gradient
                             exceeds this threshold (depth discontinuity filter).
                             Typical value: 0.3.  0 = disabled.
        """
        h, w = depth_map.shape
        pts_cam = _unproject_pinhole(depth_map, K)  # (h*w, 3)

        valid = (pts_cam[:, 2] > 0.01) & np.isfinite(pts_cam).all(axis=1)

        # Depth range filter: drop far-away points with unreliable depth.
        if depth_max > 0:
            valid = valid & (depth_map.reshape(-1) < depth_max)

        # Depth edge filter: drop pixels at depth discontinuities (occlusion
        # boundaries) where Pi3X depth estimates are least reliable.
        if depth_edge_rtol > 0:
            gy = np.abs(np.diff(depth_map, axis=0, prepend=depth_map[[0]]))
            gx = np.abs(np.diff(depth_map, axis=1, prepend=depth_map[:, [0]]))
            rel_grad = np.maximum(gy, gx) / (depth_map + 1e-6)
            edge_mask = (rel_grad > depth_edge_rtol).reshape(-1)
            valid = valid & ~edge_mask

        if dynamic_mask is not None:
            dm = dynamic_mask
            if dm.shape != (h, w):
                dm = np.array(
                    Image.fromarray(np.asarray(dm).astype(np.uint8)).resize(
                        (w, h), Image.NEAREST
                    )
                )
            dm = (np.asarray(dm) > 0).reshape(-1)  # True = dynamic → drop
            valid = valid & (~dm)

        idx = np.where(valid)[0]
        if idx.size == 0:
            return
        u_src = (idx % w).astype(np.int32)
        v_src = (idx // w).astype(np.int32)
        colors = frame_np[v_src, u_src]  # (n, 3)

        pts_h = np.concatenate(
            [pts_cam[valid], np.ones((idx.size, 1), dtype=np.float64)], axis=1
        )
        pts_world = (T_world_cam.astype(np.float64) @ pts_h.T).T[:, :3]

        self.xyz_world = np.concatenate([self.xyz_world, pts_world.astype(np.float32)])
        self.rgb = np.concatenate([self.rgb, colors])
        self.ts = np.concatenate([self.ts, np.full(idx.size, int(timestamp), dtype=np.int64)])
        self.src = np.concatenate([self.src, np.full(idx.size, int(source), dtype=np.int8)])

        if len(self.xyz_world) > self.max_points:
            self._voxelize()

        print(json.dumps({
            "event": "keyframe_memory_add",
            "added": int(idx.size),
            "dropped_dynamic": int((~valid).sum()) if dynamic_mask is not None else 0,
            "total_points": int(len(self.xyz_world)),
            "timestamp": int(timestamp),
            "source": int(source),
            "depth_max": float(depth_max),
            "depth_edge_rtol": float(depth_edge_rtol),
        }), flush=True)

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------
    def render_to_ego(
        self,
        T_world_ego: np.ndarray,
        ego_intr,
        target_h: int,
        target_w: int,
    ) -> tuple[Image.Image, Image.Image, np.ndarray]:
        """Project the accumulated memory into the ego viewpoint (far-first z-buffer).

        Returns ``(warped_pil, mask_pil, source_map)`` where ``source_map`` is a
        ``(target_h, target_w)`` int8 array (-1 hole, else SOURCE_* of the winning
        point) — useful as an extra conditioning channel / for diagnostics.
        """
        if len(self.xyz_world) == 0:
            black = Image.fromarray(np.zeros((target_h, target_w, 3), dtype=np.uint8))
            empty = Image.fromarray(np.zeros((target_h, target_w), dtype=np.uint8), mode="L")
            return black, empty, np.full((target_h, target_w), -1, dtype=np.int8)

        T_ego_world = _se3_inverse_np(T_world_ego.astype(np.float64))
        pts_h = np.concatenate(
            [self.xyz_world.astype(np.float64), np.ones((len(self.xyz_world), 1))], axis=1
        )
        pts_ego = (T_ego_world @ pts_h.T).T[:, :3]
        u_ego, v_ego, proj_valid = project_fisheye_radtan(pts_ego, ego_intr)

        render_sq = target_h
        u_ego_i = np.round(u_ego).astype(np.int32)
        v_ego_i = np.round(v_ego).astype(np.int32)
        in_bounds = (
            proj_valid
            & (u_ego_i >= 0) & (u_ego_i < render_sq)
            & (v_ego_i >= 0) & (v_ego_i < render_sq)
        )

        # Aria sensor → stored video rotation (90° CW), matching the warp path.
        u_dst = (render_sq - 1 - v_ego_i)[in_bounds]
        v_dst = u_ego_i[in_bounds]
        depth_dst = pts_ego[in_bounds, 2].astype(np.float32)
        colors = self.rgb[in_bounds]
        srcs = self.src[in_bounds]

        order = np.argsort(depth_dst)[::-1]  # far first → nearest wins (last write)
        lin_dst = v_dst[order].astype(np.int64) * render_sq + u_dst[order].astype(np.int64)

        warped_flat = np.zeros((render_sq * render_sq, 3), dtype=np.uint8)
        warped_flat[lin_dst] = colors[order]
        mask_flat = np.zeros(render_sq * render_sq, dtype=np.uint8)
        mask_flat[lin_dst] = 255
        src_flat = np.full(render_sq * render_sq, -1, dtype=np.int8)
        src_flat[lin_dst] = srcs[order]

        warped = warped_flat.reshape(render_sq, render_sq, 3)
        mask = mask_flat.reshape(render_sq, render_sq)
        source_map = src_flat.reshape(render_sq, render_sq)

        warped_pil = Image.fromarray(warped, mode="RGB")
        mask_pil = Image.fromarray(mask, mode="L")
        if target_w != render_sq or target_h != render_sq:
            warped_pil = warped_pil.resize((target_w, target_h), Image.BILINEAR)
            mask_pil = mask_pil.resize((target_w, target_h), Image.NEAREST)
            source_map = np.array(
                Image.fromarray(source_map, mode="L").resize((target_w, target_h), Image.NEAREST)
            ).astype(np.int8)
        return warped_pil, mask_pil, source_map

    def mask_coverage(self, T_world_ego, ego_intr, target_h, target_w) -> float:
        _, mask, _ = self.render_to_ego(T_world_ego, ego_intr, target_h, target_w)
        return float(np.array(mask).mean()) / 255.0

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _voxelize(self) -> None:
        """Dedup by voxel hash. Keeps the most-recent point per voxel when
        ``recency_voxelize`` is set (fixes keep-first stale-ghost), else first."""
        if len(self.xyz_world) == 0:
            return
        voxel_idx = np.floor(self.xyz_world / self.voxel_size).astype(np.int64)

        if self.recency_voxelize:
            # Order points latest-first so np.unique's first-occurrence == latest.
            order = np.argsort(self.ts, kind="stable")[::-1]
            voxel_sorted = voxel_idx[order]
            _, first_in_sorted = np.unique(voxel_sorted, axis=0, return_index=True)
            keep = order[first_in_sorted]
        else:
            _, keep = np.unique(voxel_idx, axis=0, return_index=True)

        self.xyz_world = self.xyz_world[keep]
        self.rgb = self.rgb[keep]
        self.ts = self.ts[keep]
        self.src = self.src[keep]

        print(json.dumps({
            "event": "keyframe_memory_voxelize",
            "points_after": int(len(self.xyz_world)),
            "voxel_size": self.voxel_size,
            "recency": self.recency_voxelize,
        }), flush=True)
