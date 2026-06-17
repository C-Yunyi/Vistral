"""Plan B (MosaicMem-style **Warped Latent**) — geometry-agnostic core.

This module holds the *pure* pieces of the Warped-Latent path (see
PlanB_WarpedRoPE.md): the z-buffer that turns a forward exo->ego projection
into a **backward** sampling map, and the conversion of that map into a
normalized ``F.grid_sample`` grid. None of this depends on cameras / fisheye /
Pi3X, so it is fully unit-testable on its own. The geometry-coupled entry point
``build_backward_warp_grid`` lives in ``training/exo_ego_data.py`` next to the
shared projection helper it reuses.

Idea: instead of *splatting* exo pixels into a dense RGB ego frame (the source
of the splat artifacts), we record — per ego cell — the source exo coordinate
of the nearest exo point that lands there, then **bilinearly grid-sample the
clean exo content** (RGB or VAE latent) at those coordinates. Holes (no exo
point) are left for the model to fill.
"""
from __future__ import annotations

import numpy as np

try:  # torch is only needed for apply_warped_latent / grid_sample
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover - torch always present in this project
    torch = None
    F = None


def causal_rep_frames(n_frames: int, n_lat: int) -> list[int]:
    """Map each VAE latent frame to a representative RGB frame index.

    Helios' VAE is causal with temporal factor ``t = (n_frames - 1) / (n_lat - 1)``
    (e.g. 33 RGB -> 9 latent => t=4): latent 0 <- rgb 0, latent k <- rgb [t(k-1)+1 .. tk],
    represented by its last frame ``min(t*k, n_frames-1)``. Shared by the training
    and inference Warped-Latent paths so their per-latent-frame grids line up.
    """
    if n_lat <= 1:
        return [0] * max(int(n_lat), 0)
    temporal = (int(n_frames) - 1) // (int(n_lat) - 1)
    return [0] + [min(temporal * k, int(n_frames) - 1) for k in range(1, int(n_lat))]


def zbuffer_backward_grid(
    u_dst: np.ndarray,
    v_dst: np.ndarray,
    depth_dst: np.ndarray,
    u_src: np.ndarray,
    v_src: np.ndarray,
    render_sq: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a per-ego-cell *backward* source-coordinate map via z-buffer.

    For every ego canvas cell, record the source exo pixel coordinate of the
    **nearest** exo point that projects onto it. Mirrors the far-first,
    last-write-wins convention of ``_cross_view_warp_single`` exactly (so the
    nearest point wins), but stores source coords instead of colors.

    Args:
        u_dst, v_dst: ``[N]`` integer ego canvas coords (already rotated /
            in-bounds filtered, as produced by the shared projection helper).
        depth_dst: ``[N]`` ego-frame depth of each point (for the z-buffer).
        u_src, v_src: ``[N]`` source exo pixel coords (Pi3X resolution).
        render_sq: side length of the square ego render canvas.

    Returns:
        ``src_u, src_v`` float ``[render_sq, render_sq]`` (-1 where empty) and a
        bool ``valid`` mask of the same shape.
    """
    n = int(render_sq) * int(render_sq)
    src_u_flat = np.full(n, -1.0, dtype=np.float32)
    src_v_flat = np.full(n, -1.0, dtype=np.float32)
    u_dst = np.asarray(u_dst)
    if u_dst.size > 0:
        order = np.argsort(np.asarray(depth_dst))[::-1]  # far first -> near overwrites
        lin = (
            np.asarray(v_dst)[order].astype(np.int64) * int(render_sq)
            + np.asarray(u_dst)[order].astype(np.int64)
        )
        src_u_flat[lin] = np.asarray(u_src)[order].astype(np.float32)
        src_v_flat[lin] = np.asarray(v_src)[order].astype(np.float32)
    src_u = src_u_flat.reshape(render_sq, render_sq)
    src_v = src_v_flat.reshape(render_sq, render_sq)
    valid = src_u >= 0.0
    return src_u, src_v, valid


def _nearest_resize(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Nearest-neighbour resize of a 2D array (no interpolation across holes)."""
    in_h, in_w = arr.shape
    ys = ((np.arange(out_h) + 0.5) * in_h / out_h).astype(np.int64).clip(0, in_h - 1)
    xs = ((np.arange(out_w) + 0.5) * in_w / out_w).astype(np.int64).clip(0, in_w - 1)
    return arr[ys][:, xs]


def backward_coords_to_gridsample(
    src_u: np.ndarray,
    src_v: np.ndarray,
    valid: np.ndarray,
    src_h: int,
    src_w: int,
    out_h: int | None = None,
    out_w: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert exo source coords into an ``F.grid_sample`` grid.

    Coordinates are normalized to ``[-1, 1]`` with the ``align_corners=False``
    convention (``g = (p + 0.5) / size * 2 - 1``). Invalid cells are sent to
    ``-2`` so that ``grid_sample(..., padding_mode="zeros")`` returns 0 there.

    Args:
        src_u, src_v, valid: outputs of :func:`zbuffer_backward_grid` (at the
            square render resolution).
        src_h, src_w: resolution the source coords are expressed in (the exo
            Pi3X pixel grid). Normalization is resolution-independent, so the
            same grid samples an exo *latent* of any size covering the same FOV.
        out_h, out_w: optional target grid size (e.g. the ego latent grid);
            nearest-resized when different from the input.

    Returns:
        ``grid`` float32 ``[out_h, out_w, 2]`` ordered ``(x, y)`` for
        ``F.grid_sample``, and a bool ``valid`` mask ``[out_h, out_w]``.
    """
    su, sv, va = src_u, src_v, valid
    if out_h is not None and out_w is not None and (out_h, out_w) != su.shape:
        su = _nearest_resize(su, out_h, out_w)
        sv = _nearest_resize(sv, out_h, out_w)
        va = _nearest_resize(va.astype(np.float32), out_h, out_w) > 0.5

    gx = (su.astype(np.float32) + 0.5) / float(src_w) * 2.0 - 1.0
    gy = (sv.astype(np.float32) + 0.5) / float(src_h) * 2.0 - 1.0
    gx = np.where(va, gx, -2.0)
    gy = np.where(va, gy, -2.0)
    grid = np.stack([gx, gy], axis=-1).astype(np.float32)
    return grid, va


def apply_warped_latent(exo_content, grid, *, mode: str = "bilinear"):
    """Bilinearly sample ``exo_content`` with a backward ``grid``.

    Args:
        exo_content: ``[B, C, H, W]`` torch tensor (clean exo RGB or VAE latent
            of a single frame).
        grid: ``[out_h, out_w, 2]`` numpy/torch grid from
            :func:`backward_coords_to_gridsample`.
        mode: ``grid_sample`` interpolation mode.

    Returns:
        ``[B, C, out_h, out_w]`` warped content (zeros at holes).
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is required for apply_warped_latent")
    if not torch.is_tensor(grid):
        grid = torch.from_numpy(np.ascontiguousarray(grid))
    grid = grid.to(device=exo_content.device, dtype=exo_content.dtype)
    g = grid.unsqueeze(0).expand(exo_content.shape[0], -1, -1, -1)
    return F.grid_sample(
        exo_content, g, mode=mode, padding_mode="zeros", align_corners=False
    )


def apply_warped_latent_video(exo_latent, grids, *, mode: str = "bilinear"):
    """Warp a clean exo *latent video* into the ego view, frame by frame.

    This is the Level-2 Warped-Latent op: ``warp_latents[:, :, t] =
    grid_sample(exo_latent[:, :, t], grids[t])``. The grid_sample happens in
    VAE-latent space (after encoding clean exo), so no splatted RGB ever reaches
    the VAE and holes are filled by the model rather than by paint.

    Args:
        exo_latent: ``[B, C, T, H, W]`` VAE latents of the clean exo chunk.
        grids: length-``T`` sequence of ``[H, W, 2]`` grids (one per latent
            frame) from :func:`backward_coords_to_gridsample`, already resized
            to the latent grid ``(H, W)``.
        mode: grid_sample interpolation.

    Returns:
        ``[B, C, T, H, W]`` warped latents (zeros at holes).
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is required for apply_warped_latent_video")
    b, c, t, h, w = exo_latent.shape
    if len(grids) != t:
        raise ValueError(f"expected {t} grids (one per latent frame); got {len(grids)}")
    out_frames = []
    for ti in range(t):
        frame = exo_latent[:, :, ti]  # [B, C, H, W]
        out_frames.append(apply_warped_latent(frame, grids[ti], mode=mode))
    return torch.stack(out_frames, dim=2)  # [B, C, T, H, W]
