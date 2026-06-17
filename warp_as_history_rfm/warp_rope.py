"""Plan B (MosaicMem-style Warped RoPE) helpers.

This module is the "name list" producer/transporter for the Warped-RoPE hook
added to the diffusers transformer in
``helios/diffusers_version/transformer_helios_diffusers.py``
(``HeliosTransformer3DModel._maybe_apply_warp_rope_history``).

Two jobs (see PlanB_WarpedRoPE.md):

* **B3 (geometry):** :func:`build_warp_rope_positions` turns a per-token
  ``(t, y, x)`` displacement of memory tokens into the absolute position
  tensor ``[B, 3, T, H, W]`` the transformer hook consumes. With no
  displacement it reproduces the *canonical* meshgrid exactly, so feeding it
  through the hook is a bit-for-bit no-op.

* **B2 (transport):** :func:`merge_warp_rope_attention_kwargs` injects the
  positions / validity / strength tensors into the ``attention_kwargs`` dict
  that the pipeline already threads end-to-end into the transformer.

Nothing here changes behaviour unless a caller supplies a positions tensor.
"""
from __future__ import annotations

import torch

# Keys the transformer hook reads out of ``attention_kwargs`` for each slot.
WARP_ROPE_SLOTS = ("short", "mid", "long")


def _slot_keys(slot: str) -> tuple[str, str, str]:
    if slot not in WARP_ROPE_SLOTS:
        raise ValueError(f"unknown warp-rope slot {slot!r}; expected one of {WARP_ROPE_SLOTS}")
    return (
        f"warp_rope_{slot}_positions",
        f"warp_rope_{slot}_valid",
        f"warp_rope_{slot}_strength",
    )


def build_warp_rope_positions(
    frame_indices: torch.Tensor,
    height: int,
    width: int,
    *,
    delta: torch.Tensor | None = None,
    delta_t: torch.Tensor | None = None,
    delta_y: torch.Tensor | None = None,
    delta_x: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the absolute ``[B, 3, T, H, W]`` warped-RoPE positions tensor.

    Channels are ordered ``(t, y, x)`` to match the transformer hook. The
    canonical grid is ``t = frame_indices`` (broadcast over space), ``y`` the
    row meshgrid and ``x`` the column meshgrid — i.e. identical to what
    ``HeliosRotaryPosEmbed.forward`` builds internally. Optional displacements
    are *added* to the canonical grid; supply either a stacked ``delta`` of
    shape ``[B, 3, T, H, W]`` or the per-channel ``delta_t/y/x`` of shape
    ``[B, T, H, W]``.

    Args:
        frame_indices: ``[B, T]`` temporal indices of the memory slot (the same
            tensor passed as ``indices_latents_history_*`` to the transformer).
        height, width: spatial size of the memory token grid (post patch-embed,
            i.e. the ``H1, W1`` the hook sees).
        delta: optional ``[B, 3, T, H, W]`` displacement added to ``(t, y, x)``.
        delta_t, delta_y, delta_x: optional per-channel ``[B, T, H, W]``
            displacements (mutually exclusive with ``delta``).
        device: target device (defaults to ``frame_indices.device``).
        dtype: output dtype.

    Returns:
        ``[B, 3, T, H, W]`` float positions tensor.
    """
    if frame_indices.ndim != 2:
        raise ValueError(f"frame_indices must be [B, T]; got {tuple(frame_indices.shape)}")
    if delta is not None and any(d is not None for d in (delta_t, delta_y, delta_x)):
        raise ValueError("pass either `delta` or the per-channel `delta_t/y/x`, not both")

    device = torch.device(device) if device is not None else frame_indices.device
    batch_size, num_frames = frame_indices.shape

    base_t = frame_indices.to(device=device, dtype=dtype)[:, :, None, None].expand(
        batch_size, num_frames, height, width
    )
    grid_y = torch.arange(height, device=device, dtype=dtype)
    grid_x = torch.arange(width, device=device, dtype=dtype)
    mesh_y, mesh_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
    base_y = mesh_y[None, None].expand(batch_size, num_frames, -1, -1)
    base_x = mesh_x[None, None].expand(batch_size, num_frames, -1, -1)

    positions = torch.stack([base_t, base_y, base_x], dim=1).contiguous()  # [B, 3, T, H, W]

    if delta is not None:
        positions = positions + delta.to(device=device, dtype=dtype)
    elif any(d is not None for d in (delta_t, delta_y, delta_x)):
        for ch, d in enumerate((delta_t, delta_y, delta_x)):
            if d is not None:
                positions[:, ch] = positions[:, ch] + d.to(device=device, dtype=dtype)

    return positions


def merge_warp_rope_attention_kwargs(
    attention_kwargs: dict | None,
    *,
    positions: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    strength: float | None = None,
    slot: str = "short",
) -> dict | None:
    """Return a copy of ``attention_kwargs`` with warped-RoPE keys for ``slot``.

    No-op (returns the input unchanged) when ``positions is None`` so the
    default code path is untouched. Never mutates the caller's dict.
    """
    if positions is None:
        return attention_kwargs
    pos_key, valid_key, strength_key = _slot_keys(slot)
    merged = dict(attention_kwargs) if attention_kwargs else {}
    merged[pos_key] = positions
    if valid is not None:
        merged[valid_key] = valid
    if strength is not None:
        merged[strength_key] = strength
    return merged
