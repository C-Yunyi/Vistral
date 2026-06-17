"""
EgoLatentMemory: inference-time rolling bank of past generated ego latents.

After each chunk, the caller stores the generated latent (from pipe_state["last_latents"])
together with the ego camera forward direction.  Before the next chunk, the caller
retrieves the most similar past chunk by viewing-direction cosine similarity and injects
it into pipe_state["online_memory_latents"], which _build_histories_for_step picks up
to override latents_history_long.

Training counterpart: sample_case() in exo_ego_data.py samples a past ego chunk from
the precomputed mem_npy windows and returns it as case["memory_frames"], which
prepare_exo_ego_item() VAE-encodes and passes to make_histories(memory_latents=...).
"""
from __future__ import annotations

import random
from typing import Optional

import numpy as np
import torch


class EgoLatentMemory:
    """Rolling memory bank of past generated ego latents, indexed by camera orientation.

    Args:
        max_keyframes:   Maximum number of past chunks to store (FIFO eviction).
        min_gap_chunks:  Minimum chunk-index gap between current and candidate.
        top_k:           Sample uniformly from this many top-similarity candidates.
        sim_threshold:   If best cosine similarity < this, drop with ``drop_prob``.
        drop_prob:       Probability of returning None when similarity is below threshold.
    """

    def __init__(
        self,
        max_keyframes: int = 8,
        min_gap_chunks: int = 2,
        top_k: int = 3,
        sim_threshold: float = 0.5,
        drop_prob: float = 0.1,
    ):
        self.max_keyframes = max_keyframes
        self.min_gap_chunks = min_gap_chunks
        self.top_k = top_k
        self.sim_threshold = sim_threshold
        self.drop_prob = drop_prob
        # Each entry: {"fwd": np.ndarray[3], "latent": cpu tensor, "chunk_idx": int}
        self._entries: list[dict] = []

    def add_chunk(
        self,
        latent_cpu: torch.Tensor,
        T_world_ego_mid: np.ndarray,
        chunk_idx: int,
    ) -> None:
        """Store the latent and forward direction for the just-generated chunk."""
        fwd = T_world_ego_mid[:3, 2].copy().astype(np.float32)
        norm = float(np.linalg.norm(fwd))
        if norm > 1e-6:
            fwd = fwd / norm
        self._entries.append({
            "fwd": fwd,
            "latent": latent_cpu.detach().cpu(),
            "chunk_idx": int(chunk_idx),
        })
        if len(self._entries) > self.max_keyframes:
            self._entries.pop(0)

    def retrieve(
        self,
        T_world_ego_cur: np.ndarray,
        current_chunk_idx: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Return the latent of the most similar qualifying past chunk, or None.

        A candidate qualifies when its chunk_idx gap >= min_gap_chunks.  Among
        qualifying candidates the top_k most similar are selected, and one is
        chosen uniformly at random (training-style diversity at test time).
        """
        if not self._entries:
            return None

        fwd_cur = T_world_ego_cur[:3, 2].astype(np.float32)
        norm = float(np.linalg.norm(fwd_cur))
        if norm > 1e-6:
            fwd_cur = fwd_cur / norm

        candidates: list[tuple[float, dict]] = []
        for entry in self._entries:
            gap = current_chunk_idx - entry["chunk_idx"]
            if gap < self.min_gap_chunks:
                continue
            sim = float(np.dot(fwd_cur, entry["fwd"]))
            candidates.append((sim, entry))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_sim = candidates[0][0]

        if best_sim < self.sim_threshold and random.random() < self.drop_prob:
            return None

        top_pool = candidates[: self.top_k]
        _, chosen = random.choice(top_pool)
        return chosen["latent"].to(device)

    @property
    def num_stored(self) -> int:
        return len(self._entries)
