"""Exo-as-Appearance-Reference via decoupled cross-attention (Section 14, Route B).

Position-free, content-based injection of the *complete* raw-exo latent as an
appearance bank. The ego (denoising) query attends to exo key/value through the
EXISTING attn2 (text cross-attention) weights plus a small LoRA delta, with a
zero-initialised scale so the model starts identical to the base and learns to
use exo. No RoPE on exo (pure content matching), unlike dual_stream/7b2d which
share target positions and force a (mediocre) geometric correspondence.

Trainable footprint = per-block {k_lora, v_lora, scale}; base model frozen.
Exo tokens are produced by REUSING the model's own patch_embedding (no new
encoder) + parameter-free spatial pooling (no resampler params).

This file is additive: it installs a custom AttnProcessor onto each block's
attn2 at runtime. The remaining wiring (pass `exo_hidden_states` via
`attention_kwargs` from the pipeline each chunk; register these params in the
training optimizer / checkpoint) lives in the pipeline + train script.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from helios.diffusers_version.transformer_helios_diffusers import apply_rotary_emb_transposed


# ---------------------------------------------------------------------------
# Exo encoder: reuse the model's patch_embedding, then parameter-free pool.
# ---------------------------------------------------------------------------
@torch.no_grad()
def pool_exo_tokens(exo_latent, patch_embedding, pool_thw=(9, 8, 8)):
    """exo VAE latent -> hidden-dim tokens via the model's own patch_embedding.

    Args:
        exo_latent: [B, C(=in_channels), T_lat, H_lat, W_lat] float
        patch_embedding: the transformer's nn.Conv3d(in_channels, inner_dim, patch)
        pool_thw: target (t, h, w) after adaptive avg-pool (parameter-free)
    Returns:
        exo_tokens: [B, t*h*w, inner_dim]
    """
    w = patch_embedding.weight
    feat = patch_embedding(exo_latent.to(dtype=w.dtype, device=w.device))  # [B, D, T', H', W']
    feat = F.adaptive_avg_pool3d(feat, pool_thw)                            # [B, D, t, h, w]
    B, D = feat.shape[:2]
    return feat.flatten(2).transpose(1, 2).contiguous()                    # [B, t*h*w, D]


@torch.no_grad()
def embed_exo_tokens(exo_latent, patch_embedding):
    """Warped-RoPE variant: patch-embed exo with NO pooling, keep the full token
    grid so each token has a well-defined (t', h', w') the caller can map to an
    ego-projected RoPE position. Pooling is unnecessary once tokens carry
    positions (that was the whole reason pooling existed — positionless tokens
    cannot place detail). See exo_ref_warprope.md / [[true-mosaic-mem-b4]].

    Returns:
        exo_tokens: [B, T'*H'*W', D]
        grid_thw:   (T', H', W') token-grid dims (for building positions)
    """
    w = patch_embedding.weight
    feat = patch_embedding(exo_latent.to(dtype=w.dtype, device=w.device))  # [B, D, T', H', W']
    B, D, Tg, Hg, Wg = feat.shape
    return feat.flatten(2).transpose(1, 2).contiguous(), (Tg, Hg, Wg)      # [B, N, D]


# ---------------------------------------------------------------------------
# Low-rank delta (zero-init up -> starts as a no-op on top of the base proj).
# ---------------------------------------------------------------------------
class _LoRADelta(nn.Module):
    def __init__(self, in_dim, out_dim, rank=16, alpha=None):
        super().__init__()
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        self.scaling = (alpha or rank) / rank
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)  # start as zero delta

    def forward(self, x):
        return self.up(self.down(x)) * self.scaling


# ---------------------------------------------------------------------------
# Processor: text cross-attn (base) + exo cross-attn (reuse to_k/to_v + LoRA).
# ---------------------------------------------------------------------------
class ExoRefAttnProcessor(nn.Module):
    """Wraps the base attn2 processor; adds a position-free exo cross-attention.

    out = base_text_attn(Q, K_text, V_text)  +  scale * exo_attn(Q, K_exo, V_exo)
    where K_exo = to_k(exo) + k_lora(exo), V_exo = to_v(exo) + v_lora(exo),
    Q reuses attn.to_q(hidden_states). scale is a learnable scalar init 0.
    """

    def __init__(self, base_processor, dim, rank=16, scale_init=0.0):
        super().__init__()
        self.base = base_processor                       # original HeliosAttnProcessor (no params)
        self.k_lora = _LoRADelta(dim, dim, rank=rank)
        self.v_lora = _LoRADelta(dim, dim, rank=rank)
        # scale_init>0 gives exo a non-zero voice from the start (helps it escape the
        # zero-saddle when combined with --warp_dropout + --exo_ref_no_wd).
        self.scale = nn.Parameter(torch.full((1,), float(scale_init)))

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, rotary_emb=None, *args, **kwargs):
        # 1) base text cross-attention (unchanged)
        text_out = self.base(attn, hidden_states, encoder_hidden_states,
                             attention_mask, rotary_emb, *args, **kwargs)

        exo = kwargs.get("exo_hidden_states", None)
        if exo is None:
            return text_out

        # 2) exo cross-attention. Reuse base proj + LoRA.
        #    Positionless (pooled) mode: no rope -> pure content matching.
        #    Warped-RoPE mode: caller supplies exo_ref_q_rope (ego-target rope) and
        #    exo_ref_k_rope (exo tokens at their ego-projected positions); the
        #    cross-attention then becomes geometry-aware, so exo detail lands at the
        #    right ego location and pooling is unnecessary. [[true-mosaic-mem-b4]]
        exo = exo.to(dtype=hidden_states.dtype, device=hidden_states.device)
        q_rope = kwargs.get("exo_ref_q_rope", None)
        k_rope = kwargs.get("exo_ref_k_rope", None)
        h = attn.heads
        B, Nq, _ = hidden_states.shape
        Nk = exo.shape[1]

        q = attn.norm_q(attn.to_q(hidden_states))
        k = attn.norm_k(attn.to_k(exo) + self.k_lora(exo))
        v = attn.to_v(exo) + self.v_lora(exo)

        dh = q.shape[-1] // h
        # [B, N, h, dh] layout for rope (apply_rotary_emb_transposed broadcasts over heads).
        q = q.view(B, Nq, h, dh)
        k = k.view(B, Nk, h, dh)
        v = v.view(B, Nk, h, dh)
        if q_rope is not None and k_rope is not None:
            q = apply_rotary_emb_transposed(q, q_rope.to(q.dtype))
            k = apply_rotary_emb_transposed(k, k_rope.to(k.dtype))
        q = q.transpose(1, 2)   # [B, h, Nq, dh]
        k = k.transpose(1, 2)   # [B, h, Nk, dh]
        v = v.transpose(1, 2)
        exo_out = F.scaled_dot_product_attention(q, k, v)
        exo_out = exo_out.transpose(1, 2).reshape(B, Nq, h * dh)
        exo_out = attn.to_out[0](exo_out)

        return text_out + self.scale.to(text_out.dtype) * exo_out


# ---------------------------------------------------------------------------
# Install onto every block's attn2; freeze base, return trainable params.
# ---------------------------------------------------------------------------
def install_exo_ref(transformer, rank=16, scale_init=0.0):
    """Replace each block.attn2 processor with ExoRefAttnProcessor.

    Returns the list of newly-added trainable parameters (k_lora/v_lora/scale)
    so the train script can hand them to the optimizer and checkpoint them.
    Base weights are NOT touched here (caller decides freezing).
    """
    new_params = []
    procs = []
    for block in transformer.blocks:
        attn2 = block.attn2
        dim = attn2.to_q.in_features
        ref_w = attn2.to_q.weight
        proc = ExoRefAttnProcessor(attn2.processor, dim=dim, rank=rank, scale_init=scale_init)
        proc.to(device=ref_w.device, dtype=ref_w.dtype)
        attn2.set_processor(proc)
        # keep the processor module reachable for param collection / state_dict
        attn2.exo_ref = proc
        procs.append(proc)
        new_params += list(proc.k_lora.parameters()) + list(proc.v_lora.parameters()) + [proc.scale]
    return new_params, procs


def exo_ref_state_dict(transformer):
    """Collect only the exo-ref params for a small standalone checkpoint."""
    sd = {}
    for i, block in enumerate(transformer.blocks):
        proc = getattr(block.attn2, "exo_ref", None)
        if proc is not None:
            for k, v in proc.state_dict().items():
                if k.startswith("base"):
                    continue
                sd[f"blocks.{i}.attn2.exo_ref.{k}"] = v.detach().cpu()
    return sd
