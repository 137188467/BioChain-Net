"""Differentiable Local Byte Patch Encoder and Strictly Causal Local Byte Decoder.

Compresses raw UTF-8 byte embeddings [B, T, D] into higher-density semantic patches
[B, ceil(T / P), D] for the slow/fast backbone, then reconstructs strictly causal
per-byte logits [B, T, 264] with zero future-byte leakage.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.utf8_patcher import compute_utf8_boundary_plan


class CausalByteConv1d(nn.Module):
    """Strictly causal 1D convolution over byte sequences [B, T, D]."""

    def __init__(self, d_model: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            groups=d_model,
            bias=False,
        )
        self.pointwise = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exact algebraic depthwise causal conv1d over [B, T, D] using standard elementwise ops
        # (avoids MIOpen dynamic-length kernel recompilation while preserving exact weights & math).
        seq_len = x.shape[1]
        w = self.depthwise.weight.squeeze(1)  # [D, K]
        h = F.pad(x, (0, 0, self.kernel_size - 1, 0))  # [B, T + K - 1, D]
        out = h[:, 0:seq_len, :] * w[:, 0]
        for k in range(1, self.kernel_size):
            out = out + h[:, k : k + seq_len, :] * w[:, k]
        return self.pointwise(F.silu(out))

    def forward_with_cache(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact causal depthwise conv1d with (kernel_size - 1) sliding window state."""
        seq_len = x.shape[1]
        pad_k = self.kernel_size - 1
        w = self.depthwise.weight.squeeze(1)  # [D, K]
        if seq_len == 1 and conv_state is not None and self.kernel_size == 3:
            out = conv_state[:, 0:1, :] * w[:, 0] + conv_state[:, 1:2, :] * w[:, 1] + x * w[:, 2]
            new_state = torch.cat([conv_state[:, 1:2, :], x], dim=1)
            return self.pointwise(F.silu(out)), new_state
        if conv_state is None:
            h = F.pad(x, (0, 0, pad_k, 0))
        else:
            h = torch.cat([conv_state, x], dim=1)
        out = h[:, 0:seq_len, :] * w[:, 0]
        for k in range(1, self.kernel_size):
            out = out + h[:, k : k + seq_len, :] * w[:, k]
        new_state = h[:, -pad_k:, :].contiguous()
        return self.pointwise(F.silu(out)), new_state


class LocalPatchEncoder(nn.Module):
    """Encodes raw UTF-8 byte IDs [B, T] into causal byte features and patch tokens."""

    def __init__(self, vocab_size: int, d_model: int, patch_size: int = 2) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.patch_size = patch_size

        self.byte_embedding = nn.Embedding(vocab_size, d_model)
        self.local_conv = CausalByteConv1d(d_model, kernel_size=3)
        self.local_norm = nn.RMSNorm(d_model)
        self.patch_proj = nn.Linear(d_model * patch_size, d_model, bias=False)
        self.patch_norm = nn.RMSNorm(d_model)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (patch_states [B, N_p, D], causal_byte_states [B, T, D])."""
        bsz, seq_len = token_ids.shape
        byte_emb = self.byte_embedding(token_ids)
        byte_hidden = self.local_norm(byte_emb + self.local_conv(byte_emb))

        p = self.patch_size
        rem = seq_len % p
        if rem != 0:
            pad_len = p - rem
            padded = F.pad(byte_hidden, (0, 0, 0, pad_len))
        else:
            padded = byte_hidden

        n_patches = padded.shape[1] // p
        grouped = padded.reshape(bsz, n_patches, p * self.d_model)
        patches = self.patch_norm(self.patch_proj(grouped))
        return patches, byte_hidden

    def forward_boundary(
        self,
        token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """UTF-8 boundary-aware patching: returns (patches [B, N_p, D], byte_hidden [B, T, D], cidx [B, T], offset [B, T])."""
        bsz, seq_len = token_ids.shape
        byte_emb = self.byte_embedding(token_ids)
        byte_hidden = self.local_norm(byte_emb + self.local_conv(byte_emb))

        patch_id, offset_in_patch, closes_at_t, _ = compute_utf8_boundary_plan(
            token_ids, max_ascii_patch=self.patch_size
        )
        n_patches = int(patch_id[:, -1].amax()) + 1 if seq_len > 0 else 0
        slots = byte_hidden.new_zeros((bsz, n_patches, self.patch_size, self.d_model))
        if seq_len > 0:
            flat_idx = (patch_id * self.patch_size + offset_in_patch).unsqueeze(-1).expand(-1, -1, self.d_model)
            slots.view(bsz, n_patches * self.patch_size, self.d_model).scatter_(1, flat_idx, byte_hidden)
        grouped = slots.view(bsz, n_patches, self.patch_size * self.d_model)
        patches = self.patch_norm(self.patch_proj(grouped))
        cidx = patch_id + closes_at_t.long()
        return patches, byte_hidden, cidx, offset_in_patch


class LocalByteDecoder(nn.Module):
    """Fuses strictly completed backbone patch summaries with causal byte features."""

    def __init__(self, vocab_size: int, d_model: int, patch_size: int = 2) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.patch_size = patch_size

        self.bos_patch = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_in_patch = nn.Embedding(patch_size, d_model)
        self.fuse_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.refine_conv = CausalByteConv1d(d_model, kernel_size=3)
        self.out_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        patch_hidden: torch.Tensor,
        byte_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Predict strictly causal next-byte logits [B, T, vocab_size].

        At byte index t (predicting t + 1), the latest completed patch covering
        only bytes <= t is index ((t + 1) // patch_size) - 1. When < 0, uses
        the learned BOS patch vector so zero future bytes can ever leak.
        """
        bsz, seq_len, _ = byte_hidden.shape
        device = byte_hidden.device
        p = self.patch_size

        # Prepend learned BOS patch at index 0 -> shifted_patches[:, k] corresponds to patch k-1
        bos = self.bos_patch.expand(bsz, 1, self.d_model).to(patch_hidden.dtype)
        shifted_patches = torch.cat([bos, patch_hidden], dim=1)

        byte_positions = torch.arange(seq_len, device=device, dtype=torch.long)
        # Index into shifted_patches: 0 -> bos_patch, 1 -> patch 0 (bytes 0..p-1), etc.
        completed_patch_idx = torch.clamp((byte_positions + 1) // p, max=shifted_patches.shape[1] - 1)
        aligned_patch = shifted_patches.index_select(dim=1, index=completed_patch_idx)

        in_patch_offset = byte_positions % p
        aligned_patch = aligned_patch + self.pos_in_patch(in_patch_offset).unsqueeze(0)

        fused = self.fuse_proj(torch.cat([byte_hidden, aligned_patch], dim=-1))
        refined = self.out_norm(fused + self.refine_conv(fused))
        return self.lm_head(refined)

    def forward_boundary(
        self,
        patch_hidden: torch.Tensor,
        byte_hidden: torch.Tensor,
        cidx: torch.Tensor,
        offset_in_patch: torch.Tensor,
    ) -> torch.Tensor:
        """Strictly causal boundary-aware byte decoding using per-sample closed patch indices."""
        bsz = byte_hidden.shape[0]
        bos = self.bos_patch.expand(bsz, 1, self.d_model).to(patch_hidden.dtype)
        shifted_patches = torch.cat([bos, patch_hidden], dim=1)
        aligned_patch = shifted_patches.gather(1, cidx.unsqueeze(-1).expand(-1, -1, self.d_model))
        aligned_patch = aligned_patch + self.pos_in_patch(offset_in_patch)
        fused = self.fuse_proj(torch.cat([byte_hidden, aligned_patch], dim=-1))
        refined = self.out_norm(fused + self.refine_conv(fused))
        return self.lm_head(refined)
