"""Neocortex slow-weight backbone blocks: RMSNorm + RoPE + GQA + SwiGLU FFN.

Uses pure standard PyTorch tensor ops (F.scaled_dot_product_attention) so ROCm,
Ascend NPU, CUDA, and CPU automatically dispatch to native fused kernels.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.plastic_adapter import PlasticLoRALinear


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) with dynamic cos/sin table caching."""

    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos_cache: torch.Tensor | None = None
        self._sin_cache: torch.Tensor | None = None
        self._cache_len: int = 0

    def _ensure_cache(self, needed: int, device: torch.device, dtype: torch.dtype) -> None:
        if (
            self._cos_cache is not None
            and self._sin_cache is not None
            and self._cache_len >= needed
            and self._cos_cache.device == device
            and self._cos_cache.dtype == dtype
        ):
            return
        alloc_len = max(512, needed)
        positions = torch.arange(alloc_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos_cache = emb.cos().to(dtype)[None, None, :, :]
        self._sin_cache = emb.sin().to(dtype)[None, None, :, :]
        self._cache_len = alloc_len

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end = offset + seq_len
        self._ensure_cache(end, device, dtype)
        assert self._cos_cache is not None and self._sin_cache is not None
        return self._cos_cache[:, :, offset:end, :], self._sin_cache[:, :, offset:end, :]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention with RoPE and Awake-phase Plastic LoRA hooks."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        rope_theta: float = 10000.0,
        dropout: float = 0.0,
        plastic_rank: int = 16,
        plastic_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_repeat = n_heads // n_kv_heads
        self.dropout = dropout

        self.q_proj = PlasticLoRALinear(d_model, n_heads * self.head_dim, rank=plastic_rank, alpha=plastic_alpha)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = PlasticLoRALinear(d_model, n_kv_heads * self.head_dim, rank=plastic_rank, alpha=plastic_alpha)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, theta=rope_theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(seq_len, x.device, q.dtype)
        q, k = apply_rope(q, k, cos, sin)

        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(attn_out)

    def forward_with_cache(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, int] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, int]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        is_static = past_kv is not None and len(past_kv) == 3
        if is_static:
            k_buf, v_buf, cur_len = past_kv  # type: ignore[misc]
            offset = cur_len
        else:
            offset = past_kv[0].shape[2] if past_kv is not None else 0

        cos, sin = self.rope(seq_len, x.device, q.dtype, offset=offset)
        q, k = apply_rope(q, k, cos, sin)

        if is_static:
            k_buf, v_buf, cur_len = past_kv  # type: ignore[misc]
            new_len = cur_len + seq_len
            k_buf[:, :, cur_len:new_len, :] = k
            v_buf[:, :, cur_len:new_len, :] = v
            k_all = k_buf[:, :, :new_len, :]
            v_all = v_buf[:, :, :new_len, :]
            new_kv: tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, int] = (k_buf, v_buf, new_len)
            is_causal_attn = (cur_len == 0 and seq_len > 1)
        else:
            if past_kv is not None:
                k_all = torch.cat([past_kv[0], k], dim=2)
                v_all = torch.cat([past_kv[1], v], dim=2)
            else:
                k_all, v_all = k, v
            new_kv = (k_all, v_all)
            is_causal_attn = (past_kv is None and seq_len > 1)

        if self.kv_repeat > 1:
            try:
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k_all,
                    v_all,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=is_causal_attn,
                    enable_gqa=True,
                )
            except TypeError:
                k_attn = k_all.repeat_interleave(self.kv_repeat, dim=1)
                v_attn = v_all.repeat_interleave(self.kv_repeat, dim=1)
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k_attn,
                    v_attn,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=is_causal_attn,
                )
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=is_causal_attn,
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(attn_out), new_kv


class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward network for slow-weight semantic storage."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SlowTransformerBlock(nn.Module):
    """Neocortex slow-weight layer: Pre-RMSNorm GQA + Pre-RMSNorm SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_hidden_dim: int,
        rope_theta: float = 10000.0,
        dropout: float = 0.0,
        plastic_rank: int = 16,
        plastic_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = GroupedQueryAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            rope_theta=rope_theta,
            dropout=dropout,
            plastic_rank=plastic_rank,
            plastic_alpha=plastic_alpha,
        )
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, ffn_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

    def forward_with_cache(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, int] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, int]]:
        attn_out, new_kv = self.attn.forward_with_cache(self.norm1(x), past_kv=past_kv)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_kv
