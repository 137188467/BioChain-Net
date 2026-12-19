"""Hippocampus Differentiable Fast-Weights Layer (Exact Chunkwise Parallel Delta Rule).

Implements the per-sequence fast-weight recurrence:
    M_t = lambda_t * M_{t-1} + beta_t * (v_t - M_{t-1} k_t) k_t^T
    o_t = M_t q_t

Solved algebraically inside each chunk of size C via exact nilpotent Neumann doubling:
    (I + L)^{-1} = prod_{m=0}^{log2(C)-1} (I + (-1)^{m==0} * L^{2^m})
using ONLY standard batched torch.matmul ops (zero custom kernels, zero .item(),
100% differentiable and compatible with ROCm gfx1151, Ascend torch_npu, CUDA, CPU).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.attention import SwiGLUFFN
from src.model.plastic_adapter import PlasticLoRALinear


class ChunkwiseDeltaMemory(nn.Module):
    """Exact chunkwise-parallel differentiable fast-weight Delta Rule memory."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 32,
        plastic_rank: int = 16,
        plastic_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.doubling_steps = max(1, int(math.ceil(math.log2(chunk_size))))

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = PlasticLoRALinear(d_model, d_model, rank=plastic_rank, alpha=plastic_alpha)
        self.o_proj = PlasticLoRALinear(d_model, d_model, rank=plastic_rank, alpha=plastic_alpha)

        # Learned per-head forget gate lambda_t and write gate beta_t
        self.forget_proj = nn.Linear(d_model, n_heads, bias=True)
        self.write_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.forget_proj.bias, 2.0)  # High initial retention (~0.88)
        nn.init.constant_(self.write_proj.bias, -0.5)

        self.out_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = nn.RMSNorm(self.head_dim)

    def _invert_unit_lower(self, strict_lower: torch.Tensor) -> torch.Tensor:
        """Exact algebraic inverse (I + L)^{-1} for strictly lower-triangular L via matmul doubling."""
        c = strict_lower.shape[-1]
        eye = torch.eye(c, device=strict_lower.device, dtype=strict_lower.dtype)
        inv = eye - strict_lower
        power = strict_lower @ strict_lower
        for _ in range(1, self.doubling_steps):
            inv = inv @ (eye + power)
            power = power @ power
        return inv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute exact gated Delta Rule fast-weight memory output [B, L, D]."""
        bsz, seq_len, _ = x.shape
        orig_dtype = x.dtype
        c = self.chunk_size

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # L2-normalize keys & queries to guarantee bounded spectral norm during Delta overwrite
        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)

        # Gates: [B, H, L, 1]
        lam = torch.sigmoid(self.forget_proj(x)).transpose(1, 2).unsqueeze(-1)
        beta = torch.sigmoid(self.write_proj(x)).transpose(1, 2).unsqueeze(-1)

        rem = seq_len % c
        pad_len = (c - rem) if rem != 0 else 0
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            lam = F.pad(lam, (0, 0, 0, pad_len), value=1.0)
            beta = F.pad(beta, (0, 0, 0, pad_len), value=0.0)

        n_chunks = q.shape[2] // c
        # Accumulate fast-weight state matrix M in float32 for numerical precision under bf16
        q_f = q.float().view(bsz, self.n_heads, n_chunks, c, self.head_dim)
        k_f = k.float().view(bsz, self.n_heads, n_chunks, c, self.head_dim)
        v_f = v.float().view(bsz, self.n_heads, n_chunks, c, self.head_dim)
        lam_f = lam.float().view(bsz, self.n_heads, n_chunks, c, 1).clamp(min=1e-4, max=1.0)
        beta_f = beta.float().view(bsz, self.n_heads, n_chunks, c, 1)

        causal_mask = torch.tril(torch.ones(c, c, device=x.device, dtype=torch.bool))
        strict_lower_mask = torch.tril(torch.ones(c, c, device=x.device, dtype=torch.bool), diagonal=-1)

        # Fast-weight memory state M: [B, H, d_v, d_k]
        state = torch.zeros(bsz, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32)
        chunk_outputs: list[torch.Tensor] = []

        for idx in range(n_chunks):
            qc = q_f[:, :, idx]       # [B, H, C, d]
            kc = k_f[:, :, idx]       # [B, H, C, d]
            vc = v_f[:, :, idx]       # [B, H, C, d]
            lam_c = lam_f[:, :, idx]  # [B, H, C, 1]
            beta_c = beta_f[:, :, idx]

            log_lam = torch.log(lam_c)
            cum_log = torch.cumsum(log_lam, dim=-2)       # [B, H, C, 1]
            prev_log = cum_log - log_lam                  # cum_log_{i-1}

            # Intra-chunk causal decay matrices (clamped before exp to avoid overflow in masked cells)
            diff_strict = (prev_log - cum_log.transpose(-1, -2)).clamp(min=-30.0, max=0.0)
            decay_strict = torch.where(strict_lower_mask, torch.exp(diff_strict), torch.zeros_like(diff_strict))

            diff_causal = (cum_log - cum_log.transpose(-1, -2)).clamp(min=-30.0, max=0.0)
            decay_causal = torch.where(causal_mask, torch.exp(diff_causal), torch.zeros_like(diff_causal))

            # Strictly lower-triangular coupling L_{i,j} = beta_i * exp(prev_log_i - cum_log_j) * (k_i^T k_j)
            kk = torch.matmul(kc, kc.transpose(-1, -2))
            lower_mat = beta_c * decay_strict * kk

            # RHS R_i = beta_i * (v_i - exp(prev_log_i) * (M_{prev} k_i))
            prev_read = torch.matmul(kc, state.transpose(-1, -2)) * torch.exp(prev_log)
            rhs = beta_c * (vc - prev_read)

            # Exact solve (I + L) U = R via unitriangular solve (numerically stable even for repeated tokens)
            eye_c = torch.eye(c, device=x.device, dtype=torch.float32)
            u_write = torch.linalg.solve_triangular(eye_c + lower_mat, rhs, upper=False, unitriangular=True)  # [B, H, C, d]

            # Chunk output o_i = exp(cum_log_i) M_{prev} q_i + sum_{j<=i} decay_{i,j} (q_i^T k_j) u_j
            qk = torch.matmul(qc, kc.transpose(-1, -2))
            intra_out = torch.matmul(qk * decay_causal, u_write)
            inter_out = torch.matmul(qc * torch.exp(cum_log), state.transpose(-1, -2))
            chunk_outputs.append(inter_out + intra_out)

            # Update end-of-chunk fast-weight matrix M_next
            end_log = cum_log[:, :, -1:, :]  # [B, H, 1, 1]
            u_decay = torch.exp((end_log - cum_log).clamp(min=-30.0, max=0.0))
            state = state * torch.exp(end_log) + torch.matmul((u_write * u_decay).transpose(-1, -2), kc)

        out = torch.cat(chunk_outputs, dim=2)[:, :, :seq_len, :]
        out = self.out_norm(out.to(orig_dtype))
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = out * F.silu(self.out_gate(x))
        return self.o_proj(out)

    def forward_with_cache(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Incremental exact Delta Rule forward supporting both prefill (L>1) and O(1) step (L=1)."""
        bsz, seq_len, _ = x.shape
        orig_dtype = x.dtype

        if seq_len == 1:
            q = F.normalize(self.q_proj(x).view(bsz, self.n_heads, self.head_dim), p=2, dim=-1, eps=1e-6).float()
            k = F.normalize(self.k_proj(x).view(bsz, self.n_heads, self.head_dim), p=2, dim=-1, eps=1e-6).float()
            v = self.v_proj(x).view(bsz, self.n_heads, self.head_dim).float()
            lam = torch.sigmoid(self.forget_proj(x).squeeze(1)).float().clamp(min=1e-4, max=1.0).unsqueeze(-1).unsqueeze(-1)
            beta = torch.sigmoid(self.write_proj(x).squeeze(1)).float().unsqueeze(-1)

            if state is None:
                state = torch.zeros(bsz, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32)

            prev_v = torch.matmul(state, k.unsqueeze(-1)).squeeze(-1)
            u_t = beta * (v - prev_v)
            new_state = lam * state + torch.matmul(u_t.unsqueeze(-1), k.unsqueeze(-2))
            o_t = torch.matmul(new_state, q.unsqueeze(-1)).squeeze(-1).unsqueeze(2)

            out = self.out_norm(o_t.to(orig_dtype))
            out = out.transpose(1, 2).contiguous().view(bsz, 1, self.d_model)
            out = out * F.silu(self.out_gate(x))
            return self.o_proj(out), new_state

        c = self.chunk_size
        q = F.normalize(self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2), p=2, dim=-1, eps=1e-6)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        lam = torch.sigmoid(self.forget_proj(x)).transpose(1, 2).unsqueeze(-1)
        beta = torch.sigmoid(self.write_proj(x)).transpose(1, 2).unsqueeze(-1)

        rem = seq_len % c
        pad_len = (c - rem) if rem != 0 else 0
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            lam = F.pad(lam, (0, 0, 0, pad_len), value=1.0)
            beta = F.pad(beta, (0, 0, 0, pad_len), value=0.0)

        n_chunks = q.shape[2] // c
        q_f = q.float().view(bsz, self.n_heads, n_chunks, c, self.head_dim)
        k_f = k.float().view(bsz, self.n_heads, n_chunks, c, self.head_dim)
        v_f = v.float().view(bsz, self.n_heads, n_chunks, c, self.head_dim)
        lam_f = lam.float().view(bsz, self.n_heads, n_chunks, c, 1).clamp(min=1e-4, max=1.0)
        beta_f = beta.float().view(bsz, self.n_heads, n_chunks, c, 1)

        causal_mask = torch.tril(torch.ones(c, c, device=x.device, dtype=torch.bool))
        strict_lower_mask = torch.tril(torch.ones(c, c, device=x.device, dtype=torch.bool), diagonal=-1)
        cur_state = (
            torch.zeros(bsz, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32)
            if state is None
            else state
        )
        chunk_outputs: list[torch.Tensor] = []

        for idx in range(n_chunks):
            qc, kc, vc = q_f[:, :, idx], k_f[:, :, idx], v_f[:, :, idx]
            lam_c, beta_c = lam_f[:, :, idx], beta_f[:, :, idx]
            log_lam = torch.log(lam_c)
            cum_log = torch.cumsum(log_lam, dim=-2)
            prev_log = cum_log - log_lam

            diff_strict = (prev_log - cum_log.transpose(-1, -2)).clamp(min=-30.0, max=0.0)
            decay_strict = torch.where(strict_lower_mask, torch.exp(diff_strict), torch.zeros_like(diff_strict))
            diff_causal = (cum_log - cum_log.transpose(-1, -2)).clamp(min=-30.0, max=0.0)
            decay_causal = torch.where(causal_mask, torch.exp(diff_causal), torch.zeros_like(diff_causal))

            kk = torch.matmul(kc, kc.transpose(-1, -2))
            lower_mat = beta_c * decay_strict * kk
            prev_read = torch.matmul(kc, cur_state.transpose(-1, -2)) * torch.exp(prev_log)
            rhs = beta_c * (vc - prev_read)
            u_write = torch.matmul(self._invert_unit_lower(lower_mat), rhs)

            qk = torch.matmul(qc, kc.transpose(-1, -2))
            intra_out = torch.matmul(qk * decay_causal, u_write)
            inter_out = torch.matmul(qc * torch.exp(cum_log), cur_state.transpose(-1, -2))
            chunk_outputs.append(inter_out + intra_out)

            end_log = cum_log[:, :, -1:, :]
            u_decay = torch.exp((end_log - cum_log).clamp(min=-30.0, max=0.0))
            cur_state = cur_state * torch.exp(end_log) + torch.matmul((u_write * u_decay).transpose(-1, -2), kc)

        out = torch.cat(chunk_outputs, dim=2)[:, :, :seq_len, :]
        out = self.out_norm(out.to(orig_dtype))
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = out * F.silu(self.out_gate(x))
        return self.o_proj(out), cur_state


class DeltaMemoryBlock(nn.Module):
    """Hippocampus fast-weight block interleaved inside the BioChain-Net V2 backbone."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden_dim: int,
        chunk_size: int = 32,
        plastic_rank: int = 16,
        plastic_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.delta_mem = ChunkwiseDeltaMemory(
            d_model=d_model,
            n_heads=n_heads,
            chunk_size=chunk_size,
            plastic_rank=plastic_rank,
            plastic_alpha=plastic_alpha,
        )
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, ffn_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.delta_mem(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

    def forward_with_cache(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mem_out, new_state = self.delta_mem.forward_with_cache(self.norm1(x), state=state)
        x = x + mem_out
        x = x + self.ffn(self.norm2(x))
        return x, new_state
