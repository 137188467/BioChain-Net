"""BioChain-Net V4.0 end-to-end differentiable character-level Seq2JSON neural architecture.

Fixed architecture with deterministic SHA-256 lock (`arch_hash`):
  Unicode Codepoints + Byte-Fallback (V = 12,288) -> Token Embedding
  -> Interleaved Slow Weights (GQA + SwiGLU) & Differentiable Fast Weights (Chunkwise DeltaMem)
  -> Weight-Tied LM Head -> Compact Field Control Tokens / Autoregressive JSON
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.model.attention import SlowTransformerBlock
from src.model.char_tokenizer import (
    BYTE_FALLBACK_END,
    BYTE_FALLBACK_START,
    EOS_ID,
    PAD_ID,
    RESERVED_START,
    VOCAB_SIZE,
)
from src.model.delta_memory import DeltaMemoryBlock
from src.model.plastic_adapter import PlasticLoRALinear


@dataclass(frozen=True)
class BioChainV4Config:
    tier: str = "v4_small"
    tokenizer_mode: str = "char_byte_fallback"
    vocab_size: int = VOCAB_SIZE
    vocab_sha256: str = ""
    d_model: int = 512
    n_layers: int = 12
    delta_layer_stride: int = 3
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_hidden_dim: int = 1408
    delta_chunk_size: int = 32
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    dropout: float = 0.0
    plastic_lora_rank: int = 16
    plastic_lora_alpha: float = 32.0
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError(f"BioChain-Net V4.0 requires fixed vocab_size={VOCAB_SIZE}, got {self.vocab_size}")
        if self.delta_layer_stride < 1:
            raise ValueError("delta_layer_stride must be >= 1")

    def layer_types(self) -> list[str]:
        return [
            "delta_mem" if ((i + 1) % self.delta_layer_stride == 0) else "slow_gqa"
            for i in range(self.n_layers)
        ]

    @property
    def arch_hash(self) -> str:
        canonical_spec = {
            "tokenizer_mode": self.tokenizer_mode,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "delta_layer_stride": self.delta_layer_stride,
            "layer_types": self.layer_types(),
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "ffn_hidden_dim": self.ffn_hidden_dim,
            "delta_chunk_size": self.delta_chunk_size,
            "max_seq_len": self.max_seq_len,
            "plastic_lora_rank": self.plastic_lora_rank,
            "tie_word_embeddings": self.tie_word_embeddings,
        }
        encoded = json.dumps(canonical_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["arch_hash"] = self.arch_hash
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BioChainV4Config":
        valid_keys = {k for k in cls.__dataclass_fields__.keys()}
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        return cls(**filtered)


class BioChainV4Model(nn.Module):
    """BioChain-Net V4.0 pure character-level + Byte-Fallback differentiable network."""

    def __init__(self, config: BioChainV4Config, gradient_checkpointing: bool = False) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = gradient_checkpointing

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)

        blocks: list[nn.Module] = []
        for layer_kind in config.layer_types():
            if layer_kind == "delta_mem":
                blocks.append(
                    DeltaMemoryBlock(
                        d_model=config.d_model,
                        n_heads=config.n_heads,
                        ffn_hidden_dim=config.ffn_hidden_dim,
                        chunk_size=config.delta_chunk_size,
                        plastic_rank=config.plastic_lora_rank,
                        plastic_alpha=config.plastic_lora_alpha,
                    )
                )
            else:
                blocks.append(
                    SlowTransformerBlock(
                        d_model=config.d_model,
                        n_heads=config.n_heads,
                        n_kv_heads=config.n_kv_heads,
                        ffn_hidden_dim=config.ffn_hidden_dim,
                        rope_theta=config.rope_theta,
                        dropout=config.dropout,
                        plastic_rank=config.plastic_lora_rank,
                        plastic_alpha=config.plastic_lora_alpha,
                    )
                )
        self.blocks = nn.ModuleList(blocks)
        self.backbone_norm = nn.RMSNorm(config.d_model)

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    @property
    def arch_hash(self) -> str:
        return self.config.arch_hash

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass [B, T] -> next-token logits [B, T, V]."""
        h = self.token_embedding(input_ids)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        h = self.backbone_norm(h)
        return self.lm_head(h)

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        logits = self.forward(input_ids[:, :-1])
        targets = labels[:, 1:].contiguous()
        return F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=ignore_index,
        )

    def set_plastic_only_mode(self, enabled: bool = True) -> None:
        for name, param in self.named_parameters():
            is_plastic = ("plastic_a" in name) or ("plastic_b" in name)
            param.requires_grad = is_plastic if enabled else True

    def merge_plastic_into_slow(self) -> int:
        merged = 0
        for module in self.modules():
            if isinstance(module, PlasticLoRALinear):
                module.merge_into_slow_weights()
                merged += 1
        return merged

    def prepare_for_inference(self, dtype: torch.dtype | None = None) -> "BioChainV4Model":
        self.merge_plastic_into_slow()
        for module in self.modules():
            if isinstance(module, PlasticLoRALinear):
                module.plastic_enabled = False
        if dtype is not None:
            self.to(dtype=dtype)
        self.eval()
        return self

    def count_parameters(self) -> dict[str, int]:
        # Account for weight tying (unique parameter tensors)
        seen: set[int] = set()
        total = 0
        trainable = 0
        plastic = 0
        for name, p in self.named_parameters():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
            if "plastic_" in name:
                plastic += n
        return {"total": total, "trainable": trainable, "plastic": plastic}

    def checkpoint_payload(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "arch_hash": self.arch_hash,
            "config": self.config.to_dict(),
            "state_dict": self.state_dict(),
        }
        if extra:
            payload.update(extra)
        return payload

    def load_verified_checkpoint(self, payload: dict[str, Any], strict: bool = True) -> None:
        ckpt_hash = payload.get("arch_hash")
        if ckpt_hash != self.arch_hash:
            raise ValueError(
                f"Architecture hash mismatch! Model={self.arch_hash[:12]} vs Checkpoint={str(ckpt_hash)[:12]}"
            )
        state = payload.get("state_dict", payload)
        self.load_state_dict(state, strict=strict)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    @torch.inference_mode()
    def generate_cached(
        self,
        prompt_tensor: torch.Tensor,
        prompt_lengths: torch.Tensor,
        min_prompt_len: int,
        max_new_bytes: int = 256,
        sync_every: int = 16,
        inactive_reserved_start: int = RESERVED_START,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact O(T) incremental KV + DeltaMem cached decoding with RFC 3629 Byte-Fallback mask."""
        self.eval()
        bsz, max_prompt_len = prompt_tensor.shape
        device = prompt_tensor.device
        d = self.config.d_model
        total_cap = max_prompt_len + max_new_bytes
        seq = torch.full((bsz, total_cap), PAD_ID, dtype=torch.long, device=device)
        seq[:, :max_prompt_len] = prompt_tensor

        t0 = max(1, min_prompt_len)
        prefix = seq[:, :t0]

        h = self.token_embedding(prefix)
        act_dtype = h.dtype
        head_dim = d // self.config.n_heads
        block_caches: list[Any] = []
        for block in self.blocks:
            if isinstance(block, SlowTransformerBlock):
                k_buf = torch.empty((bsz, self.config.n_kv_heads, total_cap + 2, head_dim), device=device, dtype=act_dtype)
                v_buf = torch.empty((bsz, self.config.n_kv_heads, total_cap + 2, head_dim), device=device, dtype=act_dtype)
                block_caches.append((k_buf, v_buf, 0))
            else:
                block_caches.append(None)

        for bi, block in enumerate(self.blocks):
            h, block_caches[bi] = block.forward_with_cache(h, block_caches[bi])
        h = self.backbone_norm(h)
        last_logits = self.lm_head(h[:, -1:, :])[:, 0, :]

        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        logprob_sum = torch.zeros(bsz, dtype=torch.float32, device=device)
        gen_steps = torch.zeros(bsz, dtype=torch.float32, device=device)

        # Precompute base invalid-token mask for utf8_rem == 0:
        # Block PAD, BOS, TASK, UNK, orphan UTF-8 continuations (0x80..0xBF),
        # invalid UTF-8 bytes (0xC0..0xC1, 0xF5..0xFF), and inactive reserved slots.
        base_block_mask = torch.zeros(self.config.vocab_size, dtype=torch.bool, device=device)
        base_block_mask[PAD_ID] = True
        base_block_mask[1] = True  # BOS
        base_block_mask[3] = True  # TASK
        base_block_mask[8:16] = True  # UNK + unused ctrl
        base_block_mask[BYTE_FALLBACK_START + 0x80 : BYTE_FALLBACK_START + 0xC2] = True
        base_block_mask[BYTE_FALLBACK_START + 0xF5 : BYTE_FALLBACK_END + 1] = True
        if inactive_reserved_start < self.config.vocab_size:
            base_block_mask[inactive_reserved_start:] = True

        # Vectorized UTF-8 continuation state for Byte-Fallback tokens (pure tensor ops, zero .item()/.cpu())
        utf8_rem = torch.zeros(bsz, dtype=torch.long, device=device)
        cont_lo = torch.full((bsz,), BYTE_FALLBACK_START + 0x80, dtype=torch.long, device=device)
        cont_hi = torch.full((bsz,), BYTE_FALLBACK_START + 0xBF, dtype=torch.long, device=device)
        vocab_arange = torch.arange(self.config.vocab_size, device=device).unsqueeze(0)

        for pos in range(t0, total_cap):
            logits_f = last_logits.float()
            # Apply RFC 3629 mask:
            # - If utf8_rem == 0: block base_block_mask
            # - If utf8_rem > 0: ONLY allow [cont_lo, cont_hi]
            in_cont = (utf8_rem > 0).unsqueeze(1)
            valid_cont_mask = (vocab_arange >= cont_lo.unsqueeze(1)) & (vocab_arange <= cont_hi.unsqueeze(1))
            invalid_mask = torch.where(in_cont, ~valid_cont_mask, base_block_mask.unsqueeze(0))
            logits_f = logits_f.masked_fill(invalid_mask, float("-inf"))

            log_probs = F.log_softmax(logits_f, dim=-1)
            next_tok = torch.argmax(log_probs, dim=-1)
            tok_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)

            in_gen = pos >= prompt_lengths
            active = in_gen & (~finished)
            logprob_sum = logprob_sum + torch.where(active, tok_lp, torch.zeros_like(tok_lp))
            gen_steps = gen_steps + active.to(torch.float32)

            write_tok = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
            seq[:, pos] = torch.where(in_gen, write_tok, seq[:, pos])
            finished = finished | (in_gen & (next_tok == EOS_ID))

            # Update UTF-8 continuation state for active rows
            cur_tok = seq[:, pos]
            is_bf = (cur_tok >= BYTE_FALLBACK_START) & (cur_tok <= BYTE_FALLBACK_END)
            bf_byte = cur_tok - BYTE_FALLBACK_START
            was_cont = utf8_rem > 0

            # When in continuation: decrement remaining and reset bounds to 0x80..0xBF
            next_rem_cont = (utf8_rem - 1).clamp(min=0)
            # When starting fresh: check lead bytes
            lead2 = is_bf & (bf_byte >= 0xC2) & (bf_byte <= 0xDF)
            lead3 = is_bf & (bf_byte >= 0xE0) & (bf_byte <= 0xEF)
            lead4 = is_bf & (bf_byte >= 0xF0) & (bf_byte <= 0xF4)
            next_rem_fresh = lead2.long() * 1 + lead3.long() * 2 + lead4.long() * 3

            next_lo_fresh = torch.full_like(cont_lo, BYTE_FALLBACK_START + 0x80)
            next_hi_fresh = torch.full_like(cont_hi, BYTE_FALLBACK_START + 0xBF)
            next_lo_fresh = torch.where(is_bf & (bf_byte == 0xE0), torch.full_like(cont_lo, BYTE_FALLBACK_START + 0xA0), next_lo_fresh)
            next_hi_fresh = torch.where(is_bf & (bf_byte == 0xED), torch.full_like(cont_hi, BYTE_FALLBACK_START + 0x9F), next_hi_fresh)
            next_lo_fresh = torch.where(is_bf & (bf_byte == 0xF0), torch.full_like(cont_lo, BYTE_FALLBACK_START + 0x90), next_lo_fresh)
            next_hi_fresh = torch.where(is_bf & (bf_byte == 0xF4), torch.full_like(cont_hi, BYTE_FALLBACK_START + 0x8F), next_hi_fresh)

            utf8_rem = torch.where(in_gen, torch.where(was_cont, next_rem_cont, next_rem_fresh), torch.zeros_like(utf8_rem))
            cont_lo = torch.where(
                in_gen,
                torch.where(was_cont, torch.full_like(cont_lo, BYTE_FALLBACK_START + 0x80), next_lo_fresh),
                torch.full_like(cont_lo, BYTE_FALLBACK_START + 0x80),
            )
            cont_hi = torch.where(
                in_gen,
                torch.where(was_cont, torch.full_like(cont_hi, BYTE_FALLBACK_START + 0xBF), next_hi_fresh),
                torch.full_like(cont_hi, BYTE_FALLBACK_START + 0xBF),
            )

            if pos == total_cap - 1:
                seq = seq[:, : pos + 1]
                break
            if ((pos - t0 + 1) % sync_every == 0) and bool(finished.all()):
                seq = seq[:, : pos + 1]
                break

            tok_in = seq[:, pos : pos + 1]
            h_1 = self.token_embedding(tok_in)
            for bi, block in enumerate(self.blocks):
                h_1, block_caches[bi] = block.forward_with_cache(h_1, block_caches[bi])
            h_1 = self.backbone_norm(h_1)
            last_logits = self.lm_head(h_1)[:, 0, :]

        mean_lp = logprob_sum / gen_steps.clamp(min=1.0)
        confidence = torch.exp(mean_lp).clamp(min=0.0, max=1.0)
        return seq, confidence
