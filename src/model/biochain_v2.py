"""BioChain-Net V2.0 end-to-end differentiable Seq2JSON neural architecture.

Fixed architecture at Day 1 with deterministic SHA-256 architecture lock (`arch_hash`):
  Raw UTF-8 Bytes (vocab=264) -> LocalPatchEncoder
  -> Interleaved Slow Weights (GQA + SwiGLU) & Differentiable Fast Weights (Chunkwise DeltaMem)
  -> LocalByteDecoder -> Autoregressive [<THINK>...] + <JSON>...</JSON>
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
from src.model.byte_tokenizer import EOS_ID, PAD_ID, VOCAB_SIZE
from src.model.delta_memory import DeltaMemoryBlock
from src.model.patch_codec import LocalByteDecoder, LocalPatchEncoder
from src.model.plastic_adapter import PlasticLoRALinear


@dataclass(frozen=True)
class BioChainV2Config:
    tier: str = "v2_small"
    vocab_size: int = VOCAB_SIZE
    patch_size: int = 2
    d_model: int = 512
    n_layers: int = 12
    delta_layer_stride: int = 3
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_hidden_dim: int = 1408
    delta_chunk_size: int = 32
    max_byte_len: int = 1024
    rope_theta: float = 10000.0
    dropout: float = 0.0
    plastic_lora_rank: int = 16
    plastic_lora_alpha: float = 32.0

    def __post_init__(self) -> None:
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError(f"BioChain-Net V2.0 requires fixed vocab_size={VOCAB_SIZE}, got {self.vocab_size}")
        if self.patch_size < 1:
            raise ValueError("patch_size must be >= 1")
        if self.delta_layer_stride < 1:
            raise ValueError("delta_layer_stride must be >= 1")

    def layer_types(self) -> list[str]:
        """Deterministic interleaved layout: every `delta_layer_stride`-th layer is DeltaMem."""
        return [
            "delta_mem" if ((i + 1) % self.delta_layer_stride == 0) else "slow_gqa"
            for i in range(self.n_layers)
        ]

    @property
    def arch_hash(self) -> str:
        """Immutable SHA-256 fingerprint locking fixed V2.0 network topology across stages."""
        canonical_spec = {
            "vocab_size": self.vocab_size,
            "patch_size": self.patch_size,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "delta_layer_stride": self.delta_layer_stride,
            "layer_types": self.layer_types(),
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "ffn_hidden_dim": self.ffn_hidden_dim,
            "delta_chunk_size": self.delta_chunk_size,
            "max_byte_len": self.max_byte_len,
            "plastic_lora_rank": self.plastic_lora_rank,
        }
        encoded = json.dumps(canonical_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["arch_hash"] = self.arch_hash
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BioChainV2Config":
        valid_keys = {k for k in cls.__dataclass_fields__.keys()}
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        return cls(**filtered)


class BioChainV2Model(nn.Module):
    """Complete BioChain-Net V2.0 end-to-end differentiable neural network."""

    def __init__(self, config: BioChainV2Config, gradient_checkpointing: bool = False) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = gradient_checkpointing

        self.patch_encoder = LocalPatchEncoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            patch_size=config.patch_size,
        )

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

        self.byte_decoder = LocalByteDecoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            patch_size=config.patch_size,
        )

    @property
    def arch_hash(self) -> str:
        return self.config.arch_hash

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass from raw UTF-8 byte IDs [B, T] to next-byte logits [B, T, 264]."""
        patches, byte_hidden = self.patch_encoder(input_ids)
        h = patches
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        h = self.backbone_norm(h)
        return self.byte_decoder(h, byte_hidden)

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Standard causal next-byte cross-entropy loss (response-only when prompt masked with -100)."""
        logits = self.forward(input_ids)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, self.config.vocab_size),
            shift_labels.view(-1),
            ignore_index=ignore_index,
        )

    def parameter_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        plastic = sum(
            p.numel()
            for m in self.modules()
            if isinstance(m, PlasticLoRALinear)
            for p in (m.plastic_a, m.plastic_b)
        )
        return {
            "total": total,
            "slow": total - plastic,
            "plastic": plastic,
        }

    def set_awake_plastic_only(self, plastic_only: bool = True) -> None:
        """Freeze slow weights during Awake fast adaptation so only Plastic LoRA updates."""
        for name, param in self.named_parameters():
            if plastic_only:
                param.requires_grad = ("plastic_a" in name) or ("plastic_b" in name)
            else:
                param.requires_grad = True

    @torch.no_grad()
    def merge_plastic_to_slow(self) -> int:
        """Losslessly fold all Awake Plastic adapters into slow weights after Sleep consolidation."""
        merged = 0
        for module in self.modules():
            if isinstance(module, PlasticLoRALinear):
                module.merge_into_slow_weights()
                merged += 1
        return merged

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_bytes: int = 256,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure autoregressive neural byte generation with length-normalized neural confidence.

        Returns:
            full_ids: [B, T_prompt + T_gen] generated byte stream
            confidence: [B] pure neural probability exp(mean log-prob) over generated bytes
        """
        self.eval()
        bsz = prompt_ids.shape[0]
        device = prompt_ids.device
        seq = prompt_ids
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        logprob_sum = torch.zeros(bsz, dtype=torch.float32, device=device)
        gen_steps = torch.zeros(bsz, dtype=torch.float32, device=device)

        max_ctx = self.config.max_byte_len
        for _ in range(max_new_bytes):
            ctx = seq[:, -max_ctx:] if seq.shape[1] > max_ctx else seq
            logits = self.forward(ctx)[:, -1, :]
            log_probs = F.log_softmax(logits.float(), dim=-1)

            if temperature > 0.0:
                probs = F.softmax((logits.float() / temperature), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                next_tok = torch.argmax(log_probs, dim=-1)

            tok_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
            active = ~finished
            logprob_sum = logprob_sum + torch.where(active, tok_lp, torch.zeros_like(tok_lp))
            gen_steps = gen_steps + active.float()

            next_tok = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
            seq = torch.cat([seq, next_tok.unsqueeze(-1)], dim=1)
            finished = finished | (next_tok == EOS_ID)
            if torch.all(finished):
                break

        mean_lp = logprob_sum / gen_steps.clamp(min=1.0)
        confidence = torch.exp(mean_lp).clamp(min=0.0, max=1.0)
        return seq, confidence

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
        """Verify immutable arch_hash before loading weights to prevent mid-project drift."""
        ckpt_hash = payload.get("arch_hash")
        if ckpt_hash != self.arch_hash:
            raise ValueError(
                f"Architecture hash mismatch! Checkpoint has {ckpt_hash}, "
                f"but fixed model expects {self.arch_hash}."
            )
        self.load_state_dict(payload["state_dict"], strict=strict)
