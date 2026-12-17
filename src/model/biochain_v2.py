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
from src.model.utf8_patcher import compute_utf8_boundary_plan


@dataclass(frozen=True)
class BioChainV2Config:
    tier: str = "v2_small"
    patch_mode: str = "fixed"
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
        if self.patch_mode != "fixed":
            canonical_spec["patch_mode"] = self.patch_mode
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
        if self.config.patch_mode == "utf8_boundary_4b":
            patches, byte_hidden, cidx, offset_in_patch = self.patch_encoder.forward_boundary(input_ids)
            h = patches
            for block in self.blocks:
                if self.gradient_checkpointing and self.training:
                    h = checkpoint(block, h, use_reentrant=False)
                else:
                    h = block(h)
            h = self.backbone_norm(h)
            return self.byte_decoder.forward_boundary(h, byte_hidden, cidx, offset_in_patch)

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
    def prepare_for_inference(self, dtype: torch.dtype | None = None) -> None:
        """Losslessly fold plastic bypasses and optionally cast weights to native inference dtype."""
        self.eval()
        for module in self.modules():
            if isinstance(module, PlasticLoRALinear):
                module.merge_into_slow_weights()
                module.plastic_enabled = False
        if dtype is not None:
            self.to(dtype=dtype)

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

    @torch.no_grad()
    def generate_ragged_batch(
        self,
        prompt_tensor: torch.Tensor,
        prompt_lengths: torch.Tensor,
        min_prompt_len: int,
        max_new_bytes: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact causal batched greedy generation for variable-length prompts starting at index 0."""
        self.eval()
        bsz, max_prompt_len = prompt_tensor.shape
        device = prompt_tensor.device
        total_cap = max_prompt_len + max_new_bytes
        seq = torch.full((bsz, total_cap), PAD_ID, dtype=torch.long, device=device)
        seq[:, :max_prompt_len] = prompt_tensor

        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        logprob_sum = torch.zeros(bsz, dtype=torch.float32, device=device)
        gen_steps = torch.zeros(bsz, dtype=torch.float32, device=device)

        cur_end = max(1, min_prompt_len)
        for pos in range(cur_end, total_cap):
            logits = self.forward(seq[:, :pos])[:, -1, :]
            log_probs = F.log_softmax(logits.float(), dim=-1)
            next_tok = torch.argmax(log_probs, dim=-1)
            tok_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)

            in_gen = pos >= prompt_lengths
            active = in_gen & (~finished)
            logprob_sum = logprob_sum + torch.where(active, tok_lp, torch.zeros_like(tok_lp))
            gen_steps = gen_steps + active.float()

            written = torch.where(
                in_gen,
                torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok),
                seq[:, pos],
            )
            seq[:, pos] = written
            finished = finished | (in_gen & (next_tok == EOS_ID))
            if torch.all(finished):
                seq = seq[:, : pos + 1]
                break

        mean_lp = logprob_sum / gen_steps.clamp(min=1.0)
        confidence = torch.exp(mean_lp).clamp(min=0.0, max=1.0)
        return seq, confidence

    @torch.inference_mode()
    def generate_cached(
        self,
        prompt_tensor: torch.Tensor,
        prompt_lengths: torch.Tensor,
        min_prompt_len: int,
        max_new_bytes: int = 256,
        sync_every: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact O(T) incremental cached greedy decoding (Static KV-Cache + DeltaMem M_t + Conv1d buffer)."""
        if self.config.patch_mode == "utf8_boundary_4b":
            if prompt_tensor.shape[0] == 1:
                return self._generate_cached_utf8_single(
                    prompt_tensor, prompt_lengths, min_prompt_len, max_new_bytes
                )
            return self.generate_ragged_batch(
                prompt_tensor, prompt_lengths, min_prompt_len, max_new_bytes
            )

        self.eval()
        bsz, max_prompt_len = prompt_tensor.shape
        device = prompt_tensor.device
        d = self.config.d_model
        p = self.config.patch_size
        total_cap = max_prompt_len + max_new_bytes
        seq = torch.full((bsz, total_cap), PAD_ID, dtype=torch.long, device=device)
        seq[:, :max_prompt_len] = prompt_tensor

        t0 = max(1, min_prompt_len)
        prefix = seq[:, :t0]

        # 1. Prefill local byte encoder
        byte_emb = self.patch_encoder.byte_embedding(prefix)
        conv_out, enc_conv_state = self.patch_encoder.local_conv.forward_with_cache(byte_emb, None)
        byte_hidden = self.patch_encoder.local_norm(byte_emb + conv_out)
        act_dtype = byte_hidden.dtype

        n_complete = t0 // p
        rem_start = n_complete * p
        pending_list: list[torch.Tensor] = (
            [byte_hidden[:, rem_start + i : rem_start + i + 1, :] for i in range(t0 - rem_start)]
            if rem_start < t0
            else []
        )

        # Pre-allocate static KV-cache buffers for slow GQA blocks to eliminate per-step torch.cat
        max_patches = (total_cap // p) + 2
        head_dim = d // self.config.n_heads
        block_caches: list[Any] = []
        for block in self.blocks:
            if isinstance(block, SlowTransformerBlock):
                k_buf = torch.empty(
                    (bsz, self.config.n_kv_heads, max_patches, head_dim),
                    device=device,
                    dtype=act_dtype,
                )
                v_buf = torch.empty(
                    (bsz, self.config.n_kv_heads, max_patches, head_dim),
                    device=device,
                    dtype=act_dtype,
                )
                block_caches.append((k_buf, v_buf, 0))
            else:
                block_caches.append(None)

        if n_complete > 0:
            grouped = byte_hidden[:, :rem_start, :].reshape(bsz, n_complete, p * d)
            h = self.patch_encoder.patch_norm(self.patch_encoder.patch_proj(grouped))
            for bi, block in enumerate(self.blocks):
                h, block_caches[bi] = block.forward_with_cache(h, block_caches[bi])
            patch_hidden = self.backbone_norm(h)
            last_patch_hidden = patch_hidden[:, -1:, :]
        else:
            patch_hidden = byte_hidden.new_empty((bsz, 0, d))
            last_patch_hidden = self.byte_decoder.bos_patch.expand(bsz, 1, d).to(act_dtype)

        # Prefill local byte decoder
        bos = self.byte_decoder.bos_patch.expand(bsz, 1, d).to(act_dtype)
        shifted = torch.cat([bos, patch_hidden], dim=1)
        bpos = torch.arange(t0, device=device, dtype=torch.long)
        cidx = torch.clamp((bpos + 1) // p, max=shifted.shape[1] - 1)
        aligned = shifted.index_select(dim=1, index=cidx) + self.byte_decoder.pos_in_patch(bpos % p).unsqueeze(0)
        fused = self.byte_decoder.fuse_proj(torch.cat([byte_hidden, aligned], dim=-1))
        ref_out, dec_conv_state = self.byte_decoder.refine_conv.forward_with_cache(fused, None)
        last_logits = self.byte_decoder.lm_head(self.byte_decoder.out_norm(fused + ref_out))[:, -1, :]

        # Pre-slice per-offset position embeddings [p, 1, 1, d] to avoid per-step tensor creation
        pos_emb_slices = [
            self.byte_decoder.pos_in_patch.weight[i].to(act_dtype).view(1, 1, d) for i in range(p)
        ]

        # 2. Incremental 1-byte decode loop (backbone called only every p bytes!)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        logprob_sum = torch.zeros(bsz, dtype=torch.float32, device=device)
        gen_steps = torch.zeros(bsz, dtype=torch.float32, device=device)
        pad_tok = torch.full((bsz,), PAD_ID, dtype=torch.long, device=device)
        zero_lp = torch.zeros(bsz, dtype=torch.float32, device=device)
        check_step = max(1, int(sync_every))

        for step_idx, pos in enumerate(range(t0, total_cap), start=1):
            log_probs = F.log_softmax(last_logits.float(), dim=-1)
            next_tok = torch.argmax(log_probs, dim=-1)
            tok_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)

            in_gen = pos >= prompt_lengths
            active = in_gen & (~finished)
            logprob_sum = logprob_sum + torch.where(active, tok_lp, zero_lp)
            gen_steps = gen_steps + active.float()

            written = torch.where(
                in_gen,
                torch.where(finished, pad_tok, next_tok),
                seq[:, pos],
            )
            seq[:, pos] = written
            finished = finished | (in_gen & (next_tok == EOS_ID))
            if pos == total_cap - 1 or (step_idx % check_step == 0 and torch.all(finished)):
                seq = seq[:, : pos + 1]
                break

            tok_in = written.unsqueeze(1)
            emb_1 = self.patch_encoder.byte_embedding(tok_in)
            conv_1, enc_conv_state = self.patch_encoder.local_conv.forward_with_cache(emb_1, enc_conv_state)
            bh_1 = self.patch_encoder.local_norm(emb_1 + conv_1)
            pending_list.append(bh_1)

            if len(pending_list) == p:
                grouped_1 = (
                    pending_list[0].reshape(bsz, 1, d)
                    if p == 1
                    else torch.cat(pending_list, dim=1).reshape(bsz, 1, p * d)
                )
                pending_list.clear()
                new_patch = self.patch_encoder.patch_norm(self.patch_encoder.patch_proj(grouped_1))
                h = new_patch
                for bi, block in enumerate(self.blocks):
                    h, block_caches[bi] = block.forward_with_cache(h, block_caches[bi])
                last_patch_hidden = self.backbone_norm(h)

            aligned_1 = last_patch_hidden + pos_emb_slices[pos % p]
            fused_1 = self.byte_decoder.fuse_proj(torch.cat([bh_1, aligned_1], dim=-1))
            ref_1, dec_conv_state = self.byte_decoder.refine_conv.forward_with_cache(fused_1, dec_conv_state)
            last_logits = self.byte_decoder.lm_head(self.byte_decoder.out_norm(fused_1 + ref_1))[:, 0, :]

        mean_lp = logprob_sum / gen_steps.clamp(min=1.0)
        confidence = torch.exp(mean_lp).clamp(min=0.0, max=1.0)
        return seq, confidence

    @torch.inference_mode()
    def _generate_cached_utf8_single(
        self,
        prompt_tensor: torch.Tensor,
        prompt_lengths: torch.Tensor,
        min_prompt_len: int,
        max_new_bytes: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact O(T) streaming UTF-8 boundary-aware incremental decoding for batch_size=1."""
        self.eval()
        device = prompt_tensor.device
        d = self.config.d_model
        p = self.config.patch_size
        max_prompt_len = prompt_tensor.shape[1]
        total_cap = max_prompt_len + max_new_bytes
        seq = torch.full((1, total_cap), PAD_ID, dtype=torch.long, device=device)
        seq[:, :max_prompt_len] = prompt_tensor

        t0 = max(1, min_prompt_len)
        prefix = seq[:, :t0]

        byte_emb = self.patch_encoder.byte_embedding(prefix)
        conv_out, enc_conv_state = self.patch_encoder.local_conv.forward_with_cache(byte_emb, None)
        byte_hidden = self.patch_encoder.local_norm(byte_emb + conv_out)
        act_dtype = byte_hidden.dtype

        patch_id, offset_in_patch, closes_at_t, _ = compute_utf8_boundary_plan(prefix, max_ascii_patch=p)
        last_pid = int(patch_id[0, -1])
        last_closed = bool(int(closes_at_t[0, -1]))
        n_closed = last_pid + (1 if last_closed else 0)

        max_patches = total_cap + 2
        head_dim = d // self.config.n_heads
        block_caches: list[Any] = []
        for block in self.blocks:
            if isinstance(block, SlowTransformerBlock):
                k_buf = torch.empty((1, self.config.n_kv_heads, max_patches, head_dim), device=device, dtype=act_dtype)
                v_buf = torch.empty((1, self.config.n_kv_heads, max_patches, head_dim), device=device, dtype=act_dtype)
                block_caches.append((k_buf, v_buf, 0))
            else:
                block_caches.append(None)

        if n_closed > 0:
            closed_mask = patch_id[0] < n_closed
            closed_pos = torch.nonzero(closed_mask, as_tuple=False).squeeze(-1)
            slots = byte_hidden.new_zeros((1, n_closed, p, d))
            flat_idx = (patch_id[0, closed_pos] * p + offset_in_patch[0, closed_pos]).view(1, -1, 1).expand(1, -1, d)
            slots.view(1, n_closed * p, d).scatter_(1, flat_idx, byte_hidden.index_select(1, closed_pos))
            h = self.patch_encoder.patch_norm(self.patch_encoder.patch_proj(slots.view(1, n_closed, p * d)))
            for bi, block in enumerate(self.blocks):
                h, block_caches[bi] = block.forward_with_cache(h, block_caches[bi])
            patch_hidden = self.backbone_norm(h)
            last_patch_hidden = patch_hidden[:, -1:, :]
        else:
            patch_hidden = byte_hidden.new_empty((1, 0, d))
            last_patch_hidden = self.byte_decoder.bos_patch.expand(1, 1, d).to(act_dtype)

        pending_list: list[torch.Tensor] = []
        pending_kind = ""
        pending_expected = 0
        if not last_closed:
            pending_len = int(offset_in_patch[0, -1]) + 1
            start_idx = t0 - pending_len
            for j in range(start_idx, t0):
                pending_list.append(byte_hidden[:, j : j + 1, :])
            lead_b = int(prefix[0, start_idx])
            if lead_b < 128:
                pending_kind, pending_expected = "ascii", p
            elif 192 <= lead_b < 224:
                pending_kind, pending_expected = "utf8", 2
            elif 224 <= lead_b < 240:
                pending_kind, pending_expected = "utf8", 3
            elif 240 <= lead_b < 256:
                pending_kind, pending_expected = "utf8", 4
            else:
                pending_kind, pending_expected = "ctrl", 1

        bos = self.byte_decoder.bos_patch.expand(1, 1, d).to(act_dtype)
        shifted = torch.cat([bos, patch_hidden], dim=1)
        cidx = patch_id[0] + closes_at_t[0].long()
        aligned = shifted.index_select(1, cidx) + self.byte_decoder.pos_in_patch(offset_in_patch[0]).unsqueeze(0)
        fused = self.byte_decoder.fuse_proj(torch.cat([byte_hidden, aligned], dim=-1))
        ref_out, dec_conv_state = self.byte_decoder.refine_conv.forward_with_cache(fused, None)
        last_logits = self.byte_decoder.lm_head(self.byte_decoder.out_norm(fused + ref_out))[:, -1, :]

        pos_emb_slices = [self.byte_decoder.pos_in_patch.weight[i].to(act_dtype).view(1, 1, d) for i in range(p)]
        zero_slot = byte_hidden.new_zeros((1, 1, d))

        def _flush_pending() -> None:
            nonlocal last_patch_hidden, pending_kind, pending_expected
            while len(pending_list) < p:
                pending_list.append(zero_slot)
            grouped_1 = torch.cat(pending_list, dim=1).reshape(1, 1, p * d)
            pending_list.clear()
            pending_kind = ""
            pending_expected = 0
            h_1 = self.patch_encoder.patch_norm(self.patch_encoder.patch_proj(grouped_1))
            for bi, block in enumerate(self.blocks):
                h_1, block_caches[bi] = block.forward_with_cache(h_1, block_caches[bi])
            last_patch_hidden = self.backbone_norm(h_1)

        prompt_len_val = int(prompt_lengths[0])
        logprob_sum = torch.zeros(1, dtype=torch.float32, device=device)
        gen_steps = torch.zeros(1, dtype=torch.float32, device=device)

        for pos in range(t0, total_cap):
            log_probs = F.log_softmax(last_logits.float(), dim=-1)
            next_tok = torch.argmax(log_probs, dim=-1)
            tok_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)

            in_gen = pos >= prompt_len_val
            if in_gen:
                logprob_sum = logprob_sum + tok_lp
                gen_steps = gen_steps + 1.0
                seq[:, pos] = next_tok
                if int(next_tok[0]) == EOS_ID or pos == total_cap - 1:
                    seq = seq[:, : pos + 1]
                    break
                b_val = int(next_tok[0])
            else:
                if pos == total_cap - 1:
                    seq = seq[:, : pos + 1]
                    break
                b_val = int(seq[0, pos])

            tok_in = seq[:, pos : pos + 1]
            emb_1 = self.patch_encoder.byte_embedding(tok_in)
            conv_1, enc_conv_state = self.patch_encoder.local_conv.forward_with_cache(emb_1, enc_conv_state)
            bh_1 = self.patch_encoder.local_norm(emb_1 + conv_1)

            if pending_list:
                continues = (
                    (pending_kind == "ascii" and b_val < 128 and len(pending_list) < p)
                    or (pending_kind == "utf8" and 128 <= b_val < 192 and len(pending_list) < pending_expected)
                )
                if not continues:
                    _flush_pending()

            pending_list.append(bh_1)
            cur_offset = len(pending_list) - 1
            if len(pending_list) == 1:
                if b_val >= 256:
                    pending_kind, pending_expected = "ctrl", 1
                elif b_val < 128:
                    pending_kind, pending_expected = "ascii", p
                elif 192 <= b_val < 224:
                    pending_kind, pending_expected = "utf8", 2
                elif 224 <= b_val < 240:
                    pending_kind, pending_expected = "utf8", 3
                elif 240 <= b_val < 256:
                    pending_kind, pending_expected = "utf8", 4
                else:
                    pending_kind, pending_expected = "orphan", 1

            if len(pending_list) >= pending_expected:
                _flush_pending()

            aligned_1 = last_patch_hidden + pos_emb_slices[cur_offset]
            fused_1 = self.byte_decoder.fuse_proj(torch.cat([bh_1, aligned_1], dim=-1))
            ref_1, dec_conv_state = self.byte_decoder.refine_conv.forward_with_cache(fused_1, dec_conv_state)
            last_logits = self.byte_decoder.lm_head(self.byte_decoder.out_norm(fused_1 + ref_1))[:, 0, :]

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
