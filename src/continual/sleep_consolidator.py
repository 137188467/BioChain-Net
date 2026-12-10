"""Sleep-phase offline consolidation with KL Distillation Anchoring & Regression Rollback Gate."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from src.continual.awake_learner import _collate_records
from src.continual.replay_buffer import EpisodicReplayBuffer
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Model
from src.model.byte_tokenizer import ByteTokenizer


@dataclass(frozen=True)
class RegressionMetrics:
    field_accuracy: float
    exact_match: float
    mask_fidelity: float = 1.0


@dataclass(frozen=True)
class SleepConsolidationReport:
    promoted: bool
    rolled_back: bool
    reason: str
    before: RegressionMetrics
    after: RegressionMetrics
    kl_anchor_weight: float
    steps: int
    consolidated_records: int


class SleepConsolidator:
    """Consolidates awake Plastic adapters + replay buffer into slow weights with safety rollback."""

    def __init__(
        self,
        model: BioChainV2Model,
        buffer: EpisodicReplayBuffer,
        device_manager: DeviceManager,
        kl_weight: float = 0.5,
        max_allowed_drop: float = 0.005,
        lr: float = 1e-4,
    ) -> None:
        self.model = model
        self.buffer = buffer
        self.dm = device_manager
        self.tokenizer = ByteTokenizer()
        self.kl_weight = kl_weight
        self.max_allowed_drop = max_allowed_drop
        self.lr = lr

    def consolidate(
        self,
        evaluate_regression_fn: Callable[[BioChainV2Model], RegressionMetrics],
        steps: int = 40,
        batch_total: int = 64,
        new_ratio: float = 0.3,
    ) -> SleepConsolidationReport:
        """Merge plastic bypass, train with CE + KL anchor, and rollback if regression > 0.5%."""
        before_metrics = evaluate_regression_fn(self.model)

        # Snapshot pre-sleep state on CPU for automatic rollback
        rollback_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        mixed_records, anchor_records = self.buffer.sample_sleep_mix(
            batch_total=batch_total,
            new_ratio=new_ratio,
        )
        if not mixed_records:
            return SleepConsolidationReport(
                promoted=False,
                rolled_back=False,
                reason="no_pending_replay_records",
                before=before_metrics,
                after=before_metrics,
                kl_anchor_weight=self.kl_weight,
                steps=0,
                consolidated_records=0,
            )

        device = self.dm.info.device
        mix_ids, mix_labels = _collate_records(
            mixed_records, self.tokenizer, self.model.config.max_byte_len, device
        )
        anchor_ids = (
            _collate_records(anchor_records, self.tokenizer, self.model.config.max_byte_len, device)[0]
            if anchor_records
            else mix_ids
        )

        # Precompute frozen teacher anchor distribution once (saves full teacher VRAM & compute)
        self.model.eval()
        with torch.no_grad():
            with self.dm.autocast():
                teacher_anchor_logits = self.model.forward(anchor_ids).float()
            teacher_probs = F.softmax(teacher_anchor_logits, dim=-1)
            teacher_log_probs = F.log_softmax(teacher_anchor_logits, dim=-1)
            del teacher_anchor_logits

        # Fold any awake plastic bypass into slow weights prior to consolidated fine-tuning
        self.model.merge_plastic_to_slow()
        self.model.set_awake_plastic_only(False)
        prev_ckpt_flag = self.model.gradient_checkpointing
        self.model.gradient_checkpointing = True
        self.model.train()

        optimizer = AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.05)

        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            with self.dm.autocast():
                ce_loss = self.model.compute_loss(mix_ids, mix_labels)
                if self.kl_weight > 0.0:
                    student_anchor_logits = self.model.forward(anchor_ids)
                    student_log_probs = F.log_softmax(student_anchor_logits.float(), dim=-1)
                    kl_loss = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1).mean()
                    total_loss = ce_loss + self.kl_weight * kl_loss
                else:
                    total_loss = ce_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

        self.model.gradient_checkpointing = prev_ckpt_flag
        del optimizer, teacher_probs, teacher_log_probs, mix_ids, mix_labels, anchor_ids
        if self.dm.info.backend in ("rocm", "cuda"):
            torch.cuda.empty_cache()

        self.model.merge_plastic_to_slow()
        self.model.eval()
        after_metrics = evaluate_regression_fn(self.model)

        field_drop = before_metrics.field_accuracy - after_metrics.field_accuracy
        exact_drop = before_metrics.exact_match - after_metrics.exact_match
        mask_drop = before_metrics.mask_fidelity - after_metrics.mask_fidelity
        mask_violated = (mask_drop > self.max_allowed_drop) or (
            before_metrics.mask_fidelity >= 0.995 and after_metrics.mask_fidelity < 0.995
        )

        if field_drop > self.max_allowed_drop or exact_drop > self.max_allowed_drop or mask_violated:
            self.model.load_state_dict({k: v.to(device) for k, v in rollback_state.items()}, strict=True)
            return SleepConsolidationReport(
                promoted=False,
                rolled_back=True,
                reason=(
                    f"regression_gate_triggered(field_drop={field_drop:.4f}, "
                    f"exact_drop={exact_drop:.4f}, mask_fidelity={after_metrics.mask_fidelity:.4f})"
                ),
                before=before_metrics,
                after=after_metrics,
                kl_anchor_weight=self.kl_weight,
                steps=steps,
                consolidated_records=0,
            )

        count = self.buffer.mark_all_consolidated()
        return SleepConsolidationReport(
            promoted=True,
            rolled_back=False,
            reason="regression_gate_passed",
            before=before_metrics,
            after=after_metrics,
            kl_anchor_weight=self.kl_weight,
            steps=steps,
            consolidated_records=count,
        )
