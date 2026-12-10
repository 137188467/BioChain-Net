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

        # Snapshot pre-sleep state strictly for automatic rollback and KL anchor teacher
        rollback_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        teacher = copy.deepcopy(self.model).eval()
        for param in teacher.parameters():
            param.requires_grad = False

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

        # Fold any awake plastic bypass into slow weights prior to consolidated fine-tuning
        self.model.merge_plastic_to_slow()
        self.model.set_awake_plastic_only(False)
        self.model.train()

        device = self.dm.info.device
        mix_ids, mix_labels = _collate_records(
            mixed_records, self.tokenizer, self.model.config.max_byte_len, device
        )
        anchor_ids = (
            _collate_records(anchor_records, self.tokenizer, self.model.config.max_byte_len, device)[0]
            if anchor_records
            else mix_ids
        )

        optimizer = AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.05)

        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            with self.dm.autocast():
                ce_loss = self.model.compute_loss(mix_ids, mix_labels)
                student_anchor_logits = self.model.forward(anchor_ids)
                with torch.no_grad():
                    teacher_anchor_logits = teacher.forward(anchor_ids)
                # KL(P_old || P_new) anchoring prevents catastrophic forgetting of old knowledge
                teacher_probs = F.softmax(teacher_anchor_logits.float(), dim=-1)
                student_log_probs = F.log_softmax(student_anchor_logits.float(), dim=-1)
                teacher_log_probs = F.log_softmax(teacher_anchor_logits.float(), dim=-1)
                kl_loss = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1).mean()
                total_loss = ce_loss + self.kl_weight * kl_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

        self.model.merge_plastic_to_slow()
        self.model.eval()
        after_metrics = evaluate_regression_fn(self.model)

        field_drop = before_metrics.field_accuracy - after_metrics.field_accuracy
        exact_drop = before_metrics.exact_match - after_metrics.exact_match
        mask_violated = after_metrics.mask_fidelity < 0.995

        if field_drop > self.max_allowed_drop or exact_drop > self.max_allowed_drop or mask_violated:
            self.model.load_state_dict(rollback_state, strict=True)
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
