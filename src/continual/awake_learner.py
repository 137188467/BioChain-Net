"""Awake-phase online fast adaptation via frozen slow weights + Plastic LoRA updates."""

from __future__ import annotations

import json
from typing import Sequence

import torch
from torch.optim import AdamW

from src.continual.replay_buffer import EpisodicReplayBuffer, ReplayRecord
from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Model
from src.model.byte_tokenizer import ByteTokenizer, PAD_ID


def _collate_records(
    records: Sequence[ReplayRecord],
    tokenizer: ByteTokenizer,
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    seqs: list[list[int]] = []
    loss_starts: list[int] = []
    for rec in records:
        canonical = json.dumps(rec.target_json, ensure_ascii=False, separators=(",", ":"))
        ids, start = tokenizer.build_sft_example(
            raw_text=rec.raw_text,
            target_json=canonical,
            task_name=rec.task_name,
            think_trace=rec.think_trace,
        )
        ids = ids[:max_len]
        seqs.append(ids)
        loss_starts.append(min(start, len(ids)))

    pad_target = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), pad_target), PAD_ID, dtype=torch.long, device=device)
    labels = torch.full((len(seqs), pad_target), -100, dtype=torch.long, device=device)
    for row_idx, (ids, start) in enumerate(zip(seqs, loss_starts)):
        t = torch.tensor(ids, dtype=torch.long, device=device)
        input_ids[row_idx, : len(ids)] = t
        labels[row_idx, start : len(ids)] = t[start:]
    return input_ids, labels


class AwakeLearner:
    """Fast online plasticity controller isolating updates strictly inside PlasticLoRALinear."""

    def __init__(
        self,
        model: BioChainV2Model,
        buffer: EpisodicReplayBuffer,
        device_manager: DeviceManager,
        lr: float = 5e-4,
    ) -> None:
        self.model = model
        self.buffer = buffer
        self.dm = device_manager
        self.tokenizer = ByteTokenizer()
        self.lr = lr

    def adapt_online(
        self,
        corrections: Sequence[ReplayRecord],
        steps: int = 20,
        record_to_buffer: bool = True,
    ) -> dict[str, float]:
        """Update only Plastic LoRA adapters on new hard cases; slow weights stay untouched."""
        if not corrections:
            return {"steps": 0, "final_loss": 0.0}

        if record_to_buffer:
            for item in corrections:
                self.buffer.append(item)

        self.model.set_awake_plastic_only(True)
        self.model.train()
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = AdamW(trainable, lr=self.lr, weight_decay=0.01)

        input_ids, labels = _collate_records(
            corrections,
            self.tokenizer,
            max_len=self.model.config.max_byte_len,
            device=self.dm.info.device,
        )

        last_loss = torch.zeros((), device=self.dm.info.device)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            with self.dm.autocast():
                loss = self.model.compute_loss(input_ids, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            last_loss = loss.detach()

        self.model.set_awake_plastic_only(False)
        return {"steps": float(steps), "final_loss": float(last_loss.float().cpu())}
