"""Hippocampal Episodic Replay Buffer with stratified historical anchor sampling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Iterable


@dataclass
class ReplayRecord:
    raw_text: str
    target_json: dict[str, str]
    task_name: str = "recipient_extraction"
    category: str = "online_correction"
    importance: float = 1.0
    think_trace: str | None = None
    timestamp: str = ""
    consolidated: bool = False

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


class EpisodicReplayBuffer:
    """Persists awake-phase hard cases and mixes stratified historical anchors for sleep replay."""

    def __init__(self, buffer_path: str | Path, anchor_path: str | Path | None = None) -> None:
        self.buffer_path = Path(buffer_path)
        self.anchor_path = Path(anchor_path) if anchor_path else None
        self.buffer_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: ReplayRecord) -> None:
        with self.buffer_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def load_all(self) -> list[ReplayRecord]:
        if not self.buffer_path.exists():
            return []
        records: list[ReplayRecord] = []
        with self.buffer_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                records.append(ReplayRecord(**json.loads(line)))
        return records

    def load_pending(self) -> list[ReplayRecord]:
        return [r for r in self.load_all() if not r.consolidated]

    def load_anchors(self) -> list[ReplayRecord]:
        if not self.anchor_path or not self.anchor_path.exists():
            return []
        anchors: list[ReplayRecord] = []
        with self.anchor_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                anchors.append(
                    ReplayRecord(
                        raw_text=row["raw_text"],
                        target_json=row["target_json"],
                        task_name=row.get("task_name", "recipient_extraction"),
                        category=row.get("category", "historical_anchor"),
                        importance=float(row.get("importance", 1.0)),
                        think_trace=row.get("think_trace"),
                        consolidated=True,
                    )
                )
        return anchors

    def sample_sleep_mix(
        self,
        batch_total: int = 128,
        new_ratio: float = 0.3,
        seed: int = 42,
    ) -> tuple[list[ReplayRecord], list[ReplayRecord]]:
        """Return (mixed_training_records, anchor_records_for_kl)."""
        rng = random.Random(seed)
        pending = self.load_pending()
        anchors = self.load_anchors()

        n_new = min(len(pending), max(1, int(batch_total * new_ratio))) if pending else 0
        n_anchor = min(len(anchors), batch_total - n_new) if anchors else 0

        chosen_new = rng.sample(pending, n_new) if n_new > 0 else []
        chosen_anchors = rng.sample(anchors, n_anchor) if n_anchor > 0 else []

        mixed = chosen_new + chosen_anchors
        rng.shuffle(mixed)
        return mixed, chosen_anchors

    def mark_all_consolidated(self) -> int:
        records = self.load_all()
        updated = 0
        for rec in records:
            if not rec.consolidated:
                rec.consolidated = True
                updated += 1
        with self.buffer_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        return updated
