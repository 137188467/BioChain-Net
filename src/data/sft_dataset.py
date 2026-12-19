"""Stage-2 End-to-End Seq2JSON Dataset & Blind-Test Anti-Leakage Governance Utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from src.model.byte_tokenizer import ByteTokenizer, PAD_ID

CANONICAL_FIELDS: tuple[str, ...] = (
    "recipient_name",
    "phone",
    "province",
    "city",
    "district",
    "street",
    "detail_address",
)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def canonicalize_target_dict(raw: dict[str, Any]) -> dict[str, str]:
    """Enforce exact 7-field key ordering and string values for deterministic Seq2JSON supervision."""
    return {field: str(raw.get(field, "") or "") for field in CANONICAL_FIELDS}


def _char_ngrams(text: str, n: int = 5) -> set[str]:
    compact = "".join(text.split())
    if len(compact) < n:
        return {compact}
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def check_blind_test_leakage(
    candidate_texts: list[str],
    blind_test_path: str | Path,
    ngram_jaccard_threshold: float = 0.8,
) -> list[dict[str, Any]]:
    """Reject exact or near-duplicate overlaps against the frozen blind_test set."""
    blind_path = Path(blind_test_path)
    if not blind_path.exists():
        return []

    blind_texts: list[str] = []
    with blind_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            blind_texts.append(str(row.get("raw_text") or row.get("text") or ""))

    blind_exact = set(blind_texts)
    blind_ngrams = [_char_ngrams(t) for t in blind_texts]
    blind_lens = [len(s) for s in blind_ngrams]
    inv_index: dict[str, list[int]] = {}
    for b_idx, b_ng in enumerate(blind_ngrams):
        for ng in b_ng:
            inv_index.setdefault(ng, []).append(b_idx)

    leaks: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidate_texts):
        if cand in blind_exact:
            leaks.append({"index": idx, "type": "exact_match", "sample": cand[:60]})
            continue
        c_ng = _char_ngrams(cand)
        c_len = len(c_ng)
        if c_len == 0:
            continue
        overlap_counts: dict[int, int] = {}
        for ng in c_ng:
            for b_idx in inv_index.get(ng, ()):
                overlap_counts[b_idx] = overlap_counts.get(b_idx, 0) + 1
        for b_idx, inter in overlap_counts.items():
            union = c_len + blind_lens[b_idx] - inter
            if union <= 0:
                continue
            sim = inter / union
            if sim >= ngram_jaccard_threshold:
                leaks.append({
                    "index": idx,
                    "type": "ngram_overlap",
                    "similarity": round(sim, 4),
                    "blind_index": b_idx,
                    "sample": cand[:60],
                })
                break
    return leaks


class Seq2JsonSFTDataset(Dataset[dict[str, Any]]):
    """Loads (raw_text -> [think_trace] -> canonical 7-field JSON) JSONL examples."""

    def __init__(self, jsonl_path: str | Path, max_byte_len: int = 1024, tokenizer: Any = None) -> None:
        self.path = Path(jsonl_path)
        self.max_byte_len = max_byte_len
        self.tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        self.examples: list[tuple[list[int], int]] = []

        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    raw_text = str(row.get("raw_text") or row.get("text") or "")
                    target_obj = canonicalize_target_dict(row.get("target_json") or row.get("ground_truth") or row)
                    target_str = json.dumps(target_obj, ensure_ascii=False, separators=(",", ":"))
                    ids, loss_start = self.tokenizer.build_sft_example(
                        raw_text=raw_text,
                        target_json=target_str,
                        task_name=str(row.get("task_name", "recipient_extraction")),
                        think_trace=row.get("think_trace"),
                    )
                    if len(ids) <= max_byte_len:
                        self.examples.append((ids, loss_start))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ids, loss_start = self.examples[idx]
        return {"ids": ids, "loss_start": loss_start}


def collate_sft_batch(batch: list[dict[str, Any]], pad_id: int = PAD_ID) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(item["ids"]) for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for idx, item in enumerate(batch):
        ids = item["ids"]
        start = item["loss_start"]
        t = torch.tensor(ids, dtype=torch.long)
        input_ids[idx, : len(ids)] = t
        labels[idx, start : len(ids)] = t[start:]
    return input_ids, labels


def make_collate_sft_batch(pad_id: int):
    def _collate(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        return collate_sft_batch(batch, pad_id=pad_id)
    return _collate
