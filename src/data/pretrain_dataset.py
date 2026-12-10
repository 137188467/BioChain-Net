"""Stage-1 From-Scratch Chinese Pretraining Dataset (Sequence Packing over UTF-8 Bytes).

Mixes:
- 60% General Chinese autoregressive corpus
- 15% Geographic & administrative hierarchy knowledge text
- 25% Self-supervised denoising pairs (noisy -> canonical simplified, including
      corrupted phones, 700/extensions, and contrastive mask-fidelity samples)
"""

from __future__ import annotations

from pathlib import Path
import random

import torch
from torch.utils.data import Dataset

from src.data.noise_corruptor import corrupt_chinese_text, generate_synthetic_phone_and_mask_pairs
from src.model.byte_tokenizer import BOS_ID, ByteTokenizer, EOS_ID, JSON_END_ID, JSON_START_ID, TASK_ID


class PackedPretrainByteDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Packs variable-length UTF-8 byte documents into fixed-length chunks with zero pad waste."""

    def __init__(
        self,
        corpus_paths: list[str | Path],
        seq_len: int = 512,
        denoise_ratio: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.seq_len = seq_len
        self.tokenizer = ByteTokenizer()
        rng = random.Random(seed)

        stream: list[int] = []
        raw_lines: list[str] = []
        for p in corpus_paths:
            path = Path(p)
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    text = line.strip()
                    if text:
                        raw_lines.append(text)

        for text in raw_lines:
            if rng.random() < denoise_ratio:
                noisy = corrupt_chinese_text(text, rng)
                doc = (
                    [BOS_ID, TASK_ID]
                    + self.tokenizer.encode_raw("denoise\n")
                    + self.tokenizer.encode_raw(noisy)
                    + [JSON_START_ID]
                    + self.tokenizer.encode_raw(text)
                    + [JSON_END_ID, EOS_ID]
                )
            else:
                doc = [BOS_ID] + self.tokenizer.encode_raw(text) + [EOS_ID]
            stream.extend(doc)

        # Always inject contrastive corrupted-phone, 700/ext, and mask-fidelity denoising pairs
        synth_count = max(128, int(len(raw_lines) * 0.15))
        for noisy, clean in generate_synthetic_phone_and_mask_pairs(rng, count=synth_count):
            doc = (
                [BOS_ID, TASK_ID]
                + self.tokenizer.encode_raw("denoise\n")
                + self.tokenizer.encode_raw(noisy)
                + [JSON_START_ID]
                + self.tokenizer.encode_raw(clean)
                + [JSON_END_ID, EOS_ID]
            )
            stream.extend(doc)

        self.data = torch.tensor(stream, dtype=torch.long)
        self.n_chunks = max(0, (len(self.data) - 1) // self.seq_len)

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        chunk = self.data[start : start + self.seq_len]
        return chunk, chunk.clone()
