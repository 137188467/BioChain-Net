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

        # Pack documents into seq_len chunks without splitting denoising pairs across boundaries
        chunks: list[list[int]] = []
        buf: list[int] = []

        def _push_doc(doc: list[int]) -> None:
            nonlocal buf
            if len(doc) > self.seq_len:
                # Long prose document: pack sequentially
                for tok in doc:
                    buf.append(tok)
                    if len(buf) == self.seq_len:
                        chunks.append(buf)
                        buf = []
                return
            if len(buf) + len(doc) > self.seq_len:
                if len(buf) > 0:
                    # Pad remaining tail with EOS_ID so next doc (e.g. denoise pair) starts cleanly
                    buf.extend([EOS_ID] * (self.seq_len - len(buf)))
                    chunks.append(buf)
                    buf = []
            buf.extend(doc)
            if len(buf) == self.seq_len:
                chunks.append(buf)
                buf = []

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
            _push_doc(doc)

        # Always inject contrastive corrupted-phone, 700/ext, and mask-fidelity denoising pairs
        synth_count = max(512, int(len(raw_lines) * 0.25))
        for noisy, clean in generate_synthetic_phone_and_mask_pairs(rng, count=synth_count):
            doc = (
                [BOS_ID, TASK_ID]
                + self.tokenizer.encode_raw("denoise\n")
                + self.tokenizer.encode_raw(noisy)
                + [JSON_START_ID]
                + self.tokenizer.encode_raw(clean)
                + [JSON_END_ID, EOS_ID]
            )
            _push_doc(doc)

        if len(buf) > 0:
            buf.extend([EOS_ID] * (self.seq_len - len(buf)))
            chunks.append(buf)

        self.chunks = torch.tensor(chunks, dtype=torch.long) if chunks else torch.empty((0, self.seq_len), dtype=torch.long)
        self.n_chunks = len(chunks)

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.chunks[idx]
        return chunk, chunk.clone()
