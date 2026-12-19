"""BioChain-Net V4.0 Static Character-Level Tokenizer with Byte-Fallback (V = 12,288).

Strict V4.0 compliance:
- Zero regex, zero normalization, zero external dictionaries, zero OOV.
- Every core Simplified/Traditional Chinese character, ASCII char, and fullwidth char maps
  1-to-1 to a single Token ID by Unicode codepoint (no UTF-16 surrogate splitting).
- Any out-of-table Unicode character (e.g., 4-byte CJK Ext-B/E rare chars or Emoji) falls
  back losslessly to its raw UTF-8 bytes in IDs 24..279.
- 8 JSON field control tokens (16..23) compress the 101-byte fixed 7-field JSON skeleton
  into 8 steps so CPU latency stays <= 1.3s.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

VOCAB_SIZE = 4096

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
TASK_ID = 3
THINK_START_ID = 4
THINK_END_ID = 5
JSON_START_ID = 6
JSON_END_ID = 7
UNK_ID = 8

F_NAME_ID = 16
F_PHONE_ID = 17
F_PROV_ID = 18
F_CITY_ID = 19
F_DIST_ID = 20
F_STREET_ID = 21
F_DETAIL_ID = 22
F_END_ID = 23

BYTE_FALLBACK_START = 24
BYTE_FALLBACK_END = 279  # inclusive (256 bytes: 24 + b)
ASCII_START = 280
RESERVED_START = 3840

CANONICAL_FIELD_TOKENS: tuple[tuple[str, int], ...] = (
    ("recipient_name", F_NAME_ID),
    ("phone", F_PHONE_ID),
    ("province", F_PROV_ID),
    ("city", F_CITY_ID),
    ("district", F_DIST_ID),
    ("street", F_STREET_ID),
    ("detail_address", F_DETAIL_ID),
)

FIELD_ID_TO_KEY: dict[int, str] = {tid: key for key, tid in CANONICAL_FIELD_TOKENS}

DEFAULT_VOCAB_PATH = Path(__file__).resolve().parents[2] / "configs" / "v4_char_vocab.json"


class CharTokenizer:
    """Deterministic static character-level tokenizer with lossless UTF-8 Byte-Fallback."""

    vocab_size: int = VOCAB_SIZE
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    task_id: int = TASK_ID
    think_start_id: int = THINK_START_ID
    think_end_id: int = THINK_END_ID
    json_start_id: int = JSON_START_ID
    json_end_id: int = JSON_END_ID

    def __init__(self, vocab_path: str | Path | None = None) -> None:
        path = Path(vocab_path) if vocab_path is not None else DEFAULT_VOCAB_PATH
        payload = json.loads(path.read_text(encoding="utf-8"))
        tokens: list[str] = payload["tokens"]
        if len(tokens) != VOCAB_SIZE:
            raise ValueError(f"Expected V4 vocab size {VOCAB_SIZE}, got {len(tokens)}")
        self.vocab_path = path
        self.vocab_sha256: str = str(payload.get("vocab_sha256", ""))
        self.id_to_token: list[str] = tokens
        self.char_to_id: dict[str, int] = {}
        self.inactive_reserved_ids: list[int] = []
        for idx in range(ASCII_START, VOCAB_SIZE):
            tok = tokens[idx]
            if idx >= RESERVED_START and tok.startswith("<RESERVED_"):
                self.inactive_reserved_ids.append(idx)
            elif len(tok) == 1:
                self.char_to_id[tok] = idx

    def encode_raw(self, text: str) -> list[int]:
        """Encode text by Unicode codepoint with lossless UTF-8 Byte-Fallback."""
        ids: list[int] = []
        c2i = self.char_to_id
        for ch in text:
            tid = c2i.get(ch)
            if tid is not None:
                ids.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    ids.append(BYTE_FALLBACK_START + b)
        return ids

    def decode_tokens(self, token_ids: Iterable[int], skip_control: bool = True) -> str:
        """Decode V4 token IDs back into a valid UTF-8 Python string."""
        raw_bytes = bytearray()
        parts: list[str] = []
        id2tok = self.id_to_token

        def _flush_bytes() -> None:
            if raw_bytes:
                parts.append(raw_bytes.decode("utf-8", errors="replace"))
                raw_bytes.clear()

        for tid in token_ids:
            if BYTE_FALLBACK_START <= tid <= BYTE_FALLBACK_END:
                raw_bytes.append(tid - BYTE_FALLBACK_START)
            elif ASCII_START <= tid < VOCAB_SIZE:
                _flush_bytes()
                tok = id2tok[tid]
                if not tok.startswith("<RESERVED_"):
                    parts.append(tok)
            elif not skip_control and 0 <= tid < BYTE_FALLBACK_START:
                _flush_bytes()
                parts.append(id2tok[tid])
        _flush_bytes()
        return "".join(parts)

    def build_prompt_ids(
        self,
        raw_text: str,
        task_name: str = "recipient_extraction",
        enable_think: bool = False,
    ) -> list[int]:
        """Construct prompt sequence: <BOS><TASK>{task_name}\n{raw_text}(<THINK>|<JSON>)."""
        prefix = [BOS_ID, TASK_ID] + self.encode_raw(f"{task_name}\n") + self.encode_raw(raw_text)
        prefix.append(THINK_START_ID if enable_think else JSON_START_ID)
        return prefix

    def build_sft_example(
        self,
        raw_text: str,
        target_json: str,
        task_name: str = "recipient_extraction",
        think_trace: str | None = None,
    ) -> tuple[list[int], int]:
        """Build full training sequence and loss_start_index (response tokens only)."""
        prompt = [BOS_ID, TASK_ID] + self.encode_raw(f"{task_name}\n") + self.encode_raw(raw_text)
        loss_start = len(prompt)
        response: list[int] = []
        if think_trace:
            response.append(THINK_START_ID)
            response.extend(self.encode_raw(think_trace))
            response.append(THINK_END_ID)
        response.append(JSON_START_ID)

        used_compact_fields = False
        if task_name == "recipient_extraction":
            try:
                obj = json.loads(target_json)
                if isinstance(obj, dict) and all(k in obj for k, _ in CANONICAL_FIELD_TOKENS):
                    for key, fid in CANONICAL_FIELD_TOKENS:
                        response.append(fid)
                        val = str(obj.get(key, "") or "")
                        if val:
                            response.extend(self.encode_raw(val))
                    response.append(F_END_ID)
                    used_compact_fields = True
            except Exception:
                used_compact_fields = False

        if not used_compact_fields:
            response.extend(self.encode_raw(target_json))
            response.append(JSON_END_ID)

        response.append(EOS_ID)
        return prompt + response, loss_start

    def extract_json_payload(self, token_ids: Sequence[int]) -> tuple[str, str]:
        """Extract <THINK> trace and reconstruct canonical JSON from field control tokens or raw JSON."""
        think_ids: list[int] = []
        raw_json_ids: list[int] = []
        field_buckets: dict[str, list[int]] = {}
        cur_field: str | None = None
        saw_field_ctrl = False
        in_think = False
        in_json = False

        for tid in token_ids:
            if tid == THINK_START_ID:
                in_think = True
                continue
            if tid == THINK_END_ID:
                in_think = False
                continue
            if tid == JSON_START_ID:
                in_json = True
                continue
            if tid in (F_END_ID, JSON_END_ID, EOS_ID):
                if in_json:
                    break
                continue
            if in_think:
                if tid >= BYTE_FALLBACK_START:
                    think_ids.append(tid)
            elif in_json:
                if tid in FIELD_ID_TO_KEY:
                    saw_field_ctrl = True
                    cur_field = FIELD_ID_TO_KEY[tid]
                    field_buckets[cur_field] = []
                elif tid >= BYTE_FALLBACK_START:
                    if saw_field_ctrl and cur_field is not None:
                        field_buckets[cur_field].append(tid)
                    else:
                        raw_json_ids.append(tid)

        think_text = self.decode_tokens(think_ids, skip_control=True)
        if saw_field_ctrl:
            reconstructed = {
                key: self.decode_tokens(vals, skip_control=True)
                for key, vals in field_buckets.items()
            }
            json_text = json.dumps(reconstructed, ensure_ascii=False, separators=(",", ":"))
        else:
            json_text = self.decode_tokens(raw_json_ids, skip_control=True)
        return think_text, json_text
