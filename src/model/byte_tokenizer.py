"""Fixed 264-token UTF-8 byte tokenizer (256 raw bytes + 8 control tokens).

Strict V2.0 compliance:
- Zero normalization, zero regex, zero external dictionaries, zero OOV.
- Every Unicode character (rare CJK, traditional, fullwidth, emoji, mask '*')
  is encoded losslessly as its exact raw UTF-8 byte sequence.
"""

from __future__ import annotations

from typing import Iterable, Sequence

VOCAB_SIZE = 264

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
TASK_ID = 259
THINK_START_ID = 260
THINK_END_ID = 261
JSON_START_ID = 262
JSON_END_ID = 263

CONTROL_TOKENS: dict[str, int] = {
    "<PAD>": PAD_ID,
    "<BOS>": BOS_ID,
    "<EOS>": EOS_ID,
    "<TASK>": TASK_ID,
    "<THINK>": THINK_START_ID,
    "</THINK>": THINK_END_ID,
    "<JSON>": JSON_START_ID,
    "</JSON>": JSON_END_ID,
}

ID_TO_CONTROL: dict[int, str] = {v: k for k, v in CONTROL_TOKENS.items()}


class ByteTokenizer:
    """Lossless fixed-vocabulary UTF-8 byte encoder and decoder."""

    vocab_size: int = VOCAB_SIZE
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    task_id: int = TASK_ID
    think_start_id: int = THINK_START_ID
    think_end_id: int = THINK_END_ID
    json_start_id: int = JSON_START_ID
    json_end_id: int = JSON_END_ID

    def encode_raw(self, text: str) -> list[int]:
        """Encode raw text directly into UTF-8 byte IDs [0..255] with zero preprocessing."""
        return list(text.encode("utf-8"))

    def decode_bytes(self, token_ids: Iterable[int], skip_control: bool = True) -> str:
        """Decode byte token IDs back into a UTF-8 string."""
        raw_bytes = bytearray()
        parts: list[str] = []
        for tid in token_ids:
            if 0 <= tid <= 255:
                raw_bytes.append(tid)
            elif not skip_control and tid in ID_TO_CONTROL:
                if raw_bytes:
                    parts.append(raw_bytes.decode("utf-8", errors="replace"))
                    raw_bytes.clear()
                parts.append(ID_TO_CONTROL[tid])
        if raw_bytes:
            parts.append(raw_bytes.decode("utf-8", errors="replace"))
        return "".join(parts)

    def build_prompt_ids(
        self,
        raw_text: str,
        task_name: str = "recipient_extraction",
        enable_think: bool = False,
    ) -> list[int]:
        """Construct prompt byte stream: <BOS><TASK>{task_name}\n{raw_text}(<THINK>|<JSON>)."""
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
        response.extend(self.encode_raw(target_json))
        response.append(JSON_END_ID)
        response.append(EOS_ID)
        return prompt + response, loss_start

    def extract_json_payload(self, token_ids: Sequence[int]) -> tuple[str, str]:
        """Extract raw text inside <THINK>...</THINK> and <JSON>...</JSON> strictly by control IDs."""
        think_ids: list[int] = []
        json_ids: list[int] = []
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
            if tid == JSON_END_ID or tid == EOS_ID:
                if in_json:
                    break
                continue
            if in_think and 0 <= tid <= 255:
                think_ids.append(tid)
            elif in_json and 0 <= tid <= 255:
                json_ids.append(tid)
        return (
            bytes(think_ids).decode("utf-8", errors="replace"),
            bytes(json_ids).decode("utf-8", errors="replace"),
        )
