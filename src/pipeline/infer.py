"""BioChain-Net V2.0 pure end-to-end neural inference entrypoint.

STRICT COMPLIANCE:
- Zero regex, zero normalization, zero dictionary lookup, zero heuristic post-processing.
- Raw UTF-8 bytes go directly into BioChainV2Model; the 7-field JSON values come 100%
  from the neural decoder's own autoregressive output.
"""

from __future__ import annotations

from contextlib import nullcontext
import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from src.hardware.device_manager import DeviceManager
from src.model.biochain_v2 import BioChainV2Config, BioChainV2Model
from src.model.biochain_v4 import BioChainV4Config, BioChainV4Model
from src.model.byte_tokenizer import ByteTokenizer, PAD_ID
from src.model.char_tokenizer import CharTokenizer

CANONICAL_KEYS: tuple[str, ...] = (
    "recipient_name",
    "phone",
    "province",
    "city",
    "district",
    "street",
    "detail_address",
)


_TOKENIZER = ByteTokenizer()
_CHAR_TOKENIZER: CharTokenizer | None = None


def _get_tokenizer(model: Any) -> ByteTokenizer | CharTokenizer:
    global _CHAR_TOKENIZER
    if isinstance(model, BioChainV4Model):
        if _CHAR_TOKENIZER is None:
            _CHAR_TOKENIZER = CharTokenizer()
        return _CHAR_TOKENIZER
    return _TOKENIZER


def load_model_from_config(
    config_path: str | Path,
    checkpoint_path: str | Path | None = None,
    device_manager: DeviceManager | None = None,
    optimize_for_inference: bool = False,
) -> tuple[BioChainV2Model | BioChainV4Model, DeviceManager]:
    with Path(config_path).open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    model_raw = raw_cfg["model"]
    dm = device_manager or DeviceManager()
    if model_raw.get("tokenizer_mode") == "char_byte_fallback":
        cfg: Any = BioChainV4Config.from_dict(model_raw)
        model: Any = BioChainV4Model(cfg).to(dm.info.device)
    else:
        cfg = BioChainV2Config.from_dict(model_raw)
        model = BioChainV2Model(cfg).to(dm.info.device)
    if checkpoint_path is not None:
        payload = torch.load(checkpoint_path, map_location=dm.info.device, weights_only=False)
        model.load_verified_checkpoint(payload, strict=True)
    model.eval()
    if optimize_for_inference:
        infer_dtype = dm.info.amp_dtype if dm.info.backend in ("rocm", "cuda", "npu") else None
        model.prepare_for_inference(dtype=infer_dtype)
    return model, dm


def infer_single(
    model: BioChainV2Model | BioChainV4Model,
    raw_text: str,
    device: torch.device,
    task_name: str = "recipient_extraction",
    enable_think: bool = False,
    max_new_bytes: int = 512,
) -> dict[str, Any]:
    """Run 100% pure end-to-end neural extraction without any input or output rule rewrite."""
    tokenizer = _get_tokenizer(model)
    prompt_ids = tokenizer.build_prompt_ids(raw_text, task_name=task_name, enable_think=enable_think)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    lengths_t = torch.tensor([len(prompt_ids)], dtype=torch.long, device=device)
    param_dtype = next(model.parameters()).dtype
    use_amp = device.type in ("cuda", "npu") and param_dtype == torch.float32
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if use_amp else nullcontext()
    with amp_ctx:
        full_ids, conf_tensor = model.generate_cached(
            prompt_tensor,
            lengths_t,
            min_prompt_len=len(prompt_ids),
            max_new_bytes=max_new_bytes,
            sync_every=16,
        )
    generated_ids = full_ids[0, len(prompt_ids) - 1 :].detach().cpu().tolist()
    think_text, json_text = tokenizer.extract_json_payload(generated_ids)

    parsed: dict[str, str] | None = None
    json_valid = False
    try:
        candidate = json.loads(json_text)
        if isinstance(candidate, dict):
            parsed = {k: str(candidate.get(k, "")) for k in CANONICAL_KEYS}
            json_valid = all(k in candidate for k in CANONICAL_KEYS)
    except Exception:
        parsed = None
        json_valid = False

    return {
        "fields": parsed or {k: "" for k in CANONICAL_KEYS},
        "raw_json": json_text,
        "json_valid": json_valid,
        "think_trace": think_text,
        "thinking_mode": "slow_think" if enable_think else "fast_direct",
        "confidence": round(float(conf_tensor[0].detach().cpu()), 4),
        "arch_hash": model.arch_hash,
    }


def infer_batch(
    model: BioChainV2Model | BioChainV4Model,
    items: list[tuple[str, str]],
    device: torch.device,
    batch_size: int = 32,
    max_new_bytes: int = 512,
    use_bf16: bool = True,
) -> list[dict[str, Any]]:
    """Pure end-to-end batched neural extraction (sorted by prompt length for minimal padding)."""
    tokenizer = _get_tokenizer(model)
    pad_id = tokenizer.pad_id
    indexed_prompts: list[tuple[int, list[int]]] = []
    for idx, (raw_text, task_name) in enumerate(items):
        p_ids = tokenizer.build_prompt_ids(raw_text, task_name=task_name, enable_think=False)
        indexed_prompts.append((idx, p_ids))

    # Sort by prompt length so ragged batches have near-identical lengths
    indexed_prompts.sort(key=lambda pair: len(pair[1]))
    results: list[dict[str, Any]] = [{} for _ in items]

    param_dtype = next(model.parameters()).dtype
    use_amp = use_bf16 and device.type in ("cuda", "npu") and param_dtype == torch.float32
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if use_amp else nullcontext()

    for start in range(0, len(indexed_prompts), batch_size):
        chunk = indexed_prompts[start : start + batch_size]
        lens = [len(p) for _, p in chunk]
        max_len = max(lens)
        min_len = min(lens)
        prompt_t = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        for row_i, (_, p_ids) in enumerate(chunk):
            prompt_t[row_i, : len(p_ids)] = torch.tensor(p_ids, dtype=torch.long, device=device)
        lengths_t = torch.tensor(lens, dtype=torch.long, device=device)

        with amp_ctx:
            full_ids, conf_tensor = model.generate_cached(
                prompt_t,
                lengths_t,
                min_prompt_len=min_len,
                max_new_bytes=max_new_bytes,
                sync_every=16,
            )

        full_cpu = full_ids.detach().cpu().tolist()
        conf_cpu = conf_tensor.detach().cpu().tolist()
        for row_i, (orig_idx, p_ids) in enumerate(chunk):
            gen_ids = full_cpu[row_i][len(p_ids) - 1 :]
            think_text, json_text = tokenizer.extract_json_payload(gen_ids)
            parsed: dict[str, str] | None = None
            json_valid = False
            try:
                candidate = json.loads(json_text)
                if isinstance(candidate, dict):
                    parsed = {k: str(candidate.get(k, "")) for k in CANONICAL_KEYS}
                    json_valid = all(k in candidate for k in CANONICAL_KEYS)
            except Exception:
                parsed = None
                json_valid = False
            results[orig_idx] = {
                "fields": parsed or {k: "" for k in CANONICAL_KEYS},
                "raw_json": json_text,
                "json_valid": json_valid,
                "think_trace": think_text,
                "thinking_mode": "fast_direct",
                "confidence": round(float(conf_cpu[row_i]), 4),
                "arch_hash": model.arch_hash,
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 Pure Neural Seq2JSON Inference")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--text", required=True)
    parser.add_argument("--task", default="recipient_extraction")
    parser.add_argument("--think", action="store_true")
    args = parser.parse_args()

    model, dm = load_model_from_config(args.config, args.checkpoint)
    result = infer_single(model, args.text, dm.info.device, task_name=args.task, enable_think=args.think)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
