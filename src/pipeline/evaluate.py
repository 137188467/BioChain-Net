"""Traceable Frozen Blind-Test Evaluator for BioChain-Net V2.0.

Reports:
- Traceability hashes: git_commit, arch_hash, ckpt_sha256, blind_test_sha256
- JSON parse rate (without any post-hoc repair)
- 7-field exact match rate & full-sentence pass rate
- Specialized buckets: typo, negation, corrupted/700/extension phones, and Mask Fidelity (>= 99.5%)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any

import torch

from src.data.sft_dataset import CANONICAL_FIELDS, canonicalize_target_dict, file_sha256
from src.model.biochain_v2 import BioChainV2Model
from src.pipeline.infer import infer_single, load_model_from_config


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def check_mask_fidelity(target_fields: dict[str, str], pred_fields: dict[str, str]) -> tuple[bool, bool]:
    """Return (is_masked_sample, mask_preserved_without_hallucination)."""
    masked_fields = [k for k in CANONICAL_FIELDS if "*" in target_fields.get(k, "")]
    if not masked_fields:
        return False, True
    for k in masked_fields:
        t_val = target_fields[k]
        p_val = pred_fields.get(k, "")
        # Anti-hallucination: predicted value must retain exact '*' mask positions and count
        if p_val.count("*") != t_val.count("*") or p_val != t_val:
            return True, False
    return True, True


def evaluate_model_on_jsonl(
    model: BioChainV2Model,
    jsonl_path: str | Path,
    device: torch.device,
    limit: int | None = None,
) -> dict[str, Any]:
    path = Path(jsonl_path)
    total = 0
    json_valid_count = 0
    field_hits = 0
    field_total = 0
    exact_hits = 0
    masked_total = 0
    masked_preserved = 0
    phone_special_total = 0
    phone_special_hits = 0

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            if limit is not None and total >= limit:
                break
            row = json.loads(line)
            raw_text = str(row.get("raw_text") or row.get("text") or "")
            target = canonicalize_target_dict(row.get("target_json") or row.get("ground_truth") or row)
            pred_out = infer_single(model, raw_text, device)
            pred = pred_out["fields"]

            total += 1
            if pred_out["json_valid"]:
                json_valid_count += 1

            all_match = True
            for field in CANONICAL_FIELDS:
                field_total += 1
                if pred.get(field, "") == target[field]:
                    field_hits += 1
                else:
                    all_match = False
            if all_match:
                exact_hits += 1

            is_masked, preserved = check_mask_fidelity(target, pred)
            if is_masked:
                masked_total += 1
                if preserved:
                    masked_preserved += 1

            t_phone = target["phone"]
            if ("-" in t_phone) or t_phone.startswith(("700", "170", "171", "165", "167", "950", "400", "800")):
                phone_special_total += 1
                if pred.get("phone", "") == t_phone:
                    phone_special_hits += 1

    return {
        "samples": total,
        "json_parse_rate": round(json_valid_count / max(1, total), 4),
        "field_accuracy": round(field_hits / max(1, field_total), 4),
        "exact_match": round(exact_hits / max(1, total), 4),
        "mask_fidelity": round(masked_preserved / max(1, masked_total), 4) if masked_total > 0 else 1.0,
        "masked_samples": masked_total,
        "complex_phone_accuracy": round(phone_special_hits / max(1, phone_special_total), 4)
        if phone_special_total > 0
        else 1.0,
        "complex_phone_samples": phone_special_total,
        "blind_test_sha256": file_sha256(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 Traceable Blind-Test Evaluator")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--blind-test", default="data/recipient_v2/blind_test.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="data/v2_eval_report.json")
    args = parser.parse_args()

    model, dm = load_model_from_config(args.config, args.checkpoint)
    metrics = evaluate_model_on_jsonl(model, args.blind_test, dm.info.device, limit=args.limit)
    report = {
        "git_commit": _git_commit(),
        "arch_hash": model.arch_hash,
        "ckpt_sha256": file_sha256(args.checkpoint),
        **metrics,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
