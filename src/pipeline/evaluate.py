"""Traceable Frozen Blind-Test Evaluator for BioChain-Net V2.0.

Reports:
- Traceability hashes: git_commit, arch_hash, ckpt_sha256, blind_test_sha256
- JSON parse rate (without any post-hoc repair)
- 7-field exact match rate, per-field accuracy & full-sentence pass rate
- Specialized buckets: typo, negation_override, sender_interference, complex_phone,
  masked_privacy (Mask Fidelity >= 99.5%), hk_macau_tw, municipality
- Mean inference latency (ms)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import torch

from src.data.sft_dataset import CANONICAL_FIELDS, canonicalize_target_dict, file_sha256
from src.model.biochain_v2 import BioChainV2Model
from src.pipeline.infer import infer_batch, load_model_from_config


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
    task_name: str = "recipient_extraction",
    batch_size: int = 32,
    include_samples: bool = False,
) -> dict[str, Any]:
    path = Path(jsonl_path)
    rows: list[tuple[str, str, str, dict[str, str]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            if limit is not None and len(rows) >= limit:
                break
            row = json.loads(line)
            raw_text = str(row.get("raw_text") or row.get("text") or "")
            row_task = str(row.get("task_name") or task_name)
            cat = str(row.get("category") or "general")
            target = canonicalize_target_dict(row.get("target_json") or row.get("ground_truth") or row)
            rows.append((raw_text, row_task, cat, target))

    total = 0
    json_valid_count = 0
    field_hits = 0
    field_total = 0
    exact_hits = 0
    masked_total = 0
    masked_preserved = 0
    masked_field_hits = 0
    masked_field_total = 0
    phone_special_total = 0
    phone_special_hits = 0

    per_field_hits: dict[str, int] = {f: 0 for f in CANONICAL_FIELDS}
    bucket_stats: dict[str, dict[str, int]] = {}
    sample_results: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    preds = infer_batch(
        model,
        [(r[0], r[1]) for r in rows],
        device=device,
        batch_size=batch_size,
        max_new_bytes=256,
    )
    for index, ((raw_text, _, cat, target), pred_out) in enumerate(zip(rows, preds)):
        pred = pred_out["fields"]

        total += 1
        if pred_out["json_valid"]:
            json_valid_count += 1

        b = bucket_stats.setdefault(cat, {"samples": 0, "exact": 0, "field_hits": 0, "field_total": 0})
        b["samples"] += 1

        all_match = True
        sample_field_hits = 0
        field_matches: dict[str, bool] = {}
        for field in CANONICAL_FIELDS:
            matched = pred.get(field, "") == target[field]
            field_matches[field] = matched
            field_total += 1
            b["field_total"] += 1
            if matched:
                field_hits += 1
                per_field_hits[field] += 1
                b["field_hits"] += 1
                sample_field_hits += 1
            else:
                all_match = False
        if include_samples:
            sample_results.append({
                "id": f"v2_{index:06d}",
                "category": cat,
                "region": target["province"],
                "text": raw_text,
                "gold": target,
                "pred": pred,
                "ok": field_matches,
                "exact": all_match,
                "confidence": pred_out["confidence"],
                "fallback": False,
                "steps": 0,
            })
        if all_match:
            exact_hits += 1
            b["exact"] += 1

        is_masked, preserved = check_mask_fidelity(target, pred)
        if is_masked:
            masked_total += 1
            masked_field_hits += sample_field_hits
            masked_field_total += len(CANONICAL_FIELDS)
            if preserved:
                masked_preserved += 1

        t_phone = target["phone"]
        if ("-" in t_phone) or t_phone.startswith(("700", "170", "171", "165", "167", "162", "950", "400", "800")):
            phone_special_total += 1
            if pred.get("phone", "") == t_phone:
                phone_special_hits += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_field_acc = {f: round(per_field_hits[f] / max(1, total), 4) for f in CANONICAL_FIELDS}
    buckets_out = {
        k: {
            "samples": v["samples"],
            "field_accuracy": round(v["field_hits"] / max(1, v["field_total"]), 4),
            "exact_match": round(v["exact"] / max(1, v["samples"]), 4),
        }
        for k, v in sorted(bucket_stats.items())
    }

    report = {
        "samples": total,
        "json_parse_rate": round(json_valid_count / max(1, total), 4),
        "field_accuracy": round(field_hits / max(1, field_total), 4),
        "exact_match": round(exact_hits / max(1, total), 4),
        "per_field_accuracy": per_field_acc,
        "mask_fidelity": round(masked_preserved / max(1, masked_total), 4) if masked_total > 0 else 1.0,
        "masked_field_accuracy": round(masked_field_hits / max(1, masked_field_total), 4) if masked_field_total > 0 else 1.0,
        "masked_samples": masked_total,
        "complex_phone_accuracy": round(phone_special_hits / max(1, phone_special_total), 4)
        if phone_special_total > 0
        else 1.0,
        "complex_phone_samples": phone_special_total,
        "mean_latency_ms": round(elapsed_ms / max(1, total), 2),
        "buckets": buckets_out,
        "blind_test_sha256": file_sha256(path),
    }
    if include_samples:
        report["results"] = sample_results
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="BioChain-Net V2.0 Traceable Blind-Test Evaluator")
    parser.add_argument("--config", default="configs/model_v2_small.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--blind-test", default="data/recipient_v2/blind_test.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", default="data/v2_eval_report.json")
    parser.add_argument("--set-active", action="store_true")
    parser.add_argument("--active-manifest", default="data/v2_active_eval.json")
    args = parser.parse_args()

    model, dm = load_model_from_config(args.config, args.checkpoint)
    metrics = evaluate_model_on_jsonl(
        model,
        args.blind_test,
        dm.info.device,
        limit=args.limit,
        batch_size=args.batch_size,
        include_samples=args.set_active,
    )
    report = {
        "git_commit": _git_commit(),
        "arch_hash": model.arch_hash,
        "ckpt_sha256": file_sha256(args.checkpoint),
        **metrics,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.set_active:
        manifest = {
            "report_path": args.out,
            "checkpoint": args.checkpoint,
            "ckpt_sha256": report["ckpt_sha256"],
            "created_at": round(time.time(), 3),
        }
        manifest_path = Path(args.active_manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(manifest_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
