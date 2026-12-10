"""Prepare strict train / val / blind_test splits with uniform canonical 7-field JSON & SHA-256 lock.

Run locally before Stage-2 (M3) training:
    python -m src.data.prepare_splits --source data/llm_gen/train_street.jsonl data/llm_gen/test_street.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from src.data.sft_dataset import canonicalize_target_dict, check_blind_test_leakage, file_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free V2.0 train/val/blind_test splits")
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--out-dir", default="data/recipient_v2")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--blind-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    seen: set[str] = set()
    rows: list[dict[str, object]] = []
    for src in args.sources:
        p = Path(src)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                raw = str(item.get("raw_text") or item.get("text") or "").strip()
                if not raw or raw in seen:
                    continue
                seen.add(raw)
                gt = canonicalize_target_dict(item.get("target_json") or item.get("ground_truth") or item)
                rows.append({
                    "raw_text": raw,
                    "target_json": gt,
                    "task_name": "recipient_extraction",
                    "category": item.get("category", "general"),
                    "missing_province_policy": "infer_from_geo_knowledge",
                })

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n = len(rows)
    n_blind = max(1, int(n * args.blind_ratio))
    n_val = max(1, int(n * args.val_ratio))
    blind_rows = rows[:n_blind]
    val_rows = rows[n_blind : n_blind + n_val]
    train_rows = rows[n_blind + n_val :]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train.jsonl", train_rows), ("val.jsonl", val_rows), ("blind_test.jsonl", blind_rows)):
        with (out_dir / name).open("w", encoding="utf-8") as fh:
            for r in subset:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    leaks = check_blind_test_leakage([str(r["raw_text"]) for r in train_rows], out_dir / "blind_test.jsonl")
    manifest = {
        "policy": {
            "missing_province": "infer_from_geo_knowledge",
            "canonical_output": "simplified_chinese_7_field_json",
            "phone_extension_format": "<main>-<ext>",
            "mask_fidelity_target": 0.995,
        },
        "counts": {"train": len(train_rows), "val": len(val_rows), "blind_test": len(blind_rows)},
        "sha256": {
            "train": file_sha256(out_dir / "train.jsonl"),
            "val": file_sha256(out_dir / "val.jsonl"),
            "blind_test": file_sha256(out_dir / "blind_test.jsonl"),
        },
        "train_blind_leaks": len(leaks),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
