"""万条不规范收件人语料批量识别评测。

独立训练集（不同随机种子）构建赫布权重，再对评测集逐条推理，
按噪声类别与省级地区分桶统计字段级/整句准确率，导出供可视化界面使用的结果 JSON。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from src.data_gen.messy_generator import generate
from src.features.text_normalizer import normalize
from src.pipeline.runtime import BioChainRuntime
from src.ui.server import network_snapshot

FIELDS = ("recipient_name", "phone", "province", "city", "district", "street", "detail_address")


def evaluate(data_path: str, train_count: int, train_seed: int, epochs: int,
             limit: int, out_path: str, ckpt: str = "") -> Dict[str, Any]:
    rt = BioChainRuntime(default_task="recipient_extraction", force_backend="cpu")
    if ckpt:
        rt.load_checkpoint(ckpt)
        train_ms = 0.0
        train_stats = {"loaded_checkpoint": ckpt}
    else:
        train_samples = generate(train_count, seed=train_seed)
        t0 = time.perf_counter()
        train_stats = rt.train_online(train_samples, epochs=epochs)
        train_ms = (time.perf_counter() - t0) * 1000

    samples = rt.load_jsonl(data_path)
    if limit > 0:
        samples = samples[:limit]

    results: List[Dict[str, Any]] = []
    cat_stat: Dict[str, Dict[str, int]] = {}
    prov_stat: Dict[str, Dict[str, int]] = {}
    field_correct = {f: 0 for f in FIELDS}
    field_total = {f: 0 for f in FIELDS}
    exact = 0
    total_steps = 0
    t1 = time.perf_counter()

    for i, s in enumerate(samples):
        out = rt.infer(s["text"])
        total_steps += out.total_pulse_steps
        pred = {f: str(out.fields.get(f, "")).strip() for f in FIELDS}
        gold = {f: str(s.get(f, "")).strip() for f in FIELDS}
        ok_fields = {}
        all_ok = True
        for f in FIELDS:
            field_total[f] += 1
            ok = normalize(pred[f]) == normalize(gold[f])
            ok_fields[f] = ok
            if ok:
                field_correct[f] += 1
            else:
                all_ok = False
        if all_ok:
            exact += 1
        cat = s.get("category", "unknown")
        prov = s.get("province_region", "unknown")
        for stat, key in ((cat_stat, cat), (prov_stat, prov)):
            d = stat.setdefault(key, {"n": 0, "exact": 0, "field_ok": 0, "field_total": 0})
            d["n"] += 1
            d["exact"] += int(all_ok)
            d["field_ok"] += sum(ok_fields.values())
            d["field_total"] += len(FIELDS)
        results.append({
            "id": s.get("id", f"row_{i}"),
            "category": cat,
            "region": prov,
            "text": s["text"],
            "gold": gold,
            "pred": pred,
            "ok": ok_fields,
            "exact": all_ok,
            "confidence": round(out.overall_confidence, 4),
            "fallback": out.used_fallback_slow_path,
            "steps": out.total_pulse_steps,
        })
        if (i + 1) % 1000 == 0:
            print(f"  ...{i+1}/{len(samples)} processed", flush=True)

    infer_ms = (time.perf_counter() - t1) * 1000
    n = len(samples)
    total_checked = sum(field_total.values())
    total_ok = sum(field_correct.values())

    def bucket(stat):
        return {
            k: {
                "n": v["n"],
                "exact_rate": round(v["exact"] / v["n"], 4),
                "field_accuracy": round(v["field_ok"] / max(1, v["field_total"]), 4),
            }
            for k, v in sorted(stat.items())
        }

    summary = {
        "backend": rt.dm.summary(),
        "total_samples": n,
        "train_samples": train_count,
        "train_ms": round(train_ms, 1),
        "infer_ms": round(infer_ms, 1),
        "ms_per_sample": round(infer_ms / max(1, n), 2),
        "field_accuracy": round(total_ok / max(1, total_checked), 4),
        "exact_sample_rate": round(exact / max(1, n), 4),
        "avg_pulse_steps": round(total_steps / max(1, n), 2),
        "per_field": {f: round(field_correct[f] / max(1, field_total[f]), 4) for f in FIELDS},
        "per_category": bucket(cat_stat),
        "per_region": bucket(prov_stat),
        "training": train_stats,
        "network": network_snapshot(rt),
    }
    payload = {"summary": summary, "results": results}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="万条不规范收件人批量识别评测")
    parser.add_argument("--data", type=str, default="data/eval_10k/messy_recipient_10k.jsonl")
    parser.add_argument("--train-count", type=int, default=600)
    parser.add_argument("--train-seed", type=int, default=999)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="仅评测前 N 条（0=全量）")
    parser.add_argument("--ckpt", type=str, default="", help="加载已训检查点评测（跳过训练）")
    parser.add_argument("--out", type=str, default="data/eval_10k/results.json")
    args = parser.parse_args()
    summary = evaluate(args.data, args.train_count, args.train_seed, args.epochs, args.limit, args.out, args.ckpt)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()