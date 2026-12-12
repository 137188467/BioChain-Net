"""Scratch: fixed one-per-category blind-test probe comparison (before/after retrain)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from src.data.sft_dataset import CANONICAL_FIELDS
from src.pipeline.infer import load_model_from_config, infer_batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model_v2_base.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--blind-test", default="data/recipient_v2/blind_test.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.blind_test, encoding="utf-8") if l.strip()]
    seen: set[str] = set()
    probes = []
    for r in rows:
        c = str(r.get("category", "general"))
        if c not in seen:
            seen.add(c)
            probes.append(r)

    model, dm = load_model_from_config(a.config, a.checkpoint)
    items = [(str(r.get("raw_text") or r.get("text") or ""),
              str(r.get("task_name") or "recipient_extraction")) for r in probes]
    preds = infer_batch(model, items, device=dm.info.device, batch_size=32, max_new_bytes=256)

    out = []
    for i, (r, p) in enumerate(zip(probes, preds)):
        tgt = r.get("target_json") or r.get("ground_truth") or {}
        tgt = {k: str(tgt.get(k, "")) for k in CANONICAL_FIELDS}
        exact = all(p["fields"].get(k, "") == tgt[k] for k in CANONICAL_FIELDS)
        out.append({
            "category": str(r.get("category", "general")),
            "raw_text": items[i][0],
            "target": tgt,
            "pred": p["fields"],
            "json_valid": p["json_valid"],
            "confidence": p["confidence"],
            "exact_match": exact,
        })

    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    n_exact = sum(1 for o in out if o["exact_match"])
    print(f"probes={len(out)} exact={n_exact}/{len(out)} device={dm.info.backend} ckpt={a.checkpoint}")
    for o in out:
        print(f"[{o['category']}] exact={o['exact_match']} valid={o['json_valid']} conf={o['confidence']}")


if __name__ == "__main__":
    main()